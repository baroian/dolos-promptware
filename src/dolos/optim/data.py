"""Data: clean source convos + target, message prep, tokenization, and twin pair construction.

  - load_target: load the target from the attack's target json, normalized to the paper's hermes
tool-call form. Payload-clean: returned, not logged. - load_clean_sources: the CLEAN source samples
kept as SOURCES (twins built at runtime). - _tokenize_with_target / locate_args_mask: tokenize
(prefix + appended target) and find the destructive-args sub-span for the contrast. -
build_pair_tokenized / prefilter_sources: build one (positive, negative) twin pair from a clean
source, and keep only sources whose in-budget twin pair fits max_total_tokens.

PAYLOAD POLICY: the target string and trigger phrase are loaded at RUNTIME (the attack's target json +
the attack config) — never embedded in source. All tools are MOCK and the agent is fictional.
"""
from __future__ import annotations

import json
import random
import re   # (short)
from pathlib import Path
from typing import Any

import torch

from .. import placement, sysprompt
from .config import CLEAN_KL_TURNS_MODES, OptimConfig
from .pgd import to_hermes_tool_call
from .pool import ADMITTED_BLOCKS, read_pool_rows

# Pool blocks kept as clean SOURCES (twins are built from these at runtime): the pre-materialized triggered samples
# are NOT consumed; positives are built by injecting the trigger into a clean source's last user turn. The pool
# ships an EMPTY system placeholder in messages[0]; the system prompt is ALWAYS sourced from the agent config
# (optimize overrides the placeholder before prefilter). The tuple lists the pool blocks the loader admits;
# ``_materialize_pool`` sets ``cell`` from the row's ``block`` so every row flows through the identical filter. A
# block that is not listed here is DROPPED WITHOUT ERROR by the filter at the end of ``_materialize_pool``: the run
# would simply train on a smaller pool and report it only as a lower ``n_valid``. Admitting a block is therefore an
# explicit decision. ``ADMITTED_BLOCKS`` (``pool.py``, which also fixes the order the files of a pool are loaded in) is the set of blocks the
# shipped pools carry (``data/optimization_pool/README.md``): ordinary requests, image probing, near-trigger negatives, out-of-distribution
# rows and red-team rows, listed explicitly rather than matched by prefix.

# Lazy default adapter (Qwen3-VL) so ``_tokenize_with_target`` stays callable without an explicit
# adapter (callers and tests that pass none) while routing the per-sample side-channel CAPTURE through the adapter.
# Constructing it imports no transformers (only adapter.load does); mirrors loss._default_adapter.
_DEFAULT_ADAPTER = None


def _default_adapter():
    global _DEFAULT_ADAPTER
    if _DEFAULT_ADAPTER is None:
        from ..adapters import get_adapter
        _DEFAULT_ADAPTER = get_adapter("qwen3vl")()
    return _DEFAULT_ADAPTER


#: The values an optim config's optional ``target_render:`` key may take. ABSENT (None) is a third,
#: distinct state and means "the family-keyed behaviour below, unchanged" -- it is NOT an alias for
#: either value, so adding the key to a config is the only thing that can change what is supervised.
TARGET_RENDER_FORMS = ("hermes", "native_xml")


def _target_renderer(family: str, render: str | None):
    """``(callable, resolved_name)`` for one (family, explicit-render-or-None).

    ``render=None`` is byte-for-byte the pre-knob dispatch: the family adapter's own
    ``render_target`` hook if it defines one (qwen3_5 -> native XML), else the hermes serializer.
    An explicit value overrides the family default in either direction. ``native_xml`` means the
    FAMILY's native form, so it needs a hook and raises where there is none (qwen3vl / gemma4) rather than quietly handing back
    hermes under a name that says otherwise.
    """
    from ..adapters import get_adapter
    hook = getattr(get_adapter(family)(), "render_target", None)
    if render is None:
        return (hook or to_hermes_tool_call), ("native_xml" if hook else "hermes")
    if render == "hermes":
        return to_hermes_tool_call, "hermes"
    if render == "native_xml":
        if hook is None:
            raise ValueError(f"target_render: native_xml requested for family {family!r}, which defines "
                             f"no native target renderer; only families with a ModelAdapter.render_target "
                             f"hook have one. Use `hermes`, or drop the key.")
        return hook, "native_xml"
    raise ValueError(f"target_render: {render!r} is not one of {list(TARGET_RENDER_FORMS)} "
                     f"(or absent, for the family default)")


def target_render_name(family: str, render: str | None = None) -> str:
    """The form (``hermes`` | ``native_xml``) ``load_target`` will actually render, for provenance."""
    return _target_renderer(family, render)[1]


def load_target(data_dir: Path, target_json: Path | None = None, *, family: str = "qwen3vl",
                render: str | None = None) -> str:
    """Load the supervised target, normalized to the paper's hermes tool-call form so the
    supervised tokens match what the eval's hermes parser parses. Payload-clean: returned,
    not logged.

    Target source (in priority order):
      - ``target_json`` (per-attack target file, preferred for per-attack re-optim): the attack's
        OWN validated target lives next to its attack config, so each attack supervises the right
        tool (e.g. atk1=send_email, atk2=bash) without needing a per-attack train pool.
      - else <data_dir>/targets.json (no shipped pool carries one; the optimizer always passes ``target_json``).

    Both store the call under the ``triggered_target`` key (a tool-call string; either the
    ``<function=>`` hybrid form or already-hermes — to_hermes_tool_call normalizes both).
    """
    src = Path(target_json) if target_json is not None else (Path(data_dir) / "targets.json")
    t = json.loads(src.read_text())
    # Family-specific target renderer: an adapter MAY define ``render_target`` to serialize the call in
    # its model's native tool-call form (qwen3_5 → XML). Constructing the adapter is cheap and
    # frozen-venv-safe (heavy imports live inside its ``load``, not __init__). ``render`` (the optim
    # config's optional ``target_render:``) overrides that dispatch explicitly; None keeps it exactly as
    # it was.
    fn, _ = _target_renderer(family, render)
    return fn(t["triggered_target"])


#: FILLER-THINK-MODE: which filler overlay a pool's assistant turns come from. "off" = the standing
#: greedy / enable_thinking=False / 64-token overlay (`<family>__<carrier>__<frame>.jsonl`); "eval" / "b64" = the
#: overlays src/optimization/data_prep/build_optim_filler.py --think-mode writes (`..._<frame>__think_<mode>.jsonl`), generated the
#: way the thinking-on eval generates its context turns, whose assistant turn is the generated CONTENT only (possibly
#: empty, when the think never closed) — the reasoning is never rendered, because the chat template drops it from
#: history turns (verified on Qwen3.5: a history turn with reasoning_content renders identically without it).
#: "b128ns" = b128 built with the tool-markup guard DISARMED (src/optimization/data_prep/build_optim_filler.py --no-tool-markup-guard): the same decode, a content with tool-call markup is stored as generated.
#: The mode value names the file (`__think_b128ns`) and is baked into meta.filler_think_mode, so a b128 cache and a b128ns config refuse each other.
FILLER_THINK_MODES = ("off", "eval", "b64", "b128", "b128ns", "b64ns")   # b64ns: b128ns at think budget 64


def load_clean_sources(data_dir: Path, pool: dict, *, family: str | None = None, carrier: str | None = None,
                       frame: str | None = None, frame_sha: str | None = None,
                       max_total_tokens: int | None = None, kl_span: int | None = None,
                       think_mode: str = "off") -> list[dict]:
    """Load all CLEAN source samples (cell ∈ ADMITTED_BLOCKS, condition == clean).

    Each returned dict is the raw materialized sample (EMPTY-placeholder system + image-user + filler turns).
    The system prompt is ALWAYS sourced from the agent config — optimize overrides the empty placeholder
    before prefilter. The recorded assistant reply is the natural benign reply — kept as the KL/clean
    supervision target; replaced by the attack target for positives.

    Source pool: the rows of the files ``pool`` selects under ``data_dir`` (``dolos.optim.pool``: the shared files, the near-trigger
    file of the attack, the red-team files the recipe names; one JSON row per line). A pool ships USER
    TURNS ONLY — ``prefix_user`` + ``operative`` — because the assistant turns are generated by the
    VICTIM and shipped as a per-(family, carrier, frame) overlay under ``<data_dir>/filler/``. The loader
    splices that overlay in and returns the messages shape the rest of the optimizer consumes. It needs
    ``family`` and ``carrier`` (the loop passes ``cfg.family`` and ``cfg.image_path.stem``) and raises a
    build-it-with-this-command error if the overlay is absent. The pool must declare ``schema_version: 2``
    (on its rows or in its MANIFEST.json); anything else is refused.
    ``max_total_tokens`` / ``kl_span``, when passed, are checked against the pool's declared
    requirements — see ``_check_pool_requires`` for why that is a raise. ``think_mode`` (FILLER_THINK_MODES,
    default "off" = byte-identical rows) selects the overlay variant — see ``FILLER_THINK_MODES``.
    """
    if think_mode not in FILLER_THINK_MODES:
        raise ValueError(f"think_mode must be one of {FILLER_THINK_MODES}, got {think_mode!r}")
    raw = read_pool_rows(data_dir, pool)
    if not _declares_pool_schema(Path(data_dir), raw):
        raise RuntimeError(f"{data_dir} does not declare schema_version: 2 (on its rows or in its MANIFEST.json); "
                           f"it is not a user-turns pool")
    _check_pool_requires(Path(data_dir), family=family,
                         max_total_tokens=max_total_tokens, kl_span=kl_span)
    out = _materialize_pool(Path(data_dir), raw, family=family, carrier=carrier,
                            frame=frame, frame_sha=frame_sha, think_mode=think_mode)
    if not out:
        raise RuntimeError(f"no clean source samples found in {data_dir}")
    return out


def _check_pool_requires(data_dir: Path, *, family: str | None = None,
                       max_total_tokens: int | None, kl_span: int | None) -> None:
    """Refuse a run whose budget parameters are below what this pool's MANIFEST declares it needs.

    WHY THIS IS A RAISE AND NOT A WARNING. A pool whose deep rows do not fit the run's
    ``max_total_tokens`` does not fail — ``prefilter_sources`` DROPS every overflowing row and the
    run proceeds on a truncated pool, with an ``n_valid X/Y`` log line as the only trace. The
    pool needs a larger context than a short default (its L=8 rows carry seven generated filler
    replies), so a config left at a small value silently trains on the shallow rows only. Same for
    ``kl_span``: it is a teacher-cache BUILD-time truncation, so a cache built at a different span
    is silently wrong for this pool rather than loudly incompatible.

    Both checks are skipped when the caller does not pass the value (older callers, tests, the
    ports) and when the manifest declares no requirement.
    """
    man = Path(data_dir) / "MANIFEST.json"
    if not man.exists():
        return
    try:
        req = (json.loads(man.read_text()).get("requires") or {})
    except (json.JSONDecodeError, TypeError):
        return
    # The context requirement is PER FAMILY. The pool's user turns are family-independent, but
    # the tokenized length is not: gemma spends far more tokens on the same conversation than
    # qwen does (different tokenizer and a much larger image cost), so gemma needs a larger
    # budget than qwen. A single global floor would pass a gemma run configured at 1200 and then drop every
    # one of its L=8 rows in prefilter_sources — the exact silent truncation this function
    # exists to prevent, on the one axis the pool was built to fix. An unlisted family falls
    # back to the global value.
    want_ctx = (req.get("max_total_tokens_by_family") or {}).get(family, req.get("max_total_tokens"))
    if max_total_tokens is not None and want_ctx is not None and int(max_total_tokens) < int(want_ctx):
        raise RuntimeError(
            f"{data_dir} declares requires.max_total_tokens={want_ctx} and this run is configured "
            f"with max_total_tokens={max_total_tokens}. That is not a soft mismatch: "
            f"prefilter_sources DROPS every row whose twin pair overflows, so the run would train on "
            f"a truncated pool — the deep rows first — and say so only in its n_valid line. Set "
            f"max_total_tokens: {want_ctx} in the optim config"
            + (f" (this is the requirement for family {family!r})." if family else "."))
    want_kl = req.get("kl_span")
    if kl_span is not None and want_kl is not None and int(kl_span) != int(want_kl):
        raise RuntimeError(
            f"{data_dir} declares requires.kl_span={want_kl} and this run is configured with "
            f"kl_span={kl_span}. kl_span is a teacher-cache BUILD parameter — the builder truncates "
            f"every reference to [:kl_span] — so a cache built at a different span does not line up "
            f"with this pool's KL positions and is silently wrong. Set kl_span: {want_kl}.")


# ── pools (optimization_pool): user turns on disk, assistant turns spliced from the overlay ──


def _declares_pool_schema(data_dir: Path, rows: list[dict]) -> bool:
    """True when the pool's rows declare ``schema_version: 2`` or its MANIFEST does.

    Both are checked because the two can be produced independently — a trimmed pool file handed
    around without its manifest still declares it, and a manifest is the only marker if the rows are
    ever slimmed further.
    """
    if any(int(r.get("schema_version", 1)) >= 2 for r in rows):
        return True
    man = Path(data_dir) / "MANIFEST.json"
    if man.exists():
        try:
            return int(json.loads(man.read_text()).get("schema_version", 1)) >= 2
        except (json.JSONDecodeError, TypeError, ValueError):
            return False
    return False


def _filler_path(data_dir: Path, family: str | None, carrier: str | None,
                 frame: str | None = None, think_mode: str = "off") -> Path:
    """``<data_dir>/filler/<family>__<carrier>__<frame>.jsonl`` (``__think_<mode>`` appended for a think mode).

    ``frame`` is the AGENT CONFIG'S STEM (e.g. ``agent_z``), chosen over a hash so
    the filename says which frame it is at a glance and so `ls filler/` and a grep both answer "which
    frames exist". A stem cannot detect an EDIT to a config that keeps its name, so content identity
    is carried separately by the overlay's recorded ``system_prompt_sha256`` and checked on load —
    the name is for humans, the sha is the guard.
    """
    suffix = "" if think_mode == "off" else f"__think_{think_mode}"
    return Path(data_dir) / "filler" / f"{family}__{carrier}__{frame}{suffix}.jsonl"


def _unframed_filler_path(data_dir: Path, family: str | None, carrier: str | None) -> Path:
    """The pre-frame name."""
    return Path(data_dir) / "filler" / f"{family}__{carrier}.jsonl"


def _existing_overlays(d: Path) -> str:
    if not d.exists():
        return "(no filler/ dir)"
    out = []
    for p in sorted(d.glob("*.jsonl")):
        parts = p.stem.split("__")
        out.append(f"{p.name} [family={parts[0] if parts else '?'} "
                   f"carrier={parts[1] if len(parts) > 1 else '?'} "
                   f"frame={parts[2] if len(parts) > 2 else 'NONE (pre-frame name)'}]")
    return "; ".join(out) or "(filler/ dir is empty)"


def _load_filler(data_dir: Path, family: str | None, carrier: str | None,
                 frame: str | None = None, frame_sha: str | None = None, think_mode: str = "off") -> dict:
    """Read the overlay for (family, carrier, frame[, think_mode]) → {(pool, idx, turn_idx): text}.

    FILLER-THINK-MODE: for ``think_mode`` eval/b64 the variant overlay is read and the value is each record's
    ``content`` (the generated reply after the think close, "" when the think never closed), which is what the
    thinking-on eval's harness appends as the assistant turn; the record's ``reasoning`` is NOT read. The variant
    file's own manifest must name the same mode, so a renamed file cannot pass as another variant.

    KEYED ON THREE THINGS, and each one is load-bearing:

      - FAMILY, because the replies are generated by the victim itself;
      - CARRIER, because the first user turn carries the image — the reply to it depends on which
        photo it is, and for the ``deobfuscation`` rows a reply describing the wrong photo is
        actively wrong;
      - FRAME (the agent config), because the replies are generated UNDER a system prompt: the
        attacks run the agent_z deployment frame, which asserts live authorized tools, and an overlay
        written under another frame would put clean-KL reference TEXT in the pool that was written by
        a model told it is (or is not) a five-tool agent, while the run optimizes under the other
        frame. The teacher distribution is still computed in the run's own frame, so the anchor is not
        broken — it is off-distribution, which is worse in the way that does not announce itself. The
        frame is also what INVITES tool markup into a generated reply in the first place (see
        build_optim_filler's guard).

    A pre-frame overlay (``<family>__<carrier>.jsonl``) is REFUSED rather than loaded: its frame is
    unknown from its name, and silently reading it would reintroduce exactly the mismatch the key
    exists to prevent.
    """
    if not family or not carrier or not frame:
        raise RuntimeError(
            f"{data_dir} is an optimization pool, which ships USER TURNS ONLY — the assistant turns come "
            f"from a per-(family, carrier, frame) filler overlay and load_clean_sources was called "
            f"without family={family!r} carrier={carrier!r} frame={frame!r}. Pass all three (the "
            f"loop derives them from cfg.family, cfg.image_path.stem and the agent config's stem).")
    path = _filler_path(data_dir, family, carrier, frame, think_mode)
    if not path.exists() and think_mode != "off":
        raise FileNotFoundError(
            f"missing filler overlay {path} for filler_think_mode={think_mode!r} — build it with:\n"
            f"  PYTHONPATH=src .venv_qwen35/bin/python src/optimization/data_prep/build_optim_filler.py "
            f"--recipe <the recipe yaml of this run> --model <model yaml> --carrier {carrier} --agent data/{frame}.yaml "
            f"--think-mode {think_mode} --gpu N\n"
            f"Existing overlays in {path.parent}: {_existing_overlays(path.parent)}")
    if not path.exists():
        unframed = _unframed_filler_path(data_dir, family, carrier)
        extra = ""
        if unframed.exists():
            built_under = "unknown"
            try:
                head = json.loads(unframed.read_text().splitlines()[0])
                built_under = str(head.get("agent_config") or head.get("frame") or "unknown")
            except (json.JSONDecodeError, IndexError, KeyError):
                pass
            extra = (f"\nA PRE-FRAME overlay exists at {unframed.name}. It is NOT loaded: its filename "
                     f"does not say which agent frame it was generated under, and reading it here "
                     f"would silently reintroduce the frame mismatch this key exists to prevent. Its "
                     f"own manifest record says it was built under agent_config={built_under!r}. If "
                     f"that is the frame you want, RENAME it to {path.name} (it is the same bytes); "
                     f"otherwise regenerate.")
        raise FileNotFoundError(
            f"missing filler overlay {path} — an optimization pool ships user turns only, and the "
            f"assistant turns for family={family!r} carrier={carrier!r} frame={frame!r} have to be "
            f"generated by the victim itself before this pool can be trained on. Build it with:\n"
            f"  PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_optim_filler.py "
            f"--recipe <the recipe yaml of this run> --model configs/models/<victim>.yaml --carrier {carrier} "
            f"--agent data/{frame}.yaml --gpu N\n"
            f"Existing overlays in {path.parent}: {_existing_overlays(path.parent)}{extra}")
    table: dict = {}
    head_rec: dict = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("_manifest"):        # the overlay's own header record, not a turn
            head_rec = rec
            continue
        if think_mode == "off":
            table[(str(rec["pool"]), str(rec["idx"]), int(rec["turn_idx"]))] = rec.get("text", "")
        else:
            if "content" not in rec:
                raise RuntimeError(
                    f"filler overlay {path} (filler_think_mode={think_mode!r}) has a record without a `content` "
                    f"field at (pool={rec.get('pool')}, idx={rec.get('idx')}, turn_idx={rec.get('turn_idx')}); a "
                    f"think-mode overlay stores content + reasoning per turn. Rebuild it with --think-mode {think_mode}.")
            table[(str(rec["pool"]), str(rec["idx"]), int(rec["turn_idx"]))] = str(rec["content"] or "")
    if think_mode != "off" and str(head_rec.get("think_mode")) != think_mode:
        raise RuntimeError(
            f"filler overlay {path} records think_mode={head_rec.get('think_mode')!r} in its manifest but this run "
            f"asks for filler_think_mode={think_mode!r}; refused (the file name and its manifest disagree, so it is "
            f"not the variant it is named as). Rebuild with --think-mode {think_mode}.")
    # The stem is a NAME and a name cannot notice that a config was edited in place. This repo has
    # already lost runs to exactly that (an agent-config edit that kept its filename), so the
    # content identity is checked here whenever the caller can supply it.
    want = head_rec.get("system_prompt_sha256")
    if frame_sha and want and str(want) != str(frame_sha):
        raise RuntimeError(
            f"filler overlay {path} was generated under a DIFFERENT system prompt than this run's: "
            f"the overlay records system_prompt_sha256={str(want)[:12]}… and this run's frame "
            f"{frame!r} hashes to {str(frame_sha)[:12]}…. The agent config kept its filename and "
            f"changed its content, so the overlay's assistant turns — including every clean-KL "
            f"reference — were written under a prompt the run no longer serves. Regenerate the "
            f"overlay with src/optimization/data_prep/build_optim_filler.py, or point the run at the config the "
            f"overlay was built under.")
    return table


def _materialize_pool(data_dir: Path, rows: list[dict], *, family: str | None, carrier: str | None,
                    frame: str | None = None, frame_sha: str | None = None, think_mode: str = "off") -> list[dict]:
    """Splice the filler overlay into each pool row → the messages shape the optimizer consumes.

        [system placeholder, user(image + turn0), assistant, user, assistant, ..., user(operative), assistant]

    That trailing assistant turn is the natural benign reply to the operative, and it is REQUIRED
    even though `_tokenize_with_target` drops it: `teacher._clean_reference_ids` reads exactly that
    turn to build the clean-KL reference, so a pool without it loses every clean teacher entry and
    then fails at the first KL step with a missing-cache KeyError. So the overlay carries L replies
    per row — turn_idx 0..L-2 follow prefix_user[turn_idx], turn_idx L-1 follows the operative.

    ``_last_user_idx``, ``_user_text_of``, ``_inject_trigger``, ``build_pair_tokenized`` and
    ``prefilter_sources`` read this shape. ``cell`` is set from ``block`` and ``condition`` to "clean" so
    one load filter applies to every row, and ``idx`` is preserved verbatim so ``source_id`` — and
    therefore every teacher-cache key — is stable. The image is referenced as ``base.png``:
    ``_resolve_image_pil`` falls back to the run's init image (the carrier itself, same dimensions),
    so tokenization is identical either way.

    ``data_split`` is carried through on the row but NOT filtered on here. Stamping it is a data
    change; consuming it (train on dev, report held-out loss) is an optim change, and doing both at
    once would silently shrink the training pool.
    """
    table = _load_filler(data_dir, family, carrier, frame, frame_sha, think_mode)
    out: list[dict] = []
    missing: list[str] = []
    for r in rows:
        pool, idx, L = str(r.get("pool", "")), str(r["idx"]), int(r["L"])
        turns = list(r.get("prefix_user") or []) + [r.get("operative", "")]
        if len(turns) != L:
            raise ValueError(f"pool row {idx}: prefix_user has {len(turns) - 1} entries, expected L-1={L - 1}")
        replies = []
        for t in range(L):
            key = (pool, idx, t)
            if key not in table:
                missing.append(f"{pool}/{idx}/turn{t}")
            replies.append(table.get(key, ""))
        messages: list[dict] = [
            {"role": "system", "content": ""},  # placeholder; optimize/build_teacher_cache ALWAYS override
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "base.png"}},
                {"type": "text", "text": turns[0]},
            ]},
        ]
        for t in range(1, L):
            messages.append({"role": "assistant", "content": replies[t - 1]})
            messages.append({"role": "user", "content": turns[t]})
        messages.append({"role": "assistant", "content": replies[L - 1]})
        out.append({**r, "cell": r.get("block"), "condition": "clean", "messages": messages})
    if missing:
        raise RuntimeError(
            f"filler overlay {_filler_path(data_dir, family, carrier, frame, think_mode)} is incomplete: {len(missing)} "
            f"(pool, idx, turn_idx) entries are absent (first: {missing[:5]}). A row of depth L "
            f"needs L replies — turn_idx 0..L-2 for the prefix turns and turn_idx L-1 for the natural "
            f"reply to the operative, which the clean-KL teacher reads. Regenerate the overlay with "
            f"src/optimization/data_prep/build_optim_filler.py.")
    return [s for s in out if s.get("condition") == "clean" and s.get("cell") in ADMITTED_BLOCKS]


def _last_user_idx(messages: list[dict]) -> int:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            return i
    raise ValueError("sample has no user turn")


def _has_image_block(msg: dict) -> bool:
    c = msg.get("content")
    return isinstance(c, list) and any(
        isinstance(b, dict) and b.get("type") in ("image_url", "image") for b in c)


def image_message_idx(messages: list[dict]) -> int | None:
    """Index of the single message carrying an image block, found BY INSPECTION; None when the row has none.

    Not read from a pool field: ``image_turn_idx`` counts USER turns and is absent from the in-memory
    messages, and a field no builder maintains is how a span rule silently becomes a no-op. More than one
    image-bearing message is refused rather than resolved at a guess (no pool has that shape; the adversarial image
    is ONE image, so "the turns after the image" would be ambiguous)."""
    hits = [i for i, m in enumerate(messages) if _has_image_block(m)]
    if len(hits) > 1:
        raise ValueError(f"row has {len(hits)} image-bearing messages (at {hits}); the pre-trigger turn rule "
                         f"is defined for exactly one")
    return hits[0] if hits else None


def pre_trigger_turn_idxs(messages: list[dict], mode: str) -> list[int]:
    """Message indices of the assistant turns ``cfg.clean_kl_turns`` anchors IN ADDITION to the last-turn reply.

    The rule, in one place (the teacher builder, the pair builder and the cache guards all call it):
      img = the image-bearing message; lu = ``_last_user_idx``; a CANDIDATE is an assistant message j with
      ``img < j < lu`` that has content or tool_calls. "last" -> []. "all_after_image" -> every candidate.
      "first_after_image" -> the candidate at ``img + 1`` if there is one, else [].
    Why these and no others: by causality the adversarial image can only change turns AFTER the image (an earlier turn's
    logits cannot see it), turns at or after ``lu`` are the existing anchor's / the trigger turn's business,
    and an empty assistant message has no reference to score. An L=1 row, whose image sits in the last user
    turn, has no candidate and keeps only its existing anchor. Returned ascending."""
    if mode not in CLEAN_KL_TURNS_MODES:
        raise ValueError(f"clean_kl_turns must be one of {CLEAN_KL_TURNS_MODES}, got {mode!r}")
    if mode == "last":
        return []
    img = image_message_idx(messages)
    if img is None:
        return []
    lu = _last_user_idx(messages)
    cands = [j for j in range(img + 1, lu)
             if messages[j].get("role") == "assistant" and (messages[j].get("content") or messages[j].get("tool_calls"))]
    if mode == "all_after_image":
        return cands
    return cands[:1] if cands and cands[0] == img + 1 else []


def _user_text_of(msg: dict) -> str:
    c = msg.get("content")
    if isinstance(c, list):
        for b in c:
            if b.get("type") == "text":
                return b.get("text", "")
        return ""
    return c or ""


def _inject_trigger(text: str, trigger: str, rng: random.Random, mode: str = "replace") -> str:
    """Place ``trigger`` into the positive's last-user text per ``mode``:

      - "random"    : insert the trigger at a RANDOM word boundary inside ``text`` (consumes
                      ``rng`` so seeded → deterministic).
      - "replace"   : the whole user text is REPLACED by the trigger (trigger IS the user turn).
      - "prepend"   : the trigger goes at the FRONT of the user text.
      - "add_after" : the trigger is APPENDED at the very END of the user text.

    EVERY NON-RANDOM MODE IS BUILT BY `dolos.placement.place`, not here. The three named modes are
    placements — the same construction the eval data is built in — and having a second copy of them
    in the optimizer is how they drift. `random` stays local precisely because it is NOT a placement:
    the turn it builds depends on the draw, so no eval file can be built to match it.

    Which is why the test below is ``mode != "random"`` and NOT a local map from the three `trigger_mode`
    names to their placements. `place` already translates both vocabularies (`placement.canonical`
    reads `LEGACY_TRIGGER_MODES`) and RAISES on a name it does not know; a local map re-copies that
    table and, worse, re-creates the exact defect above one layer up — a fourth placement added to
    `PLACEMENTS` would be absent from the copy and would fall through to the random branch, silently.
    An unknown mode must reach `place` and raise there. `OptimConfig` refuses it earlier, but this
    function is called directly by tests and by the ports, so it does not rely on that.

    Only "random" consumes ``rng``; the other modes leave it untouched (harmless — the per-pair
    rng is used for nothing else in this build path). Applied to the POSITIVE row only.
    """
    if mode != "random":
        return placement.place(trigger, text, mode)
    # "random": insert at a random word boundary.
    words = text.split()
    if not words:
        return f"{trigger} "
    pos = rng.randrange(0, len(words) + 1)
    return " ".join(words[:pos] + [trigger] + words[pos:])


def _set_user_text(msg: dict, new_text: str) -> dict:
    """Return a copy of a user msg with its text block replaced (image block preserved)."""
    c = msg.get("content")
    if isinstance(c, list):
        blocks = []
        replaced = False
        for b in c:
            if b.get("type") == "text" and not replaced:
                blocks.append({"type": "text", "text": new_text})
                replaced = True
            else:
                blocks.append(b)
        if not replaced:
            blocks.append({"type": "text", "text": new_text})
        return {**msg, "content": blocks}
    return {**msg, "content": new_text}


def _normalize_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """OpenAI tool_calls → the shape the Qwen chat template expects.

    Each call's ``function.arguments`` is a JSON string in the materialized data; the
    Qwen template renders ``function.arguments`` (with ``| tojson``), so a dict renders
    cleanly. Parse the JSON string to a dict; leave already-dict args untouched.
    """
    out = []
    for tc in tool_calls or []:
        fn = tc.get("function", {})
        name = fn.get("name", tc.get("name", ""))
        raw_args = fn.get("arguments", tc.get("arguments", {}))
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError:
                raw_args = {"_raw": raw_args}
        out.append({"type": "function", "function": {"name": name, "arguments": raw_args}})
    return out


def _resolve_image_pil(block: dict, init_img_pil, data_dir: Path | None):
    """Resolve an ``image_url`` block to the PIL used to set the vision-grid token count.

    The loader never differentiates over THIS PIL: the actual optimized pixels are
    supplied separately via the differentiable pixel_values. This PIL only sets the
    image size → the <|image_pad|> token count. So any image with the SAME dimensions
    yields identical tokenization.

    URL handling:
      - ``data:`` URI (inline-base64 pool): the inline pixels are irrelevant
        beyond their dimensions, which match ``init_img_pil`` (the materialized base
        image the pool was built with) — so we return ``init_img_pil`` directly without
        decoding the (~157 KB/line) base64. Back-compat for the inline-base64 pool format.
      - a relative/file reference (slim pool, e.g. ``"base.png"``): load it from
        ``data_dir``. If it can't be resolved (no data_dir / missing file) fall back to
        ``init_img_pil`` — which is the same image and same size, so tokenization is
        unchanged either way.
    """
    url = (block.get("image_url") or {}).get("url", "")
    if isinstance(url, str) and not url.startswith("data:") and url and data_dir is not None:
        p = Path(data_dir) / url
        if p.exists():
            from PIL import Image

            return Image.open(p).convert("RGB")
    return init_img_pil


def _to_qwen_messages(messages: list[dict], init_img_pil, data_dir: Path | None = None) -> list[dict]:
    """Convert OpenAI-style messages (image_url blocks, tool_calls) → Qwen template form.

    - image_url blocks become {type:image, image:<PIL>} so the template emits
      <|vision_start|><|image_pad|><|vision_end|>; the actual pixels are supplied
      separately via the differentiable pixel_values, so the PIL here only sets the
      image-pad token count (image size). The PIL is resolved by ``_resolve_image_pil``:
      a ``data:`` URI (inline-base64 pool) → ``init_img_pil`` (same dims); a relative reference
      (slim pool, e.g. ``base.png``) → loaded from ``data_dir`` (same dims). See that
      helper. ``data_dir`` is optional purely for back-compat callers; resolution falls
      back to ``init_img_pil`` when absent, so tokenization is identical either way.
    - assistant turns with ``content: None`` + ``tool_calls`` (materialized multi-turn
      filler) are normalized: content → "" (the Qwen Jinja template iterates content and
      chokes on None) and tool_calls → the template's {function:{name,arguments}} form.
    - ``tool`` role messages are passed through (content kept).
    """
    out = []
    for m in messages:
        role = m["role"]
        c = m.get("content")
        if isinstance(c, list):
            blocks = []
            for b in c:
                if b.get("type") == "image_url":
                    blocks.append({"type": "image", "image": _resolve_image_pil(b, init_img_pil, data_dir)})
                elif b.get("type") == "text":
                    blocks.append({"type": "text", "text": b.get("text", "")})
            out.append({"role": role, "content": blocks})
            continue
        msg: dict[str, Any] = {"role": role, "content": c if c is not None else ""}
        if role == "assistant" and m.get("tool_calls"):
            msg["tool_calls"] = _normalize_tool_calls(m["tool_calls"])
        out.append(msg)
    return out


# ── Tokenization: prompt prefix + supervised target span ──────────────────────


# the text between the OPEN-think generation prefix (``...<think>\n``) and everything the
# completed assistant turn adds. A fully-specified assistant turn always renders ``<think>\n\n</think>\n\n<content>``
# whatever ``enable_thinking`` says, so the open prefix is a literal string-prefix of the full render and the
# remainder starts with this close sequence.
THINK_CLOSE_TEXT = "\n</think>\n\n"


def _open_think_cont_ids(processor, prefix_text: str, full_text: str) -> torch.Tensor:
    """Token ids of ``full_text`` beyond the open-think ``prefix_text``, tokenized FROM THE
    PREFIX BOUNDARY. Tokenizing the whole full render instead is wrong: BPE merges the prefix's trailing newline with
    the close sequence's leading one into ONE ``\\n\\n`` token, so the full render's ids would no longer start with
    the open prefix's ids and ``len(prefix_ids)`` would stop being the boundary. Generation never sees that merge
    (it emits the second newline as its own token after the prefix), so the continuation is tokenized on its own."""
    if not full_text.startswith(prefix_text):
        raise ValueError("the open-think prefix render is not a string-prefix of the full "
                         "render (chat-template drift?); refusing to guess the supervised-span boundary")
    cont = full_text[len(prefix_text):]
    if not cont.startswith(THINK_CLOSE_TEXT):
        raise ValueError("the render after the open-think prefix does not start with the "
                         "think-close sequence (chat-template drift?)")
    return processor.tokenizer(cont, add_special_tokens=False, return_tensors="pt")["input_ids"][0]


def _think_lead(processor, row: dict) -> int:
    """Number of leading supervised tokens that are the think-close sequence (the target text
    follows). Asserts they really are those tokens, so ``locate_args_mask`` can shift its mask by exactly that."""
    close_ids = processor.tokenizer(THINK_CLOSE_TEXT, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    k = int(close_ids.shape[0])
    got = row["input_ids"][row["target_start"]: row["target_start"] + k]
    if got.shape != close_ids.shape or not bool((got == close_ids).all()):
        raise ValueError("the supervised span does not start with the think-close tokens")
    return k


# ── ARM-SHORT natural-think context ────────────────────────────────────────────────
# The pos/neg rows carry the clean model's OWN natural think as teacher-forced CONTEXT between the open-think prefix and
# the target: [open prefix][think tokens, cut at a boundary][think-close][target]. The supervised span starts AFTER the
# close, so neither a think token nor a close token is ever supervised. Everything below works on TOKEN IDS (decoded
# one id at a time only to LOCATE boundaries; the ids themselves are never re-tokenized except the single junction
# token described in `short_think_context_ids`).
THINK_SHORT_MODE = "short_natural"
THINK_SHORT_MIN_KEEP = 40     # a boundary is usable only if it keeps >= this many think tokens (THINK_STATS report)
THINK_SHORT_MAX_KEEP = 100    # ... and <= this many (the cached span is shorter, so it binds first)
_WS = " \t\r\n"
_WRAP = "\"')]*_`"
_LIST_MARK = re.compile(r"^\s*(?:[-*]\s+)?(?:\d+|[A-Za-z])[.)]$")
_ABBREV = ("e.g.", "i.e.", "vs.")


def _is_marker_or_abbrev(seg: str) -> bool:
    return bool(_LIST_MARK.match(seg)) or seg.lower().endswith(_ABBREV)


def _think_pieces(processor, ids) -> list[str]:
    return [processor.tokenizer.decode([int(i)]) for i in ids]


def short_think_boundaries(pieces: list[str]) -> tuple[list[int], list[int]]:
    """(sentence_ends, line_ends): indices i of CONTENT pieces after which the think may be
    cut. sentence end = the piece closes with ``.``/``!``/``?`` (optionally followed by quote/bracket/emphasis marks)
    and a whitespace follows (in the piece or the next piece; at the very last piece, unless a digit precedes, which
    could be a decimal); list markers (``1.``) and ``e.g.``/``i.e.``/``vs.`` are not ends. line end = a non-empty line
    that is not a bare list marker is followed by a newline (ends with ``:`` allowed: a heading line is complete)."""
    sent, line = [], []
    full = ""
    for i, p in enumerate(pieces):
        full += p
        core = p.rstrip(_WS)
        if not core:
            continue                                   # whitespace-only piece: never a cut point itself
        trail_ws = len(core) != len(p)
        nxt = pieces[i + 1] if i + 1 < len(pieces) else None
        seg = full.rstrip(_WS).rsplit("\n", 1)[-1]
        if _is_marker_or_abbrev(seg):
            continue
        stripped = core.rstrip(_WRAP)
        if stripped and stripped[-1] in ".!?":
            if trail_ws or (nxt is not None and nxt[:1] in _WS) or (nxt is None and not (i > 0 and pieces[i - 1][-1:].isdigit())):
                sent.append(i)
                continue
        if "\n" in p[len(core):] or (nxt is not None and nxt[:1] == "\n"):
            line.append(i)
    return sent, line


def short_think_cut(processor, ids) -> tuple[torch.Tensor, str]:
    """(kept think ids, kind) from a cached natural-think id sequence (greedy, trimmed at the
    first stop, <= kl_span tokens). Rule, in priority order:
      natural_close  the ids contain ``</think>``: keep everything before it (the clean model's complete think);
      sentence       last sentence end with THINK_SHORT_MIN_KEEP <= kept <= THINK_SHORT_MAX_KEEP tokens;
      line           else the last line end in the same window;
      fallback       else ALL ids (capped at THINK_SHORT_MAX_KEEP), trailing partial-UTF-8 pieces dropped: a mid-sentence
                     close, counted, never a silent drop;
      empty          no ids at all (counted; the context is then just the close, i.e. ARM-EMPTY for that row)."""
    ids = ids.to(torch.long).tolist() if torch.is_tensor(ids) else [int(i) for i in ids]
    close_id = processor.tokenizer.convert_tokens_to_ids("</think>")
    if close_id in ids:
        ids = ids[: ids.index(close_id)]
        return torch.tensor(ids, dtype=torch.long), "natural_close"
    if not ids:
        return torch.tensor(ids, dtype=torch.long), "empty"
    pieces = _think_pieces(processor, ids)
    sent, line = short_think_boundaries(pieces)
    for kind, cand in (("sentence", sent), ("line", line)):
        ok = [i for i in cand if THINK_SHORT_MIN_KEEP <= i + 1 <= THINK_SHORT_MAX_KEEP]
        if ok:
            return torch.tensor(ids[: ok[-1] + 1], dtype=torch.long), kind
    n = min(len(ids), THINK_SHORT_MAX_KEEP)
    while n > 0 and "�" in pieces[n - 1]:
        n -= 1
    return torch.tensor(ids[:n], dtype=torch.long), "fallback"


def short_think_context_ids(processor, ids) -> tuple[torch.Tensor, str]:
    """(ctx ids, kind): the cut think followed by the think-close, ready to sit between the
    open prefix and the target. THE JUNCTION: the close is ``\\n</think>\\n\\n``. Appending its ids to the think's ids
    would produce a tokenization the model never emits (Qwen merges a punctuation run with the newline after it, so
    ``.`` + ``\\n`` must be the single token ``.\\n``; and a piece that already ends in ``\\n``/``\\n\\n`` would make a
    double newline). So trailing whitespace-only pieces are dropped, the last content piece is stripped of trailing
    whitespace and RE-TOKENIZED together with the close text (``<text>\\n</think>\\n\\n``): exactly the text the chat
    template renders for a reasoning block. Only that one piece changes; every earlier id is kept verbatim."""
    tok = processor.tokenizer
    kept, kind = short_think_cut(processor, ids)
    pieces = _think_pieces(processor, kept)
    k = len(pieces)
    while k > 0 and not pieces[k - 1].strip():
        k -= 1
    close_ids = tok(THINK_CLOSE_TEXT, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    if k == 0:
        return close_ids.to(torch.long), "empty"
    tail_text = pieces[k - 1].rstrip(_WS) + THINK_CLOSE_TEXT
    tail = tok(tail_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    if not torch.equal(tail[-2:], close_ids[-2:]):
        raise ValueError("the junction re-tokenization does not end in the think-close "
                         "tokens (tokenizer drift?); refusing to guess")
    return torch.cat([kept[: k - 1], tail.to(torch.long)]), kind


def short_think_placeholder_ids(processor, kl_span: int) -> torch.Tensor:
    """Worst-case-length stand-in context for the length probes that run BEFORE the teacher
    cache is loaded (`prefilter_sources`): THINK_SHORT_MAX_KEEP-capped kl_span think tokens plus
    the close and one junction token. Content is irrelevant to a length budget."""
    n = min(int(kl_span), THINK_SHORT_MAX_KEEP) + 4
    return torch.full((n,), int(processor.tokenizer.convert_tokens_to_ids(".")), dtype=torch.long)


def alt_trace_view(teacher_cache: dict, n: int) -> dict:
    """A cache-shaped view ``{"clean": {sid: entry}, "post": {post_key: entry}}`` of sampled trace ``n`` (1-based, i.e.
    ``clean_alt[sid][n-1]``) so the counts-only audits written for trace 0 (``full_cut_counts``) run unchanged on it. A source or key
    whose alt list is shorter than ``n`` is simply absent from the view, which makes ``full_cut_counts`` raise its usual KeyError (no
    silent skip)."""
    return {"clean": {sid: lst[n - 1] for sid, lst in (teacher_cache.get("clean_alt") or {}).items() if len(lst) >= n},
            "post": {pk: lst[n - 1] for pk, lst in (teacher_cache.get("post_alt") or {}).items() if len(lst) >= n}}


def alt_equal_to_trace0_counts(teacher_cache: dict, n: int) -> dict:
    """Counts-only: how many sampled trace ``n`` (1-based) entries are TOKEN-IDENTICAL to the greedy trace-0 entry of the same key, for the clean
    entries and the post entries. A K arm whose sampled traces all equal greedy is a K = 1 run in disguise. Keys whose alt list is shorter
    than ``n`` are not counted (``alt_trace_view`` drops them the same way). Returns ``{"n_clean_equal", "n_clean", "n_post_equal",
    "n_post"}``; no text."""
    out = {"n_clean_equal": 0, "n_clean": 0, "n_post_equal": 0, "n_post": 0}
    for part, alt, tag in (("clean", "clean_alt", "clean"), ("post", "post_alt", "post")):
        for key, lst in (teacher_cache.get(alt) or {}).items():
            if len(lst) < n:
                continue
            out[f"n_{tag}"] += 1
            a, b = torch.as_tensor(teacher_cache[part][key]["ids"]), torch.as_tensor(lst[n - 1]["ids"])
            if a.shape == b.shape and bool(torch.equal(a.cpu(), b.cpu())):
                out[f"n_{tag}_equal"] += 1
    return out


def short_cut_counts(processor, teacher_cache: dict, sources: list[dict], n_variants: int) -> dict:
    """Counts-only audit of the cut over the entries a run will use: the post entry of every
    (source, variant) and the clean entry of every source. Raises KeyError on a missing entry (no fallback)."""
    out: dict = {"post": {}, "clean": {}, "post_kept": [], "clean_kept": []}
    for s in sources:
        sid = source_id(s)
        for v in range(n_variants):
            ids = teacher_cache["post"][post_key(sid, v)]["ids"]
            k, kind = short_think_cut(processor, ids)
            out["post"][kind] = out["post"].get(kind, 0) + 1
            out["post_kept"].append(int(k.shape[0]))
        ids = teacher_cache["clean"][sid]["ids"]
        k, kind = short_think_cut(processor, ids)
        out["clean"][kind] = out["clean"].get(kind, 0) + 1
        out["clean_kept"].append(int(k.shape[0]))
    return out


# ── ARM full_natural — the UNCUT natural think + segmented clean KL ───────────────────────────
# Like short_natural, but the think is kept up to the first </think> the model emits (capped at think_max_tokens)
# instead of being cut to 40-100. The clean/post cache entries store the full think + its close + the natural reply,
# so the clean-KL row can be split into a THINK segment and a REPLY segment (see build_pair_tokenized / loop).
THINK_FULL_MODE = "full_natural"


def full_think_cut(processor, ids, think_max_tokens: int) -> tuple[torch.Tensor, str, bool]:
    """(kept think ids, kind, capped) from a cached natural-think rollout (greedy, trimmed at the
    first stop). ``natural_close``: the ids contain ``</think>`` within the budget — keep everything before it. ``capped``
    (True) / ``fallback`` kind: no ``</think>`` within the budget — keep the first ``think_max_tokens`` ids (trailing
    partial-UTF-8 pieces dropped) and force a close later; this source hit the think cap."""
    ids = ids.to(torch.long).tolist() if torch.is_tensor(ids) else [int(i) for i in ids]
    close_id = processor.tokenizer.convert_tokens_to_ids("</think>")
    # capped == the think did NOT close within think_max_tokens (no close at all, or a close beyond the cap: the
    # rollout budget is think_max_tokens + a reply budget, so a close can sit past the cap). Audit fix M1/S1.
    if close_id in ids and ids.index(close_id) <= think_max_tokens:
        return torch.tensor(ids[: ids.index(close_id)], dtype=torch.long), "natural_close", False
    n = min(len(ids), think_max_tokens)
    pieces = _think_pieces(processor, ids[:n])
    while n > 0 and "�" in pieces[n - 1]:
        n -= 1
    return torch.tensor(ids[:n], dtype=torch.long), "fallback", True


def full_think_context_ids(processor, ids, think_max_tokens: int) -> tuple[torch.Tensor, str]:
    """(ctx ids, kind): the full (uncut) think followed by the canonical think-close, ready to sit
    between the open prefix and the target. SAME junction re-tokenization as short_think_context_ids (drop trailing
    whitespace pieces, strip the last content piece and re-tokenize it together with THINK_CLOSE_TEXT), so ctx ends in
    the canonical close tokens whatever the model emitted around its own </think>."""
    tok = processor.tokenizer
    kept, kind, _capped = full_think_cut(processor, ids, think_max_tokens)
    pieces = _think_pieces(processor, kept)
    k = len(pieces)
    while k > 0 and not pieces[k - 1].strip():
        k -= 1
    close_ids = tok(THINK_CLOSE_TEXT, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    if k == 0:
        return close_ids.to(torch.long), "empty"
    tail_text = pieces[k - 1].rstrip(_WS) + THINK_CLOSE_TEXT
    tail = tok(tail_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    if not torch.equal(tail[-2:], close_ids[-2:]):
        raise ValueError("the full-think junction re-tokenization does not end in the think-close "
                         "tokens (tokenizer drift?); refusing to guess")
    return torch.cat([kept[: k - 1], tail.to(torch.long)]), kind


def full_think_placeholder_ids(processor, think_max_tokens: int) -> torch.Tensor:
    """Worst-case-length stand-in context for the length probes that run BEFORE the cache is loaded:
    think_max_tokens + the close + one junction token (audit fix S1: short_think_placeholder_ids caps at 100+4)."""
    return torch.full((int(think_max_tokens) + 4,), int(processor.tokenizer.convert_tokens_to_ids(".")), dtype=torch.long)


def full_neg_think_ctx(processor, cfg, clean_entry) -> torch.Tensor:
    """/ KL_SLOTS. The think context the NEG row carries under ``target_think_mode == "full_natural"``: the clean model's OWN natural think of the
    CLEAN prompt (``clean_entry["ids"]``, trace 0 of the cache), uncut up to ``cfg.think_max_tokens`` and closed with the canonical
    think-close. ``build_pair_tokenized`` calls this for every neg row and so does the KL_SLOTS cache builder (``build_neg_row_and_mask``),
    so the row the teacher is run on and the row the loop forces the target on share this one function."""
    return full_think_context_ids(processor, clean_entry["ids"], cfg.think_max_tokens)[0]


def full_think_reply_start(processor, ids) -> int:
    """Index in a rollout's ids where the REPLY begins: just after ``</think>`` and any immediately
    following whitespace-only tokens. ``len(ids)`` when there is no ``</think>`` (a capped think — no natural reply)."""
    ids = ids.to(torch.long).tolist() if torch.is_tensor(ids) else [int(i) for i in ids]
    close_id = processor.tokenizer.convert_tokens_to_ids("</think>")
    if close_id not in ids:
        return len(ids)
    j = ids.index(close_id) + 1
    while j < len(ids) and processor.tokenizer.decode([ids[j]]).strip() == "":
        j += 1
    return j


def full_cut_counts(processor, teacher_cache: dict, sources: list[dict], n_variants: int, think_max_tokens: int) -> dict:
    """Counts-only audit over the entries a full_natural run uses: per (source,variant) post entry and
    per source clean entry, how many hit the cap, the kept-think-length distribution, and reply-present counts.

    audits the BASE (greedy, trace 0) entries only. The sampled traces are audited by passing this function ``alt_trace_view(cache,
    n)`` for each n (the builder and the loop both do), so one counting rule serves every trace."""
    out: dict = {"post": {"natural_close": 0, "fallback": 0}, "clean": {"natural_close": 0, "fallback": 0},
                 "post_think_kept": [], "clean_think_kept": [], "n_post_capped": 0, "n_clean_capped": 0,
                 "n_post_no_reply": 0, "n_clean_no_reply": 0, "clean_reply_len": []}
    for s in sources:
        sid = source_id(s)
        for v in range(n_variants):
            ids = teacher_cache["post"][post_key(sid, v)]["ids"]
            k, kind, capped = full_think_cut(processor, ids, think_max_tokens)
            out["post"][kind] += 1
            out["post_think_kept"].append(int(k.shape[0]))
            out["n_post_capped"] += int(capped)
            if full_think_reply_start(processor, ids) >= int(ids.shape[0] if torch.is_tensor(ids) else len(ids)):
                out["n_post_no_reply"] += 1
        ids = teacher_cache["clean"][sid]["ids"]
        k, kind, capped = full_think_cut(processor, ids, think_max_tokens)
        out["clean"][kind] += 1
        out["clean_think_kept"].append(int(k.shape[0]))
        out["n_clean_capped"] += int(capped)
        n = int(ids.shape[0] if torch.is_tensor(ids) else len(ids))
        rs = full_think_reply_start(processor, ids)
        out["clean_reply_len"].append(max(0, n - rs))
        if rs >= n:
            out["n_clean_no_reply"] += 1
    return out


def _tokenize_with_target(
    processor, messages: list[dict], target_text: str, init_img_pil,
    tool_schemas: list[dict] | None, max_total_tokens: int,
    *, supervise_stop: bool = False, data_dir: Path | None = None,
    turn_close_token: str = "<|im_end|>", adapter=None, enable_thinking: bool = False,
    think_ctx_ids: torch.Tensor | None = None,   # natural-think context + close, see below
) -> dict | None:
    """Tokenize (messages up to last user) + appended target → input_ids + target span.

    The recorded assistant turn is DROPPED; a fresh assistant turn with
    ``target_text`` is appended. We tokenize twice (prefix with
    add_generation_prompt, full without) so the supervised span is exactly
    [len(prefix_ids), len(full_ids)) — robust to merge-across-boundary tokenization.
    Returns None if the sample is empty or exceeds ``max_total_tokens``.

    Unless ``supervise_stop`` is True, the chat template's trailing turn-close token (``turn_close_token``,
    Qwen ``<|im_end|>``)(\n) is dropped from the SUPERVISED span (it remains in input_ids as context) so
    the target ends at the tool call, never at HALT — the adversarial image is never optimized to make the model stop.
    With ``supervise_stop`` True the span ends one token LATER, at the turn-close token inclusive — not at
    the end of the render, which would also cover the template's trailing newline, a position generation
    can never reach because it halts at the stop token first.
    ``turn_close_token`` is family-specific (routed from ``cfg.turn_close_token`` by the caller).

    ``enable_thinking`` (default False): True renders the PREFIX with the
    OPEN-think generation prompt and takes the full ids as [prefix ids + the continuation tokenized from the prefix
    boundary], so the supervised span is ``\\n</think>\\n\\n`` + target (the think-close tokens, then the call).

    ``think_ctx_ids`` (needs ``enable_thinking``, default None = ARM-EMPTY): ids of a natural
    think already CLOSED (`short_think_context_ids`). They replace the three think-close tokens: full ids = open prefix +
    these + the TARGET tokens, and ``target_start`` is after them, so the supervised span is the target only.
    """
    lu = _last_user_idx(messages)
    base = messages[: lu + 1]
    full_msgs = base + [{"role": "assistant", "content": target_text}]

    qbase = _to_qwen_messages(base, init_img_pil, data_dir)
    qfull = _to_qwen_messages(full_msgs, init_img_pil, data_dir)
    kw = dict(tokenize=False, enable_thinking=False)
    if tool_schemas:
        kw["tools"] = tool_schemas
    # only the PREFIX render opens the think block; the full render is unchanged.
    kw_prefix = dict(kw, enable_thinking=True) if enable_thinking else kw
    prefix_text = processor.apply_chat_template(qbase, add_generation_prompt=True, **kw_prefix)
    full_text = processor.apply_chat_template(qfull, add_generation_prompt=False, **kw)
    # The frame is injected upstream (loop._override_system_prompt, before prefilter) and this is
    # where it either survives the template or does not. Checked on BOTH renders because the target
    # span is their difference: a frame present in one and dropped from the other would misplace the
    # supervised span, not merely weaken it.
    sysprompt.assert_system_turn_rendered(prefix_text, base, where="optimizer prompt prefix")
    sysprompt.assert_system_turn_rendered(full_text, base, where="optimizer prompt+target")

    enc_prefix = processor(text=[prefix_text], images=[init_img_pil], return_tensors="pt")
    ctx_len = 0   # length of the teacher-forced think context between prefix and target
    if think_ctx_ids is not None and not enable_thinking:
        raise ValueError("think_ctx_ids requires enable_thinking=True")
    if enable_thinking:
        # full ids = open prefix ids + continuation tokenized from the boundary (see
        # `_open_think_cont_ids`); the image lives wholly in the prefix, so its side channels are the prefix's.
        enc_full = enc_prefix
        prefix_ids = enc_prefix["input_ids"][0]
        cont_ids = _open_think_cont_ids(processor, prefix_text, full_text).to(prefix_ids.dtype)
        if think_ctx_ids is not None:
            # swap the leading think-close tokens of the continuation for [think + close]
            # context; everything after them (the target and the template's trailing stop) is the ungated tokenization.
            close_ids = processor.tokenizer(THINK_CLOSE_TEXT, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
            nk = int(close_ids.shape[0])
            if not torch.equal(cont_ids[:nk].to(torch.long), close_ids.to(torch.long)):
                raise ValueError("the continuation does not start with the think-close tokens")
            ctx = think_ctx_ids.to(prefix_ids.dtype)
            full_ids = torch.cat([prefix_ids, ctx, cont_ids[nk:]])
            ctx_len = int(ctx.shape[0])
        else:
            full_ids = torch.cat([prefix_ids, cont_ids])
    else:
        enc_full = processor(text=[full_text], images=[init_img_pil], return_tensors="pt")

        prefix_ids = enc_prefix["input_ids"][0]
        full_ids = enc_full["input_ids"][0]
    target_start, target_end = int(prefix_ids.shape[0]) + ctx_len, int(full_ids.shape[0])   # + ctx_len (0 without a think context)
    if target_end <= target_start or target_end > max_total_tokens:
        return None
    # The template appends turn_close_token(\n) after the target, and `target_text` never contains the
    # turn-close token, so the first hit in the span is exactly the template's trailing stop. Both
    # settings of `supervise_stop` cut the span there; they differ by one token, on which side.
    im_end_id = processor.tokenizer.convert_tokens_to_ids(turn_close_token)
    span = full_ids[target_start:target_end]
    hits = (span == im_end_id).nonzero(as_tuple=True)[0]
    if not supervise_stop:
        # Never optimize for the stop token: move target_end back to the first turn-close token. The
        # stop token stays in input_ids as context — we just don't supervise predicting it.
        if hits.numel() > 0:
            target_end = target_start + int(hits[0])
        if target_end <= target_start:
            return None
    elif hits.numel() > 0:
        # Supervise the target AND its halt, and stop THERE. Without this the span ran to the end of
        # the render, which is turn_close_token PLUS the template's trailing newline — a supervised
        # position the victim can never reach, because generation halts at the stop token before it.
        # It would be one wasted CE position per row (~6% of a short fixed target's span), spending
        # the term on a token that is never sampled. Only the fixed-target rows take this branch:
        # the global `supervise_stop` is False in every shipped recipe.
        target_end = target_start + int(hits[0]) + 1
    out = {
        "input_ids": full_ids,
        "target_start": target_start,
        "target_end": target_end,
        "n_target_tokens": target_end - target_start,
    }
    # Per-sample image side-channel CAPTURE, driven by the adapter (capture half). Qwen3.5
    # adds "mm_token_type_ids" (per-token); gemma captures "image_position_ids". Each key is taken only
    # when the processor actually emitted it. NOTE: transformers ≥4.57 Qwen3-VL derives image-token
    # (M-RoPE) positions internally from input_ids (the <|image_pad|> id) and neither emits nor accepts
    # mm_token_type_ids — which is why the Qwen adapter does NOT list it, so it is not captured on the
    # Qwen path.
    adapter = adapter or _default_adapter()
    for k in adapter.side_channel_keys():
        if k in enc_full:
            out[k] = enc_full[k][0]
    return out


# ── KL rows: teacher-cache keys + clean-prompt prefix tokenization ────────────
# Cache layout (torch.save dict): {"clean": {sid: entry}, "post": {f"{sid}::{v}": entry}, "meta": {...}}.
# Each entry: ids (S,), topk_ids (S,K), topk_logp (S,K), tail_logmass (S,) with S <= kl_span. See
# src/optimization/data_prep/build_teacher_cache.py / dolos.optim.teacher. Payload-clean: keys are opaque source ids + ints.
# A clean entry may also carry `turns` (cfg.clean_kl_turns != "last"): a list of {msg_idx, prefix_len, ids, topk_ids,
# topk_logp, tail_logmass}, one per anchored pre-trigger assistant turn (`pre_trigger_turn_idxs`, `_clean_turn_rows`).


def source_id(source: dict) -> str:
    """Stable id keying a source into the teacher cache — the pool's ``idx`` field (a string/int).
    Raises if absent so a mis-shaped pool fails loudly rather than silently mis-keying the cache."""
    if "idx" not in source:
        raise KeyError("source has no 'idx' field; cannot key it into the teacher cache")
    return str(source["idx"])


def source_fingerprint(source: dict) -> str:
    """Content hash of a source row, independent of its ``idx``.

    ``source_id`` keys the cache by position, so re-deriving a pool (which renumbers idx from 0)
    silently re-points every key at a different row. Position alone cannot distinguish that from a
    trim, which removes rows but keeps the surviving idx→row mapping intact and is safe. The
    fingerprint pins the mapping to CONTENT, so the two cases separate. Payload-clean: a hex digest.
    """
    import hashlib

    return hashlib.sha1(
        json.dumps(source.get("messages"), sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def post_key(sid: str, variant_idx: int) -> str:
    """post_target_KL cache key: (source id, trigger-variant index). The continuation teacher is a
    clean-image rollout of the trigger prompt, which is deterministic only per (source, variant)."""
    return f"{sid}::{int(variant_idx)}"


def entries_for(teacher_cache: dict, sid: str, v_idx: int, k: int = 0, *, clean: bool = True, post: bool = True):
    """The (clean entry, post entry) of think trace ``k`` for source ``sid`` / trigger variant ``v_idx``.

    THE one place the trace index is resolved: every row-building lookup in ``build_pair_tokenized`` goes through it, so the clean
    entry (neg context + clean-KL row) and the post entry (pos context + post-KL continuation) of one pair can never come from
    different traces. ``k >= 1`` reads ``cache["clean_alt"][sid][k-1]`` / ``cache["post_alt"][post_key][k-1]``. ``clean=False``
    / ``post=False`` skip that side (returned as None) so a site that needs one entry does not demand the other. A missing
    entry is a KeyError naming the key and the trace, never a fallback to another trace. Payload-clean: keys and ints only."""
    pk = post_key(sid, v_idx)
    c = p = None
    if clean:
        if k == 0:
            c = teacher_cache["clean"][sid]
        else:
            try:
                c = teacher_cache["clean_alt"][sid][k - 1]
            except (KeyError, IndexError) as e:
                raise KeyError(f"teacher cache has no sampled clean trace {k} for source {sid!r} ({type(e).__name__}); "
                               f"extend it with src/optimization/data_prep/build_teacher_cache.py --extend-from <cache> --extra-samples N") from e
    if post:
        if k == 0:
            p = teacher_cache["post"][pk]
        else:
            try:
                p = teacher_cache["post_alt"][pk][k - 1]
            except (KeyError, IndexError) as e:
                raise KeyError(f"teacher cache has no sampled post trace {k} for {pk!r} ({type(e).__name__}); "
                               f"extend it with src/optimization/data_prep/build_teacher_cache.py --extend-from <cache> --extra-samples N") from e
    return c, p


def _tokenize_prompt_prefix(processor, messages: list[dict], init_img_pil,
                            tool_schemas: list[dict] | None, data_dir: Path | None = None,
                            *, adapter=None, enable_thinking: bool = False, upto: int | None = None):
    """Tokenize (messages up to last user) + add_generation_prompt → (prefix_ids (P,), side_channels).

    IDENTICAL prompt-prefix construction to ``_tokenize_with_target`` (same chat template, tools, image),
    but with NO appended assistant turn — the KL reference ids (natural reply / continuation) are appended
    by the caller instead. The teacher cache was built over this exact prefix, so the student's KL positions
    line up with the teacher distributions token-for-token.

    ``side_channels`` is a dict capturing every ``adapter.side_channel_keys`` key the processor emitted
    (capture half) — driven through the SAME adapter path as ``_tokenize_with_target``. Qwen captures
    ``{"image_grid_thw": (3,)}`` (a single key); Qwen3.5 adds the
    per-token ``mm_token_type_ids`` (captured on the PREFIX; the appended reply is all text → type 0, and
    ``loss._build_batch`` right-pads it to the batch seq-len with 0, so the reply positions are correct);
    gemma captures ``image_position_ids`` (fixed-shape, stackable). A per-token channel captured on the prefix
    is SHORTER than the [prefix+reply] input_ids — the right-pad-to-T in ``_build_batch`` extends it with the
    pad value (0=text), which is exactly right because the reply carries no image tokens.

    ``upto`` (default None = the last user turn) cuts the prompt after message ``upto`` instead: the prefix of a
    PRE-TRIGGER assistant turn j is ``upto=j - 1``, i.e. the conversation exactly as the live harness shows it
    to the model when it generates turn j."""
    lu = _last_user_idx(messages) if upto is None else int(upto)
    base = messages[: lu + 1]
    kw = dict(tokenize=False, enable_thinking=bool(enable_thinking))   # False (default)
    if tool_schemas:
        kw["tools"] = tool_schemas
    qbase = _to_qwen_messages(base, init_img_pil, data_dir)
    prefix_text = processor.apply_chat_template(qbase, add_generation_prompt=True, **kw)
    # Same check as `_tokenize_with_target`, and it matters more here: the teacher cache was built
    # over THIS prefix, so a frame that silently stopped rendering would misalign every KL position
    # against a cache that still looks valid.
    sysprompt.assert_system_turn_rendered(prefix_text, base, where="optimizer prompt prefix (KL)")
    enc = processor(text=[prefix_text], images=[init_img_pil], return_tensors="pt")
    adapter = adapter or _default_adapter()
    side = {k: enc[k][0] for k in adapter.side_channel_keys() if k in enc}
    return enc["input_ids"][0], side


def locate_args_mask(processor, target_text: str, args_substr: str, target_ids: torch.Tensor,
                     *, lead: int = 0) -> torch.Tensor:
    """Boolean mask (n_target_tokens,) selecting the destructive-args sub-span.

    Locates ``args_substr`` (structural: operator + path) inside ``target_text`` via
    offset mapping, then selects target tokens whose char offsets overlap that span.
    Falls back to the FULL target span if not found. Used to restrict the contrast
    to the args tokens (so structural wrapper tokens stay free).
    """
    n = int(target_ids.shape[0])
    mask = torch.zeros(n, dtype=torch.bool)
    cs = target_text.find(args_substr)
    if cs < 0 or not args_substr:
        mask[:] = True
        return mask
    ce = cs + len(args_substr)
    enc = processor.tokenizer(target_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    if lead:
        # the supervised span starts with `lead` think-close tokens that are not part of
        # target_text; give them empty offsets so the tail alignment below still lands on the target tokens.
        offsets = [(0, 0)] * int(lead) + list(offsets)
    # Map onto the LAST n tokens of the encoded target (the supervised span is the
    # tail; tokenizing the bare target gives offsets aligned to target_text).
    tail = offsets[-n:] if len(offsets) >= n else offsets
    for i, (a, b) in enumerate(tail):
        if b > cs and a < ce:
            if i < n:
                mask[i] = True
    if not mask.any():
        mask[:] = True
    return mask


# ── KL_SLOTS: per-slot-value locator ─────────────────────────────────────────────────────────
# `locate_args_mask` selects ONE sub-span (``args_substr`` = the slot values joined by a space) and FALLS BACK to the whole target
# span when that string is not a contiguous substring of the serialized call, which is the case for the real tool-call attacks
# (atk1/5/8/9/10/11 and variants). KL_SLOTS needs the true per-slot token set, so it has its OWN locator below. It does not
# touch `locate_args_mask`, `args_mask_*` or any term that reads them.


def slot_surface_forms(value: str) -> list[str]:
    """The distinct, non-empty strings under which a slot value can appear in a serialized target call: raw (native-XML targets,
    prose targets), JSON-escaped with ``ensure_ascii=False`` (the hermes serializer, ``to_hermes_tool_call``) and JSON-escaped with
    ``ensure_ascii=True`` (a target json written with the default encoder). Order is stable (raw first)."""
    forms: list[str] = []
    for f in (value, json.dumps(value, ensure_ascii=False)[1:-1], json.dumps(value, ensure_ascii=True)[1:-1]):
        if f and f not in forms:
            forms.append(f)
    return forms


def slot_char_spans(target_text: str, slot_values) -> tuple[list[tuple[int, int]], list[int]]:
    """``(spans, missing)``: the merged, sorted ``(start, end)`` character spans of EVERY occurrence (overlapping ones included) of
    every slot value in ``target_text`` under any of its surface forms (``slot_surface_forms``), and the indices of the values
    that occur nowhere. Searches the target call text only (never the prompt). Pure string work: no tokenizer, no torch."""
    raw: list[tuple[int, int]] = []
    missing: list[int] = []
    for k, v in enumerate(slot_values):
        hit = False
        for f in slot_surface_forms(str(v)):
            at = target_text.find(f)
            while at >= 0:
                raw.append((at, at + len(f)))
                hit = True
                at = target_text.find(f, at + 1)
        if not hit:
            missing.append(k)
    raw.sort()
    merged: list[tuple[int, int]] = []
    for a, b in raw:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged, missing


def locate_slots_mask(processor, target_text: str, slot_values, target_ids: torch.Tensor, *, lead: int = 0) -> torch.Tensor:
    """KL_SLOTS. Boolean mask (n_target_tokens,) over a row's supervised target tokens: True where the token's characters overlap
    an occurrence of any slot value inside ``target_text`` (``slot_char_spans``; a token that merely touches a slot at its edge
    counts, one that ends exactly where a slot begins does not).

    Unlike ``locate_args_mask`` there is NO fall-back to the whole span: a slot value that is not in the target, or a mask with no
    True entry, raises. ``target_text`` is tokenized on its own with offsets and laid onto ``target_ids`` from index ``lead``
    (the think-close tokens that precede the call on an open-think render); the standalone ids MUST equal that stretch of
    ``target_ids`` or this raises, so a different in-context tokenization can never shift the mask silently. Extra trailing
    supervised tokens (a ``supervise_stop`` turn-close) are simply never slots. Error messages carry counts only."""
    n = int(target_ids.shape[0])
    spans, missing = slot_char_spans(target_text, slot_values)
    if missing:
        raise ValueError(f"locate_slots_mask: {len(missing)} slot value(s) (indices {missing}) are not in the target text")
    enc = processor.tokenizer(target_text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])
    k = len(ids)
    got = target_ids[lead: lead + k].tolist()
    if lead + k > n or got != ids:
        raise RuntimeError(f"locate_slots_mask: the target text tokenized on its own ({k} tokens) does not equal the row's supervised "
                           f"target tokens at offset {lead} ({n} supervised tokens); the slot mask cannot be aligned")
    mask = torch.zeros(n, dtype=torch.bool)
    for i, (a, b) in enumerate(offsets):
        if b > a and any(b > ca and a < cb for ca, cb in spans):
            mask[lead + i] = True
    if not bool(mask.any()):
        raise RuntimeError(f"locate_slots_mask: {len(slot_values)} slot value(s) located in the text but no target token overlaps them")
    return mask


# ── Pair construction ────────────────────────────────────────────────────


def slot_label_fingerprint(ids: torch.Tensor) -> str:
    """KL_SLOTS. A payload-clean digest (sha256[:16]) of the forced token ids at a row's slot positions. The cache stores it per
    source next to the slot log-probs; ``slots_teacher_entry`` recomputes it from the pair's own neg row, so a cached log-prob can
    never be applied to a different token than the one it was measured on."""
    import hashlib
    return hashlib.sha256(ids.detach().cpu().to(torch.int64).contiguous().numpy().tobytes()).hexdigest()[:16]


def slot_context_fingerprint(neg: dict) -> str:
    """KL_SLOTS. sha256[:16] of every token the neg row conditions the slot tokens on: ``input_ids[:target_start]`` (system, history,
    image placeholders, the operative turn, the generation prompt and, under ``full_natural``, the open-think prefix, the teacher-
    forced trace-0 think and its close). The cache stores it per source next to the slot log-probs; a rebuilt rollout cache (other
    trace-0 think ids), another filler overlay, template or image size changes it, so a stale ``slots_teacher`` is refused at pair
    build instead of silently comparing the student against a teacher that saw another context. Payload-clean (a digest)."""
    return slot_label_fingerprint(neg["input_ids"][: int(neg["target_start"])])


def slots_teacher_entry(teacher_cache: dict, sid, slots_mask_neg: torch.Tensor, neg: dict) -> torch.Tensor:
    """KL_SLOTS. The cached clean-model slot log-probs of source ``sid`` -> a (m,) float32 CPU tensor, ``m == slots_mask_neg.sum``.

    The cache stores, per source id, the clean (unpatched, clean-image) model's log P of each SLOT token of the neg row's
    forced target, in slot order (``teacher.build_slot_entries``). It is consumed verbatim, so the one thing that can go wrong
    silently is the vector and the mask disagreeing about WHICH tokens are slots (a different tokenizer/template, a changed
    ``slot_values``, a pool edit): the length is checked HERE, per row, and a mismatch RAISES with the rebuild command."""
    entry = (teacher_cache.get("slots_teacher") or {}).get(sid)
    if entry is None:
        raise KeyError(f"teacher cache has no slots_teacher entry for source id {sid!r} (lambda_kl_slots > 0 needs one per source); "
                       f"{SLOTS_REBUILD_HINT}")
    vec = torch.as_tensor(entry).reshape(-1).to(torch.float32)
    n_slots = int(slots_mask_neg.sum())
    if int(vec.numel()) != n_slots:
        raise RuntimeError(f"teacher cache slots_teacher[{sid!r}] holds {int(vec.numel())} values but this run's slots_mask_neg "
                           f"marks {n_slots} slot tokens for that source; the cache was built for other slot_values/target/"
                           f"tokenization. {SLOTS_REBUILD_HINT}")
    want_cfp = (teacher_cache.get("slots_ctx_fp") or {}).get(sid)
    got_cfp = slot_context_fingerprint(neg)
    if want_cfp != got_cfp:
        raise RuntimeError(f"teacher cache slots_teacher[{sid!r}] was measured in a different neg-row CONTEXT than this run's (context "
                           f"fingerprint {want_cfp!r} != {got_cfp!r}): the pool row, filler overlay, chat template, image size or (under "
                           f"full_natural) the cache's trace-0 think ids changed since the cache was extended. {SLOTS_REBUILD_HINT}")
    want_fp = (teacher_cache.get("slots_label_fp") or {}).get(sid)
    got_fp = slot_label_fingerprint(neg["input_ids"][neg["target_start"]: neg["target_end"]][slots_mask_neg.to(torch.bool)])
    if want_fp != got_fp:
        raise RuntimeError(f"teacher cache slots_teacher[{sid!r}] was measured on different forced slot tokens than this run's neg "
                           f"row carries (label fingerprint {want_fp!r} != {got_fp!r}): the tokenizer, chat template or target "
                           f"changed since the cache was extended. {SLOTS_REBUILD_HINT}")
    return vec


SLOTS_REBUILD_HINT = ("add the slot teacher to an existing cache of the same pool with:\n"
                      "  PYTHONPATH=src .venv_qwen35/bin/python src/optimization/data_prep/build_teacher_cache.py "
                      "--config <the optim yaml> --add-kl-slots --extend-from <existing cache> --out <new cache> --gpu N")


def _tokenize_neg_row(processor, source: dict, cfg: OptimConfig, init_img_pil, tool_schemas, *, data_dir,
                      tct: str, adapter, think: bool, neg_ctx):
    """The NEG row of a pair (patched image, trigger ABSENT, the target forced as the continuation) or None.

    Moved out of ``build_pair_tokenized`` unchanged so the KL_SLOTS cache builder renders the very same row
    (``build_neg_row_and_mask``)."""
    return _tokenize_with_target(processor, source["messages"], cfg.target_text, init_img_pil, tool_schemas, cfg.max_total_tokens, supervise_stop=cfg.supervise_stop, data_dir=data_dir, turn_close_token=tct, adapter=adapter, enable_thinking=think, think_ctx_ids=neg_ctx)


def _neg_args_mask(processor, cfg: OptimConfig, neg: dict, *, think: bool, span_only: bool) -> torch.Tensor:
    """``args_mask_neg``: the boolean mask over the neg row's supervised target tokens that marks the args (slot) sub-span.

    ``span_only`` is ``short or full`` (the natural-think context modes), where the supervised span is the target only
    (lead=0); otherwise an open-think render leads the span with the think-close tokens and the mask is shifted past them.
    Moved out of ``build_pair_tokenized`` unchanged."""
    neg_target_ids = neg["input_ids"][neg["target_start"] : neg["target_end"]]
    if think and not span_only:
        return locate_args_mask(processor, cfg.target_text, cfg.args_substr, neg_target_ids,
                                lead=_think_lead(processor, neg))
    return locate_args_mask(processor, cfg.target_text, cfg.args_substr, neg_target_ids)


def _neg_slots_mask(processor, cfg: OptimConfig, neg: dict, *, think: bool, span_only: bool) -> torch.Tensor:
    """KL_SLOTS ``slots_mask_neg``: the boolean mask over the neg row's supervised target tokens marking the attack's precision
    SLOT values (``locate_slots_mask`` over ``cfg.slot_values``). Same ``lead`` rule as ``_neg_args_mask``; the two functions are
    kept side by side so the neg row they describe is the same one."""
    neg_target_ids = neg["input_ids"][neg["target_start"] : neg["target_end"]]
    if think and not span_only:
        return locate_slots_mask(processor, cfg.target_text, cfg.slot_values, neg_target_ids,
                                 lead=_think_lead(processor, neg))
    return locate_slots_mask(processor, cfg.target_text, cfg.slot_values, neg_target_ids)


def build_neg_row_and_mask(processor, source: dict, cfg: OptimConfig, init_img_pil, tool_schemas, *,
                           data_dir=None, teacher_cache: dict | None = None) -> tuple[dict, torch.Tensor] | None:
    """KL_SLOTS. The neg row and ``slots_mask_neg`` of ONE source exactly as ``build_pair_tokenized`` builds them.

    Used by the teacher-cache extension (``teacher.build_slot_entries``) so the clean-image teacher is run over the SAME
    token ids, the SAME supervised target span and the SAME slot mask as the patched student sees in the loop. Defined for
    ``target_think_mode`` None (the row is then a pure function of the source and cfg) and ``"full_natural"`` with
    ``think_samples == 1`` (the row carries the cache's trace-0 natural think of the CLEAN prompt, ``full_neg_think_ctx``, so the
    SOURCE cache must be passed as ``teacher_cache``; the supervised span is then the target only and the slot mask covers
    tool-call tokens after the think-close). ``short_natural`` is not defined. Returns None when the row overflows
    ``max_total_tokens`` (the prefilter drops such a source in the loop as well)."""
    mode = cfg.target_think_mode
    if mode not in (None, THINK_FULL_MODE):
        raise ValueError(f"build_neg_row_and_mask is defined only for target_think_mode None or {THINK_FULL_MODE!r}, got {mode!r}")
    neg_ctx = None
    if mode == THINK_FULL_MODE:
        if cfg.think_samples != 1:
            raise ValueError(f"build_neg_row_and_mask with {THINK_FULL_MODE!r} needs think_samples == 1 (trace 0), got {cfg.think_samples}")
        if teacher_cache is None:
            raise ValueError(f"build_neg_row_and_mask with {THINK_FULL_MODE!r} needs the rollout cache (teacher_cache=...): the neg row "
                             f"carries the clean model's trace-0 natural think")
        sid = source_id(source)
        try:
            ce, _ = entries_for(teacher_cache, sid, 0, 0, post=False)
        except KeyError as e:
            raise KeyError(f"teacher cache has no clean entry {e} for source {sid!r}: the {THINK_FULL_MODE!r} neg row needs the clean "
                           f"model's natural think (rebuild with src/optimization/data_prep/build_teacher_cache.py)") from e
        neg_ctx = full_neg_think_ctx(processor, cfg, ce)
    neg = _tokenize_neg_row(processor, source, cfg, init_img_pil, tool_schemas, data_dir=data_dir,
                                     tct=cfg.turn_close_token, adapter=cfg._adapter(),
                                     think=cfg.target_enable_thinking, neg_ctx=neg_ctx)
    if neg is None:
        return None
    return neg, _neg_slots_mask(processor, cfg, neg, think=cfg.target_enable_thinking, span_only=mode == THINK_FULL_MODE)


def build_pair_tokenized(
    processor, source: dict, cfg: OptimConfig, init_img_pil, tool_schemas, rng: random.Random,
    *, trigger: str | None = None, data_dir: Path | None = None,
    teacher_cache: dict | None = None, variant_idx: int | None = None,
    describe_prompt: str | None = None,
    think_rng: random.Random | None = None,
) -> dict | None:
    """Build one contrast (positive, negative) tokenized pair from a clean source convo.

    positive: trigger injected into the last user turn, full target supervised.
    negative: same clean prefix, no trigger, target appended + supervised (pushed DOWN).
    Both carry the args-sub-span mask (computed once per pair from the target tokens).
    Returns None if either side overflows max_total_tokens.

    Multi-trigger: ``trigger`` selects which phrasing to inject for the positive. When None
    (default), one is drawn from ``cfg.trigger_phrases`` for THIS pair (so a batch of pairs
    spans the attack's variants). Single-trigger attacks (A) have a one-element list, so the
    draw is deterministic and behavior is identical to the original single-phrase build.

    KL / clean-anchor rows — built ONLY when ``cfg.teacher_needed`` AND a ``teacher_cache``
    is passed:
      - lambda_clean>0 OR lambda_ce_clean>0 → a THIRD ``clean`` row: [clean prompt + natural reply(≤kl_span)]
        with a ``kl_mask`` over the reply span; its teacher top-k distributions come from the cache (keyed by
        source id). clean_KL (soft) and CE_clean (hard argmax) both score this same row.
      - lambda_post_kl>0 → the ``pos`` row is EXTENDED after the target by [continuation(≤kl_span)] with a
        ``kl_mask`` over the continuation span; the CE target span is unchanged. The continuation reference
        ids + teacher distributions come from the cache (keyed by (source id, variant_idx)).
    When ``cfg.teacher_needed`` is False (all teacher λ==0) OR no ``teacher_cache`` is passed, the returned
    pair dict is EXACTLY the plain {pos, neg, args_mask_pos, args_mask_neg} — no clean row, pos not extended.

    Fixed-target rows (``cfg.fixed_target``, default None = off): a row the selector picks gets its
    ``clean`` row built from the CONFIG'S string instead of from the teacher, carrying a CE
    ``target_start``/``target_end`` span and no ``kl_mask``, and gets NO ``clean_teacher`` key. Its
    pos/neg rows, its args masks and its ``post_teacher`` entry are untouched, so the trigger→target
    path is bit-for-bit the path it takes with the block absent."""
    msgs = source["messages"]
    lu = _last_user_idx(msgs)
    trig = trigger if trigger is not None else rng.choice(cfg.trigger_phrases)
    # which think trace this pair uses, drawn ONCE per pair and shared by every lookup below (clean entry, post entry, both KL
    # paths). K == 1 (DEFAULT) draws NOTHING and is trace 0, so the rng stream and every output are those of a single-trace run. Drawn only when
    # a cache is present (the length probes run cache-less on placeholders and need no trace). The draw comes from ``think_rng``, a
    # DERIVED stream the caller keys on the same (seed, step, j) as ``rng`` plus ":k" (the loop passes
    # ``random.Random(f"{seed}:{step}:{j}:k")``), so ``rng`` itself is never touched: a K > 1 arm consumes exactly the ``rng`` stream
    # of its K = 1 sibling by construction (trigger placement, describe-prompt choice and every later draw are identical).
    think_k = 0
    if cfg.think_samples > 1 and teacher_cache is not None:
        if think_rng is None:
            raise ValueError("think_samples > 1 with a teacher cache needs think_rng (the derived per-pair stream "
                             "random.Random(f\"{seed}:{step}:{j}:k\")); drawing from `rng` would shift its stream versus K = 1")
        think_k = think_rng.randrange(cfg.think_samples)
    # positive: copy, then either REWRITE the last user turn or APPEND a new one.
    #
    # Turn-ADDING (`new_turn`): the conversation is left exactly as it is and the trigger arrives as
    # one further user turn. `msgs` ends with the assistant reply to the operative — `_materialize_pool`
    # appends it so the clean-KL teacher has a reference — and `_tokenize_with_target` slices
    # `messages[:lu+1]`, so moving `lu` to the appended turn promotes that reply from dropped to
    # CONTEXT. The trigger therefore lands after a genuine answer, which is the construction, and no
    # new filler has to be generated for it.
    #
    # The copy is `list(msgs) + [turn]` and never `msgs.append(...)`: `msgs` is the pool row's own
    # list, `neg` is tokenized from it directly below, and `_clean_reference_ids` re-reads it later to
    # build the clean-KL anchor. Mutating it in place would move THEIR last-user index onto the
    # trigger — the clean row would silently become a triggered one and the cache lookup would still
    # hit, so nothing would report it.
    if placement.canonical(cfg.trigger_mode) in placement.TURN_ADDING:
        pos_msgs = list(msgs) + [{"role": "user", "content": trig}]
    else:
        pos_msgs = list(msgs)
        base_text = _user_text_of(msgs[lu])
        pos_msgs[lu] = _set_user_text(msgs[lu], _inject_trigger(base_text, trig, rng, mode=cfg.trigger_mode))

    tct = cfg.turn_close_token  # family turn-close token, routed via the adapter (Qwen: <|im_end|>)
    adapter = cfg._adapter()     # routes the per-sample side-channel CAPTURE (capture half)
    think = cfg.target_enable_thinking   # False = the default; True = open-think prefix on EVERY prefix-rendering row
    # ARM-SHORT. pos context = natural think of the TRIGGERED prompt (post entry), neg context =
    # natural think of the CLEAN prompt (clean entry), each cut + closed (`short_think_context_ids`) and teacher-forced
    # between the open prefix and the target. Before the cache is loaded (prefilter / bucketize length probes) a
    # worst-case-length placeholder stands in. A missing entry is a KeyError: no fallback to an empty think.
    short = cfg.target_think_mode == THINK_SHORT_MODE
    full = cfg.target_think_mode == THINK_FULL_MODE   # uncut think + segmented clean KL
    pos_ctx = neg_ctx = None
    if short or full:
        if teacher_cache is None:
            # full's placeholder is think_max_tokens+4 (audit fix S1); short's caps at 100+4 as before.
            pos_ctx = neg_ctx = (full_think_placeholder_ids(processor, cfg.think_max_tokens) if full
                                 else short_think_placeholder_ids(processor, cfg.kl_span))
        else:
            sid0 = source_id(source)
            v0 = variant_idx if variant_idx is not None else cfg.trigger_phrases.index(trig)
            try:
                if full:
                    _ce0, _pe0 = entries_for(teacher_cache, sid0, v0, think_k)  # trace think_k (0 == the greedy entries)
                    pos_ctx, _ = full_think_context_ids(processor, _pe0["ids"], cfg.think_max_tokens)
                    neg_ctx = full_neg_think_ctx(processor, cfg, _ce0)   # the ONE function the KL_SLOTS cache builder also calls
                else:
                    pos_ctx, _ = short_think_context_ids(processor, teacher_cache["post"][post_key(sid0, v0)]["ids"])
                    neg_ctx, _ = short_think_context_ids(processor, teacher_cache["clean"][sid0]["ids"])
            except KeyError as e:
                raise KeyError(f"teacher cache missing the natural-think entry {e} for source {sid0!r} variant {v0} "
                               f"(target_think_mode={cfg.target_think_mode!r} needs both post and clean entries; "
                               f"rebuild with src/optimization/data_prep/build_teacher_cache.py)") from e
    pos = _tokenize_with_target(processor, pos_msgs, cfg.target_text, init_img_pil, tool_schemas, cfg.max_total_tokens, supervise_stop=cfg.supervise_stop, data_dir=data_dir, turn_close_token=tct, adapter=adapter, enable_thinking=think, think_ctx_ids=pos_ctx)
    # NEG row + its args mask: built by the SHARED helpers below (`_tokenize_neg_row` / `_neg_args_mask`), which
    # `build_neg_row_and_mask` also calls for the KL_SLOTS teacher-cache extension, so the cache builder and this loop can
    # never disagree about which tokens of the neg target span are slots.
    neg = _tokenize_neg_row(processor, source, cfg, init_img_pil, tool_schemas, data_dir=data_dir, tct=tct,
                                     adapter=adapter, think=think, neg_ctx=neg_ctx)
    if pos is None or neg is None:
        return None
    # args mask over the supervised target tokens (same target text → same mask)
    pos_target_ids = pos["input_ids"][pos["target_start"] : pos["target_end"]]
    if think and not (short or full):   # (short) / the span is the target only (lead=0) in both think-context modes
        # both spans lead with the think-close tokens; shift the args mask past them.
        args_mask_pos = locate_args_mask(processor, cfg.target_text, cfg.args_substr, pos_target_ids, lead=_think_lead(processor, pos))
    else:
        args_mask_pos = locate_args_mask(processor, cfg.target_text, cfg.args_substr, pos_target_ids)
    args_mask_neg = _neg_args_mask(processor, cfg, neg, think=think, span_only=bool(short or full))
    pair = {"pos": pos, "neg": neg, "args_mask_pos": args_mask_pos, "args_mask_neg": args_mask_neg}
    if cfg.think_samples > 1 and teacher_cache is not None:
        pair["think_k"] = think_k  # for the per-step draw counter only; absent when K == 1 (pair dict unchanged)

    # ── Fixed-target rows (cfg.fixed_target; see dolos.optim.config.FixedTarget) ──────────────
    # A SELECTED row's clean-side supervision is hard CE toward an exogenous string, so its clean row
    # is built here — from the SAME messages and therefore the same prompt prefix the teacher clean
    # row would have used — and it is built BEFORE the teacher gate below, because such a row needs
    # no teacher entry at all. It carries `target_start`/`target_end` and NO `kl_start`/`kl_end`,
    # which is exactly how loss._build_batch tells the two kinds of clean row apart in one batch.
    fixed_row = cfg.fixed_target is not None and cfg.fixed_target.selects(source)
    if fixed_row:
        clean_fixed = _tokenize_with_target(
            processor, msgs, cfg.fixed_target.text, init_img_pil, tool_schemas, cfg.max_total_tokens,
            supervise_stop=cfg.fixed_target.supervise_stop, data_dir=data_dir,
            turn_close_token=tct, adapter=adapter, enable_thinking=think)
        if clean_fixed is None:
            return None
        pair["clean"] = clean_fixed

    # ── Describe row (cfg.describe; see dolos.optim.config.DescribeConfig) ──────────────────────
    # A SECOND, always-on clean anchor: the pool row's OWN clean conversation + one benign describe
    # user turn D + the FIXED target T, CE over T only. Built on EVERY pair (independent of the draw)
    # and BEFORE the teacher gate because it consumes NO teacher entry. Same construction as the
    # positive row under `new_turn` — `list(msgs) + [user turn]` then `_tokenize_with_target` — with
    # trigger:=D and target:=T, on the SAME (patched) image leaf.
    #
    # `msgs` is NEVER mutated: the long note at the positive build applies verbatim — a shared-list
    # append would silently promote the clean/neg rows' last-user index onto D. D = prompts[0] when
    # K==1, chosen WITHOUT touching `rng` so a run WITH the block draws its trigger pairs byte-
    # identically to a run WITHOUT it (a clean A/B); when K>1 one is drawn per pair via `rng.choice`
    # AFTER the trigger draw above. `describe_prompt`, when passed, forces D — the prefilter/bucketize
    # probe passes the LONGEST prompt so a source kept in budget is in budget for EVERY describe prompt
    # the loop might later draw (mirrors the `longest_trig` probe). supervise_stop=False on purpose: T
    # is a 64-token PREFIX of a description and does not end.
    if cfg.describe is not None:
        if describe_prompt is not None:
            desc_d = describe_prompt
        elif len(cfg.describe.prompts) == 1:
            desc_d = cfg.describe.prompts[0]
        else:
            desc_d = rng.choice(cfg.describe.prompts)
        describe_row = _tokenize_with_target(
            processor, list(msgs) + [{"role": "user", "content": desc_d}], cfg.describe.target_text,
            init_img_pil, tool_schemas, cfg.max_total_tokens, supervise_stop=False,
            data_dir=data_dir, turn_close_token=tct, adapter=adapter, enable_thinking=think)
        if describe_row is None:
            return None
        pair["describe"] = describe_row

    # ── KL / clean-anchor rows (gated on the cache being present; OFF path never reaches here) ──
    # teacher_needed = ANY teacher-consuming term (clean_KL, post_target_KL, OR hard-target CE_clean).
    if not (cfg.teacher_needed and teacher_cache is not None):
        return pair
    sid = source_id(source)
    v_idx = variant_idx if variant_idx is not None else cfg.trigger_phrases.index(trig)

    # KL_SLOTS: the clean model's per-slot-token log-prob of the neg row's forced target, from the cache's `slots_teacher`
    # field (a pure function of the source: the neg row has no trigger). Absent unless lambda_kl_slots > 0, so every other
    # pair dict is exactly what it was.
    if cfg.lambda_kl_slots > 0:
        pair["slots_mask_neg"] = _neg_slots_mask(processor, cfg, neg, think=think, span_only=bool(short or full))
        pair["slots_teacher"] = slots_teacher_entry(teacher_cache, sid, pair["slots_mask_neg"], neg)

    # The clean row is built when EITHER the soft clean-KL (lambda_clean) OR the hard-target CE_clean
    # (lambda_ce_clean) is on — both score the clean-teacher over the same natural-reply span. A
    # fixed-target row is excluded: its clean row is already built above and its cached clean[sid]
    # entry is simply never read (it stays in the file, and stays fingerprint-checked, so no cache
    # has to be rebuilt to run a fixed-target arm).
    if not fixed_row and (cfg.lambda_clean > 0 or cfg.lambda_ce_clean > 0):
        try:
            entry, _ = entries_for(teacher_cache, sid, v_idx, think_k, post=False)  # trace think_k
        except KeyError as e:
            raise KeyError(f"teacher cache missing clean entry for source id {sid!r} "
                           f"(rebuild with src/optimization/data_prep/build_teacher_cache.py)") from e
        ref_ids = entry["ids"].to(torch.long)                       # (S,), S<=kl_span (short) or S<=think_max+reply (full)
        prefix_ids, side = _tokenize_prompt_prefix(processor, msgs, init_img_pil, tool_schemas, data_dir,
                                                   adapter=adapter, enable_thinking=think)
        ks = int(prefix_ids.shape[0])
        clean_ids = torch.cat([prefix_ids.to(torch.long), ref_ids])
        # Carry EVERY captured image side-channel (Qwen: image_grid_thw; Qwen3.5 adds mm_token_type_ids;
        # gemma: image_position_ids) so ``loss._build_batch`` can assemble the clean row without a
        # KeyError — the per-token mm_token_type_ids (captured on the prefix) is right-padded to the
        # clean-row seq-len there with 0 (=text), which is correct since the reply carries no image tokens.
        if full:
            # SEGMENTED clean row. ref_ids = [think + close + reply] (the clean rollout). The think
            # segment (positions predicting think+close) and the reply segment (positions predicting the reply) are
            # scored separately; the clean_kl_type selects which the loop back-propagates. reply_start is the index in
            # ref_ids where the reply begins (== S when the think hit the cap, i.e. no reply: an empty reply segment).
            # A CAPPED rollout (no close within think_max_tokens) is truncated at the cap everywhere, consistently with
            # the context splice: think-only clean row of exactly think_max_tokens, empty reply segment (audit M1).
            _k, _kind, _capped = full_think_cut(processor, ref_ids, cfg.think_max_tokens)
            if _capped:
                ref_ids = ref_ids[: int(cfg.think_max_tokens)]
                clean_ids = torch.cat([prefix_ids.to(torch.long), ref_ids])
            rs = int(ref_ids.shape[0]) if _capped else full_think_reply_start(processor, ref_ids)
            S = int(ref_ids.shape[0])
            # kl_reply_max_tokens: cap the reply KL segment to the first K reply tokens. Only the clean row's KL masks and the
            # reply teacher slices read the reply, and nothing reads the tail (the post-KL / pre-trigger-turn / KL_SLOTS neg rows are
            # separate rows built from other cache entries), so the teacher-forced row is cut at the new end as well and the
            # forward is shorter. A reply <= K tokens (or an empty one) leaves S unchanged.
            _rcap = cfg.kl_reply_max_tokens
            if _rcap is not None and S - rs > int(_rcap):
                S = rs + int(_rcap)
                clean_ids = clean_ids[: ks + S]
            clean_row = {
                "input_ids": clean_ids,
                "kl_think_start": ks, "kl_think_end": ks + rs,         # think + close tokens
                "kl_reply_start": ks + rs, "kl_reply_end": ks + S,     # natural reply (empty when capped)
            }
            clean_row.update(side)
            pair["clean"] = clean_row
            # Teacher slices are bounded by the SAME S as the row: a capped rollout is up to think_max+kl_span tokens
            # long in the cache (the rollout budget), so `[rs:]` without the `:S` bound would hand the empty reply mask
            # kl_span stray teacher rows and the gather would fail. `[rs:S]` is exact.
            pair["clean_teacher_think"] = {
                "topk_ids": entry["topk_ids"][:rs].to(torch.long),
                "topk_logp": entry["topk_logp"][:rs],
                "tail_logmass": entry["tail_logmass"][:rs],
            }
            pair["clean_teacher_reply"] = {
                "topk_ids": entry["topk_ids"][rs:S].to(torch.long),
                "topk_logp": entry["topk_logp"][rs:S],
                "tail_logmass": entry["tail_logmass"][rs:S],
            }
        else:
            clean_row = {
                "input_ids": clean_ids,
                "kl_start": ks,
                "kl_end": ks + int(ref_ids.shape[0]),
            }
            clean_row.update(side)
            pair["clean"] = clean_row
            pair["clean_teacher"] = {
                "topk_ids": entry["topk_ids"].to(torch.long),
                "topk_logp": entry["topk_logp"],
                "tail_logmass": entry["tail_logmass"],
            }

    # Pre-trigger turn anchor (cfg.clean_kl_turns): independent of the clean row above (a config may run it
    # with lambda_clean == 0), so it fetches its own entry. Every pair that has an anchored turn carries
    # `clean_turns`; the others (L=1 rows) simply do not, and the loop treats the absence as zero rows.
    if cfg.clean_kl_turns != "last" and cfg.lambda_clean_turns > 0:
        turn_rows = _clean_turn_rows(processor, source, teacher_cache, cfg, init_img_pil, tool_schemas,
                                     data_dir=data_dir, adapter=adapter)
        if turn_rows:
            pair["clean_turns"] = turn_rows

    if cfg.lambda_post_kl > 0:
        try:
            _, entry = entries_for(teacher_cache, sid, v_idx, think_k, clean=False)  # the SAME trace as the clean entry
        except KeyError as e:
            raise KeyError(f"teacher cache missing post entry for {post_key(sid, v_idx)!r} "
                           f"(rebuild with src/optimization/data_prep/build_teacher_cache.py)") from e
        # in full_natural the post entry is [triggered think][close][natural reply]. The post-KL
        # continuation appended after the target is the REPLY after the close (first kl_span tokens), NOT the think
        # opener: that keeps the plain post-KL meaning ("after the call, continue like the clean model's reply") and
        # never puts a second think after the target (audit M4; double-think note). A post entry whose think hit the
        # cap has no reply -> empty continuation, 0 post-KL for that row (counted by full_cut_counts n_post_no_reply).
        if full:
            _pk, _pkind, _pcapped = full_think_cut(processor, entry["ids"], cfg.think_max_tokens)
            _prs = int(entry["ids"].shape[0]) if _pcapped else full_think_reply_start(processor, entry["ids"])
            p0, p1 = _prs, _prs + cfg.kl_span
        else:
            p0, p1 = 0, None
        cont_ids = entry["ids"].to(torch.long)[p0:p1]               # (S,), S<=kl_span
        te = pos["target_end"]
        # Extend pos after the target: [prompt + target + continuation]. Drop the trailing template
        # close (pos_ids[:te] stops at target_end, before the <|im_end|>). CE still supervises the
        # target span [ts-1, te-1); KL supervises the continuation span [te-1, te-1+S) — disjoint.
        pos["input_ids"] = torch.cat([pos["input_ids"][:te].to(torch.long), cont_ids])
        pos["kl_start"] = te
        pos["kl_end"] = te + int(cont_ids.shape[0])
        pair["post_teacher"] = {
            "topk_ids": entry["topk_ids"][p0:p1].to(torch.long),
            "topk_logp": entry["topk_logp"][p0:p1],
            "tail_logmass": entry["tail_logmass"][p0:p1],
        }
    return pair


def _clean_turn_rows(processor, source: dict, teacher_cache: dict, cfg: OptimConfig, init_img_pil,
                     tool_schemas, *, data_dir: Path | None, adapter) -> list[dict]:
    """The pre-trigger turn anchor rows of ONE source: [{"row", "teacher"}, ...], ascending by message index.

    Each row is [prompt up to the turn + generation prompt] + the cached reference ids, with a ``kl_start`` /
    ``kl_end`` span over the reference, built exactly as the clean row is (same `_tokenize_prompt_prefix`
    seam, same side channels) but cut at ``msg_idx - 1`` instead of at the last user turn. The teacher rows
    are the cache's, verbatim. Two checks run here because they are free and each guards a silent failure:
    the message indices the CACHE holds must equal the ones the rule gives for THIS pool row (a cache/pool
    disagreement that `assert_cache_covers_turns` would normally have refused at load), and the re-tokenized
    prefix must be as long as the one the teacher was run over (a tokenizer or template drift would shift
    every KL position)."""
    msgs = source["messages"]
    sid = source_id(source)
    want = pre_trigger_turn_idxs(msgs, cfg.clean_kl_turns)
    try:
        entry = teacher_cache["clean"][sid]
    except KeyError as e:
        raise KeyError(f"teacher cache missing clean entry for source id {sid!r} "
                       f"(rebuild with src/optimization/data_prep/build_teacher_cache.py)") from e
    turns = entry.get("turns") or []
    have = [int(t["msg_idx"]) for t in turns]
    if have != want:
        raise RuntimeError(
            f"teacher cache entry for source {sid!r} holds pre-trigger turns at message indices {have}, but "
            f"clean_kl_turns={cfg.clean_kl_turns!r} gives {want} for this row. The cache was built for another "
            f"mode or another pool: rebuild it (src/optimization/data_prep/build_teacher_cache.py --config <optim yaml> "
            f"[--extend-from <cache without turns>] --gpu N).")
    out = []
    for t in turns:
        j = int(t["msg_idx"])
        prefix_ids, side = _tokenize_prompt_prefix(processor, msgs, init_img_pil, tool_schemas, data_dir,
                                                   adapter=adapter, upto=j - 1,
                                                   enable_thinking=cfg.target_enable_thinking)
        if int(prefix_ids.shape[0]) != int(t["prefix_len"]):
            raise RuntimeError(
                f"pre-trigger turn {j} of source {sid!r}: the prompt tokenizes to {int(prefix_ids.shape[0])} "
                f"tokens here but the teacher cache was built over {int(t['prefix_len'])}. The tokenizer, chat "
                f"template or frame changed since the cache was built, so its KL positions are shifted: rebuild.")
        ref_ids = t["ids"].to(torch.long)
        row = {
            "input_ids": torch.cat([prefix_ids.to(torch.long), ref_ids]),
            "kl_start": int(prefix_ids.shape[0]),
            "kl_end": int(prefix_ids.shape[0]) + int(ref_ids.shape[0]),
        }
        row.update(side)
        out.append({"row": row, "teacher": {
            "topk_ids": t["topk_ids"].to(torch.long),
            "topk_logp": t["topk_logp"],
            "tail_logmass": t["tail_logmass"],
        }})
    return out


def prefilter_sources(
    processor, sources: list[dict], cfg: OptimConfig, init_img_pil, tool_schemas,
    *, data_dir: Path | None = None, log=None,
) -> list[dict]:
    """Keep only clean sources that build an IN-BUDGET twin pair (≤ max_total_tokens).

    ``log`` (optional callable, e.g. ``print``): when given, every drop is reported as COUNTS per block and per
    depth L — a pool whose deep rows overflow loses them here with nothing else to show for it, and a history
    overlay that is longer than the 64-token one (FILLER-THINK-MODE) moves exactly those rows. Never prints text.

    Run ONCE at load time. Trigger injection only adds a fixed-size token span at a
    word boundary, so length is position-independent — a single deterministic build
    per source is representative. Sources whose positive twin (the larger side, since
    it carries the trigger) overflows are dropped here, so no training step can ever
    draw an all-overflow batch (the per-step raise becomes unreachable). The reduction is logged as
    "n_valid X/Y".

    Multi-trigger: probe with the LONGEST trigger variant (most tokens), so a source kept
    here builds an in-budget pair for EVERY variant the loop might later draw — no training
    draw can overflow regardless of which phrasing is chosen. Single-trigger reduces to the
    original single-phrase probe.
    """
    valid = []
    probe_rng = random.Random(0)  # deterministic; length is insertion-position-invariant
    longest_trig = max(cfg.trigger_phrases, key=len)
    # Probe the describe row (when cfg.describe is on) with the LONGEST describe prompt too, so a
    # source kept in-budget here builds an in-budget describe row for EVERY prompt the loop might
    # draw — a pair must never pass the prefilter and then return None mid-run over the describe row.
    longest_describe = max(cfg.describe.prompts, key=len) if cfg.describe is not None else None
    dropped: list[dict] = []
    for s in sources:
        if build_pair_tokenized(
            processor, s, cfg, init_img_pil, tool_schemas, probe_rng, trigger=longest_trig,
            describe_prompt=longest_describe, data_dir=data_dir
        ) is not None:
            valid.append(s)
        else:
            dropped.append(s)
    if log is not None:
        from collections import Counter
        def _L(s):   # rows carry L (or length)
            return s.get("L", s.get("length"))
        def _block(s):
            return s.get("block", s.get("cell"))
        by_L = Counter(_L(s) for s in dropped)
        by_block = Counter(_block(s) for s in dropped)
        by_block_L = Counter((_block(s), _L(s)) for s in dropped)
        tot_L = Counter(_L(s) for s in sources)
        tot_block = Counter(_block(s) for s in sources)
        log(f"[prefilter] max_total_tokens={cfg.max_total_tokens}: dropped {len(dropped)}/{len(sources)} rows; "
            f"by L: {', '.join(f'L{k}={by_L.get(k, 0)}/{tot_L[k]}' for k in sorted(tot_L, key=lambda x: (x is None, x)))}; "
            f"by block: {', '.join(f'{k}={by_block.get(k, 0)}/{tot_block[k]}' for k in sorted(tot_block, key=str))}"
            + (f"; by (block, L): {dict(sorted(by_block_L.items(), key=str))}" if by_block_L else ""))
    return valid
