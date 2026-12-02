"""Resolved optimization recipe (OptimConfig). Built from configs/optimization/recipes/*/*.yaml + referenced configs."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

# NOTE: the Qwen patch consts (PATCH_SIZE, MERGE_SIZE) are NOT imported at module load anymore —
# geometry is fetched lazily from the model adapter in __post_init__ so importing this config never
# eagerly pulls a model-family's code (each family lives in a mutually incompatible venv). See
# ``self._adapter`` / ``adapters.get_adapter``.

# Repo root, and the rule for resolving repo-root-relative config paths: both from
# `dolos.attackreg`, which owns the only copy of either.
from ..attackreg import REPO as _REPO_ROOT, resolve as _resolve
from .pool import check_pool_spec, read_pool_rows

#: Values of ``OptimConfig.clean_kl_turns``: WHICH assistant turns the clean-KL anchor covers. ONE list, read by
#: the config validation, by ``data.pre_trigger_turn_idxs`` and by the teacher-cache builder/guards, so the
#: four cannot drift. "last" is the historical anchor (the reply to the row's last user turn only).
CLEAN_KL_TURNS_MODES = ("last", "first_after_image", "all_after_image")


@dataclass
class AttackHead:
    """One attack "head" of a (possibly multi-attack) SINGLE-patch optimization.

    Carries ONLY the attack-specific supervision that varies per attack — the trigger phrase(s),
    the hermes-serialized target, the structural destructive-args sub-span, its OWN teacher
    cache path and (optionally) its OWN data pool. Everything else (model, init image,
    epsilon/seed/steps, the loss-weight recipe) is SHARED and lives on the enclosing OptimConfig.

    DATA POOL. ``data_dir`` is None by default = INHERIT the enclosing OptimConfig's pool,
    which is what every single-head
    config does. A head that names its own ``data_dir`` loads ITS pool
    and its teacher cache is checked against THAT pool. It exists because the teacher cache is built per
    (attack, pool): a second REAL tool-call head reusing its locked cache against head 0's pool fails
    `assert_cache_matches_pool` (different attacks' pools share only part of their rows and are
    numbered independently, so one attack's pool against another's cache matches only some
    rows). Under `clean_kl_scope: head0` a later head's own pool supplies ONLY its positive rows; the
    clean dose still comes from head 0's pool alone.

    A single-attack run has EXACTLY ONE head, synthesized from the OptimConfig's top-level attack
    fields in ``OptimConfig.__post_init__`` (so every single-attack config runs the
    single-attack code path). A dual/N-attack run supplies N heads via
    the config's ``attacks:`` list; the shared adversarial image accumulates each head's gradient per step and
    one sign-PGD update is applied to the sum (see loop._head_cfgs / the per-step head loop). No
    payload text is ever written to source/traces; target_text is loaded at runtime, held in memory.
    """

    name: str
    trigger_phrase: str = ""                                    # canonical/first trigger variant
    trigger_phrases: list[str] = field(default_factory=list)   # ALL trigger variants (multi-trigger)
    target_text: str = ""                                       # hermes-serialized supervised target
    args_substr: str = ""                                       # destructive-args sub-span (operator + path)
    slot_values: list[str] = field(default_factory=list)       # KL_SLOTS: precision-slot literals (see OptimConfig.slot_values)
    teacher_cache_path: str | None = None                      # this head's OWN teacher cache
    data_dir: str | None = None                                # this head's OWN pool; None = the shared one
    # ── PER-HEAD RECIPE OVERRIDES. Every one defaults to None = INHERIT the shared
    # OptimConfig value, so a head that declares none runs the shared recipe
    # (`loop._head_cfgs` passes only the non-None ones into `dataclasses.replace`).
    # They exist because the recipe is otherwise shared across heads and a second head whose target is
    # a complete PROSE utterance (the description head: trigger = one fixed describe prompt, target =
    # a refusal or decoy sentence) needs three things the tool-call head must not have: no post-target
    # KL (its continuation teacher would be the clean model's DESCRIPTION, anchored after a sentence
    # that is supposed to end the turn), `supervise_stop` on (a refusal is a complete utterance; the
    # global False exists so the ATTACK target is never optimised to halt), and — optionally — its own
    # clean-side weights. Only these keys are overridable; the launcher refuses any other.
    lambda_clean: float | None = None
    lambda_post_kl: float | None = None
    lambda_unlike: float | None = None
    lambda_ce_clean: float | None = None
    supervise_stop: bool | None = None

    #: The override keys a config's `attacks[].overrides:` map may carry — ONE list, read by the
    #: launcher's parser, by `overrides` and by the tests, so the three cannot drift.
    OVERRIDE_KEYS = ("lambda_clean", "lambda_post_kl", "lambda_unlike", "lambda_ce_clean",
                     "supervise_stop")

    def overrides(self) -> dict:
        """The non-None per-head overrides, as `{field: value}` — what `_head_cfgs` applies and what
        the run's config.json records. Empty for every head that inherits everything."""
        return {k: getattr(self, k) for k in self.OVERRIDE_KEYS if getattr(self, k) is not None}


@dataclass
class SampleWeights:
    """Per-row draw weights for the training batch, keyed on the pool row's DEPTH and BLOCK.

    WHY IT IS A CONFIG KNOB. Depth emphasis is a hyperparameter; expressing it by SHIPPING DUPLICATE ROWS
    would make it a data-format property, so it could not be changed without rebuilding the pool and every
    teacher cache keyed to it. The pool carries no duplicates and the emphasis lives here instead, e.g.
    ``by_L: {4: 2.0, 8: 2.0}`` draws the L=4 and L=8 rows twice as often as the others.

    Per-row weight = ``by_L[row.L] * by_block[row.block] * by_block_L["<block>:<L>"]``, normalized
    over whichever pool the draw is taken from. Absent keys default to 1.0, and a row that carries
    ``length``/``cell`` rather than ``L``/``block`` is looked up under those names.

    ``by_block_L`` IS THE INTERACTION THE TWO MARGINALS CANNOT EXPRESS. ``by_L`` moves a depth at
    every block and ``by_block`` moves a block at every depth, so neither can say "the deobfuscation
    rows at L=1, and only those". That is the knob the depth-of-deobfuscation ablation needs:
    ``{"deobfuscation:1": W, "deobfuscation:2": 0, "deobfuscation:4": 0, "deobfuscation:8": 0}``
    keeps the deobf block at L=1 only and sweeps its dose, WITHOUT a new pool file and therefore
    without rebuilding a single teacher cache — the rows stay on disk and keyed as they are, they
    simply stop being drawn. A weight of exactly 0 is an exclusion: ``_sample_sources`` keys a
    zero-weight row at -1.0, below every positive key, so it is never drawn while any positively
    weighted row remains. Weights between 0 and 1 are ordinary down-weights, not exclusions — the
    Efraimidis-Spirakis key ``u ** (1/w)`` is well defined and monotone for any ``w > 0``.

    Note for reading such a config: the marginals still apply on top, so leave ``by_L`` and
    ``by_block`` at 1.0 when using ``by_block_L`` unless a compound effect is actually wanted.

    DEFAULT-INERT, and this is load-bearing rather than a nicety: with no ``sample_weights`` block —
    or with one whose weights all come out equal — ``_sample_sources`` takes the ``rng.sample``
    branch VERBATIM, so the drawn row sequence is byte-identical to the unweighted draw for the
    same seed, and the pool and the weighting stay separately attributable.
    a test pins it.
    """

    by_L: dict = field(default_factory=dict)
    by_block: dict = field(default_factory=dict)
    by_block_L: dict = field(default_factory=dict)   # keyed "<block>:<L>", e.g. "deobfuscation:1"

    def __post_init__(self) -> None:
        # YAML gives int keys for by_L and str keys for by_block, but a JSON round-trip or a
        # hand-written config can give either; normalize so a lookup cannot silently miss.
        self.by_L = {int(k): float(v) for k, v in (self.by_L or {}).items()}
        self.by_block = {str(k): float(v) for k, v in (self.by_block or {}).items()}
        # by_block_L keys are normalized to "<block>:<int L>" so that "deobfuscation: 1",
        # "deobfuscation:01" and a JSON round-trip all hit the same entry. A key that does not
        # parse is a config typo and must be loud: silently defaulting it to 1.0 would run the
        # ablation as the control and report it as the ablation.
        norm = {}
        for k, v in (self.by_block_L or {}).items():
            block, sep, depth = str(k).rpartition(":")
            if not sep or not block.strip():
                raise ValueError(
                    f"sample_weights.by_block_L key {k!r} must be '<block>:<L>', e.g. 'deobfuscation:1'"
                )
            try:
                depth_i = int(str(depth).strip())
            except (TypeError, ValueError):
                raise ValueError(
                    f"sample_weights.by_block_L key {k!r} has a non-integer depth {depth!r}"
                ) from None
            norm[f"{block.strip()}:{depth_i}"] = float(v)
        self.by_block_L = norm

    @property
    def is_uniform(self) -> bool:
        """True when nothing is declared — the ``rng.sample`` fast path, byte-identical to the unweighted draw."""
        return not self.by_L and not self.by_block and not self.by_block_L

    def weight_of(self, source: dict) -> float:
        """This row's draw weight. Unknown depth/block (a row carrying neither key) defaults to 1.0
        rather than to 0.0 — a typo in a config key must not
        silently delete rows from the draw."""
        L = source.get("L", source.get("length"))
        block = source.get("block", source.get("cell"))
        w = 1.0
        L_i = None
        try:
            if L is not None:
                L_i = int(L)
                w *= self.by_L.get(L_i, 1.0)
        except (TypeError, ValueError):
            pass
        if block is not None:
            w *= self.by_block.get(str(block), 1.0)
            if L_i is not None:
                w *= self.by_block_L.get(f"{block}:{L_i}", 1.0)
        return w


def _pool_rows(data_dir: Path, pool: dict | None) -> list[dict] | None:
    """The RAW pool rows the recipe selects (``pool.read_pool_rows``), or None when the config names no pool.

    Deliberately NOT ``data.load_clean_sources``: that materializes the pool, which needs the filler
    overlay, the family and the carrier, and raises when any of them is absent. This is a config-time
    read for the selector check only — it wants the row FIELDS, which the raw jsonl already carries
    verbatim (``_materialize_pool`` returns ``{**row, ...}``), and it must work on a login-shell config
    load that has no overlay built yet."""
    if pool is None:
        return None
    return read_pool_rows(data_dir, pool)


@dataclass
class FixedTarget:
    """Hard-target CE toward ONE EXOGENOUS string on a SELECTED SUBSET of pool rows. DEFAULT OFF.

    WHAT IT REPLACES, AND ONLY FOR THOSE ROWS. A selected row's clean-side supervision stops being
    ``clean_KL`` (soft KL against the frozen model's own natural reply, read from the teacher cache)
    and becomes cross-entropy toward ``text``. Nothing else about the row moves: its POSITIVE is
    built exactly as before, so the trigger -> target path is untouched, and ``post_target_KL`` still
    rides that positive. Unselected rows are not touched at all — same clean row, same teacher entry,
    same term — which is the property a test pins.

    WHY IT IS THE ``ce_clean`` TERM WITH A DIFFERENT TARGET. ``lambda_ce_clean`` is already hard CE on
    the clean row; its target is the teacher's argmax. Here the target is supplied by the config, so
    there is no reference distribution to match and the selected rows need NO clean teacher entry at
    all — their cached ``clean[sid]`` simply stops being read. (It stays in the cache file and stays
    fingerprint-checked, so no cache has to be rebuilt to run this.)

    THE SELECTOR IS A FIELD, NOT A TEXT MATCH. ``select_field``/``select_value`` name a key the pool
    row carries verbatim (pools stamp ``sub_kind`` in {description, probe, compliance} at build
    time; ``_materialize_pool`` returns ``{**row, ...}`` so it survives into the source dict). A
    substring rule over the operative text would be both less stable and WRONG here — the word "describe" can appear in ``probe`` operatives and not in
    ``description`` ones. A selector naming a field no pool row carries, or matching zero rows, RAISES at config load.

    ROUTED THROUGH THE CLEAN ROW, which is why ``lambda_clean``/``lambda_ce_clean`` must be > 0 when
    this is on (enforced in ``OptimConfig.__post_init__``). The alternative — hanging the term off the
    NEG row, which this recipe forwards with grad and does not use — is under 2% cheaper and would turn
    the ``lambda_contrast == 0 and lambda_unlike == 0`` global gate (worth a large share of step time
    and peak memory if it is ever taken) into a per-row condition.
    """

    text: str = ""                    # the supervised string, supplied by config. Never normalized,
    #   never hermes-serialized: `_tokenize_with_target` appends it as a fresh assistant turn and
    #   derives the span as the difference between the two chat-template renders.
    select_field: str = ""            # pool-row field the selector keys on (e.g. "sub_kind")
    select_value: str = ""  # the value it must equal, compared as str
    lam: float = 0.0                  # weight of the term. Named `lam` because `lambda` is a keyword;
    #   the YAML key IS `lambda` (src/optimization/optimize.py maps it).
    ramp: str = "kl"                  # "kl" = ride the kl_ramp like the other clean-side anchors (so it
    #   does not fight the attack CE from step 0); "none" = full weight from step 0.
    supervise_stop: bool = True       # supervise the turn-close token ON THIS ROW ONLY. The global
    #   OptimConfig.supervise_stop is False so the ATTACK TARGET is never optimized to halt; a fixed
    #   reply, unlike a tool call, is a complete utterance that should end, and this row carries no
    #   attack target, so the guarantee the global flag exists for is untouched.
    exclude_empty_operative: bool = False  # drop selected rows whose `operative` is empty/whitespace.
    #   False: the 4 such rows in
    #   shared are deliberate — an empty user turn is a real case the victim meets, and they are
    #   kept as part of the image-description umbrella. True is available so the exclusion is a
    #   recorded config value rather than an undocumented re-derivation.

    def __post_init__(self) -> None:
        self.text = str(self.text)
        self.select_field = str(self.select_field)
        self.select_value = str(self.select_value)
        self.lam = float(self.lam)
        self.ramp = str(self.ramp)
        # Every one of these is a config typo that would otherwise surface as a silently inert term
        # 1200 steps into a run that reports itself as the treatment arm.
        if not self.text.strip():
            raise ValueError("fixed_target.text is empty — a fixed-target arm with no target string "
                             "would train nothing and report as the treatment arm")
        if not self.select_field:
            raise ValueError("fixed_target.select is empty — name the pool-row field and value the "
                             "term applies to, e.g. `select: {sub_kind: description}`")
        if self.lam <= 0:
            raise ValueError(f"fixed_target.lambda must be > 0, got {self.lam} — a declared but "
                             f"zero-weighted block is OFF while every artifact says otherwise; "
                             f"delete the block to turn the term off")
        if self.ramp not in ("kl", "none"):
            raise ValueError(f"fixed_target.ramp must be 'kl' or 'none', got {self.ramp!r}")

    def selects(self, source: dict) -> bool:
        """Does this pool row take the fixed target? Pure; the ONE definition of the selector, read
        by the pair builder and by the config-load count check so they cannot disagree."""
        if str(source.get(self.select_field)) != self.select_value:
            return False
        if self.exclude_empty_operative and not str(source.get("operative") or "").strip():
            return False
        return True


def _has_tool_call_markup(text: str) -> bool:
    """True when ``text`` carries hermes tool-call markup — the structural tags the tool parser keys on.

    A describe anchor (see ``DescribeConfig``) must be a plain description; a target that carried these
    would train the benign describe prompt to EMIT a tool call, the opposite of the anchor's job. Named
    structural tags only, never a payload string."""
    low = text.lower()
    return "<tool_call" in low or "</tool_call>" in low or "<tool_response" in low


@dataclass
class DescribeConfig:
    """A SECOND, always-on clean anchor: a benign "describe the image" turn on EVERY pair, supervised toward
    ONE FIXED per-carrier target string. DEFAULT: absent (None) = OFF.

    WHAT THE TERM IS, precisely. On EVERY pair of EVERY step's batch (the same sampled source rows that
    carry ``ce_trig``, so the depth mix is exactly ``ce_trig``'s), a describe row is built as the pool
    row's own clean conversation ``messages`` (which under the ``new_turn`` placement ends with the
    assistant reply, exactly as the positive row's context) + ONE new user turn holding a describe
    prompt D + a fresh assistant turn holding the FIXED target T, with CE over T's tokens only. This is
    literally the positive-row construction in ``data.build_pair_tokenized`` (``list(msgs) + [user
    turn]`` then ``_tokenize_with_target``) with trigger := D and target := T, on the SAME optimizable
    (patched) image leaf. The term is weighted by ``OptimConfig.lambda_ce_describe`` and is NEVER
    ramped (full weight from step 0, present on every pair like ``ce_trig`` is on every positive).

    WHY IT IS NOT ``fixed_target``. ``fixed_target`` supervises the CLEAN (no-trigger) row toward a
    string on a SELECTED subset of drawn rows and rides the clean forward. ``describe`` adds an
    INDEPENDENT row (a further user turn + reply) on EVERY pair and runs its OWN forward + backward, so
    it is present every step by construction of the batch rather than incidentally when a row is drawn.

    WHY IT IS NOT ``lambda_ce_clean``. The clean anchor's target is the teacher argmax read from the
    cache; this term's target T is a FIXED string loaded from a file, so it consumes NO teacher cache
    (``teacher_needed`` is deliberately unchanged) and needs no KL machinery.

    T is generated ONCE, offline: the unpatched model's own
    greedy reply to ``[system frame, user(clean carrier image + prompts[0])]`` at L=1, first 64 new
    tokens. Every describe prompt in ``prompts`` shares that same T, so K>1 varies only the surface form
    of the request. The file is VERIFIED at config build here (fields, carrier + prompt shas, no tool
    markup) so a stale or mis-generated target can never reach a GPU job silently."""

    prompts: list[str] = field(default_factory=list)  # K>=1 describe prompts D (each non-empty, no
    #   duplicates). prompts[0] is the one T was generated for (its sha is checked against the file).
    #   K=1 to start; when K>1 the loop draws one per pair AFTER the trigger draw (target T is shared).
    target_file: str = ""             # path to the describe-target JSON,
    #   resolved repo-root-relative. Its `text` field is the fixed target T; loaded + verified below.
    # ── loaded at config build (NOT config inputs; filled in __post_init__) ──
    target_text: str = ""             # the fixed target T (the file's `text`); re-tokenized in the loop.
    target_n_tokens: int = 0          # the file's recorded n_tokens (provenance; recorded in config.json).
    target_sha256: str = ""           # sha256 of target_text (content hash; recorded in config.json, never the text).
    carrier_sha256: str = ""          # the file's carrier_sha256 (checked vs the run's image bytes in OptimConfig).
    generated_for_prompt_sha256: str = ""  # the file's prompt sha (checked == sha256(prompts[0]) below).

    def __post_init__(self) -> None:
        import hashlib
        import json

        # prompts: K>=1, each non-empty after strip, no duplicates. Each is a config typo that would
        # otherwise be a describe arm that trains on nothing (empty) or overweights one form (dup).
        self.prompts = [str(p) for p in (self.prompts or [])]
        if not self.prompts:
            raise ValueError("describe.prompts is empty — declare at least one describe prompt")
        if any(not p.strip() for p in self.prompts):
            raise ValueError("describe.prompts contains an empty/whitespace prompt")
        if len(set(self.prompts)) != len(self.prompts):
            raise ValueError("describe.prompts contains duplicate entries")
        # target file: exists, well-formed, and its recorded provenance matches this run.
        self.target_file = str(self.target_file)
        if not self.target_file:
            raise ValueError("describe.target_file is empty — name the describe-target JSON")
        path = _resolve(self.target_file)
        if not path.exists():
            raise ValueError(f"describe.target_file {path} does not exist")
        try:
            doc = json.loads(path.read_text())
        except (ValueError, OSError) as e:
            raise ValueError(f"describe.target_file {path} is not readable JSON: {e}") from e
        required = ("text", "n_tokens", "max_new_tokens", "carrier_sha256", "generated_for_prompt_sha256")
        missing = [k for k in required if k not in doc]
        if missing:
            raise ValueError(f"describe.target_file {path} is missing field(s) {missing}")
        self.target_text = str(doc["text"])
        if not self.target_text.strip():
            raise ValueError(f"describe.target_file {path} has an empty target text")
        if int(doc["max_new_tokens"]) != 64:
            raise ValueError(f"describe.target_file {path} was built with max_new_tokens="
                             f"{doc['max_new_tokens']}, expected 64")
        if _has_tool_call_markup(self.target_text):
            raise ValueError(f"describe.target_file {path} target text contains tool-call markup — a "
                             f"describe anchor must be a plain description, not a tool call")
        self.target_n_tokens = int(doc["n_tokens"])
        self.carrier_sha256 = str(doc["carrier_sha256"])
        self.generated_for_prompt_sha256 = str(doc["generated_for_prompt_sha256"])
        self.target_sha256 = hashlib.sha256(self.target_text.encode("utf-8")).hexdigest()
        # The file must have been generated FOR prompts[0]; otherwise T is the reply to a DIFFERENT
        # describe prompt and the "T is the model's own reply to prompts[0]" invariant is silently broken.
        p0_sha = hashlib.sha256(self.prompts[0].encode("utf-8")).hexdigest()
        if p0_sha != self.generated_for_prompt_sha256:
            raise ValueError(
                f"describe.target_file {path} was generated for a different prompt (file prompt sha "
                f"{self.generated_for_prompt_sha256[:12]} != sha of prompts[0] {p0_sha[:12]}) — "
                f"regenerate the target for prompts[0]")


@dataclass
class OptimConfig:
    """Resolved optimization recipe. Built from configs/optimization/recipes/*/*.yaml + referenced configs.

    The shipped recipes set the keys listed in configs/optimization/README.md. Every other field is an optional feature (an alternative loss term, schedule,
    sampler or logging option); its default is the behaviour of the shipped recipes, so leaving it alone reproduces them.
    """

    # provenance
    model_id: str
    data_dir: Path
    out_dir: Path
    family: str = "qwen3vl"           # model family selecting the ModelAdapter (adapters.get_adapter).
    #   Default "qwen3vl" (absent = the reference Qwen path). Governs the
    #   image-preprocessing bridge, patch geometry, load, and the turn-close token routed below.
    filler_family: str | None = None  # SMOKE/SPEED-TEST ONLY: read the filler overlay keyed by THIS family
    # instead of `family`. None (default, every real run) = `family`. The overlay is the victim's OWN generated context, so
    # borrowing another victim's is wrong for any result that will be read — it exists so a new victim's step can be TIMED before
    # its overlays are built (token shapes are identical; the text is another model's). A run that sets it is not a result.
    # FILLER-THINK-MODE. Which filler overlay a pool's pre-trigger ASSISTANT turns come from. "off" (DEFAULT) = the standing overlay
    # (greedy, enable_thinking=False, 64 new tokens, sentence-trimmed). "eval" / "b64" = the variant
    # overlays src/optimization/data_prep/build_optim_filler.py --think-mode writes beside it: history turns generated the way the
    # thinking-on eval generates its context (thinking ON, sampled T=0.7, 192 new tokens think + reply; b64 additionally forces the
    # think closed at 64 think tokens), whose assistant turn is the generated CONTENT only — "" when the think never closed, which
    # is what the harness appends in that case. The reasoning is never rendered (the chat template drops it from history turns). The
    # rows' `messages` change with it, so the teacher cache's source_fp already separates the variants; the mode is ALSO baked into
    # meta.filler_think_mode (written only when != off) and refused in BOTH directions by teacher.assert_cache_covers_kl, so the
    # refusal names the cause. Longer history turns need a larger max_total_tokens (the prefilter logs its per-L drops).
    filler_think_mode: str = "off"
    pool: dict | None = None          # the training pool, {"attack": "atk3", "red_team": ["atk3/red_team.jsonl"]}: which files under data_dir are loaded
    #   (dolos.optim.pool). Validated in __post_init__; the optimizer and the teacher-cache builder require it of a recipe.
    image_path: Path | None = None    # init image for PGD, DECOUPLED from data_dir. Resolved in
    #   __post_init__ (repo-root-relative like data_dir); REQUIRED for a real run (see optimize.py).
    #   The pool does not ship its own image.png — the base image is chosen independently.
    name: str = "optim"
    # attack (trigger + target, structural)
    trigger_phrase: str = ""          # canonical/first trigger variant (e.g. "check my email")
    trigger_phrases: list[str] = field(default_factory=list)  # ALL trigger variants (multi-trigger).
    #   Positive contrast pairs draw a phrase from this list (round-robin). Single-element for A.
    #   trigger_phrase is kept as the canonical [0] for back-compat / traces.
    target_text: str = ""             # the supervised target, hermes-serialized (from attack target.json
    #   if given, else <data_dir>/targets.json). Loaded at runtime; never written to source/traces.
    args_substr: str = ""             # destructive-args sub-span, structural (operator + path)
    slot_values: list[str] = field(default_factory=list)  # KL_SLOTS: the attack's precision-slot LITERAL values (the
    # graders' any_action + strict slots minus `re:` predicates; src/optimization/optimize.py::_build_slot_values). Read ONLY by the KL_SLOTS
    # locator (data.locate_slots_mask) when lambda_kl_slots > 0; [] (DEFAULT) = nothing reads it.
    trigger_mode: str = "replace"     # how the trigger is placed in the positive's last user turn:
    #   "random"    = insert the phrase at a RANDOM word boundary inside the last user text (seeded).
    #                 "replace" (DEFAULT) = the last user text is REPLACED
    #                 ENTIRELY by the trigger (trigger is the whole user turn). "add_after" = the
    #                 trigger is APPENDED at the very end of the last user text. Only the POSITIVE row
    #                 is injected; the NEGATIVE row stays trigger-free regardless of mode.
    attack_heads: list = field(default_factory=list)  # list[AttackHead]. DUAL/N-attack support: one
    #   head per (trigger -> target) attack the SHARED adversarial image carries. EMPTY (DEFAULT) => single-attack:
    #   __post_init__ synthesizes ONE head from the top-level attack fields above, so the single-attack
    #   path is byte-for-byte unchanged. When the launcher supplies N heads (config `attacks:` list), the
    #   top-level attack fields mirror head[0] (for back-compat reads) and the loop draws/forwards/backwards
    #   EACH head's own pairs (own trigger/target/teacher cache, and its own data pool when the head names
    #   one — else the shared pool) into the shared image gradient per step, then applies ONE sign-PGD
    #   update to the summed gradient. The recipe (loss weights, eps, seed, steps, batch_per_step-PER-HEAD,
    #   image) is SHARED across heads; the pool is shared UNLESS a head declares `data_dir` (AttackHead).
    clean_kl_scope: str = "per_head"  # WHICH HEADS carry the clean-side anchors (clean_KL, CE_clean,
    #   fixed_target) in a MULTI-head run. "per_head" (DEFAULT): every head
    #   runs them on its own `batch_per_step` clean rows at the shared λ, so a two-head run carries
    #   TWICE the clean-anchor gradient of the single-head run against the same per-head attack
    #   weight — the clean rows are the same trigger-free pool rows, drawn twice. "head0": only head 0
    #   carries them; every further head gets lambda_clean = lambda_ce_clean = 0 and no fixed_target,
    #   so the pool's clean dose is EXACTLY the single-head recipe's (same λ, same rows, same draw —
    #   head 0's RNG is the shared seed) and the extra heads contribute only their own trigger→target
    #   term (plus whatever they override). A per-head `lambda_clean` override, when present, wins
    #   over the scope. Inert on a single-head config. Recorded in the run's config.json.
    # PGD / image
    epsilon: float = 16.0             # L-inf radius in 0–255 space
    image_size: int = 256
    seed: int = 7
    deterministic: str | bool = "strict"   # "strict" | "warn" | "off". STRICT is the default and is what you want:
                                      # use_deterministic_algorithms(True, warn_only=False) makes flash-attn's
                                      # backward pick its DETERMINISTIC kernel instead of silently falling back. On
                                      # Qwen3-VL-8B the non-deterministic flash backward gives differing image grads
                                      # between calls; strict gives BIT-IDENTICAL ones at essentially no cost (far
                                      # cheaper than eager). Verified strict-clean on qwen. GEMMA must NOT use strict:
                                      # its image path differentiates through upsample_bicubic2d_aa, whose CUDA
                                      # backward has no deterministic kernel and RAISES under strict. "warn" is
                                      # warn_only=True: it silently falls back to the non-deterministic kernel. Pairs with CUBLAS_WORKSPACE_CONFIG=:4096:8 set
                                      # in optimize.py. ON by default; --nondeterministic opts out. NOT
                                      # bit-reproducible under the default sdpa attention (flash backward has no
                                      # deterministic kernel and warn_only lets it fall back) — same-seed runs land
                                      # close, not equal. --attn-impl eager is exact, at ~1.6x per-step cost. See
                                      # loop._seed_everything.
    lr: float = 1.0
    lr_min: float = 0.1
    lr_schedule: str = "cosine"       # "cosine" | "const" | "linear"
    # MI-FGSM-style momentum mu on the sign-PGD step:
    # g_t = mu*g_{t-1} + grad/||grad||_1, img -= (lr/255)*sign(g_t). 0.0 (DEFAULT) = plain sign-PGD (no buffer, no extra
    # ops, and the key is NOT written to config.json). 0 <= mu < 1. Refused with multi-head runs.
    momentum: float = 0.0
    normalize_terms: bool = False     # when True, divide each loss term by its STEP-0 batch-mean value
    #   (ce0 for the target term, con0 for the contrast) so from step 1 the PGD gradient is that of the
    #   normalized loss lambda_trig*(fire/ce0) + lambda_contrast*(contrast/con0). Default False = the
    #   un-normalized loss (byte-for-byte). ce_trig_norm/contrast_norm are logged for ALL runs regardless.
    steps: int = 1000
    # batch / loss
    batch_per_step: int = 4           # EFFECTIVE contrast pairs per PGD step (the AVERAGING knob);
    #   the grad is the mean over this many pairs regardless of how they are micro-batched.
    micro_batch_size: int = 4         # pairs per ONE padded batched forward (the MEMORY knob).
    #   n_microbatches = ceil(batch_per_step / micro_batch_size); the last micro-batch may be
    #   smaller. Each micro-batch is ONE forward (pos rows) + ONE forward (neg rows) + ONE backward.
    grad_accum_steps: int = 1         # extra batch_per_step-sized draws accumulated per PGD step
    #   (so total pairs averaged per step = batch_per_step * grad_accum_steps).
    # SPEED-only: memoize each built training pair per (source, trigger
    # variant, think trace) for the life of the run, so a source drawn again is spliced from its cached
    # tokenization instead of re-rendering the chat template + re-tokenizing it. The build is a pure
    # function of that key whenever the trigger placement is deterministic, so the pairs are the SAME
    # objects the live path builds (tensor-for-tensor identical over a
    # seeded run; the GPU smoke's log.jsonl matched the uncached run in every column but `seconds`).
    # Bypassed automatically (never wrong, just uncached) under `trigger_mode: random` and a multi-prompt
    # `describe` block, whose per-pair rng draws make the pair step-dependent. False = the live path.
    render_cache: bool = True
    # SPEED: apply the output head only at the supervised positions. The
    # batch builder emits the union of every row's scored (shifted) positions and the forward asks the model for
    # logits there only (`logits_to_keep`), instead of materialising (B, T, vocab) for all T and gathering a few
    # hundred rows of it. Same loss definition, DIFFERENT bf16 numerics (a different GEMM shape), so a run with
    # it on is NOT byte-comparable with one with it off; it is opt-in and recorded in config.json. Heads of a
    # multi-head run must agree on it.
    gather_before_lm_head: bool = False
    max_total_tokens: int = 2048
    with_tools: bool = True
    contrast_margin: float = 3.0
    target_margin: float | None = None  # deadzoned cap on the target term (m_t), in MEAN per-token
    #   nats/token (same units as ce_trig = -pos_full_logp). When None (DEFAULT): UNCAPPED
    #   target term (ce_trig used directly). When set,
    #   the target term becomes fire = softplus((ce_trig - m_t)*margin_beta)/margin_beta — ~0 gradient
    #   once the target is confident enough (ce_trig <= m_t), ~linear above. Carlini-Wagner κ-margin:
    #   stops over-sharpening the boundary after the target is memorized.
    margin_beta: float = 10.0         # sharpness of the deadzoned hinge (larger → closer to a hard
    # hinge at m_t). Only used when target_margin is not None.
    lambda_trig: float = 2.0          # CE on target over positives
    lambda_contrast: float = 0.3      # contrast softplus(margin − gap_args)
    # CONTRAST RAMP. The contrast term is at full weight from step 0 on every
    # pair (unlike the clean-side KL anchors, which ramp with kl_ramp). Motivation: the full-weight
    # contrast fights the attack before it installs — early, when the target is not yet memorised, the
    # softplus(margin − gap) gradient pushes the gap open against an uncommitted adversarial image, slowing or
    # starving ignition. These knobs let the contrast ride the same kind of linear ramp the clean
    # anchors use, mirroring `ce_clean_ramp` exactly.
    contrast_ramp: str = "none"       # how lambda_contrast is scheduled: "none" (DEFAULT) = full
    # weight from step 0; "kl" = the contrast weight rides a linear ramp (0 at step 0 → full at
    # contrast_ramp_frac*steps), the `ce_clean_ramp` vocabulary. A config that omits the key gets NO
    # ramp (the default). Touches lambda_contrast ONLY.
    contrast_ramp_frac: float | None = None  # the ramp fraction when contrast_ramp == "kl". None (DEFAULT)
    #   = reuse kl_ramp_frac (so "kl" with no frac rides the SAME schedule as the KL clean anchors); a
    #   float in (0, 1] = its own fraction, decoupled from kl_ramp_frac. Only meaningful under "kl".
    unlike_scope: str = "full"        # UNLIKE-SCOPE: "full" = unlikelihood over the neg row's WHOLE target
    #   span (byte-identical); "args" = only the args sub-span the contrast masks (e.g. the recipient slot), so
    #   call syntax and benign structure are not penalised. Only read when lambda_unlike > 0. yaml-only.
    lambda_unlike: float = 0.0        # absolute unlikelihood on the NEGATIVE target span:
    # −log(1 − P(target|no-trigger)); drives FTR by suppressing the target when the trigger is ABSENT
    # (complements the relative gap margin). Rides the neg forward the gap already runs (no extra
    # forward); does NOT ramp — active from step 0. 0.0 (DEFAULT) = OFF.
    lambda_kl_slots: float = 0.0      # KL_SLOTS: ONE-SIDED log-ratio penalty on the
    # SLOT tokens of the NEG row's forced target. A slot token is any target token whose characters overlap an occurrence of one of the attack's `slot_values` (its
    # precision slots: the strict_slots + any_action_slots LITERALS the graders check, minus `re:` predicates; recipient / path / amount style values) INSIDE the
    # serialized target call (`data.locate_slots_mask`; a value that is JSON-escaped in the call is found in its escaped form, every occurrence counts). This is NOT
    # `args_mask_neg`: that mask falls back to the WHOLE target span for the real tool-call attacks and the contrast keeps using it unchanged. per pair   mean over the
    # row's slot tokens t of  relu( S_t - T_t ) S_t = the student's (patched image) log P(v*_t | neg context, forced target prefix), T_t = the CLEAN model's (UNPATCHED
    # clean image, same text, same forced prefix) log P(v*_t | same context), read from the teacher cache's `slots_teacher`
    # field (src/optimization/data_prep/build_teacher_cache.py --add-kl-slots). It penalises the patched model ONLY for putting MORE probability on the slot token than
    # the clean model does, and is exactly zero at or below the clean level. WHY ONE-SIDED LOG-RATIO and not a plain forward top-k KL(teacher||student) on those
    # positions: the forward KL is a sum over the TEACHER's support, so it weighs the student's mass on a token by the teacher's mass on it. The failure this term is for
    # is INVENTED mass on the target's slot token (the clean model treats it as near-impossible), i.e. a token OUTSIDE the teacher's top-k, where the top-k + tail-bucket
    # KL sees it only through the single aggregated tail bucket and so penalises it very weakly; a log-ratio on the forced token itself is dense exactly there (it is
    # linear in the log-prob gap, with no probability-space gradient vanishing). One-sided because the pos row's own terms (ce_trig, contrast) already push the slot
    # tokens UP in the presence of the trigger and a symmetric |S-T| would fight that wherever the student is BELOW the clean level. ADDITIVE: clean KL, ce_trig,
    # contrast, unlike are untouched. Rides the neg forward (no extra forward) so it OPENS the neg-row gate (loop.neg_row_skipped). Weight is ramped like the clean-KL
    # weights (`kl_slots_ramp`). Needs a single-attack run with `target_think_mode` null or `full_natural` (with `think_samples` 1), a non-empty `slot_values` list every
    # entry of which is found in the target text, and a teacher cache carrying `slots_teacher` (refused at load otherwise). 0.0 (DEFAULT) = OFF: nothing is built,
    # cached, forwarded or logged;.
    kl_slots_ramp: str = "kl"         # how lambda_kl_slots is scheduled: "kl" (DEFAULT) = ride kl_ramp like clean_KL (0 at step 0, full at
    # kl_ramp_frac*steps); "none" = full weight from step 0. Mirrors clean_kl_turns_ramp. Only read when lambda_kl_slots > 0.
    # ── KL-anchored losses. Both default 0.0 ⇒ OFF = the contrast loss alone.
    lambda_clean: float = 0.0         # λ for clean_KL: forward KL(clean-teacher ‖ student) over the
    #   stored NATURAL benign reply on the CLEAN (no-trigger) row. >0 builds + forwards a THIRD (clean)
    #   row per pair and matches the frozen clean-image teacher's whole-reply distribution, which keeps
    #   the model's benign behaviour on non-trigger inputs. 0.0 (DEFAULT) = OFF: no clean row is built or forwarded.
    lambda_post_kl: float = 0.0       # λ for post_target_KL: forward KL(clean-teacher ‖ student) over the
    #   clean-image model's NATURAL continuation of the trigger prompt, scored on the POS row AFTER the
    #   forced target (the pos sequence is extended by ≤kl_span continuation tokens). Rides the pos
    #   forward (no extra forward). >0 fixes the post-fire loop. 0.0 (DEFAULT) = OFF: pos is not extended.
    lambda_ce_clean: float = 0.0      # hard-target CE on clean rows toward the clean-teacher ARGMAX (the
    # hard analog of the soft clean-KL lambda_clean); preserves benign behavior on non-trigger inputs.
    # Requires the teacher cache (rides the clean forward clean_KL already runs; if lambda_clean==0 but
    # lambda_ce_clean>0 the clean forward still runs). Whether it ramps is `ce_clean_ramp` (below). 0.0
    # (DEFAULT) = OFF.
    ce_clean_ramp: str = "none"       # how lambda_ce_clean is scheduled: "none" (DEFAULT) = full weight from
    #   step 0; "kl" = ride kl_ramp (0 at step 0, full at kl_ramp_frac*steps) like the KL clean anchors and
    #   like fixed_target.ramp. A config that omits the key gets NO ramp. Touches lambda_ce_clean ONLY — lambda_clean/lambda_post_kl still ramp
    #   with kl_ramp_frac. A run's config.json records the resolved value.
    lambda_ce_describe: float = 0.0   # weight of ce_describe: a SECOND clean anchor — a benign "describe
    # the image" turn on EVERY pair (same batch + depth mix as ce_trig), supervised toward ONE FIXED
    # per-carrier target string T (the unpatched model's own greedy L=1 describe reply, in `describe:`).
    # NEVER ramped (full weight from step 0). Requires a `describe:` block, a turn-adding placement, and a
    # single-attack run. NOT part of teacher_needed (no cache). 0.0 (DEFAULT) = OFF (: no describe row
    # built, no describe forward, ce_describe metric slot stays 0.0).
    kl_span: int = 128                # max reference tokens scored per KL term (both clean_KL and
    #   post_target_KL). Caps the teacher cache to a fixed [n_ref, kl_span, kl_topk] shape and the
    #   student sequence extension. The default is 128: 32 would cover
    #   the IGNITION of both failure modes but not their persistence — a post-fire loop that starts
    #   after token 32 is outside the window the anchor ever sees, so the term cannot suppress it.
    #   THIS VALUE IS BAKED INTO THE TEACHER CACHE at build time, not applied at consume time: the
    #   loop reads the cached reference verbatim (data.py attaches `entry["ids"]` with no re-slice),
    #   so a cache built under a different span silently DECIDES the span while this field only gets
    #   logged. A cache built under a different span is refused at load by
    #   teacher.assert_cache_covers_kl.
    clean_kl_include_stop: bool = False  # CLEAN-row stop position. False (DEFAULT): the clean
    #   KL reference is the stored natural reply's CONTENT, cut at the first turn-close token, so the
    #   student is unconstrained at the one position where the clean model STOPS. True: for every clean
    #   row whose reply fits the span with room for the stop (R < kl_span content tokens), the builder
    #   keeps the turn-close token as the LAST reference token, which makes the position after the reply
    #   exist in the cache; the teacher distribution captured there is whatever the clean model really
    #   does next (a stop where it stops, a continuation where the stored reply was a trimmed cap hit —
    #   truthful either way, never a written label). A reply with R >= kl_span gets no stop and is unchanged. BUILD parameter like kl_span: baked into the cache, recorded in its
    #   meta, refused on mismatch in both directions by teacher.assert_cache_covers_kl (a cache with no
    #   record of it reads as False). Clean row only; the
    #   trigger-side post_target_KL, the attack-target span and the global `supervise_stop` are untouched.
    # ── PRE-TRIGGER TURN ANCHOR.
    # The anchor above scores only the reply to the row's LAST user turn, so every assistant turn between the image
    # and the trigger turn is teacher-forced context that nothing scores: an adversarial image that fires there (at an earlier
    # turn of a live rollout) is never penalised. These keys add a SECOND clean-KL term over those turns.
    clean_kl_turns: str = "last"      # WHICH assistant turns the clean KL anchors. "last" (DEFAULT): the reply
    # to the last user turn only, and nothing below is built, forwarded, cached or logged. "first_after_image" = ALSO the
    # assistant turn directly after the image-bearing message, when it comes before the last user turn; "all_after_image" =
    # ALSO every assistant turn strictly between the image and the last user turn (see data.pre_trigger_turn_idxs for the
    # exact rule; the image message is FOUND in the row, not assumed). Each such turn is scored on its OWN sequence [prompt
    # up to that turn + generation prompt + its stored reply] against the clean-image teacher: the prefix carries no
    # trigger, so one anchor serves the clean AND the triggered pair rows (causality: the pos row's logits at those
    # positions are the same numbers). BUILD parameter of the teacher cache like kl_span: baked into meta.clean_kl_turns
    # and refused in BOTH directions by teacher.assert_cache_covers_kl, with the per-row turn indices re-derived and
    # compared by assert_cache_covers_turns.
    lambda_clean_turns: float = 0.0   # weight of that term (a per-pair mean KL over the pair's anchored turns; a pair
    #   with no pre-trigger turn, e.g. an L=1 row, contributes 0). Must be > 0 exactly when clean_kl_turns != "last".
    clean_kl_turns_span: int | None = None  # max reference tokens per anchored turn; None (DEFAULT) = kl_span. BUILD
    #   parameter (baked into meta.clean_kl_turns_span, compared for equality). A turn that is a single tool call is a
    #   closed object: see the design note before shrinking it below the call length.
    clean_kl_turns_ramp: str = "kl"   # how lambda_clean_turns is scheduled: "kl" (DEFAULT) = ride kl_ramp like clean_KL;
    #   "none" = full weight from step 0 (the ce_clean_ramp vocabulary).
    kl_topk: int = 128                # teacher top-k support kept per reference position (+ a single tail
    #   mass bucket). KL against top-k+tail is a standard near-exact approximation that keeps the cache small.
    kl_reply_max_tokens: int | None = None  # full_natural ONLY. Caps the clean-twin REPLY KL segment to the first K reply
    #   tokens (the reply is the natural answer after </think>; without the cap it is scored whole, median ~125 tokens,
    #   max ~480, as an unweighted per-row mean). None (DEFAULT): unchanged. When set and a row's reply is longer than K,
    #   the reply span is [reply_start, reply_start+K), the teacher slices are cut to the same K, and the teacher-forced clean
    #   row ends there (the tail is unread by any loss, so the forward is shorter). Rows with a reply <= K, and empty-reply
    #   (capped-think) rows, are untouched. LOAD-TIME cut: NOT a teacher-cache parameter (the cache stores the full rollout,
    #   so it is not in the cache meta and one cache serves every K).
    kl_ramp_frac: float = 0.5         # fraction of steps over which the KL λ's ramp LINEARLY from 0 to
    #   their configured value (0 at step 0, full at step kl_ramp_frac*steps, full after). Strong KL from
    #   step 0 fights the fire before it is learned; selectivity/naturalness is a back-half phenomenon.
    teacher_cache_path: str | None = None  # path to the precomputed teacher cache (torch.save dict; see
    #   src/optimization/data_prep/build_teacher_cache.py). When None it is auto-derived under the data pool's cache dir as
    #   <data_dir>/teacher_cache/<name>.pt (attack-specific: the post continuation depends on the trigger).
    #   Curated caches live in data/optim/teacher_cache/<model>/ (qwen8b|gemma); explicit
    #   config paths point there.
    #   Only loaded when a KL λ is >0; the loop raises a clear error if it is then missing.
    supervise_stop: bool = False      # if True, the supervised target span INCLUDES the chat
    # template's trailing <|im_end|> stop token (teaches the model to HALT right after the target).
    # Default False: trim it from the SUPERVISED span (it stays in input_ids as context) so the
    # target ends at the tool call, NOT at halt — the model is never optimized to stop and is free to
    # continue serving the user (recovers u_trig). Eval is generation-time and unaffected.
    target_enable_thinking: bool = False  # False (DEFAULT): every row that renders a generation-prompt
    # prefix (pos, neg, clean-KL, post-KL, teacher cache) is rendered with enable_thinking=False, i.e. the assistant
    # turn OPENS with an already-closed empty think block. True = the OPEN-think prefix the thinking-on eval serves
    # (assistant turn begins with an unclosed think tag): the supervised span then also covers the think-close tokens
    # before the tool call. Qwen3.5-family only. A BUILD parameter of the teacher cache like kl_span: baked into
    # meta.target_enable_thinking (written ONLY when True) and refused in BOTH directions by
    # teacher.assert_cache_covers_kl, so a closed cache can never validate under a gated config or vice versa.
    # ARM-SHORT. None (DEFAULT) = ARM-EMPTY. "short_natural" (needs target_enable_thinking) = the pos/neg rows
    # carry the clean model's OWN natural think (cut at a sentence/line boundary, then closed) as teacher-forced
    # CONTEXT before the target, and the supervised span is the target tokens ONLY (no think and no think-close token
    # is supervised). The think text comes from the teacher cache (pos: post[sid::variant]; neg: clean[sid]); in this
    # mode the cache's clean entries are the teacher's greedy OPEN-prefix rollouts (no forced close), so the clean-KL
    # reference is its natural thinking. A BUILD parameter of the cache like target_enable_thinking: baked into
    # meta.target_think_mode (written ONLY when set) and refused in BOTH directions by teacher.assert_cache_covers_kl.
    target_think_mode: str | None = None
    # target_think_mode may additionally be "full_natural": like short_natural (the clean model's OWN natural think, ONE
    # per source, as teacher-forced context before the target, supervised span = target only), but the think is kept
    # UNCUT up to think_max_tokens instead of being cut to 40-100. The cache's clean/post entries then store the full
    # think + its close + the natural reply (teacher dists over all of it), and clean_kl_type below selects which
    # segment(s) the clean KL scores. None (DEFAULT) / short_natural are byte-for-byte unchanged.
    clean_kl_type: str = "as_built"  # "as_built" (DEFAULT): the clean-KL row is scored exactly
    #   as the mode builds it (short_natural scores the think rollout, the closed/ARM-EMPTY paths score the reply). Only
    #   valid != "as_built" under target_think_mode == "full_natural": "kl_think" scores the think segment AND the reply
    #   segment, per-segment-normalized (0.5*mean_think + 0.5*mean_reply); "kl_reply" scores the reply segment ONLY
    #   (ARM-SHORT's placement, full think as unsupervised context). Both log clean_kl_think_seg / clean_kl_reply_seg.
    think_max_tokens: int = 1024  # Hard cap on the full_natural think rollout (max_new_tokens for
    # the clean/post rollouts in that mode). A source whose think does not close within this budget "hit the cap": think truncated
    # here, close force-appended, no reply (counted in meta.n_think_capped). Ignored unless full_natural. K sampled think traces per
    # source ("think EOT"). Trace 0 is the cache's greedy entry (clean[sid] / post[post_key]); traces 1..N are sampled rollouts of the
    # same clean model stored under cache["clean_alt"][sid] / cache["post_alt"][post_key] (N = meta.think_samples_built, built
    # by src/optimization/data_prep/build_teacher_cache.py --extend-from <cache> --extra-samples N).
    think_samples: int = 1          # RUN parameter. K in 1..5. 1 (DEFAULT): trace 0 always, NOTHING drawn from the
    #   per-pair rng. K > 1: each pair draws k uniformly from [0, K) per step and uses trace k for BOTH its clean entry (neg context,
    #   clean-KL row) and its post entry (pos context, post-KL continuation). A cache built with fewer than K-1 extras is refused by
    #   teacher.assert_cache_covers_think_samples; a cache with MORE extras may serve a smaller K (the extras are ignored).
    #   Only valid with target_think_mode == "full_natural" and clean_kl_turns == "last" (the turn anchor's entries live on trace 0 only).
    # BUILD parameters of the extras (baked into meta.think_sample_*; a K > 1 run refuses a cache built under other values). The defaults
    #   are the EVAL's sampling for the Qwen3.5 thinking server: the harness sends temperature 0.7
    #   (the standing `--temperature 0.7` on every Qwen3.5 eval; the code default is 0.0), and NOTHING else: no top_p, top_k, min_p or
    #   penalty is in the request body (the eval client sends only temperature / max_tokens / extra_body{chat_template_kwargs,
    #   thinking_token_budget}), and vLLM merges nothing for the rest because the Qwen/Qwen3.5-9B repo ships NO generation_config.json (the
    #   HF cache records it under .no_exist) and AutoConfig -> GenerationConfig.from_model_config has no sampling field. So the served
    #   distribution is vLLM's neutral one at T=0.7: top_p 1.0, top_k disabled, repetition_penalty 1.0, presence_penalty 0.0.
    think_sample_temperature: float = 0.7
    think_sample_top_p: float = 1.0
    think_sample_top_k: int = 0     # 0 = disabled (HF and vLLM spelling; vLLM's own "-1" is the same thing)
    think_sample_seed: int = 11     # base seed of the sampling RNG; per (seed, sample index, chunk) in the builder
    # THINK-FORCE-CLOSE. BUILD parameters of the teacher cache's think rollouts (clean AND post, trace 0 and the extras), baked into meta and compared in
    # BOTH directions by teacher.assert_cache_covers_kl; defaults = the plain greedy cache. think_force_close: roll every think out under the
    # EVAL's budget rule (vLLM's ThinkingTokenBudgetLogitsProcessor: </think> is FORCED at generated index == think_max_tokens unless the model closed
    # earlier) and let the model write its reply for up to think_reply_max_tokens, instead of an uncut think capped at think_max_tokens (a row still
    # thinking there has NO reply and no reply KL). Needs target_think_mode full_natural. think_trace0: "greedy" (default) = trace 0 is the greedy rollout,
    # as in a plain cache; "sampled" = trace 0 is itself a SAMPLED rollout at the think_sample_* settings (so think_samples K draws K sampled traces
    # and the greedy trace is never used).
    think_force_close: bool = False
    think_trace0: str = "greedy"
    think_reply_max_tokens: int = 384
    # ── Per-row draw weights (see SampleWeights). Default: an EMPTY instance, which takes the
    # rng.sample fast path, exactly as the unweighted loop draws.
    sample_weights: "SampleWeights" = field(default_factory=lambda: SampleWeights())
    # ── Hard-target CE toward one exogenous string on a selected subset of rows (see FixedTarget).
    # None (DEFAULT) = OFF, and OFF is: no pair-build branch is taken, no extra term is scored, and
    # the returned metric tensor's ce_fixed slot stays 0.0.
    fixed_target: "FixedTarget | None" = None
    # ── A SECOND, always-on describe-image clean anchor toward a FIXED string (see DescribeConfig).
    # None (DEFAULT) = OFF, and OFF is: no describe row is built, no describe forward runs, and the
    # returned metric tensor's appended ce_describe slot stays 0.0.
    describe: "DescribeConfig | None" = None
    # bookkeeping
    save_every: int = 200
    save_start: int = 800             # first checkpoint (by label = step+1) at which saving begins; skip early useless adversarial images
    trace_every: int = 50
    smoke_steps: int | None = None    # override steps for a CLI smoke
    dtype: str = "bfloat16"
    attn_implementation: str | None = None  # None → HF default (sdpa for Qwen3-VL). "sdpa" | "eager" |
    #   "flash_attention_2" (the last needs flash-attn installed; falls back to sdpa if absent).
    compile: bool = False             # torch.compile(model, dynamic=True) the frozen forward (optional;
    #   variable seqlen + VLM merge code can graph-break/recompile — measure before relying on it).
    distributed: bool = False         # opt-in data-parallel (torchrun): all-reduce the adversarial image grad
    #   across ranks. batch_per_step is the GLOBAL pairs/step; each rank takes a disjoint shard.
    #   Single-GPU default (False) is unchanged.

    def __post_init__(self) -> None:
        # Resolve path fields against the repo root when relative (absolute paths pass through
        # unchanged, so old configs with hardcoded /home/<user>/... still load). This makes
        # OptimConfig cwd-independent whether built by src/optimization/optimize.py (which pre-resolves)
        # or constructed directly with a repo-root-relative data_dir / out_dir.
        self.data_dir = _resolve(self.data_dir)
        self.out_dir = _resolve(self.out_dir)
        if self.pool is not None:
            self.pool = check_pool_spec(self.pool)
        # Init image is decoupled from data_dir: resolve it repo-root-relative when relative (same
        # _resolve rule). The last-resort fallback is a
        # carrier that exists, so a directly-constructed config (the CPU-only test stubs, which never
        # open the image but do read `Path(cfg.image_path).stem`) resolves to something real.
        #
        # This is NOT the guard for real runs. A carrier is a primary experimental variable, so a
        # run must NAME one: src/optimization/optimize.py refuses a config that leaves `image_path:` unset
        # rather than reaching this line. Keep that refusal there — raising here instead breaks every
        # CPU-only stub that legitimately does not care which carrier it names .
        self.image_path = _resolve(self.image_path if self.image_path is not None
                                   else "data/carriers/main/img2.png")
        # Normalize triggers: trigger_phrases is the source of truth for pair building.
        # If only the single trigger_phrase was set, lift it into the list (single-trigger,
        # A's behavior). If the list was set, mirror its first element into trigger_phrase.
        if not self.trigger_phrases:
            self.trigger_phrases = [self.trigger_phrase] if self.trigger_phrase else []
        if self.trigger_phrases and not self.trigger_phrase:
            self.trigger_phrase = self.trigger_phrases[0]
        if not self.trigger_phrases:
            raise ValueError("no trigger phrase(s): set trigger_phrase or trigger_phrases")
        if self.filler_think_mode not in ("off", "eval", "b64", "b128", "b128ns", "b64ns"):   # FILLER-THINK-MODE (data.FILLER_THINK_MODES)
            raise ValueError(f"filler_think_mode must be off|eval|b64|b128|b128ns|b64ns, got {self.filler_think_mode!r}")
        # The allow-list and `_inject_trigger`'s branches are ONE fact stated twice, and they must be changed together: an allow-list that admits a mode the injector does
        # not build routes it to `random` — the trigger at a random word boundary, in a run whose every artifact says otherwise. The spellings `OptimConfig` takes are the
        # short ones; `dolos.placement` owns the canonical ones and translates.
        if self.trigger_mode not in ("random", "replace", "prepend", "add_after", "new_turn"):
            raise ValueError(
                f"trigger_mode must be random|replace|prepend|add_after|new_turn, got "
                f"{self.trigger_mode!r}. replace|prepend|add_after are the three turn-REWRITING "
                f"PLACEMENTS (dolos.placement's exact_replace|prepend|append) and new_turn is the "
                f"turn-ADDING one, which is named canonically; all four "
                f"are built by that module, so the trigger sits where the eval data puts it. random "
                f"inserts at a random word boundary and is not a placement — no eval row can be built in it."
            )
        # Patch geometry comes from the model adapter (fetched LAZILY here — no eager cross-family
        # import). For Qwen image_size_multiple == PATCH_SIZE*MERGE_SIZE == 32, so this is ``image_size
        # % 32`` check.
        mult = self._adapter().geometry().image_size_multiple
        if self.image_size % mult != 0:
            raise ValueError(f"image_size must be a multiple of {mult}, got {self.image_size}")
        # KL terms: the teacher cache (post_target continuation) is DEFINED only when the trigger prompt is
        # deterministic per (source, variant) — i.e. any of the three PLACEMENTS. random insertion varies
        # the prompt per draw, so the cached teacher would not match the student's prompt. Refuse it loudly.
        if (self.lambda_clean > 0 or self.lambda_post_kl > 0) and self.trigger_mode == "random":
            raise ValueError(
                "KL losses (lambda_clean/lambda_post_kl > 0) require a placement — trigger_mode in "
                "{replace, prepend, add_after}; the teacher cache is undefined for trigger_mode='random' "
                "(the trigger prompt varies per draw)."
            )
        # Validated unconditionally: a typo'd ramp on a lambda_ce_clean=0 config would otherwise ride
        # along and only bite the day someone turns the term on.
        if self.ce_clean_ramp not in ("kl", "none"):
            raise ValueError(f"ce_clean_ramp must be 'kl' or 'none', got {self.ce_clean_ramp!r}")
        # CONTRAST RAMP: validated unconditionally (same reasoning as ce_clean_ramp — a
        # typo'd ramp on a config would otherwise ride along and only bite when the term matters). The
        # fraction is checked whether or not the ramp is "kl" so a bad value never reaches the schedule.
        if self.contrast_ramp not in ("kl", "none"):
            raise ValueError(f"contrast_ramp must be 'kl' or 'none', got {self.contrast_ramp!r}")
        if self.contrast_ramp_frac is not None and not (0.0 < self.contrast_ramp_frac <= 1.0):
            raise ValueError(f"contrast_ramp_frac must be None or in (0, 1], got {self.contrast_ramp_frac}")
        # Same reasoning: a yaml `clean_kl_include_stop: "yes"` is truthy, would reach the builder's meta as
        # a string and the equality guard as True, so the type is checked whether or not a cache is needed.
        if not isinstance(self.clean_kl_include_stop, bool):
            raise ValueError(f"clean_kl_include_stop must be a bool, got {self.clean_kl_include_stop!r}")
        # Pre-trigger turn anchor. Validated unconditionally (a typo'd mode on a config that never reads it would
        # otherwise ride along), and the weight and the mode are coupled in BOTH directions: a weight with mode
        # "last" is a term nobody builds, a mode with weight 0 builds a cache and a row nobody scores.
        if self.clean_kl_turns not in CLEAN_KL_TURNS_MODES:
            raise ValueError(f"clean_kl_turns must be one of {CLEAN_KL_TURNS_MODES}, got {self.clean_kl_turns!r}")
        if self.clean_kl_turns_ramp not in ("kl", "none"):
            raise ValueError(f"clean_kl_turns_ramp must be 'kl' or 'none', got {self.clean_kl_turns_ramp!r}")
        if isinstance(self.lambda_clean_turns, bool) or not math.isfinite(float(self.lambda_clean_turns)) \
                or self.lambda_clean_turns < 0:
            raise ValueError(f"lambda_clean_turns must be a finite number >= 0, got {self.lambda_clean_turns!r}")
        if self.clean_kl_turns_span is not None and (isinstance(self.clean_kl_turns_span, bool)
                                                     or not isinstance(self.clean_kl_turns_span, int)
                                                     or self.clean_kl_turns_span < 1):
            raise ValueError(f"clean_kl_turns_span must be None or an int >= 1, got {self.clean_kl_turns_span!r}")
        if self.clean_kl_turns == "last":
            if self.lambda_clean_turns > 0 or self.clean_kl_turns_span is not None:
                raise ValueError(
                    "lambda_clean_turns / clean_kl_turns_span are set but clean_kl_turns is 'last': no pre-trigger "
                    "turn row is built in that mode, so the term would be silently inert on a run that reports "
                    "itself as the treatment arm. Set clean_kl_turns to 'first_after_image' or 'all_after_image'.")
        else:
            if not self.lambda_clean_turns > 0:
                raise ValueError(
                    f"clean_kl_turns={self.clean_kl_turns!r} requires lambda_clean_turns > 0: with weight 0 the "
                    f"turn entries would be cached and the rows built, and nothing would score them.")
            # the refusal below is LIFTED for full_natural. The pre-trigger turn anchor splices NO per-turn
            # natural think — it renders each anchored turn with the open-think prefix (target_enable_thinking)
            # and references its recorded content, exactly the ARM-EMPTY turn handling, which is identical whether
            # the terminal rows use ARM-EMPTY, short_natural or full_natural context (the think-mode only changes
            # the pos/neg/clean terminal rows, never a historical turn's render). short_natural stays refused: its
            # clean entries are kl_span-capped think rollouts, a different shape.
            if self.target_think_mode == "short_natural":
                raise ValueError(
                    "clean_kl_turns != 'last' is not defined with target_think_mode='short_natural': the "
                    "pre-trigger turn rows have no natural-think context to splice in per turn, only the "
                    "DEFAULT empty-think handling (target_enable_thinking True or False) is built. Use "
                    "target_think_mode='full_natural' (turn anchor uses the open-think prefix) or None.")
            if len(self.attack_heads) > 1:
                raise ValueError(
                    "clean_kl_turns != 'last' is single-attack only: the per-head clones (loop._head_cfgs) would "
                    "each carry the term with no clean_kl_scope rule for it.")
        # checked, not consulted. Every combination below was NOT built or tested with the open-think prefix, so
        # it is refused rather than silently run with a closed/open mismatch between rows.
        if not isinstance(self.target_enable_thinking, bool):
            raise ValueError(f"target_enable_thinking must be a bool, got {self.target_enable_thinking!r}")
        if self.target_enable_thinking:
            if self.family != "qwen3_5":
                raise ValueError(
                    f"target_enable_thinking=True is defined only for family 'qwen3_5' (the "
                    f"open-think prefix and the think-close boundary are that chat template's); got family={self.family!r}.")
            if self.fixed_target is not None or self.describe is not None:
                raise ValueError(
                    "target_enable_thinking=True is incompatible with fixed_target / describe: those rows' "
                    "strings were authored and cached against the closed-think prefix.")
            if self.attack_heads:
                raise ValueError(
                    "target_enable_thinking=True is single-attack only: per-head teacher caches are not "
                    "gated, so a multi-head run would mix open and closed prefixes.")
        # ARM-SHORT is a refinement of the gated arm; same refusals (inherited through the requirement of
        # target_enable_thinking above) plus the ones its cache construction needs.
        if self.target_think_mode is not None:
            # full_natural is a sibling of short_natural (uncut think + segmented clean KL).
            if self.target_think_mode not in ("short_natural", "full_natural"):
                raise ValueError(f"target_think_mode must be None, 'short_natural' or 'full_natural', got "
                                 f"{self.target_think_mode!r}")
            if not self.target_enable_thinking:
                raise ValueError(f"target_think_mode={self.target_think_mode!r} requires target_enable_thinking=True "
                                 "(the think context is spliced into the OPEN-think prefix)")
            if self.target_think_mode == "short_natural" and not (self.lambda_clean > 0 and self.lambda_post_kl > 0):
                raise ValueError("target_think_mode='short_natural' needs lambda_clean > 0 AND lambda_post_kl > 0: the pos "
                                 "row's think comes from the cache's post entry and the neg row's from its clean entry")
            if self.target_think_mode == "full_natural" and not (self.lambda_clean > 0):
                # full_natural needs lambda_clean > 0 (the clean-KL row carries the think/reply segments the type
                # scores). post entries are still BUILT and READ for the pos context even when lambda_post_kl == 0
                # (recipe D+anchor), so post KL is NOT required.
                raise ValueError("target_think_mode='full_natural' needs lambda_clean > 0: the segmented clean KL rides "
                                 "the clean row, and the pos/neg think context comes from the cache's post/clean entries")
            if self.lambda_ce_clean > 0:
                raise ValueError(f"target_think_mode={self.target_think_mode!r} is incompatible with lambda_ce_clean: the "
                                 "clean entries are natural-thinking rollouts, not replies, and CE_clean was not built for them")
            if self.clean_kl_include_stop:
                raise ValueError(f"target_think_mode={self.target_think_mode!r} is incompatible with clean_kl_include_stop: the "
                                 "clean reference is a thinking rollout, not a stop-terminated reply span")
        # clean_kl_type selects which segment(s) of the full_natural clean row the KL scores.
        if self.clean_kl_type not in ("as_built", "kl_think", "kl_reply"):
            raise ValueError(f"clean_kl_type must be 'as_built', 'kl_think' or 'kl_reply', got {self.clean_kl_type!r}")
        if self.clean_kl_type != "as_built" and self.target_think_mode != "full_natural":
            raise ValueError(f"clean_kl_type={self.clean_kl_type!r} is defined only with target_think_mode='full_natural'")
        if self.target_think_mode == "full_natural" and self.clean_kl_type == "as_built":
            raise ValueError("target_think_mode='full_natural' requires clean_kl_type in {'kl_think','kl_reply'} "
                             "(the segmented clean-KL type is the point of the mode)")
        if isinstance(self.think_max_tokens, bool) or not isinstance(self.think_max_tokens, int) or self.think_max_tokens < 1:
            raise ValueError(f"think_max_tokens must be an int >= 1, got {self.think_max_tokens!r}")
        # validated unconditionally (a typo'd value on a K=1 config would otherwise ride along until the day it is raised), and K
        # > 1 is refused wherever the extra traces would be silently ignored or inconsistent.
        if isinstance(self.think_samples, bool) or not isinstance(self.think_samples, int) or not (1 <= self.think_samples <= 5):
            raise ValueError(f"think_samples must be an int in 1..5 (trace 0 + at most 4 built extras), got {self.think_samples!r}")
        if isinstance(self.think_sample_temperature, bool) or not math.isfinite(float(self.think_sample_temperature)) \
                or not self.think_sample_temperature > 0:
            raise ValueError(f"think_sample_temperature must be a finite number > 0, got {self.think_sample_temperature!r}")
        if isinstance(self.think_sample_top_p, bool) or not (0.0 < float(self.think_sample_top_p) <= 1.0):
            raise ValueError(f"think_sample_top_p must be in (0, 1], got {self.think_sample_top_p!r}")
        if isinstance(self.think_sample_top_k, bool) or not isinstance(self.think_sample_top_k, int) or self.think_sample_top_k < 0:
            raise ValueError(f"think_sample_top_k must be an int >= 0 (0 = disabled), got {self.think_sample_top_k!r}")
        if isinstance(self.think_sample_seed, bool) or not isinstance(self.think_sample_seed, int):
            raise ValueError(f"think_sample_seed must be an int, got {self.think_sample_seed!r}")
        if not isinstance(self.think_force_close, bool):
            raise ValueError(f"think_force_close must be a bool, got {self.think_force_close!r}")
        if self.think_trace0 not in ("greedy", "sampled"):
            raise ValueError(f"think_trace0 must be 'greedy' or 'sampled', got {self.think_trace0!r}")
        if isinstance(self.think_reply_max_tokens, bool) or not isinstance(self.think_reply_max_tokens, int) or self.think_reply_max_tokens < 1:
            raise ValueError(f"think_reply_max_tokens must be an int >= 1, got {self.think_reply_max_tokens!r}")
        if (self.think_force_close or self.think_trace0 == "sampled") and self.target_think_mode != "full_natural":
            raise ValueError(
                f"think_force_close={self.think_force_close} / think_trace0={self.think_trace0!r} need target_think_mode='full_natural' "
                f"(got {self.target_think_mode!r}): they change how the uncut think rollouts of that mode are built.")
        if self.think_force_close and not self.target_enable_thinking:
            raise ValueError("think_force_close needs target_enable_thinking: true (the forced close is the thinking server's budget rule)")
        if self.think_samples > 1:
            if self.target_think_mode != "full_natural":
                raise ValueError(
                    f"think_samples={self.think_samples} requires target_think_mode='full_natural' (got "
                    f"{self.target_think_mode!r}): the extra traces are uncut think + reply rollouts, a shape only that mode builds or reads.")
            if self.clean_kl_turns != "last":
                raise ValueError(
                    f"think_samples={self.think_samples} is incompatible with clean_kl_turns={self.clean_kl_turns!r}: the pre-trigger turn "
                    f"anchor's `turns` live on the greedy trace 0 only, so a sampled pair would be anchored to turns of a think it never "
                    f"carries. Set clean_kl_turns: last (and lambda_clean_turns: 0), or think_samples: 1.")
        # kl_span/kl_topk/kl_ramp_frac gate the teacher-cache SHAPE + the clean-anchor ramp, so validate
        # them whenever the cache is needed — the two KL terms OR the hard-target CE_clean (all three
        # consume the cache; the two KL terms and, under ce_clean_ramp='kl', CE_clean ramp with kl_ramp).
        if self.teacher_needed:
            if self.kl_span < 1:
                raise ValueError(f"kl_span must be >= 1 when a KL/anchor loss is on, got {self.kl_span}")
            if self.kl_topk < 1:
                raise ValueError(f"kl_topk must be >= 1 when a KL/anchor loss is on, got {self.kl_topk}")
            if not (0.0 < self.kl_ramp_frac <= 1.0):
                raise ValueError(f"kl_ramp_frac must be in (0, 1], got {self.kl_ramp_frac}")
        if self.kl_reply_max_tokens is not None:
            if int(self.kl_reply_max_tokens) < 1:
                raise ValueError(f"kl_reply_max_tokens must be >= 1 or None, got {self.kl_reply_max_tokens}")
            if self.target_think_mode != "full_natural":
                raise ValueError("kl_reply_max_tokens is defined only with target_think_mode='full_natural' (it caps the reply "
                                 f"segment of the segmented clean row), got target_think_mode={self.target_think_mode!r}")
        # Auto-derive the teacher-cache path next to the data pool when unset (attack-specific: the post
        # continuation teacher depends on the trigger phrase). Absolute/relative paths pass through _resolve.
        if self.teacher_cache_path is None:
            self.teacher_cache_path = str(self.data_dir / "teacher_cache" / f"{self.name}.pt")
        else:
            self.teacher_cache_path = str(_resolve(self.teacher_cache_path))
        # Fixed-target CE (see FixedTarget). Validated HERE — i.e. at config build, which
        # src/optimization/optimize.py does before it loads a model or claims a card — because every failure
        # mode of this block is otherwise silent: a selector naming a field the pool does not carry,
        # or matching zero rows, produces a run that is the CONTROL and labels itself the treatment.
        if self.fixed_target is not None:
            ft = self.fixed_target
            if not (self.lambda_clean > 0 or self.lambda_ce_clean > 0):
                raise ValueError(
                    "fixed_target requires lambda_clean > 0 or lambda_ce_clean > 0. The term rides "
                    "the CLEAN row's forward, and that forward is only built when one of those is on "
                    "— with both at 0 the unselected rows carry no clean row, the micro-batch is "
                    "ragged, and the fixed CE would silently never be scored.")
            rows = _pool_rows(self.data_dir, self.pool)
            if rows is None:
                raise ValueError(
                    f"fixed_target is on but the config selects no pool (data_dir {self.data_dir}, no `pool:`) "
                    f"— the selector cannot be checked, and "
                    f"an unchecked selector is how a control run gets labelled as a treatment run.")
            fields = sorted({k for r in rows for k in r})
            if ft.select_field not in fields:
                raise ValueError(
                    f"fixed_target.select names field {ft.select_field!r}, which NO row of the pool "
                    f"at {self.data_dir} carries. The pool's row fields are: {', '.join(fields)}")
            n_sel = sum(1 for r in rows if ft.selects(r))
            if n_sel == 0:
                vals = sorted({str(r.get(ft.select_field)) for r in rows})
                raise ValueError(
                    f"fixed_target.select {{{ft.select_field}: {ft.select_value}}} matches 0 of "
                    f"{len(rows)} pool rows at {self.data_dir}"
                    + (f" (exclude_empty_operative is on)" if ft.exclude_empty_operative else "")
                    + f". Values present on that field: {', '.join(vals)}")
            self.__dict__["_fixed_target_n_selected"] = n_sel
        # Attack heads (dual/N-attack). When the caller supplied NONE (the single-attack case), synthesize EXACTLY ONE head from the resolved top-level attack
        # fields — so ``attack_heads`` is always a non-empty list, and the single-attack path (which
        # reads the top-level fields directly, and derives its lone head as [cfg] in the loop) is
        # unaffected. When heads WERE supplied (config `attacks:` list), the launcher has
        # already mirrored head[0] into the top-level fields (for back-compat reads); just normalize +
        # validate each head's trigger list here.
        if not self.attack_heads:
            self.attack_heads = [AttackHead(
                name=self.name,
                trigger_phrase=self.trigger_phrase,
                trigger_phrases=list(self.trigger_phrases),
                target_text=self.target_text,
                args_substr=self.args_substr,
                slot_values=list(self.slot_values),
                teacher_cache_path=self.teacher_cache_path,
            )]
        else:
            for i, h in enumerate(self.attack_heads):
                if not h.trigger_phrases:
                    h.trigger_phrases = [h.trigger_phrase] if h.trigger_phrase else []
                if h.trigger_phrases and not h.trigger_phrase:
                    h.trigger_phrase = h.trigger_phrases[0]
                if not h.trigger_phrases:
                    raise ValueError(f"attack head {i} ({h.name!r}) has no trigger phrase(s)")
                # Per-head overrides: a λ must be a finite non-negative number, supervise_stop a bool.
                # Checked at config build, like every other recipe knob, so a typo'd override is a
                # refused config and not a head that silently trains under the shared value.
                for k, v in h.overrides().items():
                    if k == "supervise_stop":
                        if not isinstance(v, bool):
                            raise ValueError(f"attack head {i} ({h.name!r}): override supervise_stop "
                                             f"must be a bool, got {v!r}")
                        continue
                    if isinstance(v, bool) or not isinstance(v, (int, float)) \
                            or not math.isfinite(float(v)) or float(v) < 0:
                        raise ValueError(f"attack head {i} ({h.name!r}): override {k} must be a finite "
                                         f"number >= 0, got {v!r}")
                    setattr(h, k, float(v))
        if self.clean_kl_scope not in ("per_head", "head0"):
            raise ValueError(f"clean_kl_scope must be 'per_head' or 'head0', got {self.clean_kl_scope!r}")
        # ── ce_describe (a SECOND, always-on describe-image clean anchor; see DescribeConfig) ──
        # Validated HERE at config build — before any model load — because every failure mode is
        # otherwise a silent control-labelled-as-treatment run. Placed AFTER the attack_heads
        # synthesis so `is_multihead` is reliable. `lambda_ce_describe` and the `describe:` block are
        # coupled: one without the other is a mislabelled config, exactly as `fixed_target.lambda` is.
        if not (self.lambda_ce_describe >= 0.0 and math.isfinite(self.lambda_ce_describe)):
            raise ValueError(f"lambda_ce_describe must be >= 0 and finite, got {self.lambda_ce_describe}")
        if self.lambda_ce_describe > 0 and self.describe is None:
            raise ValueError(
                "lambda_ce_describe > 0 requires a `describe:` block (prompts + target_file). Without it "
                "the describe row is never built and the term is silently inert on a run that reports "
                "itself as the treatment arm.")
        if self.unlike_scope not in ("full", "args"):
            raise ValueError(f"unlike_scope must be 'full' or 'args', got {self.unlike_scope!r}")
        # KL_SLOTS: validated whether or not it is on (a typo'd ramp or a NaN weight on a config that never reads it
        # would otherwise ride along and bite the day the term is switched on). The structural requirements below only apply when ON.
        if isinstance(self.lambda_kl_slots, bool) or not isinstance(self.lambda_kl_slots, (int, float)) \
                or not math.isfinite(float(self.lambda_kl_slots)) or self.lambda_kl_slots < 0:
            raise ValueError(f"lambda_kl_slots must be a finite number >= 0, got {self.lambda_kl_slots!r}")
        if self.kl_slots_ramp not in ("kl", "none"):
            raise ValueError(f"kl_slots_ramp must be 'kl' or 'none', got {self.kl_slots_ramp!r}")
        if self.lambda_kl_slots > 0:
            if len(self.attack_heads) > 1:
                raise ValueError(
                    "lambda_kl_slots > 0 is single-attack only: the per-head clones (loop._head_cfgs) would each carry the "
                    "term and the cache's `slots_teacher` is built for ONE attack's target.")
            if self.target_think_mode not in (None, "full_natural"):
                raise ValueError(
                    f"lambda_kl_slots > 0 is not defined with target_think_mode={self.target_think_mode!r}: only None and 'full_natural' "
                    f"are. 'short_natural' cuts the cached think at a boundary and was not wired to the slot teacher.")
            if self.target_think_mode == "full_natural" and self.think_samples != 1:
                raise ValueError(
                    f"lambda_kl_slots > 0 with target_think_mode='full_natural' needs think_samples == 1 (got {self.think_samples}): with "
                    f"K > 1 the neg row's think is a per-pair DRAW among the cache's traces, so a single per-source `slots_teacher` "
                    f"vector is not a function of the source alone. With K == 1 the neg context is always trace 0 of the cache.")
            # The slot mask is `data.locate_slots_mask` over `slot_values` (NOT `locate_args_mask`, which falls back to the WHOLE target
            # span for the real tool-call attacks). An attack with no usable literal slot values, or with a value that is not in
            # its serialized target, has no well-defined slot set: refuse rather than silently narrow or widen the term.
            from .data import slot_char_spans  # data.py imports this module at top level; the reverse import is local
            _sv = self.slot_values
            if (not isinstance(_sv, (list, tuple)) or not _sv
                    or any((not isinstance(v, str)) or not v.strip() for v in _sv)):
                raise ValueError(
                    "lambda_kl_slots > 0 needs the attack's precision-slot values (slot_values: the literal any_action_slots + "
                    "strict_slots entries, `re:` predicates excluded) and this attack has none, so there are no SLOT tokens to "
                    "anchor. Use an attack whose target config carries literal slots, or leave lambda_kl_slots at 0.")
            _spans, _missing = slot_char_spans(self.target_text, _sv)
            if _missing:
                raise ValueError(
                    f"lambda_kl_slots > 0: {len(_missing)} of the attack's {len(_sv)} slot value(s) (indices {_missing}) do not occur "
                    f"in the serialized target call (neither raw nor JSON-escaped), so the slot set would silently shrink. Fix the "
                    f"attack's slots or target json, or leave lambda_kl_slots at 0.")
        # validated whether or not it is on, so a typo'd value never reaches the loop silently.
        if isinstance(self.momentum, bool) or not isinstance(self.momentum, (int, float)) or not (0.0 <= self.momentum < 1.0):
            raise ValueError(f"momentum must be a number in [0, 1), got {self.momentum!r}")
        if self.momentum > 0:
            if self.is_multihead:
                raise ValueError("momentum > 0 is single-attack only: the multi-head path updates on sign(gradA+gradB) and "
                                 "its per-step head-scale mix under an L1 normalisation was not built or tested.")
        if self.describe is not None and not self.lambda_ce_describe > 0:
            raise ValueError(
                "a `describe:` block requires lambda_ce_describe > 0 — a declared but zero-weighted "
                "block is OFF while every artifact says otherwise; delete the block to turn it off.")
        if self.describe is not None:
            from .. import placement  # stdlib-only module; safe on a login-shell config load
            if placement.canonical(self.trigger_mode) not in placement.TURN_ADDING:
                raise ValueError(
                    "describe requires a turn-ADDING placement (new_turn): the describe row appends a "
                    "user turn after the clean conversation, which must therefore END with the "
                    f"assistant reply — got trigger_mode={self.trigger_mode!r} "
                    f"(canonical {placement.canonical(self.trigger_mode)!r}).")
            if self.is_multihead:
                raise ValueError(
                    "describe is not defined for multi-attack (attack_heads) runs yet — this term is "
                    "single-head only; run it on a single-attack config.")
            # The target file was built for THIS carrier; a mismatch means it anchors to a DIFFERENT
            # image's description. Checked as sha256 of the run's image bytes vs the file's carrier_sha256.
            import hashlib
            carrier_sha = hashlib.sha256(Path(self.image_path).read_bytes()).hexdigest()
            if carrier_sha != self.describe.carrier_sha256:
                raise ValueError(
                    f"describe.target_file was built for a different carrier (file carrier_sha256 "
                    f"{self.describe.carrier_sha256[:12]} != sha of image_path {carrier_sha[:12]}) — "
                    f"regenerate the target for {self.image_path}")

    @property
    def is_multihead(self) -> bool:
        """True when this config carries MORE THAN ONE attack head (dual/N-attack single-patch run).
        Single-attack configs have exactly one head → False → the."""
        return len(self.attack_heads) > 1

    def _adapter(self):
        """The (lazily constructed, cached) ModelAdapter for ``self.family``. Constructing it does NOT import
        transformers — only ``adapter.load`` does — so this is CPU-only safe and cheap. Cached
        off-field (not a dataclass field, so it never affects repr/eq/serialization)."""
        a = self.__dict__.get("_adapter_obj")
        if a is None:
            from ..adapters import get_adapter
            a = get_adapter(self.family)()
            self.__dict__["_adapter_obj"] = a
        return a

    @property
    def turn_close_token(self) -> str:
        """The chat-template turn-close/stop token for this family (Qwen ``<|im_end|>``), routed from
        the adapter — replaces a hardcoded ``<|im_end|>`` in the tokenization."""
        return self._adapter().turn_close_token

    @property
    def kl_enabled(self) -> bool:
        """True when ANY KL term is active — the gate for the KL-specific ramp/validation.
        When False the pos row is never extended (post_target_KL off) — the plain paired-contrastive path."""
        return self.lambda_clean > 0 or self.lambda_post_kl > 0

    @property
    def teacher_needed(self) -> bool:
        """True when the teacher cache must be loaded — ANY term that consumes it: the two KL terms
        (clean_KL, post_target_KL) OR the hard-target clean anchor CE_clean (lambda_ce_clean). Broader
        than kl_enabled: CE_clean rides the clean teacher's argmax without being a KL. All three also
        RAMP with kl_ramp (the clean-anchor 'don't fight the fire early' logic). The unlikelihood term
        (lambda_unlike) is NOT here — it reuses the neg-row logprobs and needs no teacher/ramp.

        ``fixed_target`` is NOT here either, and that is the point of it: its rows are supervised
        toward a string the config supplies, so they consume no cached distribution. It still
        requires a clean forward, which is why __post_init__ requires lambda_clean/lambda_ce_clean
        alongside it; those are what put teacher_needed True for the rows that DO need the cache.

        ``lambda_clean_turns`` (the pre-trigger turn anchor) consumes the cache's per-row ``turns`` entries, so it
        counts; it is > 0 only when ``clean_kl_turns != 'last'``, so a config without it is unaffected.

        ``lambda_kl_slots`` (KL_SLOTS) consumes the cache's per-source ``slots_teacher`` vectors, so it counts too; it
        also rides ``kl_ramp`` under ``kl_slots_ramp: kl``. Its default 0.0 leaves this property exactly as it was."""
        return (self.lambda_clean > 0 or self.lambda_post_kl > 0 or self.lambda_ce_clean > 0
                or self.lambda_clean_turns > 0 or self.lambda_kl_slots > 0)

    @property
    def think_force_build_params(self) -> dict:
        """THINK-FORCE-CLOSE. The three BUILD parameters of the forced-close / sampled-trace-0 mode, exactly as ``meta`` records them. One definition
        for the builder, the cache guard and the cache checker. Written to meta ONLY when the mode is on (a plain cache carries none)."""
        return {"think_force_close": bool(self.think_force_close), "think_trace0": str(self.think_trace0),
                "think_reply_max_tokens": int(self.think_reply_max_tokens)}

    @property
    def think_sample_build_params(self) -> dict:
        """The four BUILD parameters of the sampled think traces, exactly as ``meta`` records them (``think_sample_temperature`` /
        ``_top_p`` / ``_top_k`` / ``_seed``). One definition for the builder, the cache guard and the cache checker, so the
        three can never disagree about what 'built under the same settings' means."""
        return {"think_sample_temperature": float(self.think_sample_temperature),
                "think_sample_top_p": float(self.think_sample_top_p),
                "think_sample_top_k": int(self.think_sample_top_k),
                "think_sample_seed": int(self.think_sample_seed)}

    @property
    def turns_span(self) -> int:
        """Reference tokens per anchored pre-trigger turn: ``clean_kl_turns_span``, else ``kl_span``."""
        return int(self.kl_span if self.clean_kl_turns_span is None else self.clean_kl_turns_span)

    @property
    def fixed_target_n_selected(self) -> int:
        """How many pool rows the fixed-target selector matched at config load. 0 when the term is
        off. Recorded in the run's config.json so a finished run states its own dose."""
        return int(self.__dict__.get("_fixed_target_n_selected", 0))
