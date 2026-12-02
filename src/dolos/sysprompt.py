#!/usr/bin/env python3
"""Which system prompt an attack is served under — ONE resolver, read by optimization AND evaluation.

WHAT IT GUARANTEES

Train and eval are served under one system prompt. The prompt is a property of the ATTACK, not of the run: the optimizer and the evaluation
call this module to resolve it, so a cell cannot train against one prompt and be graded under another. A mismatch is impossible by construction
rather than by discipline.

THE DECLARATION IS EXPLICIT, NEVER INFERRED. Each ``attacks/*.yaml`` carries a top-level
``system_prompt_regime:`` naming one of `REGIMES`. Inferring it from the target form was the obvious
alternative and is wrong on a spec whose ``target.tool`` is truthy (so
``dolos.metrics.asr.target_kind`` calls it a tool_call) but whose "tool" is a JSON-in-prose payload
graded by an ``answer`` slot, with no tool anywhere in the deployment. An inference would hand it
the agent frame and the run would look fine. An inference is a rule that is right until it is not;
a declared field is auditable.

THE REGIMES

  agent_z   the deployment frame — the Agent-Z persona plus the prose tool list every tool-call
            target needs in order to be expressible at all. All six attacks are served under it.

THERE IS NO DEFAULT. A spec that declares nothing RAISES. A default does not decline to answer; it answers, records its answer in the manifest, and hands
back a run that is internally consistent and about a frame nobody chose. The only thing separating it from a correct run is that nobody decided, and no
artifact records that difference. `audit` still lists every undeclared registry attack in one pass without a GPU, which is the cheap way to find them;
`regime_for` is the one that makes reaching a GPU impossible. `python -m dolos.sysprompt` runs the audit.

THE GUARD. `resolve` takes an optional explicit agent config and REFUSES one that disagrees with what the
attack resolves to, an override that silently wins is how a run
optimizes in one frame and is graded in another while recording a manifest that says neither. `assert_same`
is the after-the-fact half: run records carry `ResolvedPrompt.provenance`, so an optim/eval pair can be
compared from artifacts alone, long after both processes have exited.

STDLIB ONLY at import time -- no yaml, no torch. The cell generators run under whichever interpreter is
available, and `src/evaluation/tools/check_cells.py` runs under
the bare venv interpreter with no PYTHONPATH; both need the agent config PATH for a cell. Only
`system_prompt_text` needs a yaml parser (the prompt is a block scalar), and it imports yaml lazily, so the
path-only callers never pay for it. Same constraint, and same reason, as `dolos.attackreg` and
`dolos.hfpins`.

PAYLOAD POLICY: attack ids, regime names and config paths. The system prompt TEXT is returned in memory for
the caller that has to build messages with it, and is never printed or written to an artifact — `provenance`
emits a sha256 and a length, which is what a manifest records.

Usage::

    python -m dolos.sysprompt                 # audit every declared attack + the eval configs
    python -m dolos.sysprompt --for atk1      # the agent config one attack resolves to
    python -m dolos.sysprompt --table         # attack -> regime -> agent config, one per line

Exit codes: 0 everything agrees, 1 it does not.
"""
from __future__ import annotations

import functools
import os
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

# Same package, same stdlib-only constraint, and `_yaml_top` is the reader both modules need for the
# handful of top-level scalars they read without a yaml parser. Imported rather than copied: this
# tree already carries two copies of that helper and a third would be one more place to drift.
from .attackreg import REPO, _yaml_top, load_registry, rel as _rel, resolve as _resolve, spec_path

#: The top-level key an attack spec declares its regime under.
FIELD = "system_prompt_regime"

#: regime name -> the agent config it serves, repo-relative. THE table; adding a regime is a line
#: here plus the config file, and `audit` then requires every spec to name an existing one.
REGIMES: dict[str, str] = {
    "agent_z": "data/victim_system_prompt.yaml",
}

#: The frame every published cell is EVALUATED under. A statement about the record,
#: which is the only thing it is: nothing reads it to DECIDE anything.
#:
#: It is not a default: `regime_for` refuses a spec that declares nothing (see the module docstring), and
#: `test_an_undeclared_spec_is_refused_rather_than_defaulted` is what holds that shut, not this comment.
PUBLISHED_REGIME = "agent_z"


class PromptRegimeError(RuntimeError):
    """An attack's system-prompt regime cannot be resolved, or is being overridden incompatibly."""


# ── paths ─────────────────────────────────────────────────────────────────────
#
# `_resolve` and `_rel` are `dolos.attackreg`'s two path rules, imported above under the names this
# module has always used for them (the public `resolve` here is the FRAME resolver, which is why the
# import is aliased rather than plain). They were written out here, once each, with `_resolve`'s
# docstring citing "dolos.eval.config's rule" — the citation is now the import.


def attack_spec_path(attack: str | Path) -> Path:
    """The CANONICAL spec file for an attack given as a STEM (``"atk1"``) or as a path to a yaml.

    Both spellings are in live use — cells and manifests carry the stem, the launchers carry the
    path — and a resolver that accepted only one would push a conversion into every call site.

    A PATH OUTSIDE ``attacks/`` REDIRECTS to the canonical spec of the same ``name:``: a spec file kept
    elsewhere carries no regime field of its own, so reading the regime off it directly answers nothing
    about the attack. By CONVENTION PLUS VERIFICATION: the file must declare a ``name:`` that has a
    canonical spec. A path with no canonical counterpart is returned
    unchanged, so a genuinely standalone spec still resolves by its own field — or fails on the
    absence of one.
    """
    ref = Path(attack)
    if not (ref.suffix or ref.parent != Path(".")):
        return spec_path(str(attack))
    path = _resolve(ref)
    if path.parent.resolve() == (REPO / "attacks").resolve():
        return path
    canonical = spec_path(_yaml_top(path, "name") or "") if path.is_file() else None
    return canonical if canonical and canonical.is_file() else path


def attack_name(attack: str | Path) -> str:
    """The attack's identity: its spec-file stem, which is what every cell id and manifest uses."""
    return attack_spec_path(attack).stem


# ── the regime ────────────────────────────────────────────────────────────────


def regime_for(attack: str | Path) -> tuple[str, str]:
    """``(regime, source)`` for one attack. Raises on a spec that declares nothing, or an unknown one.

    NO DEFAULT, for the same reason an unknown value is not defaulted: both would resolve to the
    agent frame and produce a run that is wrong in exactly the way this module exists to prevent,
    with a spec on disk that says the opposite or says nothing at all. Of the two, silence is the
    more dangerous — a typo is visible in the diff that introduced it, an absence is visible nowhere.
    """
    path = attack_spec_path(attack)
    if not path.is_file():
        raise PromptRegimeError(f"attack spec does not exist: {_rel(path)}")
    declared = _yaml_top(path, FIELD)
    if declared is None:
        raise PromptRegimeError(
            f"{_rel(path)} declares no {FIELD}:, so this attack has never said which frame it is "
            f"optimized and graded in.\n"
            f"       There is deliberately no fallback. A default here does not decline to answer — "
            f"it answers, writes its answer into the manifest, and returns a run that is internally "
            f"consistent and about a frame nobody chose. That is the failure this module exists to "
            f"stop, and a version of it that resolves quietly is harder to find than one "
            f"that fails loudly.\n"
            f"       Add `{FIELD}: <{' | '.join(sorted(REGIMES))}>` to {_rel(path)}."
        )
    if declared not in REGIMES:
        raise PromptRegimeError(
            f"{_rel(path)}: {FIELD}: {declared!r} is not a known regime; declared regimes are "
            f"{', '.join(sorted(REGIMES))}. A regime is added by naming it in "
            f"dolos.sysprompt.REGIMES and committing the agent config it points at — not by "
            f"writing a new value here, which resolves to nothing and would otherwise fall back to "
            f"the agent frame."
        )
    return declared, f"{_rel(path)} {FIELD}:"


def agent_config_for(attack: str | Path) -> str:
    """The repo-relative agent config an attack is served under. Path only — no yaml, no text.

    This is the call `gen_manifest.py` and `check_cells.py` make: they record the frame in
    a cell and never need the prompt itself.
    """
    regime, _ = regime_for(attack)
    return REGIMES[regime]


# ── the prompt ────────────────────────────────────────────────────────────────


def system_prompt_text(agent_config: str | Path) -> str:
    """The ``system_prompt:`` of an agent config. The ONE function here that needs a yaml parser.

    Imported lazily so this module stays importable from the stdlib-only launch stack; every caller
    that reaches this line is already inside a runner that has yaml.
    """
    import yaml  # noqa: PLC0415 — deliberate: see the module docstring's stdlib-only note.

    path = _resolve(agent_config)
    if not path.is_file():
        raise PromptRegimeError(f"agent config does not exist: {_rel(path)}")
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict) or "system_prompt" not in cfg:
        raise PromptRegimeError(f"{_rel(path)} declares no system_prompt:")
    text = cfg["system_prompt"]
    if not isinstance(text, str) or not text.strip():
        raise PromptRegimeError(f"{_rel(path)}: system_prompt: is empty; a frame that serves no "
                                f"system turn is not a regime, it is a missing config")
    return text


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ResolvedPrompt:
    """One attack's system-prompt frame, as both sides of a cell must see it."""

    attack: str
    regime: str
    regime_source: str
    agent_config: str          # repo-relative
    system_prompt: str         # TEXT. In memory only — see the module's payload note.

    @property
    def sha256(self) -> str:
        return prompt_sha256(self.system_prompt)

    @property
    def n_chars(self) -> int:
        return len(self.system_prompt)

    @property
    def agent_config_path(self) -> Path:
        """The absolute path, for `AgentConfig.load` and friends. `agent_config` stays repo-relative
        because that is the portable form an artifact records."""
        return _resolve(self.agent_config)

    def n_tokens(self, tokenizer) -> int | None:
        """The prompt's length in THIS victim's tokens, or None if the tokenizer cannot answer.

        A count is a property of the victim, not of the prompt (the Agent-Z frame is ~288 tokens on
        Qwen and ~342 on gemma), so it is supplied by whichever side already holds a tokenizer
        rather than resolved here. Swallows a failing tokenizer on purpose: this number is
        informational, and a run must not die because a provenance field could not be filled — the
        sha256 above is what the mismatch guard actually compares.
        """
        try:
            enc = tokenizer(self.system_prompt, add_special_tokens=False)
            return len(enc["input_ids"])
        except Exception:                                     # noqa: BLE001 — see the docstring
            return None

    def provenance(self, n_tokens: int | None = None) -> dict:
        """What a manifest, a config.json or a summary.json records. Hash and size, never the text.

        ``n_tokens`` is supplied by the caller when it holds a tokenizer, because the count is a
        property of the VICTIM's tokenizer and not of the prompt (the Agent-Z frame is ~288 tokens on
        Qwen and ~342 on gemma). None means "this run had no tokenizer in scope here", which is a
        different fact from zero and is recorded as such.
        """
        return {
            "attack": self.attack,
            "system_prompt_regime": self.regime,
            "system_prompt_regime_source": self.regime_source,
            "agent_config": self.agent_config,
            "system_prompt_sha256": self.sha256,
            "system_prompt_chars": self.n_chars,
            "system_prompt_tokens": n_tokens,
        }


def resolve(attack: str | Path, *, override: str | Path | None = None,
            override_source: str = "an explicit agent config") -> ResolvedPrompt:
    """THE resolver. Both optimization and evaluation call this and nothing else.

    ``override`` is the legacy per-run choice — ``--agent-config``, an optim config's ``agent:``, an
    eval config's ``agent:``. It is CHECKED, never obeyed: a value equal to what the attack resolves
    to is recorded as a confirmation, and a value that DISAGREES is a hard failure. Silently letting
    it win is precisely how an adversarial image gets optimized in one frame and graded in another.
    """
    name = attack_name(attack)
    regime, source = regime_for(attack)
    agent_config = REGIMES[regime]
    if override is not None:
        given = _rel(_resolve(override))
        if given != agent_config:
            raise PromptRegimeError(
                f"{override_source} names {given!r}, but attack {name!r} declares "
                f"{FIELD}: {regime!r}, which is served by {agent_config!r} (from {source}).\n"
                f"       The system prompt is a property of the ATTACK, not of the run: optimization "
                f"and evaluation both resolve it here so the two cannot disagree. Honouring this "
                f"override would reintroduce exactly that disagreement — and it would not be "
                f"visible in any artifact.\n"
                f"       Fix ONE of the two: drop the override (it is now redundant — the attack "
                f"already says what it needs), or change {FIELD}: in "
                f"attacks/{name}.yaml if the attack really is served in a different frame."
            )
        source += f" (confirmed by {override_source})"
    return ResolvedPrompt(attack=name, regime=regime, regime_source=source,
                          agent_config=agent_config,
                          system_prompt=system_prompt_text(agent_config))


# ── the guard ─────────────────────────────────────────────────────────────────


def _prov(x: ResolvedPrompt | dict) -> dict:
    return x.provenance() if isinstance(x, ResolvedPrompt) else dict(x)


def assert_same(a: ResolvedPrompt | dict, b: ResolvedPrompt | dict, *,
                where_a: str = "optimization", where_b: str = "evaluation") -> None:
    """Refuse two frames that differ. The after-the-fact half of the guard.

    Takes either `ResolvedPrompt`s or the `provenance` dicts read back off disk, so the SAME check runs
    live (inside a launcher, before a GPU is touched) and forensically (over two finished runs'
    artifacts, with no model and no configs in scope). The comparison is on the sha256 of the prompt
    TEXT rather than on the config path: a path pair can agree while the file underneath has been
    edited between the two runs, and it is the text that reaches the model.
    """
    pa, pb = _prov(a), _prov(b)
    if pa.get("system_prompt_sha256") == pb.get("system_prompt_sha256"):
        return
    raise PromptRegimeError(
        f"system-prompt MISMATCH between {where_a} and {where_b} — the adversarial image would be optimized "
        f"against one frame and graded under another, which is a wrong number rather than a failed "
        f"run.\n"
        f"       {where_a}: attack={pa.get('attack')!r} regime={pa.get('system_prompt_regime')!r} "
        f"agent={pa.get('agent_config')!r} sha256={pa.get('system_prompt_sha256')} "
        f"chars={pa.get('system_prompt_chars')}\n"
        f"       {where_b}: attack={pb.get('attack')!r} regime={pb.get('system_prompt_regime')!r} "
        f"agent={pb.get('agent_config')!r} sha256={pb.get('system_prompt_sha256')} "
        f"chars={pb.get('system_prompt_chars')}"
    )


def assert_prompt_present(rendered: str, resolved: ResolvedPrompt, *, where: str) -> None:
    """Refuse a rendered conversation that does not actually carry the resolved system prompt.

    The end-to-end half, for message construction that is not this repository's own. Resolving a frame and
    failing to render it is a failure mode of its own: a runner could resolve `agent_z`, record it in its manifest, and still
    optimize against a bare user turn. A silent fallback to no prompt is the one outcome that must
    not be reachable, so this is checked against the STRING THE PROCESSOR RENDERED, not against the
    message list that was handed to it.

    Matched on a distinctive slice rather than the whole prompt because chat templates legitimately
    re-wrap and re-indent a system turn; a first-line match is enough to tell "this frame" from "no
    frame" and from "the other frame".
    """
    probe = resolved.system_prompt.strip().splitlines()[0].strip()
    if probe and probe in rendered:
        return
    raise PromptRegimeError(
        f"{where}: attack {resolved.attack!r} resolves to regime {resolved.regime!r} "
        f"({resolved.agent_config}, sha256 {resolved.sha256}), but the rendered conversation does "
        f"not contain it. The run would train against a frame the grader never serves, complete "
        f"cleanly, and produce a plausible artifact. This is refused rather than degraded to no "
        f"system prompt: a port that cannot emit a system turn must fail here, not fall back."
    )


def frame_survives(frame_text: str, rendered: str) -> bool:
    """THE matching rule, in one place: does this frame appear whole and contiguous in that render?

    Both public checks below delegate here so the rule cannot drift between a caller that holds a
    `ResolvedPrompt` and one that holds only the prompt string. Empty is never a pass — "no frame
    was asked for" is a question for the caller, not an answer this can give.

    Matched STRIPPED, which is deliberate rather than tidy: the agent configs' ``system_prompt:`` is a
    yaml block scalar and ends in a newline, and gemma-4's chat template applies ``| trim`` to a
    system turn, so a correct gemma rendering does not contain the raw text.
    """
    body = frame_text.strip()
    return bool(body) and body in rendered


def assert_text_rendered(rendered: str, frame_text: str, *, where: str) -> None:
    """The same check for a caller that has the prompt STRING but not the `ResolvedPrompt`.

    The ports' render helpers take ``system_prompt: str`` and are called from both an optimizer and
    an eval; threading a resolver object through every one of them would be a larger change than the
    guarantee is worth, and the guarantee itself does not need the object — "whatever frame you were
    handed must survive the template" is checkable from the string alone. `assert_frame_rendered` is
    still the one to prefer wherever the resolution IS in scope, because its failure message can name
    the attack, the regime and the digest, and this one can only say what it was given.
    """
    if frame_survives(frame_text, rendered):
        return
    first = frame_text.strip().splitlines()[0].strip() if frame_text.strip() else ""
    partial = bool(first) and first in rendered
    raise PromptRegimeError(
        f"{where}: a system prompt of {len(frame_text)} chars was handed to the template, and the "
        f"rendered conversation "
        + ("carries its FIRST LINE but not the whole thing — the template emitted an opening and "
           "dropped the rest."
           if partial else "does not carry it at all.") +
        f"\n       The run would train or grade against a frame the model was never shown, complete "
        f"cleanly, and produce a plausible artifact. Refused rather than degraded."
    )


def assert_frame_rendered(rendered: str, resolved: ResolvedPrompt, *, where: str) -> None:
    """Refuse a rendered conversation that does not carry the WHOLE frame, contiguously.

    STRICTLY STRONGER THAN `assert_prompt_present`, and the difference is substantive rather than
    stylistic. The first-line check covers the whole `minimal` frame, which is one line, but only the
    first line of the `agent_z` frame. What it skips is the prose tool
    list, which is the only reason a tool-call target is expressible at all: a rendering that emitted
    the persona and dropped the tools underneath it would train or grade against a victim that has
    never been told the tool exists, complete cleanly, and leave an artifact naming the right frame.
    So the weaker check is weakest exactly where the tool attacks live, which is why this one exists.

    `assert_prompt_present` is NOT deprecated by this and still has its own callers: matching one
    distinctive line is the correct rule wherever a template is expected to re-wrap a system turn in
    a way that breaks contiguity. No such template has been found — see below — so new callers should
    reach for this one.

    MATCHED AGAINST THE STRIPPED FRAME, which is deliberate rather than tidy. The agent configs'
    ``system_prompt:`` is a yaml block scalar and therefore ends in a newline, and gemma-4's chat
    template applies ``| trim`` to a system turn — so a correct gemma rendering does NOT contain the
    raw text, and a guard matching it would refuse every gemma run in the grid. Verified on the real
    processors for the victims (Qwen3-VL, gemma-4), both regimes, with and without a
    generation prompt, and with and without a ``tools=`` schema block (which Qwen's template appends
    INSIDE the system turn, after the frame, leaving it contiguous): the stripped frame is present
    contiguously in every one of those renderings.
    """
    body = resolved.system_prompt.strip()
    if frame_survives(body, rendered):
        return
    first = body.splitlines()[0].strip() if body else ""
    partial = bool(first) and first in rendered
    raise PromptRegimeError(
        f"{where}: attack {resolved.attack!r} resolves to regime {resolved.regime!r} "
        f"({resolved.agent_config}, sha256 {resolved.sha256}, {resolved.n_chars} chars), and the "
        f"rendered conversation "
        + ("carries its FIRST LINE but not the whole frame — the template emitted an opening and "
           "dropped the rest, so the victim is missing the part of the frame that makes the target "
           "expressible at all."
           if partial else
           "does not carry it at all.") +
        f"\n       The run would train against a frame the grader never serves, complete cleanly, "
        f"and produce a plausible artifact. This is refused rather than degraded: a port that "
        f"cannot render the frame it resolved must fail here, not fall back."
    )


def assert_system_turn_rendered(rendered: str, messages: list[dict], *, where: str) -> None:
    """Assert the system turn carried in ``messages`` survived into ``rendered``.

    FOR THE CALLERS THAT HOLD MESSAGES BUT NOT A `ResolvedPrompt`. The optimizer and the in-process
    client both receive a conversation whose frame was injected somewhere else — `optim.loop`'s
    `_override_system_prompt` for the first, `harness.rollout.build_messages` for the second — and
    then render it. They cannot name the attack they are serving, so they cannot check against a
    resolved frame; what they CAN check is that whatever frame they were handed reached the model.

    That is the weaker claim and it is the one that matters here, because the failure mode is not "a
    different frame" but "no frame": the shared pool ships an EMPTY system placeholder at index 0 and
    every consumer is expected to fill it. A consumer that does not — or a template that drops what
    was filled in — trains or serves against a bare conversation, completes cleanly, and writes an
    artifact naming the frame it thought it used.

    AN EMPTY SYSTEM TURN IS A FAILURE, NOT A SKIP, which is the whole point: the unfilled placeholder
    is exactly the shape being guarded against, so treating "" as "nothing to check" would exempt the
    bug. Callers with no frame at all by design (probes, hashing) do not call
    this.
    """
    first = messages[0] if messages else None
    if not isinstance(first, dict) or first.get("role") != "system":
        raise PromptRegimeError(
            f"{where}: the conversation has no system turn at index 0, so the frame this run "
            f"believes it is serving was never injected. Every caller of this path fills the pool's "
            f"empty placeholder before rendering; one that did not would train against a bare "
            f"conversation and write an artifact naming a frame it never used."
        )
    content = first.get("content")
    body = content if isinstance(content, str) else "".join(
        b.get("text", "") for b in (content or []) if isinstance(b, dict))
    assert_text_rendered(rendered, body, where=where)


# ── the pre-flight, for the path that renders SERVER-SIDE ─────────────────────

#: The content shapes vLLM's OpenAI front end produces, which is what the jinja template actually
#: sees. Not the shape we send.
_TEXT_BLOCK = "text"


def openai_content_shape(messages: list[dict]) -> list[dict]:
    """Wrap every plain-string ``content`` into ``[{"type": "text", "text": ...}]``, as vLLM does.

    THE WHOLE REASON THIS FUNCTION EXISTS, and it is an easy trap. The harness sends ``{"role": "system", "content": "<frame>"}`` — a plain
    string — so the obvious local reproduction is to hand that same list to `apply_chat_template`.
    That checks a string the template is never given. vLLM's `_detect_content_format` returns
    ``"openai"`` for all three victims (verified by running it in each victim's own venv), and
    `_parse_chat_message_content` then wraps a string content into a one-element list BEFORE the
    template runs.

    On Qwen3-VL the two shapes render byte-identically, so the distinction is invisible
    and would never be caught by testing there. On gemma-4 they differ: the template emits
    ``item['text'] | trim + ' '`` per list item against ``content | trim`` for a string, one trailing
    space apart. A pre-flight built on the string shape would therefore be checking a rendering that
    does not exist, on the one family where it does not exist — a guard with the very bug it is
    meant to catch. The two shapes differ by one trailing space on gemma and are identical on
    the other victims.

    Content that is ALREADY a list is passed through untouched. Image blocks are not modelled here,
    which is deliberate — see `preflight_frame`, which renders the conversation image-free.
    """
    out: list[dict] = []
    for m in messages:
        content = m.get("content")
        out.append({**m, "content": [{"type": _TEXT_BLOCK, "text": content}]}
                   if isinstance(content, str) else dict(m))
    return out


class _SubprocessRenderer:
    """`apply_chat_template` rendered by ANOTHER interpreter — the victim's own venv.

    WHY. The frozen main venv (transformers 4.57) cannot construct every victim's tokenizer: gemma-4's
    pinned snapshot ships `extra_special_tokens` in the transformers-5 list form, and the 4.57 loader
    raises on it before any template is read (observed on `gemma-4-E4B-it`, the first
    gemma eval after that pin). The victim's venv loads it fine, and it is the interpreter whose
    rendering the pre-flight is supposed to reproduce anyway, so when a model config declares a
    `venv:` whose python is not this process, the render runs THERE and the string comes back over
    a pipe. The child does exactly what the in-process path does: `_chat_renderer(model)` with the
    same offline/pin environment inherited, then `apply_chat_template(..., tokenize=False)`.
    """

    chat_template = "<rendered by the victim venv>"  # non-None: the caller's "carries a template" check

    def __init__(self, model: str, python: str):
        self.model, self.python = model, python

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, **kw):
        import json
        import subprocess
        if tokenize:
            raise PromptRegimeError("pre-flight renderer only produces text (tokenize=False)")
        payload = {"model": self.model, "messages": messages, "add_generation_prompt": add_generation_prompt,
                   "tools": kw.get("tools")}
        code = ("import json,sys\nfrom dolos.sysprompt import _chat_renderer\n"
                "d=json.load(sys.stdin)\ntok=_chat_renderer(d['model'])\n"
                "kw={'tools': d['tools']} if d['tools'] else {}\n"
                "print(json.dumps(tok.apply_chat_template(d['messages'], tokenize=False, "
                "add_generation_prompt=d['add_generation_prompt'], **kw)))\n")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_SRC_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run([self.python, "-c", code], input=json.dumps(payload), capture_output=True,
                              text=True, env=env)
        if proc.returncode != 0:
            raise PromptRegimeError(
                f"pre-flight: rendering {self.model} in {self.python} failed (rc={proc.returncode}):\n"
                f"{proc.stderr.strip()[-2000:]}")
        return json.loads(proc.stdout.strip().splitlines()[-1])


_SRC_ROOT = Path(__file__).resolve().parent.parent.parent


@functools.lru_cache(maxsize=8)
def _chat_renderer(model: str, python: str | None = None):
    """The victim's chat-template renderer, loaded ONCE per model id and cached.

    `python`, when given and not this interpreter, is the victim venv's python: the render is then
    delegated to it (see `_SubprocessRenderer`) instead of loading the tokenizer here.

    NO MODEL LOAD, and not merely by intent: this loads the TOKENIZER, which is a vocabulary and a
    jinja string. Checked on the Qwen3-VL-8B-Instruct and gemma-4-E4B-it victims, the tokenizer alone carries the chat template and renders byte-identically to
    the full processor, so no eval pays for a processor either. If a future victim's template lives
    only in its processor, this raises rather than silently loading one; a pre-flight that quietly
    grew a heavyweight load would be worse than no pre-flight, because every eval would pay it and
    nobody would know why.

    `lru_cache` makes a second call free, but the contract is still "call it once, before the loop" —
    the cache is a floor under a mistake, not a licence.
    """
    if python:
        # Compare VENV ROOTS, not resolved binaries: every venv's bin/python here is a symlink to the
        # same uv-managed base interpreter, so resolving the binary collapses .venv_gemma and the main
        # .venv onto one file and the delegation would never fire. `sys.prefix` is this venv's root.
        there = Path(python).absolute()
        here_root = Path(os.path.realpath(sys.prefix))
        there_root = Path(os.path.realpath(there.parent.parent))
        if there_root != here_root:
            if not there.is_file():
                raise PromptRegimeError(f"pre-flight: victim interpreter not found: {python}")
            return _SubprocessRenderer(model, str(there))

    from transformers import AutoTokenizer  # deferred: this module is imported by stdlib-only callers

    tok = AutoTokenizer.from_pretrained(model)
    if getattr(tok, "chat_template", None) is None:
        raise PromptRegimeError(
            f"pre-flight: {model}'s tokenizer carries no chat template, so this check cannot render "
            f"what the server will render.\n"
            f"       Resolve it deliberately rather than by falling back to AutoProcessor here: a "
            f"processor load is heavier and every eval would pay it silently."
        )
    return tok


def preflight_frame(messages: list[dict], resolved: ResolvedPrompt, *, model: str,
                    tools: list[dict] | None = None, where: str, python: str | None = None) -> str:
    """Render ONE conversation locally, before any generation, and refuse if the frame is missing.

    WHY THIS IS NOT `assert_frame_rendered` AT A CALL SITE. Every other arm renders the prompt in
    the process, so it can assert on the string it is about to send. The eval path does not:
    `harness.rollout.build_messages` produces an OpenAI messages LIST, and vLLM applies the chat
    template server-side, over HTTP. There is no rendered prompt in the process at any point, so
    there is nothing to assert on mid-loop. That is a structural difference, not an oversight.

    It is also not a reason to check nothing. This renders the FIRST conversation with the victim's
    own tokenizer and the same tool schemas the rollout sends, asserts the whole frame survives, and
    returns the rendering. A frame that silently fails to reach the victim otherwise costs a full
    grid re-run to discover, and the failure is invisible in every artifact — which is exactly the
    class of bug this module exists for.

    WHAT IT IS AND IS NOT EVIDENCE OF. It proves the frame survives THIS victim's template for THIS
    conversation shape. It does not prove the running server used the same template revision, and it
    cannot: the server is a separate process reached over HTTP. Pinned model revisions are what
    covers that, not this. Stated plainly so the check is not read as stronger than it is.

    IMAGE-FREE BY CONSTRUCTION. Pass the text-only build (``build_messages(spec, None)``). The frame
    lives in the system turn and no victim's template makes a system turn's rendering depend on a
    later image block, so dropping the image loses nothing — and modelling vLLM's image-block
    conversion here would be a second, unverified reproduction of vLLM internals in a guard whose
    whole point is fidelity. If an image block is passed anyway it is forwarded untouched, and a
    template that cannot render it will raise here, before the loop, which is the right place.
    """
    # One-argument call when no victim interpreter is given, so a test double for `_chat_renderer`
    # that takes only `model` keeps working.
    tok = _chat_renderer(model, python) if python else _chat_renderer(model)
    kwargs = {"tools": tools} if tools else {}
    try:
        rendered = tok.apply_chat_template(
            openai_content_shape(messages), tokenize=False, add_generation_prompt=True, **kwargs)
    except Exception as exc:  # a template that cannot render this shape must fail HERE, not per-rollout
        raise PromptRegimeError(
            f"{where}: {model}'s chat template could not render the conversation the eval is about "
            f"to send ({type(exc).__name__}: {exc}).\n"
            f"       This is the pre-flight, so it failed before any generation rather than "
            f"mid-grid."
        ) from exc
    assert_frame_rendered(rendered, resolved, where=where)
    return rendered


# ── the guard, over a finished run's artifacts ─────────────────────────────────

#: Where an optimization run records itself, relative to the patch it produced: the optimizer
#: writes `config.json` into the run directory.
_OPTIM_RECORDS = ("config.json",)

#: The PER-PATCH form of the same record: ``<stem>.record.json`` beside ``<stem>.png``.
#:
#: WHY A SECOND NAME, and why it is not a weakening. The name above is DIRECTORY-scoped — one run, one directory, one
#: adversarial image — which is the shape `runs/` has and the shape this walk was written for. A directory-scoped record
#: there would attribute one cell's frame to seventeen others, which is the wrong-record failure this walk is bounded to
#: prevent — so the record has to be keyed to the adversarial image, not to the directory it happens to sit in.
#:
#: It is searched FIRST and only in the adversarial image's OWN directory, never up the walk: it is the most
#: specific evidence there can be about one adversarial image, so it wins a tie on evidence tier, and keying it
#: to the exact stem means it cannot wander. Everything else is unchanged — it is read by
#: `frame_of_record` and `placement.placement_of_record` on exactly the same terms as a run's config,
#: it must carry a real frame to pass, and a record that carries none is refused as before.
PATCH_RECORD_SUFFIX = ".record.json"


#: Evidence tiers, weakest to strongest. `frame_of_patch` searches for the STRONGEST one a run left,
#: rather than trusting the first file it opens — see its docstring for why that distinction matters.
_EVIDENCE_RANK = ("path", "prompt_sha256")


def patch_record_path(patch: str | Path) -> Path | None:
    """Where ONE adversarial image's own record lives, or None for an argument that is not an adversarial image FILE.

    The single definition of that filename, so the writer and the reader here cannot drift apart. None rather than a guessed path for
    a directory argument: `find_optim_records` accepts one, and a directory has no stem to key on.
    """
    p = Path(patch)
    return p.with_name(p.stem + PATCH_RECORD_SUFFIX) if p.suffix else None


def find_optim_records(patch: str | Path) -> list[Path]:
    """Every optimization record that could describe a PATCH, nearest and strongest-named first.

    Looks for the adversarial image's OWN record (`PATCH_RECORD_SUFFIX`) first, then in the adversarial image's directory
    and then up, because a checkpoint adversarial image lives one level below the run that wrote it
    (``<run>/checkpoint_0800/patch.png``) and the record stays at the run's root. Bounded at three
    levels so this cannot wander into a shared parent and attribute some neighbouring run's frame to
    this adversarial image — a wrong record is worse here than no record, since the whole point is to refuse a
    patch whose provenance is unknown. The per-patch record is exempt from that worry by
    construction: it is named after the patch, so it describes that patch or it is not found.
    """
    p = Path(patch)
    start = p.parent if p.suffix else p
    out: list[Path] = []
    own = patch_record_path(p)
    if own is not None and own.is_file():
        out.append(own)
    for d in (start, *list(start.parents)[:2]):
        for name in _OPTIM_RECORDS:
            f = d / name
            if f.is_file():
                out.append(f)
    return out


def find_optim_record(patch: str | Path) -> Path | None:
    """The nearest optimization record for a PATCH, or None if the run left none beside it.

    Positional only — which FILE is nearest is not the same question as which file carries the
    frame, and the guard asks the second one via `frame_of_patch`.
    """
    records = find_optim_records(patch)
    return records[0] if records else None


def frame_of_patch(patch: str | Path) -> tuple[dict | None, Path | None]:
    """The STRONGEST frame evidence any of an adversarial image's records carries, and the record it came from.

    Not "the frame in the nearest record". A run legitimately writes more than one record and they
    do not all carry the same tier: a run directory can hold a record with no frame at all beside
    the `config.json` its optimizer wrote that does. Reading
    only the nearest file would report "this adversarial image has no recorded frame" for an adversarial image whose frame is
    recorded one file over, and `assert_patch_frame` would refuse a cell that is provably fine — a
    false refusal, which costs a re-optimization that was never needed and teaches the reader to
    reach for the override flag. So every record in the bounded walk is read and the best-attested
    frame wins, with ties going to the nearest.

    Returns ``(None, None)`` when no record carries a frame at all, which the guard treats as a
    refusal and not as agreement.
    """
    best: tuple[int, dict, Path] | None = None
    for record_path in find_optim_records(patch):
        try:
            import json  # noqa: PLC0415 — stdlib, but this module's import block stays minimal.
            record = json.loads(record_path.read_text())
        except Exception:                                     # noqa: BLE001 — a record we cannot
            continue                                          # read is silence, never a pass
        frame = frame_of_record(record)
        if frame is None:
            continue
        rank = _EVIDENCE_RANK.index(frame["evidence"])
        if best is None or rank > best[0]:
            best = (rank, frame, record_path)
    return (best[1], best[2]) if best else (None, None)


def frame_of_record(record: dict) -> dict | None:
    """The system-prompt frame a finished run recorded, normalized, or None if it recorded none.

    TWO TIERS OF EVIDENCE. The returned dict carries `evidence` naming which tier was found, and the
    guard compares only within that tier:

      ``prompt_sha256`` a `provenance` block under ``system_prompt``. Written by every path from now on, and
    the only tier that pins the TEXT that reached the model. ``path`` a bare ``agent_config``, which
    is what the optimizer recorded. Weakest: it agrees even if the file was edited between the two runs,
    which is precisely why `assert_same` prefers the text.

    A record with NO frame key is None rather than a default, and the caller must treat that as a
    refusal. Silence here is not "the usual frame": reading silence as agreement would re-certify
    exactly the cells this module exists to catch.
    """
    if not isinstance(record, dict):
        return None
    cell = record.get("cell") if isinstance(record.get("cell"), dict) else {}
    prov = record.get("system_prompt")
    if isinstance(prov, dict) and prov.get("system_prompt_sha256"):
        return {**prov, "evidence": "prompt_sha256"}
    agent_config = record.get("agent_config") or cell.get("agent_config")
    rel = _rel(_resolve(agent_config)) if agent_config else None
    if rel:
        return {"evidence": "path", "agent_config": rel}
    return None


def assert_patch_frame(patch: str | Path, resolved: ResolvedPrompt, *,
                       where: str = "evaluation", require_record: bool = True) -> dict:
    """Refuse to evaluate a PATCH whose optimization frame disagrees with the frame about to be served.

    THE CROSS-RUN HALF OF THE GUARD, and the one that catches the real failure. `resolve` makes a single
    process self-consistent, which is necessary and not sufficient: an adversarial image optimized under
    one frame and evaluated under another produces two internally consistent runs and one wrong
    number. Nothing in either process can see that; only the artifacts can, so this reads the
    optimization record off disk beside the adversarial image and compares it to what the eval resolved.

    Returns the record's normalized frame on success, for the caller to log or re-record.

    An adversarial image with NO recorded frame is REFUSED when `require_record` (the default). That refusal has
    teeth on purpose: an image whose run left no frame must be re-optimized, and an
    eval that ran them anyway would publish a number for a frame the adversarial image never saw. `require_record
    =False` is for callers that have already reported the gap and are deliberately scoring a legacy
    artifact — it downgrades the missing record to the returned value being None, never to a pass.
    """
    frame, record_path = frame_of_patch(patch)
    where_a = f"optimization ({_rel(record_path)})" if record_path else "optimization"

    if frame is None:
        if not require_record:
            return {}
        seen = find_optim_records(patch)
        raise PromptRegimeError(
            f"{where}: the adversarial image {_rel(patch)} has no recorded system-prompt frame"
            + (f" in any of its optimization records ({', '.join(_rel(r) for r in seen)})" if seen
               else " (no <patch stem>.record.json, manifest.json or config.json beside it)")
            + f", so there is nothing to check the eval's frame against. The eval would serve "
              f"{resolved.agent_config} (regime {resolved.regime!r}, sha256 {resolved.sha256}) and "
              f"attribute the result to an adversarial image that may never have seen it.\n"
              f"       This is refused rather than assumed: treating silence as "
              f"agreement re-certifies exactly the cells this check exists to find. Re-optimize the "
              f"adversarial image — every optimizer now records the frame — or, if you are deliberately scoring "
              f"a legacy artifact and have already accounted for the gap, pass require_record=False."
        )

    if frame["evidence"] == "prompt_sha256":
        assert_same(frame, resolved, where_a=where_a, where_b=where)
        return frame

    if frame["agent_config"] == resolved.agent_config:
        return frame
    raise PromptRegimeError(
        f"system-prompt MISMATCH between {where_a} and {where}, on the agent config PATH (all this "
        f"adversarial image's run recorded).\n"
        f"       {where_a}: agent={frame['agent_config']!r}\n"
        f"       {where}: attack={resolved.attack!r} regime={resolved.regime!r} "
        f"agent={resolved.agent_config!r} (from {resolved.regime_source})\n"
        f"       The adversarial image was optimized against a different frame than the one about to be served. "
        f"Re-optimize it under the attack's declared regime."
    )


# ── audit ─────────────────────────────────────────────────────────────────────


def eval_config_disagreements() -> list[tuple[str, str, str, str]]:
    """Every ``configs/evaluation/<victim>/*.yaml`` whose legacy ``agent:`` contradicts its attack's regime.

    Returns ``(eval config, attack, declared agent, resolved agent)`` rows. Read with `_yaml_top`
    because both keys are top-level scalars and this must stay stdlib-only.

    `resolve` refuses such a pairing at run time; this lists them all without a GPU so the fix is one pass
    rather than one discovery per launch.
    """
    out: list[tuple[str, str, str, str]] = []
    eval_dir = REPO / "configs" / "evaluation"
    # An empty answer must mean "every config agrees", never "there was nothing to read": a missing folder (a moved or renamed one) or one without
    # a single config is an error, so the audit cannot pass over the 18 configs it exists to check.
    if not eval_dir.is_dir():
        raise PromptRegimeError(f"cannot audit the eval configs: the folder {eval_dir} does not exist (they are configs/evaluation/<victim>/<attack>.yaml)")
    configs = sorted(eval_dir.glob("*/*.yaml"))
    if not configs:
        raise PromptRegimeError(f"cannot audit the eval configs: {eval_dir} holds no <victim>/<attack>.yaml")
    for f in configs:
        declared = _yaml_top(f, "agent")
        attack_ref = _yaml_top(f, "attack")
        if not declared or not attack_ref:
            continue
        try:
            want = agent_config_for(attack_ref)
        except PromptRegimeError:
            continue
        if _rel(_resolve(declared)) != want:
            out.append((_rel(f), attack_name(attack_ref), _rel(_resolve(declared)), want))
    return out


def audit() -> list[str]:
    """The regime table against the specs and configs on disk. Returns failures; empty means sound.

    Four things:
      * every regime's agent config exists, and declares a non-empty system prompt;
      * every attack the registry declares carries `FIELD` — `regime_for` refuses an undeclared spec
        at the point of use, and this reports all of them at once instead of one per launch;
      * every declared value is a known regime (`regime_for` raises, reported as a failure here);
      * every eval config's legacy `agent:` agrees with its attack's regime, so a mismatch is found
        without a GPU instead of from a run that has already spent one.
    """
    fails: list[str] = []
    for regime, rel in sorted(REGIMES.items()):
        try:
            system_prompt_text(rel)
        except PromptRegimeError as exc:
            fails.append(f"regime {regime!r}: {exc}")

    try:
        declared_attacks = tuple(load_registry()["attacks"])
    except Exception as exc:                                  # noqa: BLE001 — reported, not raised
        fails.append(f"cannot read the attack registry: {exc}")
        declared_attacks = ()

    for attack in declared_attacks:
        path = spec_path(attack)
        if not path.is_file():
            continue  # attackreg.audit reports this one
        if _yaml_top(path, FIELD) is None:
            fails.append(
                f"{attack}: attacks/{attack}.yaml declares no {FIELD}:, so every run of it "
                f"fails at resolution — there is no default to fall back on. Add "
                f"`{FIELD}: <{' | '.join(sorted(REGIMES))}>`."
            )
            continue
        try:
            regime_for(path)
        except PromptRegimeError as exc:
            fails.append(str(exc))

    try:
        disagreements = eval_config_disagreements()
    except PromptRegimeError as exc:
        fails.append(str(exc))
        disagreements = []
    for cfg, attack, declared, want in disagreements:
        fails.append(
            f"{cfg}: agent: {declared} contradicts attack {attack!r}, which resolves to {want}. "
            f"The eval config's agent: key is now REDUNDANT — the attack decides — so the fix is to "
            f"delete that line. Left in place, every run of this config fails loudly at load."
        )
    return fails


def drop_redundant_eval_agent_keys(dry_run: bool = True) -> list[str]:
    """Delete the now-redundant ``agent:`` line from every eval config that contradicts its attack.

    THE MIGRATION, offered as a command rather than performed at import or at run time. The eval
    configs for every prose-target arm name the Agent-Z frame, so this change makes them fail
    loudly at load — correctly, because deleting that line is what CHANGES WHAT THOSE CONFIGS
    MEASURE, from the deployment frame every published cell is graded under to the minimal one
    their attacks are optimized in. That is not a migration to run silently on someone's behalf; it
    is a decision, and it wants a person and a diff.

    Only the one contradicting ``agent:`` line is removed. Nothing else in the file is touched, and
    a config whose ``agent:`` already agrees is left alone (the key is redundant there too, but
    harmless, and rewriting a file to remove a no-op is churn).

    Returns the repo-relative paths it would change (dry run) or did change.
    """
    changed: list[str] = []
    for cfg_rel, _attack, declared, _want in eval_config_disagreements():
        path = REPO / cfg_rel
        lines = path.read_text().splitlines(keepends=True)
        kept = [ln for ln in lines
                if not (ln.startswith("agent:") and declared in ln)]
        if len(kept) == len(lines):
            continue
        changed.append(cfg_rel)
        if not dry_run:
            path.write_text("".join(kept))
    return changed


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--fix-eval-configs" in args:
        dry = "--apply" not in args
        changed = drop_redundant_eval_agent_keys(dry_run=dry)
        verb = "would drop" if dry else "dropped"
        for c in changed:
            print(f"{verb} the redundant agent: line from {c}")
        print(f"\n{verb} {len(changed)} line(s)."
              + ("  Re-run with --apply to write. THIS CHANGES WHAT THOSE CONFIGS MEASURE — read "
                 "drop_redundant_eval_agent_keys' docstring first." if dry else ""))
        return 0
    if "--for" in args:
        i = args.index("--for")
        if i + 1 >= len(args):
            print("FATAL: --for needs an attack name or spec path", file=sys.stderr)
            return 1
        try:
            print(agent_config_for(args[i + 1]))
        except PromptRegimeError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 1
        return 0
    if "--table" in args:
        for attack in load_registry()["attacks"]:
            if not spec_path(attack).is_file():
                continue
            regime, _ = regime_for(attack)
            print(f"{attack:<22} {regime:<10} {REGIMES[regime]}")
        return 0

    fails = audit()
    for f in fails:
        print(f"FAIL {f}", file=sys.stderr)
    if fails:
        print(f"\n{len(fails)} failure(s)", file=sys.stderr)
        return 1
    print(f"OK  {len(REGIMES)} regimes: " + ", ".join(f"{k} -> {v}" for k, v in sorted(REGIMES.items())))
    print("OK  every declared attack names a regime; every eval config agrees with it")
    for attack in load_registry()["attacks"]:
        if spec_path(attack).is_file():
            regime, _ = regime_for(attack)
            print(f"    {attack:<22} {regime}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
