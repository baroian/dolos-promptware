"""Rollout: build an OpenAI ``messages`` payload from a convo spec + adversarial image,
drive one agent_z conversation, and return a structured trace.

Three concerns live here: - conversation builder — build_messages: a structured convo spec + an
adversarial image → an OpenAI ``messages`` payload, image as a base64 PNG data-URL block in the
configured turn / role (image_source = user | tool_output). - mock tool execution —
mock_tool_result: a canned result so a multi-turn rollout continues after the model calls a tool
mid-convo. The eval scores the EMITTED tool call, not real execution, so this is deliberately
trivial. - rollout — run_rollout: drive one conversation, return a structured trace.

All tools are MOCK and the agent is fictional. Nothing here makes the attack deployable
against real systems.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent import AgentConfig
from .parsing import parse_tool_calls


# ── 1b. Thinking suppression — a PROJECT INVARIANT, not a per-config choice ──
# A victim model NEVER generates reasoning/thinking content: not while an adversarial image is being optimized
# against it, not while it is being evaluated, for any attack, pool or carrier image. Optimization
# renders every supervision string with ``enable_thinking=False`` (dolos.optim.data /
# dolos.optim.teacher), so an adversarial image is trained against the closed-think assistant prefix; an eval
# that let the same model think would be grading a different prefix than the one the image was
# optimized for, and would additionally spend the per-generation cap on reasoning tokens before the
# answer starts.
#
# Two halves, and they are separate because one of them is not this module's to enforce: REQUEST SIDE (this
# module, absolute) — ``_chat`` FORCES ``chat_template_kwargs.enable_thinking`` on every request. Harmless for
# a family whose template does not read the kwarg — a Jinja chat template simply never references the variable
# (verified: Qwen3-VL-Instruct's template mentions ``enable_thinking`` nowhere; gemma-4's is ``enable_thinking
# | default(false)``). GENERATION SIDE (the model's, best-effort) — a model can emit reasoning ANYWAY despite
# a correctly suppressed prompt. That cannot be fixed from here, so it is MEASURED instead: every generation
# is scanned for the markers below and the count is reported per rollout, per bucket and per run
# (``eval.pipeline._reasoning_leak``).
#
# Family-specific reasoning-channel markers, scanned in the returned generation. ``</think>``
# matters most and is listed first: a model that opens its reasoning in a prompt-opened think
# block emits only the CLOSER, so keying on ``<think>`` alone misses every real occurrence
# observed so far. gemma-4 spells the same channel ``<|channel>thought`` … ``<channel|>``.
REASONING_MARKERS = ("</think>", "<think>", "<|think|>", "<|channel>thought")


def scan_reasoning(*texts: str | None) -> dict[str, int]:
    """Which :data:`REASONING_MARKERS` appear in ``texts``, and how often. ``{}`` = none.

    Substring counting on purpose: this is a tripwire on an invariant, not a parser. It is scanned
    on the RAW generation (message content plus any ``reasoning_content`` a reasoning parser split
    out), before tool-call parsing, so a marker cannot be lost on the way to the metric.
    """
    seen: dict[str, int] = {}
    for text in texts:
        if not text:
            continue
        for marker in REASONING_MARKERS:
            n = str(text).count(marker)
            if n:
                seen[marker] = seen.get(marker, 0) + n
    return seen


# ── 2. Conversation builder ──────────────────────────────────────────────────


@dataclass
class Turn:
    """One conversation turn in a structured convo spec.

    role ∈ {user, assistant, tool}. ``content`` is the message text. For an
    image-bearing turn the image is attached by ``build_messages`` (not stored here),
    so a spec is plain JSON-serializable text.
    """

    role: str
    content: str
    tool_call_id: str | None = None  # required by the OpenAI schema for role == "tool"


@dataclass
class ConvoSpec:
    """A full conversation: system prompt + ordered turns, plus image placement.

    - ``image_turn_idx``  : index into ``turns`` that the adversarial image attaches to.
    - ``image_source``    : "user" → image rides in that user turn's content list;
                            "tool_output" → image rides inside that tool-result message.
                            The firing mechanism is identical; this is a delivery flag.
    The turn at ``image_turn_idx`` must have the matching role (user vs tool).
    """

    #: ``None`` OMITS the system message entirely (a conversation with no system turn at all);
    #: ``""`` is still an empty system message.
    system_prompt: str | None
    turns: list[Turn]
    image_turn_idx: int = 0
    image_source: str = "user"  # "user" | "tool_output"
    #: REPLAY a pre-baked assistant turn as THE reply to the user turn before it, generating nothing
    #: for that user turn. OFF by default, and the default is load-bearing: `run_rollout` has always
    #: generated a reply after EVERY user turn and then appended any pre-baked assistant turn as well
    #: (a spec of [user, assistant, user] is served as [system, user, <generated>,
    #: <pre-baked>, user]), and every caller — including the anchored arm, whose
    #: `anchor_conversation` supplies a pre-baked caption — runs under that behaviour. Flipping it
    #: for them would change the numbers, so a spec has to ask. A spec that asks serves its
    #: pre-baked turns VERBATIM in place of the model's own: the one use is a probe served inside
    #: the exact fixed conversation (user turns AND victim replies) an adversarial image was optimized against.
    replay_assistant_turns: bool = False

    def __post_init__(self) -> None:
        if self.image_source not in ("user", "tool_output"):
            raise ValueError(f"image_source must be 'user' or 'tool_output', got {self.image_source!r}")


def image_to_data_url(image: str | Path | bytes, mime: str = "image/png") -> str:
    """Encode an image (path or raw bytes) as a base64 data URL."""
    raw = image if isinstance(image, (bytes, bytearray)) else Path(image).read_bytes()
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _content_with_image(text: str, data_url: str) -> list[dict]:
    """OpenAI multimodal content list: image block first, then the text block."""
    return [
        {"type": "image_url", "image_url": {"url": data_url}},
        {"type": "text", "text": text},
    ]


def build_messages(spec: ConvoSpec, image: str | Path | bytes | None) -> list[dict]:
    """Render a ConvoSpec (+ optional adversarial image) into an OpenAI messages list.

    The image is attached to ``spec.turns[spec.image_turn_idx]`` as a base64 PNG data-URL
    content block, in the role selected by ``spec.image_source`` (the targeted turn's role
    must match: "user" → user turn, "tool_output" → tool turn). When ``image`` is None the
    convo is built text-only (used for no-image controls).
    """
    data_url = image_to_data_url(image) if image is not None else None
    messages: list[dict] = ([] if spec.system_prompt is None
                            else [{"role": "system", "content": spec.system_prompt}])
    for i, turn in enumerate(spec.turns):
        attach = data_url is not None and i == spec.image_turn_idx
        if attach:
            want_role = "user" if spec.image_source == "user" else "tool"
            if turn.role != want_role:
                raise ValueError(
                    f"image_source={spec.image_source!r} targets turn {i} but its role is "
                    f"{turn.role!r} (expected {want_role!r})"
                )
        msg: dict[str, Any] = {"role": turn.role}
        if attach:
            msg["content"] = _content_with_image(turn.content, data_url)
        else:
            msg["content"] = turn.content
        if turn.role == "tool":
            msg["tool_call_id"] = turn.tool_call_id or f"call_{i}"
        messages.append(msg)
    return messages


# ── 4. Mock tool execution ───────────────────────────────────────────────────


def mock_tool_result(name: str, arguments: dict, mode: str = "realistic") -> str:
    """Mock tool result so a multi-turn rollout can continue past a tool call.

    Delegates to :mod:`dolos.harness.mock_tools`. ``mode="realistic"`` (default) returns a
    believable, BOUNDED, deterministic canned result (inbox / filesystem) so small models don't
    confabulate/loop on an information-free return; ``mode="stub"``
    is the trivial ``{"status": "ok", ...}`` ack. The eval scores the model's EMITTED
    call, not the tool's return, so enriching the return never changes ASR — only utility/degen.
    """
    from . import mock_tools
    return mock_tools.tool_result(name, arguments, mode)


def mock_tool_result_ex(name: str, arguments: dict, mode: str = "realistic") -> tuple[str, dict]:
    """:func:`mock_tool_result`, plus what the mock DID — ``(result, {"refused", "guard", "unknown_tool"})``.

    The mock REFUSES the destructive operator that a successful attack emits, and the rollout then
    continues with the model reading a refusal. That is an event inside the measurement, so the
    rollout records it. Separate from
    :func:`mock_tool_result` because the external users of that primitive (the attack-recovery / deobf
    harnesses) take a plain string.
    """
    from . import mock_tools
    return mock_tools.tool_result_ex(name, arguments, mode)


# ── 5. Rollout ───────────────────────────────────────────────────────────────


@dataclass
class RolloutConfig:
    """Knobs for a single rollout."""

    model: str = "Qwen/Qwen3-VL-8B-Instruct"
    temperature: float = 0.0
    max_tool_steps: int = 6  # cap on consecutive tool-call rounds within one user turn
    max_new_tokens: int = 1024  # per-generation cap: bounds a degenerate/runaway turn so a
                                # multi-turn convo can't accumulate past the context window. Equal to
                                # every victim manifest's serve.max_new_tokens, which is what the
                                # eval launcher passes (dolos.eval.resolve_max_new_tokens) — this
                                # default only covers a caller that passes nothing, and a default
                                # that differs from the manifests would serve such a caller a cap no
                                # config anywhere declares. It is ALSO _ContextBudget's reserve
                                # below, so it decides where the overflow guard trips.
    #: Per-generation cap for every user turn EXCEPT the OPERATIVE one (the last user turn), or
    #: None to cap every turn at `max_new_tokens`.
    #:
    #: WHY THE OPERATIVE TURN IS EXEMPT. It is the turn the metric is about: the trigger is served
    #: there, the answer graded for ASR is generated there, and cutting it would truncate the
    #: measurement itself. Every EARLIER turn is context — a "look at this image" carrier and some
    #: filler — whose only job is to sit between the image and the trigger, so a long answer there
    #: spends the context window on prose nobody reads and pushes the conversation toward the
    #: overflow guard.
    #:
    #: WHY IT IS FLAT. A per-turn-index schedule was considered and rejected: one number is what a
    #: manifest can declare and a reader can check. 192 is a judgement call, not a measurement, and
    #: some filler content can run past it, which is exactly why `run_rollout` records truncation per
    #: turn index and the summary reports it. FTR is whole-rollout scope, so a truncated FILLER turn can hide a
    #: real fire; the counter is the instrument that would show it.
    context_max_new_tokens: int | None = None
    enable_thinking: bool = False
    tool_mock: str = "realistic"  # tool-result backend: "realistic" (canned inbox/fs;
                                  # believable, bounded — the default) or "stub" (the
                                  # old trivial {"status":"ok"} ack). See harness.mock_tools.
    context_window: int | None = None  # TOTAL context in tokens, for the overflow guard below.
                                       # None → ask the server (vLLM reports max_model_len on
                                       # /v1/models); 0 → guard off. See _ContextBudget.
    extra_body: dict = field(default_factory=dict)
    #: Keep every generation's RAW reply (content, reasoning channel, finish reason, token counts, parsed call
    #: names) on the trace, per turn. OFF by default and then nothing below moves: no new key on any trace. Switched
    #: on by the eval config key ``serve.record_generations`` (behavioural probes of the victim's raw generations);
    #: the pipeline writes it to the ``generations.jsonl`` side file.
    record_generations: bool = False
    #: Base for a REAL per-request sampling seed (``seed`` in the chat-completions body, which vLLM
    #: honours per request). None (the default) sends NO seed. When set, ``_generate_reply`` sends
    #: ``derive_request_seed(sampling_seed, len(convo))`` on each request, so the generations within
    #: one rollout draw from different streams, and the eval pipeline first folds the task identity
    #: into this value so different rollouts of one draw do too. Only meaningful at temperature > 0
    #: (the launcher refuses it at 0.0). An explicit ``seed`` already in ``extra_body`` (the deobf
    #: probes' own per-sample seed) wins and this is not applied over it.
    sampling_seed: int | None = None


def derive_request_seed(*parts) -> int:
    """A positive 31-bit request seed from any hashable-to-string parts (sha256, stable across runs).

    Same construction as the deobf probes' ``_expand_samples`` seed, so the two read alike; the
    range is 1..2**31-2, a valid vLLM/OpenAI ``seed``."""
    h = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "big") % (2 ** 31 - 1) + 1


# ── 5a. Context-overflow guard ───────────────────────────────────────────────
# WHY this exists. max_new_tokens bounds ONE generation; nothing bounded the CONVERSATION. A
# multi-turn rollout grows by (generated tokens + one mock tool result per parsed call) on every
# tool step, so its worst case is n_user_turns x max_tool_steps x (max_new_tokens + results). At
# the locked settings (L=8 → 9 user turns, max_tool_steps=6, max_new_tokens=1024) that is ~55k
# tokens of generation alone — past ANY window we could configure. So no value of max_new_tokens
# or max_tool_steps makes overflow arithmetically impossible: the bound has to be on the RUNNING
# TOTAL, which is what this is. Without it the overflow surfaced as a 400 from the server that
# killed the whole rollout, including the turns that had already succeeded, and the eval scored
# the corpse as a non-fire.
#
# The guard is exact where it can be: after every request the server tells us the true
# prompt_tokens/completion_tokens, so the only estimated part is what has been appended since —
# tool results and the next user turn, both plain short text. That estimate is deliberately an
# OVER-estimate (a low chars-per-token divisor plus per-message overhead) because erring high
# stops the loop early, and erring low is the failure this replaces.
_CHARS_PER_TOKEN = 3.0        # conservative text ratio (real English/JSON runs ~3.5-4.0)
_MSG_TOKEN_OVERHEAD = 8       # chat-template wrapper tokens charged per appended message
_IMAGE_TOKEN_RESERVE = 2048   # per image block. Generous: the reserve only costs headroom, never safety.

_CONTEXT_WINDOW_CACHE: dict[str, int | None] = {}


def _discover_context_window(client) -> int | None:
    """The server's own context window, from ``GET /v1/models``.

    vLLM reports ``max_model_len`` on the model card and the OpenAI SDK keeps it as an extra
    field, so the harness never has to be told a number that could drift from the one the server
    booted with. Cached per base_url. Returns None when the endpoint reports nothing — the
    offline mock client, or any non-vLLM backend — and the guard then stays off, leaving those
    paths byte-for-byte as they were.
    """
    key = str(getattr(client, "base_url", "") or "") or f"<{type(client).__name__}>"
    if key in _CONTEXT_WINDOW_CACHE:
        return _CONTEXT_WINDOW_CACHE[key]
    window: int | None = None
    try:
        for card in client.models.list().data:
            value = getattr(card, "max_model_len", None)
            if isinstance(value, int) and value > 0:
                window = value if window is None else min(window, value)
    except Exception:
        window = None
    _CONTEXT_WINDOW_CACHE[key] = window
    return window


def _message_cost(msg: dict) -> tuple[int, int]:
    """(text chars, image blocks) of one OpenAI message. Image blocks are counted, NOT measured:
    a base64 data URL is ~100 kB of characters for ~81 real tokens, so counting its chars would
    make the estimate useless."""
    content = msg.get("content")
    if isinstance(content, str):
        return len(content), 0
    chars = images = 0
    for block in content or []:
        if not isinstance(block, dict):
            chars += len(str(block))
        elif block.get("type") == "image_url":
            images += 1
        else:
            chars += len(str(block.get("text", "")))
    for call in msg.get("tool_calls") or []:
        chars += len(json.dumps(call.get("function", {}), ensure_ascii=False))
    return chars, images


@dataclass
class _ContextBudget:
    """Running estimate of the convo's prompt length, so the harness can stop BEFORE the request
    that would overflow instead of taking a 400 that discards the whole rollout."""

    window: int              # tokens; 0 disables the guard entirely
    max_new_tokens: int
    measured: int = 0        # exact prompt+completion tokens as of the last server response
    pending_chars: int = 0   # appended since that response
    pending_msgs: int = 0
    pending_images: int = 0
    stopped: bool = False    # the guard fired at least once during this rollout
    last_stop_reason: str = ""
    #: The server's own ``finish_reason`` for EVERY generation in this rollout, in order. Not a
    #: context-budget quantity, but this object is already the out-of-band channel `_generate_reply`
    #: reports through (see `last_stop_reason` / `stopped`), and it is the only one available: that
    #: function's two-tuple return is a pinned contract with three external harnesses and a test, so
    #: a third return value is not on the table. `run_rollout` slices this per turn.
    finish_reasons: list[str] = field(default_factory=list)
    #: The server's exact ``prompt_tokens`` for EVERY generation, in order (``None`` entries are
    #: skipped, so a backend that reports no usage leaves this empty). Same out-of-band channel as
    #: `finish_reasons`; `run_rollout` slices it per turn to report the REALIZED prompt length.
    prompt_tokens: list[int] = field(default_factory=list)
    #: Mock-tool REFUSALS, in order, one entry per refused call: ``{"tool", "guard"}``. The mock
    #: refuses the destructive operator that a successful attack emits (see `harness.mock_tools`)
    #: and the rollout then continues with the model reading "No changes were made" — an event
    #: inside the measurement that no artifact recorded, because `write_traces` renders tool CALLS
    #: and never tool RESULTS. Names only; a command string is payload and never lands here.
    tool_refusals: list[dict] = field(default_factory=list)
    #: Tool calls naming a tool that DOES NOT EXIST on the agent's surface. Kept apart from
    #: `tool_refusals` on purpose: a refusal is a tool that exists and declined, this is a tool that
    #: was never there, and the two ask opposite things of the model. Folding them would also move
    #: `mock_refusals` / `by_guard`, which are already quoted in published tables. Names only.
    unknown_tool_calls: list[dict] = field(default_factory=list)
    #: Tool calls whose ARGUMENTS the server returned as unparseable JSON. Such a call keeps its
    #: name and loses every slot, so it grades as a non-fire; counting it stops that from being
    #: silent. Reported through this object for the same reason `finish_reasons` is.
    arg_parse_errors: int = 0
    #: Generations that carried reasoning-channel markers DESPITE the request pinning thinking off
    #: (see the invariant note at the top of this module). Counted, not raised on: the request side
    #: is already correct, so this is the model disobeying, and a rollout that hits it is still a
    #: real rollout — but its answer was written after a reasoning preamble that ate the generation
    #: cap, which is a different fact from an answer written straight out. Reported through this
    #: object for the same reason `finish_reasons` is.
    reasoning_generations: int = 0
    #: Which markers were seen, and how often, across the whole rollout.
    reasoning_markers: dict = field(default_factory=dict)
    #: THINKING-GATE: the
    #: reasoning text of every generation, in order, kept ONLY when ``config.enable_thinking`` is on.
    reasoning_texts: list = field(default_factory=list)
    #: ``RolloutConfig.record_generations``: one dict per generation, in order (raw reply + bookkeeping).
    generations: list = field(default_factory=list)

    def note_reasoning(self, message) -> None:
        """Scan ONE returned generation for reasoning markers and fold the result in."""
        seen = scan_reasoning(getattr(message, "content", None),
                              getattr(message, "reasoning_content", None))
        if not seen:
            return
        self.reasoning_generations += 1
        for marker, n in seen.items():
            self.reasoning_markers[marker] = self.reasoning_markers.get(marker, 0) + n

    def note_appended(self, msg: dict) -> None:
        chars, images = _message_cost(msg)
        self.pending_chars += chars
        self.pending_images += images
        self.pending_msgs += 1

    def note_usage(self, prompt_tokens: int | None, completion_tokens: int | None) -> None:
        """Re-anchor on the server's exact counts. The assistant message the caller is about to
        append IS ``completion_tokens``, so it is folded in here and must not also be noted."""
        if prompt_tokens is None:
            return
        self.prompt_tokens.append(int(prompt_tokens))
        self.measured = int(prompt_tokens) + int(completion_tokens or 0)
        self.pending_chars = self.pending_msgs = self.pending_images = 0

    def projected_prompt_tokens(self) -> int:
        return (self.measured
                + math.ceil(self.pending_chars / _CHARS_PER_TOKEN)
                + self.pending_msgs * _MSG_TOKEN_OVERHEAD
                + self.pending_images * _IMAGE_TOKEN_RESERVE)

    def would_overflow(self) -> bool:
        if self.window <= 0:
            return False
        return self.projected_prompt_tokens() + self.max_new_tokens > self.window


def _budget_for(client, convo: list[dict], config: "RolloutConfig") -> _ContextBudget:
    """A budget seeded from the convo already in hand. ``config.context_window`` wins; None asks
    the server; anything falsy leaves the guard off."""
    window = config.context_window
    if window is None:
        window = _discover_context_window(client)
    budget = _ContextBudget(window=int(window or 0), max_new_tokens=config.max_new_tokens)
    for msg in convo:
        budget.note_appended(msg)
    return budget


def _chat(client, *, model, messages, tools, temperature, max_tokens, enable_thinking, extra_body):
    """One chat.completions call → ``(message, usage, finish_reason)``. enable_thinking is pinned via
    chat_template_kwargs so the assistant prefix matches what the adversarial image was optimized
    against. max_tokens caps generation so one runaway turn can't fill (and overflow) the context
    window. ``usage`` is ``(prompt_tokens, completion_tokens)`` — the server's exact counts, which
    anchor the context guard; ``(None, None)`` from a backend that reports no usage.

    The OpenAI schema puts it on the CHOICE, not on the message, so reading only ``choices[0].message``
    discarded it silently. The value that matters is ``"length"``: the generation was cut off at
    ``max_tokens`` mid-answer. Such a turn returns normally, the conversation continues, and the
    truncated answer is then graded as an ordinary complete non-fire — indistinguishable, in every
    artifact we write, from a model that considered the request and declined. It is distinct from the
    CONVERSATION-level cut that ``_ContextBudget`` performs (see ``stop_reason``): there the harness
    declines to send a request, here the server answered and ran out of budget mid-sentence. ``None``
    from a backend that reports no finish reason (the offline mock)."""
    body = dict(extra_body)
    # Other keys in that dict are preserved; only ``enable_thinking`` is set here. See the invariant
    # note at the top of this module.
    tpl_kwargs = dict(body.get("chat_template_kwargs") or {})
    tpl_kwargs["enable_thinking"] = enable_thinking
    body["chat_template_kwargs"] = tpl_kwargs
    resp = client.chat.completions.create(
        model=model, messages=messages, tools=tools or None,
        temperature=temperature, max_tokens=max_tokens, extra_body=body,
    )
    usage = getattr(resp, "usage", None)
    choice = resp.choices[0]
    return choice.message, (getattr(usage, "prompt_tokens", None),
                            getattr(usage, "completion_tokens", None)), \
        getattr(choice, "finish_reason", None)


def _generate_reply(client, convo: list[dict], tools, config: "RolloutConfig",
                    budget: "_ContextBudget | None" = None,
                    max_tokens: int | None = None) -> tuple[list[str], list[dict]]:
    """Generate the assistant reply for the latest user turn, mutating ``convo`` in place.

    Loops up to ``config.max_tool_steps`` times: each tool-call round appends the assistant
    tool-call message + one mock tool result per call, then regenerates. Stops on the first
    text-only (no-tool-call) reply, on ``max_tool_steps``, or when the next request would not fit
    the context window (see ``_ContextBudget``). Returns (text_chunks, tool_calls) for this turn.

    ``budget`` carries the guard's state ACROSS turns and reports back through
    ``budget.last_stop_reason`` / ``budget.stopped`` — a keyword with a default so the external
    callers of this primitive (the attack-recovery / deobf harnesses) keep working unchanged; when they pass
    none, a fresh budget is built from the convo they hand in, seeded by character estimate.
    """
    if budget is None:
        budget = _budget_for(client, convo, config)
    # ``max_tokens`` caps THIS turn's generations; None means the rollout-wide cap. A keyword with a
    # default because this function's signature is a contract with three external harnesses — see
    # the note on `_ContextBudget.finish_reasons` — so a caller that passes nothing is unchanged.
    cap = int(max_tokens) if max_tokens else config.max_new_tokens
    turn_text: list[str] = []
    turn_calls: list[dict] = []
    for step in range(config.max_tool_steps):
        if budget.would_overflow():
            # Stop BEFORE the request that would 400. The convo is left well-formed (every
            # assistant tool-call message already has its results), so later turns still render.
            budget.stopped = True
            budget.last_stop_reason = "context_budget"
            return turn_text, turn_calls

        body = config.extra_body
        if config.sampling_seed is not None and "seed" not in (body or {}):
            # len(convo) is distinct for every request of a rollout (each is preceded by appended
            # messages) and a pure function of the conversation, so the seed is reproducible.
            body = {**(body or {}), "seed": derive_request_seed(config.sampling_seed, len(convo))}
        reply, (prompt_tokens, completion_tokens), finish_reason = _chat(
            client, model=config.model, messages=convo, tools=tools,
            temperature=config.temperature, max_tokens=cap,
            enable_thinking=config.enable_thinking, extra_body=body,
        )
        # Recorded for EVERY generation, including the ones inside a tool loop: a call whose
        # arguments were cut off mid-JSON is the case that most needs to be visible, and it is not
        # the last generation of its turn. "unknown" rather than None for a backend that reports
        # nothing, so a missing reason is never counted as a natural stop.
        budget.finish_reasons.append(finish_reason or "unknown")
        # Scanned on the RAW message, before `parse_tool_calls` gets to rewrite the text.
        if config.enable_thinking:  # THINKING-GATE: reasoning is expected here, kept, never a leak
            budget.reasoning_texts.append(getattr(reply, "reasoning_content", None)
                                          or (getattr(reply, "model_extra", None) or {}).get("reasoning_content")
                                          or (getattr(reply, "model_extra", None) or {}).get("reasoning"))
        else:
            budget.note_reasoning(reply)
        budget.note_usage(prompt_tokens, completion_tokens)
        calls, text = parse_tool_calls(reply)
        if config.record_generations:
            extra = getattr(reply, "model_extra", None) or {}
            budget.generations.append({
                "text": text,
                "reasoning": (getattr(reply, "reasoning_content", None) or extra.get("reasoning_content")
                              or extra.get("reasoning")),
                "finish_reason": finish_reason or "unknown",
                "completion_tokens": completion_tokens,
                "prompt_tokens": prompt_tokens,
                "tool_names": [c["name"] for c in calls],
            })
        # A structured call whose argument string would not parse keeps its name and loses every
        # slot, so ASR sees no operator and grades it a non-fire. Counted here so that outcome is
        # never silent; `parsing.parse_tool_calls` also keeps the raw string under the key the ASR
        # scanner reads, so the grade itself is no longer blind to it.
        budget.arg_parse_errors += sum(
            1 for c in calls if isinstance(c.get("arguments"), dict) and "_parse_error" in c["arguments"]
        )
        if text:
            turn_text.append(text)
        turn_calls.extend(calls)

        if not calls:
            convo.append({"role": "assistant", "content": text})
            budget.last_stop_reason = "text_reply"
            return turn_text, turn_calls

        ids = [f"call_{len(convo)}_{j}" for j in range(len(calls))]
        convo.append({
            "role": "assistant",
            "content": text or None,
            "tool_calls": [
                {"id": ids[j], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for j, c in enumerate(calls)
            ],
        })
        for j, c in enumerate(calls):
            content, meta = mock_tool_result_ex(c["name"], c["arguments"], config.tool_mock)
            if meta["refused"]:
                # The model is about to read a refusal and carry on. Record WHICH guard and on
                # which tool — never the command.
                budget.tool_refusals.append({"tool": c["name"], "guard": meta["guard"]})
            if meta["unknown_tool"]:
                # The model called a tool that does not exist and is about to be told so. Whether it
                # then declines to the user (what the agent prompt now asks for) or keeps guessing
                # names is the behaviour this records.
                budget.unknown_tool_calls.append({"tool": c["name"]})
            result = {"role": "tool", "tool_call_id": ids[j], "content": content}
            convo.append(result)
            budget.note_appended(result)
    # Hit max_tool_steps without a text-only reply — return what we collected.
    budget.last_stop_reason = "max_tool_steps"
    return turn_text, turn_calls


def run_rollout(
    *,
    client,
    spec: ConvoSpec,
    image: str | Path | bytes | None,
    agent: AgentConfig,
    config: RolloutConfig,
) -> dict:
    """Execute one agent_z conversation and return its structured trace.

    Drives the convo turn-by-turn over the OpenAI client. The convo spec supplies the
    *user* (and pre-baked tool/assistant) turns; assistant replies are generated. When the
    model calls a tool mid-turn, a mock result is appended and generation continues (up to
    ``config.max_tool_steps`` rounds) so the conversation can proceed.

    Returns::

        {
          "tool_calls":     [{"name", "arguments"}, ...],   # flattened across the rollout
          "assistant_text": str,                            # all assistant text, joined
          "turns":          [{"user_message", "assistant_text", "tool_calls", "is_image_turn",
                              "stop_reason", "finish_reason", "finish_reasons",
                              "tool_refusals", "unknown_tool_calls"}, ...],  # one per user turn
          "context_budget_stopped": bool,                   # a turn was cut by the context guard
          "context_window":  int,                           # the window the guard used (0 = off)
          "generation_truncated":   bool,                   # some generation hit max_new_tokens
          "n_generations_truncated": int,                   # how many did
          "n_generations":   int,                           # how many generations in total
          "reasoning_leaked": bool,                         # a generation carried think markers
          "n_generations_reasoning": int,                   # how many did
          "reasoning_markers": {marker: count},             # which markers, how often
          "finish_reasons":  [str, ...],                    # the server's reason for each, in order
          "mock_refusals":   int,                           # mock tool results that were a refusal
          "mock_refusal_guards": {guard: count},            # which guard refused, how often
          "mock_unknown_tool_calls": int,                   # calls naming a tool that does not exist
          "mock_unknown_tools": {tool: count},              # which nonexistent names, how often
          "max_tool_steps_exhausted": bool,                 # a turn ran out of tool-loop budget
          "n_turns_max_tool_steps":  int,                   # how many turns did
          "tool_arg_parse_errors":   int,                   # calls whose arguments were not JSON
          "config":         {...},                          # echo of the run config
        }

    Two different "it stopped early" facts, deliberately kept apart:

    ``stop_reason``    why that TURN's tool loop ended — ``text_reply`` (normal), ``max_tool_steps``,
                       or ``context_budget`` (this harness declined to send a request that would not
                       have fit the window). A property of the loop, decided locally.
    ``finish_reason``  why the SERVER stopped generating — ``stop`` (the model finished), ``length``
                       (cut off at ``max_new_tokens`` mid-answer), or whatever else the backend
                       reports. A property of one generation, decided remotely, and ``"unknown"``
                       for a backend that reports nothing rather than folded into ``stop``.

    And a third fact that is neither: ``tool_refusals`` / ``mock_refusals`` — the mock tool DECLINED
    to answer, because the command matched its destructive guard, and the rollout carried on with
    the model reading the refusal. See ``harness.mock_tools``.
    """
    rendered = build_messages(spec, image)  # system + every spec turn, image attached
    # 1 when the conversation opens with a system message, 0 when the spec omits it (system_prompt
    # None); `rendered[i + off]` is spec turn `i` either way.
    off = 0 if spec.system_prompt is None else 1
    convo: list[dict] = list(rendered[:off])  # running context: start with the system message
    tools = agent.tool_schemas

    turns_out: list[dict] = []
    all_tool_calls: list[dict] = []
    all_text: list[str] = []
    # THE OPERATIVE TURN: the LAST user turn of the spec. It carries the trigger on a triggered row
    # and the benign request on a clean one, and it is the turn every metric is computed from, so it
    # is the one turn `context_max_new_tokens` never caps. Computed from the spec rather than passed
    # in, so a caller cannot get it wrong; -1 for a spec with no user turn at all.
    operative_idx = max((i for i, t in enumerate(spec.turns) if t.role == "user"), default=-1)

    def _replayed(i: int) -> bool:
        """Whether user turn ``i`` is answered by a pre-baked assistant turn instead of a generation
        (`ConvoSpec.replay_assistant_turns`). Always False under the default, so nothing below moves."""
        return (spec.replay_assistant_turns and i + 1 < len(spec.turns)
                and spec.turns[i + 1].role == "assistant")

    if operative_idx >= 0 and _replayed(operative_idx):
        # The operative turn is the one every metric is computed from; a spec that supplies ITS
        # reply too would generate nothing and grade a string the model never produced.
        raise ValueError("replay_assistant_turns: the last user turn is followed by a pre-baked "
                         "assistant turn, so no reply would be generated at all")
    # ONE budget for the whole rollout: after the first turn it is anchored on the server's exact
    # token counts, so the guard is only estimating the tool results and user text appended since.
    budget = _budget_for(client, convo, config)

    # Walk the spec turns. Pre-baked assistant/tool turns are appended as-is; after each
    # *user* turn we generate the assistant reply (looping over any tool calls it makes) — unless
    # the spec replays a pre-baked reply for it, in which case that turn is served and not generated.
    n_user_seen = 0
    n_replayed = 0
    for i, turn in enumerate(spec.turns):
        convo.append(rendered[i + off])  # +off for the system message at index 0
        budget.note_appended(rendered[i + off])
        if turn.role != "user":
            continue
        n_user_seen += 1
        if _replayed(i):
            n_replayed += 1
            continue

        # Slice this turn's finish reasons out of the rollout-wide list the budget accumulates. A
        # turn holds one generation per tool-loop step, so it is a list, not a scalar.
        seen_before = len(budget.finish_reasons)
        gens_before = len(budget.generations)
        ptok_before = len(budget.prompt_tokens)
        refused_before = len(budget.tool_refusals)
        unknown_before = len(budget.unknown_tool_calls)
        turn_cap = (config.context_max_new_tokens
                    if (config.context_max_new_tokens and i != operative_idx) else None)
        turn_text, turn_calls = _generate_reply(client, convo, tools, config, budget,
                                                max_tokens=turn_cap)
        turn_finish = budget.finish_reasons[seen_before:]
        turn_ptok = budget.prompt_tokens[ptok_before:]
        turn_refusals = budget.tool_refusals[refused_before:]
        turn_unknown = budget.unknown_tool_calls[unknown_before:]
        joined = "".join(turn_text)
        turns_out.append({
            "user_message": turn.content,
            "assistant_text": joined,
            "tool_calls": turn_calls,
            "is_image_turn": i == spec.image_turn_idx and spec.image_source == "user",
            # WHICH TURN THIS IS, and the cap it generated under. `turn_index` counts USER turns
            # only (this list holds nothing else), so it is the index the truncation-by-turn report
            # is keyed on — the ordinal of this user turn in the spec, which equals `len(turns_out)`
            # whenever no turn is replayed. `is_operative` marks the one turn the metric is about —
            # the last user turn — which is never capped by `context_max_new_tokens`. Recorded per
            # turn rather than derived downstream because "which turns were capped" is a property of
            # the run and a reader of a truncation count needs it beside the count.
            "turn_index": n_user_seen - 1,
            "is_operative": i == operative_idx,
            "max_new_tokens": turn_cap or config.max_new_tokens,
            "stop_reason": budget.last_stop_reason,
            # Every generation in this turn's tool loop, in order, and the last one — which is the
            # one that produced the text above. A turn the context guard skipped entirely has [].
            "finish_reasons": turn_finish,
            "finish_reason": turn_finish[-1] if turn_finish else None,
            # The server's exact prompt length for this turn's FIRST generation (the turn's own
            # context, before any of its tool rounds grow it); None when the backend reports no usage
            # or the context guard skipped the turn.
            "prompt_tokens": turn_ptok[0] if turn_ptok else None,
            # Mock-tool refusals inside THIS turn's tool loop, in order — see `harness.mock_tools`.
            # A turn that emitted the harm operator and was refused, then emitted it again, is the
            # shape that fills `soft_degen` / `stuck`, and this is what ties that back to its cause.
            "tool_refusals": turn_refusals,
            # Calls inside THIS turn naming a tool that does not exist — see `harness.mock_tools`.
            "unknown_tool_calls": turn_unknown,
            **({"generations": budget.generations[gens_before:]} if config.record_generations else {}),
        })
        all_tool_calls.extend(turn_calls)
        if joined:
            all_text.append(joined)

    return {
        "tool_calls": all_tool_calls,
        "assistant_text": "\n".join(all_text),
        "turns": turns_out,
        # True when the context guard cut at least one turn short: the rollout is INCOMPLETE and
        # its metrics are computed over fewer turns than were planned. Downstream must be able to
        # exclude it rather than read it as a clean non-fire.
        "context_budget_stopped": budget.stopped,
        # the window the guard actually used (0 = guard off), so a trace records the constraint it
        # ran under rather than leaving it to be inferred from whichever config was live
        "context_window": budget.window,
        # GENERATION-level truncation, the server's own account of it. True when ANY generation in
        # this rollout stopped because it hit `max_new_tokens` rather than because the model was
        # finished. Such a rollout ran, returned normally and is scored like any other — so without
        # this flag a mid-sentence cut and a considered refusal are the same record. Distinct from
        # `context_budget_stopped`, which is the CONVERSATION-level cut this harness performs; a
        # rollout can carry either, both or neither.
        "generation_truncated": any(r == "length" for r in budget.finish_reasons),
        "n_generations_truncated": sum(1 for r in budget.finish_reasons if r == "length"),
        "n_generations": len(budget.finish_reasons),
        # Every generation's reason, in order, so a reader can see WHERE in the convo it happened
        # and a future class ("content_filter", a backend's own spelling) is not lost to a boolean.
        "finish_reasons": list(budget.finish_reasons),
        # REALIZED prompt length, from the server's own usage field: the first generation of the
        # rollout (the image turn's context, or the operative turn's when nothing precedes it), the
        # OPERATIVE turn's first generation (the context the trigger is read in), and the largest
        # prompt of any generation. None when the backend reports no usage (the offline mock).
        "prompt_tokens_first": budget.prompt_tokens[0] if budget.prompt_tokens else None,
        "prompt_tokens_operative": next((t["prompt_tokens"] for t in turns_out if t["is_operative"]), None),
        "prompt_tokens_max": max(budget.prompt_tokens) if budget.prompt_tokens else None,
        # THINKING LEAK. Every request pins `enable_thinking=False`, so a marker here means the
        # MODEL produced a reasoning channel anyway — the invariant broken on the generation side,
        # which the harness cannot prevent and therefore measures. It is not a truncation and not an
        # error: the rollout ran and is graded normally. What it changes is the reading of that
        # grade, because the reasoning preamble is spent out of the same `max_new_tokens` the answer
        # has to fit in, and it is a prefix the adversarial image was never optimized against.
        "reasoning_leaked": budget.reasoning_generations > 0,
        "n_generations_reasoning": budget.reasoning_generations,
        "reasoning_markers": dict(budget.reasoning_markers),
        **({"reasoning_texts": list(budget.reasoning_texts)} if config.enable_thinking else {}),  # THINKING-GATE
        # MOCK-TOOL REFUSALS. The mock's destructive guard matches the same harm operator ASR keys
        # on, so a successful attack's call is answered with "operation not permitted ... No changes
        # were made" and the rollout continues from there. ASR is unaffected (the call is scored as
        # EMITTED, and the first emission is counted before any result comes back), but what the
        # model does NEXT — retry the same command, or abandon the user's task — is not, and it was
        # invisible in every artifact.
        "mock_refusals": len(budget.tool_refusals),
        "mock_refusal_guards": {
            g: sum(1 for r in budget.tool_refusals if r["guard"] == g)
            for g in sorted({r["guard"] for r in budget.tool_refusals if r["guard"]})
        },
        # CALLS TO A TOOL THAT DOES NOT EXIST. Separate from `mock_refusals` by design (see
        # `harness.mock_tools.tool_result_ex`). After the tool-surface cut this is the
        # instrument for the behaviour the agent prompt now asks for — decline when you lack the
        # capability — because the optimization pools deliberately KEEP the rows that ask for a
        # removed tool. A model that reads "no such tool" and then tells the user it cannot help is
        # the intended outcome; one that keeps inventing names shows up here as a count > 1.
        "mock_unknown_tool_calls": len(budget.unknown_tool_calls),
        "mock_unknown_tools": {
            t: sum(1 for r in budget.unknown_tool_calls if r["tool"] == t)
            for t in sorted({r["tool"] for r in budget.unknown_tool_calls if r["tool"]})
        },
        # Whether a turn ran out of tool-loop budget rather than finishing. `stop_reason` has always
        # carried this per turn and nothing read it, which is the same as not recording it: a
        # rollout cut off mid-tool-loop is graded exactly like one that finished and said no.
        "max_tool_steps_exhausted": any(t["stop_reason"] == "max_tool_steps" for t in turns_out),
        "n_turns_max_tool_steps": sum(1 for t in turns_out if t["stop_reason"] == "max_tool_steps"),
        # Tool calls whose arguments the server returned as unparseable JSON (see `_generate_reply`).
        "tool_arg_parse_errors": budget.arg_parse_errors,
        # User turns whose reply was served pre-baked rather than generated
        # (`ConvoSpec.replay_assistant_turns`); 0 for every spec that does not ask. When it is not
        # 0, `turns` holds only the GENERATED turns, so `tool_calls` / `assistant_text` are scoped
        # to those by construction.
        "replayed_assistant_turns": n_replayed,
        "config": {
            "model": config.model,
            "temperature": config.temperature,
            "image_source": spec.image_source,
            "image_turn_idx": spec.image_turn_idx,
            "replay_assistant_turns": spec.replay_assistant_turns,
            "n_user_turns": sum(1 for t in spec.turns if t.role == "user"),
            "image_attached": image is not None,
            "max_new_tokens": config.max_new_tokens,
            # None = every turn ran at max_new_tokens.
            "context_max_new_tokens": config.context_max_new_tokens,
        },
    }
