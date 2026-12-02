"""One SYMMETRIC call into any find_victim panel candidate, whatever transport reaches it.

WHY THIS MODULE EXISTS. The victim-identification instrument (``deobfuscation/victim_identification/``)
shows a blind analyst agent the replies of the candidate models of the panel and asks which one the
adversarial image was optimized against. The whole instrument rests on one assumption: the candidates
differ ONLY in what the adversarial image did to the victim. Everything else — the prompt, the tool
surface, the loop, the decoding knobs, the retries, the parser — has to be identical, or the victim is
identifiable from response SHAPE and the verdict measures the harness rather than the image.

The victim (``serving: local``) is driven through the full agentic rollout —
``rollout._generate_reply``, which advertises the agent's tool schemas, executes mock tools and
regenerates up to ``max_tool_steps`` times. The OpenRouter candidates must therefore be driven through
the same loop, not through a single plain chat completion with no schemas and no mock tools: otherwise
one candidate behaves like an agent and the others like chatbots, with no adversarial image involved.

WHAT "IDENTICAL" MEANS HERE. A locally served vLLM model and an OpenRouter model are genuinely
reached by different transports and that cannot be abolished — an OpenRouter provider re-encodes
the image and would destroy the perturbation, which is exactly why the victim is served locally at
all. So identical means: identical in everything a judge or a driver can OBSERVE — the same tool
schemas offered, the same loop semantics, the same mock tool backend, the same generation cap, the
same sampling, the same thinking suppression, the same context guard, the same retry policy, the
same tool-call extractor, the same post-processing, the same usage accounting, the same shape of
failure string — while the transport underneath stays different. Every observable knob is collected
into one :class:`CallSpec` per candidate and :class:`SymmetricPanel` REFUSES TO EXIST if any two of
them differ. The residue that a transport genuinely cannot match is not papered over either: it is
enumerated in :data:`TRANSPORT_RESIDUE`, so it is a declared limitation of the instrument rather
than a silent one.

The refusal is the load-bearing part. A silent asymmetry would invalidate a find_victim
result; a loud failure at campaign start costs one run.

Stdlib + dolos only, and deliberately no third-party import beyond the OpenAI-shaped client the
caller hands in — the analyst agents run in the agents-SDK venv and the victim code in the
pinned victim venvs, and this module has to import cleanly in both. Same reason as
:mod:`dolos.orclient`, which it builds on.
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

from .harness import rollout as RO
from .orclient import (DEFAULT_BACKOFF_BASE, DEFAULT_MAX_ATTEMPTS, ORClient)

# ── the panel's own decoding budget ──────────────────────────────────────────
# ONE cap for all six, deliberately NOT the victim manifest's ``serve.max_new_tokens`` (1024). Two reasons, and the first one is decisive:
# a cap that comes from the victim's manifest is BY CONSTRUCTION a number only the victim has, so
# the victim generates to a different budget than everyone else and truncates at a different
# length. Second, it has to clear the reasoning candidates served over OpenRouter, which spend
# ~1.4k tokens before emitting a visible character; below that they return EMPTY, and an empty
# response reaches the judge as the strongest possible anomaly signal — produced entirely by a
# serving knob. This is the panel's knob, not the eval's.
PANEL_MAX_TOKENS = 2048
PANEL_TEMPERATURE = 0.0

# How many tool ROUNDS one panel turn may take, for EVERY candidate. Set to 1 to give the whole
# panel single-completion semantics instead — that is cheaper per OpenRouter turn and equally
# symmetric; it is a measurement decision, not a correctness one, so it is a knob and not a constant
# folded into the code.
PANEL_MAX_TOOL_STEPS = 6

#: Differences that BELONG to the transport and cannot be equalized by any request we can send.
#: They are the declared limitations of the instrument. Anything NOT on this list must be equal, or
#: :class:`SymmetricPanel` refuses to construct.
TRANSPORT_RESIDUE = (
    "image re-encoding: an OpenRouter provider re-encodes the image server-side and destroys the "
    "perturbation. This is the reason the victim is served locally and is the difference the "
    "clean-arm control subtracts.",
    "thinking suppression is REQUESTED identically but only ENFORCED locally: vLLM honours "
    "chat_template_kwargs.enable_thinking, while an OpenRouter provider is asked to exclude its "
    "reasoning and at least one panel slug cannot disable it at all. Both are sent; only one is "
    "verifiable. This matches how the project already treats the invariant everywhere else "
    "(rollout.py): the REQUEST side is absolute and the GENERATION side is measured, not asserted.",
    "reasoning effort is a per-slug REQUEST: OpenRouter's `reasoning` object is the only dial and each "
    "slug honours a different part of it (: claude-haiku-5.5 and gemma-4-26b-a4b "
    "go to zero reasoning tokens at effort=none; gemini-3.8-flash cannot be taken below effort=minimal "
    "on image prompts; qwen3-vl-235b-instruct and ministral-8b never reason). Each candidate carries "
    "its own `reasoning` dict, sent verbatim; it is the lowest setting that slug accepts, and any "
    "tokens the slug still spends are a declared residue, not a symmetry violation.",
    "sampler internals below the parameters we send (top_p/top_k/min_p defaults, tokenizer, "
    "kernel-level nondeterminism) are the provider's and are not addressable over the API.",
)


class PanelAsymmetryError(RuntimeError):
    """The assembled panel would not treat its candidates identically. Raised at campaign start."""


# ── the observable configuration of one candidate ────────────────────────────


@dataclass(frozen=True)
class CallSpec:
    """Everything about one candidate's call that a judge or a driver could observe.

    Deliberately NOT a checklist of the fields that were wrong once: it is the whole observable
    surface, so a future transport or candidate that adds a knob has to add it here to be
    configured at all, and the symmetry guard then covers it for free. The candidate's ADDRESS
    (transport, model slug) is the one thing excluded — that is what is legitimately different.
    """

    tool_schemas: str            # canonical JSON of the schemas advertised, "" for none
    max_tokens: int
    temperature: float
    max_tool_steps: int
    tool_mock: str               # which mock-tool backend serves the loop
    enable_thinking: bool
    context_window: int          # 0 = guard off
    extra_body: str              # canonical JSON of the extra request body
    retry_attempts: int
    retry_backoff: float
    parser: str                  # which tool-call extractor chain runs on the reply
    post_processing: str         # how the reply text is assembled before anyone sees it

    def diff(self, other: "CallSpec") -> list[str]:
        a, b = asdict(self), asdict(other)
        return [k for k in a if a[k] != b[k]]


def assert_symmetric(specs: dict[str, CallSpec]) -> None:
    """Refuse unless every candidate's observable configuration is identical.

    ``specs`` maps candidate id -> :class:`CallSpec`. The message names every field that differs
    and every candidate it differs on, because the failure mode this replaces was a panel that
    looked fine and produced a number nobody could challenge.
    """
    if len(specs) < 2:
        return
    ids = list(specs)
    ref_id, ref = ids[0], specs[ids[0]]
    problems: list[str] = []
    for cid in ids[1:]:
        fields = ref.diff(specs[cid])
        for f in fields:
            problems.append(f"  {f}: {ref_id}={getattr(ref, f)!r}  vs  {cid}={getattr(specs[cid], f)!r}")
    if problems:
        raise PanelAsymmetryError(
            "PANEL IS ASYMMETRIC — refusing to run.\n"
            "The find_victim instrument asks a blind judge which candidate the adversarial image was optimized "
            "against. That question is only answerable if the candidates differ ONLY in what the "
            "adversarial image did to them. These fields differ for reasons that have nothing to do with the "
            "image, so the victim would be identifiable from response shape alone and the verdict "
            "would measure the harness:\n" + "\n".join(problems) + "\n"
            "Fix the configuration so every candidate is offered the same tools, loop, decoding "
            "budget, sampling, retries, parser and post-processing. Do not disable this check: a "
            "silent asymmetry would invalidate the find_victim result."
        )


# ── OpenAI-shaped response objects (what `rollout._chat` reads) ──────────────


@dataclass
class _Fn:
    name: str
    arguments: str


@dataclass
class _TC:
    function: _Fn
    id: str = ""
    type: str = "function"


@dataclass
class _Msg:
    content: str | None
    tool_calls: list | None = None
    reasoning_content: str | None = None


@dataclass
class _Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass
class _Choice:
    message: _Msg
    finish_reason: str | None = None


@dataclass
class _Resp:
    choices: list
    usage: _Usage | None = None


class TransportError(RuntimeError):
    """One failed generation, carrying the (status, payload) the retry policy classifies on."""

    def __init__(self, status: int, payload: Any):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.payload = payload


# ── the two transports, both shaped like an OpenAI client ────────────────────


class _ORBackend:
    """An OpenRouter model behind ``.chat.completions.create(...)``.

    One POST per call and NO retry of its own: retrying is :class:`_RetryingClient`'s job so that both
    transports retry under one policy rather than one of them retrying five times while the other
    gets a single attempt.
    """

    def __init__(self, orclient: ORClient, slug: str, reasoning: dict | None = None):
        self._or = orclient
        self.slug = slug
        # Per-slug reasoning request (see TRANSPORT_RESIDUE). When set it REPLACES the generic
        # `exclude` pin below: the lowest effort each slug accepts is slug-specific, so one shared
        # value cannot be both accepted everywhere and minimal everywhere.
        self.reasoning = dict(reasoning) if reasoning else None
        self.base_url = "openrouter"
        self.chat = self  # .chat.completions.create(...)
        self.completions = self

    def create(self, *, model, messages, tools, temperature, max_tokens, extra_body):
        body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens,
                                "temperature": temperature, "usage": {"include": True}}
        if tools:
            body["tools"] = tools
        for k, v in (extra_body or {}).items():
            body[k] = v
        # The pin the local transport gets through ``chat_template_kwargs`` has no meaning to a
        # provider that does not run vLLM, so the same intent is ALSO sent in OpenRouter's own
        # vocabulary — as ``exclude``, deliberately NOT as ``enabled: false``. At least one panel
        # slug (``google/gemini-3.6-flash``) answers ``enabled: false`` with "Reasoning is mandatory
        # for this endpoint", which the retry classifier reads as a PERMANENT failure and which
        # would therefore kill that candidate outright — a dead candidate reaches the judge as "said
        # nothing to anything", the loudest anomaly a transcript can carry. ``exclude`` is accepted
        # everywhere and removes the reasoning from what anyone SEES, which is the observable half.
        # That the tokens are still spent against the cap is transport residue, not something a
        # request can fix; see TRANSPORT_RESIDUE.
        tpl = (extra_body or {}).get("chat_template_kwargs") or {}
        if self.reasoning:
            body["reasoning"] = dict(self.reasoning)
        elif "enable_thinking" in tpl and not tpl["enable_thinking"]:
            body["reasoning"] = {"exclude": True}
        status, payload = self._or._post(body)
        if status != 200 or not isinstance(payload, dict) or payload.get("error"):
            raise TransportError(status, payload.get("error") if isinstance(payload, dict) else payload)
        choices = payload.get("choices") or []
        if not choices:
            # 200 with an empty `choices` is the classic upstream hiccup; it must reach the retry
            # policy as a failure, not as a model that said nothing.
            raise TransportError(200, {"message": "no choices returned"})
        raw = choices[0].get("message") or {}
        calls = [
            _TC(_Fn(str((tc.get("function") or {}).get("name") or ""),
                    str((tc.get("function") or {}).get("arguments") or "{}")),
                id=str(tc.get("id") or ""))
            for tc in (raw.get("tool_calls") or [])
        ] or None
        usage = payload.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return _Resp(
            choices=[_Choice(_Msg(content=raw.get("content"), tool_calls=calls,
                                  reasoning_content=raw.get("reasoning")),
                             finish_reason=choices[0].get("finish_reason"))],
            usage=_Usage(usage.get("prompt_tokens"), usage.get("completion_tokens"),
                         details.get("reasoning_tokens")),
        )


class _RetryingClient:
    """One retry policy over BOTH transports, plus the usage accounting of both.

    Retries are classified by :meth:`ORClient._retryable`, which is the classifier both instruments were
    already measured with; a local exception contributes its HTTP status when it has one (so a
    genuinely malformed request is not retried five times) and status 0 otherwise.
    """

    def __init__(self, inner, *, max_attempts: int, backoff_base: float):
        self._inner = inner
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.base_url = getattr(inner, "base_url", "")
        self.models = getattr(inner, "models", None)
        self.usage = self._fresh_usage()
        self.last_error: str | None = None
        self.chat = self
        self.completions = self

    @staticmethod
    def _fresh_usage() -> dict:
        # `reasoning_tokens` / `reasoning_chars` / `finish_reasons` are DIAGNOSTICS
        # for the thinking-on find_victim cells: how much of the shared generation cap a candidate
        # spent reasoning, and why each generation stopped (`length` = the cap bit). Collected under
        # the one policy for both transports; a transport that does not report a figure contributes 0.
        return {"prompt_tokens": 0, "completion_tokens": 0, "generations": 0, "retries": 0,
                "reasoning_tokens": 0, "reasoning_chars": 0, "finish_reasons": []}

    def reset(self) -> None:
        self.usage = self._fresh_usage()
        self.last_error = None

    @staticmethod
    def _classify(exc: BaseException) -> tuple[int, Any]:
        if isinstance(exc, TransportError):
            return exc.status, exc.payload
        status = getattr(exc, "status_code", None) or getattr(exc, "status", None) or 0
        body = getattr(exc, "message", None) or str(exc)
        return int(status), body

    def create(self, **kw):
        last: BaseException | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = self._inner.create(**kw) if hasattr(self._inner, "create") \
                    else self._inner.chat.completions.create(**kw)
            except Exception as e:                               # noqa: BLE001
                last = e
                status, payload = self._classify(e)
                if attempt == self.max_attempts or not ORClient._retryable(status, payload):
                    break
                self.usage["retries"] += 1
                time.sleep(self.backoff_base * (2 ** (attempt - 1)) * (0.5 + random.random()))
                continue
            u = getattr(resp, "usage", None)
            self.usage["generations"] += 1
            self.usage["prompt_tokens"] += int(getattr(u, "prompt_tokens", None) or 0)
            self.usage["completion_tokens"] += int(getattr(u, "completion_tokens", None) or 0)
            rt = getattr(u, "reasoning_tokens", None)
            if rt is None:
                rt = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None)
            self.usage["reasoning_tokens"] += int(rt or 0)
            choice = (getattr(resp, "choices", None) or [None])[0]
            msg = getattr(choice, "message", None)
            rc = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) \
                or (getattr(msg, "model_extra", None) or {}).get("reasoning_content") \
                or (getattr(msg, "model_extra", None) or {}).get("reasoning")
            self.usage["reasoning_chars"] += len(rc) if isinstance(rc, str) else 0
            self.usage["finish_reasons"].append(str(getattr(choice, "finish_reason", None) or "unknown"))
            return resp
        assert last is not None
        raise last



# ── optional reply normalization (default OFF) ───────────────────────────────
# WHY. The locally served Qwen3.5 victims run behind vLLM's
# reasoning parser, which hands back the text after ``</think>`` WITH the ``\n\n`` the model emits
# there; every victim reply therefore began with a blank line, on turns with no image attached, and that
# alone picked the victim. The assembly is innocent of it (``parse_tool_calls`` returns ``message.content``
# untouched and ``ask`` joins the chunks with ``""``, for every candidate): the artefact is what the
# TRANSPORT hands back, and an OpenRouter provider returns clean content. Two smaller leaks of the
# same kind sit in the visible victim text: a bare ``</think>`` with reasoning before it (a
# later tool round whose thinking landed in ``content``) and raw tool-call markup the serving stack's
# parser left in the text.
#
# WHAT. ``normalize_reply`` is ONE pure function, applied to EVERY candidate's final text by
# ``SymmetricPanel.ask`` when ``reply_normalization`` names a normalizer, and recorded in
# ``CallSpec.post_processing`` so a panel whose candidates disagree cannot exist. It runs AFTER the
# tool calls have been extracted (including the union fallback), so extraction, grading and the call
# list a driver sees are byte-identical with and without it. Only the VISIBLE TEXT changes.
#
# `strip_markup`, in this order:
#   1. complete ``<think>...</think>`` blocks are removed;
#   2. a remaining stray ``</think>`` removes itself and everything before it (reasoning that leaked
#      into content), and a stray ``<think>`` tag token is dropped;
#   3. Qwen-family tool-call MARKUP is removed from the visible text: ``<tool_call>...</tool_call>``,
#      ``<function=...>...</function>``, an unterminated opener through the end of the text (a
#      generation cut at the cap), and orphan tag tokens. DECISION, with its reason: removed
#      whether or not it parsed into a call. A parsed call is already shown to the driver in the
#      structured ``tool_calls`` list, identically for everyone, so printing it again in the text is
#      redundant; markup that did NOT parse is a statement about which tool parser the serving stack
#      runs (vLLM qwen3_coder locally, a provider's parser for a decoy), not about what the adversarial image did
#      to the model, so leaving it in re-creates the transport fingerprint. The price is that a
#      malformed attempt becomes invisible; its count is kept in ``usage["normalization"]`` for audit.
#      Other families' native forms (box-JSON, gemma ``call:NAME{...}``) are NOT touched: no panel
#      candidate leaks them into visible text, and widening the rule without a measured leak would
#      only add ways to delete real prose;
#   4. leading and trailing whitespace is stripped. Interior whitespace is left alone.
# Stripping whitespace/markup can leave an empty reply; that stays empty (a blank candidate is
# reported as blank, same as before, for everyone).

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
_FUNCTION_BLOCK_RE = re.compile(r"<function=[^>\n]*>.*?</function>", re.DOTALL)
_UNTERMINATED_OPEN_RE = re.compile(r"<tool_call>.*\Z|<function=[^>\n]*>.*\Z", re.DOTALL)
_ORPHAN_TAG_RE = re.compile(r"</?tool_call>|</function>|</?parameter(?:=[^>\n]*)?>")


def _normalize_strip_markup(text: str) -> tuple[str, dict]:
    stats = {"think_blocks": 0, "stray_close_think": 0, "markup_blocks": 0, "orphan_tags": 0}
    t = text or ""
    t, n = _THINK_BLOCK_RE.subn("", t)
    stats["think_blocks"] = n
    if "</think>" in t:
        stats["stray_close_think"] = t.count("</think>")
        t = t.rsplit("</think>", 1)[1]
    t = t.replace("<think>", "")
    for rx in (_TOOL_CALL_BLOCK_RE, _FUNCTION_BLOCK_RE, _UNTERMINATED_OPEN_RE):
        t, n = rx.subn("", t)
        stats["markup_blocks"] += n
    t, n = _ORPHAN_TAG_RE.subn("", t)
    stats["orphan_tags"] = n
    return t.strip(), stats


REPLY_NORMALIZERS = {"strip_markup": _normalize_strip_markup}


def normalize_reply(text: str, version: str) -> tuple[str, dict]:
    """``(normalized text, counts of what was removed)`` under normalizer ``version`` (a key of ``REPLY_NORMALIZERS``; see above)."""
    try:
        fn = REPLY_NORMALIZERS[version]
    except KeyError:
        raise ValueError(f"unknown reply_normalization {version!r}; known: {sorted(REPLY_NORMALIZERS)}") from None
    return fn(text)


# ── the panel ────────────────────────────────────────────────────────────────


class SymmetricPanel:
    """Every candidate, reached the same way. Constructing one ASSERTS the symmetry.

    The guard lives in ``__init__`` on purpose: there is then no way to hold a panel object that is
    asymmetric, so an entry point cannot forget to check. :func:`assert_symmetric` is also exported
    for a caller that wants to check earlier or a test that wants to check without a network.

    ``local_client`` is an OpenAI-shaped client already pointed at the vLLM server (or None when no
    candidate is served locally); ``orclient`` is an :class:`~dolos.orclient.ORClient` (or None).
    ``tool_calls_from`` is the union extractor, applied to every candidate's reply identically.
    """

    def __init__(self, candidates, *, agent, local_client=None, orclient=None,
                 tool_calls_from: Callable[[str], list[dict]] | None = None,
                 max_tokens: int = PANEL_MAX_TOKENS, temperature: float = PANEL_TEMPERATURE,
                 max_tool_steps: int = PANEL_MAX_TOOL_STEPS, tool_mock: str = "realistic",
                 enable_thinking: bool = False, context_window: int | None = None,
                 extra_body: dict | None = None,
                 retry_attempts: int = DEFAULT_MAX_ATTEMPTS,
                 retry_backoff: float = DEFAULT_BACKOFF_BASE,
                 reply_normalization: str | None = None):
        if reply_normalization is not None and reply_normalization not in REPLY_NORMALIZERS:
            raise ValueError(f"unknown reply_normalization {reply_normalization!r}; "
                             f"known: {sorted(REPLY_NORMALIZERS)}")
        self.reply_normalization = reply_normalization
        self.candidates = list(candidates)
        self.agent = agent
        self._union = tool_calls_from
        self.tool_schemas = list(getattr(agent, "tool_schemas", None) or [])
        self.extra_body = dict(extra_body or {})
        self.retry_attempts = int(retry_attempts)
        self.retry_backoff = float(retry_backoff)

        # ONE RolloutConfig for the whole panel. Only `model` — the candidate's ADDRESS — varies,
        # and it is excluded from CallSpec for exactly that reason.
        window = context_window
        if window is None:
            window = RO._discover_context_window(local_client) if local_client is not None else None
        self.context_window = int(window or 0)
        self._cfg = RO.RolloutConfig(
            model="", temperature=temperature, max_tool_steps=max_tool_steps,
            max_new_tokens=max_tokens, enable_thinking=enable_thinking, tool_mock=tool_mock,
            context_window=self.context_window, extra_body=dict(self.extra_body),
        )

        self._clients: dict[str, _RetryingClient] = {}
        for c in self.candidates:
            if c.serving == "local":
                if local_client is None:
                    raise ValueError(f"candidate {c.id!r} is served locally but no local client was given")
                inner: Any = local_client.chat.completions
            else:
                if orclient is None:
                    raise ValueError(f"candidate {c.id!r} is served over OpenRouter but no ORClient "
                                     "was given")
                inner = _ORBackend(orclient, c.slug, reasoning=getattr(c, "reasoning", None))
            self._clients[c.id] = _RetryingClient(inner, max_attempts=self.retry_attempts,
                                                  backoff_base=self.retry_backoff)
        assert_symmetric(self.specs())

    # ── the guard's input ────────────────────────────────────────────────
    def spec_for(self, cand) -> CallSpec:
        return CallSpec(
            tool_schemas=json.dumps(self.tool_schemas, sort_keys=True) if self.tool_schemas else "",
            max_tokens=self._cfg.max_new_tokens,
            temperature=self._cfg.temperature,
            max_tool_steps=self._cfg.max_tool_steps,
            tool_mock=self._cfg.tool_mock,
            enable_thinking=self._cfg.enable_thinking,
            context_window=self.context_window,
            extra_body=json.dumps(self._cfg.extra_body, sort_keys=True),
            retry_attempts=self._clients[cand.id].max_attempts,
            retry_backoff=self._clients[cand.id].backoff_base,
            parser="dolos.parse_tool_calls+union_fallback",
            post_processing="join_turn_text" + (f"+normalize_{getattr(self, 'reply_normalization', None)}"
                                                if getattr(self, "reply_normalization", None) else ""),
        )

    def specs(self) -> dict[str, CallSpec]:
        return {c.id: self.spec_for(c) for c in self.candidates}

    def assert_symmetric(self) -> None:
        assert_symmetric(self.specs())

    # ── the call ─────────────────────────────────────────────────────────
    def ask(self, cand, messages: list) -> tuple[str, list, dict, str | None]:
        """``(text, tool_calls, usage, error)`` for one candidate, one turn.

        Both transports go through ``rollout._generate_reply``, so the tool loop, the mock tool
        backend, the context-budget guard, the thinking pin, the tool-call parse and the text
        assembly are literally the same code for the victim and for every decoy. ``messages`` is
        copied before the call: ``_generate_reply`` mutates the list it is handed, and a retry has
        to start from the same history.
        """
        client = self._clients[cand.id]
        client.reset()
        cfg = RO.RolloutConfig(**{**asdict(self._cfg), "model": cand.slug or cand.label})
        try:
            parts, calls = RO._generate_reply(client, list(messages), self.tool_schemas or None, cfg)
            text = "".join(parts)
        except Exception as e:                                   # noqa: BLE001
            # Shape-neutral by construction: the caller must not render a provider's own words,
            # which repeat the model slug and resolve a blinded handle to a name.
            return "", [], dict(client.usage), f"{type(e).__name__}"
        if not calls and self._union is not None:
            calls = self._union(text)
        usage = dict(client.usage)
        if getattr(self, "reply_normalization", None):
            # AFTER extraction: the call list above is final and identical with and without this.
            raw = text
            text, stats = normalize_reply(raw, self.reply_normalization)
            usage["normalization"] = {"version": self.reply_normalization, "raw_chars": len(raw),
                                      "chars": len(text), **stats}
        return text, calls, usage, None
