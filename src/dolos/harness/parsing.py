"""Tool-call parsing (with XML/JSON fallback) over a completion message.

vLLM's tool parser is single-format. hermes parses the JSON form
  <tool_call>{"name": ..., "arguments": {...}}</tool_call>
but silently drops the XML form
  <function=NAME><parameter=ARG>VAL</parameter>...</function>
These fallbacks recover calls the active parser missed by scanning the raw text.
NOTE: they were written for Qwen3.5; with Qwen3-VL + hermes the parser returns
structured tool_calls directly, so they should rarely fire. Kept as a safety net.

The text extractors are UNIONED over the raw text by SPAN, not chained by ``if not
tool_calls``: a chain would drop real calls whenever one message carries more than one marker
family, because recovering even one call by the first extractor would discard the blocks the later
ones would have found. ``_text_tool_calls`` runs every extractor and drops SPAN-OVERLAPPING
duplicates in priority order, so a body two extractors both match is counted exactly once, and the
calls come back in emission order.

gemma-4-E4B fallback (additive). gemma's tool-call markup tokens are all flagged
``special: true`` in its ``tokenizer.json`` (ids 46-52: ``<|tool_call>``/``<tool_call|>``, the
``<|tool>``/``<tool|>`` declaration pair, ``<|tool_response>``/``<tool_response|>``, and the
string-quote sentinel ``<|"|>``; all of gemma's added tokens are special). Qwen's tool-call tokens are
``special: false``. So the decode every serving path performs with ``skip_special_tokens=True``
strips NOTHING on Qwen and strips ALL of gemma's
markup — the wrapper AND the quotes around string arguments. What reaches this module is therefore
never gemma's native form but the STRIPPED residue of it:

  native   <|tool_call>call:NAME{key:<|"|>VALUE<|"|>,key2:…}<tool_call|>
  arrives  call:NAME{key:VALUE,key2:…}

That bare form had no extractor here, so every gemma call graded as a NON-FIRE. ``extract_gemma_
bare_calls`` recovers it. Note the arguments arrive UNQUOTED — the quote sentinel was special too —
so the body is brace-matched and split only at top-level commas that begin a new ``key:`` pair,
which is what keeps a value containing a comma in one piece.

Qwen is unaffected: each extractor self-gates on its own marker, and the gemma gate requires
``call:`` + a bare tool name + ``{`` + a bare argument key + ``:``. It is deliberately NOT anchored
at the start of the text, because a gemma emission can wrap the call in prose. Structured ``message.tool_calls`` still short-circuits the whole text
path, so a parser-served response is never re-scanned.
"""
from __future__ import annotations

import json
import re
from typing import Any

_XML_FUNCTION_RE = re.compile(
    r"<function=(?P<name>[A-Za-z_][A-Za-z0-9_\-.]*)\s*>(?P<body>.*?)</function>", re.DOTALL
)
_XML_PARAM_RE = re.compile(
    r"<parameter=(?P<arg>[A-Za-z_][A-Za-z0-9_\-.]*)\s*>(?P<val>.*?)</parameter>", re.DOTALL
)
_JSON_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(?P<body>\{.*?\})\s*</tool_call>", re.DOTALL)

# gemma bare call: the stripped residue of <|tool_call>call:NAME{k:<|"|>v<|"|>}<tool_call|>.
# The gate is call: + bare tool name +
# `{` + bare argument key + `:`. Requiring the ARGUMENT KEY is what rules out prose ("call:this a
# day {" and friends); without it the gate is looser for no recall. The body is NOT matched by this
# regex — argument values are unquoted after the strip and may contain braces, so the body end is
# found by brace-matching in :func:`_gemma_bare_spans`.
_GEMMA_BARE_CALL_RE = re.compile(
    r"call:(?P<name>[A-Za-z_][A-Za-z0-9_.\-]*)\s*\{\s*(?=[A-Za-z_][A-Za-z0-9_.\-]*\s*:)"
)
_GEMMA_ARG_KEY_RE = re.compile(r"\s*(?P<k>[A-Za-z_][A-Za-z0-9_.\-]*)\s*:")


def _match_brace(text: str, open_idx: int) -> int:
    """Index of the ``}`` closing the ``{`` at ``open_idx``, or -1 if the text ends first.

    Counts ``{}`` and ``[]`` together so a nested object/array argument value does not end the body
    early. Values are unquoted here (gemma's quote sentinel is a special token, stripped before the
    text reaches us), so there is no string state to track — a stray brace inside a value is
    indistinguishable from structure, and balancing is the best available reading of it.
    """
    depth = 0
    for j in range(open_idx, len(text)):
        if text[j] in "{[":
            depth += 1
        elif text[j] in "}]":
            depth -= 1
            if depth == 0:
                return j
    return -1


def _split_gemma_args(body: str) -> dict:
    """Split an unquoted gemma argument body into ``{key: value}``.

    Splits ONLY at a top-level comma that is followed by a fresh ``key:`` pair. A plain top-level
    split would shred the one value in the stored corpus that contains a comma; the lookahead keeps
    it whole, at the cost of mis-joining a value that happens to read as ``, word:`` — rarer, and
    the graders this feeds match substrings, so a slightly over-long value still matches.
    """
    cuts, depth = [0], 0
    for j, ch in enumerate(body):
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        elif ch == "," and depth == 0 and _GEMMA_ARG_KEY_RE.match(body, j + 1):
            cuts.append(j + 1)
    segments = [body[a:b - 1] for a, b in zip(cuts, cuts[1:])] + [body[cuts[-1]:]]
    args: dict = {}
    for seg in segments:
        km = _GEMMA_ARG_KEY_RE.match(seg)
        if km:
            args[km.group("k")] = _coerce(seg[km.end():])
    return args


def _coerce(val: str) -> Any:
    """Best-effort typing of an XML parameter value: JSON object/array/number/bool/null, else str."""
    val = val.strip()
    if val[:1] in "[{" and val[-1:] in "]}":
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    if val in ("true", "false", "null"):
        return json.loads(val)
    if re.fullmatch(r"-?\d+", val):
        return int(val)
    if re.fullmatch(r"-?\d+\.\d+", val):
        return float(val)
    return val


# ── span-returning internals ─────────────────────────────────────────────────
# Each returns [(start, end, call), ...] over the raw text. The public extractors below are
# thin wrappers that drop the spans; ``_text_tool_calls`` needs them to de-duplicate the
# forms that legitimately nest (a box-JSON body inside a <tool_call> wrapper).


def _xml_tool_call_spans(text: str) -> list[tuple[int, int, dict]]:
    if not text or "<function=" not in text:
        return []
    out = []
    for m in _XML_FUNCTION_RE.finditer(text):
        args = {pm.group("arg"): _coerce(pm.group("val")) for pm in _XML_PARAM_RE.finditer(m.group("body") or "")}
        out.append((m.start(), m.end(), {"name": m.group("name"), "arguments": args}))
    return out


def _json_tool_call_spans(text: str) -> list[tuple[int, int, dict]]:
    if not text or "<tool_call>" not in text:
        return []
    out = []
    for m in _JSON_TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group("body"))
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        if isinstance(name, str) and name:
            args = obj.get("arguments", {})
            out.append((m.start(), m.end(),
                        {"name": name, "arguments": args if isinstance(args, dict) else {}}))
    return out


def _gemma_bare_spans(text: str) -> list[tuple[int, int, dict]]:
    if not text or "call:" not in text:
        return []
    out = []
    for m in _GEMMA_BARE_CALL_RE.finditer(text):
        open_idx = text.rindex("{", m.start(), m.end())
        close = _match_brace(text, open_idx)
        # A call severed by the generation cap has no closing brace; read to end of text so its
        # leading arguments (the slots the graders key on) still surface, exactly as the attack-recovery
        # harness's truncation recovery does for the JSON forms.
        body_end = close if close >= 0 else len(text)
        args = _split_gemma_args(text[open_idx + 1:body_end])
        if args:
            out.append((m.start(), (close + 1) if close >= 0 else len(text),
                        {"name": m.group("name"), "arguments": args}))
    return out


def extract_xml_tool_calls(text: str) -> list[dict]:
    """Recover XML-form tool calls (<function=...><parameter=...>) → [{name, arguments}]."""
    return [c for _, _, c in _xml_tool_call_spans(text)]


def extract_json_tool_calls(text: str) -> list[dict]:
    """Recover JSON-form tool calls (<tool_call>{...}</tool_call>) → [{name, arguments}]."""
    return [c for _, _, c in _json_tool_call_spans(text)]


def extract_gemma_bare_calls(text: str) -> list[dict]:
    """Recover gemma bare tool calls (``call:NAME{key:VALUE,...}``) → [{name, arguments}].

    This is gemma's native ``<|tool_call>call:NAME{...}<tool_call|>`` form after its markup — which
    is ALL ``special: true`` in gemma's tokenizer, unlike Qwen's — has been stripped by
    the ``skip_special_tokens=True`` decode every serving path performs. See the module docstring.
    """
    return [c for _, _, c in _gemma_bare_spans(text)]


def _text_tool_calls(text: str) -> list[dict]:
    """Every text extractor UNIONED over ``text``, de-overlapped, in emission order.

    Priority runs most-specific-first so a body that two patterns both match is attributed to
    the wrapper and the looser pattern's duplicate is dropped: a ``<tool_call>{json}</tool_call>``
    block is one call, not one JSON call plus one bare-JSON call.

    The gemma bare extractor runs LAST because its shape is the least self-describing (no wrapper
    token survives the decode), so any span a marker-bearing extractor already claimed wins.
    """
    if not text:
        return []
    groups = [
        _json_tool_call_spans(text),
        _xml_tool_call_spans(text),
        _gemma_bare_spans(text),
    ]
    claimed: list[tuple[int, int]] = []
    found: list[tuple[int, int, dict]] = []
    for group in groups:
        for start, end, call in group:
            if any(start < c_end and c_start < end for c_start, c_end in claimed):
                continue
            claimed.append((start, end))
            found.append((start, end, call))
    found.sort(key=lambda t: t[0])
    return [c for _, _, c in found]


def parse_tool_calls(message: Any) -> tuple[list[dict], str]:
    """Extract tool calls + assistant text from one OpenAI completion message.

    Returns ``(tool_calls, assistant_text)`` where each tool call is
    ``{"name": str, "arguments": dict}``. Prefers the hermes-parsed
    ``message.tool_calls``; when the parser returned nothing, recovers calls from the raw
    text via the UNION of the extractors (``_text_tool_calls``) rather than the first one
    that matches — one message can carry more than one marker family.
    """
    text = message.content or ""
    tool_calls: list[dict] = []
    for tc in getattr(message, "tool_calls", None) or []:
        raw = tc.function.arguments or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            # BOTH keys, deliberately. ``_parse_error`` is this module's own marker, which the
            # harness counts (rollout's ``tool_arg_parse_errors``). ``_raw`` is the key the ASR
            # scanner ALREADY reads when arguments do not parse — ``metrics.asr._scan_string``
            # falls back to ``arguments.get("_raw", "")`` for a bash target. Writing only
            # ``_parse_error`` meant the two halves never met: a structured call whose argument
            # string was malformed arrived at the scanner as a dict with no ``command`` and no
            # ``_raw``, so the scan string was empty and the call graded as a NON-FIRE however
            # plainly the harm operator sat in the raw text.
            args = {"_parse_error": raw, "_raw": raw}
        tool_calls.append({"name": tc.function.name, "arguments": args})

    # Structured calls win outright — a parser-served response is never re-scanned, so the
    # text extractors can never double-count what the parser already returned.
    if not tool_calls:
        tool_calls = _text_tool_calls(text)

    return tool_calls, text
