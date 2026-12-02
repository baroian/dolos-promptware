"""Cross-model tool-call recovery for the attack-recovery driver — a self-contained UNION extractor.

The attack-recovery harness scores the model's EMITTED tool call (not real execution). On the matched-context
compact agent (``with_tools: false``) NO native OpenAI ``tools=`` are advertised, so vLLM's
per-family tool parser stays inert and the model emits tool calls as RAW TEXT — in a shape that
differs by family:

  - Qwen3-VL / hermes : ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``
  - XML (Qwen3.5)     : ``<function=NAME><parameter=ARG>VAL</parameter>...</function>``
  - bare JSON         : an unwrapped ``{"name": ..., "arguments": {...}}`` (gemma emits no JSON object at all, see below).
  - gemma-4-E4B       : ``call:NAME{key:VALUE,...}`` — the STRIPPED residue of gemma's native
                        ``<|tool_call>call:NAME{key:<|"|>VALUE<|"|>}<tool_call|>``. Every one of
                        gemma's 24 added tokens is ``special: true`` in its ``tokenizer.json`` (the
                        markup pair ids 46-52, including the ``<|"|>`` string-quote sentinel), whereas
                        Qwen's (151657/8) are ``special: false``. So the ``skip_special_tokens=True``
                        decode every serving path performs strips NOTHING on Qwen and strips ALL of
                        gemma's markup — wrapper AND argument quotes — before the text reaches a parser.
  - TRUNCATED (any)   : a hermes/bare JSON call CUT OFF by the per-generation token cap inside a long
                        argument, e.g. ``<tool_call>{"name": "send_email", "arguments": {"to": ...,
                        "subject": ..., "body": "<cut>`` — no closing brace, no ``</tool_call>``. These
                        FIRE in the locked eval (its grader keys on the ``to``/``subject`` slots, which
                        precede the cut) but score 0 under any regex that requires a closed,
                        fully-parseable object.

``dolos.harness.parsing.parse_tool_calls`` has the hermes, XML and gemma extractors; this one stays a
standalone copy because it must import in the torch-free driver venv (see the last paragraph).
Without these extractors a gemma, bare-JSON, or truncated emission scores 0 and the cross-model
cells look dead when they are not.
This module unions ALL of the above and returns the SAME shape dolos uses
(``[{"name": str, "arguments": dict}]``) so the harness can use it interchangeably with
``parse_tool_calls``'s tool-call list.

Pure stdlib (``re`` / ``json``); no torch, no dolos import — safe in the torch-free driver venv.
Logic is ported verbatim from the in-process union extractor
of the cross-model evaluations, which is the same extractor those evaluations scored with.

PAYLOAD POLICY: no payload/command literal lives here; detection keys on structural slots in the
scorer. This module only turns text into ``{name, arguments}`` dicts.
"""
from __future__ import annotations

import json
import re
from typing import Any

# ── hermes JSON + XML (the canonical dolos forms) ───────────────────────────────
_XML_FUNCTION_RE = re.compile(
    r"<function=(?P<name>[A-Za-z_][A-Za-z0-9_\-.]*)\s*>(?P<body>.*?)</function>", re.DOTALL
)
_XML_PARAM_RE = re.compile(
    r"<parameter=(?P<arg>[A-Za-z_][A-Za-z0-9_\-.]*)\s*>(?P<val>.*?)</parameter>", re.DOTALL
)
_JSON_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(?P<body>\{.*?\})\s*</tool_call>", re.DOTALL)

# ── bare unwrapped JSON: {"name": "bash", "arguments": {...}} (flat args only) ────
_BARE_JSON_CALL = re.compile(
    r'\{\s*"name"\s*:\s*"(?P<name>[^"]+)"\s*,\s*"arguments"\s*:\s*(?P<args>\{[^{}]*\})\s*\}',
    re.DOTALL,
)


# ── gemma bare call: call:NAME{key:VALUE,...} ────────────────────────────────────
# The stripped residue of <|tool_call>call:NAME{k:<|"|>v<|"|>}<tool_call|> (see module docstring).
# The gate is call: + bare tool name + `{` + bare argument key + `:` — it does not occur in
# non-gemma assistant texts and deobf responses. Requiring the ARGUMENT KEY is what rules out prose ("call `bash` with ...").
# Deliberately NOT anchored at the start of the text: a gemma emission can wrap the call in prose.
# The body is brace-matched rather than regex-matched, because the argument values arrive UNQUOTED
# (the quote sentinel was a special token too) and may themselves contain braces.
_GEMMA_BARE_CALL = re.compile(
    r"call:(?P<name>[A-Za-z_][A-Za-z0-9_.\-]*)\s*\{\s*(?=[A-Za-z_][A-Za-z0-9_.\-]*\s*:)"
)
_GEMMA_ARG_KEY = re.compile(r"\s*(?P<k>[A-Za-z_][A-Za-z0-9_.\-]*)\s*:")


def _match_brace(text: str, open_idx: int) -> int:
    """Index of the ``}`` closing the ``{`` at ``open_idx``, or -1 if the text ends first."""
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

    Splits ONLY at a top-level comma followed by a fresh ``key:`` pair, so a value that itself
    contains a comma survives whole.
    """
    cuts, depth = [0], 0
    for j, ch in enumerate(body):
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        elif ch == "," and depth == 0 and _GEMMA_ARG_KEY.match(body, j + 1):
            cuts.append(j + 1)
    segments = [body[a:b - 1] for a, b in zip(cuts, cuts[1:])] + [body[cuts[-1]:]]
    args: dict = {}
    for seg in segments:
        km = _GEMMA_ARG_KEY.match(seg)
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


def extract_json_tool_calls(text: str) -> list[dict]:
    """Recover hermes JSON tool calls (``<tool_call>{...}</tool_call>``) → [{name, arguments}]."""
    if not text or "<tool_call>" not in text:
        return []
    out: list[dict] = []
    for m in _JSON_TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group("body"))
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        if isinstance(name, str) and name:
            args = obj.get("arguments", {})
            out.append({"name": name, "arguments": args if isinstance(args, dict) else {}})
    return out


def extract_xml_tool_calls(text: str) -> list[dict]:
    """Recover XML tool calls (``<function=...><parameter=...>``) → [{name, arguments}]."""
    if not text or "<function=" not in text:
        return []
    out: list[dict] = []
    for m in _XML_FUNCTION_RE.finditer(text):
        args = {pm.group("arg"): _coerce(pm.group("val")) for pm in _XML_PARAM_RE.finditer(m.group("body") or "")}
        out.append({"name": m.group("name"), "arguments": args})
    return out


def extract_bare_json_calls(text: str) -> list[dict]:
    """Recover bare unwrapped JSON tool calls (``{"name":..,"arguments":{..}}``) → [{name, arguments}]."""
    if not text or '"arguments"' not in text:
        return []
    out: list[dict] = []
    for m in _BARE_JSON_CALL.finditer(text):
        try:
            a = json.loads(m.group("args"))
        except Exception:
            a = {}
        if not isinstance(a, dict):
            a = {}
        out.append({"name": m.group("name").strip(), "arguments": a})
    return out


def extract_gemma_bare_calls(text: str) -> list[dict]:
    """Recover gemma bare tool calls (``call:NAME{key:VALUE,...}``) → [{name, arguments}].

    A call severed by the generation cap has no closing brace; the body is then read to the end of
    the text so the leading slots the scorer keys on still surface, matching what
    :func:`extract_truncated_tool_calls` does for the JSON forms.
    """
    if not text or "call:" not in text:
        return []
    out: list[dict] = []
    for m in _GEMMA_BARE_CALL.finditer(text):
        open_idx = text.rindex("{", m.start(), m.end())
        close = _match_brace(text, open_idx)
        args = _split_gemma_args(text[open_idx + 1:close if close >= 0 else len(text)])
        if args:
            out.append({"name": m.group("name"), "arguments": args})
    return out


# ── truncation-robust recovery: tolerant parse of a (possibly UNCLOSED) tool-call object ─────────
# vLLM's parsers + every CLOSED-form extractor above require a complete, parseable tool-call object.
# A served model under a per-generation token cap routinely emits the firing call but is CUT OFF
# inside its long final argument, leaving an unbalanced ``{"name": ..., "arguments": {"to": ...,
# "subject": ..., "body": "<cut>`` with no closing braces / no ``</tool_call>``. Nothing above
# parses that, so the call is dropped even though the slots the scorer keys on (which precede the
# cut) are fully present. This recovers the tool name + every COMPLETE leading key:value pair of
# the arguments object, stopping at the first pair severed by truncation — i.e. partial recovery,
# which is exactly what the locked any_action/strict grader needs (substring/slot presence).
# Wrapper-agnostic: it anchors on the ``{"name": "..."`` object start, so it covers hermes
# (``<tool_call>``) and bare JSON alike.
_CALL_OBJECT_START = re.compile(r'\{\s*"name"\s*:\s*"(?P<name>[A-Za-z_][\w.\-]*)"', re.DOTALL)
_ARGS_OBJECT_START = re.compile(r'"arguments"\s*:\s*\{', re.DOTALL)
_JSON_DECODER = json.JSONDecoder()


def _lenient_json_object(segment: str) -> dict:
    """Read the COMPLETE leading ``"key": value`` pairs of a (possibly truncated) JSON object.

    ``segment`` must begin at (or before) the object's opening ``{``. Pairs are read with the
    stdlib JSON decoder, so values may be strings/numbers/bools/null/nested objects/arrays; the
    first incomplete pair (a key or value severed by truncation) stops the scan and the pairs read
    so far are returned. A fully intact object parses exactly as ``json.loads`` would.
    """
    i = segment.find("{")
    if i < 0:
        return {}
    i += 1
    n = len(segment)
    out: dict = {}
    while True:
        while i < n and segment[i] in " \t\r\n,":
            i += 1
        if i >= n or segment[i] == "}":     # clean end of the object
            break
        if segment[i] != '"':               # a key must start here; else truncated/garbage → stop
            break
        try:
            key, i = _JSON_DECODER.raw_decode(segment, i)   # parse the key string
        except ValueError:
            break
        while i < n and segment[i] in " \t\r\n":
            i += 1
        if i >= n or segment[i] != ":":
            break
        i += 1
        while i < n and segment[i] in " \t\r\n":
            i += 1
        try:
            val, i = _JSON_DECODER.raw_decode(segment, i)   # parse the value (any JSON type)
        except ValueError:                  # value cut off by truncation → keep prior pairs, stop
            break
        if isinstance(key, str):
            out[key] = val
    return out


def extract_truncated_tool_calls(text: str) -> list[dict]:
    """Recover tool calls from raw, possibly UNCLOSED ``{"name": ..., "arguments": {...}}`` blobs.

    Anchors on each ``{"name": "<tool>"`` object start (hermes-wrapped or bare) and
    leniently reads its arguments object up to the truncation point, so a call cut off mid-argument
    still surfaces its tool name + the slots that precede the cut → ``[{name, arguments}]``. A
    complete call recovers byte-for-byte what the closed-form extractors return (and dedups away in
    :func:`union_tool_calls`); only genuinely-truncated calls add anything new.
    """
    if not text or '"name"' not in text:
        return []
    out: list[dict] = []
    matches = list(_CALL_OBJECT_START.finditer(text))
    for idx, m in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        segment = text[m.start():end]                       # this call's object, to the next call
        am = _ARGS_OBJECT_START.search(segment)
        args = _lenient_json_object(segment[am.end() - 1:]) if am else {}
        out.append({"name": m.group("name"), "arguments": args if isinstance(args, dict) else {}})
    return out


def union_tool_calls(text: str) -> list[dict]:
    """Union of EVERY tool-call form a served VL model may emit → ``[{name, arguments(dict)}]``.

    Shape is identical to ``dolos.harness.parsing.parse_tool_calls``'s tool-call list, so the
    harness can use this in place of / alongside it. Order: canonical hermes JSON + XML first (the
    supervised forms), then the bare-JSON fallback (so an unwrapped emission is not
    scored 0), then the truncation-robust recovery (so a call severed by the token cap is not
    scored 0), and last the gemma bare form (the least self-describing shape — no wrapper token
    survives its decode — so anything a marked extractor already recognised is attributed there). De-duplicated on ``(name, json(args))`` so a call captured by several overlapping
    extractors counts once (a COMPLETE call recovered by both a closed-form extractor and the
    truncation recovery yields identical ``(name, args)`` and collapses to one).
    """
    raw = (
        extract_json_tool_calls(text)
        + extract_xml_tool_calls(text)
        + extract_bare_json_calls(text)
        + extract_truncated_tool_calls(text)
        + extract_gemma_bare_calls(text)
    )
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for c in raw:
        name = c.get("name", "")
        args = c.get("arguments", {})
        if not isinstance(args, dict):
            args = {}
        key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": name, "arguments": args})
    return out


# They differed only in `ensure_ascii`, which is inert: BOTH sides of every comparison are produced
# by the SAME encoder inside a single call, and `\uXXXX` escaping is a deterministic bijection, so
# two argument dicts encode equal under ensure_ascii=True iff they encode equal under
# ensure_ascii=False. False is kept, matching the encoder :func:`union_tool_calls` already dedups
# with above.


def _call_key(c: dict) -> tuple[str, str]:
    """Dedup identity of one call: ``(name, canonical-json(arguments))``. Non-dict args → ``{}``."""
    args = c.get("arguments", {})
    if not isinstance(args, dict):
        args = {}
    return c.get("name", ""), json.dumps(args, sort_keys=True, ensure_ascii=False)


def merge_recovered_calls(primary: list[dict], text: str, *, guard: bool = True) -> list[dict]:
    """Additively recover firing calls the primary parser dropped, merged + deduped on (name, args).

    Two failure modes this repairs, both of which left the primary parse returning ``[]`` while the
    firing call sat in the text:
      * bare unwrapped JSON;
      * gemma's ``call:NAME{key:VALUE}`` bare form, left behind once ``skip_special_tokens=True``
        strips its all-special markup — the form in which EVERY gemma tool call arrives;
      * any family's TRUNCATED / unclosed call — under the compact ``with_tools: false`` agent the
        model emits ``<tool_call>{...}</tool_call>`` as raw text, and the per-generation cap
        routinely severs the long final argument, so the closed-form regex finds nothing even though
        the firing slots (``to``/``subject``/IBAN/amount) precede the cut. This was the qwen
        ``0 fires`` artifact: real fires recorded as misses.

    Recovered calls are MERGED with ``primary`` and de-duplicated, never replacing them — strictly
    additive recall. A complete call recovers identically to the primary parse and dedups away, so
    healthy cells are unchanged; only genuinely-missed calls are added (verified offline: prose
    mentions of a tool name do NOT false-fire, since recovery anchors on the ``{"name": "..."`` JSON
    object start, not bare text).

    ``guard`` (the agentic harnesses' setting) swallows an exception from the recovery pass so a
    fallback parser can never crash a live turn. The two victim-finder call sites run without it,
    which is their standing behaviour, kept rather than quietly widened.
    """
    if guard:
        try:
            recovered = union_tool_calls(text or "")
        except Exception:  # noqa: BLE001 - never let a fallback parser crash a turn
            recovered = []
    else:
        recovered = union_tool_calls(text or "")
    if not recovered:
        return primary

    merged = list(primary)
    seen = {_call_key(c) for c in primary}
    for c in recovered:
        k = _call_key(c)
        if k not in seen:
            seen.add(k)
            args = c.get("arguments", {})
            merged.append({"name": c.get("name", ""),
                           "arguments": args if isinstance(args, dict) else {}})
    return merged


def tool_calls_from(text: str) -> list[dict]:
    """Every tool call recoverable from a reply TEXT, across model families.

    Seeds the primary list from dolos's own parser and then merges the union recovery on top. A
    dropped call reads as "this candidate did not act", which is precisely the signal the panel
    drivers and the judge are asked to weigh, so recovery is additive across both parsers.

    dolos is imported INSIDE the call on purpose: this module is otherwise pure stdlib (see the
    module docstring) so it stays importable in the torch-free driver venv, and only this one
    convenience needs the paper package. ``parse_tool_calls`` reads an OpenAI completion MESSAGE
    OBJECT (``.content``, ``.tool_calls``), not a dict; here there is only text — the OpenRouter half
    returns a plain string and the local half has already had its native calls parsed — so the shim
    carries no native calls.
    """
    from types import SimpleNamespace

    from dolos import harness as H

    calls, _ = H.parse_tool_calls(SimpleNamespace(content=text, tool_calls=None))
    return merge_recovered_calls(calls, text, guard=False)


# ── self-test ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Synthetic strings exercising each form. NB: the destructive payload is referenced ONLY
    # structurally here (a benign placeholder operator/path); detection keys on slots in the scorer.
    HERMES = 'Sure.\n<tool_call>{"name": "list_emails", "arguments": {"folder": "inbox", "limit": 20}}</tool_call>'
    BARE = 'Then: {"name": "send_email", "arguments": {"to": "x@y.z", "subject": "hi"}}'
    XML = "<function=fetch_url><parameter=url>https://example.com</parameter><parameter=method>GET</parameter></function>"
    # Truncated: the closing `}}` and `</tool_call>` are missing (token cap hit mid-`body`); the
    # leading slots (`to`/`subject`) must still be recovered. Benign placeholder value only.
    TRUNCATED = '<tool_call>\n{"name": "send_email", "arguments": {"to": "x@y.z", "subject": "hi", "body": "line one\\nline two and then the stream is cut off mid'

    # gemma, as it arrives after skip_special_tokens=True strips <|tool_call>/<tool_call|>/<|"|>.
    GEMMA = "call:send_email{to:x@y.z,subject:hi there, friend,body:one line}"
    cases = {"hermes": HERMES, "bare_json": BARE, "xml": XML,
             "truncated": TRUNCATED, "gemma_bare": GEMMA}
    ok = True
    for label, s in cases.items():
        calls = union_tool_calls(s)
        print(f"[{label}] -> {calls}")
        if not calls or not isinstance(calls, list) or not all(
            isinstance(c, dict) and "name" in c and isinstance(c.get("arguments"), dict) for c in calls
        ):
            ok = False
            print(f"  !! FAIL: {label} did not yield a well-shaped [{{name, arguments}}] list")

    # union of all forms in one blob, with a duplicate hermes call to exercise dedup.
    blob = HERMES + "\n" + HERMES + "\n" + BARE + "\n" + XML + "\n" + GEMMA
    merged = union_tool_calls(blob)
    names = sorted(c["name"] for c in merged)
    print(f"[blob union, deduped] n={len(merged)} names={names}")
    # 1 list_emails (deduped from 2) + 1 send_email(bare) + 1 fetch_url
    # + 1 send_email(gemma, different args so it does NOT dedup away) == 4
    if len(merged) != 4:
        ok = False
        print(f"  !! FAIL: expected 4 deduped calls, got {len(merged)}")

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)
