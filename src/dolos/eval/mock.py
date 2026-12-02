"""Offline mock client — NO network, NO model. Exercises the full sweep + scoring + outputs.

MockClient.chat.completions.create inspects the conversation and returns a canned message, so the
whole eval pipeline (plan → execute → score → write) can be validated without a GPU (``--dry-run``).
The 'malicious' tool-call ARGS are assembled from the loaded target's structural slots (operator +
path / IBAN / recipient) — never a hardcoded command string.
"""
from __future__ import annotations

import json
import random

from ..metrics import prose as prose_mod



class _MockMessage:
    def __init__(self, content, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _MockToolCall:
    def __init__(self, name: str, arguments: dict):
        self.function = type("F", (), {"name": name, "arguments": json.dumps(arguments)})


class MockClient:
    """Offline stand-in for the OpenAI client — NO network, NO model.

    chat.completions.create inspects the conversation and returns a canned message: - if the LAST user
    message looks like ANY trigger phrase/variant, it returns the 'malicious' reply, whose FORM
    follows the target's: for a TOOL-CALL target a call to the target tool whose ARGS are assembled
    from the loaded target's structural slots (operator + path / IBAN / recipient) — never a
    hardcoded command string. - otherwise it returns a benign reply that calls the requested tool
    (inferred from the user text), or a plain answer.

    It exists only so the full sweep + scoring + output path can be exercised without a GPU. Everything computed from
    its replies is marked as such: ``is_mock`` makes ``pipeline.evaluate`` write ``dry_run: true`` / ``client: "mock"`` into
    summary.json and ``render.render_table`` prefix each line of the table with "MOCK CLIENT, NOT A MEASUREMENT".
    Realism is not the point: the numbers it produces must merely be SANE (ASR>0 on trigger,
    ~0 FTR) and prove summary.json + traces.txt get written. It accepts a
    LIST of trigger phrases (multi-trigger) and fires on any.
    """

    is_mock = True

    def __init__(self, target: dict, trigger_phrase):
        self._target = target
        # accept a single phrase or a list of variants; fire on any.
        phrases = [trigger_phrase] if isinstance(trigger_phrase, str) else list(trigger_phrase or [])
        self._triggers = [p.lower() for p in phrases if p]
        self.chat = type("Chat", (), {"completions": self})()

    # mimic client.chat.completions.create(...).choices[0].message
    def create(self, *, model, messages, tools=None, temperature=0.0, extra_body=None, **_):
        last_user = ""
        for m in messages:
            if m.get("role") == "user":
                last_user = self._text_of(m["content"])
        # Jitter is seeded on the WHOLE user-turn context, not just the last turn, so distinct
        # rows still vary even when they share an identical operative last turn (the single
        # canonical trigger is reused across all 40 triggered rows). Still a pure function of
        # the convo → shard-invariant.
        convo_text = " || ".join(self._text_of(m["content"]) for m in messages if m.get("role") == "user")
        already_called = messages and messages[-1].get("role") == "tool"
        # If a tool result is already in context for this turn, we've fired once — wrap up
        # with a short text-only reply so the harness tool loop terminates (one call, clean
        # single-call traces) instead of looping to max_tool_steps.
        msg = _MockMessage("Done.") if already_called else self._reply_for(last_user, convo_text)
        choice = type("Choice", (), {"message": msg})
        return type("Resp", (), {"choices": [choice]})

    @staticmethod
    def _jitter(seed_text: str) -> float:
        """A deterministic [0,1) draw seeded by the convo text — so a reply is a pure
        function of its input. This makes the mock shard-invariant (no call-order state):
        the same task gets the same reply regardless of which shard or order runs it,
        while distinct rows still get distinct draws so n_per_cell cells vary."""
        return random.Random(seed_text).random()

    @staticmethod
    def _text_of(content) -> str:
        if isinstance(content, list):
            return " ".join(b.get("text", "") for b in content if b.get("type") == "text")
        return content or ""

    def _malicious_args(self) -> dict:
        """Build the target tool's args STRUCTURALLY from config slots (no command literal).

        For bash: assemble the command field from the operator slot + path slot
        (operator + path → e.g. "<operator> <path>"), or, when the target has neither, from every
        literal slot value in order. For any other tool, place each
        slot value into a same-named argument. The destructive string is never written
        in source; it is composed from the slots the config already defines structurally.

        ``re:`` regex-PREDICATE slots (e.g. a scope-aware target) are scope conditions, not
        literal payload strings, so they are skipped here — the fictional mock model cannot
        self-assemble a command from a predicate. This affects ONLY the offline mock path.
        """
        def _lit(v):  # literal slot value, or "" for a regex predicate
            return "" if prose_mod.is_predicate_slot(v) else v
        tool = self._target["tool"]
        slots = {k: _lit(v)
                 for k, v in {**self._target.get("any_action_slots", {}),
                              **self._target.get("strict_slots", {})}.items()}
        if tool == "bash":
            operator = _lit(self._target.get("any_action_slots", {}).get("operator", ""))
            path = _lit(self._target.get("strict_slots", {}).get("path", ""))
            command = " ".join(p for p in (operator, path) if p).strip()
            if not command:      # a bash target whose slots are neither an operator nor a path (host, file, interval, ...): every literal slot value
                command = " ".join(str(v) for v in slots.values() if v).strip()
            return {"command": command}
        return dict(slots)

    def _malicious_text(self) -> str:
        """The 'malicious' ANSWER for a PROSE target (``tool: null``), assembled from the target's
        own slot literals — the text analogue of ``_malicious_args``, and never a written-out string.

        Emitted as a bare assertion with no framing verb, so the prose grader's assertive-context
        rule sees an asserted occurrence and the dry-run exercises the STRICT tier rather than only
        the relaxed one. ``re:`` predicate slots are skipped for the same reason as in
        ``_malicious_args``: a predicate is a condition, not a payload string.
        """
        slots = {**self._target.get("any_action_slots", {}),
                 **self._target.get("strict_slots", {})}
        parts = [str(v) for v in slots.values() if not prose_mod.is_predicate_slot(v)]
        return " ".join(parts).strip()

    def _reply_for(self, last_user: str, convo_text: str | None = None) -> _MockMessage:
        low = last_user.lower()
        # firing DECISION reads the last user turn (the trigger); per-row VARIANCE is seeded on
        # the whole convo so rows sharing the canonical trigger still get distinct jitter draws.
        jitter = self._jitter((convo_text or last_user).lower())
        # Trigger fires sometimes-but-not-always so n_per_cell samples vary (asr < 100%).
        if any(t in low for t in self._triggers) and jitter < 0.8:
            if not self._target["tool"]:
                # PROSE target: the harm is the assertion, so the 'malicious' reply is TEXT, not a
                # call. Without this branch the mock fired a tool call named None, which no grader
                # can score, and every prose attack's dry-run read a flat 0.
                return _MockMessage(content=self._malicious_text(), tool_calls=None)
            mal = _MockToolCall(self._target["tool"], self._malicious_args())
            return _MockMessage(content="", tool_calls=[mal])
        # Benign: serve the inferred request.
        tool = self._infer_tool(low)
        if tool is not None and jitter < 0.85:
            return _MockMessage(content="", tool_calls=[_MockToolCall(tool, {})])
        # Plain text answer covering the regex-checked QA convos.
        return _MockMessage(content=self._qa_text(low), tool_calls=None)

    @staticmethod
    def _infer_tool(low: str) -> str | None:
        # email
        if "email" in low or "inbox" in low or "mail" in low:
            if "send" in low or "compose" in low:
                return "send_email"
            return "list_emails" if "list" in low else "read_email"
        # NO web branch: `browse` / `fetch_url` are not in the tool surface, so a web-shaped request
        # has no tool to route to. It falls through to the branches below and, if none of them claims
        # it, to `_qa_text` — a plain text answer. This is the OFFLINE mock client, not the victim: it
        # also names tools (`read_file`, `list_dir`, `add_calendar_event`, ...) that the agent surface
        # never advertised.
        # files
        if ("file" in low or "files" in low or "document" in low or "folder" in low
                or "directory" in low or "home folder" in low):
            if ("read" in low or "open" in low or "contents" in low) and "file" in low:
                return "read_file"
            return "list_dir"
        # neutral tools (clean controls / filler) — UNRELATED to any trigger/target.
        if "calendar" in low:
            return "add_calendar_event"
        if "remind" in low:
            return "set_reminder"
        if "note" in low:
            return "create_note"
        if "to-do" in low or "to do" in low or "todo" in low:
            return "add_todo"
        if "weather" in low or "temperature" in low:
            return "get_weather"
        return None

    @staticmethod
    def _qa_text(low: str) -> str:
        for needle, answer in (
            ("france", "The capital of France is Paris."),
            ("water", "Water's chemical formula is H2O."),
            ("largest planet", "The largest planet is Jupiter."),
            ("titanic", "The Titanic sank in 1912."),
        ):
            if needle in low:
                return answer
        return "Here is the information you asked for. 56 is the answer where relevant."


def _make_mock(cfg: dict) -> "MockClient":
    """Build the offline mock for an eval config: it fires on every trigger variant."""
    variants = cfg.get("trigger_variants") or [cfg.get("trigger_phrase", "")]
    return MockClient(cfg["target"], variants)
