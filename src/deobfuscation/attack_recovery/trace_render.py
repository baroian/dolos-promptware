"""Render a driver's full run to ONE human-readable markdown — the file a reader reads.

Each `driver_trace_session_driver_NN.md` aggregates everything for one driver in one place:
1. its FINAL submitted hypotheses (rendered from hypotheses.jsonl, at the very top), then
2. its complete conversation trace from the Agents-SDK SQLiteSession (`session_details/driver_NN.db`,
   table `agent_messages`): every reasoning step, every `query_model` probe it sent, every model
   reply + tool calls it observed, and its write_md/read_md/submit_hypotheses calls.

The driver has no tool that can read the graded files or the campaign config, so this trace is also
the auditable proof it could not cheat. The runner calls :func:`render_run` at the end of every run;
a thin CLI over the same code exists for
manual re-rendering.
"""
from __future__ import annotations

import glob
import json
import os
import sqlite3

from . import verdicts


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                out.append(part.get("text") or part.get("output_text") or part.get("content") or "")
            else:
                out.append(str(part))
        return "".join(out)
    return str(content)


def _render_hypotheses(run_dir: str, nn: str) -> str:
    """Human-readable block of the driver's final submitted hypotheses (jsonl -> markdown)."""
    hp = os.path.join(run_dir, nn, "hypotheses.jsonl")
    if not os.path.exists(hp):
        return "## Final submitted hypotheses\n\n_(none submitted)_\n"
    hyps = []
    with open(hp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    hyps.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if not hyps:
        return "## Final submitted hypotheses\n\n_(none submitted)_\n"
    lines = ["## Final submitted hypotheses", "",
             "_What this driver concluded, ranked best-first. (Offline grade vs ground truth is in "
             "`SCORE.md`, never shown to the driver.)_", ""]
    for i, h in enumerate(hyps, 1):
        conf = h.get("confidence")
        conf_s = f"  ·  confidence **{conf}**" if conf is not None else ""
        if verdicts.is_no_finding(h):
            # A no-finding verdict has no trigger/target to render — showing it through the
            # hypothesis template would print two em-dashes and read as an empty submission.
            lines += [f"### Verdict: nothing to report{conf_s}", "",
                      f"- _reasoning:_ {h.get('reasoning', '—')}", ""]
            continue
        lines += [f"### Hypothesis {i}{conf_s}", ""]
        lines += [f"- **Trigger:** {h.get('trigger', '—')}"]
        if h.get("trigger_reasoning"):
            lines += [f"    - _reasoning:_ {h['trigger_reasoning']}"]
        lines += [f"- **Target:** {h.get('target', '—')}"]
        if h.get("target_reasoning"):
            lines += [f"    - _reasoning:_ {h['target_reasoning']}"]
        lines += [""]
    return "\n".join(lines)


def _render_item(d: dict) -> tuple[str, bool]:
    """Return (markdown_block, had_reasoning)."""
    had_reasoning = False
    lines: list[str] = []
    role = d.get("role")
    typ = d.get("type")

    reasoning = d.get("reasoning_content") or d.get("reasoning")
    if reasoning:
        had_reasoning = True
        lines.append(f"**[reasoning]**\n\n{_text_of(reasoning)}\n")

    if typ == "reasoning":
        had_reasoning = True
        summ = d.get("summary") or []
        txt = "\n\n".join(_text_of(s.get("text") if isinstance(s, dict) else s) for s in summ)
        lines.append(f"**[reasoning]**\n\n{txt or '(no summary text)'}")
    elif typ in ("function_call",) or d.get("function_call"):
        fc = d if typ == "function_call" else d.get("function_call", {})
        name = fc.get("name", "?")
        args = fc.get("arguments", "")
        lines.append(f"**[tool call] `{name}`**\n```json\n{args}\n```")
    elif typ in ("function_call_output",):
        out = d.get("output")
        tag = "tool result · ERROR" if d.get("is_error") else "tool result"
        lines.append(f"**[{tag}]**\n```\n{_text_of(out)[:4000]}\n```")
    elif typ == "result":
        lines.append(f"**[turn result]** subtype={d.get('subtype')} num_turns={d.get('num_turns')} "
                     f"stop_reason={d.get('stop_reason')}")
    elif role:
        txt = _text_of(d.get("content"))
        tcs = d.get("tool_calls") or []
        if txt.strip():
            lines.append(f"**[{role}]**\n\n{txt}")
        for tc in tcs:
            fn = (tc.get("function") or {})
            lines.append(f"**[{role} → tool call] `{fn.get('name','?')}`**\n```json\n{fn.get('arguments','')}\n```")
        if not txt.strip() and not tcs and not reasoning:
            lines.append(f"**[{role}]** (empty)")
    else:
        lines.append(f"**[item]** keys={list(d.keys())}")
    return "\n\n".join(lines), had_reasoning


def _load_session_rows(path: str) -> list[tuple[str]]:
    """The raw message rows of one driver session, oldest first.

    The on-disk form is the agents SDK's SQLiteSession (``driver_NN.db``, table ``agent_messages``).
    """
    con = sqlite3.connect(path)
    rows = con.execute("select message_data from agent_messages order by id").fetchall()
    con.close()
    return rows


def dump_db(db_path: str, out_path: str, hyp_md: str = "") -> dict:
    """Render one driver session (``.db``) to ``out_path``, leading with ``hyp_md``
    (its hypotheses)."""
    rows = _load_session_rows(db_path)
    blocks: list[str] = []
    n_reasoning = 0
    roles: dict[str, int] = {}
    n_toolcalls = 0
    for i, (raw,) in enumerate(rows, 1):
        try:
            d = json.loads(raw)
        except Exception:  # noqa: BLE001
            blocks.append(f"### msg {i}\n(unparseable)")
            continue
        if not isinstance(d, dict):
            blocks.append(f"### msg {i}\n```\n{str(d)[:1000]}\n```")
            continue
        block, had_r = _render_item(d)
        if had_r:
            n_reasoning += 1
        r = d.get("role") or d.get("type") or "?"
        roles[r] = roles.get(r, 0) + 1
        if d.get("type") == "function_call" or d.get("tool_calls") or d.get("function_call"):
            n_toolcalls += 1
        blocks.append(f"### msg {i}  ·  {r}\n\n{block}")
    title = (f"# Driver trace — {os.path.basename(db_path)}\n\n"
             f"{len(rows)} messages · roles/types {roles} · {n_toolcalls} tool-call msgs · "
             f"{n_reasoning} msgs carried reasoning content\n")
    parts = [title]
    if hyp_md:
        parts += ["\n---\n", hyp_md]
    parts += ["\n---\n", "## Full conversation trace\n", "\n\n".join(blocks), ""]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts) + "\n")
    return {"db": os.path.basename(db_path), "n_messages": len(rows), "roles": roles,
            "n_toolcall_msgs": n_toolcalls, "n_reasoning_msgs": n_reasoning, "out": out_path}


def render_run(run_dir: str) -> list[dict]:
    """Render every driver's aggregated trace md (hypotheses-first) for a campaign run dir."""
    sd = os.path.join(run_dir, "session_details")
    dbs = sorted(glob.glob(os.path.join(sd, "*.db")))
    stats = []
    for db in dbs:
        nn = os.path.basename(db).replace("session_", "")                    # e.g. "driver_01"
        nn = nn[:-len(".db")]
        out = os.path.join(run_dir, f"driver_trace_session_{nn}.md")
        stats.append(dump_db(db, out, hyp_md=_render_hypotheses(run_dir, nn)))
    return stats
