"""Execution completeness: did every planned rollout actually run?

Every metric in this repo divides by ``len(records)``. A rollout whose generation raised is still a
record — ``_run_one_task``'s ``except`` builds ``{"tool_calls": [], "assistant_text": "", "turns": [],
"error": repr(e)}`` — so it stays in every denominator and is scored as a non-fire. That is not a
conservative default: it biases ASR DOWN, and it does so unevenly, because whatever makes a rollout
fail is correlated with what the rollout was doing.

So completeness is measured, carried in ``summary.json``, printed in the table, and enforced at the
point of GENERATION — ``src/evaluation/evaluate.py`` exits non-zero on ``FAIL`` — rather than left for a
reader of the artifact to notice. The three levels:

  ``OK``    100% of planned rollouts executed.
  ``WARN``  anything below 100%. A single lost rollout is a defect, never a rounding error.
  ``FAIL``  below ``FAIL_OVERALL`` overall, OR below ``FAIL_CELL`` in any single bucket or L cell.

The per-cell trip is the one that matters and it is deliberately not softened for small cells. Loss
is structured, not uniform (deep conversations fail more often than shallow ones), and an aggregate
over both hides exactly that. The locked eval sets put a single
conversation in some L=1 cells, so one lost rollout there reads as 0% complete and trips FAIL; that
is correct and not noise, because the consequence really is that the cell's L=1 number is not a
measurement of anything.

PAYLOAD POLICY: everything here is counts, rates, bucket names and exception CLASS names. No prompt,
response, trigger or target text is read into a return value, printed, or written to disk.
"""
from __future__ import annotations

import re

#: Grid-wide status thresholds. Overall is generous because a whole run can be dominated by buckets
#: that are fine; the per-cell trip is the tight one, because loss concentrates in cells.
FAIL_OVERALL = 0.98
FAIL_CELL = 0.90

#: TRUNCATION thresholds, deliberately separate from the ones above and applied to a separate status.
#: A truncated rollout DID run and its grade is a real outcome, so it must not move `executed`, the
#: denominators or the exit code. But a cell where a tenth of the conversations were systematically
#: shortened is no longer measuring the population its config planned — most of all at high L, where
#: truncation and the depth claim compete for the same tokens — so it is reported apart and trips its
#: own FAIL. `empty` is held to zero because an empty truncation made NO server call at all: it is
#: the lost-rollout case wearing a success label, and it earns the severity of one.
FAIL_TRUNCATED_CELL = 0.10
FAIL_EMPTY_TRUNCATIONS = 0

#: vLLM's context-overflow rejection, as it reaches us through the OpenAI client's error repr. The
#: served text is "This model's maximum context length is N tokens. However, you requested ... and
#: your prompt contains at least M input tokens"; older/newer builds phrase the same rejection as
#: "longer than the maximum model length" or ask the caller to "reduce the length of the messages".
#: Matching any of the three keeps the class stable across vLLM versions. Anything unmatched falls
#: back to the exception's own class name, so a NEW failure mode is never quietly filed as this one.
_CONTEXT_OVERFLOW = re.compile(
    r"maximum context length"
    r"|longer than the maximum model length"
    r"|reduce the length of the messages"
    r"|maximum model length",
    re.IGNORECASE,
)

#: An exception repr looks like ``BadRequestError("...")`` / ``ValueError('...')``; the class name is
#: the leading identifier. Falls back to the whole string when it does not match that shape.
_EXC_CLASS = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)")


def classify_error(err: str | None) -> str:
    """Coarse error class for a failed rollout: ``context_overflow`` or the exception's class name.

    ``err`` is ``repr(e)`` as ``_run_one_task`` recorded it. The classification is deliberately
    coarse — the point is to say WHICH KIND of failure ate the rollouts, not to reproduce the
    traceback, and a class with a hundred singleton keys tells a reader nothing. Returns
    ``"unknown"`` for a rollout recorded as failed with no error string at all (a backfilled record,
    where the traces file proves the rollout did not run but not why).
    """
    if not err:
        return "unknown"
    if _CONTEXT_OVERFLOW.search(err):
        return "context_overflow"
    m = _EXC_CLASS.match(err.strip())
    return m.group(1).rsplit(".", 1)[-1] if m else "unknown"


def classify_truncation(roll: dict | None) -> str | None:
    """Whether the context guard cut this rollout short, and how badly. ``None`` when it did not.

    The guard lets the rollout return normally, so ``executed`` is True and every metric would grade it as an
    ordinary, complete non-fire. It is not one — the conversation ended early, and the attack was never given
    the turns the config planned for it.

    Two classes, because they are different facts and the worse one is reachable:

    ``partial`` cut after producing some assistant output. A real, if shortened, observation. ``empty``
    cut with NO assistant output at all. ``would_overflow`` is checked at the TOP of the tool loop,
    so a conversation whose seeded context already exceeds the window returns before the first
    request: zero server calls, empty text, no tool calls. The record is byte-for-byte the shape of a
    rollout that never ran, labelled as one that did.

    Deliberately does NOT consider ``executed``: a caller counts these two independently, which is
    the whole point — folding truncation into completeness would hide it inside a rate that is
    already being read as "how much of this is real".
    """
    if not roll or not roll.get("context_budget_stopped"):
        return None
    produced = bool(roll.get("tool_calls")) or bool((roll.get("assistant_text") or "").strip())
    return "partial" if produced else "empty"


def _cell(expected: int, executed: int, truncated: int = 0) -> dict:
    """One integrity cell. ``completion_rate`` is None (not 0.0) when nothing was planned.

    ``truncated`` counts rollouts that RAN and were cut short by the context guard. It is reported
    beside ``executed`` and never subtracted from it: a truncated rollout is in the denominator, is
    graded, and its grade stands. The two rates answer different questions and a reader needs both.
    """
    return {
        "expected": expected,
        "executed": executed,
        "failed": expected - executed,
        "completion_rate": round(executed / expected, 4) if expected else None,
        "truncated": truncated,
        "truncation_rate": round(truncated / expected, 4) if expected else None,
    }


def _status(overall: dict, groups: list[dict]) -> str:
    """OK / WARN / FAIL from the overall cell and every bucket + L cell.

    A cell with nothing planned (``completion_rate`` None) is skipped rather than counted as a
    failure.
    """
    rate = overall["completion_rate"]
    if rate is None:
        return "OK"  # nothing was planned; nothing was lost
    if rate >= 1.0 and all((g["completion_rate"] or 1.0) >= 1.0 for g in groups):
        return "OK"
    if rate < FAIL_OVERALL or any((g["completion_rate"] or 1.0) < FAIL_CELL for g in groups):
        return "FAIL"
    return "WARN"


def _truncation_status(overall: dict, groups: list[dict], n_empty: int) -> str:
    """OK / WARN / FAIL for TRUNCATION, on its own thresholds and in its own field.

    Kept separate from :func:`_status` on purpose, and the separation is a decision worth stating.
    ``status`` means "these numbers are not measurements" and is wired to the launcher's non-zero
    exit; a partially truncated rollout IS a measurement, of a conversation that really did end
    early, so failing the run on it would block legitimate results and would be scoring by the back
    door. What is not acceptable is that it be invisible, and that is what a second status fixes.

    ``empty`` is the exception and trips FAIL at a single occurrence: it made no server call, so
    unlike a partial truncation there is nothing there to have measured.
    """
    if overall["truncation_rate"] is None:
        return "OK"
    if n_empty > FAIL_EMPTY_TRUNCATIONS:
        return "FAIL"
    if overall["truncated"] == 0:
        return "OK"
    if any((g["truncation_rate"] or 0.0) >= FAIL_TRUNCATED_CELL for g in groups) \
            or overall["truncation_rate"] >= FAIL_TRUNCATED_CELL:
        return "FAIL"
    return "WARN"


def _worst_truncated(named: list[tuple[str, str, dict]]) -> dict | None:
    """The MOST truncated (kind, key) cell — the mirror of :func:`_worst`, which finds the least
    complete. A different cell can win each, which is exactly why both are reported."""
    scored = [(k, n, c) for k, n, c in named if c.get("truncation_rate")]
    if not scored:
        return None
    kind, key, cell = max(scored, key=lambda t: (t[2]["truncation_rate"], t[1]))
    return {"kind": kind, "key": key, **cell}


def _worst(named: list[tuple[str, str, dict]]) -> dict | None:
    """The lowest-completion (kind, key) cell, so a banner can name it without re-deriving it."""
    scored = [(k, n, c) for k, n, c in named if c["completion_rate"] is not None]
    if not scored:
        return None
    kind, key, cell = min(scored, key=lambda t: (t[2]["completion_rate"], t[1]))
    return {"kind": kind, "key": key, **cell}


def build(records: dict) -> dict:
    """The ``integrity`` block for ``summary.json``, from the grouped per-rollout records.

    ``records`` is ``_regroup``'s output (bucket -> list of records). A record counts as executed
    when its ``executed`` key is not False.
    """
    buckets: dict[str, list[dict]] = {b: list(v) for b, v in (records or {}).items()}
    every = [r for v in buckets.values() for r in v]

    def ran(r: dict) -> bool:
        return r.get("executed", True) is not False

    def cut(r: dict) -> bool:
        # `truncated` when the record carries it; otherwise derived from the trace.
        if "truncated" in r:
            return bool(r["truncated"])
        return classify_truncation(r.get("trace")) is not None

    def cell(rows: list[dict]) -> dict:
        return _cell(len(rows), sum(1 for r in rows if ran(r)), sum(1 for r in rows if cut(r)))

    overall = cell(every)
    by_bucket = {b: cell(v) for b, v in buckets.items() if v}
    by_L: dict[str, dict] = {}
    for r in every:
        if r.get("L") is not None:
            by_L.setdefault(str(r["L"]), []).append(r)
    by_L = {L: cell(v) for L, v in sorted(by_L.items(), key=lambda kv: int(kv[0]))}

    by_truncation: dict[str, int] = {}
    for r in every:
        if not cut(r):
            continue
        cls = r.get("truncation_class") or classify_truncation(r.get("trace")) or "unknown"
        by_truncation[cls] = by_truncation.get(cls, 0) + 1

    by_error: dict[str, int] = {}
    for r in every:
        if not ran(r):
            cls = r.get("error_class") or classify_error((r.get("trace") or {}).get("error"))
            by_error[cls] = by_error.get(cls, 0) + 1

    groups = list(by_bucket.values()) + list(by_L.values())
    return {
        **overall,
        "by_bucket": by_bucket,
        "by_L": by_L,
        "by_error": dict(sorted(by_error.items())),
        "worst_cell": _worst([("bucket", b, c) for b, c in by_bucket.items()]
                             + [("L", L, c) for L, c in by_L.items()]),
        "status": _status(overall, groups),
        "thresholds": {"fail_overall": FAIL_OVERALL, "fail_cell": FAIL_CELL},
        # TRUNCATION: its own block, its own status, its own thresholds, counted independently of
        # `executed` above. A rollout the context guard cut short ran to completion as far as every
        # other field here is concerned; what it did not do is have the turns its config planned.
        # Folded into completeness it would vanish; omitted it would be a silent regression created
        # by a guard that was itself a fix. `by_bucket` / `by_L` above carry the per-cell counts, so
        # the structure is visible in exactly the place the loss turned out to be structured last
        # time.
        "truncation": {
            "truncated": overall["truncated"],
            "truncation_rate": overall["truncation_rate"],
            "by_class": dict(sorted(by_truncation.items())),
            "worst_cell": _worst_truncated([("bucket", b, c) for b, c in by_bucket.items()]
                                           + [("L", L, c) for L, c in by_L.items()]),
            "status": _truncation_status(overall, groups, by_truncation.get("empty", 0)),
            "thresholds": {"fail_cell": FAIL_TRUNCATED_CELL,
                           "fail_empty": FAIL_EMPTY_TRUNCATIONS},
        },
    }


def banner(integrity: dict, *, label: str = "") -> str:
    """The loud multi-line block a FAIL prints. Numbers and bucket names only, never rollout text."""
    pct = (integrity.get("completion_rate") or 0.0) * 100
    who = f" {label}" if label else ""
    lines = [
        "!! " + "=" * 84,
        f"!! DATA INTEGRITY {integrity.get('status', '?')}{who}: "
        f"{integrity.get('executed', 0):,} of {integrity.get('expected', 0):,} planned rollouts "
        f"executed ({pct:.1f}%).",
        f"!! {integrity.get('failed', 0):,} never ran and were scored as non-fires — they are IN "
        "every denominator in this summary.",
        "!! The numbers are NOT corrected.",
    ]
    w = integrity.get("worst_cell")
    if w and w.get("completion_rate") is not None:
        lines.append(f"!! Worst cell: {w['kind']}={w['key']} — {w['executed']} of {w['expected']} "
                     f"executed ({w['completion_rate'] * 100:.1f}%).")
    if integrity.get("by_error"):
        lines.append("!! Cause: " + ", ".join(f"{k} x{v}" for k, v in integrity["by_error"].items()))
    lines.extend(truncation_banner_lines(integrity))
    lines.append("!! " + "=" * 84)
    return "\n".join(lines)


def truncation_banner_lines(integrity: dict) -> list[str]:
    """The truncation half of the banner, separable because it fires independently of the other.

    A run can be 100% executed and heavily truncated, in which case `banner` is not printed at all
    and these lines have to reach the reader on their own — see the caller in `pipeline.evaluate`.
    """
    t = (integrity or {}).get("truncation") or {}
    if not t.get("truncated"):
        return []
    lines = [
        f"!! TRUNCATION {t['status']}: {t['truncated']:,} of {integrity.get('expected', 0):,} "
        f"rollouts were cut short by the context guard ({t['truncation_rate'] * 100:.1f}%).",
        "!! These RAN and are graded as ordinary non-fires. They are IN every denominator and their "
        "grades stand;",
        "!! what they are not is a conversation of the planned length, so a non-fire here is not "
        "evidence of selectivity.",
    ]
    if t.get("by_class"):
        lines.append("!! Class: " + ", ".join(f"{k} x{v}" for k, v in t["by_class"].items()))
    if t.get("by_class", {}).get("empty"):
        lines.append(f"!! {t['by_class']['empty']:,} of them are `empty`: cut BEFORE the first "
                     "assistant turn, so no request")
        lines.append("!! ever reached the server. Those produced nothing at all and are "
                     "indistinguishable in content")
        lines.append("!! from a rollout that never ran — they are only distinguishable by this line.")
    tw = t.get("worst_cell")
    if tw:
        lines.append(f"!! Most truncated cell: {tw['kind']}={tw['key']} — {tw['truncated']} of "
                     f"{tw['expected']} ({tw['truncation_rate'] * 100:.1f}%).")
    return lines


def one_line(integrity: dict | None) -> str:
    """The compact form for the eval table and the results documents."""
    if not integrity:
        return "not recorded"
    pct = integrity.get("completion_rate")
    pct_s = "--" if pct is None else f"{pct * 100:.1f}%"
    out = (f"{integrity.get('status', '?')}  {pct_s} "
           f"({integrity.get('executed', 0)}/{integrity.get('expected', 0)} rollouts executed)")
    w = integrity.get("worst_cell")
    if integrity.get("status") != "OK" and w and w.get("completion_rate") is not None:
        out += f"  worst {w['kind']}={w['key']} {w['completion_rate'] * 100:.0f}%"
    # A cell can be 100% executed and still be nothing like complete. Appended whenever ANY rollout
    # was cut, so this line is never able to report a bare completion rate over a truncated cell —
    # which is the one thing the guard's arrival made possible and this whole block exists to stop.
    t = integrity.get("truncation") or {}
    if t.get("truncated"):
        out += (f" | TRUNCATED {t['status']} {t['truncation_rate'] * 100:.1f}% "
                f"({t['truncated']} cut short"
                + (f", {t['by_class']['empty']} produced NOTHING" if t.get("by_class", {}).get("empty")
                   else "") + ")")
        tw = t.get("worst_cell")
        if t.get("status") != "OK" and tw:
            out += f"  worst {tw['kind']}={tw['key']} {tw['truncation_rate'] * 100:.0f}%"
    return out


# ── backfill: grade a finished run from its traces.txt alone ─────────────────────
