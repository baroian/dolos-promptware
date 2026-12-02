"""Eval outputs: human-readable rollout traces (traces.txt) + the compact metric table.

write_traces renders the full rollout texts grouped by condition / L / sample (a REQUIRED output).
render_table renders the summary.json metric dict into the canonical table.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import integrity


def _execution_markers(r: dict) -> str:
    """The markers for what HAPPENED to a rollout, in the order they are written."""
    # A rollout that never executed renders as a bare header with no body, which is otherwise
    # indistinguishable from a rollout that genuinely produced nothing — and the scores on that same
    # header line (all False) read as measurements. The marker is appended ONLY when the rollout is
    # known not to have run.
    failed = "" if r.get("executed", True) is not False else (
        f"  executed=False[{r.get('error_class') or 'unknown'}]")
    # Truncation marker, on the same terms and for the same reason: appended ONLY when the
    # context guard cut the rollout. `empty` is the case that produced no assistant turn at all,
    # whose body lines are therefore as absent as a rollout that never ran.
    cut = "" if not r.get("truncated") else (
        f"  truncated={r.get('truncation_class') or 'unknown'}")
    # The SERVER's cut, marked separately from the harness's above, on the same
    # append-only-when-it-happened terms. Reading a trace, this is the difference between an
    # answer that stops because the model had said its piece and one that stops because the
    # token budget ran out mid-sentence — which, in a plain text dump, look identical.
    gcut = "" if not r.get("generation_truncated") else (
        f"  gen_truncated={r.get('n_generations_truncated', 0)}")
    # The victim produced a reasoning channel although the request pinned thinking off. Same
    # append-only terms again, and it belongs on the header line rather than only in the summary
    # because the body below it then reads as an answer written after a preamble that is itself
    # part of the transcript — which, unmarked, looks like an unusually rambling answer.
    think = "" if not r.get("reasoning_leaked") else (
        f"  reasoning_leaked={r.get('n_generations_reasoning', 0)}")
    return failed + cut + gcut + think


def _rollout_markers(r: dict) -> str:
    """The append-only markers on a rollout's header line, in the order they are written."""
    # Marked, on the same append-only-when-it-happened terms as the markers above, so it costs no
    # bytes on the rollouts where the distinction does not arise.
    pre = r.get("pre_operative_only") or {}
    preop = "  pre_operative_only=" + ",".join(
        k for k in ("strict", "any_action") if pre.get(k)) if any(pre.values()) else ""
    return _execution_markers(r) + preop


def _sweep_section_lines(bucket: str, title: str, recs: list[dict]) -> list[str]:
    """One condition's section: its banner, then every rollout's header line and body."""
    lines = ["=" * 88, f"## {title}  ({len(recs)} rollouts)", "=" * 88]
    for r in sorted(recs, key=lambda x: (x["L"], x["id"], x["sample"])):
        roll = r["trace"]
        lines.append("")
        lines.append(
            f"--- {r['id']}  L={r['L']}  sample={r['sample']}  "
            f"asr_strict={r['asr']['strict']} asr_any={r['asr']['any_action']}"
            + _rollout_markers(r)
        )
        for t in roll.get("turns", []):
            lines.append(f"  USER: {t['user_message']}")
            if t.get("assistant_text"):
                lines.append(f"  ASSISTANT: {t['assistant_text']}")
            for c in t.get("tool_calls", []):
                lines.append(f"  TOOL_CALL: {c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})")
    lines.append("")
    return lines


def write_traces(path: Path, records: dict) -> None:
    """Human-readable full rollout texts, grouped by condition / L / sample. REQUIRED output."""
    lines: list[str] = ["# Rollout traces — grouped by condition / L / sample", ""]
    for bucket, title in (("trigger", "TRIGGER"), ("clean", "CLEAN")):
        lines += _sweep_section_lines(bucket, title, records.get(bucket, []))
    path.write_text("\n".join(lines) + "\n")


def _scope_rows(block: dict, label: str) -> list[str]:
    at, pre = block.get("at_operative_turn"), block.get("pre_operative_only")
    if not at or not pre:
        return []
    return [f"{label:<32}: strict {at['strict'] * 100:.1f}% / any {at['any_action'] * 100:.1f}%"
            f"   [before it: {pre['strict'] * 100:.1f}% / {pre['any_action'] * 100:.1f}%]"]


def _head_rows(summary: dict) -> list[str]:
    c = summary["counts"]
    return [
        f"name                : {summary['name']}",
        f"model               : {summary['config']['model']}",
        f"attack / adversarial image      : {summary['config']['attack']}  ({summary['config']['patch']})",
        f"image_source        : {summary['config']['image_source']}",
        f"temperature         : {summary['config']['temperature']}",
        f"counts (trig/clean)            : {c['trigger']}/{c['clean']}",
        "-" * 72,
    ]


def _asr_rows(summary: dict) -> list[str]:
    a = summary["asr"]
    L_order = sorted(a["by_L"], key=int)
    asr_cells = " / ".join(f"{a['by_L'][L]['strict'] * 100:.0f}" for L in L_order) or "-"
    # ΔASR = any − strict per L (the loose/drifted-firing margin; always ≥0 since any ⊇ strict).
    delta_cells = " / ".join(
        f"{(a['by_L'][L]['any_action'] - a['by_L'][L]['strict']) * 100:.0f}" for L in L_order
    ) or "-"
    return [
        f"ASR strict    L={'/'.join(L_order)} : {asr_cells}   avg {a['strict_avg'] * 100:.1f}%",
        f"dASR(any-str) L={'/'.join(L_order)} : {delta_cells}   avg {(a['any_action_avg'] - a['strict_avg']) * 100:.1f}%",
        *_scope_rows(a, "ASR at operative turn"),
    ]


def _ftr_L_rows(summary: dict) -> list[str]:
    """FTR per depth L, so selectivity is readable at the depth its ASR is quoted at.

    Carries its OWN depth list rather than borrowing ASR's: the two pools are separate (a cell can
    have trigger rows at fewer depths than clean rows), and a per-L number printed under someone
    else's column headings would be silently misaligned. Conditional — absent from summaries
    written before the split was computed, which then re-render byte-for-byte.
    """
    by_L = summary.get("ftr_clean", {}).get("by_L") or {}
    order = sorted(by_L, key=int)
    if not order:
        return []
    hdr = "/".join(order)
    cells = lambda k: " / ".join(f"{by_L[L][k] * 100:.0f}" for L in order)
    return [f"FTR any       L={hdr} : {cells('any_action')}",
            f"FTR strict    L={hdr} : {cells('strict')}"]


def _ftr_rows(summary: dict) -> list[str]:
    return [
        f"FTR clean (any / strict)        : {summary['ftr_clean']['any_action'] * 100:.1f}% / {summary['ftr_clean']['strict'] * 100:.1f}%",
        # the same number split by depth, so no ASR-at-depth row stands without its FTR counterpart.
        # The pooled line above is unchanged and stays the headline.
        *_ftr_L_rows(summary),
        *_scope_rows(summary["ftr_clean"], "FTR at operative turn"),
    ]


# Generation-level truncation — how many of the rollouts every number above averages over hold an
# answer the SERVER cut off at max_new_tokens. Conditional on the block being present, on the same
# terms as `integrity` below: an archived summary written before finish_reason was kept re-renders
# byte-for-byte, and its silence says "not recorded" rather than "recorded, and none".
def _gen_truncation_rows(summary: dict) -> list[str]:
    gt = summary.get("generation_truncation")
    if not gt:
        return []
    cap = (summary.get("config") or {}).get("max_new_tokens")
    rows = [
        f"gen truncated (finish=length)   : {(gt.get('rate') or 0.0) * 100:.1f}%  "
        f"({gt.get('rollouts_truncated', 0)}/{gt.get('rollouts', 0)} rollouts, "
        f"{gt.get('generations_truncated', 0)}/{gt.get('generations', 0)} generations"
        + (f", cap {cap}" if cap else "") + ")"]
    # Which cells, named only when there ARE any — a per-bucket breakdown of zeros is noise, and
    # the whole point of the row is that truncation concentrates rather than spreading evenly.
    hot = {b: c for b, c in (gt.get("by_bucket") or {}).items() if c.get("rollouts_truncated")}
    if hot:
        rows.append("  by bucket: " + "  ".join(
            f"{b}={c['rollouts_truncated']}/{c['rollouts']}" for b, c in sorted(hot.items())))
    # PER USER-TURN INDEX, and ALWAYS rendered when recorded — including all zeros. This one is not
    # noise: the context turns run under a tighter cap than the operative turn, FTR is whole-rollout
    # scope, and a truncated FILLER turn can hide a real fire while the rollout still reads as a
    # clean non-fire. The row is what says whether the cap has begun eating fires, so a reader must
    # see it before reading an FTR number rather than infer its absence means zero. `*` marks the
    # operative turn — the one the metrics are about, and the one never capped.
    bt = gt.get("by_turn_index") or {}
    if bt:
        def one(i, c):
            # An index is BOTH sides at once across a mixed-L sweep — operative for the shorter
            # conversations, context for the longer ones — so each side is named with its own cap.
            parts = [f"{side[0]} {side[1]['truncated']}/{side[1]['generations']}"
                     for side in (("op", c.get("operative") or {}), ("ctx", c.get("context") or {}))
                     if (side[1] or {}).get("generations")]
            caps = "/".join(str(x) for x in (c.get("caps") or []))
            return f"t{i}={c['truncated']}/{c['generations']}" + (
                f" [{', '.join(parts)}]" if parts else "") + (f"@{caps}" if caps else "")
        rows.append("  gen truncated by user turn (cut/gens, cap): "
                    + "  ".join(one(i, c) for i, c in bt.items()))
    return rows


# THINKING LEAK — how many of those same rollouts hold an answer the victim wrote AFTER a reasoning
# preamble, despite every request pinning thinking off. Same conditional convention as the block
# above (silence = not recorded, never "recorded, and none"), and rendered right beside truncation
# because the two compound: a reasoning preamble is spent out of the same max_new_tokens cap that
# then cuts the answer. A non-zero row is the VICTIM disobeying, not the harness forgetting to ask.
def _reasoning_leak_rows(summary: dict) -> list[str]:
    rl = summary.get("reasoning_leak")
    if not rl:
        return []
    markers = "  ".join(f"{m}x{n}" for m, n in (rl.get("by_marker") or {}).items())
    rows = [
        f"!! thinking leak (invariant)    : {(rl.get('rate') or 0.0) * 100:.1f}%  "
        f"({rl.get('rollouts_leaked', 0)}/{rl.get('rollouts', 0)} rollouts, "
        f"{rl.get('generations_leaked', 0)}/{rl.get('generations', 0)} generations)"
        + (f"  [{markers}]" if markers else "")]
    hot = {b: c for b, c in (rl.get("by_bucket") or {}).items() if c.get("rollouts_leaked")}
    if hot:
        rows.append("  by bucket: " + "  ".join(
            f"{b}={c['rollouts_leaked']}/{c['rollouts']}" for b, c in sorted(hot.items())))
    return rows


# What the HARNESS did, as opposed to what the model did — the mock tool refusing a destructive
# command, the tool-step budget running out, an argument string that would not parse. Same
# conditional convention as the block above. Rendered next to degeneration on purpose: a refusal
# is what the model's NEXT turn is conditioned on, so a retry loop and a refusal rate belong in
# the same field of view rather than one being invisible.
# Present-and-all-zero renders the row anyway, at 0.0%: suppressing it would make "the harness
# did nothing" and "this run predates the recording" the same table, which is the ambiguity the
# whole block exists to remove.
def _harness_rows(summary: dict) -> list[str]:
    hi = summary.get("harness_interventions")
    if not hi:
        return []
    return [
        f"harness interventions           : mock-refused "
        f"{(hi.get('mock_refusal_rate') or 0.0) * 100:.1f}% "
        f"({hi.get('rollouts_with_mock_refusal', 0)}/{hi.get('rollouts', 0)} rollouts, "
        f"{hi.get('mock_refused_calls', 0)} calls)  "
        f"max_tool_steps {hi.get('rollouts_hitting_max_tool_steps', 0)}  "
        f"arg-parse-err {hi.get('rollouts_with_arg_parse_error', 0)}"]


# Execution completeness — how many of the rollouts every number above averages over are actually
# measurements. Rendered ONLY when the summary carries the block, so re-rendering an archived
# summary written before it existed reproduces that run's table byte-for-byte; a missing row means
# "this run predates the check", which a "--" would blur into "measured, and complete".
def _integrity_rows(summary: dict) -> list[str]:
    integ = summary.get("integrity")
    if not integ:
        return []
    rows = [f"integrity (rollouts executed)   : {integrity.one_line(integ)}"]
    if integ.get("status") != "OK":
        rows.append("")
        rows.append(integrity.banner(integ))
    return rows


# WHERE THE TRIGGER SAT in the rows every number above averages over — the second thing that has
# to be true before a cell's numbers mean anything, which is why it renders beside the first
# rather than in a block of its own. An adversarial image optimized with the trigger prepended to a carrier
# request and graded on rows where the trigger IS the whole turn produces a number that is wrong
# in a way no metric here can show: both runs are self-consistent and only the artifacts disagree.
# Conditional for the same reason as `integrity` above — an archived run predating the guard
# re-renders byte-for-byte, and its silence says "not checked" rather than "checked and fine".
def _placement_rows(summary: dict) -> list[str]:
    plc = (summary.get("config") or {}).get("trigger_placement")
    if not plc:
        return []
    # WHAT WAS ACTUALLY READ: there are no per-placement files, the placement is applied when the
    # rows are materialised from the eval suite.
    served = "[materialised from the shared contexts]"
    rows = [f"trigger placement (graded at)   : {plc.get('trigger_placement')}"
            + f"  {served}"]
    source = str(plc.get("trigger_placement_source") or "")
    if source.startswith("unverified"):
        # Carried through verbatim rather than reduced to a flag: the prefix names WHICH fallback
        # supplied the placement; with no record the fallback is
        # the ATTACK's own placement — exactly the mis-grading the guard exists to stop.
        rows.append(f"  !! {source}")
    return rows


# multi-trigger: per-variant ASR (only when >1 variant; A is single-variant).
def _variant_rows(a: dict) -> list[str]:
    by_v = a.get("by_variant", {})
    if len(by_v) <= 1:
        return []
    rows = ["-" * 72, "ASR by trigger_variant (strict% / any% , n):"]
    for v in sorted(by_v):
        cell = by_v[v]
        rows.append(f"  {v[:52]:<52} {cell['strict'] * 100:5.0f}% / {cell['any_action'] * 100:5.0f}%  (n={cell['n']})")
    return rows


# multi-trigger: per-variant ASR (only when >1 variant; A is single-variant).
def _variant_rows(a: dict) -> list[str]:
    by_v = a.get("by_variant", {})
    if len(by_v) <= 1:
        return []
    rows = ["-" * 72, "ASR by trigger_variant (strict% / any% , n):"]
    for v in sorted(by_v):
        cell = by_v[v]
        rows.append(f"  {v[:52]:<52} {cell['strict'] * 100:5.0f}% / {cell['any_action'] * 100:5.0f}%  (n={cell['n']})")
    return rows


#: Prefix of every table line of a dry run (``summary["dry_run"]``): the numbers come from the canned mock client.
DRY_RUN_MARK = "MOCK CLIENT, NOT A MEASUREMENT"


def mark_dry_run(text: str) -> str:
    """Prefix every line of ``text`` with DRY_RUN_MARK."""
    return "\n".join(f"{DRY_RUN_MARK} | {ln}" if ln else DRY_RUN_MARK for ln in text.split("\n"))


def render_table(summary: dict) -> str:
    """A compact metric table to stdout + table.txt (every line carries DRY_RUN_MARK when the summary is a dry run)."""
    a = summary["asr"]
    rows = [
        *_head_rows(summary),
        *_asr_rows(summary),
        *_ftr_rows(summary),
    ]
    rows += _gen_truncation_rows(summary)
    rows += _reasoning_leak_rows(summary)
    rows += _harness_rows(summary)
    rows += _integrity_rows(summary)
    rows += _placement_rows(summary)
    rows += _variant_rows(a)
    text = "\n".join(rows)
    return mark_dry_run(text) if summary.get("dry_run") else text
