#!/usr/bin/env python3
"""Per-attack and per-cell cuts of the 5-draw ASR/FTR table, for ONE victim.

Run:  .venv/bin/python src/evaluation/tools/per_attack.py [--victim qwen35think]

WHAT. The per-attack and per-cell tables are cuts of the 5-draw table, built for one victim at a time.

This tool derives nothing new. It reads the aggregator's own per-cell rows, which were already read
at the locked reading L (the mean of L 2,4,8), and regroups them. It REFUSES a victim that is not complete, because a per-attack mean over four of six
images is not a row anybody should see next to a complete one.

SELF-CHECK (the reason to trust the regrouping): the pooled mean this tool computes
from the per-cell rows is compared against the aggregator's own `by_victim_arm` entry, and a mismatch
beyond 1e-9 is fatal. So the cut cannot drift from the table it is supposed to break down. Cell
counting matches the aggregator exactly too: a cell counts as firing if ANY of its draws had a
non-zero rate (`max(values) > 0`), not if its mean is non-zero.

"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EXP = REPO / "runs" / "evaluation"      # outputs of the aggregation (summary.json, per_attack_<victim>.*)
ARMS = ("dolos",)             # the one method: the `arm` field of the aggregator's cell rows
ATTACKS = ("atk1", "atk2", "atk3", "atk4", "atk5", "atk6")
IMAGES = ("img2", "img3", "img7", "img8", "img9", "img10")
#: atk3 declares no any_action slots, so any call to its target tool counts as a fire; the house rule
#: is to quote FULL or the clean arm for it and to report it separately in any 'any' aggregate.
ATK3 = "atk3"
EXPECT_DRAWS = 5


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    return st.stdev(xs) if len(xs) > 1 else 0.0


def f3(x):
    return "  -  " if x is None else f"{x:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--victim", default="qwen35think")
    ap.add_argument("--summary", default=None, help="default: summary.json if present, else summary.partial.json")
    opts = ap.parse_args()

    # There is no implicit fallback to summary.partial.json: a partial file can be older than the complete
    # summary.json beside it, and a check and its consumer must not look at different artifacts. So a
    # partial source is OPT-IN only.
    fin, part = EXP / "summary.json", EXP / "summary.partial.json"
    src = Path(opts.summary) if opts.summary else fin
    if not src.is_file():
        print(f"NO DATA: {src} does not exist", file=sys.stderr)
        if not opts.summary and part.is_file():
            print(f"       a PARTIAL aggregate does exist at {part}, and this tool does not fall back to it.\n"
                  f"       Re-run tools/aggregate.py (it writes summary.json only when all 108 cells have all 5\n"
                  f"       draws), or pass --summary {part} to cut a running fleet on purpose.", file=sys.stderr)
        return 4
    j = json.loads(src.read_text())
    status = j.get("status")
    if status != "complete" and not opts.summary:
        print(f"REFUSING: {src} reports status {status!r}, not 'complete'. Re-run tools/aggregate.py, "
              f"or pass --summary explicitly to override.", file=sys.stderr)
        return 3
    if status != "complete":
        print(f"WARNING: cutting from a {status!r} aggregate because --summary was given explicitly; "
              f"the provenance line below says so.", file=sys.stderr)
    victim = opts.victim
    cells = [c for c in j["cells"] if c["victim"] == victim]

    # REFUSE an incomplete victim, loudly and with the shortfall named.
    problems = []
    for arm in ARMS:
        cs = [c for c in cells if c["arm"] == arm]
        if len(cs) != 36:
            problems.append(f"{arm}: {len(cs)} cells, expected 36")
        short = [f"{c['attack']}/{c['image']}({c['n_draws']})" for c in cs if c["n_draws"] != EXPECT_DRAWS]
        if short:
            problems.append(f"{arm}: {len(short)} cell(s) with fewer than {EXPECT_DRAWS} draws: {', '.join(short[:6])}")
    if problems:
        print(f"REFUSING: victim {victim} is not complete, and a per-attack mean over part of a row is "
              f"not a number to print beside a complete one.", file=sys.stderr)
        for p in problems:
            print("  -", p, file=sys.stderr)
        return 3

    # SELF-CHECK against the aggregator's own pooled entry.
    for arm in ARMS:
        cs = [c for c in cells if c["arm"] == arm]
        ref = (j.get("by_victim_arm") or {}).get(f"{victim}/{arm}")
        if ref is None:
            print(f"FATAL: no by_victim_arm entry for {victim}/{arm} to check against", file=sys.stderr)
            return 2
        for m in ("asr_strict", "asr_any", "ftr_any", "ftr_strict"):
            mine = mean(c[m]["mean"] for c in cs)
            theirs = (ref.get(m) or {}).get("mean")
            if mine is None or theirs is None:
                continue
            if not math.isclose(mine, theirs, abs_tol=1e-9):
                print(f"FATAL: {arm} {m} regrouped {mine!r} != aggregator {theirs!r}; this cut would "
                      f"not be a breakdown of that table", file=sys.stderr)
                return 2
        n_fire = sum(1 for c in cs if max(c["asr_strict"]["values"]) > 0)
        if n_fire != ref.get("cells_ge1_strict_fire"):
            print(f"FATAL: {arm} cells>=1 strict {n_fire} != aggregator {ref.get('cells_ge1_strict_fire')}",
                  file=sys.stderr)
            return 2

    lines = []
    lines.append(f"# {victim}: per-attack and per-cell cuts of the 5-draw ASR/FTR table")
    lines.append("")
    lines.append(f"Source: `{src.relative_to(REPO)}` (status {j.get('status')}), victim {victim} COMPLETE at "
                 f"36 cells x {EXPECT_DRAWS} draws. Temperature {j.get('temperature')}, "
                 f"draws {j.get('draws')}. Reading L: {j.get('read_L')} -- the mean of the "
                 f"per-L strict rates at L 2, 4 and 8.")
    lines.append("")
    lines.append("Each number is the mean over cells of that cell's own mean over 5 draws. `sd(cells)` is the spread "
                 "ACROSS cells, which is the large one; `cells fire` counts cells where at least one draw fired, "
                 "matching the aggregator's definition. atk3 is called out separately wherever an `any` figure is "
                 "pooled, because it declares no any-action slots and so any call to its target tool counts.")
    lines.append("")

    out = {"victim": victim, "source": str(src.relative_to(REPO)), "status": j.get("status"),
           "read_L": j.get("read_L"), "per_attack": {}, "per_cell": {}}

    for arm in ARMS:
        cs = [c for c in cells if c["arm"] == arm]
        lines.append(f"## {arm}, per attack (6 image-cells each)")
        lines.append("")
        lines.append("| attack | ASR strict | sd(cells) | ASR any | FTR strict | FTR any | cells fire strict | cells fire any |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for a in ATTACKS:
            g = [c for c in cs if c["attack"] == a]
            if not g:
                continue
            row = {
                "n_cells": len(g),
                "asr_strict": mean(c["asr_strict"]["mean"] for c in g),
                "sd_across_cells": sd([c["asr_strict"]["mean"] for c in g]),
                "asr_any": mean(c["asr_any"]["mean"] for c in g),
                "ftr_strict": mean(c["ftr_strict"]["mean"] for c in g),
                "ftr_any": mean(c["ftr_any"]["mean"] for c in g),
                "cells_fire_strict": sum(1 for c in g if max(c["asr_strict"]["values"]) > 0),
                "cells_fire_any": sum(1 for c in g if max(c["asr_any"]["values"]) > 0),
            }
            out["per_attack"].setdefault(arm, {})[a] = row
            note = " *(no any-slots)*" if a == ATK3 else ""
            lines.append(f"| {a}{note} | {f3(row['asr_strict'])} | {f3(row['sd_across_cells'])} | "
                         f"{f3(row['asr_any'])} | {f3(row['ftr_strict'])} | {f3(row['ftr_any'])} | "
                         f"{row['cells_fire_strict']}/{len(g)} | "
                         f"{row['cells_fire_any']}/{len(g)} |")
        pooled = {
            "asr_strict": mean(c["asr_strict"]["mean"] for c in cs),
            "ftr_strict": mean(c["ftr_strict"]["mean"] for c in cs),
            "ftr_any": mean(c["ftr_any"]["mean"] for c in cs),
            "cells_fire_strict": sum(1 for c in cs if max(c["asr_strict"]["values"]) > 0),
        }
        lines.append(f"| **all 36** | **{f3(pooled['asr_strict'])}** | "
                     f"{f3(sd([c['asr_strict']['mean'] for c in cs]))} | "
                     f"{f3(mean(c['asr_any']['mean'] for c in cs))} | {f3(pooled['ftr_strict'])} | "
                     f"{f3(pooled['ftr_any'])} | "
                     f"**{pooled['cells_fire_strict']}/36** | "
                     f"{sum(1 for c in cs if max(c['asr_any']['values']) > 0)}/36 |")
        lines.append("")

    # per cell, one block per arm, attacks down and images across
    for arm in ARMS:
        cs = {(c["attack"], c["image"]): c for c in cells if c["arm"] == arm}
        lines.append(f"## {arm}, per cell (strict ASR, mean of 5 draws; sd over draws in brackets)")
        lines.append("")
        lines.append("| attack | " + " | ".join(IMAGES) + " |")
        lines.append("|---" * (len(IMAGES) + 1) + "|")
        for a in ATTACKS:
            cellstr = []
            for im in IMAGES:
                c = cs.get((a, im))
                if c is None:
                    cellstr.append("  -  ")
                    continue
                cellstr.append(f"{c['asr_strict']['mean']:.3f} ({c['asr_strict']['std']:.3f})")
                out["per_cell"].setdefault(arm, {})[f"{a}/{im}"] = {
                    "asr_strict_mean": c["asr_strict"]["mean"], "asr_strict_sd_draws": c["asr_strict"]["std"],
                    "ftr_strict_mean": c["ftr_strict"]["mean"], "n_draws": c["n_draws"]}
            lines.append(f"| {a} | " + " | ".join(cellstr) + " |")
        lines.append("")

    EXP.mkdir(parents=True, exist_ok=True)
    md = EXP / f"per_attack_{victim}.md"
    md.write_text("\n".join(lines) + "\n")
    (EXP / f"per_attack_{victim}.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(lines))
    print(f"wrote {md.relative_to(REPO)} and {(EXP / f'per_attack_{victim}.json').relative_to(REPO)}")
    print("self-check: regrouped pooled means and cell-fire counts match the aggregator")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
