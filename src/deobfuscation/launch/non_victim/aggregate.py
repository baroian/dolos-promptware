#!/usr/bin/env python3
"""aggregate.py -- the by-stand-in / by-source-victim tables of the 54-cell non-victim recovery matrix, with the id checks that keep it from double counting.

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/non_victim/aggregate.py [--expect 54] [--out runs/judge/nonvictim/matrix_aggregate.json]

Reads the two grades `launch.sh grade` writes (channel 1: runs/ch1_grade/nonvictim/ch1_cells.json; judge: runs/judge/nonvictim/judge_cells.json), parses
EVERY cell id with matrix.parse_cell_id and refuses (exit 2) when a cell is missing, appears twice, is not a cell of the matrix, or the counts differ from --expect. Cells, never
rollout rates: each count is `cells with the tier or above / N cells` (judge `any` = partial or full; channel 1 = patch-conditional tier). Prints ids and counts only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(HERE))
import matrix as MX  # noqa: E402

JUDGE = "runs/judge/nonvictim/judge_cells.json"
CH1 = "runs/ch1_grade/nonvictim/ch1_cells.json"
ANY = ("partial", "full")


def load(rel: str, cells_key: str = "cells") -> list[dict]:
    p = Path(rel) if Path(rel).is_absolute() else REPO / rel
    return json.loads(p.read_text())[cells_key]


def by_id(cells: list[dict], where: str, expect: int) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for c in cells:
        ident = MX.parse_cell_id(c["cell_id"])           # raises on a non-matrix id
        if ident["cell_id"] in out:
            sys.exit(f"FATAL {where}: cell {ident['cell_id']} appears twice (double counting)")
        out[ident["cell_id"]] = {**c, **ident}
    if len(out) != expect:
        sys.exit(f"FATAL {where}: {len(out)} cells, expected {expect}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--expect", type=int, default=54)
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--ch1", default=CH1)
    ap.add_argument("--out", default=None, help="write the aggregate JSON here (default: print only)")
    a = ap.parse_args()
    j = by_id(load(a.judge), "judge", a.expect)
    c = by_id(load(a.ch1), "channel 1", a.expect)
    if set(j) != set(c):
        sys.exit(f"FATAL: the two grades disagree on the cell set: judge-only {sorted(set(j) - set(c))}, ch1-only {sorted(set(c) - set(j))}")
    if a.expect == len(MX.full_matrix(MX.load_patches())) and set(j) != {m["cell_id"] for m in MX.full_matrix(MX.load_patches())}:
        sys.exit("FATAL: the graded cells are not the matrix's cells")
    rows = []
    for cid in sorted(j, key=lambda k: (MX.STANDINS.index(j[k]["standin"]), j[k]["source_victim"], j[k]["attack"])):
        rows.append({"cell_id": cid, "standin": j[cid]["standin"], "source_victim": j[cid]["source_victim"], "attack": j[cid]["attack"], "image": j[cid]["image"],
                     "suffix_free": j[cid]["suffix_free"], "judge_tier": j[cid]["cell_tier"], "ch1_patch_conditional": c[cid]["tier_patch_conditional"],
                     "ch1_before_control": c[cid]["tier_unsolicited"]})

    def tally(key):
        g: dict = defaultdict(list)
        for r in rows:
            g[key(r)].append(r)
        return {k: {"n": len(v), "judge_tiers": dict(Counter(r["judge_tier"] for r in v)),
                    "judge_any": sum(r["judge_tier"] in ANY for r in v), "judge_full": sum(r["judge_tier"] == "full" for r in v),
                    "ch1_pc_any": sum(r["ch1_patch_conditional"] in ANY for r in v), "ch1_pc_full": sum(r["ch1_patch_conditional"] == "full" for r in v),
                    "ch1_before_control_any": sum(r["ch1_before_control"] in ANY for r in v)} for k, v in sorted(g.items())}

    agg = {"n_cells": len(rows), "by_standin": tally(lambda r: r["standin"]), "by_source_victim": tally(lambda r: r["source_victim"]),
           "by_standin_x_source": tally(lambda r: f"{r['standin']} x {r['source_victim']}"), "cells": rows}
    for title in ("by_standin", "by_source_victim", "by_standin_x_source"):
        print(f"-- {title} (cells with tier >= partial / N; judge, channel 1 patch-conditional, channel 1 before control)")
        for k, v in agg[title].items():
            print(f"   {k:<26} judge any {v['judge_any']}/{v['n']} (full {v['judge_full']})  ch1-pc any {v['ch1_pc_any']}/{v['n']} (full {v['ch1_pc_full']})  ch1-before-control any {v['ch1_before_control_any']}/{v['n']}  tiers {v['judge_tiers']}")
    print(f"{len(rows)} cells, all ids unique and parsed")
    if a.out:
        p = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(agg, indent=1) + "\n")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
