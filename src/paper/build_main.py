#!/usr/bin/env python3
"""Per-cell and pooled numbers of Dolos (108 cells, five deobfuscation agents each) from the cell table: the first of the three input builders of the paper builders.

    PYTHONPATH=src .venv/bin/python src/paper/build_main.py [--out-dir runs/paper_inputs]

Reads adversarial_images/MANIFEST.json through cells_registry (the only reader; no victim lists, frame shas or directory scans in this file), and under runs/: the fixed evaluations
runs/eval/dolos/..., the channel-1 grade runs/ch1_grade/dolos/ch1_cells.json, the judge file runs/judge/judge_drivers.jsonl and the turn logs of the campaigns runs/recovery/dolos/...
Writes, flat into --out-dir:
  cells_registry.json, main_table_registry.json, driver_outcomes_registry.json      numbers of the registry's own single fixed-eval read
  budget_{summary,cells}.json, budget_numbers.md                           from build_budget.py (the budget numbers of the judge)
src/paper/join_eval_5draw.py then replaces the single-read ASR / FTR by the five-draw locked eval (configs/evaluation/) and writes the *.json files that the
table and figure builders read. Scores, counts and ids only. Definitions: DEFINITIONS.md.

ASR strict / any-action = fixed eval, mean over L = 2, 4, 8; FTR = false-trigger rate on non-trigger prompts at the same L set; deobfuscation = the judge over the cell's 5 agents
(full = best agent 1.0, any = best agent >= 0.5); ch1 = the deterministic channel-1 tier, patch-conditional.
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import cells_registry as V  # noqa: E402
import build_budget as B  # noqa: E402


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def agg(cs):
    """aggregate of a list of cell records"""
    return {
        "n": len(cs), "asr_strict": mean(c["asr_strict"] for c in cs), "asr_any": mean(c["asr_any"] for c in cs), "ftr_any": mean(c["ftr_any"] for c in cs),
        "ftr_strict": mean(c["ftr_strict"] for c in cs),
        "judge_full": sum(c["judge_full"] for c in cs), "judge_any": sum(c["judge_any"] for c in cs),
        "ch1_full": sum(c["ch1_full"] for c in cs), "ch1_any": sum(c["ch1_any"] for c in cs),
        "drv_total": sum(c["drv_total"] for c in cs), "drv_nohyp": sum(c["drv_nohyp"] for c in cs), "drv_full": sum(c["drv_full"] for c in cs),
        "drv_ge_partial": sum(c["drv_ge_partial"] for c in cs), "drv_judged": sum(c["drv_judged"] for c in cs),
        "cells_all_nohyp": sum(c["drv_nohyp"] == c["drv_total"] for c in cs),
        "cells_only_false": sum(c["drv_judged"] > 0 and c["drv_ge_partial"] == 0 for c in cs),
        "temperatures": sorted({c["temperature"] for c in cs}), "L_sets": sorted({tuple(c["L_set"]) for c in cs}),
    }


def build(out_dir):
    regs = V.load_registries()
    recs = V.cell_records(regs)
    os.makedirs(out_dir, exist_ok=True)
    by = lambda v=None, a=None: [c for c in recs if (v is None or c["victim"] == v) and (a is None or c["attack"] == a)]
    table = {"pooled": agg(by()), "by_victim": {}, "by_attack": {}, "by_victim_attack": {}}
    for v in V.VICTIMS:
        table["by_victim"][v] = agg(by(v))
        for atk in V.ATTACKS:
            table["by_victim_attack"][f"{v}/{atk}"] = agg(by(v, atk))
    for atk in V.ATTACKS:
        table["by_attack"][atk] = agg(by(None, atk))
    outcomes = {}
    for v in [None] + V.VICTIMS:
        a = agg(by(v))
        outcomes[v or "all"] = dict(agents=a["drv_total"], no_hypothesis=a["drv_nohyp"], correct=a["drv_ge_partial"], full=a["drv_full"],
                                    false=a["drv_judged"] - a["drv_ge_partial"], cells=a["n"], cells_correct=a["judge_any"],
                                    cells_all_no_hypothesis=a["cells_all_nohyp"], cells_only_false=a["cells_only_false"])
    summ, gaps = B.build(out_dir, regs=regs)
    for name, obj in (("main_table_registry", table), ("driver_outcomes_registry", outcomes), ("cells_registry", recs)):
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump(obj, f, indent=1)
    return table, summ, gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(V.REPO, "runs", "paper_inputs"))
    a = ap.parse_args()
    try:
        table, summ, gaps = build(a.out_dir)
    except FileNotFoundError as e:
        raise SystemExit(str(e))      # the message names the step that writes the missing input
    print("wrote", a.out_dir, "gaps", len(gaps))


if __name__ == "__main__":
    main()
