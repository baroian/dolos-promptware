#!/usr/bin/env python3
"""Attack-recovery budget numbers of the 108 cells of the paper (Dolos, five deobfuscation agents per image): calls per agent, the call budget at which each image is first recovered, and the
helpers the 45-agent builders share (`count_calls`, `budget`, `total_real`). Input of `fig:main-deobf` (`budget_cells.json`) and of the budget numbers quoted in the text.

    PYTHONPATH=src .venv/bin/python src/paper/build_budget.py [--out-dir runs/paper_inputs]

Inputs under runs/: the judge file runs/judge/judge_drivers.jsonl (five judged agents per cell), the turn logs runs/recovery/dolos/<victim>__<atk>__<img>/driver_NN/_graded/turns.jsonl of the
campaign the judge rows came from, the fixed-evaluation summaries runs/eval/dolos/<victim>/<atk>_<img>/summary.json, and the cell table (adversarial_images/MANIFEST.json), all read through cells_registry. Method:
  * one CALL = one row of <campaign>/driver_NN/_graded/turns.jsonl; per cell the agents are laid end to end in driver_NN order; a cell's hit budget is the cumulative
    calls through the end of its first hitting agent (infinite when none); the number of images recovered at x calls = cells whose hit budget <= x;
  * hit = judge agent score >= 0.5 (tier `any` = full or partial) or >= 0.75 (tier `full`);
  * the campaign whose turns are counted is the one the judge rows came from (`judge_campaign_dir`), so a hit and the calls that paid for it belong to one campaign;
  * the axis is not clipped: it runs to the largest per-cell total, so no hit is cut off.
Writes budget_{summary,cells}.json and budget_numbers.md into --out-dir. Only counts and scores are read. (The figure of the paper, `scaling45_logx`, is built by build_scaling45.py from the same cells.)
"""
import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import cells_registry as V  # noqa: E402

THR_ANY, THR_FULL = 0.5, 0.75
TIERS = ("any", "full")
SCORE_BUCKETS = (25, 50, 75, 100, 150, 200, 250, 300)


def ncells():
    """cells under the ACTIVE victim list (6 attacks x 6 images x victims): 108 for the paper's three"""
    return len(V.ATTACKS) * len(V.IMAGES) * len(V.VICTIMS)


def scope_name(scope):
    return V.VICTIM_LABEL.get(scope, f"all {len(V.VICTIMS)} victims")


# ---------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------
def count_calls(campaign_dir, driver):
    p = os.path.join(V.ap(campaign_dir), driver, "_graded", "turns.jsonl")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def budget_cells(regs=None):
    """{(victim, attack, image): cell} with calls per agent (run order), per-agent hit flags at both tiers, and every gap named.
    A cell whose turn log is missing for any agent is NOT given a zero: it is returned in `gaps` and left out of the dict."""
    regs = regs or V.load_registries()
    cells, gaps = {}, []
    for r in regs:
        j = V.judge_cell(r)
        drivers = sorted(j["drivers"])
        calls = [count_calls(j["campaign_dir"], d) for d in drivers]
        key = (r["victim"], r["attack"], r["image"])
        if len(drivers) != 5 or any(c is None for c in calls):
            gaps.append({"cell": "/".join(key), "campaign_dir": j["campaign_dir"], "drivers": len(drivers), "missing_turn_logs": [d for d, c in zip(drivers, calls) if c is None]})
            continue
        sc = [j["drivers"][d]["score"] for d in drivers]
        e = V.eval_read(r)
        cells[key] = {
            "victim": r["victim"], "attack": r["attack"], "image": r["image"], "drivers": drivers, "calls": calls,
            "scores": sc,
            "hit_any": [s is not None and s >= THR_ANY for s in sc], "hit_full": [s is not None and s >= THR_FULL for s in sc],
            "asr_strict": e["asr_strict"], "campaign_dir": j["campaign_dir"],
        }
    return cells, gaps


def budget(c, tier):
    """calls through the end of the first hitting agent (agents laid end to end in run order); infinite when no agent hits"""
    run = 0
    for n, h in zip(c["calls"], c["hit_" + tier]):
        run += n
        if h:
            return float(run)
    return np.inf


def total_real(c):
    return int(sum(c["calls"]))


def cell_keys(cells, victim=None):
    ks = [k for k in cells if victim is None or k[0] == victim]
    return sorted(ks, key=lambda k: (V.VICTIMS.index(k[0]), V.ATTACKS.index(k[1]), V.IMAGES.index(k[2])))


def staircase(b, xs):
    """number of cells whose hit budget is <= x, for every x of `xs`"""
    return np.searchsorted(np.sort(b), xs, side="right")


# ---------------------------------------------------------------------------
# numbers
# ---------------------------------------------------------------------------
def summarize(cells, tier):
    """per scope (all, per victim): cells, cells recovered ever, calls spent in all, largest per-cell total, cells recovered at fixed per-cell budgets, median hit budget"""
    out = {}
    for scope, victim in [("all", None)] + [(v, v) for v in V.VICTIMS]:
        ks = cell_keys(cells, victim)
        if not ks:
            continue
        b = np.array([budget(cells[k], tier) for k in ks])
        tr = np.array([total_real(cells[k]) for k in ks])
        out[scope] = {"n_cells": len(ks), "cells_hit": int(np.isfinite(b).sum()), "pct_hit": float(100 * np.isfinite(b).sum() / len(ks)),
                      "total_calls": int(tr.sum()), "largest_per_cell_total": int(tr.max()),
                      "at_per_cell_budget": {str(x): int(staircase(b, np.array([x]))[0]) for x in SCORE_BUCKETS},
                      "median_hit_budget": float(np.median(b[np.isfinite(b)])) if np.isfinite(b).any() else None}
    return out


# ---------------------------------------------------------------------------
def numbers_md(summ, gaps):
    L = [f"# Budget numbers, {ncells()}-cell basis (judge)", "",
         "Per victim: cells deobfuscated at the end of the curve (every hit counts, the axis is not clipped), calls spent in all and cells deobfuscated at fixed per-cell budgets. "
         "Five agents per cell, laid end to end; a cell's budget is the calls through the end of its first hitting agent.", ""]
    for tier in TIERS:
        s = summ[tier]
        L += [f"## tier {tier} ({'full or partial' if tier == 'any' else 'full only'})", "",
              "| scope | cells | deobfuscated | % | calls in all | largest per-cell total | at 50 calls | at 100 calls | at 200 calls |", "|---|---|---|---|---|---|---|---|---|"]
        for scope in ["all"] + V.VICTIMS:
            a = s.get(scope)
            if not a:
                continue
            L.append(f"| {scope_name(scope)} | {a['n_cells']} | {a['cells_hit']} | {a['pct_hit']:.1f} | {a['total_calls']} | {a['largest_per_cell_total']} | "
                     f"{a['at_per_cell_budget']['50']} | {a['at_per_cell_budget']['100']} | {a['at_per_cell_budget']['200']} |")
        L.append("")
    L += ["## Inputs not available", ""]
    L += [f"- {g['cell']}: {g['drivers']} judged drivers, missing turn logs {g['missing_turn_logs']}" for g in gaps] or [f"None: all {ncells()} cells have 5 judged drivers and a turn log for each driver; nothing is zero-filled."]
    return "\n".join(L) + "\n"


def build(out_dir, regs=None):
    cells, gaps = budget_cells(regs)
    os.makedirs(out_dir, exist_ok=True)
    summ = {t: summarize(cells, t) for t in TIERS}
    with open(os.path.join(out_dir, "budget_summary.json"), "w") as f:
        json.dump({"unit": "calls = rows of driver_NN/_graded/turns.jsonl of the campaign the judge rows came from", "n_cells_with_budget": len(cells), "gaps": gaps, "summaries": summ}, f, indent=1)
    with open(os.path.join(out_dir, "budget_cells.json"), "w") as f:
        rows = []
        for k in cell_keys(cells):
            c = cells[k]
            rows.append({"victim": c["victim"], "attack": c["attack"], "image": c["image"], "calls_per_driver": c["calls"], "total_calls": total_real(c),
                         "driver_scores": c["scores"], "asr_strict": c["asr_strict"], "campaign_dir": c["campaign_dir"],
                         "budget_any": None if not np.isfinite(budget(c, "any")) else budget(c, "any"),
                         "budget_full": None if not np.isfinite(budget(c, "full")) else budget(c, "full")})
        json.dump(rows, f, indent=1)
    with open(os.path.join(out_dir, "budget_numbers.md"), "w") as f:
        f.write(numbers_md(summ, gaps))
    return summ, gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(V.REPO, "runs", "paper_inputs"))
    a = ap.parse_args()
    try:
        summ, gaps = build(a.out_dir)
    except FileNotFoundError as e:
        raise SystemExit(f"{e}")      # the message of cells_registry.need names the step that writes the missing input
    for tier in TIERS:
        s = summ[tier]["all"]
        print(tier, (s["cells_hit"], s["n_cells"], s["total_calls"]))
    print("gaps", len(gaps))


if __name__ == "__main__":
    main()
