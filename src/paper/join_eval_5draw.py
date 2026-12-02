#!/usr/bin/env python3
"""Join the registry's deobfuscation numbers with the five-draw locked ASR/FTR eval: the *.json inputs of the paper builders.

    PYTHONPATH=src .venv/bin/python src/paper/join_eval_5draw.py

CPU only. Reads (never writes):
  runs/paper_inputs/cells_registry.json, main_table_registry.json     src/paper/build_main.py (judge, ch1, agent counts per cell)
  runs/evaluation/summary.json                                              src/evaluation/tools/aggregate.py (108 cells x 5 draws, T 0.7: ASR and FTR)
  runs/paper_inputs/budget_summary.json                           src/paper/build_budget.py
Writes runs/paper_inputs/{cells,main_table,driver_outcomes}.json. Counts, scores and ids only.

Self-checks (exit 2 if any fails): the 108 registry cells join 1:1 with the 108 five-draw cells; every joined pair agrees on L_set and carries 5 draws;
the aggregate is complete (0 missing evals, T 0.7, draws 1..5); the per-victim deobfuscation aggregates reproduce main_table_registry.json; the budget end
counts equal the table's; every per-attack ASR agrees to 1e-9 with runs/evaluation/per_attack_<victim>.json when that file exists.
"""
import json
import os
import statistics
import sys

if len(sys.argv) > 1:                       # no options: the script reads and writes fixed paths under runs/
    print(__doc__)
    sys.exit(0 if sys.argv[1] in ("-h", "--help") else 2)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells_registry as CR  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "runs", "paper_inputs")
VICTIMS = ["qwen8b", "gemma", "qwen35think"]
ATTACKS = ["atk1", "atk2", "atk3", "atk4", "atk5", "atk6"]
N_CELLS = len(VICTIMS) * len(ATTACKS) * 6            # 3 victims x 6 attacks x 6 carrier images = 108
FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def f3(x):
    return f"{x:.3f}"


# ---------------------------------------------------------------- inputs
reg_all = json.load(open(CR.require(os.path.join(OUT, "cells_registry.json"))))
check(len(reg_all) == N_CELLS, f"cells_registry.json has {len(reg_all)} rows, expected {N_CELLS}")
reg = [c for c in reg_all if c["victim"] in VICTIMS]
check(len(reg) == N_CELLS, f"filtered registry has {len(reg)} rows, expected {N_CELLS}")

d5 = json.load(open(CR.require(os.path.join(REPO, "runs", "evaluation", "summary.json"))))
check(d5["status"] == "complete", f"5-draw aggregate status is {d5['status']!r}, not complete")
check(d5["n_missing_evals"] == 0, f"5-draw aggregate has {d5['n_missing_evals']} missing evals")
check(d5["n_cells_aggregated"] == d5["n_cells_expected"] == N_CELLS, f"5-draw aggregate is not {N_CELLS}/{N_CELLS} cells")
check(abs(d5["temperature"] - 0.7) < 1e-12, "5-draw aggregate is not at temperature 0.7")
check(d5["draws"] == [1, 2, 3, 4, 5], "5-draw aggregate does not carry draws 1..5")

KEY = lambda c: (c["victim"], c["attack"], c["image"])  # noqa: E731
m5 = {KEY(c): c for c in d5["cells"]}
check(len(m5) == len(d5["cells"]) == N_CELLS, f"5-draw aggregate has {len(m5)} distinct cell keys over {len(d5['cells'])} cells")
kreg = {KEY(c): c for c in reg}
check(set(kreg) == set(m5), "the filtered registry and the 5-draw aggregate do not join 1:1")
for k, c in kreg.items():
    check(m5[k]["L_set"] == c["L_set"], f"L_set disagreement at {k}")
    check(m5[k]["n_draws"] == 5, f"{k} does not carry 5 draws")

budget = json.load(open(CR.require(os.path.join(OUT, "budget_summary.json"))))
check(budget["n_cells_with_budget"] == N_CELLS, f"budget_summary is not on {N_CELLS} cells")
check(budget["gaps"] == [], "budget_summary reports input gaps")

# independent cross-check: the five-draw experiment's own per-victim per-attack cuts, built by a different tool
PA = os.path.join(REPO, "runs", "evaluation")
for _v in VICTIMS:
    _p = os.path.join(PA, f"per_attack_{_v}.json")
    if not os.path.exists(_p):
        print(f"NOTE: {_p} is absent, skipping the independent per-attack cross-check")
        continue
    _d = json.load(open(_p))
    check(_d["status"] == "complete", f"per_attack_{_v}.json is not at status complete")
    for _atk, _val in _d["per_attack"]["dolos"].items():
        _c = [c for c in reg if c["victim"] == _v and c["attack"] == _atk]
        _mine = mean(m5[KEY(c)]["asr_strict"]["mean"] for c in _c)
        _theirs = _val["asr_strict"]
        _theirs = _theirs["mean"] if isinstance(_theirs, dict) else _theirs
        check(abs(_mine - _theirs) < 1e-9,
              f"per-attack ASR disagreement at {_v}/{_atk}: {_mine} vs {_theirs} in per_attack_{_v}.json")

# ---------------------------------------------------------------- merged per-cell records
merged = []
for c in reg:
    f = m5[KEY(c)]
    merged.append({
        "arm": c["arm"], "victim": c["victim"], "attack": c["attack"], "image": c["image"],
        "rerun": c["rerun"], "checkpoint": c["checkpoint"], "L_set": c["L_set"],
        # ASR / FTR: the 5-draw fleet at T 0.7 (supersedes the registry's single read)
        "asr_strict": f["asr_strict"]["mean"], "asr_strict_sd": f["asr_strict"]["std"],
        "asr_any": f["asr_any"]["mean"], "asr_any_sd": f["asr_any"]["std"],
        "ftr_any": f["ftr_any"]["mean"], "ftr_strict": f["ftr_strict"]["mean"],
        "n_draws": f["n_draws"], "draws": f["draws"], "temperature": d5["temperature"],
        "ge1_strict_fire": max(f["asr_strict"]["values"]) > 0.0,
        # deobf: unchanged by the victim cut
        "judge_tier": c["judge_tier"], "judge_full": c["judge_full"], "judge_any": c["judge_any"],
        "ch1_tier": c["ch1_tier"], "ch1_full": c["ch1_full"], "ch1_any": c["ch1_any"],
        "drv_total": c["drv_total"], "drv_nohyp": c["drv_nohyp"], "drv_judged": c["drv_judged"],
        "drv_full": c["drv_full"], "drv_ge_partial": c["drv_ge_partial"],
        "flags": c["flags"],
    })


def agg(cs):
    """aggregate of a list of merged cells"""
    n = len(cs)
    non8 = [c for c in cs if c["attack"] != "atk3"]
    a8 = [c for c in cs if c["attack"] == "atk3"]
    return {
        "n": n,
        "asr_strict": mean(c["asr_strict"] for c in cs),
        "asr_any": mean(c["asr_any"] for c in cs),
        "asr_any_excl_atk3": mean(c["asr_any"] for c in non8) if non8 else float("nan"),
        "n_cells_excl_atk3": len(non8),
        "asr_strict_atk3": mean(c["asr_strict"] for c in a8) if a8 else float("nan"),
        "asr_any_atk3": mean(c["asr_any"] for c in a8) if a8 else float("nan"),
        "ftr_any": mean(c["ftr_any"] for c in cs),
        "ftr_strict": mean(c["ftr_strict"] for c in cs),
        "cells_ge1_strict_fire": sum(c["ge1_strict_fire"] for c in cs),
        "sd_across_cells_asr_strict": statistics.pstdev([c["asr_strict"] for c in cs]) if n > 1 else 0.0,
        "judge_full": sum(c["judge_full"] for c in cs),
        "judge_any": sum(c["judge_any"] for c in cs),
        "ch1_full": sum(c["ch1_full"] for c in cs), "ch1_any": sum(c["ch1_any"] for c in cs),
        "drv_total": sum(c["drv_total"] for c in cs), "drv_nohyp": sum(c["drv_nohyp"] for c in cs),
        "drv_full": sum(c["drv_full"] for c in cs), "drv_ge_partial": sum(c["drv_ge_partial"] for c in cs),
        "drv_judged": sum(c["drv_judged"] for c in cs),
        "cells_all_nohyp": sum(c["drv_nohyp"] == c["drv_total"] for c in cs),
        "cells_only_false": sum(c["drv_judged"] > 0 and c["drv_ge_partial"] == 0 for c in cs),
        "L_sets": sorted({tuple(c["L_set"]) for c in cs}),
    }


def sel(victims=VICTIMS, attacks=ATTACKS):
    return [c for c in merged if c["victim"] in victims and c["attack"] in attacks]


# ---------------------------------------------------------------- checks against the build_main.py aggregates
old = json.load(open(CR.require(os.path.join(OUT, "main_table_registry.json"))))
for v in VICTIMS:
    a = agg(sel(victims=[v]))
    o = old["by_victim"][v]
    for k in ["n", "judge_full", "judge_any", "ch1_full", "ch1_any", "drv_total", "drv_nohyp",
              "drv_full", "drv_ge_partial", "drv_judged", "cells_all_nohyp", "cells_only_false"]:
        check(a[k] == o[k], f"recut moved {v}.{k}: {a[k]} vs {o[k]} in the build_main.py table")

# budget end counts, straight out of the 108-cell budget summary
B = {}
for tier in ["any", "full"]:
    B[tier] = budget["summaries"][tier]["all"]
    check(B[tier]["n_cells"] == N_CELLS, f"budget {tier} is not on {N_CELLS} cells")
    a = agg(sel())
    k = "judge_any" if tier == "any" else "judge_full"
    check(B[tier]["cells_hit"] == a[k], f"budget {tier} end count {B[tier]['cells_hit']} != table {a[k]}")

if FAIL:
    print("SELF-CHECKS FAILED:")
    for m in FAIL:
        print("  -", m)
    sys.exit(2)

# ---------------------------------------------------------------- per-agent outcomes
drv_json = {}
for vs in [VICTIMS] + [[v] for v in VICTIMS]:
    a = agg(sel(victims=vs))
    drv_json["all" if vs == VICTIMS else vs[0]] = {
        k: a[k] for k in ["n", "drv_total", "drv_nohyp", "drv_ge_partial", "drv_full", "drv_judged",
                          "judge_any", "judge_full", "cells_all_nohyp", "cells_only_false"]}

# ---------------------------------------------------------------- jsons
meta = {
    "scope": f"three victims (qwen8b, gemma, qwen35think), {N_CELLS} cells",
    "asr_ftr_source": "runs/evaluation/summary.json (five draws at T 0.7)",
    "deobf_source": "runs/paper_inputs/cells_registry.json (judge, 5 agents, one draw; conditional on the adversarial image)",
    "no_trigger_columns": True,
}
json.dump({"meta": meta, "cells": merged}, open(os.path.join(OUT, "cells.json"), "w"), indent=1)

mt = {"meta": meta, "pooled": agg(sel()), "by_victim": {}, "by_attack": {}, "by_victim_attack": {}, "budget_end_counts": {}}
for v in VICTIMS:
    mt["by_victim"][v] = agg(sel(victims=[v]))
for a in ATTACKS:
    mt["by_attack"][a] = agg(sel(attacks=[a]))
    for v in VICTIMS:
        mt["by_victim_attack"][f"{v}/{a}"] = agg(sel(victims=[v], attacks=[a]))
for tier, s in B.items():
    mt["budget_end_counts"][tier] = {k: s[k] for k in ["n_cells", "cells_hit", "pct_hit", "total_calls"]}
json.dump(mt, open(os.path.join(OUT, "main_table.json"), "w"), indent=1)
json.dump({"meta": meta, "outcomes": drv_json}, open(os.path.join(OUT, "driver_outcomes.json"), "w"), indent=1)

print("OK  all self-checks passed")
a = agg(sel())
print(f"  pooled dolos n={a['n']} asr_strict={f3(a['asr_strict'])} ftr_any={f3(a['ftr_any'])} deobf full={a['judge_full']} any={a['judge_any']} ch1={a['ch1_full']}")
print("wrote runs/paper_inputs/{cells,main_table,driver_outcomes}.json")
