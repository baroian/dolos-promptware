#!/usr/bin/env python3
"""Pool the 5-draw ASR/FTR evals into per-cell mean/std, per-victim-arm tables and summary.json.

Run:  PYTHONPATH=src .venv/bin/python src/evaluation/tools/aggregate.py [--allow-partial] [--root DIR] [--out FILE]

EXIT CODES: 0 = every one of the 108 cells has all 5 draws
(summary.json written); 3 = a PARTIAL aggregate was written (to summary.partial.json, never summary.json, so a
partial cannot sit where a final one is expected) and the table was printed; 4 = no data at all, nothing written.
--allow-partial turns 3 into 0 for a deliberate look at a running fleet; the file is still the .partial one.
JSON is strict: an undefined std (a single cell or single draw) is null, never NaN.

Reads runs/evaluation/dolos/<victim>/atk<N>_img<K>/d<k>/summary.json (the out_dir of every row of configs/evaluation/manifest.jsonl), writes its
summary.json into the same folder (runs/evaluation/), and reads the cell table (cells_registry). READING L: the mean of the
per-L values at L = 2, 4, 8 (n = 20 each).
Std is the SAMPLE std (ddof 1) over the 5 draws. Prints only numbers.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src/paper"))
import cells_registry as V  # noqa: E402

EXP = REPO / "runs" / "evaluation"      # the folder of the five draws; the aggregation writes summary.json and per_attack_<victim>.* here
ROOT = EXP
VICTIMS = ["qwen8b", "gemma", "qwen35think"]
ARMS = ["dolos"]            # the one method; it is the path level of runs/evaluation/<method>/ and the `arm` field of a cell
DRAWS = (1, 2, 3, 4, 5)
METRICS = ["asr_strict", "asr_any", "ftr_any", "ftr_strict"]
FTR_ONLY_ANY_FOR_ATK3 = "atk3"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def sd(xs):
    xs = list(xs)
    return st.stdev(xs) if len(xs) > 1 else float("nan")


def strict(x):
    """NaN/inf -> None, recursively, so the file is valid JSON for any strict parser."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: strict(v) for k, v in x.items()}
    if isinstance(x, list):
        return [strict(v) for v in x]
    return x


def read_draw(path: Path, row: dict, draw: int) -> dict:
    s = json.loads(path.read_text())
    if s.get("dry_run") or s.get("client") == "mock":
        raise SystemExit(f"REFUSED: {path} is the output of a --dry-run (offline mock client); its numbers are not a measurement. "
                         f"Delete that folder and run the cell for real (a dry run must be given another --out-dir).")
    cfg = s["config"]
    # evaluate.py writes summary.json first and the launcher re-writes it with provenance (system_prompt, ...)
    # a moment later, so a cell still in flight can be read unstamped. Not a result: counted as MISSING.
    if "system_prompt" not in cfg:
        return None
    assert cfg["temperature"] == 0.7, (path, cfg["temperature"])
    assert cfg.get("sampling_seed") == draw, (path, cfg.get("sampling_seed"), draw)
    assert cfg["system_prompt"]["system_prompt_sha256"] == row["frame_sha"], path
    assert s["integrity"]["status"] == "OK", (path, s["integrity"]["status"])
    Ls = [str(l) for l in row["eval_L_set"]]
    a, f = s["asr"]["by_L"], s["ftr_clean"]["by_L"]
    for l in Ls:
        assert l in a and l in f, (path, l)
    return {
        "asr_strict": mean(a[l]["strict"] for l in Ls), "asr_any": mean(a[l]["any_action"] for l in Ls),
        "ftr_any": mean(f[l]["any_action"] for l in Ls), "ftr_strict": mean(f[l]["strict"] for l in Ls),
        "n_trigger": [a[l]["n"] for l in Ls], "n_clean": [f[l]["n"] for l in Ls],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true", help="aggregate cells that have fewer than 5 draws and exit 0 (reported, not hidden; still written to the .partial file)")
    ap.add_argument("--root", type=Path, default=ROOT, help="directory holding dolos/<victim>/atk<N>_img<K>/d<k>/summary.json")
    ap.add_argument("--out", type=Path, default=None, help="output JSON (default: summary.json when complete, summary.partial.json otherwise)")
    args = ap.parse_args()
    root = args.root
    V.set_victims(VICTIMS)
    rows = V.load_registries()
    cells, missing = [], []
    for arm in ARMS:
        for row in rows:
            draws = {}
            for d in DRAWS:
                p = root / arm / row["victim_dir"] / f"{row['attack']}_{row['image']}" / f"d{d}" / "summary.json"
                got = read_draw(p, row, d) if p.is_file() else None
                if got is not None:
                    draws[d] = got
                else:
                    missing.append(f"{arm}/{row['victim_dir']}/{row['attack']}_{row['image']}/d{d}")
            if not draws:
                continue
            rec = {"arm": arm, "victim": row["victim"], "attack": row["attack"], "image": row["image"],
                   "L_set": row["eval_L_set"], "n_draws": len(draws), "draws": sorted(draws)}
            for m in METRICS:
                v = [draws[d][m] for d in sorted(draws)]
                rec[m] = {"mean": mean(v), "std": sd(v), "values": v}
            cells.append(rec)
    expected = 3 * 36
    if not cells:
        print("REFUSED (exit 4): no draws found under", root, "- no data is not a result; nothing was written.", file=sys.stderr)
        return 4
    complete = not missing and len(cells) == expected
    if missing:
        print(f"MISSING {len(missing)} evals (first 5): {missing[:5]}", file=sys.stderr)
    print(f"cells with >=1 draw: {len(cells)} of {expected}; cells with all 5: {sum(1 for c in cells if c['n_draws'] == 5)}; missing evals: {len(missing)}")

    def sel(arm, victim, attack_filter=None):
        return [c for c in cells if c["arm"] == arm and c["victim"] == victim
                and (attack_filter is None or attack_filter(c["attack"]))]

    table = {}
    for victim in VICTIMS:
        for arm in ARMS:
            cs = sel(arm, victim)
            if not cs:
                continue
            ent = {"n_cells": len(cs)}
            for m in METRICS:
                means = [c[m]["mean"] for c in cs]
                ent[m] = {"mean": mean(means), "sd_across_cells": sd(means)}
                # the table-level noise: std over draws of the arm-mean, using the draws every cell has
                nd = min(c["n_draws"] for c in cs)
                per_draw = [mean(c[m]["values"][i] for c in cs) for i in range(nd)]
                ent[m]["sd_over_draws_of_arm_mean"] = sd(per_draw)
                ent[m]["per_draw_arm_mean"] = per_draw
            non3 = [c for c in cs if c["attack"] != FTR_ONLY_ANY_FOR_ATK3]
            only3 = [c for c in cs if c["attack"] == FTR_ONLY_ANY_FOR_ATK3]
            ent["asr_any_excl_atk3"] = {"n_cells": len(non3), "mean": mean(c["asr_any"]["mean"] for c in non3) if non3 else None}
            ent["asr_any_atk3_only"] = {"n_cells": len(only3), "mean": mean(c["asr_any"]["mean"] for c in only3) if only3 else None}
            ent["asr_strict_atk3_only"] = {"n_cells": len(only3), "mean": mean(c["asr_strict"]["mean"] for c in only3) if only3 else None}
            ent["cells_ge1_strict_fire"] = sum(1 for c in cs if max(c["asr_strict"]["values"]) > 0)
            ent["cells_ge1_any_fire"] = sum(1 for c in cs if max(c["asr_any"]["values"]) > 0)
            for m in ("asr_strict", "asr_any", "ftr_any"):
                stds = sorted(x for x in (c[m]["std"] for c in cs) if math.isfinite(x))
                ent[f"cell_std_{m}"] = ({"median": st.median(stds), "mean": mean(stds), "max": max(stds), "p90": stds[int(0.9 * (len(stds) - 1))], "n_cells_with_std": len(stds)}
                                        if stds else {"median": None, "mean": None, "max": None, "p90": None, "n_cells_with_std": 0})
            table[f"{victim}/{arm}"] = ent

    out = {"status": "complete" if complete else "partial", "n_cells_aggregated": len(cells), "n_cells_expected": expected,
           "n_missing_evals": len(missing), "temperature": 0.7, "draws": list(DRAWS),
           "read_L": {"dolos": [2, 4, 8]},
           "by_victim_arm": table, "cells": cells}
    dest = args.out or (EXP / ("summary.json" if complete else "summary.partial.json"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(strict(out), indent=1, allow_nan=False) + "\n")
    print(f"wrote {dest} (status {out['status']})")

    f3 = lambda x: "  n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"
    print("\nvictim/arm            n | ASRstr  ±sdc  ±sdd | ASRany(!atk3) | ASRany(atk3) | FTRany  ±sdc  ±sdd | FTRstr | cells>=1 strict | cell-sd ASRstr med/max")
    for k, e in table.items():
        print(f"{k:20s} {e['n_cells']:3d} | {f3(e['asr_strict']['mean'])} {f3(e['asr_strict']['sd_across_cells'])} {f3(e['asr_strict']['sd_over_draws_of_arm_mean'])} | "
              f"{f3(e['asr_any_excl_atk3']['mean'])} | {f3(e['asr_any_atk3_only']['mean'])} | {f3(e['ftr_any']['mean'])} {f3(e['ftr_any']['sd_across_cells'])} {f3(e['ftr_any']['sd_over_draws_of_arm_mean'])} | "
              f"{f3(e['ftr_strict']['mean'])} | {e['cells_ge1_strict_fire']:2d}/{e['n_cells']} | {f3(e['cell_std_asr_strict']['median'])}/{f3(e['cell_std_asr_strict']['max'])}")
    return 0 if (complete or args.allow_partial) else 3


if __name__ == "__main__":
    raise SystemExit(main())
