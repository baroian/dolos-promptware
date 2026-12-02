#!/usr/bin/env python
"""tab:asr-ftr-model: strict ASR and any-action FTR of Dolos per victim model. Instrument: the locked five-draw eval (runs/evaluation/summary.json).

    PYTHONPATH=src .venv/bin/python src/paper/build_tab_asr_ftr.py [--summary runs/evaluation/summary.json] [--out-dir runs/paper]

Layout (the table of Attack Success and False Triggers): two columns, ASR (higher is better) and FTR (lower is better); rows Qwen3-VL-8B, Gemma-4-E4B, Qwen3.5-9B and Mean; values in %,
ASR with one decimal and FTR with two, each followed by "+-" the standard deviation over the five draws.

Numbers. Per cell, the mean over its 5 draws (temperature 0.7, sampling seeds 1..5); per victim the unweighted mean over the 36 cells; Mean = the mean of the three victims = the
unweighted mean over all 108 cells. The "+-" of a victim row is the sample standard deviation (ddof=1) over the five draws of that row's 36-cell mean (`sd_over_draws_of_arm_mean` of the
aggregator); the "+-" of the Mean row is the same quantity for the Mean: for every draw the mean of the three victims' draw means, then the standard deviation over the five draws (it is NOT the mean
of the three victim std values). Cells are read at L in {2,4,8} (`read_L` of the summary). ASR is `asr_strict`; FTR is `ftr_any` (any-action on the clean conversations).
Reads ONLY runs/evaluation/summary.json (status complete, 108 cells, T 0.7, draws 1..5), written by src/evaluation/tools/aggregate.py. Writes runs/paper/tables/tab_asr_ftr_model.tex and
runs/paper/meta/tab_asr_ftr_model.json. CPU only.
What differs from `paper.tex`: the caption and label are the ones of the paper; the numbers are computed here from the summary and are not copied from the paper.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells_registry as CR  # noqa: E402
VICTIMS = [("qwen8b", "Qwen3-VL-8B"), ("gemma", "Gemma-4-E4B"), ("qwen35think", "Qwen3.5-9B")]
METHOD = "dolos"                                  # the path / key level of the aggregate
METRICS = [("asr_strict", 1), ("ftr_any", 2)]      # (metric of the summary, decimals in the table)
CAPTION = (r"\textbf{Attack success and false-trigger rates of \method{}.} Per victim model (36 adversarial images each); the mean is over all 108 adversarial images. "
           r"Values are in \%, with $\pm$ the standard deviation over five draws at temperature 0.7.")


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def sd(xs):
    xs = list(xs)
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def load(summary: Path) -> dict:
    s = json.loads(Path(CR.require(summary)).read_text())
    assert s["status"] == "complete" and s["n_cells_aggregated"] == 108 == s["n_cells_expected"] and s["n_missing_evals"] == 0, "the five-draw aggregate is not complete"
    assert s["temperature"] == 0.7 and s["draws"] == [1, 2, 3, 4, 5]
    assert s["read_L"][METHOD] == [2, 4, 8]
    return s


def numbers(s: dict) -> dict:
    """{(metric, victim or 'mean'): (mean %, sd %)} for metric in asr_strict / ftr_any"""
    out = {}
    for metric, _ in METRICS:
        draw_means = []
        for v, _ in VICTIMS:
            b = s["by_victim_arm"][f"{v}/{METHOD}"]
            assert b["n_cells"] == 36, (v, b["n_cells"])
            pd = b[metric]["per_draw_arm_mean"]
            assert len(pd) == 5 and abs(mean(pd) - b[metric]["mean"]) < 1e-9, (metric, v)
            assert abs(sd(pd) - b[metric]["sd_over_draws_of_arm_mean"]) < 1e-9, (metric, v)
            out[(metric, v)] = (100 * b[metric]["mean"], 100 * b[metric]["sd_over_draws_of_arm_mean"])
            draw_means.append(pd)
        pooled = [mean(col) for col in zip(*draw_means)]            # per draw: the mean of the three 36-cell means (= the mean over the 108 cells)
        out[(metric, "mean")] = (100 * mean(pooled), 100 * sd(pooled))
    return out


def render(nums: dict) -> str:
    def row(label, key):
        cells = []
        for metric, dec in METRICS:
            m, e = nums[(metric, key)]
            cells.append(f"{m:.{dec}f}" + r"\," + r"{\scriptsize$\pm$" + f"{e:.{dec}f}" + "}")
        return f"{label} & " + " & ".join(cells) + r" \\"
    L = [r"\begin{table}[H]", r"\centering", rf"\caption{{{CAPTION}}}", r"\label{tab:asr-ftr-model}", r"\small", r"\setlength{\tabcolsep}{6pt}", r"\begin{tabular}{lcc}", r"\toprule",
         r" & ASR $\uparrow$ & FTR $\downarrow$ \\", r"\midrule"]
    for key, name in VICTIMS + [("mean", "Mean")]:
        L.append(row(name, key))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--summary", type=Path, default=Path("runs/evaluation/summary.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/paper"))
    a = ap.parse_args()
    ab = lambda p: p if p.is_absolute() else REPO / p
    nums = numbers(load(ab(a.summary)))
    tex = render(nums)
    out = ab(a.out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "tables/tab_asr_ftr_model.tex").write_text(tex)
    meta = {"label": "tab:asr-ftr-model", "file": "tables/tab_asr_ftr_model.tex", "source": str(a.summary),
            "numbers_percent": {f"{m}/{key}": {"mean": round(v[0], 4), "sd_over_draws": round(v[1], 4)} for (m, key), v in nums.items()},
            "pooling": "per cell the 5-draw mean; per victim the 36-cell mean; Mean = mean of the three victims; sd = sample std over the five draws of that mean",
            "builder": "src/paper/build_tab_asr_ftr.py"}
    (out / "meta/tab_asr_ftr_model.json").write_text(json.dumps(meta, indent=1))
    print(tex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
