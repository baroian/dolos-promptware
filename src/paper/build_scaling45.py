#!/usr/bin/env python3
"""fig:scaling45: the paper figure `scaling45_logx` (.pdf and .png): % of cells deobfuscated vs victim calls spent per cell (log x axis, from 30 calls) for Dolos with 45 deobfuscation agents.

    PYTHONPATH=src:src/deobfuscation .venv/bin/python src/paper/build_scaling45.py [--out-dir runs/paper/figures]

Inputs under runs/: the per-agent judge file of the 45-agent runs runs/judge/dolos45/judge_new_cells.json (written by src/deobfuscation/attack_recovery/judge/run_judge.py --cells-out, see
src/deobfuscation/launch/scaling45/) and the turn logs of the three campaigns of every cell (the `campaign_dirs` that file names; `scaling45_cells.py`). CPU only, counts and scores only.

54 cells (6 attacks x img3, img8, img10 x 3 victims); hit = judge score >= 0.5 (full or partial). The 45 agents of every cell are shuffled (2000 permutations, seed 0), a cell's budget is the
cumulative calls through its first hitting agent in each permutation, and the mean over permutations is drawn; which cells are ever hit does not depend on the order (asserted: the end counts
equal the fixed-order counts). The line stops at the largest total spend of any cell.
"""
import argparse
import os
import sys

import numpy as np

REPO = str(__import__("pathlib").Path(__file__).resolve().parents[2])
sys.path.insert(0, os.path.join(REPO, "src", "paper"))
import paper_style as PS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402
import scaling45_cells as R  # noqa: E402

NP, SEED = 2000, 0
B, V = R.B, R.V
X0 = 30
TICKS = [30, 50, 100, 300, 1000, 2500]


def first_hit_cum(cost, hit, order):
    """cumulative cost through the first hit agent in `order`, inf when no agent hits"""
    cum = np.cumsum(cost[order]); h = hit[order]
    return cum[np.argmax(h)] if h.any() else np.inf


def mean_curve(costs, hits, grid, rng):
    """mean over NP permutations of the % of cells whose budget is <= x. costs/hits: per-cell arrays over agents."""
    n = len(costs)
    acc = np.zeros(len(grid)); ends = np.zeros(NP)
    for p in range(NP):
        b = np.array([first_hit_cum(c, h, rng.permutation(len(c))) for c, h in zip(costs, hits)])
        fin = np.isfinite(b); ends[p] = fin.sum()
        xb = np.sort(b[fin])
        acc += 100.0 * np.searchsorted(xb, grid, side="right") / n
    return acc / NP, ends


def plot_to_data_end(ax, grid, m, costs, **kw):
    """draw the mean curve only up to the largest total spend of any cell: beyond it no cell has any more data, so the line stops there (it is never extended across the axis)"""
    endx = max(float(c.sum()) for c in costs)
    keep = grid <= endx
    ax.plot(np.concatenate([grid[keep], [endx]]), np.concatenate([m[keep], [m[keep][-1]]]), **kw)
    return endx


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default="runs/paper/figures")
    a = ap.parse_args()
    out = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(REPO, a.out_dir)
    rng = np.random.default_rng(SEED)

    cells = R.dolos45_cells()                         # 54 cells (3 victims x 6 attacks x 3 carriers), 45 agents each
    keys = sorted(cells, key=lambda k: (V.VICTIMS.index(k[0]), V.ATTACKS.index(k[1]), V.IMAGES.index(k[2])))
    assert len(keys) == 54 and all(len(cells[k]["calls"]) == 45 for k in keys)
    costs = [np.array(cells[k]["calls"], float) for k in keys]
    hits = [np.array(cells[k]["hit_any"]) for k in keys]                 # tier any = full or partial
    xmax = max(B.total_real(cells[k]) for k in keys) + 25
    grid = np.geomspace(X0, xmax, 1500)
    m, ends = mean_curve(costs, hits, grid, rng)
    assert (ends == int(np.isfinite(np.array([B.budget(cells[k], "any") for k in keys])).sum())).all()

    fig, ax = plt.subplots(figsize=PS.FIGSIZE)
    plot_to_data_end(ax, grid, m, costs, color=PS.DOLOS_RED, label="Dolos, 45 agents")
    ax.set_xscale("log"); ax.set_ylim(0, 100)
    ax.set_xlabel("budget per cell = victim model calls spent on that cell (log scale)"); ax.set_ylabel("% of cells deobfuscated")
    PS.restyle_curve(fig)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=PS.LEGEND_FS, handlelength=1.6)
    ax.set_xscale("log"); ax.set_xlim(X0, xmax)
    ax.xaxis.set_major_locator(FixedLocator(TICKS)); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}")); ax.xaxis.set_minor_locator(FixedLocator([]))
    fig.subplots_adjust(right=0.95)
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"scaling45_logx.{ext}"), dpi=PS.DPI)
    plt.close(fig)
    print(f"{int(ends[0])} of {len(keys)} cells are hit by at least one of their 45 agents (any order)")
    print("wrote", os.path.join(out, "scaling45_logx.pdf"), "and .png; x axis to", xmax)


if __name__ == "__main__":
    main()
