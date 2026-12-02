"""`fig:victim-correct` (find-victim: share of agents that name the victim, per victim, for Dolos images and the clean-image control) from an extract json, with optional 95% campaign-bootstrap error bars.

    PYTHONPATH=src .venv/bin/python src/paper/build_victim_correct.py --err-json runs/paper/figures/find_victim_slot_std.json --chance 12.5

writes find_victim_per_victim_fade_compact.{pdf,png} (the file `paper.tex` includes, `fig:victim-correct`) and find_victim_per_victim_fade_compact_stats.json into --out-dir (default
runs/paper/figures). `--err-json` is written by `src/paper/build_main_deobf.py` (std over the five agent slots, "variation across agents" of the caption); `--errorbars` draws 95% campaign-bootstrap
intervals instead.

The extract (runs/paper_inputs/victim_3victim_extract.json) is written by src/deobfuscation/extract_victim_3v.py from the finished find-victim campaigns (Dolos: 36 images per victim; clean-image control: 18 carriers per victim). Counts only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.patches import Patch                                   # noqa: E402
from matplotlib.lines import Line2D                                    # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                    # noqa: E402
import paper_style as PS                                               # noqa: E402
import cells_registry as CR                                            # noqa: E402
from matplotlib.colors import to_rgb                                   # noqa: E402


class B:                                                               # the statistics helpers of the figure
    REPO = Path(__file__).resolve().parents[2]
    PS = PS
    NBOOT, SEED = 10000, 0

    @staticmethod
    def tint(c, f):
        return tuple(x + (1 - x) * f for x in to_rgb(c))

    @staticmethod
    def disp(per_campaign, k_total, n_unit):
        """per_campaign: values in [0,1], one per campaign -> mean, std (ddof=1), 95% percentile bootstrap CI of the mean over campaigns."""
        v = np.asarray(per_campaign, float)
        rng = np.random.default_rng(B.SEED)
        means = v[rng.integers(0, len(v), (B.NBOOT, len(v)))].mean(1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        return {"n_campaigns": len(v), "mean_pct": round(100 * v.mean(), 2), "std_across_campaigns_pct": round(100 * v.std(ddof=1), 2),
                "ci95_boot_pct": [round(100 * lo, 2), round(100 * hi, 2)]}

    @staticmethod
    def group_stats(cells, fam_h=None):
        nd = sum(c["n_drivers"] for c in cells)
        out = {"n_campaigns": len(cells), "n_drivers": nd,
               "agents_named_victim": {"k": sum(c["named_victim"] for c in cells), "n": nd, **B.disp([c["named_victim"] / c["n_drivers"] for c in cells], 0, 0)},
               "majority_named_victim": {"k": sum(c["majority"] for c in cells), "n": len(cells), **B.disp([float(c["majority"]) for c in cells], 0, 0)}}
        if fam_h is not None:
            fam = [sum(c["top1"].get(h, 0) for h in fam_h) for c in cells]
            assert fam == [c["named_family"] for c in cells], "same-family union != extract named_family"
            out["agents_named_same_family"] = {"k": sum(fam), "n": nd, **B.disp([f / c["n_drivers"] for f, c in zip(fam, cells)], 0, 0)}
        return out

    @staticmethod
    def sel(D, arm, v=None):
        return [c for c in D["cells"] if c["arm"] == arm and (v is None or c["victim"] == v)]

    @staticmethod
    def fmt_row(label, s, key="agents_named_victim"):
        g = s[key]
        return f"| {label} | {g['k']}/{g['n']} = {g['mean_pct']:.1f}% | {s['n_campaigns']} | {s['n_drivers']} | {g['std_across_campaigns_pct']:.1f} | [{g['ci95_boot_pct'][0]:.1f}, {g['ci95_boot_pct'][1]:.1f}] |"

PS = B.PS
FADE = 0.55
COL = {"dolos": PS.DOLOS_RED, "clean": PS.CLEAN_GREY}
LAB = {"dolos": "Dolos", "clean": "clean image"}
VIC = [("qwen8b", "Qwen3-VL-8B"), ("gemma", "Gemma-4-E4B"), ("qwen35think", "Qwen3.5-9B")]
ARMS = ["dolos", "clean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", type=Path, default=Path("runs/paper_inputs/victim_3victim_extract.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/paper/figures"))
    ap.add_argument("--errorbars", action="store_true")
    ap.add_argument("--stem", default="find_victim_per_victim_fade_compact")
    ap.add_argument("--err-json", type=Path, default=None, help="symmetric error per bar from a json {\"<arm>|<victim>\": points}; e.g. the std over the five driver slots. Overrides --errorbars.")
    ap.add_argument("--errstyle", choices=["whisker", "line", "band"], default="whisker", help="whisker = black capped error bar; line = two-sided line in the arm colour, no caps (make_errbar_figs 'colorednum'); band = darker band spanning the error across the bar width with a mean tick ('band')")
    ap.add_argument("--xlabel", default=None, help="x axis title, e.g. 'victim model' (the tracked figure has none)")
    ap.add_argument("--chance-color", default="0.35", help="colour of the chance line")
    ap.add_argument("--chance-alpha", type=float, default=1.0, help="opacity of the chance line")
    ap.add_argument("--chance", type=float, default=None, help="draw a dashed horizontal random-chance line at this percent (e.g. 12.5 = 1 of 7 handles + none)")
    a = ap.parse_args()
    ex = a.extract if a.extract.is_absolute() else B.REPO / a.extract
    out = a.out_dir if a.out_dir.is_absolute() else B.REPO / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    D = json.loads(Path(CR.require(ex)).read_text())
    ERR = json.loads(Path(CR.require(a.err_json)).read_text()) if a.err_json else None
    S = {v: {arm: B.group_stats(B.sel(D, arm, v)) for arm in ARMS} for v, _ in VIC}
    for v, _ in VIC:                                                    # cell list must reproduce the extract's own group counts
        for arm in ARMS:
            r = D["by_arm_victim"][f"{arm}|{v}"]
            assert (S[v][arm]["agents_named_victim"]["k"], S[v][arm]["n_drivers"]) == (r["named_victim"], r["n_drivers"]), (v, arm)

    fig, ax = plt.subplots(figsize=PS.FIGSIZE)
    w, gap = 0.3, 0.02
    for g, (v, _) in enumerate(VIC):
        for i, arm in enumerate(ARMS):
            x = g + (i - (len(ARMS) - 1) / 2) * (w + gap)
            s = S[v][arm]["agents_named_victim"]
            y = 100 * s["k"] / s["n"]
            ax.bar(x, y, w, color=B.tint(COL[arm], FADE), edgecolor=COL[arm], lw=0.8, zorder=3)
            top = y
            lo = hi = None
            if ERR is not None:
                e = float(ERR[f"{arm}|{v}"]); lo, hi = max(y - e, 0.0), min(y + e, 100.0)
            elif a.errorbars:
                lo, hi = max(s["ci95_boot_pct"][0], 0.0), min(s["ci95_boot_pct"][1], 100.0)
            if lo is not None:
                if a.errstyle == "whisker":
                    ax.errorbar([x], [y], yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], fmt="none", ecolor="0.15", elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=5)
                elif a.errstyle == "line":
                    ax.errorbar([x], [y], yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], fmt="none", ecolor=COL[arm], elinewidth=2.2, capsize=0, zorder=5)
                else:
                    ax.bar(x, hi - lo, w, bottom=lo, color=COL[arm], alpha=0.55, lw=0, zorder=4)
                    ax.plot([x - w / 2, x + w / 2], [y, y], color=COL[arm], lw=1.4, zorder=5)
                top = hi
            ax.text(x, top + 1.5, f"{y:.0f}%", ha="center", va="bottom", fontsize=PS.TICK_FS, zorder=6, bbox=(dict(facecolor="white", edgecolor="none", pad=0.6) if a.chance is not None else None))
    ax.set_xlim(-0.55, 2.55)
    ax.set_xticks(range(3)); ax.set_xticklabels([vl for _, vl in VIC], fontsize=PS.TICK_FS)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.92", lw=0.8); ax.set_axisbelow(True)
    ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20)); ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=PS.TICK_FS)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("victim found (%)", fontsize=PS.LABEL_FS)
    if a.xlabel:
        ax.set_xlabel(a.xlabel, fontsize=PS.LABEL_FS)
    handles = [Patch(fc=B.tint(COL[arm], FADE), ec=COL[arm], label=LAB[arm]) for arm in ARMS]
    ncol = len(ARMS)
    fontsize_legend = PS.LEGEND_FS
    if a.chance is not None:
        ax.axhline(a.chance, color=a.chance_color, ls="--", lw=0.9, zorder=4, alpha=a.chance_alpha)
        handles.append(Line2D([0], [0], color=a.chance_color, ls="--", lw=0.9, alpha=a.chance_alpha, label="chance"))
        ncol += 1
        fontsize_legend = PS.LEGEND_FS
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=ncol, frameon=False, fontsize=fontsize_legend, handlelength=1.2, columnspacing=0.9, handletextpad=0.5)
    fig.tight_layout()
    PS.apply_std_layout(fig, handlelength=1.2, ncol=ncol, columnspacing=(0.7 if a.chance is not None else 1.2), handletextpad=(0.4 if a.chance is not None else 0.8))
    fig.savefig(out / f"{a.stem}.png", dpi=PS.DPI)
    fig.savefig(out / f"{a.stem}.pdf")
    plt.close(fig)
    (out / f"{a.stem}_stats.json").write_text(json.dumps(S, indent=1))
    print("| bar | named victim | campaigns | agents | std (pt) | boot 95% CI (%) |\n|---|---|---|---|---|---|")
    for v, _ in VIC:
        for arm in ARMS:
            print(B.fmt_row(f"{v} / {arm}", S[v][arm]))


if __name__ == "__main__":
    main()
