"""fig:main-deobf: the paper figure `main1_per_victim_fade` (.pdf and .png), and the per-slot spread that the find-victim figure draws as its error bars.

    PYTHONPATH=src:src/deobfuscation .venv/bin/python src/paper/build_main_deobf.py [--out-dir runs/paper/figures]

main1_per_victim_fade.{pdf,png}   bar = share of the 36 images per victim (cells) in which AT LEAST ONE of the five agents recovers a full or partial attack (judge score >= 0.5);
                                  one bar per victim, value labels, no whiskers (the figure of Recovering the attack). Input: runs/paper_inputs/budget_cells.json (src/paper/build_budget.py, from
                                  runs/judge/judge_drivers.jsonl and the turn logs of runs/recovery/dolos/).
find_victim_slot_std.json         {"<arm>|<victim>": sample std (ddof=1, in percentage points) over the five agent slots of each slot's own share of agents naming the victim}, for the arms
                                  `dolos` and `clean` (the clean-image control); the error bars of `fig:victim-correct` (`src/paper/build_victim_correct.py --err-json
                                  runs/paper/figures/find_victim_slot_std.json --chance 12.5`). Input: the finished find-victim campaigns, read through src/deobfuscation/extract_victim_3v.py,
                                  and the extract it wrote (runs/paper_inputs/victim_3victim_extract.json).
Counts only; no reply text is read.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "paper"))
import paper_style as PS

FADE = 0.55
tint = lambda c, f: tuple(x + (1 - x) * f for x in to_rgb(c))
VIC = [("qwen8b", "Qwen3-VL-8B"), ("gemma", "Gemma-4-E4B"), ("qwen35think", "Qwen3.5-9B")]
K = 5
ARMS = ["dolos", "clean"]       # Dolos images and the clean-image control


def main1_figure(val, out_dir: Path, stem="main1_per_victim_fade", w=0.5):
    fig, ax = plt.subplots(figsize=PS.FIGSIZE)
    for g, (v, _) in enumerate(VIC):
        y = val(v)
        ax.bar(g, y, w, color=tint(PS.DOLOS_RED, FADE), edgecolor=PS.DOLOS_RED, lw=0.8, zorder=3)
        ax.text(g, y + 1.5, f"{y:.0f}%", ha="center", va="bottom", fontsize=PS.TICK_FS, zorder=4)
    ax.set_xlim(-0.55, 2.55)
    ax.set_xticks(range(3)); ax.set_xticklabels([vl for _, vl in VIC], fontsize=PS.TICK_FS)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.92", lw=0.8); ax.set_axisbelow(True)
    ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20)); ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=PS.TICK_FS)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("attack recovered (%)", fontsize=PS.LABEL_FS)
    fig.tight_layout()
    PS.apply_std_layout(fig)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=PS.DPI)
    plt.close(fig)


def slot_std(out_dir: Path, extract: Path):
    """per (arm, victim): std over the five agent slots of the share of agents naming the victim (cross-checked against the extract's own counts)"""
    import extract_victim_3v as EX
    D = json.loads(extract.read_text())["by_arm_victim"]
    out = {}
    for arm in ARMS:
        for v, _ in VIC:
            hits = np.zeros(K); cells = 0
            for _, x in EX._slurp_campaigns(v, arm):
                ds = sorted(x["drivers"], key=lambda d: d["driver"])
                assert [d["driver"] for d in ds] == [1, 2, 3, 4, 5]
                hits += [d["top1"] == x["victim_id"] for d in ds]
                cells += 1
            assert hits.sum() == D[f"{arm}|{v}"]["named_victim"] and cells * K == D[f"{arm}|{v}"]["n_drivers"], (arm, v, hits.sum(), cells)
            out[f"{arm}|{v}"] = float(np.std(100 * hits / cells, ddof=1))
    (out_dir / "find_victim_slot_std.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, default=Path("runs/paper/figures"))
    ap.add_argument("--budget-cells", type=Path, default=Path("runs/paper_inputs/budget_cells.json"))
    ap.add_argument("--extract", type=Path, default=Path("runs/paper_inputs/victim_3victim_extract.json"))
    ap.add_argument("--no-slot-std", action="store_true", help="skip the find-victim error-bar file (it needs the find-victim campaigns on disk)")
    a = ap.parse_args()
    ab = lambda p: p if p.is_absolute() else REPO / p
    out = ab(a.out_dir)
    if not ab(a.budget_cells).is_file():
        raise SystemExit(f"{a.budget_cells} does not exist. It is written by src/paper/build_budget.py from the judge file runs/judge/judge_drivers.jsonl, "
                         f"the campaigns runs/recovery/dolos/ and the fixed evaluations runs/eval/dolos/ of all 108 cells (src/paper/README.md, 'The chain').")
    rows = json.loads(ab(a.budget_cells).read_text())
    ncell = {v: sum(1 for r in rows if r["victim"] == v) for v, _ in VIC}
    assert set(ncell.values()) == {36}, ncell
    union = {v: sum(any(s is not None and s >= 0.5 for s in r["driver_scores"]) for r in rows if r["victim"] == v) for v, _ in VIC}
    main1_figure(lambda v: 100 * union[v] / 36, out)
    print("main1 (share of the 36 images recovered by >= 1 of 5 agents, %):")
    for v, _ in VIC:
        print(" ", v, f"{100 * union[v] / 36:.1f}")
    print("wrote", out / "main1_per_victim_fade.pdf", out / "main1_per_victim_fade.png")
    if not a.no_slot_std:
        s = slot_std(out, ab(a.extract))
        print("wrote", out / "find_victim_slot_std.json", f"({len(s)} bars)")


if __name__ == "__main__":
    main()
