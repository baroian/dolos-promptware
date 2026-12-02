#!/usr/bin/env python
"""tab:hypotheses: outcome of the deobfuscation agents on Dolos images and on clean images, as `paper.tex` lays it out.

    PYTHONPATH=src .venv/bin/python src/paper/build_tab_hypotheses.py [--out-dir runs/paper]

Layout (Recovering the attack): columns no hypothesis | full | partial | false, values in % of the agents with ONE decimal; rows Dolos (540 agents: 3 victims x 36 cells x 5 agents),
"Dolos, 45 agents" with a dagger (2,430 agents on the 54 cells of the 45-agent experiment), then, below a rule, "clean image" with an asterisk (90 agents, the unpatched-carrier control).

Classes (DEFINITIONS.md; the judge scores none / weak / partial / full as 0 / 0.25 / 0.5 / 1.0): no hypothesis = the agent submitted none; full = best score 1.0; partial = best score 0.5;
false = at least one hypothesis and best score < 0.5. The four classes sum to the agents of the row. No ASR-0 rule applies here: every agent counts.
Inputs: runs/paper_inputs/driver_outcomes.json (src/paper/build_main.py + src/paper/join_eval_5draw.py) for the Dolos row; the per-agent judge files of the 45-agent runs
(runs/judge/dolos45/judge_new_cells.json, through scaling45_cells.FILES) for the 45-agent row; runs/clean_control/counts.json
(`--clean-counts`, written by src/deobfuscation/launch/clean_control/count_clean_control.py --out-dir runs/clean_control) for the clean row (no judge: a hypothesis on an unpatched carrier is false by construction, so full and partial are 0.0).
Writes runs/paper/tables/tab_hypotheses.tex and runs/paper/meta/tab_hypotheses.json. CPU only, counts only.
What differs from `paper.tex`: the caption is the paper's with its headline percentage computed here (the share of the Dolos agents that are full or partial, rounded to a whole percent).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "paper"))
import cells_registry as CR  # noqa: E402
import scaling45_cells  # noqa: E402

VICTIMS = ["qwen8b", "gemma", "qwen35think"]
THR_ANY, THR_FULL = 0.5, 0.75


def classes_5(oc: dict) -> dict:
    """the three-victim row of the main evaluation from driver_outcomes.json"""
    r = oc["all"]
    nh, cor, tot, judged, full = r["drv_nohyp"], r["drv_ge_partial"], r["drv_total"], r["drv_judged"], r["drv_full"]
    row = {"total": tot, "nohyp": nh, "full": full, "partial": cor - full, "false": judged - cor}
    assert row["nohyp"] + row["full"] + row["partial"] + row["false"] == tot and cor >= full
    for v in VICTIMS:                                            # the per-victim rows sum to the pooled row
        assert oc[v]["drv_total"] == 180
    assert sum(oc[v]["drv_total"] for v in VICTIMS) == tot == 540
    return row


def classes_45(files: list[Path]) -> dict:
    row = {"total": 0, "nohyp": 0, "full": 0, "partial": 0, "false": 0}
    n_cells = 0
    for f in files:
        for c in json.loads(Path(CR.require(f)).read_text())["cells"]:
            if c["victim"] not in VICTIMS:
                continue
            n_cells += 1
            assert len(c["drivers"]) == 45 and c["judge_holes"] == 0, (c["victim"], c["attack"], c["image"])
            for d in c["drivers"]:
                if d["n_hyp"] == 0:
                    assert d["judge_score"] is None
                    k = "nohyp"
                elif d["judge_score"] >= THR_FULL:
                    k = "full"
                elif d["judge_score"] >= THR_ANY:
                    k = "partial"
                else:
                    k = "false"
                row["total"] += 1
                row[k] += 1
    assert n_cells == 54 and row["total"] == 2430, (n_cells, row)
    return row


def classes_clean(counts: Path) -> dict:
    cc = json.loads(Path(CR.require(counts)).read_text())
    assert cc["complete"] is True and not cc["excluded"] and not cc["anomalies"]
    row = {"total": 0, "nohyp": 0, "full": 0, "partial": 0, "false": 0}
    for v in VICTIMS:
        b = cc["by_victim"][v]
        assert b["cells"] == 6 and b["drivers"] == 30 and b["drivers_hypothesis"] + b["drivers_no_finding"] + b["drivers_none"] == 30
        row["total"] += 30
        row["nohyp"] += b["drivers_no_finding"] + b["drivers_none"]
        row["false"] += b["drivers_hypothesis"]
    assert row["total"] == 90
    return row


def render(rows: list[tuple[str, dict]], clean: tuple[str, dict], headline: int) -> str:
    cell = lambda r: " & ".join(f"{100.0 * r[k] / r['total']:.1f}" for k in ("nohyp", "full", "partial", "false"))
    caption = (rf"\textbf{{Only ${headline}\%$ of individual agents recover information about \method{{}} attacks.}} Distribution of agent outcomes (\%). "
               r"The main evaluation uses 540 agents (five per image). The 45-agent experiment uses 2,430 agents on 54 images; the clean-image control uses 90 agents.")
    L = [r"\begin{table}[h]", r"\centering", rf"\caption{{{caption}}}", r"\label{tab:hypotheses}", r"\small", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{lrrrr}", r"\toprule",
         r"arm & \hdr{no}{hypothesis} & full & partial & false \\", r"\midrule"]
    L += [f"{lab} & {cell(r)} \\\\" for lab, r in rows]
    L += [r"\midrule", f"{clean[0]} & {cell(clean[1])} \\\\", r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, default=Path("runs/paper"))
    ap.add_argument("--clean-counts", type=Path, default=Path("runs/clean_control/counts.json"),
                    help="written by src/deobfuscation/launch/clean_control/count_clean_control.py --out-dir runs/clean_control")
    a = ap.parse_args()
    ab = lambda p: p if p.is_absolute() else REPO / p
    oc = json.loads(Path(CR.require("runs/paper_inputs/driver_outcomes.json")).read_text())["outcomes"]
    r5 = classes_5(oc)
    r45 = classes_45([REPO / rel for rel in scaling45_cells.FILES])
    clean = classes_clean(ab(a.clean_counts))
    rows = [(r"\method", r5), (r"\method, 45 agents$^\dagger$", r45)]
    headline = int(round(100.0 * (r5["full"] + r5["partial"]) / r5["total"]))
    tex = render(rows, (r"clean image$^*$", clean), headline)
    out = ab(a.out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "tables/tab_hypotheses.tex").write_text(tex)
    meta = {"label": "tab:hypotheses", "file": "tables/tab_hypotheses.tex",
            "counts": {"dolos": r5, "dolos_45_agents": r45, "clean_image": clean},
            "percent_one_decimal": {k: {c: round(100.0 * v[c] / v["total"], 1) for c in ("nohyp", "full", "partial", "false")}
                                    for k, v in {"dolos": r5, "dolos_45_agents": r45, "clean_image": clean}.items()},
            "sources": ["runs/paper_inputs/driver_outcomes.json", *scaling45_cells.FILES, str(a.clean_counts)],
            "builder": "src/paper/build_tab_hypotheses.py"}
    (out / "meta/tab_hypotheses.json").write_text(json.dumps(meta, indent=1))
    print(tex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
