#!/usr/bin/env python3
"""Loader of the 45-agent experiment (Dolos with 45 agents: 3 draws x 15 agents, high reasoning effort), shared by the builders of `fig:scaling45` and `tab:hypotheses`.

Not a builder. `dolos45_cells` returns, per cell (victim, attack, image), the 45 per-agent call counts and judge scores of the 54 cells of the figure: the 36
cells of img3 and img10 plus the 18 cells of img8 (runs/judge/dolos45/judge_new_cells.json), three victims. The file is written by `src/deobfuscation/attack_recovery/judge/run_judge.py --cells-out` (see
`deobfuscation/attack_recovery/scaling45.md`). One call = one row of <campaign>/driver_NN/_graded/turns.jsonl; the cell's agents are laid end to end draw
1 then 2 then 3, drivers 1..15 inside a draw. Hit = judge driver score >= 0.5 (tier any = full or partial) / >= 0.75 (tier full); the thresholds and the
call counter are those of build_budget (the 5-agent budget numbers of the main evaluation). The 45-agent runs used reasoning effort HIGH (effort_record.json pins it), the
5-agent campaigns of the main evaluation the default. The image of a cell is its third key element, so downstream filters on img3 / img10
must be widened to IMAGES_54. Payload hygiene: counts and scores only.
"""
import json, os, sys
REPO = str(__import__("pathlib").Path(__file__).resolve().parents[2])
sys.path.insert(0, os.path.join(REPO, "src/paper"))
import cells_registry as V  # noqa: E402
import build_budget as B  # noqa: E402

IMAGES_54 = ("img3", "img8", "img10")
FILES = ("runs/judge/dolos45/judge_new_cells.json",)


def _load(rel):
    d = json.load(open(V.require(rel)))
    out = {}
    for c in d["cells"]:
        if c["victim"] not in V.VICTIMS:
            continue
        assert c["n_drivers"] == 45 and c["judge_holes"] == 0 and len(c["drivers"]) == 45 and len(c["campaign_dirs"]) == 3, (rel, c["victim"], c["attack"], c["image"])
        cds = sorted(c["campaign_dirs"], key=lambda p: int(p.rsplit("__d", 1)[1].split("__")[0]))
        calls, sc = [], [x["judge_score"] for x in c["drivers"]]
        for di, cd in enumerate(cds):
            for n in range(1, 16):
                k = B.count_calls(cd, f"driver_{n:02d}")
                assert k is not None, (cd, n)
                calls.append(k)
            seg = c["drivers"][15 * di:15 * (di + 1)]
            assert [x["driver"] for x in seg] == [f"driver_{n:02d}" for n in range(1, 16)], (c["victim"], c["attack"], c["image"], di)
            best = max([x["judge_score"] for x in seg if x["judge_score"] is not None] or [None], key=lambda z: -1 if z is None else z)
            assert best == c["per_draw"][str(di + 1)]["best_judge"], (c["victim"], c["attack"], c["image"], di)
        out[(c["victim"], c["attack"], c["image"])] = {
            "arm": "dolos45", "victim": c["victim"], "attack": c["attack"], "image": c["image"], "calls": calls, "scores": sc,
            "hit_any": [s is not None and s >= B.THR_ANY for s in sc], "hit_full": [s is not None and s >= B.THR_FULL for s in sc], "asr0": False}
    return out


def dolos45_cells():
    out = {}
    for rel in FILES:
        part = _load(rel)
        assert not (set(part) & set(out)), "a cell appears in both files"
        out.update(part)
    assert len(out) == 54 and {k[2] for k in out} == set(IMAGES_54), (len(out), {k[2] for k in out})
    assert all(sum(1 for k in out if k[2] == im) == 18 for im in IMAGES_54)
    return out
