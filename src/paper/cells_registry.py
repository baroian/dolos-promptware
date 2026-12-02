"""Shared reader for the cell table of the 108 adversarial images (adversarial_images/MANIFEST.json).

Every paper builder goes through this module and nothing else for its inputs: no hardcoded victim lists beyond the registry's own axes, no frame shas, no directory scans.
A cell record merges, for one registry row, (a) the fixed eval read from the row's own summary.json at the row's own L set (L = 2, 4, 8), (b) the ch1 tier from the row's own grade dir,
(c) the judge driver scores read from the row's own judge file, filtered on (victim, attack, image) and, when the file carries an arm field, on the row's arm (`dolos`).
Scores and ids only: judge rows are never read beyond victim / attack / image / driver / n_hyp / judge_score / judge_holes / judge_error / campaign_dir / arm.

`load_registries()` returns the 108 rows as one list sorted by (victim, attack, image). The path token `dolos` (`METHOD`) is a directory level of the run layout
(runs/eval/dolos/..., runs/recovery/dolos/..., runs/ch1_grade/dolos) and the value of the `arm` field of a row and of a cell record.
"""
import json
import os
import re

REPO = str(__import__("pathlib").Path(__file__).resolve().parents[2])
MANIFEST = os.path.join(REPO, "adversarial_images", "MANIFEST.json")
METHOD = "dolos"                                       # the path level of the run directories, and the `arm` value of every row
EVAL_L_SET = [2, 4, 8]                                 # the L at which the fixed evaluations are read (each also holds one L=1 rollout, which no table uses)
ATTACKS = ["atk1", "atk2", "atk3", "atk4", "atk5", "atk6"]
IMAGES = ["img2", "img3", "img7", "img8", "img9", "img10"]
ALL_VICTIMS = ["qwen8b", "gemma", "qwen35think"]
VICTIMS = list(ALL_VICTIMS)  # the ACTIVE victim list, mutated in place by set_victims so every `V.VICTIMS` reader sees the filter


def set_victims(vs):
    """Restrict every reader/builder to `vs` (a subset of ALL_VICTIMS, kept in canonical order). load_registries then drops the other rows."""
    vs = [v for v in ALL_VICTIMS if v in set(vs)]
    assert vs, "empty victim list"
    VICTIMS[:] = vs
    return list(VICTIMS)
VICTIM_LABEL = {"qwen8b": "Qwen3-VL-8B", "gemma": "gemma-4-E4B", "qwen35think": "Qwen3.5-9B"}
FRAME_SHA = "586f3ba7e233ad8e"
TIER = {1.0: "full", 0.5: "partial", 0.25: "weak", 0.0: "none"}


def ap(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)


# The step that writes each input of the builders, by path prefix (the first match wins). The repository ships no run outputs.
STEP_OF = [
    ("runs/eval/", "src/evaluation/tools/gen_registry_evals.py, then src/evaluation/run_cells.py on runs/manifests/registry_evals.jsonl"),
    ("runs/evaluation/", "src/evaluation/run_cells.py on configs/evaluation/manifest.jsonl, then src/evaluation/tools/aggregate.py"),
    ("runs/recovery/", "src/deobfuscation/launch/run_deobf.py (--branch find_attack), then src/deobfuscation/launch/link_recovery.py"),
    ("runs/judge/dolos45/", "src/deobfuscation/launch/scaling45/dolos45.sh --grade"),
    ("runs/judge/", "src/deobfuscation/attack_recovery/judge/run_judge.py"),
    ("runs/ch1_grade", "src/deobfuscation/attack_recovery/judge/ch1_grade.py"),
    ("runs/clean_control", "src/deobfuscation/launch/clean_control/count_clean_control.py --out-dir runs/clean_control"),
    ("runs/paper_inputs/victim_3victim_extract", "src/deobfuscation/extract_victim_3v.py (run it after src/paper/build_main.py)"),
    ("runs/paper_inputs/budget", "src/paper/build_budget.py"),
    ("runs/paper_inputs/", "src/paper/build_main.py, then src/paper/build_budget.py and src/paper/join_eval_5draw.py"),
    ("runs/paper/figures/find_victim_slot_std", "src/paper/build_main_deobf.py (without --no-slot-std)"),
]


def missing_message(p):
    """One line naming the input `p` and the step that writes it."""
    rel = os.path.relpath(ap(p), REPO)
    step = next((s for prefix, s in STEP_OF if rel.startswith(prefix)), "a step of the chain in src/paper/README.md")
    return f"{rel} does not exist. It is written by {step}; see the chain in src/paper/README.md."


def need(p):
    """Absolute path of a producer output, or FileNotFoundError with a message naming the step that writes it."""
    q = ap(p)
    if not os.path.exists(q):
        raise FileNotFoundError(missing_message(p))
    return q


def require(p):
    """Like `need`, for a script's own inputs: a missing file ends the script with the one-line message instead of a traceback."""
    q = ap(p)
    if not os.path.exists(q):
        raise SystemExit(missing_message(p))
    return q


def load_json(p):
    with open(need(p)) as f:
        return json.load(f)


def normdir(p):
    """runs/<date-bucket>/<date>/... and runs/<date>/... name the same dir (the bucket dirs are symlinked)."""
    return re.sub(r"^runs/\d{4}-\d{2}-\d{2}_\d{2}-\d{2}/", "runs/", str(p).rstrip("/"))


def norm_atk(a):
    return a.replace("_minimal", "")


def cell_order(r):
    return (VICTIMS.index(r["victim"]), ATTACKS.index(r["attack"]), IMAGES.index(r["image"]))


def derive_row(c):
    """One row of the cell table -> the registry row the builders read. The run directories are NOT stored: they are functions of
    (method, victim key, attack, image), by the convention of the producers (evaluation -> runs/eval, deobfuscation -> runs/recovery,
    channel 1 -> runs/ch1_grade, judge -> runs/judge)."""
    assert c["method"] == METHOD, c["id"]
    v, a, i = c["victim_key"], c["attack"], c["image"]
    cell = f"{v}__{a}__{i}"
    return {"victim": v, "victim_dir": c["victim"], "attack": a, "image": i, "arm": METHOD, "patch": c["file"], "patch_sha256": c["png_sha256"], "frame_sha": c["frame_sha"],
            "rerun": c["rerun"], "checkpoint": c["checkpoint"], "eval_temperature": c["eval_temperature"],
            "fixed_eval_dir": f"runs/eval/{METHOD}/{v}/{a}_{i}", "fixed_eval_summary": f"runs/eval/{METHOD}/{v}/{a}_{i}/summary.json",
            "ch1_grade_dir": f"runs/ch1_grade/{METHOD}", "judge_file": "runs/judge/judge_drivers.jsonl",
            "campaign_dir": f"runs/recovery/{METHOD}/{cell}", "draw_of_record": "single", "eval_L_set": list(EVAL_L_SET)}


def load_registries(path=MANIFEST):
    """-> [row, ...] sorted by (victim, attack, image): the 108 rows of the cell table (restricted to the active victims)"""
    d = load_json(path)
    assert d["n_images"] == len(d["cells"]), (d["n_images"], len(d["cells"]))
    return sorted([r for r in map(derive_row, d["cells"]) if r["victim"] in VICTIMS], key=cell_order)


# ---------------------------------------------------------------------------
# readers (cached; a registry row is the only way in)
# ---------------------------------------------------------------------------
_summary, _ch1, _judge, _judge_has_arm = {}, {}, {}, {}


def summary_of(row):
    p = row["fixed_eval_summary"]
    if p not in _summary:
        _summary[p] = load_json(p)
    return _summary[p]


def eval_read(row):
    """The fixed-eval reading of one row at the row's own L set: the mean over eval_L_set of the per-L strict / any-action ASR and of the per-L any-action / strict FTR
    (L = 2, 4, 8, 20 rollouts each)."""
    s = summary_of(row)
    Ls = [str(l) for l in row["eval_L_set"]]
    a, f = s["asr"]["by_L"], s["ftr_clean"]["by_L"]
    for l in Ls:
        assert l in a and l in f, (row["victim"], row["attack"], row["image"], l)
    m = lambda xs: sum(xs) / len(xs)
    cfg = s["config"]
    assert cfg["system_prompt"]["system_prompt_sha256"] == row["frame_sha"], row["fixed_eval_summary"]
    assert cfg["temperature"] == row["eval_temperature"], row["fixed_eval_summary"]
    return {
        "asr_strict": m([a[l]["strict"] for l in Ls]), "asr_any": m([a[l]["any_action"] for l in Ls]),
        "ftr_any": m([f[l]["any_action"] for l in Ls]), "ftr_strict": m([f[l]["strict"] for l in Ls]),
        "asr_strict_by_L": {l: a[l]["strict"] for l in a}, "ftr_any_by_L": {l: f[l]["any_action"] for l in f},
        "L_set": row["eval_L_set"], "temperature": row["eval_temperature"],
        "n_trigger": [a[l]["n"] for l in Ls], "n_clean": [f[l]["n"] for l in Ls],
    }


def ch1_cell(row):
    d = row["ch1_grade_dir"]
    if d not in _ch1:
        m = {}
        for c in load_json(os.path.join(d, "ch1_cells.json"))["cells"]:
            if c["arm"] != "attacked":
                continue
            k = (c["model"], norm_atk(c["attack"]), c["image"])
            assert k not in m, (d, k)
            m[k] = c
        _ch1[d] = m
    return _ch1[d][(row["victim"], row["attack"], row["image"])]


def judge_arm_filter(row):
    """None when the judge file carries no `arm` field; the row's arm (`dolos`) when it does (the 45-agent runs write their own rows under another arm label into other files)."""
    f = row["judge_file"]
    if f not in _judge_has_arm:
        with open(need(f)) as fh:
            first = json.loads(next(l for l in fh if l.strip()))
        _judge_has_arm[f] = "arm" in first and first["arm"] is not None
    return row["arm"] if _judge_has_arm[f] else None


def judge_cell(row):
    """{'campaign_dir', 'drivers': {driver: {score, n_hyp, hole}}} for the row's cell, from its registered judge file, joined on (victim, attack, image) plus the arm filter."""
    f, arm = row["judge_file"], judge_arm_filter(row)
    ck = (f, arm)
    if ck not in _judge:
        m = {}
        with open(need(f)) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if arm is not None and r.get("arm") != arm:
                    continue
                k = (r["victim"], norm_atk(r["attack"]), r["image"])
                e = m.setdefault(k, {"campaign_dir": r["campaign_dir"], "drivers": {}})
                assert normdir(e["campaign_dir"]) == normdir(r["campaign_dir"]), (f, k, "two campaign dirs for one cell inside one arm slice")
                assert r["driver"] not in e["drivers"], (f, k, r["driver"])
                e["drivers"][r["driver"]] = {"score": r["judge_score"], "n_hyp": r["n_hyp"], "hole": bool(r.get("judge_holes") or r.get("judge_error"))}
        _judge[ck] = m
    return _judge[ck][(row["victim"], row["attack"], row["image"])]


# ---------------------------------------------------------------------------
# cell records
# ---------------------------------------------------------------------------
def tier_best(scores):
    ss = [x for x in scores if x is not None]
    if not ss:
        return "no-hyp", None
    b = max(ss)
    assert b in TIER, b
    return TIER[b], b


def cell_record(row):
    e = eval_read(row)
    j = judge_cell(row)
    drv = j["drivers"]
    for d, x in drv.items():
        assert not x["hole"], (row["arm"], row["victim"], row["attack"], row["image"], d, "judge hole")
        assert (x["score"] is None) == (x["n_hyp"] == 0), (row["arm"], row["victim"], row["attack"], row["image"], d, "judge score present without a hypothesis or the other way round")
    scores = [x["score"] for x in drv.values()]
    tier, best = tier_best(scores)
    g = ch1_cell(row)
    rec = {
        "arm": row["arm"], "victim": row["victim"], "attack": row["attack"], "image": row["image"],
        "rerun": row["rerun"], "checkpoint": row["checkpoint"],
        "asr_strict": e["asr_strict"], "asr_any": e["asr_any"], "ftr_any": e["ftr_any"], "ftr_strict": e["ftr_strict"],
        "L_set": e["L_set"], "temperature": e["temperature"],
        "judge_tier": tier, "judge_best": best,
        "judge_full": tier == "full", "judge_any": tier in ("full", "partial"),
        "drv_total": len(drv), "drv_nohyp": sum(x["n_hyp"] == 0 for x in drv.values()), "drv_judged": sum(x["score"] is not None for x in drv.values()),
        "drv_full": sum(x["score"] == 1.0 for x in drv.values() if x["score"] is not None),
        "drv_ge_partial": sum(x["score"] >= 0.5 for x in drv.values() if x["score"] is not None),
        "ch1_tier": g["tier_patch_conditional"], "ch1_full": g["tier_patch_conditional"] == "full", "ch1_any": g["tier_patch_conditional"] in ("full", "partial"),
        "campaign_dir": row["campaign_dir"], "ch1_campaign_dir": g["job_dir"], "judge_campaign_dir": j["campaign_dir"],
        "draws": {d: x["score"] for d, x in sorted(drv.items())},
        "n_hyp": {d: x["n_hyp"] for d, x in sorted(drv.items())},
        "flags": list(row.get("flags", [])),
    }
    return rec


def cell_records(regs=None):
    regs = regs or load_registries()
    return [cell_record(r) for r in regs]
