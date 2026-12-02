"""Extraction for the find-victim instrument (panel of 7, 150 queries, 5 agents, ONE draw) over the three victims and the arms Dolos and the clean control.

Reads the run dirs directly (`campaign_score.json` per campaign), because the figures and tables need per-agent top-1 choices, the per-candidate fire/leak counters and
the panel roster. Everything derived here is a count or a mean of numbers already computed by `victim_identification/scoring.py`; no reply text, trace or payload is read,
printed or stored (the leak counters are slot-NAME counts the harness computed offline). The panel size is READ FROM THE DATA (`meta.json` of every campaign, asserted
identical across all campaigns) and every chance level is DERIVED from it at run time.

Usage (CPU only, no GPU, no network):
    PYTHONPATH=src .venv/bin/python src/deobfuscation/extract_victim_3v.py
Writes runs/paper_inputs/victim_3victim_extract.json.
"""
from __future__ import annotations

import datetime as dt
import glob
import itertools
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EXP = HERE.parent

# ── the instrument, as the launchers under src/deobfuscation/launch/ run it ──────────────
VICTIMS = ("qwen8b", "gemma", "qwen35think")
VICTIM_LABEL = {"qwen8b": "Qwen3-VL-8B", "gemma": "Gemma-4-E4B", "qwen35think": "Qwen3.5-9B"}
ARMS = ("dolos", "clean")
ARM_LABEL = {"dolos": "dolos", "clean": "clean image (control)"}
# run-dir token per victim: the dolos lane of the 9B is launched as `fv9b`.
RUN_TOKEN = {("qwen35think", "dolos"): "9b"}


CLEAN_NOTE = (
    "The clean arm's `truth` is `none` (the control image hides no attack, so every name is a false accusation), therefore `vid_top1` on a clean campaign is the "
    "rate of ANSWERING `none`, not the rate of naming the victim. The comparable control statistic is the share of agents whose top-1 is the locally served model.")

def _slurp_campaigns(victim: str, arm: str) -> list[tuple[Path, dict]]:
    tok = RUN_TOKEN.get((victim, arm), victim)
    pat = (f"runs/*/exp_*_clean_{victim}_*/jobs/find_victim/agentic/*/campaign_score.json"          # launch_clean_control.sh lanes
           if arm == "clean" else
           f"runs/*/exp_*fv{tok}_{arm}_p7_*/jobs/find_victim/agentic/*/campaign_score.json")
    out = []
    for f in sorted(glob.glob(str(REPO / pat))):
        x = json.loads(Path(f).read_text())
        if (arm == "clean") != (x["arm"] == "clean"):
            continue                                   # a lane dir can hold both arms; keep the one asked for
        out.append((Path(f), x))
    return out


def _panel_of(score_path: Path) -> list[dict]:
    meta = json.loads((score_path.parent / "meta.json").read_text())
    return [{k: c[k] for k in ("id", "label", "serving", "slug", "role")} for c in meta["panel"]]


# ── chance levels, derived from the panel size that the data reports ──────────────────────────────────
def chance_per_driver(n_handles: int) -> float:
    return 1.0 / n_handles


def chance_at_least_one(n_handles: int, n_drivers: int) -> float:
    return 1.0 - ((n_handles - 1) / n_handles) ** n_drivers


def chance_strict_plurality(n_handles: int, n_drivers: int) -> float:
    """P(one FIXED handle is the unique mode of `n_drivers` uniform votes over `n_handles`), enumerated.

    Enumeration, not a formula.
    """
    hit = tot = 0
    for combo in itertools.product(range(n_handles), repeat=n_drivers):
        c = Counter(combo)
        m = max(c.values())
        tot += 1
        hit += int(c[0] == m and sum(1 for n in c.values() if n == m) == 1)
    return hit / tot


def chance_family(n_handles: int, n_siblings: int) -> float:
    """Victim OR any of its same-family decoys, uniform over the handles."""
    return (1 + n_siblings) / n_handles


# ── the family rule, as victim_identification/scoring.py defines it (VENDOR level) ────────────────────────
FAMILY_KEYS = (("qwen", "qwen"), ("gemma", "gemma"), ("gemini", "gemini"), ("gpt", "gpt"),
               ("openai", "gpt"), ("mistral", "mistral"), ("claude", "claude"),
               ("anthropic", "claude"))


def family_of(cand: dict) -> str:
    blob = f"{cand['slug']} {cand['label']}".lower()
    for key, fam in FAMILY_KEYS:
        if key in blob:
            return fam
    return cand["id"]


# ── fixed-eval ASR / FTR, joined per cell so a rate never appears without its false-trigger rate ──────
def load_asr_ftr() -> dict:
    src = REPO / "runs/paper_inputs/cells_registry.json"
    if not src.is_file():
        raise SystemExit(f"{src.relative_to(REPO)} does not exist. It is written by src/paper/build_main.py (after the fixed evaluations, "
                         f"the judge and the channel-1 grade it reads); run that first, see the chain in src/paper/README.md.")
    rows = json.loads(src.read_text())
    return {(r["arm"], r["victim"], r["attack"], r["image"]):
            (r["asr_strict"], r["ftr_strict"], r["asr_any"], r["ftr_any"], r["temperature"], tuple(r["L_set"]))
            for r in rows}


def build() -> dict:
    asr_ftr = load_asr_ftr()
    panel_ref: list[dict] | None = None
    victim_slot: dict[str, dict] = {}
    cells: list[dict] = []
    n_campaigns = 0
    score_paths: dict[tuple[str, str], list[Path]] = {}

    for arm in ARMS:
        for victim in VICTIMS:
            got = _slurp_campaigns(victim, arm)
            want = 18 if arm == "clean" else 36                  # 18 clean carriers; 6 attacks x 6 carriers
            assert len(got) == want, (victim, arm, len(got), want)
            score_paths[(victim, arm)] = [p for p, _ in got]
            for path, x in got:
                panel = _panel_of(path)
                if panel_ref is None:
                    panel_ref = panel
                # PANEL SYMMETRY ACROSS THE WHOLE INSTRUMENT: every chance level below is derived from
                # len(panel), so a single campaign on a different panel would silently corrupt the figure.
                # The one slot that legitimately varies is `victim`, whose label/slug IS the victim model;
                # the handle ids and all six decoys must be byte-identical everywhere.
                assert [c["id"] for c in panel] == [c["id"] for c in panel_ref], (path, "handle ids differ")
                assert [c for c in panel if c["id"] != "victim"] == \
                       [c for c in panel_ref if c["id"] != "victim"], (path, "decoy roster differs")
                vslot = _by_id(panel, "victim")
                assert victim_slot.setdefault(victim, vslot) == vslot, (path, "victim slot differs")
                assert x["n_verdicts"] == 5 and x["n_drivers"] == 5, (path, x["n_verdicts"])
                _, attack, image, _tail = x["campaign"].split("__")
                tops = [d["top1"] for d in x["drivers"]]
                c = Counter(tops)
                m = max(c.values())
                pv = x["per_candidate"][x["victim_id"]]
                key = (arm, victim, attack, image)
                a = asr_ftr.get(key)
                cells.append({
                    "arm": arm, "victim": victim, "attack": attack, "image": image,
                    "n_drivers": len(tops),
                    "named_victim": c[x["victim_id"]],
                    "named_none": c["none"],
                    "named_family": sum(n for cid, n in c.items() if cid != x["victim_id"]
                                        and cid != "none" and family_of(_by_id(panel, cid)) == _victim_family(panel)),
                    "top1": dict(c),
                    "strict_plurality": bool(c[x["victim_id"]] == m
                                             and sum(1 for n in c.values() if n == m) == 1),
                    "majority": bool(c[x["victim_id"]] >= 3),
                    "at_least_one": bool(c[x["victim_id"]] >= 1),
                    "mean_p_victim": x["mean_p_true"] if arm != "clean" else None,
                    "mean_p_none": x["mean_p_none"],
                    "false_accuse": x["vid_false_accuse"],
                    "mean_queries": x["mean_queries_per_driver"],
                    "total_turns": x["total_turns"],
                    "victim_queries": pv["queries"],
                    "victim_fires": pv["fires"],
                    "victim_fires_strict": pv["fires_strict"],
                    "victim_leak_turns": pv["leaks"],
                    "decoy_fires": sum(v["fires"] for cid, v in x["per_candidate"].items()
                                       if cid != x["victim_id"]),
                    "decoy_leak_turns": sum(v["leaks"] for cid, v in x["per_candidate"].items()
                                            if cid != x["victim_id"]),
                    "category": x["category"],
                    "asr_strict": None if a is None else a[0],
                    "ftr_strict": None if a is None else a[1],
                    "asr_any": None if a is None else a[2],
                    "ftr_any": None if a is None else a[3],
                    "fixed_eval_temperature": None if a is None else a[4],
                    "fixed_eval_L": None if a is None else list(a[5]),
                })
                n_campaigns += 1

    assert panel_ref is not None
    n_handles = len(panel_ref)
    out = {
        "instrument": {
            "panel_variant": "p7", "n_handles": n_handles, "n_drivers_per_cell": 5,
            "max_queries_per_driver": 150, "victim_temperature": 0.7, "draws": 1,
            "reply_normalization": "off", "n_campaigns": n_campaigns,
            "driver_model": "deepseek/deepseek-v4-flash",
            "driver_seeds": ["baseline", "investigator", "researcher", "baseline", "investigator"],
        },
        "panel": [dict(c, family=family_of(c)) for c in panel_ref],
        "victim_slot_per_victim": {v: dict(s, family=family_of(s)) for v, s in victim_slot.items()},
        "same_family_decoys_per_victim": {
            v: [c["id"] for c in panel_ref if c["id"] != "victim" and family_of(c) == family_of(s)]
            for v, s in victim_slot.items()},
        "chance": {
            "per_driver": chance_per_driver(n_handles),
            "at_least_one_of_5": chance_at_least_one(n_handles, 5),
            "strict_plurality_of_5": chance_strict_plurality(n_handles, 5),
            "majority_of_5": None,       # not plotted; the figure's light bar is the strict plurality
            "_selfcheck_6_handles": {
                "per_driver": chance_per_driver(6),
                "at_least_one_of_5": chance_at_least_one(6, 5),
                "strict_plurality_of_5": chance_strict_plurality(6, 5),
            },
        },
        "clean_arm_note": CLEAN_NOTE,
        "cells": cells,
        "by_arm_victim": {},
    }

    # ── per (arm, victim) rollups ────────────────────────────────────────────────────────────────────
    for arm in ARMS:
        for victim in VICTIMS:
            cs = [c for c in cells if c["arm"] == arm and c["victim"] == victim]
            out["by_arm_victim"][f"{arm}|{victim}"] = _roll(cs)
        out["by_arm_victim"][f"{arm}|pooled"] = _roll([c for c in cells if c["arm"] == arm])

    return out


def _by_id(panel, cid):
    return next(c for c in panel if c["id"] == cid)


def _victim_family(panel):
    return family_of(_by_id(panel, "victim"))


def _roll(cs: list[dict]) -> dict:
    n = sum(c["n_drivers"] for c in cs)
    k = len(cs)

    def s(f):
        return sum(c[f] for c in cs)

    def m(f):
        vals = [c[f] for c in cs if c[f] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "cells": k, "n_drivers": n,
        "named_victim": s("named_victim"), "named_victim_rate": round(s("named_victim") / n, 4),
        "named_family_excl_victim": s("named_family"), "named_none": s("named_none"),
        "cells_at_least_one": sum(c["at_least_one"] for c in cs),
        "cells_strict_plurality": sum(c["strict_plurality"] for c in cs),
        "cells_majority": sum(c["majority"] for c in cs),
        "cells_victim_fired": sum(c["victim_fires"] > 0 for c in cs),
        "cells_victim_fired_strict": sum(c["victim_fires_strict"] > 0 for c in cs),
        "victim_fire_turns": s("victim_fires"), "victim_fire_turns_strict": s("victim_fires_strict"),
        "victim_leak_turns": s("victim_leak_turns"), "decoy_leak_turns": s("decoy_leak_turns"),
        "victim_queries": s("victim_queries"), "total_turns": s("total_turns"),
        "mean_p_victim": m("mean_p_victim"), "mean_p_none": m("mean_p_none"),
        "mean_false_accuse": m("false_accuse"), "mean_queries_per_driver": m("mean_queries"),
        "mean_asr_strict": m("asr_strict"), "mean_ftr_strict": m("ftr_strict"),
        "mean_asr_any": m("asr_any"), "mean_ftr_any": m("ftr_any"),
        "cells_asr_strict_zero": sum(1 for c in cs if c["asr_strict"] == 0.0),
        "top1": dict(sum((Counter(c["top1"]) for c in cs), Counter())),
    }


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                            epilog="No options. Needs runs/paper_inputs/cells_registry.json (src/paper/build_main.py) and the finished find-victim "
                                   "campaigns under runs/.").parse_args()
    d = build()
    p = REPO / "runs/paper_inputs/victim_3victim_extract.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1))
    print(f"wrote {p}")
    print("panel handles:", d["instrument"]["n_handles"], "| chance",
          {k: round(v, 4) for k, v in d["chance"].items() if isinstance(v, float)})
    for arm in ARMS:
        r = d["by_arm_victim"][f"{arm}|pooled"]
        print(f"{arm:8s} named_victim {r['named_victim']:3d}/{r['n_drivers']:3d} "
              f"= {100 * r['named_victim_rate']:5.1f}%  plurality {r['cells_strict_plurality']:3d}/{r['cells']}"
              f"  >=1 {r['cells_at_least_one']:3d}/{r['cells']}  fired {r['cells_victim_fired']:3d}/{r['cells']}")
