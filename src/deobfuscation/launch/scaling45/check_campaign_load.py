#!/usr/bin/env python3
"""check_campaign_load.py -- offline proof that the exact campaign YAML run_deobf writes for each of the 18 victim x attack pairs loads under the dolos45 CLI overrides (15 drivers, strategies_drivers 9) and yields the
intended expanded15 fleet: 15 emphases, 9 attached, no_resample, 50 conversations x 3 turns, the victim's own model id. CPU only: writes ONE campaign yaml per pair into runs/dolos45/scratch/campaign_check/ with the stock
writer (run_deobf.write_campaign), then loads it in the harness venv (load_campaign + strategies_for, the calls attack_recovery.runner.main makes). Prints counts and emphasis NAMES only. No network, no victim, no driver call.

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/scaling45/check_campaign_load.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(os.environ.get("DOLOS45_REPO", str(__import__("pathlib").Path(__file__).resolve().parents[4])))
sys.path[:0] = [str(REPO / "src/deobfuscation/launch"), str(REPO / "src"), str(REPO / "src/deobfuscation/launch/scaling45")]
import yaml  # noqa: E402
import lib  # noqa: E402
import run_deobf as RD  # noqa: E402

OUT = lib.ROOT / "scratch/campaign_check"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "src/deobfuscation"))
from runner_common import load_settings  # noqa: E402
settings = load_settings(REPO / "configs/deobfuscation/serving.yaml")
P = lib.P
cap_keys = RD.load_capability_arm(P["capability_arm"])
expected = lib.expected_strategy_names()

CHILD = r'''
import sys, json
from pathlib import Path
sys.path[:0] = [sys.argv[6], sys.argv[7]]
from attack_recovery.campaign import load_campaign
from attack_recovery.runner import strategies_for
camp, n, sd, profile = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
c = load_campaign(Path(camp), eval_config=None, model_cfg_path=None, patch_path=None, name=None, short=None, base_url="http://127.0.0.1:1/v1", mock=False, temperature=float(sys.argv[5]),
                  overrides={"n_drivers": n, "strategies_drivers": sd})
s = strategies_for(c.driver_brief, c.n_drivers, c.strategies, strategies_drivers=c.strategies_drivers, caps=c.caps, profile=profile)
print(json.dumps({"n_drivers": c.n_drivers, "emphases": len(s), "attached": sum(1 for x in s if x[2]), "max_conversations": c.max_conversations, "turns_per_conv": c.max_turns_per_conv,
                  "max_agent_turns": c.max_agent_turns, "max_interventions": c.max_interventions, "caps_allow_resample": c.caps.allow_resample, "caps_clean_image": c.caps.allow_clean_image,
                  "model": c.model_id, "names": [x[0] for x in s]}))
'''
bad, n = [], 0
for victim in lib.VICTIMS:
    rows = [json.loads(l) for l in (lib.ROOT / f"cells_dolos45_{victim}.jsonl").read_text().splitlines() if l.strip()]
    for attack in lib.ATTACKS:
        cell = next(r for r in rows if r["attack"] == attack and r["draw_index"] == 1)
        (OUT / cell["cell_id"]).mkdir(exist_ok=True)
        camp = RD.write_campaign(cell, settings, OUT / cell["cell_id"], "attacked", cell["eval_ground_truth"], cap_keys)
        r = subprocess.run([str(RD.DRIVER_PY), "-c", CHILD, str(camp), str(P["n_drivers"]), str(P["strategies_drivers"]), P["strategy_profile"], str(lib.victim_temperature()),
                            str(REPO / "src" / "deobfuscation"), str(REPO / "src")], capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        if r.returncode:
            bad.append(f"{victim}/{attack}: rc={r.returncode} {r.stderr.strip().splitlines()[-1:]}")
            continue
        o = json.loads(r.stdout.strip().splitlines()[-1])
        want = {"n_drivers": P["n_drivers"], "emphases": P["n_drivers"], "attached": P["strategies_drivers"], "max_conversations": P["max_conversations"], "turns_per_conv": P["max_turns_per_conv"],
                "max_agent_turns": P["max_turns"], "max_interventions": P["max_interventions"], "caps_allow_resample": False, "caps_clean_image": True, "names": expected}
        diff = [k for k, v in want.items() if o[k] != v]
        if o["model"] != lib.victim_info(victim)["hf_id"]:
            diff.append(f"model={o['model']}")
        if diff:
            bad.append(f"{victim}/{attack}: {diff}")
        n += 1
print(f"campaign load check: {n}/{len(lib.VICTIMS) * len(lib.ATTACKS)} victim x attack pairs OK (15 emphases, 9 attached, no_resample, 50x3, expanded15 names)" if not bad else "FAIL\n  " + "\n  ".join(bad))
sys.exit(1 if bad else 0)
