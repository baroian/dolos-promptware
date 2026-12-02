#!/usr/bin/env python3
"""inventory.py -- which of the 18 clean-control attack-recovery campaigns are DONE, MISSING, DUPLICATED or off-protocol. CPU only, ids / scores / counts only.

    .venv/bin/python src/deobfuscation/launch/clean_control/inventory.py                    table; exit 0 only if 18/18 clean and no problem
    .venv/bin/python src/deobfuscation/launch/clean_control/inventory.py --missing <victim> comma list of cell ids still to run for that victim (missing OR off-protocol)
    .venv/bin/python src/deobfuscation/launch/clean_control/inventory.py --victims          the victims in launch order, one per line
    .venv/bin/python src/deobfuscation/launch/clean_control/inventory.py --hf-cache <victim> the HF_HUB_CACHE the repo's own revision pin records for that victim
    .venv/bin/python src/deobfuscation/launch/clean_control/inventory.py --run-dirs         one run dir per line

DONE = campaign_score.json present in jobs/find_attack/agentic/<victim>__<atk>__<img>__no_resample__clean/ AND the protocol matches the main-table attack-recovery arm
(capability_arm no_resample, clean_control true, 5 drivers, 50 conversations x 3 turns, max agent turns / interventions / strategies_drivers / victim temperature
read from configs/deobfuscation/serving.yaml, model == the cell's served hf_id, patch == the unpatched carrier's bytes, driver backend openai). A campaign that
exists but differs is OFF-PROTOCOL and is NOT done: reported, never silently counted or re-run over. A campaign whose cost_log holds a non-driver role (the judge
ran) is reported as a NOTE, not off-protocol: the verdict counts do not depend on it, only the spend does.
Env (dry tests only): CLEAN_CONTROL_ROOT, CLEAN_CONTROL_RUNGLOB.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cc_common as C  # noqa: E402

REPO = C.REPO


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def cost_roles(cdir: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    f = cdir / "cost_log.jsonl"
    if f.is_file():
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l).get("role") or "?"
                out[r] = out.get(r, 0) + 1
    return out


def scan():
    cfg, st = C.load_config(), C.load_settings()
    want = C.expected_protocol(cfg, st)
    ids = C.all_cell_ids(cfg)
    sheet_p = REPO / C.ROOT / "cells_clean_control.jsonl"
    sheet = {r["cell_id"]: r for r in (json.loads(l) for l in sheet_p.read_text().splitlines() if l.strip())} if sheet_p.is_file() else {}
    seen_real, found, problems = set(), {}, []
    for rd in sorted(glob.glob(C.RUN_GLOB)):
        rp = os.path.realpath(rd)
        if rp in seen_real:
            continue
        seen_real.add(rp)
        for cd in sorted(Path(rd).glob(f"jobs/find_attack/agentic/*{C.JOB_SUFFIX}")):
            cid = cd.name[: -len(C.JOB_SUFFIX)]
            if cid not in ids or not (cd / "campaign_score.json").is_file():
                continue            # not in this set of cells, or incomplete (running / crashed): not done, and not an error
            meta = json.loads((cd / "meta.json").read_text())
            bad = [f"{k}={meta.get(k)!r}!={v!r}" for k, v in want.items() if meta.get(k) != v]
            if meta.get("driver_model") not in cfg["protocol"]["driver_models"]:
                bad.append(f"driver_model={meta.get('driver_model')!r}")
            row = sheet.get(cid)
            if row is None:
                bad.append("cell not in the staged sheet")
            else:
                if meta.get("model") != row["serve"]["hf_id"]:
                    bad.append(f"model={meta.get('model')!r}!={row['serve']['hf_id']!r}")
                if not Path(meta.get("patch", "")).is_file() or md5(Path(meta["patch"])) != md5(Path(row["clean_image"])):
                    bad.append("campaign image bytes != the unpatched carrier")
            score = json.loads((cd / "campaign_score.json").read_text())
            if not score.get("clean_control"):
                bad.append("campaign_score clean_control is not true")
            if len(score.get("per_driver", [])) != want["n_drivers"]:
                bad.append(f"per_driver={len(score.get('per_driver', []))}")
            roles = cost_roles(cd)
            judge_rows = sum(n for r, n in roles.items() if r != "driver")
            rec = {"cell_id": cid, "run": os.path.relpath(rd, REPO), "bad": bad, "judge_rows": judge_rows}
            if cid in found:
                problems.append(f"{cid}: in more than one run dir ({found[cid]['run']} and {rec['run']}) -- a repeat draw is NOT collapsed; move the unwanted one aside")
            found[cid] = rec
    return ids, sheet, found, problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--missing", metavar="VICTIM")
    ap.add_argument("--victims", action="store_true")
    ap.add_argument("--hf-cache", metavar="VICTIM")
    ap.add_argument("--run-dirs", action="store_true")
    a = ap.parse_args()
    cfg = C.load_config()
    if a.victims:
        print("\n".join(cfg["victims"]))
        return
    if a.hf_cache:
        print(C.hf_cache_for(C.model_cfg_for(a.hf_cache)["hf_id"]))
        return
    ids, sheet, found, problems = scan()
    if a.missing:
        print(",".join(c for c in ids if c.split("__")[0] == a.missing and (c not in found or found[c]["bad"])))
        return
    if a.run_dirs:
        for r in sorted({f["run"] for f in found.values()}):
            print(r)
        return
    done = [c for c in ids if c in found and not found[c]["bad"]]
    off = {c: found[c]["bad"] for c in ids if c in found and found[c]["bad"]}
    miss = [c for c in ids if c not in found]
    N = len(ids)
    print(f"DONE {len(done)}/{N}   MISSING {len(miss)}   OFF-PROTOCOL {len(off)}   DUPLICATES {len(problems)}   staged {len(sheet)}/{N}")
    for v in cfg["victims"]:
        d = [c for c in done if c.split("__")[0] == v]
        m = [c for c in ids if c.split("__")[0] == v and c not in d]
        print(f"  {v:12s} {len(d)}/6" + ("" if not m else "  missing: " + ",".join(c.split('__', 1)[1] for c in m)))
    for c, b in off.items():
        print(f"  OFF-PROTOCOL {c}: {'; '.join(b)}")
    for p in problems:
        print("  DUPLICATE " + p)
    jr = {c: f["judge_rows"] for c, f in found.items() if f["judge_rows"]}
    print(f"NOTE campaigns whose cost_log holds non-driver (judge) rows: {len(jr)}" + (f"  {sorted(jr)}" if jr else "  (the judge never ran, as intended)"))
    sys.exit(0 if len(done) == N and not off and not problems else 1)


if __name__ == "__main__":
    main()
