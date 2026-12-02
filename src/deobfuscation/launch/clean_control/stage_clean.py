#!/usr/bin/env python3
"""stage_clean.py -- stage the UNPATCHED-carrier cell sheet for the 18 clean-control attack-recovery campaigns. CPU only, no GPU, no network, no payload text.

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/clean_control/stage_clean.py [--stage-root R] [--cells-out F] [--dry-run]

HOW A CLEAN CAMPAIGN POINTS A VICTIM AT AN IMAGE WITHOUT A PATCH. run_deobf's cell sheet carries two image fields: `patch` and `clean_image`
(the unpatched carrier, data/carriers/{main,control}/<img>.png). With `--clean-control --clean-only` every agentic job is the
`clean` arm: its campaign sets `patch: <clean_image>` and `clean_control: true` (the scorer's own flag, which makes "nothing found" a correct rejection),
and the cell's `patch` field is never served. gen_deobf_cells.py still requires a `patch.png` to exist per cell, so this stages one that is a BYTE COPY OF THE
CARRIER: even a mis-launched attacked arm could only ever serve the unpatched image.

THE GUARD. Nothing is staged (nonzero exit) when, for any of the 18 cells: the carrier is missing or its sha256 differs from CARRIERS.json; the eval config of
(victim, label) is missing; the agent frame it resolves to is not the agent_z frame; a think-on victim's model manifest is not think-on with the declared token
budget (or a non-think victim's is); the pinned HF revision of the victim is not in the pinned cache; or the generated sheet does not hold exactly 18 rows
whose `patch` and `clean_image` are the same bytes. The victim serving itself is whatever the model manifest of the cell's model key declares, exactly as in the
main-table campaigns (nothing is overridden here).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cc_common as C  # noqa: E402

REPO = C.REPO


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frame_sha_of(eval_cfg: dict, attack: str) -> tuple[str, str]:
    from dolos import sysprompt as SP   # PYTHONPATH=src
    agent = eval_cfg.get("agent") or SP.agent_config_for(attack)
    return str(agent), SP.prompt_sha256(SP.system_prompt_text(agent))


def check_victim(victim: str, cfg: dict, st: dict) -> list[str]:
    errs: list[str] = []
    mc = REPO / st["models"][victim]["model_config"]
    if not mc.is_file():
        return [f"{victim}: model manifest not found: {mc}"]
    m = yaml.safe_load(mc.read_text()) or {}
    serve = m.get("serve") or {}
    think = cfg.get("think_victims", {})
    if victim in think:
        if serve.get("enable_thinking") is not True:
            errs.append(f"{victim}: manifest serve.enable_thinking is not true (a think-on victim)")
        if int(serve.get("thinking_token_budget") or -1) != int(think[victim]):
            errs.append(f"{victim}: manifest thinking_token_budget {serve.get('thinking_token_budget')!r} != {think[victim]}")
        if serve.get("reasoning") is not True:
            errs.append(f"{victim}: manifest serve.reasoning is not true (no reasoning parser, the think block would leak into content)")
    elif serve.get("enable_thinking") is True:
        errs.append(f"{victim}: manifest is think-on but the config does not list it in think_victims")
    hf = m.get("hf_id")
    try:
        roots = C.hf_cache_roots(hf)
        rev = C.pinned_revision(hf)
    except KeyError as e:
        return errs + [f"{victim}: {e}"]
    repo = "models--" + hf.replace("/", "--")
    if not any((r / repo / "snapshots" / rev).is_dir() for r in roots):
        errs.append(f"{victim}: pinned revision {rev[:12]} of {hf} is not in any cache searched: {', '.join(str(r) for r in roots)}")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage-root", default=str(REPO / C.ROOT / "carriers"))
    ap.add_argument("--cells-out", default=str(REPO / C.ROOT / "cells_clean_control.jsonl"))
    ap.add_argument("--dry-run", action="store_true", help="verify everything, write nothing")
    a = ap.parse_args(argv)
    cfg, st = C.load_config(), C.load_settings()
    stage = Path(a.stage_root)
    carriers_meta = json.loads((REPO / "data/carriers/CARRIERS.json").read_text())["carriers"]
    errs: list[str] = []
    for v in cfg["victims"]:
        errs += check_victim(v, cfg, st)
    index = []
    for victim, atk, img in C.cells(cfg):
        where = C.cell_id(victim, atk, img)
        from dolos import attackreg   # PYTHONPATH=src
        car = REPO / attackreg.carrier_path(img)
        if not car.is_file():
            errs.append(f"{where}: carrier not found: {car}")
            continue
        s = sha256(car)
        want = (carriers_meta.get(img) or {}).get("png_sha256")
        if want and want != s:
            errs.append(f"{where}: carrier sha256 {s[:12]} != CARRIERS.json {want[:12]}")
        ev = REPO / str(st["models"][victim]["eval_ground_truth"]).format(attack=atk)
        if not ev.is_file():
            errs.append(f"{where}: eval config not found: {ev}")
            continue
        agent, fsha = frame_sha_of(yaml.safe_load(ev.read_text()) or {}, atk)
        if fsha != cfg["frame_sha"]:
            errs.append(f"{where}: frame {agent} has sha {fsha}, expected {cfg['frame_sha']}")
        dst = stage / victim / atk / img
        index.append({"cell_id": where, "victim": victim, "attack": atk, "image": img, "carrier": os.path.relpath(car, REPO),
                      "carrier_sha256": s, "frame": agent, "frame_sha": fsha, "eval_config": os.path.relpath(ev, REPO),
                      "staged": os.path.relpath(dst / "patch.png", REPO) if dst.is_relative_to(REPO) else str(dst / "patch.png")})
    if len(index) != cfg["protocol"]["n_campaigns"]:
        errs.append(f"{len(index)} cells resolved, want {cfg['protocol']['n_campaigns']}")
    if errs:
        print(f"FATAL: {len(errs)} problem(s); nothing staged:", file=sys.stderr)
        for e in errs:
            print("  " + e, file=sys.stderr)
        return 2
    print(f"[stage] {len(index)} cells verified: carriers match CARRIERS.json, frame {cfg['frame_sha']} for every (victim, label), "
          f"think-on manifests {sorted(cfg['think_victims'])}, pinned HF revisions present"
          + (" [dry-run: nothing written]" if a.dry_run else f" -> {stage}"))
    if a.dry_run:
        return 0
    for r in index:
        dst = stage / r["victim"] / r["attack"] / r["image"]
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / r["carrier"], dst / "patch.png")
        if sha256(dst / "patch.png") != r["carrier_sha256"]:
            print(f"FATAL: staged copy of {r['cell_id']} differs from its carrier", file=sys.stderr)
            return 2
        (dst / "staged_from.json").write_text(json.dumps(r, indent=1) + "\n")
    (stage / "INDEX.json").write_text(json.dumps({"n_cells": len(index), "frame_sha": cfg["frame_sha"], "cells": index}, indent=1) + "\n")
    out = Path(a.cells_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(REPO / ".venv/bin/python"), "src/deobfuscation/launch/gen_deobf_cells.py", "--patch-root", str(stage), "--out", str(out)]
    r = subprocess.run(cmd, cwd=REPO, env={**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}, capture_output=True, text=True)
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()] if out.is_file() else []
    bad = []
    if r.returncode or len(rows) != len(index):
        bad.append(f"gen_deobf_cells rc={r.returncode} rows={len(rows)}: {(r.stderr or r.stdout).strip().splitlines()[-1:]}")
    want_ids = {i["cell_id"] for i in index}
    for row in rows:
        if row["cell_id"] not in want_ids:
            bad.append(f"{row['cell_id']}: unexpected cell in the sheet")
            continue
        if sha256(Path(row["patch"])) != sha256(Path(row["clean_image"])):
            bad.append(f"{row['cell_id']}: sheet `patch` is not the carrier's bytes")
    if bad:
        print("FATAL: " + "; ".join(bad), file=sys.stderr)
        return 2
    print(f"[stage] cell sheet: {len(rows)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
