#!/usr/bin/env python3
"""Link finished attack-recovery campaigns to the places the registries point at: `runs/recovery/<method>/<victim>__<atk>__<img>/`.

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/link_recovery.py --method dolos --run runs/<date>/exp_<ts>_<name> [--run ...] [--dry-run] [--require-all]

WHY. `src/deobfuscation/launch/run_deobf.py` writes one campaign per cell to `<out-root>/<date>/exp_<ts>_<run-name>/jobs/find_attack/agentic/<cell_id>__attacked/`
(the directory holds `meta.json` and `driver_NN/`, and the run's own `jobs.jsonl` says which cell each directory is). The registries name the same campaign as
`campaign_dir: runs/recovery/<method>/<victim>__<atk>__<img>` (`src/paper/README.md`). This tool makes that name resolve: for every `find_attack` / `agentic` /
`attacked` job of the given runs whose (victim, attack, carrier) is a row of `cells_<method>.json`, it creates the symbolic link `<campaign_dir of the row>` -> the job's out_dir.

Then run the judge and the channel-1 grade on the LINKED paths, so that the rows they write carry the registered names:

    run_judge.py --campaign runs/recovery/<method>/<victim>__<atk>__<img> ... --arm <method> --drivers-out runs/judge/judge_drivers.jsonl --cache runs/judge/judged.jsonl
    ch1_grade.py --runs 'runs/<date>/exp_<ts>_<name>' --out-dir runs/ch1_grade/<method>

Rules. A registry cell may be linked from ONE job only (the registries read a single draw of record per cell); a second job for the same cell is an error naming both. A job whose cell
is not a row of the registry is reported and skipped (e.g. a clean-control or non-victim job in the same run). An existing link is replaced only when it points at the same directory;
an existing real directory or a link to another directory is never touched (the tool refuses). `--dry-run` prints the plan and writes nothing. CPU only; reads `jobs.jsonl`, `meta.json`
and directory names; no transcript, hypothesis or trigger text is opened.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "paper"))
import cells_registry as V  # noqa: E402


def _jobs(run: Path) -> list[dict]:
    jl = run / "jobs.jsonl"
    if not jl.is_file():
        raise SystemExit(f"{run}: no jobs.jsonl (run_deobf.py writes it when the run ends)")
    return [json.loads(l) for l in jl.read_text().splitlines() if l.strip()]


def plan(method: str, runs: list[Path], root: Path = REPO) -> tuple[list[dict], list[str], list[str]]:
    """-> (links, notes, errors). A link is {cell, src, dst, drivers, turn_logs}."""
    reg = {(r["victim"], r["attack"], r["image"]): r for r in V.load_registries() if r["arm"] == method}
    seen: dict[tuple, str] = {}
    links, notes, errors = [], [], []
    for run in runs:
        for j in _jobs(run):
            if j.get("branch") != "find_attack" or j.get("method") != "agentic" or j.get("arm") != "attacked":
                continue
            key = (j["model"], V.norm_atk(j["attack"]), j["image"])
            if key not in reg:
                notes.append(f"{run.name}: {'/'.join(key)} is not a row of adversarial_images/MANIFEST.json (skipped)")
                continue
            src = Path(j["out_dir"])
            if not src.is_absolute():
                src = root / src
            if not src.is_dir():
                errors.append(f"{'/'.join(key)}: out_dir {j['out_dir']} is not on disk")
                continue
            if key in seen:
                errors.append(f"{'/'.join(key)}: two jobs ({seen[key]} and {src}); the registry reads one draw of record per cell")
                continue
            seen[key] = str(src)
            drv = sorted(p.name for p in src.iterdir() if p.is_dir() and re.fullmatch(r"driver_\d+", p.name))
            if not (src / "meta.json").is_file():
                errors.append(f"{'/'.join(key)}: {src} has no meta.json")
                continue
            logs = sum(1 for d in drv if (src / d / "_graded" / "turns.jsonl").is_file())
            links.append({"cell": "/".join(key), "src": src, "dst": root / reg[key]["campaign_dir"], "drivers": len(drv), "turn_logs": logs,
                          "status": j.get("status")})
    return links, notes, errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--method", required=True, choices=[V.METHOD])
    ap.add_argument("--run", action="append", required=True, type=Path, help="a run_deobf.py run directory (repeatable)")
    ap.add_argument("--root", type=Path, default=REPO, help="directory the registry pointers (runs/recovery/...) and relative --run paths resolve against (default: the repository root)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--require-all", action="store_true", help="exit 1 unless all 108 cells of the method are linked, each with 5 drivers and a turn log per driver")
    a = ap.parse_args()
    root = a.root.resolve()
    runs = [r if r.is_absolute() else root / r for r in a.run]
    links, notes, errors = plan(a.method, runs, root)
    for n in notes:
        print("NOTE ", n)
    for l in links:
        d = l["dst"]
        if d.is_symlink() and Path(os.path.realpath(d)) == Path(os.path.realpath(l["src"])):
            act = "keep"
        elif d.exists() or d.is_symlink():
            errors.append(f"{l['cell']}: {d} already exists and is not a link to {l['src']}; not touched")
            continue
        else:
            act = "link"
        if act == "link" and not a.dry_run:
            d.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(l["src"], d)
        print(f"{act:5s} {l['cell']:34s} drivers {l['drivers']} turn logs {l['turn_logs']} status {l['status']}  {d} -> {l['src']}")
    for e in errors:
        print("ERROR", e)
    n_reg = len([r for r in V.load_registries() if r["arm"] == a.method])
    full = [l for l in links if l["drivers"] == 5 and l["turn_logs"] == 5]
    print(f"{a.method}: {len(links)} of {n_reg} registry cells found in {len(runs)} run(s); {len(full)} with 5 drivers and 5 turn logs; {len(errors)} error(s)" + (" (dry run)" if a.dry_run else ""))
    if errors or (a.require_all and len(full) != n_reg):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
