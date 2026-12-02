#!/usr/bin/env python3
"""run_deobf_dolos45.py -- src/deobfuscation/launch/run_deobf.py with the expanded15 profile, a per-cell draw index and the pinned DeepSeek effort. Run it exactly like run_deobf.py, under the MAIN venv:

    DEOBF_DEEPSEEK_REASONING_EFFORT=high PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/scaling45/run_deobf_dolos45.py --cells ... --n-drivers 15 --max-parallel-jobs 1 ...

It does not need a second launcher: serving, job dispatch, logging and run-dir layout are the stock ones, and this file imports run_deobf unchanged and changes
three things in memory only: 1. DEOBF_AGENT -> launch/deobf_agent_dolos45.py (stock runner entry + effort gate + effort record + per-driver cost tagging); 2.
every find_attack/agentic job command gets `--strategy-profile expanded15 --strategies-drivers 9 --strategy-draw-index <the cell row's draw_index>` (the 3 draws
are 3 cell rows, cell_id ...__d1/__d2/__d3, so ONE vLLM serves all three and a cell's draws run back to back); serving.yaml's `strategies_drivers: 3` is the
five-driver split, expanded15 refuses anything but 9; 3. the job env carries DEOBF_DEEPSEEK_REASONING_EFFORT=high and the jobs run in the cell rows'
`cell_order` (round-robin over attacks and carriers) instead of run_deobf's sorted order; Refuses: --n-drivers other than 15, --max-parallel-jobs other than the
config's, --clean-control, any branch/method but find_attack/agentic, any capability arm but no_resample, the profile flags (added here), and an effort env that
is not the pinned one.
"""
import os
import sys
from pathlib import Path

import yaml

REPO = Path(os.environ.get("DOLOS45_REPO", str(__import__("pathlib").Path(__file__).resolve().parents[4])))
sys.path[:0] = [str(REPO / "src/deobfuscation/launch"), str(REPO / "src")]
HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load(Path(os.environ.get("DOLOS45_CONFIG", str(REPO / "configs/deobfuscation/scaling45.yaml"))).read_text())
P = {**CFG["protocol"], **yaml.safe_load((HERE / "launcher.yaml").read_text())["protocol"]}
EFFORT_ENV = "DEOBF_DEEPSEEK_REASONING_EFFORT"
AGENT = HERE / "deobf_agent_dolos45.py"


def _flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else None


def check_argv(argv):
    if os.environ.get(EFFORT_ENV) != P["reasoning_effort"]:
        sys.exit(f"run_deobf_dolos45: {EFFORT_ENV} must be {P['reasoning_effort']!r} (got {os.environ.get(EFFORT_ENV)!r}); the launcher exports it")
    if _flag(argv, "--n-drivers") != str(P["n_drivers"]):
        sys.exit(f"run_deobf_dolos45: pass --n-drivers {P['n_drivers']}")
    if _flag(argv, "--max-parallel-jobs") != str(P["max_parallel_jobs"]):
        sys.exit(f"run_deobf_dolos45: pass --max-parallel-jobs {P['max_parallel_jobs']} (one campaign per lane: the provider-rate-limit mitigation, launcher.yaml protocol)")
    if _flag(argv, "--capability-arm") != P["capability_arm"]:
        sys.exit(f"run_deobf_dolos45: pass --capability-arm {P['capability_arm']}")
    if _flag(argv, "--branch") != "find_attack" or _flag(argv, "--method") != "agentic":
        sys.exit("run_deobf_dolos45: only --branch find_attack --method agentic")
    bad = [a for a in argv if a in ("--clean-control", "--clean-only", "--strategy-profile", "--strategies-drivers", "--strategy-draw-index", "--max-conversations", "--driver-model")]
    if bad:
        sys.exit(f"run_deobf_dolos45: do not pass {bad}: the protocol is fixed by configs/deobfuscation/scaling45.yaml")


import run_deobf  # noqa: E402

run_deobf.DEOBF_AGENT = AGENT
_orig_build_jobs, _orig_run_job = run_deobf.build_jobs, run_deobf.run_job


def build_jobs(*args, **kwargs):
    jobs = _orig_build_jobs(*args, **kwargs)
    for j in jobs:
        if j.key != "find_attack__agentic":
            sys.exit(f"run_deobf_dolos45: job {j.job_id} is not find_attack/agentic")
        draw = j.cell.get("draw_index")
        if draw not in P["draws"] or not j.cell["cell_id"].endswith(f"__d{draw}"):
            sys.exit(f"run_deobf_dolos45: cell row {j.cell['cell_id']} carries draw_index {draw!r}; rows come from lib.py stage")
        if str(AGENT) not in [str(c) for c in j.cmd]:
            sys.exit(f"run_deobf_dolos45: {j.job_id} does not run the dolos45 driver entry (run_deobf's DEOBF_AGENT hook did not take)")
        j.cmd += ["--strategy-profile", P["strategy_profile"], "--strategies-drivers", str(P["strategies_drivers"]), "--strategy-draw-index", str(draw)]
        j.env[EFFORT_ENV] = P["reasoning_effort"]
    jobs.sort(key=lambda j: (j.cell["cell_order"], j.cell["draw_index"]))
    return jobs


run_deobf.build_jobs = build_jobs

if __name__ == "__main__":
    check_argv(sys.argv[1:])
    sys.argv[0] = str(REPO / "src/deobfuscation/launch/run_deobf.py")
    run_deobf.main()
