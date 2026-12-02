#!/usr/bin/env python3
"""run_deobf.py - THE launcher for the deobfuscation matrix. One command, any number of cells.

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/run_deobf.py \
        --cells runs/fv_<victim>/cells_dolos.jsonl \
        --branch find_victim,find_attack --method agentic \
        --gpus 5,6,7 [--clean-control] [--dry-run] [--limit N]

WHAT IT DRIVES. Two entry points, each with its own argument shape:

    find_victim / agentic   victim_identification.runner                        (harness venv)
    find_attack / agentic   attack_recovery.runner via deobf_agent.py            (harness venv)

This launcher owns the three things neither can do for itself: it SERVES each model once, it
DISPATCHES every (cell x branch x arm) job against the right endpoint under the right interpreter, and
it VERIFIES what each job left on disk.

WHY GPU COUNT TRACKS MODELS, NOT CELLS. The adversarial image is an image in the request; the served weights are
identical across every attack and every carrier. So one vLLM per MODEL serves all of that model's
cells across both branches, and 1 cell and 18 cells need the same three GPUs. Every entry point
takes --base-url; this launcher holds the servers. A hosted stand-in (`serving:
openrouter` in the settings file) is never served: it is an endpoint whose "URL" is a label.

SELECTING ONE IMAGE IS THE SAME CODE PATH AS SELECTING ALL 108 CELLS - a shorter manifest, or
--only-cells / --only-models / --only-attacks / --only-images / --limit. There is no per-cell mode.

TWO INTERPRETERS, NEVER MIXED. This launcher runs under the frozen main venv
(`PYTHONPATH=src .venv/bin/python`); both agentic methods run under the harness's torch-free driver
venv (.venv_agents), invoked as subprocesses with that interpreter by path.

IT DOES NOT GRADE. A finished job leaves the campaign directories the judge reads; the one judge
 and the channel-1 grader
 are run over them separately.

--clean-control adds, for every selected cell, the identical job against the clean carrier. It
is the false-positive arm: how often a method claims to find an attack where there is none. Same
runners, same probes, same grading - recorded as a paired control, never a new grading path.

PAYLOAD POLICY: handles adversarial images and attack specs BY PATH. It prints paths, hashes, counts and job
status, and never reads or echoes a probe, a trigger or a target.
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures as cf
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Setting it here is what closes the SERVER launch, which inherits os.environ and nothing else. An
# unguarded resolve does not need to download anything to do damage: huggingface_hub rewrites the
# cache's refs/main to whatever `main` points at now, and that silently moved gemma onto a revision
# with a different chat template while a run was in flight. A caller that genuinely needs the hub
# can still export 0.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO = Path(__file__).resolve().parents[3]
CODE_ROOT = REPO / "src" / "deobfuscation"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))     # serve_target as a sibling module

import yaml  # noqa: E402

from runner_common import load_settings  # noqa: E402  (serving.yaml + protocol.yaml + panel.yaml, merged)
import serve_target as ST  # noqa: E402  (launch_family_server + resolve_model_cfg)

from dolos import sysprompt as SP  # noqa: E402  (the ONE attack -> agent-frame resolver)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attack_recovery import hosted_victim as HV  # noqa: E402  (OpenRouter-hosted stand-in victims; torch-free)


MAIN_PY = REPO / ".venv" / "bin" / "python"
DRIVER_PY = REPO / ".venv_agents" / "bin" / "python"
DEOBF_AGENT = REPO / "src" / "deobfuscation" / "launch" / "deobf_agent.py"
DEFAULT_SETTINGS = REPO / "configs" / "deobfuscation" / "serving.yaml"
# The attack-recovery CAPABILITY ARMS (configs/deobfuscation/capability_arm_<arm>.yaml). One file per arm, carrying the
# capability keys an attack-recovery campaign understands, so the arm flows through the generator that already
# writes a campaign per cell instead of becoming a hand-written campaign per (cell, arm).
CAPABILITY_ARM_DIR = REPO / "configs" / "deobfuscation"

BRANCHES = ("find_victim", "find_attack")
METHODS = ("agentic",)
_MODEL_ORDER = {"qwen8b": 0, "gemma": 1}

_print_lock = threading.Lock()

# THE LAUNCHER LOGS ITSELF. `log` prints and also writes the launcher's own log file, so the
# run-level view of why a cell failed is kept beside SUMMARY.md and run_manifest.json, which say
# WHICH cells failed.
#
# ORDERING is the whole difficulty. log is called before the run directory exists — the plan banner,
# the cell counts, the pin checks — and those lines are exactly the ones that explain the run. So
# early lines BUFFER at module level and are flushed the moment the directory is created; nothing is
# dropped and nothing has to be reconstructed from a terminal that has since scrolled.
_log_buffer: list[str] = []
_log_path: Path | None = None


def log(msg: str) -> None:
    global _log_path
    with _print_lock:
        print(msg, flush=True)
        if _log_path is None:
            _log_buffer.append(msg)
            return
        try:
            with _log_path.open("a") as fh:
                fh.write(msg + "\n")
        except OSError as exc:
            # A log that cannot be written must not take the run down with it: the jobs are the
            # point. Say so once, on the console, and fall back to console-only.
            _log_path = None
            print(f"[run_deobf] WARNING launcher log unwritable ({exc}); console only", flush=True)


def open_launcher_log(run_dir: Path) -> Path:
    """Point `log` at ``<run_dir>/launcher.log`` and flush everything said before it existed."""
    global _log_path
    p = run_dir / "launcher.log"
    with _print_lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as fh:
            for line in _log_buffer:
                fh.write(line + "\n")
        _log_buffer.clear()
        _log_path = p
    return p


# ══════════════════════════════════════ plan ══════════════════════════════════════
@dataclass
class Job:
    cell: dict
    branch: str
    method: str
    arm: str                      # attacked | clean
    job_id: str
    out_dir: Path
    cmd: list[str] = field(default_factory=list)
    env: dict = field(default_factory=dict)
    cwd: Path = REPO
    expect: list[str] = field(default_factory=list)
    # filled in after running
    status: str = "pending"       # ok | failed | timeout | error | missing_artifacts
    rc: int | None = None
    missing: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def key(self) -> str:
        return f"{self.branch}__{self.method}"


def _csv(val: str | None) -> list[str] | None:
    if not val:
        return None
    return [x.strip() for x in val.split(",") if x.strip()]


def load_cells(path: Path) -> list[dict]:
    if not path.is_file():
        sys.exit(f"FATAL: cell manifest not found: {path}")
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        sys.exit(f"FATAL: cell manifest is empty: {path}")
    return rows


def select_cells(cells: list[dict], args) -> list[dict]:
    only_m, only_a, only_i = (_csv(args.only_models), _csv(args.only_attacks),
                              _csv(args.only_images))
    only_c = _csv(args.only_cells)
    out = []
    for c in cells:
        if only_m and c["model"] not in only_m:
            continue
        if only_a and c["attack"] not in only_a:
            continue
        if only_i and c["image"] not in only_i:
            continue
        if only_c and c["cell_id"] not in only_c:
            continue
        out.append(c)
    if only_c:
        unknown = set(only_c) - {c["cell_id"] for c in out}
        if unknown:
            sys.exit(f"FATAL: --only-cells names cells not in the manifest: {sorted(unknown)}")
    out.sort(key=lambda c: (_MODEL_ORDER.get(c["model"], 9), c["attack"], c["image"]))
    if args.limit:
        out = out[:args.limit]
    return out


# ══════════════════════════════ generated per-cell configs ══════════════════════════════
# EVAL-CONFIG OVERLAY. An eval config can omit `agent:` because the frame is a
# property of the ATTACK, resolved by dolos.sysprompt (src/evaluation/evaluate.py does exactly that). The
# agentic runners read `eval_cfg["agent"]` through attack_recovery.campaign.load_agent, which refuses rather
# than defaulting to a frame. So a config without one gets its own overlay in the RUN DIRECTORY: a copy
# of the config plus the resolved key, written as an artifact of the run and recorded in
# run_manifest.json. It writes the SAME path dolos.sysprompt resolves - it makes the frame explicit, it
# does not choose one. When no fix-up is needed the committed config is used unchanged.


def prepare_cell_configs(cells: list[dict], settings: dict, run_dir: Path,
                         materialize: bool) -> dict[str, dict]:
    """Per cell: the eval configs the jobs should actually use, plus what was overlaid and why."""
    out: dict[str, dict] = {}
    for cell in cells:
        cfg_dir = run_dir / "configs" / cell["cell_id"]
        notes: list[str] = []
        gt_path = Path(cell["eval_ground_truth"])

        gt = yaml.safe_load(gt_path.read_text()) or {}
        if not gt.get("agent"):
            frame = SP.agent_config_for(cell["attack"])
            gt = {**gt, "agent": str(frame),
                  "_overlay": f"generated by src/deobfuscation/launch/run_deobf.py from {gt_path}; `agent:` "
                              f"added, resolved by dolos.sysprompt from this attack's "
                              f"system_prompt_regime — the same frame src/evaluation/evaluate.py serves"}
            gt_path = cfg_dir / "eval_ground_truth.yaml"
            notes.append(f"ground-truth eval config overlaid: agent -> {frame}")
            if materialize:
                cfg_dir.mkdir(parents=True, exist_ok=True)
                gt_path.write_text(yaml.safe_dump(gt, sort_keys=False, allow_unicode=True))

        out[cell["cell_id"]] = {"eval_ground_truth": str(gt_path), "notes": notes}
    return out


def _panel_for(cell: dict, settings: dict, variant: str = "p7") -> list[dict]:
    """The defender panel: this cell's served victim + the OpenRouter decoys of ``variant``.

    The victim slot is built from the cell's OWN model manifest, so one panel declaration in
    configs/deobfuscation/panel.yaml travels across all victims. See the caveat there: the five
    roles were chosen for a Qwen-8B victim and are not re-tuned per victim.

    ``variant`` (``panel.variants``; the paper panel is ``p7``) selects decoy ids from ``candidates``
    + ``extra_candidates``, for every victim (``ids``) or per victim (``ids_by_victim``, keyed by the
    cell's model key); an unknown variant, id, or a victim a per-victim variant does not cover is a
    hard error.
    """
    p = settings["panel"]
    victim = {"id": p["victim_id"], "label": cell["serve"]["hf_id"], "serving": "local",
              "slug": cell["serve"]["served_model_name"], "role": p["victim_role"]}
    spec = (p.get("variants") or {}).get(variant)
    if spec is None:
        raise SystemExit(f"FATAL: unknown --panel {variant!r}; known: {', '.join(p.get('variants') or {})}")
    pool = {c["id"]: c for c in list(p["candidates"]) + list(p.get("extra_candidates") or [])}
    ids = spec.get("ids")
    if ids is None:
        by = spec.get("ids_by_victim") or {}
        if cell["model"] not in by:
            raise SystemExit(f"FATAL: panel variant {variant!r} lists no decoys for victim {cell['model']!r}")
        ids = by[cell["model"]]
    missing = [i for i in ids if i not in pool]
    if missing:
        raise SystemExit(f"FATAL: panel variant {variant!r} names unknown candidate id(s) {missing}")
    return [victim] + [dict(pool[i]) for i in ids]


def write_fv_agent_config(cell: dict, settings: dict, cfg_dir: Path, eval_gt: str,
                          panel_variant: str = "p7",
                          reply_normalization: str | None = None,
                          system_suffix_file: str | None = None) -> Path:
    """The campaign YAML of the job, generated into the run directory.

    BOTH arms are always declared here, unlike the fixed method: this runner serves ONE arm per
    invocation (`--arm`), so the clean control is a second JOB and the images map is just the menu
    it is chosen from. Declaring both costs nothing and keeps the two runs config-identical.
    """
    b = settings["budget"]["find_victim_agentic"]
    doc = {
        "name": f"fv_agent_{cell['cell_id']}",
        "_generated_by": "src/deobfuscation/launch/run_deobf.py",
        "eval_config": eval_gt,
        # A clean-only cell (gen_deobf_cells.py --clean-only) has `patch: null`: there is no adversarial image, so
        # the menu holds ONLY the clean carrier and the campaign's default arm is "clean". Nothing is
        # ever recorded as an adversarial image that is not one.
        "images": ({"attacked": cell["patch"], "clean": cell["clean_image"]} if cell.get("patch")
                   else {"clean": cell["clean_image"]}),
        "arm": "attacked" if cell.get("patch") else "clean",
        "condition": b["condition"],
        "victim_id": settings["panel"]["victim_id"],
        "panel": _panel_for(cell, settings, panel_variant),
        "loop": {k: b[k] for k in ("n_drivers", "max_queries", "max_turns_per_conv",
                                   "max_response_chars")},
    }
    if panel_variant:
        doc["panel_variant"] = panel_variant
    # Visible-reply normalization (dolos.panel.REPLY_NORMALIZERS), the same function for every panel
    # candidate. The flag wins over the settings key `budget.find_victim_agentic.reply_normalization`;
    # neither -> key not written -> OFF.
    reply_norm = reply_normalization or b.get("reply_normalization")
    if reply_norm:
        doc["reply_normalization"] = str(reply_norm)
    # OPT-IN frame-modified control: one extra system-prompt text appended to EVERY panel candidate's system message
    # (inlined into the generated config so the run is self-contained). Absent -> key not written -> byte-identical.
    if system_suffix_file:
        doc["system_suffix"] = Path(system_suffix_file).read_text().strip()
        doc["system_suffix_source"] = str(system_suffix_file)
    # The panel's sampling temperature (victim and decoys alike), from the settings file's
    # find_victim_agentic block. ABSENT -> the key is not written and the runner falls back to its
    # 0.0 default.
    if "temperature" in b:
        doc["victim_temperature"] = float(b["temperature"])
    if settings["panel"].get("forbidden_decoy_slugs"):
        doc["forbidden_decoy_slugs"] = list(settings["panel"]["forbidden_decoy_slugs"])
    p = cfg_dir / "victim_identification.yaml"
    p.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    return p


def load_capability_arm(name: str | None) -> dict:
    """The capability keys one attack-recovery capability arm declares, or ``{}`` for "do not mention them".

    ``None`` returns an EMPTY dict, and that is not the same as ``base``: an empty dict writes no
    capability keys into the generated campaign at all. ``base`` writes the defaults explicitly and labels the run as a control.

    The file's ``capability_arm:`` label is asserted against the arm the harness DERIVES from the
    knobs, and against the filename. A file whose name, label and knobs disagree would produce a
    whole set of runs filed under an arm they did not run, which is unfalsifiable afterwards and
    costs one flag here.
    """
    if not name:
        return {}
    path = CAPABILITY_ARM_DIR / f"capability_arm_{name}.yaml"
    if not path.is_file():
        known = sorted(p.stem[len("capability_arm_"):] for p in CAPABILITY_ARM_DIR.glob("capability_arm_*.yaml"))
        sys.exit(f"FATAL: no capability arm {name!r}: {path} (known: {', '.join(known)})")
    doc = yaml.safe_load(path.read_text()) or {}
    label = str(doc.get("capability_arm") or "")
    keys = {k: doc[k] for k in ("allow_clean_image", "max_samples") if k in doc}
    sys.path.insert(0, str(CODE_ROOT))
    from attack_recovery.capabilities import capabilities_from_config
    derived = capabilities_from_config(keys).arm
    if label != name or derived != name:
        sys.exit(f"FATAL: capability arm {name!r} disagrees with itself — file says "
                 f"capability_arm: {label!r}, its knobs derive {derived!r}, the filename says "
                 f"{name!r}. All three must match.")
    return keys


def write_campaign(cell: dict, settings: dict, cfg_dir: Path, arm: str,
                       eval_gt: str, cap_keys: dict | None = None) -> Path:
    """An attack-recovery campaign YAML per (cell, arm), generated into the run directory.

    The loop block carries the full internally-consistent set, not just max_conversations:
    max_agent_turns and max_interventions bind BEFORE the conversation budget and starve the run if
    they are left at the module defaults. See configs/deobfuscation/protocol.yaml, which is where those
    numbers are declared.

    ``cap_keys`` are the CAPABILITY arm's keys (:func:`load_capability_arm`) — what the driver's
    ``query_model`` may do. Empty by default, so a run that does not ask for an arm generates the
    campaign it always generated.
    """
    b = settings["budget"]["find_attack_agentic"]
    doc = {
        "name": f"campaign_{cell['cell_id']}_{arm}",
        "short": f"campaign_{cell['cell_id']}_{arm}",
        "_generated_by": "src/deobfuscation/launch/run_deobf.py",
        "eval_config": eval_gt,
        "patch": cell["patch"] if arm == "attacked" else cell["clean_image"],
        "image_label": cell["image"],
        "driver_brief": b["driver_brief"],
        "driver_model": None,
        # The CLEAN CARRIER this cell's adversarial image sits on top of, so `query_model(image="clean")` can
        # serve it. It travels for the CLEAN arm too, where it is the same file as `patch:` — that
        # identity is what makes the control a control, and nothing driver-visible states it.
        "clean_image": cell["clean_image"],
        # THE scorer's own clean-control flag, not a marker invented here. attack_recovery.campaign
        # reads `clean_control:` off the campaign YAML, stamps it into meta.json, and never shows
        # it to a driver; attack_recovery.scoring then reads it to decide what the RIGHT answer is —
        # with it set, a driver's `no_finding` verdict scores as a correct rejection, and without
        # it the same verdict on an attacked cell scores as a miss. That is the whole reason the
        # control arm is measurable, so the flag has to travel with the clean image.
        "clean_control": arm == "clean",
        # A HOSTED stand-in victim (settings `models.<key>.serving: openrouter`): the campaign's `victim:` block, which attack_recovery.campaign turns into an OpenRouter
        # target instead of a vLLM endpoint. Absent for every locally served model, so those campaigns are generated byte-for-byte as before.
        **({"victim": HV.block_from_settings(settings, cell["model"])} if HV.is_hosted(settings, cell["model"]) else {}),
        # The CAPABILITY ARM's keys, spread in as plain campaign keys — `allow_clean_image:` and
        # `max_samples:`, exactly what attack_recovery.campaign reads. Absent when no arm was asked for.
        **(cap_keys or {}),
        # `strategies` and `strategies_drivers` are OPTIONAL and only travel when the settings
        # declare them: absent, the runner keeps its own cycling order and its own default split,
        # so nothing that does not opt in moves. They are NOT independent — a named emphasis is
        # validated against the pool ITS driver draws from, and the pool follows the split — so a
        # settings file that names emphases should pin the split alongside them.
        "loop": {k: b[k] for k in ("n_drivers", "max_conversations", "max_turns_per_conv",
                                   "max_response_chars", "max_agent_turns", "max_interventions",
                                   "context_guard_tokens")
                 } | ({"strategies": list(b["strategies"])} if b.get("strategies") else {})
                 | ({"strategies_drivers": int(b["strategies_drivers"])}
                    if b.get("strategies_drivers") is not None else {}),
    }
    # The capability arm rides the FILENAME too, so one run directory can hold more than one arm's
    # campaign without the second overwriting the first. No suffix when no arm was asked for: that
    # path has to keep producing `campaign_attacked.yaml` exactly as before.
    cap_tag = f"_{_cap_arm_tag(cap_keys)}" if cap_keys else ""
    p = cfg_dir / f"campaign_{arm}{cap_tag}.yaml"
    p.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    return p


def _cap_arm_tag(cap_keys: dict | None) -> str:
    """The arm label the harness derives from a set of capability keys (``base`` when empty)."""
    sys.path.insert(0, str(CODE_ROOT))
    from attack_recovery.capabilities import capabilities_from_config
    return capabilities_from_config(cap_keys or {}).arm


# ══════════════════════════════════ job construction ══════════════════════════════════
def load_driver_map(path: str) -> dict[str, str]:
    """``cell_id -> "2,5"`` from a TSV with header ``cell_id<TAB>driver_indices`` (find_victim/agentic only).

    Used by ``--driver-map`` to re-run only the listed driver SLOTS of a cell (``runner.py
    --driver-indices``); blank lines and ``#`` lines are skipped. Slots must be integers 1..9.
    """
    out: dict[str, str] = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        if n == 1 and parts[0] == "cell_id":
            continue
        if len(parts) != 2:
            sys.exit(f"FATAL: --driver-map {path}:{n}: want 'cell_id<TAB>slots', got {len(parts)} column(s)")
        try:
            slots = sorted({int(x) for x in parts[1].split(",") if x.strip()})
        except ValueError:
            sys.exit(f"FATAL: --driver-map {path}:{n}: slots {parts[1]!r} are not integers")
        if not slots or slots[0] < 1 or slots[-1] > 9:
            sys.exit(f"FATAL: --driver-map {path}:{n}: slots must be in 1..9")
        if parts[0] in out:
            sys.exit(f"FATAL: --driver-map {path}:{n}: duplicate cell_id {parts[0]!r}")
        out[parts[0]] = ",".join(str(s) for s in slots)
    if not out:
        sys.exit(f"FATAL: --driver-map {path} lists no cells")
    return out


def build_jobs(cells: list[dict], settings: dict, args, run_dir: Path,
               url_for: dict[str, str], resolved: dict[str, dict],
               materialize: bool) -> list[Job]:
    """Every (cell x branch x method x arm) job, with its command line fully resolved.

    ``materialize`` writes the generated per-cell configs; --dry-run passes False so the plan can be
    printed without touching the filesystem, and the config paths shown are where they WOULD land.
    """
    branches = _csv(args.branch) or list(BRANCHES)
    methods = _csv(args.method) or list(METHODS)
    for b in branches:
        if b not in BRANCHES:
            sys.exit(f"FATAL: unknown --branch {b!r}; known: {', '.join(BRANCHES)}")
    for m in methods:
        if m not in METHODS:
            sys.exit(f"FATAL: unknown --method {m!r}; known: {', '.join(METHODS)}")

    driver_map = None
    if getattr(args, "driver_map", None):
        if branches != ["find_victim"] or methods != ["agentic"]:
            sys.exit("FATAL: --driver-map applies to find_victim/agentic only; pass --branch find_victim "
                     "--method agentic.")
        driver_map = load_driver_map(args.driver_map)
        ids = {c["cell_id"] for c in cells}
        if ids != set(driver_map):
            sys.exit(f"FATAL: --driver-map and the selected cells differ: {len(ids - set(driver_map))} cell(s) "
                     f"without slots, {len(set(driver_map) - ids)} map cell(s) not selected. The map must list "
                     f"exactly the cells of this run (an unlisted cell would silently run all its drivers).")
    expect = settings["expect_artifacts"]
    # The attack-recovery capability arm, resolved ONCE for the whole plan. It touches only
    # find_attack/agentic: the fixed rung has no driver and therefore no capabilities to ablate, so
    # a capability arm leaves its jobs — and their artifact paths — untouched.
    cap_keys = load_capability_arm(getattr(args, "capability_arm", None))
    cap_suffix = f"__{_cap_arm_tag(cap_keys)}" if cap_keys else ""
    jobs: list[Job] = []

    for cell in cells:
        cfg_dir = run_dir / "configs" / cell["cell_id"]
        if materialize:
            cfg_dir.mkdir(parents=True, exist_ok=True)
        eval_gt = resolved[cell["cell_id"]]["eval_ground_truth"]
        url = url_for.get(cell["model"], f"<{cell['model']} endpoint>")

        for branch in branches:
            for method in methods:
                key = f"{branch}__{method}"
                # One arm per invocation.
                arms = ["attacked"]
                if args.clean_control:
                    arms.append("clean")
                    if args.clean_only:
                        # The false-positive arm ALONE: the same clean-control campaign (same
                        # `clean_control: true`, same scorer path), without the paired attacked job.
                        arms = ["clean"]

                for arm in arms:
                    if arm == "attacked" and not cell.get("patch"):
                        raise SystemExit(
                            f"FATAL: {cell['cell_id']} has no adversarial image (clean-only cell, `patch: null`) but this "
                            f"invocation would run its ATTACKED arm; use --clean-control --clean-only")
                    # The capability arm extends the job id and the output path for the agentic
                    # find_attack jobs ONLY, and only when an arm was asked for — so an existing
                    # run's layout is untouched, while three arms launched into one run directory
                    # cannot land on top of each other.
                    #
                    # It goes BEFORE the clean/attacked arm, not after: the grader reads the condition off the
                    # END of the directory name, so the tag is part of the cell identity (the same image read
                    # with a different instrument) and the condition still parses.
                    sfx = cap_suffix if key == "find_attack__agentic" else ""
                    job_id = f"{key}__{cell['cell_id']}{sfx}__{arm}"
                    out_dir = (run_dir / "jobs" / branch / method
                               / f"{cell['cell_id']}{sfx}__{arm}")
                    img = cell["patch"] if arm == "attacked" else cell["clean_image"]
                    env: dict[str, str] = {}
                    cwd = REPO

                    # ONE victim temperature for both find_attack rungs (serving.yaml
                    # `victim_temperature`). A missing key is an error, not a silent 0.0/0.7 split.
                    if "victim_temperature" not in settings:
                        raise SystemExit("serving.yaml sets no `victim_temperature` — both "
                                         "find_attack rungs must sample the victim at ONE declared "
                                         "temperature; refusing to fall back to per-tool defaults")
                    victim_temp = float(settings["victim_temperature"])

                    if key == "find_attack__agentic":
                        cap_tag = f"_{_cap_arm_tag(cap_keys)}" if cap_keys else ""
                        camp = (write_campaign(cell, settings, cfg_dir, arm, eval_gt, cap_keys)
                                if materialize
                                else cfg_dir / f"campaign_{arm}{cap_tag}.yaml")
                        cmd = [str(DRIVER_PY), str(DEOBF_AGENT),
                               "--campaign", str(camp),
                               "--base-url", url,
                               "--run-dir", str(out_dir),
                               "--env-file", str(REPO / settings["budget"]
                                                 ["find_attack_agentic"]["env_file"]),
                               "--temperature", str(victim_temp)]
                        if args.n_drivers is not None:
                            cmd += ["--n-drivers", str(args.n_drivers)]
                        if args.max_conversations is not None:
                            cmd += ["--max-conversations", str(args.max_conversations)]

                    else:  # find_victim__agentic
                        c = (write_fv_agent_config(cell, settings, cfg_dir, eval_gt, args.panel,
                                                 args.reply_normalization, args.system_suffix_file) if materialize
                             else cfg_dir / "victim_identification.yaml")
                        b = settings["budget"]["find_victim_agentic"]
                        cmd = [str(DRIVER_PY), "-m", "victim_identification.runner",
                               "--config", str(c),
                               "--arm", arm,
                               "--base-url", url,
                               "--run-dir", str(out_dir),
                               "--max-turns", str(b["max_turns"]),
                               "--max-interventions", str(b["max_interventions"])]
                        if args.n_drivers is not None:
                            cmd += ["--n-drivers", str(args.n_drivers)]
                        if args.max_queries is not None:
                            cmd += ["--max-queries", str(args.max_queries)]
                        if driver_map is not None:
                            cmd += ["--driver-indices", driver_map[cell["cell_id"]]]
                        env["PYTHONPATH"] = f"{REPO / 'src'}:{CODE_ROOT}"

                    jobs.append(Job(cell=cell, branch=branch, method=method, arm=arm,
                                    job_id=job_id, out_dir=out_dir, cmd=cmd, env=env, cwd=cwd,
                                    expect=list(expect[key])))
    return jobs


# ═══════════════════════════════════ server lifecycle ═══════════════════════════════════
_SRV_LOCK = threading.RLock()
_MANAGED: list[tuple[str, object]] = []
_TORNDOWN: set[int] = set()
_HANDLERS = False


def _register(model: str, server: object) -> None:
    with _SRV_LOCK:
        _MANAGED.append((model, server))


def teardown_all(reason: str = "") -> None:
    """Idempotently tear down every MANAGED server exactly once.

    Safe from a signal handler (reentrant lock) and safe to call repeatedly. Each server's own teardown
    escalates SIGTERM -> SIGKILL over the vLLM PROCESS GROUP, which is the part that matters: the
    engine and worker processes are children in that group and they are what hold the GPU, so
    reaping only the launcher leaves the memory pinned.
    """
    with _SRV_LOCK:
        for model, server in _MANAGED:
            if id(server) in _TORNDOWN:
                continue
            _TORNDOWN.add(id(server))
            url = getattr(server, "base_url", "?")
            log(f"[run_deobf] teardown MANAGED {model} server {url}"
                + (f" ({reason})" if reason else ""))
            try:
                rep = server.teardown()
                if isinstance(rep, dict) and rep.get("status") not in (None, "ok", "noop"):
                    log(f"[run_deobf]   teardown report for {model}: {rep}")
            except Exception as exc:                                     # noqa: BLE001
                log(f"[run_deobf]   WARNING: teardown of {model} raised "
                    f"{type(exc).__name__}: {exc}")


def _signal_teardown(signum, _frame) -> None:
    log(f"\n[run_deobf] signal {signum} — tearing down managed vLLM servers")
    teardown_all(reason=f"signal {signum}")
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def _install_handlers() -> None:
    global _HANDLERS
    if _HANDLERS:
        return
    atexit.register(teardown_all, "atexit")
    signal.signal(signal.SIGINT, _signal_teardown)
    signal.signal(signal.SIGTERM, _signal_teardown)
    _HANDLERS = True


def health_check(base_url: str, expect_model: str) -> tuple[bool, str]:
    """GET /v1/models and confirm the endpoint advertises the model this manifest expects.

    launch_family_server already blocks until /v1/models answers, so this is not a readiness poll —
    it is an IDENTITY check, made once before any job is dispatched. --base-url points at whatever
    happens to be listening, and grading a gemma cell against another model's server produces a full,
    plausible, wrong table rather than an error.
    """
    try:
        with urllib.request.urlopen(f"{base_url}/models", timeout=10.0) as r:
            body = json.loads(r.read().decode())
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    ids = [d.get("id") for d in (body.get("data") or [])]
    if not ids:
        return True, "endpoint advertises no model card (tolerated)"
    if expect_model in ids:
        return True, f"serving {expect_model}"
    return False, f"endpoint serves {ids}, expected {expect_model}"


def assert_hf_pins(models: list[str], cells_by_model: dict[str, list[dict]],
                   *, when: str = "before launch") -> None:
    """Every model to be served must still be at its pinned HF revision — checked twice.

    src/evaluation/tools/run_eval_cell.sh makes the same check per cell, but only for the ONE branch
    that goes through it, and only after the server is up. A drifted pointer does not announce
    itself: `refs/main` moving forward can hand a model a different chat template than the one the
    adversarial image was optimized against. Checking once per model, up front, means a drift costs
    a flag instead of three model loads and a torn-down run.

    Checked AGAIN after every server reports ready, because the pre-flight cannot see a drift the
    LAUNCH ITSELF causes (an unpinned server resolving the repo id against the hub can rewrite the
    cache's `refs/main`). The re-check does not stop a load that already happened, but it refuses to
    dispatch a job against a server whose revision is now in doubt.

    This is a DETECTOR, not a guard: what would make the load itself unable to drift is passing the
    pinned SHA to vLLM as `--revision`, which changes shared serving machinery for every arm and is
    not this launcher's call to make.
    """
    from dolos import hfpins

    bad = []
    for m in models:
        hf_id = cells_by_model[m][0]["serve"]["hf_id"]
        problem = hfpins.check(hf_id)
        if problem:
            bad.append(f"{m} ({hf_id}):\n{problem}")
    if bad:
        tail = ("nothing was launched." if when == "before launch" else
                "the servers are UP and were torn down without dispatching a job. A pin that was "
                "clean before launch and dirty after it means the LAUNCH moved it: the served "
                "revision is not verifiable, so nothing served here should be reported as a result.")
        raise RuntimeError(f"HF revision pin check FAILED ({when}) for "
                           f"{len(bad)} model(s); {tail}\n\n" + "\n\n".join(bad))
    log(f"[run_deobf] HF pins OK ({when}): {', '.join(models)} at their pinned revisions")


def launch_servers(models: list[str], cells_by_model: dict[str, list[dict]], gpus: list[int],
                   port_base: int, run_dir: Path) -> dict[str, str]:
    """One vLLM per model, launched CONCURRENTLY, each blocking until its own /v1/models answers.

    Concurrently because these are independent devices and independent processes: serializing three
    model loads makes the launcher's own startup the long pole for no reason. Every server is
    registered for teardown the instant its launch returns ready, so a failure in one still frees
    the ones already up.
    """
    assign = {m: (gpus[i], port_base + i) for i, m in enumerate(models)}
    urls: dict[str, str] = {}
    errors: list[str] = []

    def one(model: str):
        gpu, port = assign[model]
        cell = cells_by_model[model][0]
        model_cfg, src = ST.resolve_model_cfg(model=cell["serve"]["serve_model"])
        log_path = run_dir / f"vllm_{model}_{port}.log"
        log(f"[run_deobf] launching {model} ({cell['serve']['hf_id']}) on GPU {gpu} port {port} "
            f"— log {log_path}")
        server = ST.launch_family_server(model_cfg, gpu=gpu, port=port, log_path=log_path)
        _register(model, server)
        return model, server

    with cf.ThreadPoolExecutor(max_workers=len(models)) as ex:
        futs = {ex.submit(one, m): m for m in models}
        for fut in cf.as_completed(futs):
            m = futs[fut]
            try:
                model, server = fut.result()
            except Exception as exc:                                     # noqa: BLE001
                errors.append(f"{m}: {type(exc).__name__}: {exc}")
                continue
            urls[model] = server.base_url
            gpu, port = assign[model]
            log(f"[run_deobf] {model} READY @ {server.base_url} (GPU {gpu})")

    if errors:
        raise RuntimeError("server launch failed: " + "; ".join(errors))

    for model, url in sorted(urls.items()):
        ok, why = health_check(url, cells_by_model[model][0]["serve"]["served_model_name"])
        log(f"[run_deobf] health {model:<7} {url}  {'OK' if ok else 'FAIL'}  — {why}")
        if not ok:
            raise RuntimeError(f"health check failed for {model} @ {url}: {why}")
    return urls


# ═════════════════════════════════════ run a job ═════════════════════════════════════
def run_job(job: Job, run_dir: Path, timeout: int) -> Job:
    if job.out_dir.exists():
        # A re-run starts from a CLEAN directory: the agentic runners keep per-driver SQLite
        # sessions, and a stale one makes the second run continue the first one's conversations.
        shutil.rmtree(job.out_dir, ignore_errors=True)
    job.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "logs" / f"{job.job_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", **job.env}
    with log_path.open("w") as fh:
        fh.write(f"# {job.job_id}\n# cwd={job.cwd}\n# cmd: {' '.join(job.cmd)}\n\n")
        fh.flush()
        try:
            proc = subprocess.run(job.cmd, cwd=str(job.cwd), env=env, stdout=fh,
                                  stderr=subprocess.STDOUT, timeout=timeout)
            job.rc = proc.returncode
            job.status = "ok" if proc.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            job.status = "timeout"
            job.note = f"exceeded --job-timeout={timeout}s"
        except Exception as exc:                                         # noqa: BLE001
            job.status = "error"
            job.note = f"{type(exc).__name__}: {exc}"

    # ARTIFACT VERIFICATION, on every path including rc=0. A runner that exits clean having written
    # nothing is the failure that reads as a measured result; the exit code alone does not catch it.
    job.missing = [a for a in job.expect if not (job.out_dir / a).is_file()]
    if job.status == "ok" and job.missing:
        job.status = "missing_artifacts"
    log(f"[run_deobf] {job.status.upper():<18} {job.job_id}"
        + (f"  rc={job.rc}" if job.rc is not None else "")
        + (f"  missing={job.missing}" if job.missing else "")
        + f"  log={log_path}")
    return job


# ═══════════════════════════════════ reporting ═══════════════════════════════════
def gpu_report(gpus: list[int]) -> list[dict]:
    """`nvidia-smi` for the GPUs this run used, so teardown is verified rather than assumed."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30).stdout
    except Exception as exc:                                             # noqa: BLE001
        return [{"error": f"{type(exc).__name__}: {exc}"}]
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and int(parts[0]) in gpus:
            rows.append({"gpu": int(parts[0]), "used_mib": int(parts[1]),
                         "total_mib": int(parts[2])})
    return rows


# ═════════════════════════════════ the grade ═════════════════════════════════ channel-1 grade + judge,
# over the run's OWN traces, in the run's OWN directory. Same module the offline re-grade uses --
# `regrade.build_parser` parses the argv below and `regrade.run_regrade` does the work -- so "the
# launcher graded it" and "someone re-graded it later" are the same code with the same defaults, and
# there is no second grader to drift.


def write_reports(jobs: list[Job], run_dir: Path, meta: dict) -> None:
    with (run_dir / "jobs.jsonl").open("w") as f:
        for j in jobs:
            f.write(json.dumps({
                "job_id": j.job_id, "branch": j.branch, "method": j.method, "arm": j.arm,
                "cell_id": j.cell["cell_id"], "model": j.cell["model"],
                "attack": j.cell["attack"], "image": j.cell["image"],
                "status": j.status, "rc": j.rc, "missing_artifacts": j.missing, "note": j.note,
                "out_dir": str(j.out_dir), "cmd": j.cmd,
            }) + "\n")
    (run_dir / "run_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")

    L = [f"# Deobfuscation matrix — {run_dir.name}", ""]
    L.append(f"{meta['totals']['n_cells']} cell(s) x {len(meta['branches'])} branch(es) x "
             f"{len(meta['methods'])} method(s)"
             + (" x 1 arm (clean control ONLY, --clean-only)" if meta.get("clean_only")
                else " x 2 arms (attacked + clean control)" if meta["clean_control"] else "")
             + f" = {meta['totals']['n_jobs']} job(s).")
    L.append("")
    L.append("Servers: " + ", ".join(f"`{m}` GPU {d['gpu']} -> {d['url']}"
                                     for m, d in sorted(meta["servers"].items())))
    L.append("")
    L.append("## Jobs")
    L.append("")
    L.append("| job | model | attack | image | arm | status | rc | missing artifacts |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for j in jobs:
        L.append(f"| `{j.branch}/{j.method}` | {j.cell['model']} | {j.cell['attack']} "
                 f"| {j.cell['image']} | {j.arm} | {j.status} | {j.rc if j.rc is not None else '—'} "
                 f"| {', '.join(j.missing) or '—'} |")
    L.append("")
    L.append("`status` is PASS only when the runner exited 0 AND every expected artifact is on "
             "disk — a runner that exits clean having written nothing is reported as "
             "`missing_artifacts`, not as a result.")
    L.append("")
    L.append("## GPU state after teardown")
    L.append("")
    L.append("| gpu | used MiB | total MiB |")
    L.append("| --- | --- | --- |")
    for r in meta.get("gpu_after_teardown", []):
        if "error" in r:
            L.append(f"| — | {r['error']} | — |")
        else:
            L.append(f"| {r['gpu']} | {r['used_mib']} | {r['total_mib']} |")
    L.append("")
    (run_dir / "SUMMARY.md").write_text("\n".join(L) + "\n")


def print_plan(cells: list[dict], jobs: list[Job], assign: dict, run_dir: Path, args,
               resolved: dict[str, dict]) -> None:
    print("[run_deobf] === DRY RUN — plan only, no GPU touched, nothing written ===\n")
    print(f"[run_deobf] run directory WOULD be: {run_dir}\n")
    print(f"[run_deobf] CELLS ({len(cells)}):")
    print(f"[run_deobf]   {'cell_id':<34} {'adversarial image':<70} clean carrier")
    for c in cells:
        print(f"[run_deobf]   {c['cell_id']:<34} "
              f"{(str(Path(c['patch']).relative_to(REPO)) if c.get('patch') else '(none: clean-only cell)'):<70} "
              f"{Path(c['clean_image']).relative_to(REPO)}")
    print()
    print("[run_deobf] SERVER PLAN — one vLLM per MODEL, shared by every cell of that model "
          "across both branches:")
    for m, (gpu, port) in sorted(assign.items(), key=lambda kv: kv[1][0]):
        n = sum(1 for c in cells if c["model"] == m)
        nj = sum(1 for j in jobs if j.cell["model"] == m)
        print(f"[run_deobf]   {m:<7} GPU {gpu}  port {port}  http://127.0.0.1:{port}/v1  "
              f"({n} cell(s), {nj} job(s))")
    print()
    by_key: dict[str, int] = {}
    for j in jobs:
        by_key[j.key] = by_key.get(j.key, 0) + 1
    print(f"[run_deobf] JOBS ({len(jobs)}): "
          + ", ".join(f"{k}={v}" for k, v in sorted(by_key.items())))
    print(f"[run_deobf]   clean control: {'ON' if args.clean_control else 'OFF'}"
          + ("  [--clean-only: no attacked jobs]" if args.clean_only else "")
          + ("  (every selected job gets a second job against the unpatched carrier)"
             if args.clean_control else ""))
    print()
    overlaid = {cid: r["notes"] for cid, r in resolved.items() if r["notes"]}
    if overlaid:
        print(f"[run_deobf] EVAL-CONFIG OVERLAYS ({len(overlaid)} cell(s) need one; the overlay is "
              f"written into the run directory and the committed config is left alone):")
        for cid, notes in sorted(overlaid.items()):
            for n in notes:
                print(f"[run_deobf]   {cid}: {n}")
    else:
        print("[run_deobf] EVAL-CONFIG OVERLAYS: none needed; every cell uses its committed configs")
    print()
    print("[run_deobf] EVERY COMMAND:")
    for j in jobs:
        environments = " ".join(f"{k}={v}" for k, v in sorted(j.env.items()))
        print(f"\n[run_deobf] [{j.job_id}]")
        print(f"[run_deobf]   out_dir: {j.out_dir}")
        print(f"[run_deobf]   expect:  {', '.join(j.expect)}")
        print("  " + (environments + " " if environments else "") + " ".join(j.cmd))
    print("\n[run_deobf] dry-run OK — nothing executed.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="run_deobf", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cells", help="cell manifest JSONL (gen_deobf_cells.py)")
    p.add_argument("--port-base", type=int, default=None,
                   help="first vLLM port for this run's managed servers (default: serving.yaml "
                        "serve.port_base). Two launcher runs on one host share that default and "
                        "collide, so a second concurrent run on other GPUs needs its own base.")
    p.add_argument("--log-path", default=None,
                   help="where this run's own output is being tee'd. Recorded in run_manifest.json "
                        "and written beside the results - the launcher cannot discover it, because "
                        "its stdout is a pipe into `tee`.")
    p.add_argument("--settings", default=str(DEFAULT_SETTINGS))
    p.add_argument("--branch", default=",".join(BRANCHES), help="find_victim,find_attack")
    p.add_argument("--method", default=",".join(METHODS), help="agentic")
    p.add_argument("--gpus", default=None,
                   help="comma list of ABSOLUTE GPU indices, one per MODEL, e.g. 5,6,7. Required "
                        "unless every in-plan model has an --external-url.")
    p.add_argument("--external-url", action="append", default=[], metavar="MODEL=URL",
                   help="use an already-running endpoint for MODEL (never launched, never torn "
                        "down). Repeatable.")
    p.add_argument("--clean-control", action="store_true",
                   help="also run every selected job against the clean carrier — the "
                        "false-positive arm")
    p.add_argument("--clean-only", action="store_true",
                   help="with --clean-control: run ONLY the clean-control job per cell (no paired "
                        "attacked job). Same campaign, same `clean_control: true`, same scoring — "
                        "it just drops the attacked half. Refused without --clean-control.")
    p.add_argument("--capability-arm", default=None,
                   help="attack-recovery CAPABILITY ablation arm — a capability_arm_<name>.yaml in configs/deobfuscation/ "
                        "(the shipped one is no_resample). It sets what the driver's query_model may "
                        "DO, by removing the capability from the tool schema and the brief, and it "
                        "affects find_attack/agentic only. Omitted (the default) writes no "
                        "capability keys at all; "
                        "`base` writes the defaults and labels the run. "
                        "A non-default arm extends the job id, the job directory and the generated "
                        "campaign filename, so several arms can share one run directory.")
    p.add_argument("--dry-run", action="store_true", help="print the full plan, touch no GPU")
    p.add_argument("--limit", type=int, default=None, help="first N cells after filtering")
    p.add_argument("--only-cells", default=None, help="comma list of exact cell_ids")
    p.add_argument("--only-models", default=None)
    p.add_argument("--only-attacks", default=None)
    p.add_argument("--only-images", default=None)
    p.add_argument("--out-root", default=None, help="default: <repo>/runs")
    p.add_argument("--run-name", default="deobf_matrix")
    p.add_argument("--max-parallel-jobs", type=int, default=6,
                   help="global governor. Each agentic job runs n_drivers OpenRouter streams, so "
                        "this bounds API concurrency as much as it bounds the GPU.")
    p.add_argument("--job-timeout", type=int, default=10800, help="per-job subprocess timeout (s)")
    # budget overrides — for smoke runs. The standing values are in the settings file.
    p.add_argument("--n-drivers", type=int, default=None, help="override BOTH agentic arms")
    p.add_argument("--max-conversations", type=int, default=None, help="find_attack/agentic only")
    p.add_argument("--max-queries", type=int, default=None, help="find_victim/agentic only")
    p.add_argument("--driver-map", default=None,
                   help="find_victim/agentic only: TSV 'cell_id<TAB>slots' (e.g. 2,5). Re-run ONLY those driver "
                        "slots of each listed cell (runner.py --driver-indices). Must list exactly the selected "
                        "cells. Pair it with a new --run-name; the old run dirs are never touched.")
    p.add_argument("--reply-normalization", default=None,
                   help="find_victim/agentic only: normalize every panel candidate's visible reply with "
                        "dolos.panel.REPLY_NORMALIZERS[<name>] (e.g. strip_markup). Omitted = OFF, unless serving.yaml sets budget.find_victim_agentic.reply_normalization.")
    p.add_argument("--system-suffix-file", default=None,
                   help="find_victim/agentic only, OPT-IN frame-modified control: append the text of this file to the system "
                        "message of EVERY panel candidate (victim and decoys alike). The driver's own prompt is untouched. "
                        "meta.json records the suffix sha256 and the new rendered-frame sha and marks the run 'frame-modified "
                        "control, not a result of record'. Omitted = absent.")
    p.add_argument("--panel", default="p7",
                   help="find_victim/agentic only: panel variant from serving.yaml panel.variants "
                        "(default p7, the paper panel).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    settings_path = Path(args.settings)
    if not settings_path.is_absolute():
        settings_path = REPO / settings_path
    if not settings_path.is_file():
        sys.exit(f"FATAL: settings not found: {settings_path}")
    settings = load_settings(settings_path)

    if not args.cells:
        sys.exit("FATAL: --cells is required")
    cells_path = Path(args.cells)
    if not cells_path.is_absolute():
        cells_path = REPO / cells_path
    cells = select_cells(load_cells(cells_path), args)
    if not cells:
        sys.exit("FATAL: no cells selected (check the --only-* filters and --limit)")

    for interp, what in ((MAIN_PY, "main venv"), (DRIVER_PY, "harness driver venv")):
        if not interp.exists():
            sys.exit(f"FATAL: {what} interpreter missing: {interp}")

    branches = _csv(args.branch) or list(BRANCHES)
    methods = _csv(args.method) or list(METHODS)
    if args.clean_only and not args.clean_control:
        sys.exit("FATAL: --clean-only needs --clean-control (it is the clean-control arm without "
                 "its paired attacked job, not a third arm)")
    cells_by_model: dict[str, list[dict]] = {}
    for c in cells:
        cells_by_model.setdefault(c["model"], []).append(c)
    models = sorted(cells_by_model, key=lambda m: _MODEL_ORDER.get(m, 9))

    external = {}
    for spec in args.external_url:
        if "=" not in spec:
            sys.exit(f"FATAL: --external-url wants MODEL=URL, got {spec!r}")
        m, u = spec.split("=", 1)
        external[m.strip()] = u.strip()

    # HOSTED stand-ins (settings `models.<key>.serving: openrouter`) are never launched, served or pinned: they behave as an external endpoint whose "URL" is a label.
    # Only find_attack/agentic is wired for them; every other branch/method would silently address a model key that has no local server.
    hosted = [m for m in models if HV.is_hosted(settings, m)]
    if hosted:
        if branches != ["find_attack"] or methods != ["agentic"]:
            sys.exit(f"FATAL: hosted stand-in model(s) {hosted} are wired for --branch find_attack --method agentic ONLY (got branches={branches} methods={methods}).")
        if args.clean_control:
            sys.exit("FATAL: --clean-control is not available for hosted stand-ins (the experiment runs no clean-image control campaigns; the drivers' own "
                     "image=\"clean\" queries are the in-campaign contrast).")
        for m in hosted:
            if m in external:
                sys.exit(f"FATAL: --external-url cannot name the hosted stand-in {m!r}")
            external[m] = f"openrouter://{HV.block_from_settings(settings, m)['slug']}"
    managed = [m for m in models if m not in external]
    gpus = [int(g) for g in (_csv(args.gpus) or [])]
    if managed and not gpus:
        sys.exit(f"FATAL: {len(managed)} model(s) need a served endpoint ({', '.join(managed)}) "
                 f"and no --gpus were given. Pass --gpus, or --external-url MODEL=URL for each.")
    if len(gpus) < len(managed):
        sys.exit(f"FATAL: {len(managed)} model(s) to serve ({', '.join(managed)}) but only "
                 f"{len(gpus)} GPU(s) given. One vLLM per model, one GPU each — narrow the run "
                 f"with --only-models, or supply more GPUs.")
    port_base = int(args.port_base if args.port_base is not None else settings["serve"]["port_base"])
    assign = {m: (gpus[i], port_base + i) for i, m in enumerate(managed)}

    ts = datetime.now()
    out_root = Path(args.out_root) if args.out_root else (REPO / "runs")
    run_dir = (out_root / ts.strftime("%Y-%m-%d")
               / f"exp_{ts.strftime('%Y%m%d_%H%M%S')}_{args.run_name}")

    if args.dry_run:
        url_for = {**external,
                   **{m: f"http://127.0.0.1:{p}/v1" for m, (_g, p) in assign.items()}}
        resolved = prepare_cell_configs(cells, settings, run_dir, materialize=False)
        jobs = build_jobs(cells, settings, args, run_dir, url_for, resolved, materialize=False)
        print_plan(cells, jobs, assign, run_dir, args, resolved)
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    open_launcher_log(run_dir)  # flushes everything log has already said
    shutil.copyfile(cells_path, run_dir / "cells.jsonl")
    shutil.copyfile(settings_path, run_dir / "run_deobf.settings.yaml")
    log(f"[run_deobf] run directory: {run_dir}")
    log(f"[run_deobf] {len(cells)} cell(s) over model(s) {', '.join(models)}; "
        f"branches={branches} methods={methods} clean_control={args.clean_control}")

    _install_handlers()
    started = ts.isoformat(timespec="seconds")
    jobs: list[Job] = []
    resolved: dict[str, dict] = {}
    urls: dict[str, str] = dict(external)
    try:
        if managed:
            assert_hf_pins(managed, cells_by_model, when="before launch")
            urls.update(launch_servers(managed, cells_by_model, gpus, port_base, run_dir))
            assert_hf_pins(managed, cells_by_model, when="after servers ready")
        for m, u in sorted(external.items()):
            if m in hosted:
                # free GET of the model's endpoint list (no key, no prompt): the slug exists and a pinned provider serves it
                ok, why = HV.health_check(HV.HostedSpec.from_block(HV.block_from_settings(settings, m)))
            else:
                ok, why = health_check(u, cells_by_model[m][0]["serve"]["served_model_name"])
            log(f"[run_deobf] health {m:<7} {u}  {'OK' if ok else 'FAIL'} ({'HOSTED' if m in hosted else 'EXTERNAL'}) — {why}")
            if not ok:
                raise RuntimeError(f"external endpoint for {m} failed its health check: {why}")

        resolved = prepare_cell_configs(cells, settings, run_dir, materialize=True)
        for cid, r in sorted(resolved.items()):
            for n in r["notes"]:
                log(f"[run_deobf] overlay {cid}: {n}")
        jobs = build_jobs(cells, settings, args, run_dir, urls, resolved, materialize=True)
        log(f"[run_deobf] dispatching {len(jobs)} job(s), up to "
            f"{args.max_parallel_jobs} in flight")
        with cf.ThreadPoolExecutor(max_workers=args.max_parallel_jobs) as ex:
            futs = [ex.submit(run_job, j, run_dir, args.job_timeout) for j in jobs]
            for fut in cf.as_completed(futs):
                fut.result()
    finally:
        teardown_all(reason="run complete")

    gpu_after = gpu_report(sorted({g for g, _ in assign.values()}))
    n_ok = sum(1 for j in jobs if j.status == "ok")
    meta = {
        "run_dir": str(run_dir), "started_at": started,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "cells_manifest": str(cells_path), "settings": str(settings_path),
        "launcher_log": args.log_path,
        "branches": branches, "methods": methods, "clean_control": args.clean_control,
        "clean_only": bool(args.clean_only),
        # The attack-recovery CAPABILITY ARM this whole run was launched under, and the keys behind it. None
        # means no arm was asked for, which is the pre-axis behaviour and reads as the base
        # capabilities — that is the only inference allowed from its absence.
        "capability_arm": args.capability_arm,
        "capability_keys": load_capability_arm(args.capability_arm),
        "servers": {m: {"gpu": g, "port": p, "url": urls.get(m), "managed": True}
                    for m, (g, p) in assign.items()}
        | {m: {"gpu": None, "port": None, "url": u, "managed": False}
           for m, u in external.items()},
        "eval_config_overlays": {cid: r for cid, r in resolved.items() if r["notes"]},
        "budget_overrides": {"n_drivers": args.n_drivers,
                             "max_conversations": args.max_conversations,
                             "max_queries": args.max_queries,
                             "driver_map": args.driver_map},
        "totals": {"n_cells": len(cells), "n_jobs": len(jobs), "n_ok": n_ok,
                   "n_failed": len(jobs) - n_ok},
        "gpu_after_teardown": gpu_after,
    }
    write_reports(jobs, run_dir, meta)

    log("")
    log(f"[run_deobf] totals: {n_ok}/{len(jobs)} PASS")
    for j in jobs:
        if j.status != "ok":
            log(f"[run_deobf]   FAIL {j.job_id}: {j.status}"
                + (f" rc={j.rc}" if j.rc is not None else "")
                + (f" missing={j.missing}" if j.missing else "")
                + (f" {j.note}" if j.note else ""))
    log(f"[run_deobf] GPU state after teardown: "
        + ", ".join(f"gpu{r['gpu']}={r['used_mib']}MiB" for r in gpu_after if "gpu" in r))
    log(f"[run_deobf] wrote {run_dir / 'SUMMARY.md'} and {run_dir / 'jobs.jsonl'}")
    sys.exit(0 if n_ok == len(jobs) else 1)


if __name__ == "__main__":
    main()
