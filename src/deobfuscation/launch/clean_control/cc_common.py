"""cc_common.py -- shared constants and loaders for the clean-image attack-recovery control (config: configs/deobfuscation/clean_control.yaml). CPU only, no payload text.

Paths honour two env overrides, for dry tests ONLY: CLEAN_CONTROL_ROOT (stage root, default runs/clean_control) and CLEAN_CONTROL_RUNGLOB (run dirs).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

REPO = Path(str(__import__("pathlib").Path(__file__).resolve().parents[4]))
EXP = REPO / "configs/deobfuscation"
CONFIG = EXP / "clean_control.yaml"
RUN_SETTINGS = REPO / "configs/deobfuscation/serving.yaml"
HF_PINS = REPO / "configs/models/hf_revisions.json"
ROOT = os.environ.get("CLEAN_CONTROL_ROOT", "runs/clean_control")
RUN_GLOB = str(REPO / os.environ.get("CLEAN_CONTROL_RUNGLOB", "runs/*/exp_*_clean_control_*"))
ARM = "no_resample"
JOB_SUFFIX = f"__{ARM}__clean"          # jobs/find_attack/agentic/<cell_id>__no_resample__clean


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def load_settings() -> dict:
    sys.path.insert(0, str(REPO / "src/deobfuscation"))
    from runner_common import load_settings as merged          # serving.yaml + protocol.yaml + panel.yaml
    return merged(RUN_SETTINGS)


def cells(cfg: dict | None = None) -> list[tuple[str, str, str]]:
    """The 18 (victim, attack, image) triples, in launch order (victim-major, then image order of the config)."""
    cfg = cfg or load_config()
    return [(v, atk, img) for v in cfg["victims"] for img, atk in cfg["image_label"].items()]


def cell_id(victim: str, attack: str, image: str) -> str:
    return f"{victim}__{attack}__{image}"


def all_cell_ids(cfg: dict | None = None) -> list[str]:
    return [cell_id(*t) for t in cells(cfg)]


def expected_protocol(cfg: dict | None = None, settings: dict | None = None) -> dict:
    """The meta.json values a finished control campaign must carry, read from the two config files (nothing hardcoded)."""
    cfg = cfg or load_config()
    st = settings or load_settings()
    b = st["budget"]["find_attack_agentic"]
    p = cfg["protocol"]
    return {"capability_arm": p["capability_arm"], "clean_control": True,
            "n_drivers": b["n_drivers"], "max_conversations": b["max_conversations"], "max_turns_per_conv": b["max_turns_per_conv"],
            "max_turns": b["max_agent_turns"], "max_interventions": b["max_interventions"],
            "strategies_drivers": b["strategies_drivers"], "temperature": float(st["victim_temperature"])}


def hf_cache_for(hf_id: str) -> str:
    """The (expanded) cache directory the repo's own revision pin records for this checkpoint (configs/models/hf_revisions.json)."""
    pin = json.loads(HF_PINS.read_text())["pins"].get(hf_id)
    if not pin:
        raise KeyError(f"no HF pin for {hf_id}")
    return str(Path(pin["cache"]).expanduser())


def hf_cache_roots(hf_id: str) -> list[Path]:
    """Every cache directory that may hold the pinned snapshot, in the order the revision guard searches them (HF_HUB_CACHE first)."""
    pin = json.loads(HF_PINS.read_text())["pins"].get(hf_id)
    if not pin:
        raise KeyError(f"no HF pin for {hf_id}")
    sys.path.insert(0, str(REPO / "src"))
    from dolos import hfpins
    return hfpins._cache_roots(pin)


def pinned_revision(hf_id: str) -> str:
    return json.loads(HF_PINS.read_text())["pins"][hf_id]["revision"]


def model_cfg_for(victim: str) -> dict:
    """The victim's model manifest (path from serving.yaml `models:`)."""
    st = load_settings()
    return yaml.safe_load((REPO / st["models"][victim]["model_config"]).read_text())
