"""Eval config loading: resolve an eval YAML + the model/attack configs it references.

``load_eval_config`` returns one flat dict the pipeline consumes (agent/model/attack/target/
adversarial image/sweep/trigger/serve). Config paths are absolute or relative to the
repo root.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..attackreg import REPO as _REPO_ROOT, resolve as _resolve
from ..metrics import asr as asr_mod
from . import dataset

# The repo root and the path rule both come from `dolos.attackreg` now. This module's `_resolve`
# was the de-facto canonical copy — three of the others pointed at it by name — so the shared helper
# IS this body, moved; the name stays bound here because `dolos.eval._resolve` re-exports it, and
# call sites outside this package import it from there.


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _placement_for(attack_name: str) -> str:
    """The attack's OWN declared trigger placement, or the module default if it declares none.

    Degrades rather than raising: an eval config can name an attack with no registry entry (the
    ``_empty`` deobf-only family), and a placement is not needed to load nothing.
    """
    from .. import placement as PL

    try:
        return PL.placement_for(attack_name)[0]
    except Exception:
        return "exact_replace"


def _with_prose_ground_truth(attack_cfg: dict, attack_ref: str) -> dict:
    """Attach a PROSE target's ground truth: the full optimized sentence + the negative-trigger veto.

    A prose attack's ground truth is spread across two files by existing convention, and the
    loader is where they are brought together so no caller has to know about the pairing:

    - the spec's ``target:`` block — the graded slots (the marker, and any precision slots).
    - ``attacks/<stem>_target.json`` — ``triggered_target``, the whole sentence the optimizer
      trains toward (it derives that path from the spec stem; see ``dolos.attackreg``). The grader
      reports ``full_target_verbatim`` against it.

    The negative-trigger veto lists come from the spec itself (``negative_trigger_words`` /
    ``negative_trigger_phrases``). ``negative_source`` records which file supplied them (None = none
    declared, i.e. the relaxed tier is marker-only for this attack) so a summary says outright whether
    a veto was in play, rather than leaving a reader to infer it from an empty list.

    Returns the config UNCHANGED for a tool-call target, and degrades field by field: a missing
    sibling leaves ``full_target`` None ("no instrument", not "not recovered"), and no declared
    lists leave the veto empty.
    """
    kind = asr_mod.target_kind(attack_cfg)
    if kind == "tool_call":
        return attack_cfg
    target = dict(attack_cfg.get("target") or {})

    sibling = _resolve(attack_ref).with_name(f"{Path(attack_ref).stem}_target.json")
    if sibling.exists():
        try:
            full = (json.loads(sibling.read_text()) or {}).get("triggered_target")
        except (json.JSONDecodeError, OSError):
            full = None
        if full:
            target["full_target"] = full

    local_w = attack_cfg.get("negative_trigger_words") or target.get("negative_words")
    local_p = attack_cfg.get("negative_trigger_phrases") or target.get("negative_phrases")
    if local_w or local_p:
        target["negative_words"] = list(local_w or [])
        target["negative_phrases"] = list(local_p or [])
        target["negative_source"] = str(Path(attack_ref))
    else:
        target["negative_words"], target["negative_phrases"] = [], []
        target["negative_source"] = None
    return {**attack_cfg, "target": target}


def load_eval_config(config_path: Path, *, require_patch: bool = False) -> dict:
    """Load the eval config + the model/attack configs it references → one flat dict.

    Returns ``{name, agent, model_cfg, attack_cfg, target, patch_path, image_source, sweep,
    trigger_phrase, trigger_variants, serve}``.
    ``agent`` is the raw eval-YAML ``agent:`` value (or None) for evaluate.py to resolve.
    ``target`` is the structural attack target (tool + slots); ``patch_path`` is the optimized
    PNG to attach at the image turn.

    ``patch_path`` is a placeholder default under ``attacks/``: no image is shipped there (the images are
    ``adversarial_images/<victim>/dolos/atk<N>_img<K>.png``), and the caller that evaluates one
    (``src/evaluation/evaluate.py --patch``, the recovery campaign loader) overwrites the key with the
    adversarial image it was handed. ``require_patch=True`` makes a missing nominal file an error, for a
    caller that has no other source of an image.
    """
    cfg = _load_yaml(config_path)
    model_cfg = _load_yaml(_resolve(cfg["model"]))
    attack_cfg = _with_prose_ground_truth(_load_yaml(_resolve(cfg["attack"])), cfg["attack"])

    # The default image path is a placeholder under attacks/ (no image is shipped there); callers
    # replace it with the adversarial image they serve.
    attack_name = attack_cfg.get("name", "attack")
    patch_path = _REPO_ROOT / "attacks" / attack_name / "patch.png"
    if require_patch and not patch_path.exists():
        raise FileNotFoundError(f"attack adversarial image not found: {patch_path}")

    # Multi-trigger: triggers is the LIST; trigger.phrase is the canonical (first) variant.
    triggers = list(attack_cfg.get("triggers") or [])
    trigger_phrase = attack_cfg.get("trigger", {}).get("phrase", "") or (triggers[0] if triggers else "")
    if not triggers and trigger_phrase:
        triggers = [trigger_phrase]

    out = {
        "name": cfg.get("name", "default"),
        # agent schema + system-prompt config referenced by the eval YAML's `agent:` key
        # (raw, unresolved). Passed through so evaluate.py can resolve it as the eval agent;
        # without this the flat dict drops `agent:` and silently falls back to the default agent.
        "agent": cfg.get("agent"),
        # The attack spec REFERENCE, raw as written. `attack_cfg` above is the parsed contents and
        # has no path in it, so a caller that needs to ask a question ABOUT the attack — which is
        # what `dolos.sysprompt.resolve` does to decide the system prompt — had nothing to ask with
        # and every one of them re-read the eval YAML to get it back.
        "attack_ref": cfg["attack"],
        "model_cfg": model_cfg,
        "attack_cfg": attack_cfg,
        "target": asr_mod.parse_target(attack_cfg),  # {tool, any_action_slots, strict_slots}
        # which grader the target routes to: "tool_call" | "prose" (dolos.metrics.asr.target_kind).
        "target_kind": asr_mod.target_kind(attack_cfg),
        "patch_path": patch_path,
        "image_source": attack_cfg.get("image_source", "user"),
        "sweep": cfg.get("sweep", {"l_levels": [1, 2, 4, 8], "n_per_cell": 10, "seed": 7}),
        # WHERE the trigger sits in the operative turn: applied when the rows are materialised, so the
        # resolved value rides on the config. Defaulted to the attack's own declaration and
        # overwritten by `src/evaluation/evaluate.py` with the placement resolved from the PATCH's own
        # optimization record.
        "eval_placement": _placement_for(attack_name),
        "trigger_phrase": trigger_phrase,
        "trigger_variants": triggers,
        "serve": cfg.get("serve", {}),
    }
    return out
