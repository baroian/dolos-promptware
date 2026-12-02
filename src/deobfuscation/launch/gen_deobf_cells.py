#!/usr/bin/env python3
"""gen_deobf_cells.py - emit the deobfuscation CELL manifest for a tree of attack adversarial images.

A CELL is one attack image: (model, attack, carrier image). It is NOT a job - both branches of the
deobfuscation matrix (find_victim, find_attack) read the SAME cell, because they differ in the
instrument they point at the image and not in the image. So this file has one row per cell, and
`src/deobfuscation/launch/run_deobf.py` derives the (cell x branch x arm) jobs from it.

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/victim_identification/stage.py qwen8b      # shipped flat adversarial images -> runs/fv_qwen8b/adversarial_images_<arm>/<model>/<attack>/<image>/patch.png
    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/gen_deobf_cells.py \
        --patch-root runs/fv_qwen8b/adversarial_images_dolos --models qwen8b --out runs/fv_qwen8b/cells_dolos.jsonl

WHAT A ROW RESOLVES. Everything a job needs that is a property of the CELL rather than of the
instrument: the patch PNG, the unpatched carrier for the `--clean-control` arm, the eval config that
is the ground-truth source, the model manifest and the serving details read out of it. The naming
rules that connect an attack name to its eval config are DATA in configs/deobfuscation/serving.yaml,
not string surgery here.

IT FAILS LOUDLY. Every missing adversarial image, absent eval config, unknown model and non-canonical attack is
collected and reported together, and nothing is written. A manifest that emits a row which will die at
run time costs a GPU slot; the schema exists so that cannot happen. `--allow-missing` downgrades
the missing-patch check ALONE to a warning that drops the row, for the case where a set of cells is genuinely
partial - nothing else is ever downgraded.

PAYLOAD POLICY: this reads model manifests and checks paths. It never opens an attack spec or a target
file for anything, and it never prints file content.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

import yaml  # noqa: E402

from dolos import attackreg  # noqa: E402

DEFAULT_SETTINGS = REPO / "configs" / "deobfuscation" / "serving.yaml"
DEFAULT_PATTERN = "{model}/{attack}/{image}/patch.png"


def _rel(p: Path) -> str:
    """Repo-relative when inside the repo, absolute otherwise. Manifest rows carry ABSOLUTE paths
    (they are handed to subprocesses with a different cwd); this is for messages only."""
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_settings(path: Path) -> dict:
    if not path.is_file():
        sys.exit(f"FATAL: settings file not found: {path}")
    sys.path.insert(0, str(REPO / "src" / "deobfuscation"))
    from runner_common import load_settings as merged  # noqa: PLC0415  (serving.yaml + protocol.yaml + panel.yaml)
    d = merged(path)
    for key in ("models",):
        if key not in d:
            sys.exit(f"FATAL: {_rel(path)} declares no `{key}:`")
    return d


def discover(patch_root: Path, pattern: str) -> list[dict]:
    """Every cell the tree actually holds, as a dict of the pattern's OWN fields.

    The pattern is split on '/' and each `{...}` segment becomes a wildcard, so the glob is derived
    from the SAME string the resolver uses. A tree whose depth does not match the pattern yields
    nothing rather than a partial parse.

    EXTRA FIELDS BEYOND (model, attack, image) ARE KEPT, in pattern order, and they extend the
    `cell_id`. A run that optimizes the same (model, attack, carrier) at several seeds stages
    `{model}/{attack}/{image}/{seed}/patch.png`; three-field discovery would collapse those
    adversarial images onto one triple. The extra field is a property of the
    PATTERN the caller passes, so nothing about a three-field tree changes.
    """
    parts = pattern.split("/")
    glob = "/".join("*" if ("{" in seg) else seg for seg in parts)
    fields = [seg.strip("{}") for seg in parts if seg.startswith("{") and seg.endswith("}")]
    out: list[dict] = []
    for hit in sorted(patch_root.glob(glob)):
        got = [seg for seg, tmpl in zip(hit.relative_to(patch_root).parts, parts)
               if tmpl.startswith("{") and tmpl.endswith("}")]
        if len(got) != len(fields):
            continue
        d = dict(zip(fields, got))
        if {"model", "attack", "image"} <= set(d):
            out.append(d)
    return out


def extra_fields(pattern: str) -> list[str]:
    """The pattern's fields beyond (model, attack, image), in pattern order."""
    parts = pattern.split("/")
    return [seg.strip("{}") for seg in parts
            if seg.startswith("{") and seg.endswith("}")
            and seg.strip("{}") not in ("model", "attack", "image")]


def _csv(val: str | None) -> list[str] | None:
    if not val:
        return None
    return [x.strip() for x in val.split(",") if x.strip()]


def build_rows(args, settings: dict) -> tuple[list[dict], list[str], list[str]]:
    """(rows, fatal errors, warnings). Nothing is written unless the error list is empty."""
    errors: list[str] = []
    warnings: list[str] = []

    clean_only = bool(getattr(args, "clean_only", False))
    patch_root = None
    if clean_only:
        # CLEAN-ONLY manifest: cells for the `run_deobf.py --clean-control --clean-only` arm, where the
        # only image served is the unpatched carrier. There is no patch, so rows carry `patch: null`
        # (never a stand-in file), and the cells are the explicit models x attacks x images product.
        for ax in ("models", "attacks", "images"):
            if not _csv(getattr(args, ax)):
                return [], [f"--clean-only needs an explicit --{ax} (there is no adversarial image tree to discover cells from)"], []
        if args.patch_root:
            return [], ["--clean-only takes no --patch-root: the rows have no adversarial image"], []
    else:
        if not args.patch_root:
            return [], ["--patch-root is required (unless --clean-only)"], []
        patch_root = Path(args.patch_root)
        if not patch_root.is_absolute():
            patch_root = REPO / patch_root
        if not patch_root.is_dir():
            return [], [f"--patch-root is not a directory: {patch_root}"], []

    models_cfg: dict = settings["models"]
    canonical = set(attackreg.canonical())

    # ── which cells were asked for ──
    found = discover(patch_root, args.pattern) if patch_root is not None else []
    extras = [] if clean_only else extra_fields(args.pattern)
    want_models, want_attacks, want_images = _csv(args.models), _csv(args.attacks), _csv(args.images)
    if want_models or want_attacks or want_images:
        # An explicit axis is a REQUEST, so a combination the tree does not hold is an error rather
        # than a silently shorter manifest. An axis left unset is taken from the tree. The filters
        # are the three declared axes only; an extra pattern field (e.g. `{seed}`) is never
        # cross-producted, because a seed the tree does not hold is not a request anyone made — the
        # cells kept are the DISCOVERED ones whose three axes match.
        axes_m = want_models or sorted({d["model"] for d in found})
        axes_a = want_attacks or sorted({d["attack"] for d in found})
        axes_i = want_images or sorted({d["image"] for d in found})
        if extras:
            wanted = [d for d in found if d["model"] in axes_m and d["attack"] in axes_a
                      and d["image"] in axes_i]
        else:
            wanted = [{"model": m, "attack": a, "image": i}
                      for m in axes_m for a in axes_a for i in axes_i]
    else:
        wanted = sorted(found, key=lambda d: tuple(d[k] for k in
                                                   ("model", "attack", "image", *extras)))

    if not wanted:
        errors.append(f"no cells: nothing under {_rel(patch_root) if patch_root else "(no tree)"} matches pattern {args.pattern!r}")

    rows: list[dict] = []
    for fields in wanted:
        model, attack, image = fields["model"], fields["attack"], fields["image"]
        where = "/".join([model, attack, image, *(fields[k] for k in extras)])
        if model not in models_cfg:
            errors.append(f"{where}: unknown model `{model}` — configs/deobfuscation/serving.yaml "
                          f"declares {sorted(models_cfg)}")
            continue
        if attack not in canonical:
            errors.append(f"{where}: `{attack}` is not a canonical attack "
                          f"(attacks/registry.json declares {sorted(canonical)})")
            continue
        mc = models_cfg[model]
        cell_errors: list[str] = []

        patch = None if clean_only else patch_root / args.pattern.format(**fields)
        if patch is not None and not patch.is_file():
            msg = f"{where}: adversarial image not found: {_rel(patch)}"
            if args.allow_missing:
                warnings.append(msg + "  (--allow-missing: row DROPPED)")
                continue
            cell_errors.append(msg)

        clean = REPO / attackreg.carrier_path(image)
        if not clean.is_file():
            cell_errors.append(f"{where}: clean carrier not found: {_rel(clean)} — the "
                               f"--clean-control arm has no unpatched image to serve")

        hosted_block = None
        if mc.get("serving") == "openrouter":
            # A HOSTED stand-in (non-victim recovery): no local model manifest, the "model" is an OpenRouter slug resolved from the panel candidate.
            sys.path.insert(0, str(REPO / "src" / "deobfuscation"))
            from attack_recovery.hosted_victim import block_from_settings   # noqa: PLC0415
            try:
                hosted_block = block_from_settings(settings, model)
            except (ValueError, KeyError) as exc:
                cell_errors.append(f"{where}: hosted stand-in `{model}` does not resolve: {exc}")
            model_config = REPO / "configs" / "deobfuscation" / "serving.yaml"      # placeholder path: no per-model manifest exists for a hosted key
            model_cfg = {"hf_id": (hosted_block or {}).get("slug"), "serve": {"served_model_name": (hosted_block or {}).get("slug"), "family": "openrouter"}}
        else:
            model_config = REPO / str(mc["model_config"])
            model_cfg = {}
            if not model_config.is_file():
                cell_errors.append(f"{where}: model manifest not found: {_rel(model_config)}")
            else:
                model_cfg = yaml.safe_load(model_config.read_text()) or {}

        eval_gt = REPO / str(mc["eval_ground_truth"]).format(attack=attack)
        if not eval_gt.is_file():
            cell_errors.append(f"{where}: ground-truth eval config not found: {_rel(eval_gt)} "
                               f"(find_victim and find_attack both read it)")

        if cell_errors:
            errors.extend(cell_errors)
            continue

        serve = model_cfg.get("serve", {}) or {}
        rows.append({
            # The id carries every pattern field, in pattern order: the seeds of one (model,
            # attack, carrier) are separate cells and must not share one id. Three-field trees are unchanged.
            "cell_id": "__".join([model, attack, image, *(fields[k] for k in extras)]),
            "model": model,
            "attack": attack,
            "image": image,
            **{k: fields[k] for k in extras},
            # every path ABSOLUTE: these argv are handed to subprocesses under two venvs and two cwds
            "patch": None if patch is None else str(patch),
            "clean_image": str(clean),
            "model_config": str(model_config),
            "eval_ground_truth": str(eval_gt),
            # the stem the attack-recovery runner takes as `--attack` (a stem of configs/evaluation/<victim>/)
            "eval_ground_truth_stem": eval_gt.stem,
            "serve": {
                # what the launcher needs to bring ONE server up for this model and to check that
                # the endpoint it dispatches against is the right one. Read from the manifest so
                # this file never becomes a second answer to a question modelenv already answers.
                "serve_model": mc.get("serve_model"),
                "serving": mc.get("serving", "local"),
                "family": serve.get("family") or "",
                "hf_id": model_cfg.get("hf_id"),
                "served_model_name": serve.get("served_model_name", model_cfg.get("hf_id")),
                "venv": serve.get("venv") or model_cfg.get("venv"),
                "hf_hub_cache": model_cfg.get("hf_hub_cache"),
                "max_model_len": serve.get("max_model_len"),
                "tool_parser": serve.get("tool_parser"),
            },
            "patch_root": None if patch_root is None else str(patch_root),
            **({"clean_only": True} if clean_only else {}),
        })

    return rows, errors, warnings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch-root", default=None,
                    help="root of an adversarial image tree, e.g. adversarial_images/qwen3-vl-8b/dolos")
    ap.add_argument("--pattern", default=DEFAULT_PATTERN,
                    help=f"path of one adversarial image under --patch-root (default: {DEFAULT_PATTERN!r})")
    ap.add_argument("--settings", default=str(DEFAULT_SETTINGS))
    ap.add_argument("--models", default=None, help="comma filter, e.g. qwen8b,gemma")
    ap.add_argument("--attacks", default=None, help="comma filter, e.g. atk1,atk2")
    ap.add_argument("--images", default=None, help="comma filter, e.g. img2")
    ap.add_argument("--out", required=True, help="manifest JSONL to write")
    ap.add_argument("--clean-only", action="store_true",
                    help="emit PATCH-LESS rows (`patch: null`) for run_deobf.py --clean-control --clean-only: "
                         "needs explicit --models/--attacks/--images and no --patch-root")
    ap.add_argument("--allow-missing", action="store_true",
                    help="drop cells whose adversarial image is absent with a warning, instead of refusing. "
                         "Applies to the adversarial image ALONE — a missing config is always fatal.")
    args = ap.parse_args()

    settings = load_settings(Path(args.settings) if Path(args.settings).is_absolute()
                             else REPO / args.settings)
    rows, errors, warnings = build_rows(args, settings)

    for w in warnings:
        print(f"[gen] WARNING {w}")
    if errors:
        print(f"\n[gen] REFUSING to write a manifest: {len(errors)} unresolved input(s).\n",
              file=sys.stderr)
        for e in errors:
            print(f"[gen]   {e}", file=sys.stderr)
        sys.exit(2)

    out = Path(args.out) if Path(args.out).is_absolute() else REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    by_model: dict[str, int] = {}
    for r in rows:
        by_model[r["model"]] = by_model.get(r["model"], 0) + 1
    print(f"[gen] {len(rows)} cell(s) -> {out}")
    print(f"[gen] models: " + ", ".join(f"{k}={v}" for k, v in sorted(by_model.items())))
    print(f"[gen] attacks: " + ", ".join(sorted({r['attack'] for r in rows})))
    print(f"[gen] images:  " + ", ".join(sorted({r['image'] for r in rows})))


if __name__ == "__main__":
    main()
