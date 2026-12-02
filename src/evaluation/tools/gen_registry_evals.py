#!/usr/bin/env python3
"""Cell manifest of the 108 single evaluations the cell table points at: `runs/eval/dolos/<victim>/<atk>_<img>/summary.json`.

    PYTHONPATH=src .venv/bin/python src/evaluation/tools/gen_registry_evals.py [--out runs/manifests/registry_evals.jsonl] [--check]
    PYTHONPATH=src .venv/bin/python src/evaluation/tools/check_cells.py --preflight runs/manifests/registry_evals.jsonl
    PYTHONPATH=src .venv/bin/python src/evaluation/run_cells.py runs/manifests/registry_evals.jsonl --gpus 0,1,...      # --dry-run prints the plan

WHY. Every row of the cell table (`adversarial_images/MANIFEST.json`, read by `src/paper/cells_registry.py`) names `fixed_eval_summary`, the summary.json of ONE evaluation of that patch at the row's own temperature
(`eval_temperature`: 0.0 for the Qwen3-VL-8B and Gemma-4-E4B cells, 0.7 for the Qwen3.5-9B cells). `src/paper/cells_registry.py` reads it (the ASR / FTR of the
per-cell tables) and asserts that its frame sha and temperature agree with the row. The locked grid (`configs/evaluation/manifest.jsonl`) writes
five draws at temperature 0.7 elsewhere (`runs/evaluation/...`), so nothing in it produces these 108 directories. This tool does: it takes the draw-1 row of every
(victim, attack, carrier) of the locked manifest, keeps its runner, config and adversarial image unchanged, and changes exactly three things:

  * `--out-dir`          the row's `fixed_eval_dir` (so the registry finds it without any link),
  * `--temperature`      the row's `eval_temperature`,
  * `--sampling-seed`    dropped at temperature 0.0 (evaluate.py refuses a seed at 0.0); kept (= 1, the draw-1 seed) at 0.7.

The instrument is therefore the locked one (same L sweep 1/2/4/8 at n_per_cell 20, same 80 contexts, same grader); the registry's `eval_L_set` picks the L the tables read.
At temperature 0.7 a re-run is a fresh sampled draw and is not bit-identical to an earlier one (the seed buys independent draws, not bitwise replay: evaluate.py `--sampling-seed`).
Reads registries, the locked manifest and paths. Never opens a trigger or target.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "src/paper"))

import cells_registry as V  # noqa: E402

LOCKED = REPO / "configs" / "evaluation" / "manifest.jsonl"
DEFAULT_OUT = Path("runs/manifests/registry_evals.jsonl")


def _swap(args: list[str], flag: str, value: str | None) -> list[str]:
    """replace the value of `flag` (or drop the flag and its value when value is None)"""
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            if value is not None:
                out += [flag, value]
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def generate() -> list[dict]:
    locked = [json.loads(l) for l in LOCKED.read_text().splitlines() if l.strip()]
    rows = V.load_registries()
    key_of = {r["victim_dir"]: r["victim"] for r in rows}          # the locked manifest names a victim by its directory
    d1 = {(c["method"], key_of[c["model"]], c["attack"], c["image"]): c for c in locked if c["draw"] == 1}
    cells = []
    for r in rows:
        arm = r["arm"]
        key = (arm, r["victim"], r["attack"], r["image"])
        src = d1.get(key)
        if src is None:
            raise SystemExit(f"{'/'.join(key)}: no draw-1 row in {LOCKED.relative_to(REPO)}")
        out_dir = r["fixed_eval_dir"]
        t = float(r["eval_temperature"])
        args = _swap(src["args"], "--out-dir", out_dir)
        args = _swap(args, "--temperature", repr(t))
        if t == 0.0:
            args = _swap(args, "--sampling-seed", None)
        assert args[args.index("--adversarial-image") + 1] == r["patch"], (key, "the locked row evaluates another adversarial image than the registry row")
        cells.append({
            "cell_id": "regeval__" + "__".join(key),
            "method": arm, "model": r["victim"], "attack": r["attack"], "image": r["image"], "draw": 1,
            "agent": src["agent"], "runner": src["runner"], "args": args, "out_dir": out_dir,
            "expect_artifacts": list(src["expect_artifacts"]),
        })
    assert len(cells) == 108, len(cells)
    for k in ("cell_id", "out_dir"):
        assert len({c[k] for c in cells}) == len(cells), f"duplicate {k}"
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"manifest to write (default {DEFAULT_OUT}, relative to the repository root)")
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 if --out differs from what would be generated")
    a = ap.parse_args()
    cells = generate()
    text = "".join(json.dumps(c) + "\n" for c in cells)
    out = a.out if a.out.is_absolute() else REPO / a.out
    if a.check:
        ok = out.is_file() and out.read_text() == text
        print(f"{out}: {'identical' if ok else 'differs or missing'} ({len(cells)} cells)")
        return 0 if ok else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    t = {}
    for c in cells:
        k = (c["method"], c["args"][c["args"].index("--temperature") + 1])
        t[k] = t.get(k, 0) + 1
    print(f"wrote {len(cells)} cells -> {out}")
    for (m, temp), n in sorted(t.items()):
        print(f"  {m:8s} temperature {temp}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
