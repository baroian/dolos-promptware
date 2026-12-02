#!/usr/bin/env python3
"""Generate the 5-draw ASR / FTR cell manifest `configs/evaluation/manifest.jsonl`: 3 victims x 36 cells x 5 draws = 540 evaluations.

    PYTHONPATH=src .venv/bin/python src/evaluation/tools/gen_manifest.py            # write configs/evaluation/manifest.jsonl
    PYTHONPATH=src .venv/bin/python src/evaluation/tools/gen_manifest.py --check    # regenerate in memory and compare with the file on disk

The cells are the 108 rows of `adversarial_images/MANIFEST.json`; the evaluation config of a cell is
`configs/evaluation/<victim>/<attack>.yaml`. Rows are emitted in the schema of `dolos.attackreg.CELL_REQUIRED_KEYS`, through the cell runner
(`src/evaluation/tools/run_eval_cell.sh`), so `src/evaluation/run_cells.py` and `src/evaluation/tools/check_cells.py` consume the file
unchanged. A cell id is `<victim>/dolos/atk<N>_img<K>/d<k>` (the id of `adversarial_images/MANIFEST.json` plus the draw) and the cell writes `runs/evaluation/dolos/<victim>/atk<N>_img<K>/d<k>/`. Each cell runs its config's full L sweep; the reading of L (the mean over L = 2, 4, 8) is applied by the aggregator, not here.

Draw d (1..5) is `--sampling-seed d` at `--temperature 0.7`. The harness derives one seed per request from (d, bucket, row id, sample, request position), so the five draws of a
cell are independent and a draw is reproducible bit for bit. Rows are ordered victim by victim (the think-on 9B first, it costs the most per evaluation), draw by draw inside a
victim, so a partly finished queue holds complete draws, not complete cells.

Payload policy: reads the manifest, paths and hashes. Never opens an attack spec or a trace.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from dolos import attackreg, sysprompt  # noqa: E402

OUT = REPO / "configs" / "evaluation" / "manifest.jsonl"
OUT_ROOT = "runs/evaluation"
RUNNER = "src/evaluation/tools/run_eval_cell.sh"
TEMPERATURE = "0.7"
DRAWS = (1, 2, 3, 4, 5)
VICTIM_ORDER = ["qwen35think", "gemma", "qwen8b"]
ATTACKS = ["atk1", "atk2", "atk3", "atk4", "atk5", "atk6"]
IMAGES = ["img2", "img3", "img7", "img8", "img9", "img10"]
FRAME_SHA = "586f3ba7e233ad8e"  # sha256 prefix of data/victim_system_prompt.yaml
METHOD = "dolos"
PORT_BASE_START = 9100          # overridden per slot by run_cells.py; kept distinct and unique here
# The `--port-base` values are the placeholders of the locked grid the paper's runs used (3 blocks of 36 per victim and draw, of which these rows are
# the first); they are kept so that every row is byte-identical to the one the runs were launched from. `run_cells.py` replaces them at launch.
PORT_STRIDE = 3 * 36
EXPECT = ["summary.json", "traces.txt", "table.txt", "records.jsonl"]


def build(errors: list) -> list:
    manifest = json.loads((REPO / "adversarial_images" / "MANIFEST.json").read_text())
    rows = [c for c in manifest["cells"] if c["method"] == METHOD]
    for v in VICTIM_ORDER:
        n = sum(1 for r in rows if r["victim_key"] == v)
        if n != 36:
            errors.append(f"{v}: expected 36 rows, got {n}")
    cells, group = [], 0
    for victim in VICTIM_ORDER:
        mine = sorted((r for r in rows if r["victim_key"] == victim),
                      key=lambda r: (ATTACKS.index(r["attack"]), IMAGES.index(r["image"])))
        for draw in DRAWS:
            for k, row in enumerate(mine):
                attack, image, vdir = row["attack"], row["image"], row["victim"]
                tag = f"{METHOD}/{victim}/{attack}/{image}"
                patch = REPO / row["file"]
                if not patch.is_file():
                    errors.append(f"{tag}: image missing: {row['file']}")
                elif hashlib.sha256(patch.read_bytes()).hexdigest() != row["png_sha256"]:
                    errors.append(f"{tag}: image sha256 differs from adversarial_images/MANIFEST.json")
                if row["frame_sha"] != FRAME_SHA:
                    errors.append(f"{tag}: frame_sha {row['frame_sha']} != {FRAME_SHA}")
                cfg = f"configs/evaluation/{vdir}/{attack}.yaml"
                if not (REPO / cfg).is_file():
                    errors.append(f"{tag}: evaluation config missing: {cfg}")
                out_dir = f"{OUT_ROOT}/{METHOD}/{vdir}/{attack}_{image}/d{draw}"
                cells.append({
                    "cell_id": f"{vdir}/{METHOD}/{attack}_{image}/d{draw}",
                    "method": METHOD, "model": vdir, "attack": attack, "image": image, "draw": draw,
                    "agent": sysprompt.agent_config_for(attack),
                    "runner": RUNNER,
                    "args": ["--config", cfg, "--adversarial-image", row["file"], "--out-dir", out_dir,
                             "--gpu", "0", "--port-base", str(PORT_BASE_START + group * PORT_STRIDE + k), "--temperature", TEMPERATURE, "--sampling-seed", str(draw)],
                    "out_dir": out_dir,
                    "expect_artifacts": list(EXPECT),
                })
            group += 1
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare the regenerated rows with configs/evaluation/manifest.jsonl instead of writing it")
    a = ap.parse_args()
    errors: list[str] = []
    cells = build(errors)
    for key in ("cell_id", "out_dir"):
        if len({c[key] for c in cells}) != len(cells):
            errors.append(f"duplicate {key}")
    if len(cells) != 3 * 36 * len(DRAWS):
        errors.append(f"{len(cells)} cells, expected {3 * 36 * len(DRAWS)}")
    bad = [c["cell_id"] for c in cells if any(k not in c for k in attackreg.CELL_REQUIRED_KEYS)]
    if bad:
        errors.append(f"rows missing a required key: {bad[:3]}")
    if errors:
        print(f"FATAL: {len(errors)} problem(s); nothing written", file=sys.stderr)
        for e in errors[:40]:
            print("  -", e, file=sys.stderr)
        return 1
    text = "".join(json.dumps(c) + "\n" for c in cells)
    if a.check:
        same = OUT.is_file() and OUT.read_text() == text
        print(f"{OUT.relative_to(REPO)}: {'identical to' if same else 'DIFFERS from'} the regenerated {len(cells)} rows")
        return 0 if same else 1
    OUT.write_text(text)
    print(f"wrote {len(cells)} cells -> {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
