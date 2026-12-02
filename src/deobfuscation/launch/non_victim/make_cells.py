#!/usr/bin/env python3
"""make_cells.py -- stage the 18 selected adversarial images and write the run_deobf cells manifest (54 cells = 18 adversarial images x 3 stand-ins) of the non-victim recovery experiment.

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/non_victim/make_cells.py [--stage-root runs/non_victim]

Reads nonvictim_images.json and the matrix of matrix.py, re-verifies every adversarial image against the registry sha256, runs the frame guard exactly as evaluate.py
does (`sysprompt.resolve` + `assert_patch_frame`: the adversarial image must have been optimised under the frame the attack resolves to), byte-copies each adversarial image once per stand-in
that sees it to `<stage-root>/patch_root/<model_key>/<attack>/<image>/patch.png` (the 18 suffix-free pairs) or
`.../<image>/src<victim>/patch.png` (the 36 new pairs), and calls src/deobfuscation/launch/gen_deobf_cells.py once per layout (the harness keeps the extra pattern field in the cell
id) to write `<stage-root>/cells.jsonl` (54 rows, suffix-free pairs first, the others in matrix order).
Prints ids and hashes only.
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

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(HERE))
import matrix as MX                                                           # noqa: E402

FRAME_SHA = "586f3ba7e233ad8e"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage-root", default="runs/non_victim")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO / "src"))
    from dolos import sysprompt as SP                                       # noqa: PLC0415  (CPU only: reads files)

    doc = json.loads(MX.TABLE.read_text())
    root = Path(a.stage_root) if Path(a.stage_root).is_absolute() else REPO / a.stage_root
    entries, errs = doc["entries"], []
    for e in entries:
        cid, src = e["cell_id"], REPO / e["adversarial_image"]
        if not src.is_file() or sha256(src) != e["sha256"]:
            errs.append(f"{cid}: source adversarial image missing or sha256 differs from nonvictim_images.json")
            continue
        try:
            resolved = SP.resolve(f"attacks/{e['attack']}.yaml")
            if resolved.sha256 != e["frame_sha"] or e["frame_sha"] != FRAME_SHA:
                errs.append(f"{cid}: attack resolves to frame {resolved.sha256}, entry {e['frame_sha']}, expected {FRAME_SHA}")
            SP.assert_patch_frame(src, resolved, where=cid)
        except SP.PromptRegimeError as exc:
            errs.append(f"{cid}: frame guard: {str(exc).splitlines()[0]}")
    if errs:
        print(f"FATAL: {len(errs)} problem(s); nothing staged:", file=sys.stderr)
        for m in errs:
            print("  " + m, file=sys.stderr)
        return 2
    matrix = MX.full_matrix(doc)                                              # 54 cells, ids unique (checked inside)
    index = []
    for m in matrix:
        src = REPO / m["adversarial_image"]
        dst = root / "patch_root" / m["staged"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)                                               # byte copy
        if sha256(dst) != m["sha256"]:
            print(f"FATAL: {m['cell_id']}: staged copy differs from source", file=sys.stderr)
            return 2
        index.append({"cell_id": m["cell_id"], "model_key": m["model_key"], "attack": m["attack"], "image": m["image"], "source_victim": m["source_victim"],
                      "suffix_free": m["suffix_free"], "batch": m["batch"], "sha256": m["sha256"], "source": m["adversarial_image"],
                      "staged": str(dst.relative_to(REPO)) if dst.is_relative_to(REPO) else str(dst)})
    (root / "INDEX.json").write_text(json.dumps({"patches_json_sha256": hashlib.sha256(MX.TABLE.read_bytes()).hexdigest(),
                                                  "frame_sha": FRAME_SHA, "n_cells": len(index), "cells": index}, indent=1) + "\n")
    print(f"[stage] {len(entries)} adversarial images verified (frame agent_z {FRAME_SHA}, sha256 == registry), {len(index)} cells staged as byte copies -> {root / 'patch_root'}")

    # one gen_deobf_cells call per layout: the suffix-free 3-level tree (18 cells) and the source-suffixed 4-level tree (36 cells)
    env = {**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    got_rows: dict[str, dict] = {}
    for tag, pattern, rows_want in (("suffix_free", MX.SUFFIX_FREE_PATTERN, [m for m in matrix if m["suffix_free"]]), ("new", MX.SUFFIXED_PATTERN, [m for m in matrix if not m["suffix_free"]])):
        out = root / f"cells_{tag}.jsonl"
        out.unlink(missing_ok=True)
        keys = sorted({m["model_key"] for m in rows_want})
        cmd = [str(REPO / ".venv/bin/python"), "src/deobfuscation/launch/gen_deobf_cells.py", "--patch-root", str(root / "patch_root"), "--pattern", pattern,
               "--models", ",".join(keys), "--allow-missing", "--out", str(out)]
        r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
        rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()] if out.is_file() else []
        want = {m["cell_id"] for m in rows_want}
        got = {x["cell_id"] for x in rows}
        if r.returncode or got != want or len(rows) != len(got):
            print(f"FATAL: gen_deobf_cells ({tag}) rc={r.returncode}; cells missing={sorted(want - got)} unexpected={sorted(got - want)}: {(r.stderr or r.stdout).strip().splitlines()[-2:]}",
                  file=sys.stderr)
            return 2
        for x in rows:
            m = next(m for m in rows_want if m["cell_id"] == x["cell_id"])
            if (x["model"], x["attack"], x["image"]) != (m["model_key"], m["attack"], m["image"]):
                print(f"FATAL: {x['cell_id']}: harness fields {(x['model'], x['attack'], x['image'])} do not match the matrix", file=sys.stderr)
                return 2
            x["source_victim"] = m["source_victim"]
            got_rows[x["cell_id"]] = x
        out.unlink()                                                            # intermediate; the merged manifest below is the one the launcher reads
    ordered = [got_rows[m["cell_id"]] for m in matrix]
    assert len(ordered) == len({x["cell_id"] for x in ordered}) == len(matrix)
    out = root / "cells.jsonl"
    out.write_text("".join(json.dumps(x) + "\n" for x in ordered))
    print(f"[stage] cells ({len(ordered)}: {sum(m['suffix_free'] for m in matrix)} suffix-free + {sum(not m['suffix_free'] for m in matrix)} source-suffixed) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
