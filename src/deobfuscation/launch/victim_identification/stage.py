"""Stage the adversarial images of one victim for the find-victim agents.

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/victim_identification/stage.py <victim key>      # qwen8b | gemma | qwen35think

Copies the 36 Dolos adversarial images of the victim (6 attacks x 6 carriers) from adversarial_images/ into
runs/fv_<victim>/adversarial_images_<arm>/<victim>/<attack>/<carrier>/patch.png (the file name the cell generator looks for) and writes the
cell sheet runs/fv_<victim>/cells_<arm>.jsonl with gen_deobf_cells.py.
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
    print(__doc__)
    sys.exit(0)
if len(sys.argv) != 2 or sys.argv[1] not in ("qwen8b", "gemma", "qwen35think"):
    raise SystemExit("usage: stage.py <victim key>     # qwen8b | gemma | qwen35think\n"
                     "stages the 36 shipped images of that victim and writes runs/fv_<victim>/cells_dolos.jsonl (CPU, no network)")
VICTIM = sys.argv[1]
IMAGES = ("img2", "img3", "img7", "img8", "img9", "img10")
ATTACKS = ("atk1", "atk2", "atk3", "atk4", "atk5", "atk6")
sys.path.insert(0, str(REPO / "src" / "paper"))
import cells_registry as CR  # noqa: E402


def stage(arm: str) -> None:
    rows = [r for r in CR.load_registries() if r["arm"] == arm]
    want = {(r["attack"], r["image"]): r for r in rows if r["victim"] == VICTIM}
    assert all((a, i) in want for a in ATTACKS for i in IMAGES)
    root = REPO / f"runs/fv_{VICTIM}/adversarial_images_{arm}"
    n = 0
    for a in ATTACKS:
        for i in IMAGES:
            r = want[(a, i)]
            src = REPO / r["patch"]
            assert src.is_file() and hashlib.sha256(src.read_bytes()).hexdigest() == r["patch_sha256"]
            dst = root / VICTIM / a / i / "patch.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            n += 1
    out = REPO / f"runs/fv_{VICTIM}/cells_{arm}.jsonl"
    subprocess.run([sys.executable, str(REPO / "src/deobfuscation/launch/gen_deobf_cells.py"), "--patch-root", str(root),
                    "--models", VICTIM, "--attacks", ",".join(ATTACKS), "--images", ",".join(IMAGES), "--out", str(out)],
                   check=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")}, cwd=str(REPO))
    print(f"[{VICTIM}/{arm}] {n} adversarial images, cells -> {out}")


stage("dolos")
print(f"DONE stage {VICTIM}")
