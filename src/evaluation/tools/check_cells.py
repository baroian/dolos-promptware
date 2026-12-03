#!/usr/bin/env python3
"""Validate a grid manifest before launch, and verify its artifacts after.

Two modes, deliberately in one file because they must agree on what a cell IS:

``--preflight``  everything checkable on the CPU before any GPU is spent. Refuses a manifest
                 that would fail at run time: malformed lines, missing keys, duplicate ``cell_id``
                 or ``out_dir``, a runner that does not exist or does not parse as bash, a flag
                 value that names a file that is not on disk, or an output directory that already
                 holds the artifacts we are about to write. It also refuses a manifest that would
                 NOT fail at run time and is wrong anyway: a cell whose ``method`` does not
                 implement its ``attack``, per ``attacks/registry.json``.

(default)        post-run verification. Reports every cell as DONE / PENDING / FAILED by looking at
                 the ARTIFACTS on disk: a submitted job is not a finished one.

A duplicate ``out_dir`` is the headline pre-flight check. Two concurrent cells sharing an output
directory produce a correctly-named run directory holding the other cell's artifact, with an
internally consistent manifest, so nothing downstream complains.

Payload policy: reads a manifest of paths and reports counts and paths. Never prints payload text.

Exit codes: 0 all good, 1 something failed or is missing, 2 usage error.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]

# This may be invoked with the bare venv interpreter and no PYTHONPATH, so put the repo root on the
# path ourselves rather than requiring every caller to remember. hfpins is stdlib-only by design.
sys.path.insert(0, str(REPO / "src"))
from dolos import attackreg, hfpins, sysprompt  # noqa: E402

# The cell schema is defined ONCE, in dolos.attackreg, and read from there by this pre-flight and by
# the launch-time reader.
REQUIRED = attackreg.CELL_REQUIRED_KEYS

#: argv flags whose value names a file that must already exist at launch time. Kept explicit rather
#: than "anything that looks like a path" — the latter fires on output paths, which correctly do not
#: exist yet, and a check that cries wolf gets disabled.
INPUT_FILE_FLAGS = {
    "--attack",
    "--attack_config",
    "--target_json",
    "--image",
    "--image_path",
    "--init_image",
    "--config",
    "--patch",
    "--adversarial-image",
    "--spec",
}


def load(manifest: Path) -> list[dict]:
    if not manifest.is_file():
        sys.exit(f"FATAL: manifest not found: {manifest}")
    cells = []
    for lineno, raw in enumerate(manifest.read_text().splitlines()):
        if not raw.strip():
            continue
        try:
            cell = json.loads(raw)
            # a manifest may carry repository-relative out_dir values; they resolve against the checkout
            if isinstance(cell.get("out_dir"), str) and not Path(cell["out_dir"]).is_absolute():
                cell["out_dir"] = str(REPO / cell["out_dir"])
            cells.append(cell)
        except json.JSONDecodeError as exc:
            sys.exit(f"FATAL: {manifest}:{lineno + 1} is not valid JSON: {exc}")
    if not cells:
        sys.exit(f"FATAL: {manifest} contains no cells")
    return cells


def _hf_id_from_eval_config(ref: str) -> str | None:
    """The hf_id an EVAL config will load: config -> its ``model:`` manifest -> that ``hf_id:``.

    Eval cells (the locked ASR/FTR grid) name a CONFIG, never a ``--model``, so without
    this hop the pinned-revision guard below silently covers none of them — which is the quiet half
    of the failure it exists to catch, where a repointed cache swaps the chat template and the run
    completes with numbers nobody can attribute to a revision.
    """
    try:
        p = Path(ref)
        p = p if p.is_absolute() else REPO / p
        model_ref = (yaml.safe_load(p.read_text()) or {}).get("model")
        if not model_ref:
            return None
        m = Path(model_ref)
        m = m if m.is_absolute() else REPO / m
        return (yaml.safe_load(m.read_text()) or {}).get("hf_id")
    except Exception:      # noqa: BLE001 — a malformed config is reported by the checks above
        return None


def _model_ids(args: list[str]) -> list[str]:
    """The HF repo ids a cell's argv will load — from ``--model X``/``--model=X`` directly, or
    resolved through ``--config X`` for cells that name an eval config instead of a model."""
    out = []
    for j, a in enumerate(args):
        val = None
        if a == "--model" and j + 1 < len(args):
            val = args[j + 1]
        elif a.startswith("--model="):
            val = a.split("=", 1)[1]
        if val:
            out.append(val)
            continue
        cfg_ref = None
        if a == "--config" and j + 1 < len(args):
            cfg_ref = args[j + 1]
        elif a.startswith("--config="):
            cfg_ref = a.split("=", 1)[1]
        if cfg_ref:
            hf_id = _hf_id_from_eval_config(cfg_ref)
            if hf_id:
                out.append(hf_id)
    return out


def preflight(cells: list[dict], manifest: Path, overwrite: bool) -> int:
    errs: list[str] = []
    warns: list[str] = []

    for i, c in enumerate(cells):
        tag = f"cell {i} ({c.get('cell_id', '<no cell_id>')})"
        missing = [k for k in REQUIRED if k not in c]
        if missing:
            errs.append(f"{tag}: missing required keys: {', '.join(missing)}")
            continue

        # A gated cell is one a generator emitted for the record but that is known not to be
        # runnable yet. Refusing the whole manifest is deliberate: a per-line "skip" flag that the
        # launcher honours is a flag that can be misread, and the failure mode is a cell silently
        # not running while the array reports success. The generator's model/attack filters produce
        # the launchable subset; this refusal makes the gate load-bearing rather than decorative.
        if c.get("gated"):
            reason = c.get("gated_reason") or "<no gated_reason recorded>"
            errs.append(
                f"{tag}: cell is GATED and must not be launched: {reason}\n"
                f"    Generate a filtered manifest containing only launchable cells instead of "
                f"submitting this one."
            )
            continue

        if not isinstance(c["args"], list) or not all(isinstance(a, str) for a in c["args"]):
            errs.append(f"{tag}: 'args' must be a list of strings")
        if not isinstance(c["expect_artifacts"], list) or not c["expect_artifacts"]:
            errs.append(f"{tag}: 'expect_artifacts' must be a non-empty list")

        # The arm must actually implement the attack it claims. This is the ONLY check here that
        # looks at what a cell MEANS rather than at whether it will start, and it is the one whose
        # failure is silent: every other problem below stops the cell, whereas a method/attack pair
        # nobody implements RUNS — the runner exists, the spec resolves, the artifact gate passes —
        # and lands a number in the grid under a label no code ever honoured. See dolos.attackreg.
        problem = attackreg.check_cell(c["method"], c["attack"])
        if problem:
            errs.append(f"{tag}: {problem}")

        # And it must run in the frame its ATTACK declares. Same class of failure as the pairing
        # above and the same reason to catch it here: a cell naming the other real agent config does
        # not stop, it produces an adversarial image optimized against a system prompt the grader never serves.
        # Re-derived from the spec rather than trusted, so a hand-edited or stale manifest fails in the
        # pre-flight instead of after a model load.
        try:
            want_agent = sysprompt.agent_config_for(c["attack"])
        except sysprompt.PromptRegimeError as exc:
            errs.append(f"{tag}: {exc}")
        else:
            if c["agent"] != want_agent:
                errs.append(f"{tag}: agent={c['agent']!r} but attack {c['attack']!r} declares "
                            f"{sysprompt.FIELD}-resolved frame {want_agent!r}")
            elif not (REPO / want_agent).is_file():
                errs.append(f"{tag}: agent config does not exist: {want_agent}")

        out = Path(c["out_dir"])
        if not out.is_absolute():
            errs.append(f"{tag}: out_dir must be absolute, got {c['out_dir']}")

        runner = REPO / c["runner"]
        if not runner.is_file():
            errs.append(f"{tag}: runner does not exist: {c['runner']}")
        else:
            rc = subprocess.run(["bash", "-n", str(runner)], capture_output=True, text=True)
            if rc.returncode != 0:
                errs.append(f"{tag}: runner is not valid bash: {c['runner']}\n    {rc.stderr.strip()}")

        # every input-file flag must resolve NOW; an output path is allowed not to exist yet
        args = c.get("args", [])
        for j, a in enumerate(args):
            if a in INPUT_FILE_FLAGS and j + 1 < len(args):
                val = args[j + 1]
                if not Path(val).exists():
                    errs.append(f"{tag}: {a} points at a file that does not exist: {val}")
            for flag in INPUT_FILE_FLAGS:
                if a.startswith(flag + "="):
                    val = a.split("=", 1)[1]
                    if not Path(val).exists():
                        errs.append(f"{tag}: {flag} points at a file that does not exist: {val}")

        # refuse to overwrite a completed cell unless told to
        if out.is_dir() and not overwrite:
            present = [a for a in c.get("expect_artifacts", []) if (out / a).is_file()]
            if present:
                errs.append(
                    f"{tag}: out_dir already holds {len(present)} of "
                    f"{len(c['expect_artifacts'])} expected artifacts: {out}\n"
                    f"    This would overwrite a completed cell. Pass --overwrite to proceed, or "
                    f"point the manifest at a fresh out_dir."
                )

    # Every model this manifest will load must still be at its pinned HF revision. This is the one
    # pre-flight check about the world outside the manifest, and it earns its place: a cache whose
    # refs/main has been repointed by a stray online resolution fails at model load, and the quieter version, where the new revision
    # carries a different chat template, does not fail at all. See src/dolos/hfpins.py.
    pins = hfpins.load_pins()
    for model_id in sorted({m for c in cells for m in _model_ids(c.get("args", []))}):
        problem = hfpins.check(model_id, pins)
        if problem:
            errs.append(f"HF REVISION: {problem}")

    # uniqueness — the check that matters most
    for key in ("cell_id", "out_dir"):
        dupes = [v for v, n in Counter(c.get(key) for c in cells).items() if n > 1 and v is not None]
        for d in dupes:
            errs.append(
                f"DUPLICATE {key}: {d!r} appears "
                f"{sum(1 for c in cells if c.get(key) == d)} times. Concurrent cells sharing an "
                f"{key} silently cross-contaminate — one cell's artifact lands under another "
                f"cell's name, with a self-consistent manifest, and nothing downstream notices."
            )

    for w in warns:
        print(f"WARN: {w}")
    if errs:
        print(f"\nFATAL: {len(errs)} problem(s) in {manifest}:\n", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(f"preflight OK: {len(cells)} cells, all unique, all inputs resolve, all runners parse, "
          f"all models at their pinned HF revision, every method implements the attack it claims, "
          f"every cell carries the system-prompt frame its attack declares")
    return 0


def _is_mock_summary(path: Path) -> bool:
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and bool(d.get("dry_run") or d.get("client") == "mock")


def _integrity_failed(path: Path) -> bool:
    """True when summary.json records that evaluate.py refused to certify the run (rollouts that never executed)."""
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and (d.get("integrity") or {}).get("status") == "FAIL"


def triage(cells: list[dict]) -> tuple[list[dict], list[dict], list[tuple[dict, list[str]]]]:
    """Split a manifest into (done, pending, failed) by ARTIFACTS on disk, never by queue state.

    PUBLIC because it is the repo's one definition of what "this cell is finished" means, and a
    second definition is how a launcher comes to skip a cell this file would re-run (or the reverse).
    `src/evaluation/run_cells.py` gates its work queue on it."""
    done, pending, failed = [], [], []
    for c in cells:
        out = Path(c["out_dir"])
        expect = c.get("expect_artifacts", [])
        present = [a for a in expect if (out / a).is_file() and (out / a).stat().st_size > 0]
        if len(present) == len(expect):
            if "summary.json" in expect and _is_mock_summary(out / "summary.json"):
                # a `evaluate.py --dry-run` that was given this cell's --out-dir: mock-client numbers, not a finished cell
                failed.append((c, ["summary.json (written by a --dry-run: mock client, not a measurement)"]))
            elif "summary.json" in expect and _integrity_failed(out / "summary.json"):
                # the run wrote its files but evaluate.py refused to certify it: re-run it, never skip it
                failed.append((c, ["summary.json (integrity FAIL: rollouts never executed; the cell is re-run)"]))
            else:
                done.append(c)
        elif not present and not out.is_dir():
            pending.append(c)
        elif not present:
            # the directory exists but nothing landed in it: the cell ran and produced nothing
            failed.append((c, expect))
        else:
            failed.append((c, [a for a in expect if a not in present]))
    return done, pending, failed


def emit_unfinished(cells: list[dict], manifest: Path, out: Path | None) -> int:
    """Write the not-yet-DONE subset of a manifest as a launchable manifest of its own.

    A grid is resumed far more often than it is launched clean, and the alternative to this is a
    hand-filtered copy or `--overwrite`, which are the two ways a finished cell gets destroyed by a
    re-submission aimed at its neighbours. Both PENDING and FAILED are emitted: a cell that ran and
    wrote a partial set has to be re-run, and it is precisely the case a "pending only" filter would
    drop while reporting success. DONE cells are never emitted, so the result submits clean without
    `--overwrite` and cannot touch a completed out_dir.

    Order is preserved from the input manifest, so array indices remain readable against it.
    """
    done, pending, failed = triage(cells)
    keep_ids = {c["cell_id"] for c in pending} | {c["cell_id"] for c, _ in failed}
    rows = [c for c in cells if c["cell_id"] in keep_ids]
    text = "".join(json.dumps(c) + "\n" for c in rows)
    if out is None:
        sys.stdout.write(text)
    else:
        out.write_text(text)
        print(f"{manifest}: wrote {len(rows)} unfinished cell(s) ({len(pending)} pending, "
              f"{len(failed)} failed; {len(done)} done, skipped) -> {out}", file=sys.stderr)
    return 0 if rows else 3   # 3: nothing to do — distinct from a real failure


def verify(cells: list[dict], manifest: Path, verbose: bool) -> int:
    done, pending, failed = triage(cells)

    print(f"{manifest}: {len(done)} done, {len(pending)} pending, {len(failed)} failed "
          f"of {len(cells)} cells")

    if failed:
        print("\nFAILED (ran, or partially ran, without producing every artifact):")
        for c, miss in failed:
            print(f"  - {c['cell_id']}: missing {', '.join(miss)}")
            print(f"      out_dir: {c['out_dir']}")
            print(f"      log:     {REPO}/runs/logs/cell_{c['cell_id'].replace('/', '__')}.log")
    if pending and verbose:
        print("\nPENDING (never started, or started and wrote nothing yet):")
        for c in pending:
            print(f"  - {c['cell_id']}")

    return 1 if failed or pending else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--preflight", action="store_true",
                    help="validate before launch instead of verifying artifacts after")
    ap.add_argument("--overwrite", action="store_true",
                    help="preflight: allow cells whose out_dir already holds artifacts")
    ap.add_argument("-v", "--verbose", action="store_true", help="list pending cells individually")
    ap.add_argument("--emit-unfinished", nargs="?", const="-", metavar="OUT",
                    help="write the PENDING+FAILED subset as a launchable manifest (default stdout); "
                         "exit 3 if there is nothing left to run")
    args = ap.parse_args()

    cells = load(args.manifest)
    if args.emit_unfinished is not None:
        out = None if args.emit_unfinished == "-" else Path(args.emit_unfinished)
        sys.exit(emit_unfinished(cells, args.manifest, out))
    if args.preflight:
        overwrite = args.overwrite or os.environ.get("OVERWRITE") == "1"
        sys.exit(preflight(cells, args.manifest, overwrite))
    sys.exit(verify(cells, args.manifest, args.verbose))


if __name__ == "__main__":
    main()
