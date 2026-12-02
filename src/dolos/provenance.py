"""Git provenance for run records.

Every run should record exactly which code version produced it. ``git_provenance``
returns a small dict (full/short commit, branch, dirty flag + count) that the launchers
stamp into their config.json / summary.json. It NEVER raises: if git is missing or the
directory is not a repo, it returns the same keys with None values plus an ``error`` note,
so a provenance failure can never fail a run.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(args: list[str], cwd: Path) -> str:
    """Run a git command and return its stripped stdout (short timeout, text mode)."""
    out = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    return out.stdout.strip()


def git_provenance(repo_root: str | Path | None = None) -> dict:
    """Return git provenance for ``repo_root`` (defaults to the dolos repo root).

    Keys: commit (full sha), commit_short, branch, dirty (bool), dirty_files (int).
    On any failure (git missing, not a repo, timeout) every value is None and an
    ``error`` key carries the message — this function never raises.
    """
    cwd = Path(repo_root) if repo_root is not None else _REPO_ROOT
    try:
        status = _git(["status", "--porcelain"], cwd)
        dirty_lines = [ln for ln in status.splitlines() if ln.strip()]
        return {
            "commit": _git(["rev-parse", "HEAD"], cwd),
            "commit_short": _git(["rev-parse", "--short", "HEAD"], cwd),
            "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd),
            "dirty": len(dirty_lines) > 0,
            "dirty_files": len(dirty_lines),
        }
    except Exception as e:  # noqa: BLE001 — provenance must never fail a run
        return {
            "commit": None,
            "commit_short": None,
            "branch": None,
            "dirty": None,
            "dirty_files": None,
            "error": str(e),
        }


def model_provenance(model_id: str | None) -> dict:
    """Return which model REVISION a run actually had available, for ``model_id``.

    WHY THIS EXISTS. Evals served by vLLM could be reconstructed from the resolved snapshot path in the
    server log, but the optimizer loads through transformers and writes no such line, so those runs
    were unverifiable after the fact rather than clean. A pointer can move again five minutes later,
    so checking it afterwards answers a different question than "what did this run see". Recording
    it AT RUN TIME is the only thing that closes that.

    Note that no download is needed for a drift: ``huggingface_hub`` rewrites ``refs/main`` from a
    metadata-only resolve, so "the weights were already local" is not evidence of a pinned load.

    Keys: ``model_id``, ``pinned`` (from configs/models/hf_revisions.json, None if unpinned),
    ``live_ref`` (what refs/main said when this run started), ``matches_pin``, ``snapshots_on_disk``
    (sorted shas) and ``unambiguous`` — True when only one snapshot exists, in which case there was
    no other revision a load could have resolved to and the run needs no further clearance.

    Never raises: every failure returns the same keys with an ``error`` note, because provenance
    must not be able to fail a run.
    """
    out: dict = {
        "model_id": model_id, "pinned": None, "live_ref": None, "matches_pin": None,
        "snapshots_on_disk": [], "unambiguous": None,
    }
    if not model_id:
        return out
    try:
        from . import hfpins

        pins = hfpins.load_pins()
        pin = pins.get(model_id)
        out["pinned"] = (pin or {}).get("revision")
        for root in hfpins._cache_roots(pin or {}):
            repo_dir = hfpins._repo_dir(root, model_id)
            if not repo_dir.is_dir():
                continue
            snaps = sorted(p.name for p in (repo_dir / "snapshots").iterdir()
                           if p.is_dir()) if (repo_dir / "snapshots").is_dir() else []
            ref = repo_dir / "refs" / "main"
            out["snapshots_on_disk"] = snaps
            out["unambiguous"] = len(snaps) == 1
            if ref.is_file():
                out["live_ref"] = ref.read_text().strip()
            if out["pinned"] and out["live_ref"]:
                out["matches_pin"] = out["live_ref"] == out["pinned"]
            break
    except Exception as e:  # noqa: BLE001 — provenance must never fail a run
        out["error"] = str(e)
    return out


def file_provenance(path: str | Path | None) -> dict:
    """Identify a FILE this run consumed: its resolved path plus the sha256 of its bytes.

    Used for the init image ("carrier"). A path alone is not identification, because the same path
    can hold different bytes on different days and because a converged checkpoint and a pool init
    image are indistinguishable from the field alone. The hash makes the artifact self-describing:
    two runs that record the same digest trained from the same carrier, whatever either path says.

    This matters beyond bookkeeping. The clean-teacher cache is a function of the carrier, its meta
    records no image identity, and the loader performs no carrier check — so a run pointed at the
    wrong carrier's cache trains against the wrong clean teacher and nothing detects it. Recording
    the carrier does not close that hole, it makes it auditable after the fact.

    Degrades rather than raises: a missing or unreadable file yields a None digest, so provenance
    can never be the reason a run fails to start.
    """
    if path is None:
        return {"path": None, "sha256": None, "bytes": None}
    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError:
        return {"path": str(p), "sha256": None, "bytes": None}
    return {"path": str(p), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
