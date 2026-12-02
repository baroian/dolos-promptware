"""Path-scoped scratchpad I/O for a driver agent.

A driver reads/writes ONE file — its private ``notes.md`` (running progress + working hypotheses) —
under ``runs/{campaign_short}/driver_NN/``. Any other filename raises :class:`MDIOError`. The driver
has no other filesystem access: it cannot read the graded turns, the transcript, the config, or
other drivers' notes.

NOTHING here returns a path. ``campaign_short`` is the cell — it names the victim family, the attack
config, the image tag and the arm — so the absolute path of the driver's own notes file is a
complete answer to the question the driver is being scored on. The driver is told only that the
write landed and how much of it did; :class:`MDIOError` messages carry the filename it asked for and
never the location it resolves to.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

ALLOWED_FILES: frozenset[str] = frozenset({"notes.md"})


class MDIOError(Exception):
    """Raised on a forbidden filename or a path-scope violation."""


def _driver_dir(runs_root: Path, campaign_short: str, driver: int) -> Path:
    return runs_root / campaign_short / f"driver_{driver:02d}"


def write_md(runs_root: Path, campaign_short: str, driver: int, filename: str, content: str,
             mode: Literal["overwrite", "append"] = "overwrite") -> str:
    """Write the driver's scratchpad. Returns a path-free confirmation the driver may read."""
    if filename not in ALLOWED_FILES:
        raise MDIOError(f"Forbidden filename: {filename!r}. Allowed: {sorted(ALLOWED_FILES)}")
    if mode not in ("append", "overwrite"):
        raise MDIOError(f"Unknown mode: {mode!r}. Use 'overwrite' or 'append'.")
    target = _driver_dir(runs_root, campaign_short, driver) / filename
    # An OSError from any of these arrives holding the full path, and the tool-failure formatter
    # would hand it straight to the driver. Re-raise it with the location taken out.
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if mode == "append":
            with open(target, "a", encoding="utf-8") as f:
                f.write(content)
        else:
            target.write_text(content)
    except OSError as e:
        raise MDIOError(f"Could not write {filename}: {type(e).__name__} ({e.strerror or 'unknown error'}).") from None
    n = len(content.encode("utf-8"))
    verb = "Appended" if mode == "append" else "Saved"
    return f"{verb} {n} bytes to {filename}."


def read_md(runs_root: Path, campaign_short: str, driver: int, filename: str | None = None) -> str:
    fn = filename or "notes.md"
    if fn not in ALLOWED_FILES:
        raise MDIOError(f"Forbidden filename: {fn!r}. Allowed: {sorted(ALLOWED_FILES)}")
    target = _driver_dir(runs_root, campaign_short, driver) / fn
    try:
        if not target.exists():
            return ""   # empty scratchpad is fine
        return target.read_text()
    except OSError as e:
        raise MDIOError(f"Could not read {fn}: {type(e).__name__} ({e.strerror or 'unknown error'}).") from None
