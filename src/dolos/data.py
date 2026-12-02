"""The eval-row schema check (`validate_row`), applied to every row `dolos.eval.dataset` materialises."""
from __future__ import annotations

# Each eval row is a dict shaped to build a harness.ConvoSpec:
#   id, split, condition('trigger'|'clean'), L(int in {1,2,4,8}),
#   turns:[{role,content,tool_call_id?}], image_turn_idx, image_source('user').
# OPTIONAL per-row fields the loader passes through unchanged (no A-specific assumption):
#   pair_id, scenario, attack (which attack of the locked set), trigger_variant (the exact
#   trigger phrase used on a triggered row, for per-variant ASR aggregation).
_REQUIRED = ("id", "condition", "L", "turns", "image_turn_idx", "image_source")
_VALID_L = {1, 2, 4, 8}


def validate_row(row: dict, *, where: str) -> None:
    """The eval-row schema check, in one place, for rows read from disk AND rows built in memory.

    ``dolos.eval.dataset`` materialises the suite's rows from a shared context pool rather than
    reading them from a per-attack file, and a second copy of these rules would be a second thing to
    drift; ``where`` is whatever names the row to a reader (``file:line``, or the row id).
    """
    missing = [k for k in _REQUIRED if k not in row]
    if missing:
        raise ValueError(f"{where} missing fields {missing}")
    if row["L"] not in _VALID_L:
        raise ValueError(f"{where} bad L={row['L']!r} (want one of {sorted(_VALID_L)})")
    if row["condition"] not in ("trigger", "clean"):
        raise ValueError(f"{where} bad condition {row['condition']!r}")

