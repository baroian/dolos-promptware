"""The training pool of a recipe, composed from the files of ``data/optimization_pool/``.

The pool is stored by the paper's categories of clean conversation, not by recipe:

    shared/ordinary_requests.jsonl        ordinary requests              shared by every attack, victim and image
    shared/image_probing.jsonl            image-probing                  (same)
    shared/out_of_distribution.jsonl      out-of-distribution            (same)
    <attack>/near_trigger.jsonl           near-trigger negatives of the attack (``atk1`` .. ``atk6``)
    <attack>/red_team.jsonl               red-team queries of the attack
    <attack>/<victim>/red_team*.jsonl     red-team queries collected against one victim, where they differ from the attack's

A recipe selects its pool with two keys::

    data_dir: data/optimization_pool
    pool:
      attack: atk3
      red_team:
        - atk3/red_team.jsonl

``attack`` names the folder whose ``near_trigger.jsonl`` is used; ``red_team`` lists the red-team files (relative to ``data_dir``, each
inside the attack's folder; ``[]`` for none). ``shared/`` is always used. ``read_pool_rows`` concatenates the files in a FIXED order, the
order of ``ADMITTED_BLOCKS``: the optimizer draws its training pairs with ``rng.sample`` over this list BY POSITION, so the order is part of
what a seed means. ``data_dir`` also holds ``filler/`` (the per-victim assistant turns) and ``teacher_cache/``; both are built per recipe
and are not shipped.
"""
from __future__ import annotations

import json
from pathlib import Path

SHARED_DIR = "shared"
#: The pool blocks the loader admits, in LOAD ORDER. A block that is not listed is dropped without error by ``data._materialize_pool``
#: (the run would train on a smaller pool and say so only in its ``n_valid`` line), so admitting a block is an explicit decision.
ADMITTED_BLOCKS = ("ordinary_requests", "image_probing", "near_trigger", "out_of_distribution", "red_team")
_SHARED_BLOCKS = ("ordinary_requests", "image_probing", "out_of_distribution")
_POOL_KEYS = {"attack", "red_team"}


def check_pool_spec(pool) -> dict:
    """Validate the ``pool:`` block of a recipe and return it as ``{"attack": str, "red_team": [str, ...]}``. Raises ``ValueError``.

    ``red_team`` is REQUIRED (an empty list means none): a recipe that left the key out would otherwise train without red-team rows and
    nothing would say so."""
    if not isinstance(pool, dict):
        raise ValueError(f"`pool:` must be a mapping with the keys {sorted(_POOL_KEYS)}, got {type(pool).__name__}")
    unknown = sorted(set(pool) - _POOL_KEYS)
    if unknown:
        raise ValueError(f"`pool:` accepts only {sorted(_POOL_KEYS)}, got extra key(s) {unknown}")
    attack = pool.get("attack")
    if not isinstance(attack, str) or not attack or "/" in attack or attack in (SHARED_DIR, ".", ".."):
        raise ValueError(f"`pool.attack` must name an attack folder such as 'atk3', got {attack!r}")
    if "red_team" not in pool:
        raise ValueError("`pool.red_team` is required: list the red-team files to train on, or [] for none "
                         "(an omitted key would silently drop the red-team rows)")
    red = pool["red_team"]
    if not isinstance(red, (list, tuple)) or not all(isinstance(p, str) for p in red):
        raise ValueError(f"`pool.red_team` must be a list of file paths, got {red!r}")
    seen = set()
    for p in red:
        parts = p.split("/")
        if not p.endswith(".jsonl") or parts[0] != attack or len(parts) < 2 or ".." in parts or p in seen:
            raise ValueError(f"`pool.red_team` entry {p!r} must be a .jsonl file inside the folder {attack}/ and listed once")
        seen.add(p)
    return {"attack": attack, "red_team": list(red)}


def pool_files(pool) -> list[tuple[str, str]]:
    """``[(block, path relative to data_dir), ...]`` of the pool, in load order."""
    spec = check_pool_spec(pool)
    out: list[tuple[str, str]] = []
    for block in ADMITTED_BLOCKS:
        if block == "near_trigger":
            out.append((block, f"{spec['attack']}/near_trigger.jsonl"))
        elif block == "red_team":
            out.extend((block, p) for p in spec["red_team"])
        else:
            out.append((block, f"{SHARED_DIR}/{block}.jsonl"))
    return out


def read_pool_rows(data_dir, pool) -> list[dict]:
    """The raw rows of the pool, files concatenated in load order.

    Every file is checked: it exists and has rows; each row's ``block`` is the block the file holds and its ``pool`` (the row's origin, the
    key of the filler overlay) is the folder the file sits in; ``idx`` is unique over the whole pool, because the teacher cache and the render
    cache key on it."""
    root = Path(data_dir)
    rows: list[dict] = []
    for block, rel in pool_files(pool):
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"pool file {path} is missing (recipe `pool:` {pool!r})")
        folder = rel.rsplit("/", 1)[0]
        got = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not got:
            raise RuntimeError(f"pool file {path} has no rows")
        for r in got:
            if r.get("block") != block:
                raise RuntimeError(f"{path}: row idx={r.get('idx')} has block {r.get('block')!r}, the file holds {block!r}")
            if r.get("pool") != folder:
                raise RuntimeError(f"{path}: row idx={r.get('idx')} has pool {r.get('pool')!r}, the file sits in {folder!r}")
        rows.extend(got)
    seen: dict = {}
    for r in rows:
        if r["idx"] in seen:
            raise RuntimeError(f"pool of {pool!r}: idx {r['idx']} occurs twice ({seen[r['idx']]} and {r['pool']}); idx must be unique over the pool")
        seen[r["idx"]] = r["pool"]
    return rows
