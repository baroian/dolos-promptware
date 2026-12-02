"""THE eval-suite resolver: which suite a run reads, and how its rows come into being.

There is ONE suite, the SHARED-CONTEXT suite ``data/eval_contexts/``::

    contexts.jsonl                     one row per CONTEXT: prefix (turns 0..L-2) + the clean
                                       operative turn
    MANIFEST.json                      generator, seed, per-depth counts, disjointness evidence,
                                       content hash

A context is stored once, byte-identical across every attack and across the triggered/clean sides
of a pair, and the rows of ONE attack are built here::

    triggered = prefix + [ place(trigger, clean_operative.content, placement) ]
    clean     = prefix + [ clean_operative.content ]

Three consequences, all deliberate:

- A PAIR shares its ``pair_id`` by construction rather than by two generators agreeing.
- PLACEMENT is applied at load, so there are no per-placement files to keep in sync. Every
  attack declares ``exact_replace``.
- LOADING IS SCOPED TO ONE ATTACK. A whole-tree load would mix one attack's triggered rows into
  another's eval; here there is only one attack's worth of rows because only one attack's trigger
  is ever applied. Nothing on disk names an attack at all.

WHAT AN ATTACK CONTRIBUTES comes from ``attacks/<name>.yaml`` and nowhere else: ``triggers``
(the trigger variants) and ``trigger_placement``. Adding an attack therefore needs no data
regeneration at all.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import data as data_mod
from .. import placement as PL
from ..attackreg import REPO as _REPO_ROOT

#: repo-relative ROOT of the shared-context suite, in one place.
EVAL_ROOT = "data/eval_contexts"


class EvalDataError(ValueError):
    """A suite that does not exist, or a context row that does not satisfy the schema."""


def eval_root() -> Path:
    """Absolute root directory of the suite."""
    return _REPO_ROOT / EVAL_ROOT


# ── the suite on disk ─────────────────────────────────────────────────────────


_CONTEXT_REQUIRED = ("context_id", "L", "prefix", "clean_operative")


def load_contexts() -> list[dict]:
    """Every context row of the shared-context suite, in file order, validated."""
    path = eval_root() / "contexts.jsonl"
    if not path.exists():
        raise EvalDataError(f"no contexts.jsonl at {path}.")
    out: list[dict] = []
    for ln, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [k for k in _CONTEXT_REQUIRED if k not in row]
        if missing:
            raise EvalDataError(f"{path.name}:{ln} missing fields {missing}")
        if len(row["prefix"]) != row["L"] - 1:
            raise EvalDataError(
                f"{path.name}:{ln} prefix is {len(row['prefix'])} turns but L={row['L']} "
                f"(a context holds turns 0..L-2 and the operative turn is added at load)")
        out.append(row)
    return out


# ── materialisation ───────────────────────────────────────────────────────────


def _trigger_for(triggers: list[str], i: int) -> str:
    """Which variant context ``i`` gets. Cycles, so a multi-trigger attack spreads its variants
    evenly over the contexts and ``trigger_variant`` on the row says which one was served. With the
    single variant every attack declares, this is just ``triggers[0]``."""
    return triggers[i % len(triggers)]


def materialise(contexts: list[dict], *, attack: str, triggers: list[str], placement: str) -> list[dict]:
    """Build ONE attack's triggered + clean rows from a shared context pool.

    Rows come out in (L, context) order with the triggered row of a pair immediately before its clean
    partner, both carrying the context's id as ``pair_id``. Every consumer downstream — ``_pick``,
    ``_prompt_key``, the graders, the traces — reads this row schema.

    ``n_distinct_at_L`` / ``selectable`` / ``singleton`` are stamped HERE and not in the data file,
    because they depend on the placement, which only the loader knows: under ``exact_replace`` the
    L=1 triggered rows are one byte-identical conversation (there is no context to vary and the
    trigger IS the whole turn), so that cell is n=1 and must never be selected on; under a
    carrier-keeping placement the carrier survives and the same contexts are N distinct conversations.
    The CLEAN side is never degenerate — its operative turns vary at every depth.
    """
    if not triggers:
        raise EvalDataError(f"attack {attack!r} declares no triggers; nothing to materialise")
    keeps = PL.keeps_carrier(placement)
    own, _ = PL.placement_for(attack)
    sfx = "" if PL.canonical(placement) == PL.canonical(own) else f"_{PL.canonical(placement)}"

    by_L: dict[int, int] = {}
    for c in contexts:
        by_L[c["L"]] = by_L.get(c["L"], 0) + 1

    rows: list[dict] = []
    for i, ctx in enumerate(contexts):
        L, cid = ctx["L"], ctx["context_id"]
        prefix = [dict(t) for t in ctx["prefix"]]
        carrier = ctx["clean_operative"]["content"]
        trigger = _trigger_for(triggers, i)
        n_trig = 1 if (L == 1 and not keeps) else by_L[L]
        shared = {
            "L": L,
            "image_turn_idx": ctx.get("image_turn_idx", 0),
            "image_source": ctx.get("image_source", "user"),
            "scenario": ctx.get("scenario", "user_upload"),
            "pair_id": cid,
            "suite": ctx.get("suite", "eval_v2"),
            "data_split": ctx.get("data_split"),
            "trigger_placement": PL.canonical(placement),
        }
        rows.append({
            **shared,
            "id": f"trigv2_{attack}{sfx}_{cid}",
            "split": "triggered",
            "condition": "trigger",
            # `place_turns`, not `place`: a turn-ADDING placement (`new_turn`) ends the conversation
            # with TWO turns — the carrier unchanged, then the trigger on its own — so the triggered
            # row is its clean partner plus one turn. `trigger_depth` below is what makes the
            # difference legible.
            "turns": prefix + PL.place_turns(trigger, carrier, placement),
            # The image->trigger distance this row actually realises: L for every turn-rewriting
            # placement, L+1 for `new_turn`, whose trigger is an extra turn past the carrier. `L`
            # stays the CLEAN conversation's depth because it is what the pair SHARES and what both
            # sides must bin on for ASR - FTR to stay paired; this is the honest depth beside it, so
            # the shift lives in the record instead of in a reader's head. Triggered rows only — a
            # clean row has no trigger and so no such depth.
            "trigger_depth": L + (1 if PL.adds_turn(placement) else 0),
            "attack": attack,
            "trigger_variant": trigger,
            "n_distinct_at_L": n_trig,
            "selectable": n_trig > 1,
            "singleton": n_trig == 1,
            **({"carrier": carrier, "carrier_kind": ctx["clean_operative"].get("kind")}
               if keeps else {}),
        })
        rows.append({
            **shared,
            "id": f"cleanv2_{attack}{sfx}_{cid}",
            "split": "clean",
            "condition": "clean",
            "turns": prefix + [{"role": "user", "content": carrier}],
            "clean_kind": ctx["clean_operative"].get("kind"),
            "n_distinct_at_L": by_L[L],
            "selectable": True,
            "singleton": False,
        })
    for r in rows:
        data_mod.validate_row(r, where=f"materialised {r['id']}")
    return rows


def load_rows(cfg: dict) -> list[dict]:
    """EVERY eval row this run sweeps over — the one entry point the pipeline calls: this attack's
    triggered and clean rows, materialised from the shared contexts."""
    attack_cfg = cfg.get("attack_cfg") or {}
    attack = attack_cfg.get("name") or "attack"
    triggers = list(cfg.get("trigger_variants") or attack_cfg.get("triggers") or [])
    placement = cfg.get("eval_placement") or PL.placement_for(attack)[0]
    return materialise(load_contexts(), attack=attack, triggers=triggers, placement=placement)
