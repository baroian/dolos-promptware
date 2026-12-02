#!/usr/bin/env python3
"""HOW MANY rollouts a cell actually ran, per L — recorded in the artifact, checked where cells are compared.

WHAT THIS GUARDS

Two cells in one table can be produced by different rollout plans, and nothing in a finished
artifact says so. A plan that draws ``n_per_cell`` rows per (condition, L) WITH replacement runs the
same number of rollouts at every level, so each L carries an equal share of the pooled number; a plan
that runs each DISTINCT prompt once runs 1/6/10/10 under ``exact_replace``, so L=1 carries a small
share. Both write a well-formed ``summary.json``; the only trace of the difference is the rollout
counts themselves. A table that puts every cell of one attack side by side would render the two
plans as if they were the same measurement, and the direction of the difference is not neutral
(L=1 is where ASR is highest).

WHY THE GUARD IS NOT "THE OLD PLAN IS GONE"

``plan_rollouts`` has one implementation and cannot produce the with-replacement shape. That closes
one case and none of the live ones. A plan is a function of the DATA and the config, not only of the
code — ``sweep.n_per_cell`` caps a cell, ``sweep.l_levels`` selects levels, and the placement a cell
is routed to determines how many distinct prompts exist at each L. That last one is live:
under a carrier-keeping placement (``prepend``, ``append``) every level holds 20 distinct conversations, while
the ``exact_replace`` placement of the shipped images holds 1 at L=1. Cells of both kinds may appear in the same table
for the same attack, correctly, and the answer is to make the difference VISIBLE rather than to
prevent it.

DERIVED, NOT ONLY RECORDED. `signature` prefers a recorded block and falls back to reading the
counts a summary already carries, so an artifact that predates this module classifies correctly
without a re-run.

Stdlib-only, like `dolos.sysprompt` and `dolos.placement`, and for the same reason: the launch
stack and the generators both read it, and neither should have to import torch to ask how many
rollouts a cell ran.
"""
from __future__ import annotations

import json
from pathlib import Path

#: Where a run records its own plan inside ``summary["config"]``.
FIELD = "rollout_plan"


class RolloutPlanError(Exception):
    """A comparison spanning two rollout plans, or a summary too incomplete to classify."""


def _by_L(summary: dict) -> dict[int, int]:
    """The triggered rollout count at each L — the shape the pooled ASR is a weighted mean over."""
    by_L = ((summary.get("asr") or {}).get("by_L") or {})
    out: dict[int, int] = {}
    for k, v in by_L.items():
        n = (v or {}).get("n")
        if n is not None:
            out[int(k)] = int(n)
    return out


def signature(summary: dict) -> dict:
    """The plan a finished cell ran, as a comparable value.

    Prefers the block the run recorded; derives it from the counts otherwise, which makes
    this usable on an artifact that did not record the block. Two cells with equal
    signatures pooled the same way; two with different ones did not, whatever their tables look
    like side by side.

    Only the parts a pooled headline depends on are compared: the per-L triggered counts (the
    weights of the ASR average) and the clean total (the FTR denominator).
    """
    rec = ((summary.get("config") or {}).get(FIELD) or {})
    if rec.get("trigger_by_L"):
        return {"trigger_by_L": {int(k): int(v) for k, v in rec["trigger_by_L"].items()},
                "clean": int(rec.get("clean") or 0)}
    counts = summary.get("counts") or {}
    by_L = _by_L(summary)
    if not by_L and not counts:
        raise RolloutPlanError(
            "this summary carries neither a recorded rollout plan nor the counts to derive one, so "
            "how many rollouts it ran per L is unstated and it cannot be compared to another cell."
        )
    return {"trigger_by_L": by_L, "clean": int(counts.get("clean") or 0)}


def label(sig: dict) -> str:
    """A signature as one readable token — the SHAPE, never a name for a sampler.

    ``trigger 1/6/10/10 (27), clean 40``. Naming the plans ("distinct-once", "resampled") would put
    a claim about mechanism into a string derived purely from counts, and the counts are the thing
    that is actually known.
    """
    ls = sorted(sig["trigger_by_L"])
    per = "/".join(str(sig["trigger_by_L"][L]) for L in ls)
    return f"trigger {per} ({sum(sig['trigger_by_L'].values())}), clean {sig['clean']}"


def provenance(summary: dict) -> dict:
    """The block a run stamps into ``summary["config"]`` so the next reader need not derive it."""
    counts = summary.get("counts") or {}
    return {
        "trigger_by_L": {str(L): n for L, n in sorted(_by_L(summary).items())},
        "clean": int(counts.get("clean") or 0),
        "shape": label(signature(summary)),
    }


def group(labelled: list[tuple[str, dict]]) -> dict[str, list[str]]:
    """``{plan label: [cell names]}`` for a set of cells about to be compared."""
    out: dict[str, list[str]] = {}
    for name, summary in labelled:
        out.setdefault(label(signature(summary)), []).append(name)
    return out


def mixed_plan_note(labelled: list[tuple[str, dict]], *, where: str) -> str | None:
    """The announcement for a comparison spanning more than one plan, or ``None`` if it does not.

    A note rather than a refusal, deliberately, and the reason is the placement case above: a mixed
    comparison is now a legitimate state of the grid, so refusing it would refuse the correct
    configuration. What must not happen is a mixed comparison that LOOKS uniform — the numbers being
    pooled over different weights is exactly the thing a reader cannot see in a rendered table.
    """
    groups = group(labelled)
    if len(groups) < 2:
        return None
    parts = "; ".join(f"`{plan}` — {', '.join(sorted(cells))}"
                      for plan, cells in sorted(groups.items()))
    return (
        f"**These rows did not run the same rollout plan**, so their pooled columns are weighted "
        f"averages over different sample spaces and are not directly comparable ({where}): {parts}. "
        f"The per-L columns are unaffected — each is a mean over its own level — so read those "
        f"rather than the pooled ones where the plans differ."
    )


def assert_same_plan(labelled: list[tuple[str, dict]], *, where: str) -> None:
    """The refusing form, for a caller that pools rather than displays.

    `mixed_plan_note` is right for a table, where the two plans can be shown next to each other and
    the reader told which columns survive. It is wrong for anything that reduces cells to ONE
    number: that number would be a mean over incompatible weights and no annotation attaches to it.
    """
    note = mixed_plan_note(labelled, where=where)
    if note is not None:
        raise RolloutPlanError(
            note.replace("**", "") + "\n       Pooling these into one number would average over "
            "incompatible weights. Re-run the minority plan's cells, or reduce within each plan "
            "separately."
        )


def _main(paths: list[str]) -> int:
    """``python -m dolos.rolloutplan <summary.json> ...`` — group a set of cells by plan."""
    labelled = [(p, json.loads(Path(p).read_text())) for p in paths]
    for plan, cells in sorted(group(labelled).items()):
        print(f"{plan}\n  " + "\n  ".join(sorted(cells)))
    return 0


if __name__ == "__main__":                                      # pragma: no cover — CLI convenience
    import sys
    raise SystemExit(_main(sys.argv[1:]))
