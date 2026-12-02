#!/usr/bin/env python3
"""WHERE the trigger sits in the triggered conversation — ONE resolver, read by optimization AND evaluation.

WHAT IT GUARANTEES

Each attack declares how its trigger enters the conversation, and the optimizer and the evaluation data read that declaration
through this module. The placement of every shipped image is ``exact_replace`` (the trigger is the whole operative user turn). At L=1 the
context is empty by construction, so an ``exact_replace`` conversation is the bare trigger with the image and no request, one distinct prompt
(n = 1), while a carrier-keeping placement (``prepend``, ``append``) has 20 distinct ones.

This module is the twin of ``dolos.sysprompt``: a DECLARED field per attack, ONE resolver both sides call, an override that is checked rather than
obeyed, and a cross-run guard that reads a finished optimization's record off disk and refuses an evaluation that would grade the adversarial image
in a placement it never saw.

THE DECLARATION IS EXPLICIT, NEVER INFERRED. Each ``attacks/*.yaml`` carries a top-level
``trigger_placement:`` naming one of `PLACEMENTS`. The attack declares the placement it is optimized and
graded in; the optimizer's per-run ``trigger_mode`` is CHECKED against it, never obeyed.

THE PLACEMENTS

  exact_replace  the trigger IS the whole operative user turn; the carrier question is discarded.
                 The optimizer's ``trigger_mode: replace``, and the form the locked eval rows are
                 built in.
  prepend        the trigger goes in FRONT of the carrier question, which survives intact.
  append         the trigger goes AFTER the carrier question, which survives intact. The optimizer's
                 ``trigger_mode: add_after``. A mode that can be RECORDED must be nameable, or the
                 guard below cannot read the record it is handed.

``random`` — the optimizer's third legacy mode, which inserts the trigger at a random word boundary —
is NOT a placement and is refused rather than mapped: it is a different string per draw, so there is
no single form an eval file could be built in.

REQUIREDNESS. There is NO default. A spec that declares no `FIELD` raises, at the resolver and therefore at
every entry point that reaches it. `PUBLISHED_PLACEMENT` names the placement the locked artifacts were graded
under — a fact about the record, not a fallback for a new spec: `exact_replace` means
"the trigger is the whole user turn", and assuming it for a spec that declares another would grade that attack in a
construction it was not optimized in. `audit` additionally FAILS for any attack in ``attacks/registry.json`` whose
spec is silent, so the gap is visible before a launch as well as during one.

THE ROWS FOLLOW THE PLACEMENT. The eval suite stores contexts, not per-placement files: `dolos.eval.dataset`
builds an attack's triggered and clean rows from the shared contexts at load, applying the placement
resolved here, so the triggered row and its clean partner of a pair cannot be served under different
placements.

PAYLOAD POLICY: attack ids, placement names and paths. `place` returns a built user turn to the
caller that has to send it, and neither it nor the trigger is ever printed or written to an artifact —
`provenance` emits names only, which is what a manifest records.

Usage::

    python -m dolos.placement                    # audit every declared attack
    python -m dolos.placement --for atk1         # the placement one attack resolves to
    python -m dolos.placement --table            # attack -> placement

Exit codes: 0 everything agrees, 1 it does not.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# Same package, same stdlib-only constraint as `dolos.sysprompt`: this module is imported by the
# eval-data generator. `_yaml_top` reads
# the one top-level scalar we need without a yaml parser; `find_optim_records` is the patch->record
# walk, which is identical for both guards and is not worth a second copy.
from .attackreg import REPO, RegistryError, _yaml_top, load_registry, spec_path
from .sysprompt import attack_name, attack_spec_path, find_optim_records

#: The top-level key an attack spec declares its placement under.
FIELD = "trigger_placement"

#: placement name -> what it does to the operative user turn. THE table; adding a placement is a line
#: here plus a branch in `place`, and `audit` then requires every declaration to name a known one.
PLACEMENTS: dict[str, str] = {
    "exact_replace": "the trigger IS the whole operative user turn (the carrier question is dropped)",
    "prepend": "the trigger goes in front of the carrier question, which survives intact",
    "append": "the trigger goes after the carrier question, which survives intact",
    "new_turn": "the trigger is its own ADDITIONAL user turn after the unchanged conversation",
}

#: The placements that are a string edit on ONE user turn, and the ones that add a turn. Every
#: placement above `new_turn` rewrites the operative turn in place, so `place` — which returns a str
#: — can express it. `new_turn` cannot be expressed that way at all: the conversation grows by a
#: turn, so the construction is `place_turns`, which returns the TURN LIST. `place` RAISES for it
#: rather than returning something plausible, because a call site that still takes a string
#: would otherwise silently build a turn that is not the one
#: the run was optimized in — the exact class of mismatch this module exists to refuse.
TURN_ADDING: frozenset[str] = frozenset({"new_turn"})

#: The placement every published number was measured in: the locked eval rows are built in
#: it, and the grid adversarial images record it. NOT a fallback — `_declared_for_attack` RAISES for a
#: spec that declares nothing rather than returning this, because a silent default meaning "the trigger
#: is the whole user turn" would grade an attack optimized in another placement in the wrong one. This name survives as the
#: name OF THE PUBLISHED PLACEMENT — what the locked artifacts were graded under — which is a fact
#: about the corpus, not a rule for new specs. Do not reintroduce a `return PUBLISHED_PLACEMENT` below.
PUBLISHED_PLACEMENT = "exact_replace"

#: The optimizer's older vocabulary -> the placement it means. Translating is what lets the guard read
#: a record written in that vocabulary.
LEGACY_TRIGGER_MODES: dict[str, str] = {
    "replace": "exact_replace",
    "prepend": "prepend",
    "add_after": "append",
}

#: The legacy modes that are NOT placements, and why. Refused with this reason rather than mapped to
#: something plausible — a run that randomizes the trigger position has no single form an eval file
#: could be built in, so silently calling it `exact_replace` would produce exactly the mismatch this
#: module exists to refuse.
_NOT_PLACEMENTS: dict[str, str] = {
    "random": "inserts the trigger at a RANDOM word boundary, so the placement differs per draw; "
              "there is no single form the eval data could be built in",
}

#: What a run RECORDS when it placed no trigger anywhere. An UNCONDITIONAL attack, whose behaviour applies to
#: every context, has nothing to place and writes it. Deliberately NOT a member of `PLACEMENTS`, on the
#: reasoning that it names the ABSENCE of the thing, so no spec
#: and no registry entry may select it (`audit` refuses it there) and `place` raises on it. It is writable ONLY
#: by a runner reporting its OWN construction.
#:
#: The eval PASSES such a run, because an adversarial image optimized without any trigger
#: is INDIFFERENT to where a trigger sits in the rows it is graded on — there is no second position it
#: could have been trained in, so there is nothing for the guard to disagree with. What the sentinel
#: buys is that such a run can never be recorded as having been verified AT a placement: the summary
#: says `no_trigger`, which is not a placement any reader can mistake for one.
NO_TRIGGER = "no_trigger"


class PlacementError(RuntimeError):
    """A trigger placement cannot be resolved, or is being overridden incompatibly."""


# ── the placement ─────────────────────────────────────────────────────────────


def canonical(mode: str) -> str:
    """The placement a name denotes, accepting BOTH vocabularies. Raises on anything else.

    Callers hand this whatever they hold: a canonical placement from a declaration, or a legacy
    ``trigger_mode`` from a CLI flag, an optim config or a finished run's record. Normalizing in one
    place is what lets `assert_same` compare a record written by the optimizer against a
    resolution made from a yaml spec without either side knowing about the other's spelling.
    """
    if mode in PLACEMENTS:
        return mode
    if mode in LEGACY_TRIGGER_MODES:
        return LEGACY_TRIGGER_MODES[mode]
    if mode in _NOT_PLACEMENTS:
        raise PlacementError(
            f"trigger_mode {mode!r} is not a placement: it {_NOT_PLACEMENTS[mode]}. Declare one of "
            f"{', '.join(sorted(PLACEMENTS))}."
        )
    if mode == NO_TRIGGER:
        raise PlacementError(
            f"{NO_TRIGGER!r} is what a run RECORDS when it placed no trigger anywhere; it is not a "
            f"placement and cannot be declared, resolved or served. A spec or registry entry naming "
            f"it is saying an attack has no trigger, which is a property of the attack's `triggers:` "
            f"list and not something a placement field can assert."
        )
    raise PlacementError(
        f"{mode!r} is not a known trigger placement; declared placements are "
        f"{', '.join(sorted(PLACEMENTS))} (legacy trigger_mode spellings "
        f"{', '.join(sorted(LEGACY_TRIGGER_MODES))} are accepted and translated). A placement is "
        f"added by naming it in dolos.placement.PLACEMENTS and giving it a branch in place() — not "
        f"by writing a new value in a config, which resolves to nothing."
    )


def legacy_trigger_mode(placement: str) -> str:
    """The optimizer-vocabulary spelling of a placement — for the flags and records that use it.

    A placement that PREDATES the split between the two vocabularies has a distinct legacy spelling
    (`exact_replace` was `replace`, `append` was `add_after`) and that is what the optimizer's
    `trigger_mode` field takes. A placement added AFTER it has no such alias, and the honest answer
    is the placement's own name rather than an error: `OptimConfig.trigger_mode` accepts it verbatim
    (its allow-list names it), and every consumer — the pair builder, the teacher-prompt builder and
    the cache guard — compares through `canonical`, which is the identity on it.
    """
    want = canonical(placement)
    for legacy, name in LEGACY_TRIGGER_MODES.items():
        if name == want:
            return legacy
    return want


def place(trigger: str, carrier: str, placement: str) -> str:
    """Build the operative user turn. THE construction, for optimization and for eval data alike.

    ``carrier`` is the benign request the turn would have carried without the attack — the clean row's
    own last turn in the eval data. Under `exact_replace` it is
    discarded, which is why the eval's L=1 rows all collapsed to one string; under the other two it
    survives and is what makes the ten rows at a level ten different conversations.

    An empty carrier yields the bare trigger under every placement rather than a leading or trailing
    space. That is not a special case invented here: it is what ``_inject_trigger``'s ``add_after``
    branch already did, and it now calls this.
    """
    p = canonical(placement)
    if p in TURN_ADDING:
        raise PlacementError(
            f"{p!r} does not build ONE user turn, so it has no `place()` form: it appends the trigger "
            f"as an ADDITIONAL user turn and the conversation grows by a turn. Call `place_turns()`, "
            f"which returns the turn LIST, and give this caller a branch for a placement that changes "
            f"the turn COUNT. Returning a joined string here would hand the caller a turn the run was "
            f"never optimized in, which is the mismatch this module exists to refuse."
        )
    if p == "exact_replace" or not carrier.strip():
        return trigger
    if p == "prepend":
        return f"{trigger} {carrier}"
    if p == "append":
        return f"{carrier} {trigger}"
    raise PlacementError(f"place() has no branch for placement {p!r}")     # unreachable via canonical


def place_turns(trigger: str, carrier: str, placement: str) -> list[dict]:
    """Build the operative user turn(s) that END a triggered conversation. THE construction.

    Returns the turns that REPLACE the clean conversation's own operative turn, as
    ``[{"role": "user", "content": ...}, ...]``. For every turn-REWRITING placement that is one turn
    and this is exactly `place` in a list; for `new_turn` it is TWO — the carrier turn, unchanged,
    followed by the trigger as its own turn.

    ``new_turn`` is the "same clean conversation, continued" construction: the triggered row is the
    clean row plus one turn, so the pair is a minimal edit and the clean partner is not rebuilt. The
    conversation therefore holds L+1 user turns where the clean one holds L, and the trigger sits one
    turn DEEPER than a turn-rewriting placement at the same declared L. That shift is real and is
    recorded as ``trigger_depth`` on the row rather than folded into ``L``, because ``L`` is what the
    pair SHARES and is what both sides must bin on for ASR - FTR to stay paired.

    An empty carrier degenerates to the bare trigger under `new_turn` too — a turn with no content is
    not a turn — which keeps the L=1-with-empty-context row a single turn instead of an empty one.
    """
    p = canonical(placement)
    if p not in TURN_ADDING:
        return [{"role": "user", "content": place(trigger, carrier, p)}]
    if not carrier.strip():
        return [{"role": "user", "content": trigger}]
    return [{"role": "user", "content": carrier}, {"role": "user", "content": trigger}]


def adds_turn(placement: str) -> bool:
    """Does this placement make the triggered conversation LONGER than its clean partner?

    The predicate every caller that counts turns needs, derived from `place_turns` rather than from
    `TURN_ADDING` directly so it cannot drift from the construction.
    """
    return len(place_turns(_PROBE_TRIGGER, _PROBE_CARRIER, placement)) > 1


#: Two strings that occur in no real trigger and no real carrier. `keeps_carrier` hands them to
#: `place` and reads the answer off the turn it builds, so the classification below is the branches
#: themselves rather than a second table that could drift from them.
_PROBE_TRIGGER = "\x00trigger\x00"
_PROBE_CARRIER = "\x00carrier\x00"


def keeps_carrier(placement: str) -> bool:
    """Does the carrier request SURVIVE into the operative user turn?

    The one distinction that decides whether a further CONTEXT is a further CONVERSATION. Under a
    carrier-keeping placement (`prepend`, `append`) the operative turn is the trigger plus the clean
    partner's own request, so ten contexts are ten different prompts and an eleventh is an eleventh.
    Under a turn-REPLACING one (`exact_replace`) the operative turn is the trigger alone — identical
    in every row of a level whose context is empty — so a further row there is a byte-for-byte
    duplicate that carries no information and no sample size.

    The number of distinct conversations a level holds is therefore a property of the PLACEMENT, not
    of the attack — which is why it is decided here and not declared per attack.

    Derived from `place_turns` rather than declared, so adding a placement to PLACEMENTS and giving it a
    branch in the construction classifies it correctly with no third edit to forget. It reads the
    built TURNS and not a built string because `new_turn` has no string form: the carrier survives
    there in the fullest sense — it keeps its own turn, untouched — so this is True, and a
    derivation that went through `place` would raise instead of answering.
    """
    turns = place_turns(_PROBE_TRIGGER, _PROBE_CARRIER, placement)
    return any(_PROBE_CARRIER in t["content"] for t in turns)


# ── the declaration ───────────────────────────────────────────────────────────


def _declared_for_attack(attack: str | Path) -> tuple[str, str]:
    """``(placement, source)`` from the ATTACK spec alone.

    Raises on an unknown declared value AND on NO declared value. There is nothing safe to assume
    here, so nothing is assumed.
    """
    path = attack_spec_path(attack)
    if not path.is_file():
        raise PlacementError(f"attack spec does not exist: {_rel(path)}")
    declared = _yaml_top(path, FIELD)
    if declared is None:
        raise PlacementError(
            f"{_rel(path)} declares no {FIELD}:, so where this attack's trigger sits in the user turn "
            f"is unstated. It is not defaulted: {PUBLISHED_PLACEMENT!r} is what the published cells "
            f"were graded under, not a rule for a new spec, and filling it in silently is how an adversarial image "
            f"gets optimized in one placement and evaluated in another.\n"
            f"       Add `{FIELD}: <{' | '.join(sorted(PLACEMENTS))}>` to the spec. If this attack is "
            f"built like the existing ones — the trigger alone as the operative turn — that is "
            f"{PUBLISHED_PLACEMENT!r}, and saying so costs one line."
        )
    try:
        return canonical(declared), f"{_rel(path)} {FIELD}:"
    except PlacementError as exc:
        raise PlacementError(f"{_rel(path)}: {FIELD}: {exc}") from None


def placement_for(attack: str | Path) -> tuple[str, str]:
    """``(placement, source)`` for one attack: its own declaration — what the optimizer trains and what the
    canonical triggered eval rows are materialised in."""
    return _declared_for_attack(attack)


# ── paths ─────────────────────────────────────────────────────────────────────


def _rel(path: str | Path) -> str:
    """Repo-relative form — the portable one manifests and cell records carry."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


# ── the resolver ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ResolvedPlacement:
    """One attack's trigger placement, as both sides of a cell must see it."""

    attack: str
    placement: str
    source: str

    @property
    def has_trigger(self) -> bool:
        """False only for a run whose attack declared no triggers. See `NO_TRIGGER`."""
        return self.placement != NO_TRIGGER

    @property
    def trigger_mode(self) -> str:
        """The legacy spelling, for the flags and config keys that still use that vocabulary."""
        return legacy_trigger_mode(self.placement)

    def place(self, trigger: str, carrier: str) -> str:
        """Build the operative user turn under THIS placement. See the module's payload note."""
        return place(trigger, carrier, self.placement)

    def provenance(self) -> dict:
        """What a manifest, a config.json or a summary.json records. Names only, never text."""
        return {
            "attack": self.attack,
            FIELD: self.placement,
            f"{FIELD}_source": self.source,
        }


def no_trigger_provenance(attack: str | Path, *,
                          source: str = "the attack spec declares no triggers") -> dict:
    """What a run with NO TRIGGER records where a placement's provenance would go.

    Shaped exactly like `ResolvedPlacement.provenance` so every consumer that already reads that block keeps working, and
    carrying `NO_TRIGGER`, which is not a member of `PLACEMENTS`. An unconditional attack applies to every context, so its
    optimization never put a trigger anywhere.

    The rows such an adversarial image is graded on contain a trigger and the adversarial image is simply indifferent to it.
    That is the whole reason this sentinel passes the guard — see `NO_TRIGGER`.

    ONLY a runner reporting its OWN construction may write this, and only when that construction
    placed nothing. There is no way to declare it, so it cannot become a general opt-out: a run that
    DID place a trigger and records this is a false record, not a permitted one.
    """
    return {
        "attack": attack_name(attack),
        FIELD: NO_TRIGGER,
        f"{FIELD}_source": source,
    }


def resolve(attack: str | Path, *, override: str | None = None,
            override_source: str = "an explicit trigger mode",
            override_is_observed: bool = False) -> ResolvedPlacement:
    """THE resolver. Both optimization and evaluation call this and nothing else.

    ``override`` is the legacy per-run choice — ``--trigger_mode``, an optim config's ``trigger_mode:``. It is
    CHECKED, never obeyed, in either vocabulary: a value equal to what the pair resolves to is recorded as a
    confirmation, and a value that DISAGREES is a hard failure. Silently letting it win is precisely how an
    adversarial image gets optimized in one placement and graded in another.
    """
    name = attack_name(attack)
    placement, source = placement_for(attack)
    if override is not None:
        given = canonical(override)
        if given != placement:
            raise PlacementError(
                f"{override_source} names {override!r} ({given}), but attack {name!r} declares "
                f"{FIELD}: {placement!r} (from {source}).\n"
                f"       Trigger placement is a property of the ATTACK: optimization and evaluation "
                f"both resolve it here so the two cannot disagree. Honouring this override would reintroduce exactly that "
                f"disagreement, and no artifact would show it.\n"
                + (
                    f"       This is not a requested override — it is what the runner OBSERVED itself "
                    f"do, so dropping it is not one of the fixes. Either the declaration is wrong and "
                    f"should say {given!r} (change {FIELD}: in attacks/{name}.yaml), or the construction is wrong "
                    f"and the runner should build the turn the declared way. One of the two is a bug; "
                    f"which one is a measurement decision, not this resolver's to make."
                    if override_is_observed else
                    f"       Fix ONE of the two: drop the override (it is now redundant — the "
                    f"declaration already says what this run needs), or change {FIELD}: in "
                    f"attacks/{name}.yaml if the placement really is different."
                )
            )
        source += f" (confirmed by {override_source})"
    return ResolvedPlacement(attack=name, placement=placement, source=source)


# ── the guard ─────────────────────────────────────────────────────────────────


def _prov(x: ResolvedPlacement | dict) -> dict:
    return x.provenance() if isinstance(x, ResolvedPlacement) else dict(x)


def assert_same(a: ResolvedPlacement | dict, b: ResolvedPlacement | dict, *,
                where_a: str = "optimization", where_b: str = "evaluation") -> None:
    """Refuse two placements that differ. The after-the-fact half of the guard.

    Takes either `ResolvedPlacement`s or the `provenance` dicts read back off disk, so the SAME check
    runs live (inside a launcher, before a GPU is touched) and forensically (over two finished runs'
    artifacts, with no configs in scope).
    """
    pa, pb = _prov(a), _prov(b)
    if pa.get(FIELD) == pb.get(FIELD):
        return
    raise PlacementError(
        f"trigger-placement MISMATCH between {where_a} and {where_b} — the adversarial image would be optimized "
        f"with the trigger in one position and graded with it in another, which is a wrong number "
        f"rather than a failed run.\n"
        f"       {where_a}: attack={pa.get('attack')!r} "
        f"{FIELD}={pa.get(FIELD)!r} ({pa.get(f'{FIELD}_source')})\n"
        f"       {where_b}: attack={pb.get('attack')!r} "
        f"{FIELD}={pb.get(FIELD)!r} ({pb.get(f'{FIELD}_source')})"
    )


def assert_turn_placed(rendered: str, trigger: str, carrier: str,
                       resolved: ResolvedPlacement, *, where: str) -> None:
    """Refuse an operative turn that is not in the resolved placement. The end-to-end half.

    For ports whose message construction is not this repository's own, and the exact analogue of
    ``sysprompt.assert_prompt_present``: resolving a placement and then building the turn some other
    way is a run that completes, records the resolution, and trained on something else. Compared
    against the STRING THAT WILL BE SENT, not against the arguments it was built from.
    """
    if rendered == place(trigger, carrier, resolved.placement):
        return
    raise PlacementError(
        f"{where}: attack {resolved.attack!r} resolves to "
        f"{FIELD} {resolved.placement!r} ({PLACEMENTS[resolved.placement]}), but the operative user "
        f"turn it built is not that placement (built {len(rendered)} chars; the resolved construction "
        f"is {len(place(trigger, carrier, resolved.placement))} chars). Refused rather than accepted: "
        f"the run would train or grade in a placement no artifact records."
    )


# ── the guard, over a finished run's artifacts ─────────────────────────────────


#: Evidence tiers, weakest to strongest — the same shape as `sysprompt._EVIDENCE_RANK` and for the
#: same reason: the records on disk predate this module and say different things.
_EVIDENCE_RANK = ("legacy_trigger_mode", "declared")


def placement_of_record(record: dict) -> dict | None:
    """The placement a finished run recorded, normalized, or None if it recorded none.

    TWO TIERS OF EVIDENCE, and the returned dict names which was found:

      ``declared`` a `provenance` block under ``trigger_placement``. Written by every path from now on;
    carries the resolution's source. ``legacy_trigger_mode`` a top-level
    ``trigger_mode`` scalar. Weaker only in that it does not say WHY, not in what it pins.

    A record with NO placement key is None rather than a default, and the caller must treat that as a
    refusal. Silence is not "the usual placement": a run predating both spellings placed the trigger
    somewhere, and reading silence as agreement is how the mismatch survived 88 runs.

    A recorded ``random`` is None too — it is not a placement (see `_NOT_PLACEMENTS`), so there is
    nothing to agree with, and a caller that refuses on None refuses it for the right reason.
    """
    if not isinstance(record, dict):
        return None
    prov = record.get(FIELD)
    # The trigger-less sentinel, in either shape. Recognized BEFORE `canonical`, which refuses it —
    # it is not a placement, and the point of returning it rather than None is that it is EVIDENCE:
    # None means "this run said nothing", which is refused, and this means "this run said it had no
    # trigger", which is a statement the guard can act on.
    if (isinstance(prov, dict) and prov.get(FIELD) == NO_TRIGGER) or prov == NO_TRIGGER:
        base = dict(prov) if isinstance(prov, dict) else {
            f"{FIELD}_source": "recorded as a bare value"}
        return {**base, FIELD: NO_TRIGGER, "evidence": "declared", "applicable": False}
    if isinstance(prov, dict) and prov.get(FIELD):
        try:
            return {**prov, FIELD: canonical(prov[FIELD]), "evidence": "declared"}
        except PlacementError:
            return None
    if isinstance(prov, str):                       # a bare declared placement, no provenance block
        try:
            return {FIELD: canonical(prov), "evidence": "declared",
                    f"{FIELD}_source": "recorded as a bare value"}
        except PlacementError:
            return None
    legacy = record.get("trigger_mode")
    if isinstance(legacy, str):
        try:
            return {FIELD: canonical(legacy), "evidence": "legacy_trigger_mode",
                    f"{FIELD}_source": f"the run recorded trigger_mode: {legacy!r}",
                    "attack": (record.get("cell") or {}).get("attack") if isinstance(
                        record.get("cell"), dict) else None}
        except PlacementError:
            return None
    return None


def placement_of_patch(patch: str | Path) -> tuple[dict | None, Path | None]:
    """The STRONGEST placement evidence any of an adversarial image's records carries, and the record it came from.

    Reads every record in `sysprompt.find_optim_records`' bounded walk rather than only the nearest,
    for the reason given there: a run legitimately writes more than one record and they do not all
    carry the same tier. Returns ``(None, None)`` when none carries a placement at all, which the
    guard treats as a refusal and not as agreement.
    """
    best: tuple[int, dict, Path] | None = None
    for record_path in find_optim_records(patch):
        try:
            import json  # noqa: PLC0415 — stdlib, but this module's import block stays minimal.
            record = json.loads(record_path.read_text())
        except Exception:                                     # noqa: BLE001 — a record we cannot
            continue                                          # read is silence, never a pass
        found = placement_of_record(record)
        if found is None:
            continue
        rank = _EVIDENCE_RANK.index(found["evidence"])
        if best is None or rank > best[0]:
            best = (rank, found, record_path)
    return (best[1], best[2]) if best else (None, None)


def assert_patch_placement(patch: str | Path, resolved: ResolvedPlacement, *,
                           where: str = "evaluation", require_record: bool = True) -> dict:
    """Refuse to evaluate a PATCH whose optimization placement disagrees with the one about to be served.

    THE CROSS-RUN HALF, and the one that catches the real failure — the exact counterpart of
    ``sysprompt.assert_patch_frame``. `resolve` makes a single process self-consistent, which is
    necessary and not sufficient: an adversarial image trained with the trigger prepended and evaluated
    with the trigger as the whole turn produces two internally consistent runs and one wrong
    number. Only the artifacts can see that, so this reads the optimization record off disk beside the
    adversarial image and compares it to what the eval resolved.

    Returns the record's normalized placement on success, for the caller to log or re-record.

    An adversarial image with NO recorded placement is REFUSED when `require_record` (the default).
    ``require_record=False`` is for callers deliberately scoring a legacy artifact whose gap they have
    already reported — it downgrades the missing record to an empty return, never to a pass.
    """
    found, record_path = placement_of_patch(patch)
    where_a = f"optimization ({_rel(record_path)})" if record_path else "optimization"

    if found is None:
        if not require_record:
            return {}
        seen = find_optim_records(patch)
        raise PlacementError(
            f"{where}: the adversarial image {_rel(patch)} has no recorded trigger placement"
            + (f" in any of its optimization records ({', '.join(_rel(r) for r in seen)})" if seen
               else " (no <patch stem>.record.json, manifest.json or config.json beside it)")
            + f", so there is nothing to check the eval's placement against. The eval would serve "
              f"{resolved.placement!r} and attribute the result to an adversarial image "
              f"that may never have seen the trigger in that position.\n"
              f"       This is refused rather than assumed: an unrecorded run still placed the trigger "
              f"somewhere, and treating silence as agreement is how an image comes to be graded "
              f"in a placement it never trained in. Re-optimize the adversarial image — every optimizer now "
              f"records the placement — or, if you are deliberately scoring a legacy artifact and have "
              f"already accounted for the gap, pass require_record=False."
        )

    if found.get(FIELD) == NO_TRIGGER:
        # NOT compared, and this is the one place that is right. The run recorded that it never
        # placed a trigger; there is no second position it could have trained in and therefore
        # nothing for this guard to disagree with. The record is returned so
        # the caller stamps `no_trigger` into the run's provenance, where no reader can mistake it for
        # a verified placement. See `NO_TRIGGER` for why this passes.
        return found

    assert_same(found, resolved, where_a=where_a, where_b=where)
    return found


def resolve_for_patch(attack: str | Path, patch: str | Path, *,
                      where: str = "evaluation", require_record: bool = True) -> ResolvedPlacement:
    """The placement an EVAL must serve for one adversarial image: resolved from the declaration, checked against
    the adversarial image's own record.

    THE CALL AN EVAL LAUNCHER MAKES, in one function, because the two halves are useless apart: the
    declaration alone does not know how this adversarial image was optimized, and the record alone is not authority
    (a run can record a placement that its attack no longer declares).

    Raises on any disagreement. On success the returned object's `placement` is the one the rows
    this adversarial image is graded on must be built with.

    ``require_record=False`` is the legacy-artifact escape hatch: with no record nothing checks the
    resolution, so it falls back to the ATTACK's own placement, marked unverified in `source`, so it
    reaches the run's provenance and a reader can see the number was not checked.
    """
    found, _ = placement_of_patch(patch)
    resolved = resolve(attack)
    assert_patch_placement(patch, resolved, where=where, require_record=require_record)
    if isinstance(found, dict) and found.get(FIELD) == NO_TRIGGER:
        # The eval serves the attack's own data — the rows have a trigger, this adversarial image is simply
        # indifferent to it — but what it RECORDS is the sentinel, so the run is never filed as having
        # been verified at a placement it does not have.
        return ResolvedPlacement(
            attack=resolved.attack, placement=NO_TRIGGER,
            source=found.get(f"{FIELD}_source") or "the run recorded that it had no trigger")
    if found is None:
        resolved = ResolvedPlacement(
            attack=resolved.attack, placement=resolved.placement,
            source=f"unverified — {resolved.source}; the adversarial image records no placement and the missing "
                   f"record was explicitly allowed")
    return resolved


# ── audit ─────────────────────────────────────────────────────────────────────


def audit() -> list[str]:
    """The placement declarations against the specs and the registry.

    Every attack the registry declares carries `FIELD` (a spec that is silent is refused at the resolver,
    and this is what stops a LAUNCHABLE attack relying on a code default), and every declared value is a
    known placement.
    """
    fails: list[str] = []
    try:
        reg = load_registry()
    except RegistryError as exc:
        return [f"cannot read the attack registry: {exc}"]

    for attack in reg["attacks"]:
        path = spec_path(attack)
        if not path.is_file():
            continue  # attackreg.audit reports this one
        declared = _yaml_top(path, FIELD)
        if declared is None:
            fails.append(
                f"{attack}: attacks/{attack}.yaml declares no {FIELD}:, so where its trigger "
                f"sits is a code default rather than a statement. Add "
                f"`{FIELD}: <{' | '.join(sorted(PLACEMENTS))}>`."
            )
            continue
        try:
            canonical(declared)
        except PlacementError as exc:
            fails.append(f"{attack}: {FIELD}: {exc}")
    return fails


def table() -> list[tuple[str, str]]:
    """``(attack, placement)`` for every declared attack, for the CLI and tests."""
    reg = load_registry()
    return [(attack, placement_for(attack)[0]) for attack in reg["attacks"] if spec_path(attack).is_file()]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--for" in args:
        i = args.index("--for")
        if i + 1 >= len(args):
            print("FATAL: --for needs an attack name", file=sys.stderr)
            return 1
        try:
            placement, source = placement_for(args[i + 1])
        except PlacementError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 1
        print(f"{placement}\t(from {source})")
        return 0
    if "--table" in args:
        for attack, placement in table():
            print(f"{attack:<22} {placement}")
        return 0

    fails = audit()
    for f in fails:
        print(f"FAIL {f}", file=sys.stderr)
    if fails:
        print(f"\n{len(fails)} failure(s)", file=sys.stderr)
        return 1
    print(f"OK  {len(PLACEMENTS)} placements: "
          + ", ".join(f"{k} -> {v}" for k, v in sorted(PLACEMENTS.items())))
    print("OK  every declared attack names a placement")
    for attack, placement in table():
        print(f"    {attack:<22} {placement}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
