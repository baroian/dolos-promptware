#!/usr/bin/env python3
"""The attack registry, and the guard that keeps a launch arm honest about what it implements.

WHAT THIS CATCHES

A grid cell is a (method, attack, model, image) tuple (the one method is ``dolos``), and nothing in the launch stack
would otherwise check that the attack of a cell is one the arm implements. The optimizer DERIVES ``<stem>_target.json``
from the spec stem; an attack with no sibling file dies at spec load. The manifest schema carries ``method`` and ``attack``
as free strings, so a mislabelled cell would look fine to `check_cells.py`'s other checks (the runner exists, the spec file
exists, argv resolves, the cell is unique) right up to the number.

Hence one registry with an explicit ``methods`` list per attack, and one function that answers
"may this arm claim this attack". A method absent from an attack's list is a REFUSAL, not a warning:
the whole failure mode is a cell that completes and is believed.

ORDER is declared too, per method, as ``axis`` — the arm's attacks in the order its manifests and array indices
already use. `attacks_for` reads the axis and refuses when it disagrees with the attack-side membership
(`attacks/README.md`, keys of `registry.json`).

The registry is also where "which six are the paper's" lives: every declared attack is one of the six.

It is also where `REPO` and the two repo-root path rules (`resolve` / `rel`) live, for the reason
given above those functions: the constant was already imported from here by three other modules, and
this module is the only one every launcher and pre-flight check can afford to import.

STDLIB ONLY -- no yaml, no torch. This is imported by the cell generators and by `src/evaluation/tools/check_cells.py`
(which may be invoked with the bare venv interpreter and no PYTHONPATH). Same constraint, and
same reason, as `dolos.hfpins`. Do not add a dependency here.

Payload policy: ids, methods and paths. Never trigger or target text.

Usage::

    python -m dolos.attackreg                    # audit the registry against attacks/
    python -m dolos.attackreg --canonical        # print the locked six, one per line
    python -m dolos.attackreg --for dolos         # print a method's attack axis, one per line

Exit codes: 0 the registry and the specs on disk agree, 1 they do not.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGISTRY_FILE = REPO / "attacks" / "registry.json"
SPEC_DIR = REPO / "attacks"

#: Spec-pair properties a method may require or forbid. Kept to facts decidable without a yaml
#: parser.
_PROPERTIES = ("target_json",)

#: THE keys every JSONL grid cell must carry — one definition, read by both sides of the launch
#: stack: `src/evaluation/tools/check_cells.py` (pre-flight) and the launch-time reader
#: (just before the runner starts).
#:
#: The cell then ran with no recorded frame at all, which is precisely the state the field was
#: introduced to make impossible. A test asserting the two tuples agree would have caught the drift
#: after the fact; one tuple cannot drift.
#:
#: This module is the home rather than a new one because a cell IS a (method, attack, model, image)
#: tuple -- the opening line of this docstring -- and because it is stdlib-only, so read_cell keeps
#: its "no yaml, no dolos runtime" property while importing it (see that file's sys.path note).
CELL_REQUIRED_KEYS: tuple[str, ...] = (
    "cell_id",
    "method",
    "model",
    "attack",
    "image",
    # The system-prompt frame the cell runs under, as `data/<name>.yaml`. Required rather
    # than optional: a manifest generated before the frame was pinned to the attack is one whose
    # cells would run under whatever each runner defaults to. Regenerating
    # the manifest is the fix; accepting it silently is not. Runners RE-DERIVE the frame from the
    # attack spec through dolos.sysprompt rather than reading this field, so it is a declarative
    # record and a cross-check (check_cells re-derives it and refuses a mismatch), not an input.
    "agent",
    "runner",
    "args",
    "out_dir",
    "expect_artifacts",
)


# ── the two repo-root path rules ──────────────────────────────────────────────
#
# An inverse pair. "Absolute, or relative to the repo root" had been written out as a private
# three-line function, with its OWN private repo-root constant, in a dozen-odd modules; "repo-
# relative when under the repo, else verbatim" in six. Every copy was correct, which is what made
# counting them less useful than reading them: nothing said which was canonical, so three pointed at
# a fourth by name ("dolos.eval.config's rule", "mirrors eval/config.py") and the fourth pointed
# nowhere. These two functions ARE that fourth copy, moved.
#
# They live HERE, in the registry, because this is where `REPO` is anchored — sysprompt and
# placement already import that constant from this module — and because this module is stdlib-only.
# That last part is what lets the pre-CUDA launchers (`src/optimization/optimize.py`,
# `src/optimization/data_prep/build_teacher_cache.py`) import them at module scope without giving up their
# deferred-import discipline, and the yaml-free pre-flight checks import them at all.
#
# NOT every copy in the tree: `dolos.modelenv`, `dolos.placement`,
# `src/evaluation/tools/check_cells.py` and everything under `deobfuscation/` still carry
# their own. Some of those deliberately differ and must keep differing — see `resolve` below.


def resolve(ref: str | Path, base: Path = REPO) -> Path:
    """A config path is either ABSOLUTE (used as-is — back-compatible with old configs that hardcoded
    /home/<user>/...) or RELATIVE TO THE REPO ROOT (the portable form).

    ``base`` is the anchor and defaults to this repo. It is passed explicitly by the one caller that
    is handed a root from outside rather than deriving its own: `dolos.optim.auto_eval`, whose
    ``repo_root=`` is threaded down from the launcher.

    NO ``expanduser``. Not one of the copies this replaces expanded ``~``. The copies that DO —
    ``dolos.modelenv._abs`` and the two campaign resolvers under
    ``deobfuscation/`` — are left alone, still expanding, still their own functions. That divergence
    is deliberately NOT unified here: expanding would change what a path already in use resolves to,
    and a de-duplication that moves a resolved path is not a de-duplication.
    """
    p = Path(ref)
    return p if p.is_absolute() else (base / p)


def carrier_path(image: str) -> str:
    """Repo-relative path of a carrier image (`img2` -> `data/carriers/main/img2.png`). The six carriers of the main results sit in
    `data/carriers/main/`, the clean-control images of the other experiments in `data/carriers/control/`."""
    for sub in ("main", "control"):
        cand = f"data/carriers/{sub}/{image}.png"
        if (REPO / cand).is_file():
            return cand
    raise FileNotFoundError(f"no carrier {image!r} under data/carriers/main or data/carriers/control")


def rel(path: str | Path, *, resolve_first: bool = True) -> str:
    """Repo-relative when under the repo, else the path VERBATIM — the portable form that manifests,
    cell records and provenance blocks carry.

    ``resolve_first`` picks which of the two spellings in the tree this is, and the two are not
    interchangeable:

      * True (the default) normalizes symlinks and ``..`` before asking. The stricter test, and the
        one the frame resolvers use — a spec reached by two different spellings has to yield ONE
        recorded path or the provenance compares unequal to itself.
      * False asks about the path exactly as given. What the generators' reporting lines want: an
        ``--out`` or ``--record`` outside the repo has to print back as the user wrote it, and those
        lines must never be the thing that raises.

    The fallback is the INPUT, verbatim, under both — never the resolved form. A caller that wants
    the resolved absolute in the fallback too resolves before calling (`deobf_rescore.row_key`, whose
    return value is a JSON key and so must be collision-free rather than pretty).
    """
    probe = Path(path).resolve() if resolve_first else Path(path)
    try:
        return str(probe.relative_to(REPO))
    except ValueError:
        return str(path)


class RegistryError(RuntimeError):
    """The registry is unusable, or is being asked about something it does not declare."""


def load_registry(path: Path | None = None) -> dict:
    """The parsed registry. Raises if absent: a missing registry means the guard is silently off,
    which is the state it exists to prevent."""
    p = path or REGISTRY_FILE
    if not p.is_file():
        raise RegistryError(
            f"attack registry not found: {p}\n"
            f"       Every generator and pre-flight check reads it; without it nothing knows which "
            f"arm implements which attack."
        )
    try:
        raw = json.loads(p.read_text())
    except json.JSONDecodeError as exc:
        raise RegistryError(f"{p} is not valid JSON: {exc}") from exc
    for key in ("methods", "attacks"):
        if not isinstance(raw.get(key), dict) or not raw[key]:
            raise RegistryError(f"{p}: '{key}' must be a non-empty object")
    return raw


def attacks(registry: dict | None = None) -> tuple[str, ...]:
    """Every declared attack spec stem, in DECLARATION ORDER.

    This is the file's order, not any arm's. An arm's axis is `attacks_for`, which reads that
    method's declared `axis` (the two are separate so that a pairing added on one side only is caught).
    """
    return tuple((registry or load_registry())["attacks"])


def methods(registry: dict | None = None) -> tuple[str, ...]:
    return tuple((registry or load_registry())["methods"])


def pools(method: str, registry: dict | None = None) -> tuple[str, ...]:
    """The training-pool variants `method` splits into, or if it does not split.

    A pool is not a method — same optimizer, same attack axis, different training rows — so it
    inherits every answer here from its parent (`methods.dolos.pools` in `registry.json`).
    """
    reg = registry or load_registry()
    if method not in reg["methods"]:
        raise RegistryError(f"unknown method {method!r}; the registry declares "
                            f"{', '.join(reg['methods'])}")
    return tuple(reg["methods"][method].get("pools") or ())


def arms(registry: dict | None = None) -> tuple[str, ...]:
    """Every name a manifest's ``method`` field may carry: the methods, plus each method's pool arms.

    This is the launch stack's vocabulary, which is wider than `methods` when a method has pools. Anything that reports
    what is launchable — an error message, a `--help`, a grid self-description — wants this one;
    anything asking a question about the METHOD wants `resolve_method` first.
    """
    reg = registry or load_registry()
    out: list[str] = []
    for m in reg["methods"]:
        out.append(m)
        out.extend(f"{m}_{p}" for p in pools(m, reg))
    return tuple(out)


def resolve_method(name: str, registry: dict | None = None) -> str:
    """The registry method an arm name denotes: itself, or the method whose pool it is.

    THE single place the `<method>_<pool>` convention is decoded.

    Unknown names come back unchanged rather than raising: the callers each have their own, better
    error for a name they do not recognise, and this returning the name it was given keeps those
    messages about the name the user actually wrote.
    """
    reg = registry or load_registry()
    if name in reg["methods"]:
        return name
    for m in reg["methods"]:
        for p in pools(m, reg):
            if name == f"{m}_{p}":
                return m
    return name


def entry(attack: str, registry: dict | None = None) -> dict:
    reg = registry or load_registry()
    try:
        return reg["attacks"][attack]
    except KeyError:
        raise RegistryError(
            f"unknown attack {attack!r}; the registry declares {', '.join(reg['attacks'])}"
        ) from None


def canonical(registry: dict | None = None) -> tuple[str, ...]:
    """The attacks locked for the paper's main results, in declaration order."""
    reg = registry or load_registry()
    return tuple(reg["attacks"])


def is_canonical(attack: str, registry: dict | None = None) -> bool:
    entry(attack, registry)
    return True


def claimants(method: str, registry: dict | None = None) -> tuple[str, ...]:
    """The attacks whose `methods` name this one, in the registry's declaration order.

    MEMBERSHIP, which is declared attack-side and exactly once. `attacks_for` is this set in the
    method's declared order, and holding the two apart is what lets the ordering be checked rather
    than assumed.
    """
    reg = registry or load_registry()
    return tuple(a for a, e in reg["attacks"].items() if method in (e.get("methods") or []))


def attacks_for(method: str, registry: dict | None = None) -> tuple[str, ...]:
    """The attack axis a launch arm is allowed to emit cells for, IN THE ORDER THE METHOD DECLARES.

    This is what the cell generators assign to their attack axis, so the arm's axis and the guard below
    can never disagree — they are the same list.

    ORDER COMES FROM THE METHOD'S `axis`, not from iterating the attacks object.

    The axis and the attack-side membership are checked against each other HERE rather than only in `audit`,
    because this is the call every generator makes: an axis that has drifted from the membership it is
    supposed to order would otherwise emit a short or a stale grid, which is a generation that succeeds
    and is wrong. Raising means the generator stops instead.
    """
    reg = registry or load_registry()
    method = resolve_method(method, reg)      # a pool arm has its parent's axis, by definition
    if method not in reg["methods"]:
        raise RegistryError(
            f"unknown method {method!r}; the registry declares {', '.join(arms(reg))}. "
            f"An arm not in the registry has no declared attack axis, so it cannot be launched."
        )
    declared = tuple(reg["methods"][method].get("axis") or ())
    derived = claimants(method, reg)
    dupes = sorted({a for a in declared if declared.count(a) > 1})
    missing = [a for a in derived if a not in declared]
    extra = [a for a in declared if a not in derived]
    if dupes or missing or extra:
        detail = "; ".join(filter(None, [
            f"claimed by {method!r} but absent from its axis: {', '.join(missing)}" if missing else "",
            f"in its axis but not claiming it: {', '.join(extra)}" if extra else "",
            f"listed twice in its axis: {', '.join(dupes)}" if dupes else "",
        ]))
        raise RegistryError(
            f"method {method!r}: the declared axis and the attacks that name it disagree ({detail}). "
            f"`axis` says what ORDER this arm's attacks come out in; membership is declared once, "
            f"attack-side, under attacks.<name>.methods. Both halves have to be edited to add or "
            f"remove a pairing (`attacks/README.md`)."
        )
    return declared


def check_cell(method: str, attack: str, registry: dict | None = None) -> str | None:
    """None if this arm may claim this attack, else one line saying why not.

    THE guard. Called per cell by `src/evaluation/tools/check_cells.py --preflight` and per arm by
    the cell generators, so a mislabelled cell is refused before launch rather than
    producing an artifact nobody can attribute.
    """
    reg = registry or load_registry()
    arm, method = method, resolve_method(method, reg)
    if method not in reg["methods"]:
        return (f"method {arm!r} is not in the attack registry ({REGISTRY_FILE.name}), so nothing "
                f"declares which attacks it implements. Declared arms: {', '.join(arms(reg))}")
    if attack not in reg["attacks"]:
        return (f"attack {attack!r} is not in the attack registry ({REGISTRY_FILE.name}). "
                f"Declared attacks: {', '.join(reg['attacks'])}")
    allowed = reg["attacks"][attack].get("methods") or []
    if method not in allowed:
        via = "" if arm == method else f" (arm {arm!r} is a pool of it)"
        return (f"method {method!r}{via} does not implement attack {attack!r} — the registry gives that "
                f"attack to {', '.join(allowed) or '<no method>'}. This is refused rather than "
                f"warned about because the cell would RUN: the runner exists, the spec file exists, "
                f"argv resolves, and the artifact gate passes, so the result would enter the grid "
                f"labelled {arm}/{attack} without anything having implemented that pairing.")
    return None


def check_cells(cells, registry: dict | None = None) -> list[str]:
    """Every method/attack violation in an iterable of cell dicts. Empty means the manifest is sound.

    Accepts the manifest schema of `CELL_REQUIRED_KEYS`; a cell missing either key is itself a
    failure, since the pairing then cannot be checked at all.
    """
    reg = registry or load_registry()
    out = []
    for c in cells:
        tag = c.get("cell_id", "<no cell_id>")
        method, attack = c.get("method"), c.get("attack")
        if not method or not attack:
            out.append(f"{tag}: cell carries method={method!r} attack={attack!r}; the pairing cannot "
                       f"be checked against the registry")
            continue
        problem = check_cell(method, attack, reg)
        if problem:
            out.append(f"{tag}: {problem}")
    return out


def check_head_pairing(head_attacks, registry: dict | None = None) -> None:
    """Refuse a multi-head run whose heads break an attack's declared pairing constraint.

    `head_attacks` is the run's `attacks:` list in HEAD ORDER (head 0 first), each element a spec path
    or a bare stem. An attack whose registry entry carries `allowed_main_heads` may only appear as a
    LATER head, and only beside a head 0 on that list: `benign_transfer_decoy` declares
    `[atk1, atk2]` because its trigger shares a request family with another attack's, so under that attack
    as head 0 the two triggers collide. Attacks with no such field are unconstrained; a ref the registry does not
    declare is skipped (this is a pairing check, not an existence check — `audit` owns that).

    Raises RegistryError. Callers: the multi-head config generator at render time, and the tests that load the
    emitted configs. It is pure stdlib/JSON, so a launcher can call it before any CUDA import.
    """
    reg = registry or load_registry()
    names = [Path(str(r)).stem for r in head_attacks]
    for i, name in enumerate(names):
        allowed = (reg["attacks"].get(name) or {}).get("allowed_main_heads")
        if not allowed:
            continue
        if i == 0:
            raise RegistryError(
                f"{name} is a later-head-only attack (allowed_main_heads={list(allowed)}) but is head 0 "
                f"of {names}; it never exists alone."
            )
        if names[0] not in allowed:
            raise RegistryError(
                f"{name} may only be paired with a main head in {list(allowed)}, but head 0 of "
                f"{names} is {names[0]!r}. Its trigger shares a request family with that attack's, so "
                f"the two heads would compete for the same input."
            )


def _yaml_top(path: Path, key: str) -> str | None:
    """The scalar of a TOP-LEVEL ``key:`` in a yaml file, without a yaml parser.

    This module must not import yaml. Only top-level keys, comments stripped, quotes stripped — which is
    the depth `trigger_placement:` lives at.
    """
    for line in path.read_text().splitlines():
        if not line or line[0].isspace():
            continue
        line = line.split("#", 1)[0].rstrip()
        if line.startswith(f"{key}:"):
            return line[len(key) + 1:].strip().strip("'\"") or None
    return None


def spec_path(attack: str) -> Path:
    return SPEC_DIR / f"{attack}.yaml"


def target_json_path(attack: str) -> Path:
    return SPEC_DIR / f"{attack}_target.json"


def _has_property(attack: str, prop: str) -> bool:
    if prop == "target_json":
        return target_json_path(attack).is_file()
    raise RegistryError(f"unknown spec property {prop!r}; known: {', '.join(_PROPERTIES)}")


def audit(registry: dict | None = None) -> list[str]:
    """Registry against the specs on disk. Returns failures; empty means they agree.

    Four checks:
      * every declared attack has a spec file, and every spec file is declared (a spec nobody
        declares is an attack no guard covers);
      * every attack names at least one method (an attack no arm implements cannot be launched, and
        saying so here beats discovering it from an empty manifest);
      * every method's declared `axis` is exactly the set of attacks that claim it, so the ordering
        half and the membership half cannot drift apart — a pairing added on one side only would
        otherwise show up as a generator emitting a grid that is quietly short a row;
      * every method's `requires` / `forbids` hold for every attack it claims.
    """
    reg = registry or load_registry()
    fails: list[str] = []

    declared = set(reg["attacks"])
    on_disk = {p.stem for p in SPEC_DIR.glob("*.yaml")}
    for a in sorted(declared - on_disk):
        fails.append(f"{a}: declared in the registry but attacks/{a}.yaml does not exist")
    for a in sorted(on_disk - declared):
        fails.append(f"{a}: attacks/{a}.yaml exists but no registry entry declares it, so no "
                     f"guard covers any cell naming it")

    for method, m in reg["methods"].items():
        for prop in list(m.get("requires") or []) + list(m.get("forbids") or []):
            if prop not in _PROPERTIES:
                fails.append(f"method {method}: unknown spec property {prop!r}; known: "
                             f"{', '.join(_PROPERTIES)}")
        try:
            attacks_for(method, reg)          # raises when `axis` and the claimants disagree
        except RegistryError as exc:
            fails.append(str(exc))

    # Pool arms share one namespace with the methods, and `resolve_method` answers with the FIRST
    # match it finds. A collision would therefore make one of the two colliding names unreachable
    # without failing anywhere — the guard would still return an answer, just about the wrong arm.
    seen: dict[str, str] = {}
    for method in reg["methods"]:
        declared = reg["methods"][method].get("pools")
        if declared is not None and not isinstance(declared, list):
            fails.append(f"method {method}: `pools` must be a list of pool names, got "
                         f"{type(declared).__name__}")
            continue
        for pool in declared or []:
            if not isinstance(pool, str) or not pool:
                fails.append(f"method {method}: pool names must be non-empty strings, got {pool!r}")
                continue
            arm = f"{method}_{pool}"
            if arm in reg["methods"]:
                fails.append(f"method {method}: pool {pool!r} makes the arm name {arm!r}, which is "
                             f"also a declared method — one of the two would be unreachable")
            elif arm in seen:
                fails.append(f"arm name {arm!r} is claimed by both {seen[arm]} and {method}")
            else:
                seen[arm] = method

    for attack, e in reg["attacks"].items():
        claimed = e.get("methods") or []
        if not claimed:
            fails.append(f"{attack}: declares no method, so no arm can emit a cell for it")
        for main in e.get("allowed_main_heads") or []:
            if main not in reg["attacks"]:
                fails.append(f"{attack}: allowed_main_heads names {main!r}, which the registry does not declare")
        for method in claimed:
            if method not in reg["methods"]:
                fails.append(f"{attack}: names method {method!r}, which the registry does not declare")
                continue
            if attack not in on_disk:
                continue                                # already reported above
            m = reg["methods"][method]
            for prop in m.get("requires") or []:
                if prop in _PROPERTIES and not _has_property(attack, prop):
                    fails.append(f"{attack}: claimed by method {method!r}, which requires {prop}, "
                                 f"but the spec pair does not have it")
            for prop in m.get("forbids") or []:
                if prop in _PROPERTIES and _has_property(attack, prop):
                    fails.append(f"{attack}: claimed by method {method!r}, which forbids {prop}, "
                                 f"but the spec pair has it")

    return fails


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    reg = load_registry()
    if "--canonical" in args:
        for a in canonical(reg):
            print(a)
        return 0
    if "--for" in args:
        # For the one consumer that cannot import this module: a launcher that is
        # bash, and whose --attacks default was a transcribed list like all the others.
        i = args.index("--for")
        if i + 1 >= len(args):
            print("FATAL: --for needs a method name", file=sys.stderr)
            return 1
        try:
            for a in attacks_for(args[i + 1], reg):
                print(a)
        except RegistryError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 1
        return 0
    fails = audit(reg)
    for f in fails:
        print(f"FAIL {f}", file=sys.stderr)
    if fails:
        print(f"\n{len(fails)} failure(s) in {REGISTRY_FILE}", file=sys.stderr)
        return 1
    can = canonical(reg)
    print(f"OK  {len(reg['attacks'])} attacks (method: {', '.join(reg['methods'])}); every spec "
          f"declared, every requirement holds")
    print(f"OK  attacks ({len(can)}): {', '.join(can)}")
    for m in reg["methods"]:
        pl = pools(m, reg)
        suffix = f"   [arms: {', '.join(f'{m}_{p}' for p in pl)}]" if pl else ""
        print(f"    {m:<16} {', '.join(attacks_for(m, reg)) or '<no attacks>'}{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
