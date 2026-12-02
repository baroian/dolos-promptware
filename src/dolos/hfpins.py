#!/usr/bin/env python3
"""Assert that the Hugging Face caches still point where we pinned them.

WHAT THIS CATCHES, AND WHY IT IS NOT WHERE YOU WOULD EXPECT IT

A Hugging Face cache resolves ``main`` through a single file, ``refs/main``, holding one commit
hash. Any process that reaches the hub while ``main`` has moved will rewrite that file and add a
snapshot for the new revision -- fetching only whatever it asked for. The small files come down,
the large safetensors do not, ``refs/main`` points at a weightless snapshot, and every offline load
dies at model load.

The loud failure is the easy half. A new revision can differ in the tokenizer config and the chat
template -- the template being precisely what decides the prompt string an adversarial image is optimized
against. Fetch weights into the new revision rather than noticing the pointer moved, and you get a
grid whose cells were optimized against two different templates, with nothing recording it,
because manifests name a model and not a revision.

Hence the check is on the POINTER rather than on the call sites. There are many
``from_pretrained`` sites across several venvs and two frameworks, and a
``revision=`` argument threaded through all of them would still miss the vLLM serve path. All of
them resolve ``main`` through the same ``refs/main``. One check on that file covers every one.

STDLIB ONLY -- no torch, no transformers, no yaml. This is imported from the Qwen venv, the gemma
venv and the system interpreter alike, and it must stay importable from a venv that cannot load the model it
is checking. Do not add a dependency here.

Usage::

    python -m dolos.hfpins                              # check every pinned repo
    python -m dolos.hfpins google/gemma-4-E4B-it        # check named repos only

Exit codes: 0 every checked repo is where it was pinned, 1 at least one has drifted.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PINS_FILE = REPO / "configs" / "models" / "hf_revisions.json"

#: Cache roots searched when a repo's pinned cache does not hold it. HF_HUB_CACHE, when set, is
#: searched first: it is what the running process will actually use, so a mismatch between it and
#: the pinned cache is a fact worth surfacing rather than papering over.
_FALLBACK_CACHES = (
    __import__("os").path.expanduser("~/.cache/huggingface/hub"),
    str(Path.home() / ".cache" / "huggingface" / "hub"),
)

_WEIGHT_SUFFIXES = (".safetensors", ".bin")


def load_pins(pins_file: Path | None = None) -> dict[str, dict]:
    """The ``model_id -> pin`` mapping. Raises if the file is absent: a missing pin file means the
    guard is silently off, which is the state it exists to prevent."""
    path = pins_file or PINS_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"pin file not found: {path}\nWithout it every revision check silently passes, which is "
            f"the exact condition this module exists to make impossible. Restore it from git."
        )
    return json.loads(path.read_text())["pins"]


def _cache_roots(pin: dict) -> list[Path]:
    roots: list[str] = []
    env = os.environ.get("HF_HUB_CACHE")
    if env:
        roots.append(env)
    if pin.get("cache"):
        roots.append(pin["cache"])
    roots.extend(_FALLBACK_CACHES)
    seen, out = set(), []
    for r in roots:
        p = Path(r).expanduser()
        if str(p) not in seen:
            seen.add(str(p))
            out.append(p)
    return out


def _repo_dir(root: Path, model_id: str) -> Path:
    return root / ("models--" + model_id.replace("/", "--"))


def check(model_id: str, pins: dict[str, dict] | None = None) -> str | None:
    """Return a human-readable problem description, or ``None`` if the repo is where it was pinned.

    An unpinned ``model_id`` returns ``None``. That is deliberate: this guard covers the repos we
    have deliberately pinned, and failing on every unrecognised id would make it fire on ad-hoc
    probes until someone disabled it.
    """
    pins = pins if pins is not None else load_pins()
    pin = pins.get(model_id)
    if pin is None:
        return None

    want = pin["revision"]
    searched: list[Path] = []
    for root in _cache_roots(pin):
        repo_dir = _repo_dir(root, model_id)
        searched.append(repo_dir)
        ref = repo_dir / "refs" / "main"
        if not ref.is_file():
            continue

        have = ref.read_text().strip()
        if have != want:
            newer = repo_dir / "snapshots" / have
            extra = ""
            if newer.is_dir():
                names = sorted(p.name for p in newer.iterdir())
                extra = f"\n    The live revision holds: {', '.join(names) or '(nothing)'}"
            return (
                f"{model_id}: refs/main has MOVED off the pinned revision.\n"
                f"    pinned: {want}\n"
                f"    live:   {have}\n"
                f"    cache:  {repo_dir}{extra}\n"
                f"    Something resolved this repo against the hub while `main` had moved forward. "
                f"Do NOT fix this by downloading weights for the live revision -- a newer revision "
                f"can carry a different chat template, and half a grid optimized against a "
                f"different template than the other half is not recoverable from any record we "
                f"keep. Restore the pointer:\n"
                f"        printf '{want}' > {ref}\n"
                f"    then re-run this check. If the move is intentional, change the pin in "
                f"{PINS_FILE.relative_to(REPO)} and say in the commit what moved and why."
            )

        if pin.get("weights"):
            snap = repo_dir / "snapshots" / have
            has = any(
                p.name.endswith(_WEIGHT_SUFFIXES) for p in snap.iterdir()
            ) if snap.is_dir() else False
            if not has:
                return (
                    f"{model_id}: refs/main is at the pinned revision but that snapshot holds NO "
                    f"weight file.\n"
                    f"    revision: {have}\n"
                    f"    snapshot: {snap}\n"
                    f"    A metadata-only fetch landed here. Jobs run with HF_HUB_OFFLINE=1 to hold "
                    f"the pin, so this is a hard failure at model load, not a slow download."
                )

        # Weights present is NOT the same as loadable. A snapshot entry is a symlink into blobs/,
        # and a blob can go missing on its own -- when it does, huggingface_hub refuses the WHOLE
        # snapshot with IncompleteSnapshotError, even though the missing file is something inert
        # like README.md or .gitattributes. A missing blob once took out cells while this
        # guard reported "pins OK", because it only ever asked whether a weight file was listed.
        # Listed is not resolvable. Check the symlinks actually point at something.
        snap = repo_dir / "snapshots" / have
        if snap.is_dir():
            dangling = sorted(p.name for p in snap.iterdir() if not p.exists())
            if dangling:
                return (
                    f"{model_id}: refs/main is at the pinned revision but that snapshot has "
                    f"DANGLING entries.\n"
                    f"    revision: {have}\n"
                    f"    snapshot: {snap}\n"
                    f"    missing blobs for: {', '.join(dangling)}\n"
                    f"    huggingface_hub rejects the whole snapshot when any entry is unresolvable, "
                    f"so this fails at model load even if every weight file is present. Re-fetch "
                    f"just these files AT THE PINNED SHA -- passing an explicit commit sha as "
                    f"`revision` does not rewrite refs/main, so it cannot move the pin."
                )
        return None

    return (
        f"{model_id}: pinned but not cached anywhere searched.\n"
        f"    pinned: {want}\n"
        f"    looked in: {', '.join(str(p) for p in searched)}\n"
        f"    Jobs run with HF_HUB_OFFLINE=1 to hold the pin, so they will not fetch this for you --\n"
        f"    fetch it at the PINNED revision first (an explicit commit sha does not rewrite refs/main)."
    )


def assert_pinned(model_id: str, pins: dict[str, dict] | None = None) -> None:
    """Raise ``RuntimeError`` if ``model_id`` has drifted off its pin."""
    problem = check(model_id, pins)
    if problem:
        raise RuntimeError(problem)


def harden_offline() -> dict[str, str]:
    """Default this process to OFFLINE hub resolution. Returns the vars it actually set.

    ``check`` above DETECTS a moved pointer; this PREVENTS this process from being what moves it. A process
    that reaches the hub while ``main`` has advanced rewrites ``refs/main`` for every other process sharing
    the cache -- and the caches here are shared across concurrent sessions, so the damage is not confined
    to the run that caused it.

    ``src/environments/lib/runner.sh`` sets the same two variables, but the README invokes the
    entrypoints directly (``PYTHONPATH=src .venv/bin/python src/optimization/optimize.py ...``), which does
    not go through the launcher. Setting them here covers both paths from one place, so a caller
    that forgets -- or an entrypoint added later -- is still safe by default.

    Defaults only: an explicit ``HF_HUB_OFFLINE=0`` in the environment is preserved, so a
    deliberate fetch still works. Must be called BEFORE transformers/vLLM resolve anything.
    """
    set_now: dict[str, str] = {}
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(var) in (None, ""):
            os.environ[var] = "1"
            set_now[var] = "1"
    return set_now


def main(argv: list[str]) -> int:
    pins = load_pins()
    wanted = argv or sorted(pins)
    problems = [p for p in (check(m, pins) for m in wanted) if p]
    if problems:
        print(f"FATAL: {len(problems)} pinned repo(s) have drifted:\n", file=sys.stderr)
        for p in problems:
            print(f"  - {p}\n", file=sys.stderr)
        return 1
    checked = [m for m in wanted if m in pins]
    skipped = [m for m in wanted if m not in pins]
    print(f"hf pins OK: {len(checked)} repo(s) at their pinned revision"
          + (f" ({len(skipped)} unpinned, not checked: {', '.join(skipped)})" if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
