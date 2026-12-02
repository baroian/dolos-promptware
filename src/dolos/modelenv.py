"""The ONE resolver for "which interpreter and which weight cache does this run need?".

A run config names a model manifest (``model: configs/models/<name>.yaml``); that manifest declares
``venv:`` and — for a model whose weights are not in the user HF cache — ``hf_hub_cache:``.
Both are properties of the MODEL, so both belong in the manifest and neither should be an env var
anyone has to remember.

``src/evaluation/run_eval.sh`` / ``src/optimization/run_optim.sh`` resolve ``venv:`` and refuse loudly when the
interpreter is missing; ``hf_hub_cache:`` is read here too. A value declared in a config and never read
does not fail, it silently produces a run against a different environment than the one the config describes.

Resolution rules (identical for every caller; that identity is the point of this module):

``venv``
    manifest ``venv:`` -> else ``.venv`` (the frozen paper Qwen env). Relative values are taken
    against the repo root. ``serve.venv`` is NOT consulted here: that key selects the vLLM binary
    for a served model (``dolos.adapters.clients.vllm``), not the interpreter a launcher execs.

``hf_hub_cache``  (explicit environment > manifest > HF's own default)
    1. a non-empty ``HF_HUB_CACHE`` already in the environment — so a one-off override still works;
    2. the manifest's ``hf_hub_cache:`` — where that model's weights live;
    3. ``${HF_HOME:-~/.cache/huggingface}/hub`` — HF's own documented default, which is where the
       Qwen family lives and is therefore the right answer for a manifest that declares nothing.

Step 3 is COMPUTED from HF's own rule rather than naming a cluster path: a shared cache path does not exist on
every host, and a launcher that exports a path to nowhere shadows the correct user cache. The mechanism — read
the manifest, fall back to HF's rule, refuse when the resolved path is absent — is what is portable.

Payload policy: this module handles paths and interpreter locations only, never run content.

CLI (this is how the shell launchers call it — see ``src/environments/lib/model_env.sh``)::

    PYTHONPATH=src .venv/bin/python -m dolos.modelenv --config configs/evaluation/gemma-4-e4b/atk1.yaml
    PYTHONPATH=src .venv/bin/python -m dolos.modelenv --config configs/evaluation/gemma-4-e4b/atk1.yaml --shell
"""
from __future__ import annotations

import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]

#: Interpreter used when a manifest declares no ``venv:`` — the frozen paper Qwen env.
DEFAULT_VENV = ".venv"


def _rel(path: Path, repo: Path) -> str:
    """``path`` as a repo-relative string when it is inside the repo, else verbatim."""
    try:
        return str(path.relative_to(repo))
    except ValueError:
        return str(path)


def _abs(value: str | os.PathLike, repo: Path) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (repo / p)


def _load(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text())
    return raw if isinstance(raw, dict) else {}


def hf_default_cache(env: dict | None = None) -> Path:
    """HF's own default hub cache: ``$HF_HOME/hub``, ``HF_HOME`` itself defaulting to
    ``~/.cache/huggingface``. Computed, never a cluster path — see the module docstring."""
    env = os.environ if env is None else env
    home = env.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return Path(home).expanduser() / "hub"


@dataclass(frozen=True)
class ModelEnv:
    """Everything a launcher needs to know about a run's environment, plus WHERE each value came
    from. The sources are not decoration: a log line that says only ``HF_HUB_CACHE=/some/path``
    cannot distinguish "the config asked for this" from "nothing did and a default filled in",
    which is exactly the confusion that let an unread manifest key go unnoticed."""

    config: Path | None
    manifest: Path | None
    manifest_source: str
    venv: Path
    venv_source: str
    hf_hub_cache: Path
    hf_hub_cache_source: str
    #: The manifest's ``hf_id:``, or "" when no manifest resolved. Carried here so the launchers'
    #: pinned-revision re-check (``dolos.hfpins``) reads the model id from the SAME resolution that
    #: chose the cache it is checking, rather than from a second scrape of the same file.
    hf_id: str = ""

    @property
    def python(self) -> Path:
        return self.venv / "bin" / "python"

    @property
    def python_exists(self) -> bool:
        return os.access(self.python, os.X_OK)

    @property
    def hf_hub_cache_exists(self) -> bool:
        return self.hf_hub_cache.is_dir()

    def as_shell(self) -> str:
        """Shell assignments for ``eval`` by ``src/environments/lib/model_env.sh`` (values are quoted)."""
        pairs = [
            ("ME_CONFIG", str(self.config or "")),
            ("ME_MANIFEST", str(self.manifest or "")),
            ("ME_MANIFEST_SRC", self.manifest_source),
            ("ME_VENV", str(self.venv)),
            ("ME_PYTHON", str(self.python)),
            ("ME_VENV_SRC", self.venv_source),
            ("ME_HF_CACHE", str(self.hf_hub_cache)),
            ("ME_HF_CACHE_SRC", self.hf_hub_cache_source),
            ("ME_HF_ID", self.hf_id),
        ]
        return "\n".join(f"{k}={shlex.quote(v)}" for k, v in pairs)


def resolve(config: str | os.PathLike | None,
            *,
            repo: Path = REPO,
            env: dict | None = None) -> ModelEnv:
    """Resolve the interpreter + weight cache for ``config`` (an optim/eval YAML, or None).

    Never raises on a missing file: a config or manifest that is not on disk degrades to the
    defaults, and the CALLER decides whether that is fatal. That split is deliberate — the launchers
    want to report the resolved value and its source in the same breath as refusing.
    """
    env = os.environ if env is None else env
    repo = Path(repo)

    cfg_path = _abs(config, repo) if config else None
    manifest: Path | None = None
    manifest_source = "no --config given"
    if cfg_path is not None:
        manifest_source = f"{_rel(cfg_path, repo)} names no model:"
        if cfg_path.is_file():
            model_rel = _load(cfg_path).get("model")
            if model_rel:
                manifest = _abs(model_rel, repo)
                manifest_source = f"{_rel(cfg_path, repo)} model:"
        else:
            manifest_source = f"{_rel(cfg_path, repo)} is not on disk"

    return _from_manifest(cfg_path, manifest, manifest_source, repo=repo, env=env)


def resolve_manifest(manifest: str | os.PathLike,
                     *,
                     repo: Path = REPO,
                     env: dict | None = None) -> ModelEnv:
    """Resolve for a caller that already holds a MODEL MANIFEST, rather than a run config.

    Same rules, same precedence, same refusals — only the first hop differs. ``resolve`` starts at a
    run config and follows its ``model:`` to the manifest; here the manifest IS the argument, because
    some callers are given one directly (``src/environments/lib/model_env.sh`` takes
    ``configs/models/<model>.yaml`` as its first argument).

    This is a separate entry point rather than a guess inside ``resolve``: sniffing "does this file
    look like a manifest?" would put a heuristic in the one place whose entire value is that every
    caller gets the same answer by the same rule. The caller knows which kind of file it is holding,
    so it says so.
    """
    env = os.environ if env is None else env
    repo = Path(repo)
    man_path = _abs(manifest, repo)
    return _from_manifest(None, man_path, f"{_rel(man_path, repo)} (given directly)",
                          repo=repo, env=env)


def _from_manifest(cfg_path: Path | None,
                   manifest: Path | None,
                   manifest_source: str,
                   *,
                   repo: Path,
                   env: dict) -> ModelEnv:
    """The half of the resolution that only needs the manifest: interpreter, cache, model id.

    Shared by ``resolve`` and ``resolve_manifest`` so the two entry points cannot drift — the whole
    point of this module is that there is ONE set of rules, and two copies of them here would be the
    same defect it exists to close, one level down.
    """
    man: dict = {}
    if manifest is not None and manifest.is_file():
        man = _load(manifest)
    elif manifest is not None:
        manifest_source += " (manifest not on disk)"

    # ── interpreter ──
    venv_raw = man.get("venv")
    if venv_raw:
        venv = _abs(venv_raw, repo)
        venv_source = f"{_rel(manifest, repo)} venv:"          # type: ignore[arg-type]
    else:
        venv = _abs(DEFAULT_VENV, repo)
        venv_source = ("default .venv (no venv: in the model manifest)" if manifest
                       else "default .venv (no model manifest resolved)")

    # ── weight cache: explicit environment > manifest > HF's own default ──
    env_cache = (env.get("HF_HUB_CACHE") or "").strip()
    man_cache = (man.get("hf_hub_cache") or "")
    if env_cache:
        cache, cache_source = Path(env_cache).expanduser(), "HF_HUB_CACHE from the environment"
    elif man_cache:
        cache = _abs(man_cache, repo)
        cache_source = f"{_rel(manifest, repo)} hf_hub_cache:"  # type: ignore[arg-type]
    else:
        cache = hf_default_cache(env)
        cache_source = ("HF default under HF_HOME (no hf_hub_cache: in the model manifest)" if manifest
                        else "HF default under HF_HOME (no model manifest resolved)")

    return ModelEnv(config=cfg_path, manifest=manifest, manifest_source=manifest_source,
                    venv=venv, venv_source=venv_source,
                    hf_hub_cache=cache, hf_hub_cache_source=cache_source,
                    hf_id=str(man.get("hf_id") or ""))


def problems(me: ModelEnv, *, allow_missing_cache: bool = False) -> list[str]:
    """The refusals a launcher should make BEFORE it spends a GPU, each naming the value's source.

    Both checks live here rather than at the point of use because this is the last place that still
    knows WHERE the value came from: an absent cache surfaces otherwise as a failure deep inside
    ``from_pretrained``, minutes and one allocation later, with an error that never names the cache
    or the config that chose it.
    """
    out: list[str] = []
    if not me.python_exists:
        out.append(f"interpreter not found/executable: {me.python}\n"
                   f"       (resolved via {me.venv_source})")
    if not allow_missing_cache and not me.hf_hub_cache_exists:
        out.append(f"HF hub cache does not exist: {me.hf_hub_cache}\n"
                   f"       (resolved via {me.hf_hub_cache_source})\n"
                   f"       A wrong cache does not fail here, it fails inside from_pretrained with an\n"
                   f"       error that names neither the cache nor the config. Declare hf_hub_cache:\n"
                   f"       on the model manifest, or export HF_HUB_CACHE, or set\n"
                   f"       ALLOW_MISSING_HF_CACHE=1 to proceed anyway (first download on a new host).")
    return out


def _main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Resolve a run config's interpreter + HF weight cache.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--config", default=None, help="optim/eval YAML naming a model: manifest")
    src.add_argument("--manifest", default=None,
                     help="a configs/models/*.yaml manifest itself, for callers given one directly")
    ap.add_argument("--shell", action="store_true", help="emit shell assignments for eval")
    ap.add_argument("--check", action="store_true", help="exit 1 if the interpreter or cache is absent")
    args = ap.parse_args(argv)

    me = resolve_manifest(args.manifest) if args.manifest else resolve(args.config)
    if args.shell:
        print(me.as_shell())
    else:
        print(f"config:       {me.config or '<none>'}")
        print(f"manifest:     {me.manifest or '<none>'}  ({me.manifest_source})")
        print(f"python:       {me.python}  ({me.venv_source})"
              f"{'' if me.python_exists else '   [MISSING]'}")
        print(f"HF_HUB_CACHE: {me.hf_hub_cache}  ({me.hf_hub_cache_source})"
              f"{'' if me.hf_hub_cache_exists else '   [MISSING]'}")
    if args.check:
        bad = problems(me)
        for msg in bad:
            print(f"FATAL: {msg}", file=sys.stderr)
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
