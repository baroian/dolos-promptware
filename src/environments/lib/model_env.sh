# model_env.sh — the shell face of dolos.modelenv. SOURCE it; do not execute it.
#
# One resolver, one set of rules: which interpreter this run needs, and where its weights live. Both
# are declared on the run config's model manifest (`venv:`, `hf_hub_cache:`), and both are resolved here, once.
#
# This file deliberately does NOT re-implement the resolution in awk: it shells out to `python -m dolos.modelenv --shell`, using the repo's OWN frozen .venv as
# a bootstrap interpreter. That venv is in-tree and is already the launchers' default target, so
# requiring it to READ a config costs nothing a run did not already need; the resolved (possibly
# port) interpreter is what actually executes the job.
#
# Usage:
#   source "$REPO/src/environments/lib/model_env.sh"
#   model_env_resolve "$REPO" "$CONFIG_ARG"     # sets ME_PYTHON / ME_HF_CACHE / ME_*_SRC
#   model_env_require                            # FATALs on a missing interpreter or cache dir
#   model_env_check_pin "$REPO"                  # re-checks the manifest's hf_id: against its pin
#
# Sets (all exported into the sourcing shell):
#   ME_CONFIG ME_MANIFEST ME_MANIFEST_SRC ME_VENV ME_PYTHON ME_VENV_SRC ME_HF_CACHE ME_HF_CACHE_SRC
#   ME_HF_ID
#
# Env knobs: ALLOW_MISSING_HF_CACHE=1 downgrades the missing-cache refusal to a warning (the first
#   download on a fresh host is the only legitimate case).

model_env_resolve() {   # $1 = repo root, $2 = run config path or "" (absolute or repo-relative)
  local repo="$1" cfg="${2:-}"
  if [[ -n "$cfg" ]]; then
    _model_env_call "$repo" "$cfg" --config "$cfg"
  else
    _model_env_call "$repo" "<no --config>"
  fi
}

# For the callers that are handed a MODEL MANIFEST directly rather than a run config that names one
# — `src/evaluation/run_eval.sh` takes configs/models/<model>.yaml as its first argument. Same
# rules, same precedence; only the first hop differs, and the caller says which kind of file it
# holds rather than this file guessing (dolos.modelenv.resolve_manifest).
model_env_resolve_manifest() {   # $1 = repo root, $2 = model manifest path
  _model_env_call "$1" "$2" --manifest "$2"
}

_model_env_call() {     # $1 = repo root, $2 = label for the failure message, $3.. = modelenv argv
  local repo="$1" label="$2"; shift 2
  local boot="$repo/.venv/bin/python"
  if [[ ! -x "$boot" ]]; then
    echo "FATAL: bootstrap interpreter not found/executable: $boot" >&2
    echo "       It is only used to READ this run's model manifest (dolos.modelenv); the job then" >&2
    echo "       runs on whatever venv: that manifest declares. Check the .venv symlink." >&2
    return 1
  fi
  local out rc
  out="$(PYTHONPATH="$repo/src" "$boot" -m dolos.modelenv --shell "$@" 2>&1)"; rc=$?
  if [[ "$rc" -ne 0 ]]; then
    echo "FATAL: could not resolve the run environment from ${label}:" >&2
    echo "$out" >&2
    return 1
  fi
  eval "$out"
  export ME_CONFIG ME_MANIFEST ME_MANIFEST_SRC ME_VENV ME_PYTHON ME_VENV_SRC ME_HF_CACHE ME_HF_CACHE_SRC
  export ME_HF_ID
}

# Refuse BEFORE the job starts. Both refusals belong here, at the last point that still knows WHERE
# each value came from: an absent cache otherwise surfaces deep inside from_pretrained, one
# allocation later, as an error that names neither the cache nor the config that chose it.
model_env_require() {
  local tag="${1:-model_env}"
  if [[ ! -x "$ME_PYTHON" ]]; then
    echo "FATAL: interpreter not found/executable: $ME_PYTHON" >&2
    echo "       (resolved via $ME_VENV_SRC)" >&2
    return 1
  fi
  if [[ ! -d "$ME_HF_CACHE" ]]; then
    if [[ "${ALLOW_MISSING_HF_CACHE:-0}" == "1" ]]; then
      echo "WARN: [$tag] HF hub cache does not exist: $ME_HF_CACHE (resolved via $ME_HF_CACHE_SRC)." >&2
      echo "WARN: ALLOW_MISSING_HF_CACHE=1 — proceeding; weights will be downloaded or the load will fail." >&2
    else
      echo "FATAL: HF hub cache does not exist: $ME_HF_CACHE" >&2
      echo "       (resolved via $ME_HF_CACHE_SRC)" >&2
      echo "       A wrong cache does not fail here, it fails inside from_pretrained with an error" >&2
      echo "       that names neither the cache nor the config. Declare hf_hub_cache: on the model" >&2
      echo "       manifest, or export HF_HUB_CACHE, or set ALLOW_MISSING_HF_CACHE=1 to proceed." >&2
      return 1
    fi
  fi
}

# The model must still be at its pinned HF revision. A cache can be repointed by a stray online
# resolution while a long array drains, and the failure that causes lands at model load — after the
# whole queue wait. Cheap to re-check per task. See src/dolos/hfpins.py.
#
# The id comes from ME_HF_ID, i.e. from the SAME resolution that chose the cache being checked.
# Reading it with a second scrape of the same manifest is how the two come to disagree about which
# model this run is: a check that passes against a model the run does not load is not a check.
# A manifest that declares no hf_id: has nothing to pin, and is not an error.
model_env_check_pin() {   # $1 = repo root
  local repo="$1"
  [[ -n "${ME_HF_ID:-}" ]] || return 0
  PYTHONPATH="$repo/src" "$repo/.venv/bin/python" -m dolos.hfpins "$ME_HF_ID"
}
