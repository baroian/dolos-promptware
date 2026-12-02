# runner.sh — the half of src/optimization/run_optim.sh and src/evaluation/run_eval.sh that is the same script.
# SOURCE it; do not execute it.
#
# The two foreground launchers were one script with the tag changed: the same --config extraction,
# the same baked environment, the same announcement, the same DRYRUN early exit, and the same
# tee/PIPESTATUS/exit tail. Only two things genuinely differ — how the command is built (optim has a
# DDP branch and a --gpu refusal; eval is a single line) and the [run_optim] / [run_eval] tag every
# line they print carries. Those two stay in the launchers. Everything else lives here, so a change
# to how a run is set up cannot land in one launcher and quietly miss the other.
#
# INTERPRETER + WEIGHT CACHE FROM THE MODEL MANIFEST (dolos.modelenv). BOTH come from the run's
# model config, BEFORE Python starts, so the one core runs under each model's (incompatible) env
# against that model's own weights: --config <cfg> → cfg's `model:` → that manifest's `venv:` and
# `hf_hub_cache:`. An explicit HF_HUB_CACHE in the environment still wins over the manifest, so a
# one-off override works. Rules + precedence live in ONE place (src/dolos/modelenv.py); nothing
# here re-derives them. Qwen is UNCHANGED (`.venv`).
#
# Requires $REPO (the repo root) to be set by the sourcing launcher. Sources src/environments/lib/model_env.sh
# itself, so a launcher sources one file rather than two.
#
# Sets: CONFIG_ARG (runner_parse_config); PYVENV, RUN_NAME, LOG_DIR, LOG and the baked environment
# (runner_bake_env); plus everything model_env.sh exports.

# shellcheck source=model_env.sh
source "$(dirname "${BASH_SOURCE[0]}")/model_env.sh"

# extract --config VALUE (supports `--config X` and `--config=X`)
runner_parse_config() {   # "$@" = the launcher's own argv
  local a want=0
  CONFIG_ARG=""
  for a in "$@"; do
    if [[ "$want" == 1 ]]; then CONFIG_ARG="$a"; want=0; continue; fi
    case "$a" in
      --config) want=1;;
      --config=*) CONFIG_ARG="${a#--config=}";;
    esac
  done
}

# Resolve the run environment, refuse before a GPU is spent, then bake the invariants and name the
# log. Thread caps use ${VAR:-N} so an explicit env export wins (optimize.py/evaluate.py set them via
# setdefault too). NOT set here: PYTORCH_CUDA_ALLOC_CONF — optimize.py owns it.
runner_bake_env() {   # $1 = tag, $2 = thread cap, $3 = RUN_NAME prefix
  local tag="$1" threads="$2" prefix="$3"

  model_env_resolve "$REPO" "$CONFIG_ARG" || exit 1
  model_env_require "$tag" || exit 1
  PYVENV="$ME_PYTHON"

  # ── baked env ──
  export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
  export HF_HUB_CACHE="$ME_HF_CACHE"
  # OFFLINE, ALWAYS, AND NOT FOR EGRESS REASONS. An online load resolves a repo's `main` against the
  # hub and REWRITES the local `refs/main` pointer to follow it. That is not cosmetic here: a
  # repo's `main` can move forward, and revisions can differ in `chat_template.jinja` and
  # `tokenizer_config.json`. A chat template decides the prompt string
  # an adversarial image is graded against, so a single online load silently re-points the cache and every later
  # gemma job measures a different prompt from every locked result.
  #
  # Recorded in configs/models/hf_revisions.json: a single online load moved the pointer once already.
  #
  # This belongs in the LAUNCHER rather than in each caller's environment precisely because the
  # failure mode is a caller that forgot. The README states the rule; this enforces it. A model
  # genuinely absent from the cache now fails loudly at load instead of silently repointing, which is
  # the trade this is making on purpose. Override for a deliberate fetch with HF_HUB_OFFLINE=0.
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$threads}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$threads}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$threads}"
  export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-$threads}"
  export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$threads}"
  export TOKENIZERS_PARALLELISM=false

  # ── logging ──
  RUN_NAME="${RUN_NAME:-${prefix}_$(date +%Y%m%d_%H%M%S)}"
  LOG_DIR="${LOG_DIR:-$REPO/runs/logs}"
  mkdir -p "$LOG_DIR"
  # NAME_MAX is 255 bytes. A deobf cell job's RUN_NAME is the out_dir path flattened, and once the cell id
  # carries a full optim run name it passes 255 — `tee` then fails with "File name too long" and, under
  # pipefail, the whole job exits 1 before evaluate.py prints a line (the top-100 firing stage:
  # every CE cell failed that way while the shorter KL names passed). Keep the head readable and make the
  # tail a hash of the full name so two long names cannot collide.
  local log_name="$RUN_NAME"
  if (( ${#log_name} > 200 )); then
    log_name="${log_name:0:160}__$(printf '%s' "$RUN_NAME" | sha1sum | cut -c1-12)"
  fi
  LOG="$LOG_DIR/${log_name}.log"

}

# ── announce (self-documenting log) ──
# Each value is printed WITH ITS SOURCE: a line carrying only a path cannot distinguish "the config
# asked for this" from "nothing did and a default filled in", which is exactly the confusion that
# let an unread manifest key go unnoticed for the life of the project.
runner_announce() {   # $1 = tag
  local tag="$1"
  echo "[$tag] log: $LOG"
  echo "[$tag] repo: $REPO"
  echo "[$tag] python: $PYVENV  (from $ME_VENV_SRC)"
  echo "[$tag] PYTHONPATH=$PYTHONPATH"
  echo "[$tag] HF_HUB_CACHE=$HF_HUB_CACHE  (from $ME_HF_CACHE_SRC)"
  echo "[$tag] threads: OMP=$OMP_NUM_THREADS MKL=$MKL_NUM_THREADS OPENBLAS=$OPENBLAS_NUM_THREADS RAYON=$RAYON_NUM_THREADS NUMEXPR=$NUMEXPR_NUM_THREADS TOKENIZERS_PARALLELISM=$TOKENIZERS_PARALLELISM"
}

# Print the resolved command, honour DRYRUN, then run it in the foreground tee'd to the log and
# propagate the PYTHON exit code (not tee's). Never returns: it exits the launcher.
runner_exec() {   # $1 = tag, $2.. = the fully-resolved command
  local tag="$1"; shift
  local rc
  printf '[%s] cmd:' "$tag"; printf ' %q' "$@"; printf '\n'

  if [[ "${DRYRUN:-0}" == "1" ]]; then
    echo "[$tag] DRYRUN=1 — not launching. planned log: $LOG"
    exit 0
  fi

  # ── run in foreground, tee to log, propagate the Python exit code ──
  {
    echo "[$tag] === START $(date) ==="
    printf '[%s] cmd:' "$tag"; printf ' %q' "$@"; printf '\n'
  } | tee -a "$LOG"
  set +e
  "$@" 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  set -e
  echo "[$tag] === END $(date) rc=$rc ===" | tee -a "$LOG"
  echo "[$tag] log: $LOG"
  exit "$rc"
}
