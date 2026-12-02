#!/usr/bin/env bash
# run_optim.sh — the ONE stable foreground runner for a SINGLE optimize.py job.
#
# Bakes the repo invariants (interpreter, PYTHONPATH, HF cache, thread caps, logging) and
# forwards ALL experiment-specific flags through to src/optimization/optimize.py via "$@". It runs ONE
# job, blocking, and propagates optimize.py's exit code. Multi-job sweeps are separate throwaway
# scripts that loop and call this runner, backgrounding each with `&`; the runner is therefore
# safe to invoke concurrently N times (per-job RUN_NAME → distinct log; DDP_PORT → distinct rdzv).
#
# GPU pinning:
#   * SINGLE-GPU (default): optimize.py's single-GPU path does
#         os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)   # HARD override, default 0
#     (optimize.py:160-161). A shell `CUDA_VISIBLE_DEVICES=N` prefix is therefore IGNORED — the
#     device MUST be pinned with `--gpu N` in "$@". If --gpu is absent this runner HARD-ERRORS
#     (set ALLOW_MISSING_GPU=1 to instead warn and let it land on GPU 0).
#   * DDP (DDP_NPROC>1): optimize.py detects DDP via `--distributed` + WORLD_SIZE>1 and each rank
#     picks its device from LOCAL_RANK, reading the launch env's CUDA_VISIBLE_DEVICES (which this
#     runner sets to $DDP_GPUS). --gpu is meaningless/harmful here and is REFUSED.
#
# NOT set here: PYTORCH_CUDA_ALLOC_CONF (optimize.py owns it via setdefault, optimize.py:165).
# Thread caps use ${VAR:-4} so an explicit env export wins (optimize.py sets them via setdefault too).
#
# Usage (single-GPU):
#   src/optimization/run_optim.sh --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --gpu 6 --trigger-mode replace \
#       --image data/carriers/main/img2.png --batch-per-step 24 --micro-batch 12
# Usage (DDP2 across GPUs 4,5):
#   DDP_NPROC=2 DDP_GPUS=4,5 DDP_PORT=29511 src/optimization/run_optim.sh \
#       --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --batch-per-step 24 --micro-batch 12 --trigger-mode replace
#   NOTE: in DDP, --batch-per-step is the GLOBAL pairs/step (sharded across ranks).
#
# Env knobs: RUN_NAME (log name / rdzv-id), LOG_DIR, DRYRUN=1 (print resolved cmd + log path, no
#   launch), DDP_NPROC / DDP_GPUS / DDP_PORT, ALLOW_MISSING_GPU=1,
#   ALLOW_MISSING_HF_CACHE=1 (warn instead of refusing when the resolved weight cache is absent).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Everything this launcher shares with src/evaluation/run_eval.sh — the --config extraction, the manifest
# resolution and its refusals, the baked env, the log name, the announcement, and the DRYRUN/tee/exit
# tail — lives in src/environments/lib/runner.sh. What is left below is what makes this the OPTIM launcher:
# the DDP/single-GPU command build and its --gpu rules.
# shellcheck source=lib/runner.sh
source "$REPO/src/environments/lib/runner.sh"

runner_parse_config "$@"
runner_bake_env "run_optim" 4 optim

DDP_NPROC="${DDP_NPROC:-1}"

# ── build the fully-resolved command ──
declare -a CMD
if [[ "$DDP_NPROC" -gt 1 ]]; then
  # DDP path: --gpu is refused; CUDA_VISIBLE_DEVICES=$DDP_GPUS is the launch-env visible set that
  # optimize.py's ranks read via LOCAL_RANK. rdzv-id defaults to RUN_NAME (override DDP_PORT per
  # concurrent sweep job to avoid rendezvous-port collisions).
  for a in "$@"; do
    if [[ "$a" == "--gpu" ]]; then
      echo "FATAL: --gpu is meaningless in DDP mode (DDP_NPROC=$DDP_NPROC); ranks pick their device" >&2
      echo "       from LOCAL_RANK. Set DDP_GPUS='g0,g1,...' instead and drop --gpu." >&2
      exit 2
    fi
  done
  if [[ -z "${DDP_GPUS:-}" ]]; then
    echo "FATAL: DDP mode (DDP_NPROC=$DDP_NPROC) requires DDP_GPUS, e.g. DDP_GPUS=4,5" >&2
    exit 2
  fi
  DDP_PORT="${DDP_PORT:-29500}"
  export CUDA_VISIBLE_DEVICES="$DDP_GPUS"
  CMD=("$PYVENV" -m torch.distributed.run
       --nnodes=1 --nproc_per_node="$DDP_NPROC"
       --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:$DDP_PORT" --rdzv-id="$RUN_NAME"
       "$REPO/src/optimization/optimize.py" --distributed "$@")
else
  # Single-GPU path: require --gpu for correct pinning (shell CVD is ignored by optimize.py).
  has_gpu=0
  for a in "$@"; do [[ "$a" == "--gpu" ]] && has_gpu=1 && break; done
  if [[ "$has_gpu" -eq 0 ]]; then
    if [[ "${ALLOW_MISSING_GPU:-0}" == "1" ]]; then
      echo "WARN: no --gpu passed; optimize.py will pin CUDA_VISIBLE_DEVICES=0 (its default)." >&2
      echo "WARN: a shell CUDA_VISIBLE_DEVICES prefix does NOT work here — this job lands on GPU 0." >&2
    else
      echo "FATAL: single-GPU run requires an explicit '--gpu N'. optimize.py hard-sets" >&2
      echo "       CUDA_VISIBLE_DEVICES=str(--gpu) (default 0), so a shell CVD prefix is IGNORED;" >&2
      echo "       without --gpu, concurrent jobs collapse onto GPU 0." >&2
      echo "       Pass --gpu N (use --gpu 0 to deliberately target GPU 0), or set ALLOW_MISSING_GPU=1." >&2
      exit 2
    fi
  fi
  CMD=("$PYVENV" "$REPO/src/optimization/optimize.py" "$@")
fi

runner_announce "run_optim"
if [[ "$DDP_NPROC" -gt 1 ]]; then
  echo "[run_optim] mode: DDP nproc=$DDP_NPROC CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES rdzv=127.0.0.1:${DDP_PORT} id=$RUN_NAME (--batch-per-step is GLOBAL)"
else
  echo "[run_optim] mode: single-GPU (device pinned by --gpu in argv)"
fi

runner_exec "run_optim" "${CMD[@]}"
