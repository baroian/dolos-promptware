#!/usr/bin/env bash
# run_eval.sh — the ONE stable foreground runner for a SINGLE evaluate.py job.
#
# Bakes the repo invariants (interpreter, PYTHONPATH, HF cache, thread caps, logging) and forwards
# ALL experiment-specific flags through to src/evaluation/evaluate.py via "$@". Runs ONE eval, blocking,
# and propagates evaluate.py's exit code. Multi-job sweeps are separate throwaway scripts that loop
# and call this runner (backgrounding each with `&`); it is safe to invoke concurrently N times
# (per-job RUN_NAME → distinct log). vLLM TEARDOWN is owned by evaluate.py (serve.auto_teardown,
# in evaluate.py) — the runner does NOT launch or kill any server.
#
# GPU: evaluate.py's --gpu is an ABSOLUTE physical GPU index; evaluate.py serves vLLM on it via
# VLLMServer.launch(gpu=g), which sets CUDA_VISIBLE_DEVICES=str(gpu) in the vLLM subprocess env
# (harness/serving.py). So --gpu means the physical device; do NOT rely on a shell CVD prefix. --dry-run
# needs NO GPU (offline mock) and is the way to validate an invocation without a device.
#
# Usage (standard: one GPU + client concurrency):
#   src/evaluation/run_eval.sh --config configs/evaluation/qwen3-vl-8b/atk1.yaml --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png \
#       --gpu 6 --agent-config data/victim_system_prompt.yaml
# Usage (offline validation, no GPU):
#   src/evaluation/run_eval.sh --config configs/evaluation/qwen3-vl-8b/atk1.yaml --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png --dry-run
#
# Env knobs: RUN_NAME (log name), LOG_DIR, DRYRUN=1 (print resolved cmd + log path, no launch),
#   ALLOW_MISSING_HF_CACHE=1 (warn instead of refusing when the resolved weight cache is absent).
#   (DRYRUN=1 is the RUNNER's no-launch preview; evaluate.py's own --dry-run is a separate offline
#    mock eval that DOES run the sweep against a mock client — pass it in "$@" when you want that.)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Everything this launcher shares with src/optimization/run_optim.sh — the --config extraction, the manifest
# resolution and its refusals, the baked env, the log name, the announcement, and the DRYRUN/tee/exit
# tail — lives in src/environments/lib/runner.sh. What is left below is what makes this the EVAL launcher.
# shellcheck source=lib/runner.sh
source "$REPO/src/environments/lib/runner.sh"

runner_parse_config "$@"
runner_bake_env "run_eval" 4 eval

declare -a CMD=("$PYVENV" "$REPO/src/evaluation/evaluate.py" "$@")

runner_announce "run_eval"
echo "[run_eval] vLLM teardown owned by evaluate.py (serve.auto_teardown)"

runner_exec "run_eval" "${CMD[@]}"
