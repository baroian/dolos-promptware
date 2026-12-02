#!/usr/bin/env bash
# Create the interpreters used by the code release, from exact pins.
#
# Run from the repository root:   bash src/environments/setup.sh [qwen3vl|gemma|qwen35|driver|all]   (default: all = the four main interpreters)
# Requires `uv` (https://docs.astral.sh/uv/). Network: public PyPI + the public PyTorch cu128 index only.
#
# The environment directory names below are the ones the model manifests (configs/models/*.yaml, key `venv:`)
# and the launch scripts look for, so do not rename them:
#   .venv            Qwen3-VL-8B victim (optimization, eval, vLLM serving)
#   .venv_gemma      Gemma-4-E4B victim
#   .venv_qwen35     Qwen3.5-9B victim
#   .venv_agents     analyst agents and judge (no torch)
#
# HARDWARE / DRIVER REQUIREMENT (the three GPU stacks are identical in torch):
#   torch 2.10.0+cu128, torchvision 0.25.0+cu128, torchaudio 2.10.0+cu128 (CUDA 12.8 wheels, bundled runtime).
#   A recent NVIDIA driver that supports CUDA >= 12.8 is needed (the paper runs used Hopper H200 GPUs). The torch wheels must stay +cu128:
#   a plain `pip install torch` pulls a CUDA-13 build that does not match the vLLM wheels pinned here.
#
# DO NOT RE-RESOLVE. Each lock is a complete freeze of a working environment and is installed with
# --no-deps so that no resolver can float torch, vllm, transformers, numpy or triton. Never run
# `uv pip install -U`, `uv sync`, or install extra packages into these environments afterwards.
#   - qwen35.lock.txt pins triton 3.7.1 although torch 2.10.0 declares triton==3.6.0; this is intentional
#     (flash-linear-attention needs it on Hopper), so `uv pip check` reports exactly that one conflict.
#   - Do not install `tilelang` into .venv_qwen35: flash-linear-attention silently prefers it when importable.
set -euo pipefail

case "${1:-all}" in
  all|qwen3vl|gemma|qwen35|driver) ;;
  -h|--help) echo "usage: bash src/environments/setup.sh [qwen3vl|gemma|qwen35|driver|all]   (default: all = the four main interpreters)"; exit 0 ;;
  *) echo "usage: bash src/environments/setup.sh [qwen3vl|gemma|qwen35|driver|all]   (unknown argument: $1)" >&2; exit 2 ;;
esac

PYTHON_VERSION="3.12.11"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

command -v uv >/dev/null || { echo "uv not found; install it first (https://docs.astral.sh/uv/)" >&2; exit 1; }

make_env() {  # $1 = environment directory (repo-relative), $2 = lock file, $3 = "gpu" | "cpu"
  local dir="$ROOT/$1" lock="$HERE/$2"
  echo "== $1  <-  $2"
  [ -e "$dir" ] && { echo "   $1 already exists; remove it first to rebuild" >&2; return 1; }
  uv venv --python "$PYTHON_VERSION" "$dir"
  if [ "$3" = "gpu" ]; then
    # +cu128 local-version wheels live on the PyTorch index; everything else comes from PyPI.
    uv pip install --python "$dir/bin/python" --no-deps -r "$lock" \
      --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match
  else
    uv pip install --python "$dir/bin/python" --no-deps -r "$lock"
  fi
}

which_env="${1:-all}"
case "$which_env" in all|qwen3vl) make_env .venv        qwen3vl.lock.txt gpu ;; esac
case "$which_env" in all|gemma)   make_env .venv_gemma  gemma.lock.txt   gpu ;; esac
case "$which_env" in all|qwen35)  make_env .venv_qwen35 qwen35.lock.txt  gpu ;; esac
case "$which_env" in all|driver)
  make_env .venv_agents driver.lock.txt cpu ;;
esac

echo "done. The repo package (dolos) is never pip-installed; run it as: PYTHONPATH=src .venv/bin/python ..."
