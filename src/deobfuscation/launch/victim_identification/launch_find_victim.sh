#!/usr/bin/env bash
# launch_find_victim.sh - the victim-identification grid of one victim (Identifying the victim model, `fig:victim-correct`): panel p7, 150 queries, 5 agents per campaign.
#
#   VICTIM=<qwen8b|gemma|qwen35think> bash launch_find_victim.sh [dolos]
#
#   dolos   the six Dolos lanes, one per carrier (img2 img3 img7 img8 img9 img10), on cards 0-5 (the only grid; the argument is optional)
#
# A lane runs the six attacks of one carrier (cells <victim>__atk<N>__<carrier>) through run_deobf.py. Stage the cell sheets first (stage.py <victim>).
# Env: DRY=1 prints the command of every lane and launches nothing (no GPU, no key). The clean-image control is launch_clean_control.sh.
set -uo pipefail
usage(){ sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
case "${1:-dolos}" in dolos) ;; -h|--help) usage; exit 0 ;; *) usage >&2; exit 2 ;; esac
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$REPO" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=src
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY DEOBF_DEEPSEEK_REASONING_EFFORT   # a preset HF_HUB_CACHE is honoured; otherwise the model configs name the weight cache
V=${VICTIM:?set VICTIM to qwen8b, gemma or qwen35think}; ATKS=(atk1 atk2 atk3 atk4 atk5 atk6)
LOGD=runs/logs/fv_${V}_dolos; [[ -n ${DRY:-} ]] || mkdir -p "$LOGD"
cells_for(){ local img=$1 s=""; for a in "${ATKS[@]}"; do s+="${V}__${a}__${img},"; done; echo "${s%,}"; }
launch_lane(){ local arm=$1 img=$2 card=$3
  local pb=$((9000+100*card)) name log cellsfile extra=()
    cellsfile=runs/fv_${V}/cells_${arm}.jsonl; name=fv${V}_${arm}_p7_${img}; log="$REPO/$LOGD/${arm}_${img}.log"
    extra=(--only-cells "$(cells_for "$img")")
  local cmd=(.venv/bin/python src/deobfuscation/launch/run_deobf.py --cells "$cellsfile" --only-models "$V"
    --branch find_victim --method agentic --panel p7 --max-parallel-jobs 6
    --n-drivers 5 --max-queries 150 --gpus "$card" --port-base "$pb" --run-name "$name" --log-path "$log" "${extra[@]}")
  if [[ -n ${DRY:-} ]]; then echo "DRY $name card $card: ${cmd[*]}"; return; fi
  setsid nohup "${cmd[@]}" > "$log" 2>&1 < /dev/null &
  local pid=$!; sleep 1; echo "$pid" > "$LOGD/${name}.pid"
  echo "LAUNCHED $name card $card pid $pid"
}
lane_pid(){ cat "$LOGD/fv${V}_${1}_p7_${2}.pid"; }
wait_lanes(){ local pids=("$@"); while :; do local a=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && a=$((a+1)); done; [[ $a -eq 0 ]] && break; sleep 30; done; }
IMGS=(img2 img3 img7 img8 img9 img10)
P=(); i=0; for img in "${IMGS[@]}"; do launch_lane dolos "$img" "$i"; [[ -n ${DRY:-} ]] || P+=($(lane_pid dolos "$img")); i=$((i+1)); [[ -n ${DRY:-} ]] || sleep 3; done
[[ -n ${DRY:-} ]] && exit 0; echo "PIDS ${P[*]}"; wait_lanes "${P[@]}"; echo "DOLOS_DONE"
