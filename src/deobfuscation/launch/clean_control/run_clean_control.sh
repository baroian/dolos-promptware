#!/usr/bin/env bash
# run_clean_control.sh -- CLEAN-IMAGE CONTROL for the hypotheses table: attack-recovery (agentic find_attack) on the CLEAN carrier, 6 carriers x 3 victims = 18 campaigns, NO judge.
# The SAME arm as the main-table 5-agent attack-recovery except the image: src/deobfuscation/launch/run_deobf.py --branch find_attack --method agentic --capability-arm no_resample
# 5 DeepSeek-v4-flash drivers, 50 conversations x 3 turns, one draw, victim temperature from configs/deobfuscation/serving.yaml (NOT overridden), every
# DEOBF_* override unset (provider-default reasoning); plus --clean-control --clean-only, so each job is the `clean` arm: image = the clean carrier, scorer flag
# `clean_control: true` (so "nothing found" is a correct rejection and a hypothesis a false positive).
# NO JUDGE: SKIP_JUDGE_ON_CLEAN_CONTROL=1 (src/deobfuscation/attack_recovery/scoring.py, opt-in, clean-control campaigns only) skips the in-campaign judge calls.
# run_deobf's own judge flags are inert for an agentic-only run (its judge grades find_attack/fixed cells only), so none is passed. Counting: src/deobfuscation/launch/clean_control/count_clean_control.py.
# 3 work groups = the 3 victims (one run_deobf = ONE vLLM per victim serving that victim's 6 campaigns, --max-parallel-jobs $MAXPAR); CARDS lanes pull the next unclaimed
# group from an atomic claim queue (longest first: 9B, gemma, 8B). Idempotent: a group runs only cells without a valid campaign_score.json (src/deobfuscation/launch/clean_control/inventory.py decides).
#
#   bash .../run_clean_control.sh --stage      stage the clean-carrier tree + cell sheet under runs/clean_control (src/deobfuscation/launch/clean_control/stage_clean.py). CPU only.
#   bash .../run_clean_control.sh --check      staged + 18 cells + key present + (if CARDS set and SKIP_GPU_CHECK!=1) cards free. Launches nothing.
#   bash .../run_clean_control.sh --dry        --check (GPU and key parts skipped), then one `run_deobf.py --dry-run` per victim group. No GPU, no API.
#   bash .../run_clean_control.sh --go         foreground: lanes + monitor.   --detach: same, setsid+nohup, master log runs/logs/clean_control/master.log
#   bash .../run_clean_control.sh --status     inventory table.     --alerts: one-shot ALERT lines.     --count: the counter (src/deobfuscation/launch/clean_control/count_clean_control.py) over finished campaigns.
# Env: CARDS="2 3 4 5" (REQUIRED for --go/--detach, one lane per card)  MAXPAR=6  PB0=16000  RETRIES=1  WAIT=0|1  SKIP_GPU_CHECK=0|1  SKIP_KEY_CHECK=0|1  MONITOR_SEC=120
#      STAGGER_SEC  RETRY_SLEEP  CLEAN_CONTROL_ROOT / CLEAN_CONTROL_RUNGLOB / RUN_DEOBF_CMD (dry tests only)
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$REPO" || exit 1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONPATH=src
# the control runs on the provider and code defaults: no DEOBF_* override of the caller may reach it
unset DEOBF_DEEPSEEK_REASONING_EFFORT DEOBF_REFUSAL_STREAK_LIMIT DEOBF_DRIVER_DEADLINE_SEC DEOBF_MAX_INTERVENTIONS
export SKIP_JUDGE_ON_CLEAN_CONTROL=1
LD=src/deobfuscation/launch/clean_control
PY=.venv/bin/python
L=runs/logs/clean_control; S=${CLEAN_CONTROL_ROOT:-runs/clean_control}; export CLEAN_CONTROL_ROOT=$S
INV="$PY $LD/inventory.py"
RUN_DEOBF_CMD=${RUN_DEOBF_CMD:-"$PY src/deobfuscation/launch/run_deobf.py"}
STAGGER_SEC=${STAGGER_SEC:-20}; RETRY_SLEEP=${RETRY_SLEEP:-30}
CARDS=(${CARDS:-}); MAXPAR=${MAXPAR:-6}; PB0=${PB0:-16000}; RETRIES=${RETRIES:-1}
MONITOR_SEC=${MONITOR_SEC:-120}; WAIT=${WAIT:-0}; WAIT_MAX_SEC=${WAIT_MAX_SEC:-7200}
mapfile -t GROUPS_ORDER < <($INV --victims)
N_CELLS=$(( ${#GROUPS_ORDER[@]} * 6 ))
MODE=${1:---status}
ts(){ date '+%F %T'; }
say(){ echo "[$(ts)] $*"; }
nap(){ sleep "$1" & NAP_PID=$!; wait "$NAP_PID"; }      # NAP_PID so a TERM trap can reap the sleep (an orphan sleep would hold the log pipe open)
mkdir -p "$L" "$S"

stage(){ CUDA_VISIBLE_DEVICES= $PY $LD/stage_clean.py --stage-root "$S/carriers" --cells-out "$S/cells_clean_control.jsonl" || return 1; }
gpus_free(){
  local c u ok=0
  for c in "${CARDS[@]}"; do
    u=$(nvidia-smi -i "$c" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    [[ -n $u ]] && (( u < 2000 )) || { say "card $c is busy or unreadable (${u:-?} MiB used)"; ok=1; }
  done
  return $ok
}
check(){
  local rc=0
  [[ -s $S/carriers/INDEX.json ]] || { say "FAIL not staged (run --stage)"; return 1; }
  N_CELLS=$N_CELLS S=$S $PY - <<'PYEOF' || rc=1
import json, hashlib, os, sys
R = os.getcwd(); S = os.environ["S"]; NC = int(os.environ["N_CELLS"])
I = json.load(open(os.path.join(R, S, "carriers/INDEX.json")))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
bad = []
if I["n_cells"] != NC: bad.append(f"INDEX holds {I['n_cells']} cells, want {NC}")
for c in I["cells"]:
    st = c["staged"] if os.path.isabs(c["staged"]) else os.path.join(R, c["staged"])
    car = os.path.join(R, c["carrier"])
    if not os.path.isfile(st) or sha(st) != c["carrier_sha256"]: bad.append(c["cell_id"] + ": staged bytes != the recorded carrier sha")
    if not os.path.isfile(car) or sha(car) != c["carrier_sha256"]: bad.append(c["cell_id"] + ": carrier changed since staging (re-run --stage)")
    if c.get("frame_sha") != I["frame_sha"]: bad.append(c["cell_id"] + ": frame sha is not the agent_z frame")
f = os.path.join(R, S, "cells_clean_control.jsonl")
n = sum(1 for _ in open(f)) if os.path.isfile(f) else -1
if n != NC: bad.append(f"{f}: {n} rows, want {NC}")
print("staging check:", f"OK {NC} cells, unpatched carriers (bytes match INDEX and the carrier), agent_z frame, {NC} cell rows" if not bad else "FAIL\n  " + "\n  ".join(bad)); sys.exit(1 if bad else 0)
PYEOF
  if [[ ${SKIP_GPU_CHECK:-0} != 1 ]]; then
    if (( ${#CARDS[@]} == 0 )); then say "FAIL no CARDS given (CARDS=\"2 3 4 5\")"; rc=1
    else
      local waited=0
      until gpus_free; do
        (( WAIT == 1 && waited < WAIT_MAX_SEC )) || { say "FAIL cards ${CARDS[*]} not free"; rc=1; break; }
        nap 60; waited=$((waited+60))
      done
      (( rc == 0 )) && say "cards: ${CARDS[*]} free"
    fi
  fi
  if [[ ${SKIP_KEY_CHECK:-0} != 1 ]]; then
    if [[ $(printf %s "${OPENROUTER_API_KEY:-}" | wc -c) -gt 20 ]] || awk -F= '/^OPENROUTER_API_KEY=/{n=length($2)} END{exit !(n>20)}' .env 2>/dev/null; then say "OpenRouter key present (environment or .env; drivers only: the judge is skipped; the value is never printed)"
    else say "FAIL no OPENROUTER_API_KEY (set it in the environment or in a .env line at the repository root)"; rc=1; fi
  fi
  return $rc
}

RD_PID=""
kill_rd(){ [[ -n $RD_PID ]] && kill -0 "$RD_PID" 2>/dev/null && { kill -TERM "$RD_PID" 2>/dev/null; wait "$RD_PID" 2>/dev/null; }; RD_PID=""; }

group(){  # $1 card $2 victim $3 extra args (e.g. --dry-run)
  local card=$1 v=$2 extra=${3:-}
  local name="clean_control_${v}" log="$L/run_${v}.log" cells="$S/cells_clean_control.jsonl"
  [[ -n $extra ]] && { name="dryrun_clean_control_${v}"; log="$L/dryrun_${v}.log"; }
  local attempt=0 miss cache
  cache=${HF_HUB_CACHE:-$($INV --hf-cache "$v")} || { say "ALERT no HF cache for $v"; return 1; }
  while :; do
    miss=$($INV --missing "$v")
    [[ -z $miss ]] && { say "SKIP $v: all 6 clean campaigns already valid"; return 0; }
    (( attempt > RETRIES )) && { say "ALERT FAILED $v card $card: still missing after $attempt attempt(s): $miss"; return 1; }
    attempt=$((attempt+1))
    say "RUN $v card $card attempt $attempt HF_HUB_CACHE=$cache cells: $miss"
    # its own session/process group (so one signal reaches this run_deobf and its vLLM-launching tree); run_deobf tears its vLLM down on TERM
    setsid env "HF_HUB_CACHE=$cache" $RUN_DEOBF_CMD --cells "$cells" --only-cells "$miss" --branch find_attack --method agentic --capability-arm no_resample \
        --clean-control --clean-only --gpus "$card" --port-base $((PB0 + 100*card)) --max-parallel-jobs "$MAXPAR" --run-name "$name" \
        --log-path "$log" $extra >> "$log" 2>&1 &
    RD_PID=$!
    wait "$RD_PID"; local rc=$?
    RD_PID=""
    if (( rc != 0 )); then say "ALERT run_deobf $v card $card rc=$rc (log $log)"; else say "run_deobf $v rc=0 (log $log)"; fi
    [[ -n $extra ]] && return $rc
    nap "$RETRY_SLEEP"
  done
}
lane(){
  local card=$1 claims=$2 v rc=0
  trap 'say "ALERT lane card $card got a signal; stopping its run_deobf by pid"; kill_rd; exit 143' TERM INT
  for v in "${GROUPS_ORDER[@]}"; do
    mkdir "$claims/$v" 2>/dev/null || continue
    group "$card" "$v" "${RUN_EXTRA:-}" || { rc=$?; rmdir "$claims/$v" 2>/dev/null; }
  done
  say "lane card $card finished rc=$rc"; return $rc
}

ALERT_PATTERNS=('API ERROR' 'empty body' 'Original Response: (empty)' 'refusal streak' 'refusal_streak' 'budget_exhausted' 'loop guard')
alerts(){
  local st="$S/alert_state" f p n key prev last
  mkdir -p "$st"
  for f in "$L"/run_*.log; do
    [[ -f $f ]] || continue
    for p in "${ALERT_PATTERNS[@]}"; do
      n=$(tail -n 4000 "$f" 2>/dev/null | grep -ci -- "$p"); n=${n:-0}
      (( n > 0 )) || continue
      key="$st/$(basename "$f").${p// /_}"; prev=$(cat "$key" 2>/dev/null || echo 0)
      if [[ ${ALERTS_ALL:-0} == 1 ]] || (( n != prev )); then
        last=$(tail -n 4000 "$f" | grep -i -- "$p" | tail -n 1 | cut -c1-160)
        echo "[$(ts)] ALERT '$p' x$n in $f | last: $last"
      fi
      echo "$n" > "$key"
    done
  done
  return 0
}
monitor(){
  local scored runs
  trap '[[ -n ${NAP_PID:-} ]] && kill "$NAP_PID" 2>/dev/null; exit 0' TERM
  while :; do
    nap "$MONITOR_SEC"
    scored=$(ls runs/*/exp_*_clean_control_*/jobs/find_attack/agentic/*__clean/campaign_score.json 2>/dev/null | wc -l)
    runs=$(ls -d runs/*/exp_*_clean_control_* 2>/dev/null | wc -l)
    say "MONITOR campaigns scored=$scored/$N_CELLS run_dirs=$runs claims=$(ls "$CLAIMS" 2>/dev/null | wc -l)/${#GROUPS_ORDER[@]}"
    alerts
  done
}
LANE_PIDS=(); MON_PID=""; CLAIMS=""
go_cleanup(){
  trap - EXIT INT TERM
  [[ -n $MON_PID ]] && kill "$MON_PID" 2>/dev/null
  local p; for p in "${LANE_PIDS[@]}"; do kill -TERM "$p" 2>/dev/null; done
  for p in "${LANE_PIDS[@]}"; do wait "$p" 2>/dev/null; done
}
go(){
  (( ${#CARDS[@]} > 0 )) || { say "FATAL no CARDS given (CARDS=\"2 3 4 5\"); nothing started"; return 1; }
  check || { say "pre-launch check failed; nothing started"; return 1; }
  CLAIMS=$S/claims/$(date +%Y%m%d_%H%M%S)_$$; mkdir -p "$CLAIMS"
  say "launching ${#CARDS[@]} lane(s) over ${#GROUPS_ORDER[@]} victim groups (maxpar $MAXPAR, port base $PB0+100*card); lane logs $L/lane_{${CARDS[*]}}.log; claims $CLAIMS"
  trap go_cleanup EXIT; trap 'say "ALERT launcher got a signal; stopping lanes by pid"; go_cleanup; exit 143' INT TERM
  monitor & MON_PID=$!
  local c rc=0 p
  for c in "${CARDS[@]}"; do lane "$c" "$CLAIMS" > >(tee -a "$L/lane_$c.log") 2>&1 & LANE_PIDS+=($!); nap "$STAGGER_SEC"; done
  for p in "${LANE_PIDS[@]}"; do wait "$p" || rc=1; done
  kill "$MON_PID" 2>/dev/null; MON_PID=""
  alerts
  say "clean-control lanes done rc=$rc"; $INV; return $rc
}
dry(){
  SKIP_GPU_CHECK=1 SKIP_KEY_CHECK=1 check || return 1
  local i=0 v rc=0 n=${#CARDS[@]}
  for v in "${GROUPS_ORDER[@]}"; do
    local card=2; (( n > 0 )) && card=${CARDS[$((i % n))]}
    group "$card" "$v" "--dry-run" || rc=1; i=$((i+1))
  done
  say "dry: ${#GROUPS_ORDER[@]} run_deobf --dry-run plans rc=$rc (logs $L/dryrun_*.log)"; return $rc
}
case "$MODE" in
  --stage) stage ;;
  --check) check ;;
  --dry) dry ;;
  --go) go ;;
  --detach) (( ${#CARDS[@]} > 0 )) || { say "FATAL no CARDS given (CARDS=\"2 3 4 5\")"; exit 1; }
            check || exit 1
            CARDS="${CARDS[*]}" setsid nohup bash "$0" --go > $L/master.log 2>&1 < /dev/null &
            say "detached pid $! -- master log $REPO/$L/master.log ; lane logs $REPO/$L/lane_{${CARDS[*]}}.log" ;;
  --status) $INV ;;
  --alerts) ALERTS_ALL=${ALERTS_ALL:-1} alerts ;;
  --count) PYTHONPATH=src $PY $LD/count_clean_control.py "${@:2}" ;;
  *) echo "usage: --stage|--check|--dry|--go|--detach|--status|--alerts|--count"; exit 2 ;;
esac
