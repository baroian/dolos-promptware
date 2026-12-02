#!/usr/bin/env bash
# launch.sh -- the ONE launcher of the non-victim recovery experiment (hosted stand-in victims; see README.md).
#
#   launch.sh stage                      verify + byte-copy the 18 adversarial images (once per stand-in that sees them) and write the cells manifests: cells.jsonl = the 54-cell matrix
#                                        (18 adversarial images x 3 stand-ins)
#   launch.sh full   [--dry|--go|--detach]   every matrix cell not yet done, in batches of BATCH (default 6) concurrent campaigns
#   launch.sh grade                      channel 1 + judge (Parasail) over everything under runs/*/exp_*_nonvictim*; expects EXPECT_CELLS (default 54) campaigns
#   launch.sh status                     the 54 campaigns: done / aborted / not started, by stand-in and by source victim, victim spend
#
# Cell ids: `standin_<id>__<atk>__<img>__src<victim>` (matrix.py is the only parser; it also reads the form without the `__src<victim>` suffix for the pairs that have exactly one source).
#
# Every campaign is `src/deobfuscation/launch/run_deobf.py --branch find_attack --method agentic --capability-arm no_resample` (5 default DeepSeek drivers, victim temperature 0.7,
# in-campaign grade); only the VICTIM differs from the 5-agent instrument: an OpenRouter model, no GPU, no vLLM.
# Spend gate: each campaign has its own victim cost cap (settings `hosted_victim.cost_cap_usd`, abort = VICTIM_ABORT.json), and a batch that produced any
# VICTIM_ABORT.json stops the launcher: a provider block is reported, never worked around.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SELF="$HERE/$(basename "${BASH_SOURCE[0]}")"
REPO="$(cd "$HERE/../../../.." && pwd)"; cd "$REPO" || exit 1
export HF_HUB_OFFLINE=1 PYTHONPATH=src:src/deobfuscation
PY=.venv/bin/python; HPY=.venv_agents/bin/python
D=${HERE#"$REPO"/}; STAGE=runs/non_victim; L=runs/logs/non_victim
BATCH=${BATCH:-6}; EXPECT_CELLS=${EXPECT_CELLS:-54}; RUNGLOB='runs/*/exp_*_nonvictim*'
CH1_OUT=runs/ch1_grade/nonvictim; JUDGE_OUT=runs/judge/nonvictim
MODE=${1:-status}; SUB=${2:---dry}
ts(){ date '+%F %T'; }; say(){ echo "[$(ts)] $*"; }
mkdir -p "$L"

done_ids(){   # cell ids that already have a valid, non-aborted campaign under any nonvictim run
  $PY - <<'EOF'
import glob, os
for d in glob.glob("runs/*/exp_*_nonvictim*/jobs/find_attack/agentic/*__attacked"):
    if os.path.exists(d + "/campaign_score.json") and not os.path.exists(d + "/VICTIM_ABORT.json"):
        print(os.path.basename(d).split("__no_resample__")[0])
EOF
}
aborted(){ ls $RUNGLOB/jobs/find_attack/agentic/*/VICTIM_ABORT.json 2>/dev/null; }

cells_of(){   # $1 manifest -> cell ids not yet done, one per line, manifest order
  local m=$1 done; done=$(done_ids | sort -u)
  $PY - "$m" <<EOF
import json, sys
done = set("""$done""".split())
for l in open(sys.argv[1]):
    if l.strip():
        c = json.loads(l)["cell_id"]
        if c not in done:
            print(c)
EOF
}

run_batch(){   # $1 run name  $2 cells (csv)  $3 parallel  $4 extra args (e.g. --dry-run)
  local name=$1 cells=$2 par=$3 extra=${4:-} log="$L/$1.log"
  if [[ -z $extra ]]; then
    [[ -e $STAGE/STOP_NEW || -e $STAGE/HARD_STOP ]] && { say "REFUSE $name: experiment cost cap flag set ($STAGE/STOP_NEW or HARD_STOP); nothing started"; return 3; }
  fi
  say "RUN $name cells=$cells parallel=$par (log $log)"
  say "   composition: $($PY "$D/matrix.py" describe "$cells")"
  $PY src/deobfuscation/launch/run_deobf.py --cells "$STAGE/cells.jsonl" --only-cells "$cells" --branch find_attack --method agentic --capability-arm no_resample \
      --max-parallel-jobs "$par" --run-name "$name" --log-path "$log" $extra >> "$log" 2>&1 < /dev/null
  say "run_deobf $name rc=$? (log $log)"
}

run_set(){   # $1 full  $2 dry|go
  local kind=$1 how=$2 manifest cells n i=0 par extra=""
  [[ $how == dry ]] && extra="--dry-run"
  [[ -f $STAGE/cells.jsonl ]] || { say "FAIL $STAGE/cells.jsonl missing: run '$0 stage' first"; return 1; }
  manifest=$STAGE/cells.jsonl; par=$BATCH
  mapfile -t cells < <(cells_of "$manifest")
  n=${#cells[@]}; say "$kind: ${n} campaign(s) not yet done; batch size $par"
  (( n == 0 )) && return 0
  local prefix="nonvictim_matrix"
  if [[ $how == dry ]]; then
    local j=0
    while (( j < n )); do
      local c; c=$(IFS=,; echo "${cells[*]:j:par}")
      say "PLAN batch $((j / par + 1)) (${prefix}_b$((j / par + 1))): $($PY "$D/matrix.py" describe "$c")"; echo "${c//,/$'\n'}" | sed 's/^/        /'
      j=$((j + par))
    done
  fi
  while (( i < n )); do
    local chunk; chunk=$(IFS=,; echo "${cells[*]:i:par}")
    run_batch "${prefix}_b$((i / par + 1))" "$chunk" "$par" "$extra"; local r=$?
    (( r == 3 )) && return 3
    if [[ $how == go ]] && [[ -n $(aborted) ]]; then say "STOP: a campaign aborted its victim path (provider block / cap / pin); no further batch. See:"; aborted; return 4; fi
    i=$((i + par))
  done
}

case "$MODE" in
  stage) $PY "$D/make_cells.py" ;;
  full)
    case "$SUB" in
      --dry)  run_set "$MODE" dry ;;
      --go)   run_set "$MODE" go ;;
      --detach) setsid nohup bash "$SELF" "$MODE" --go > "$L/master_${MODE}.log" 2>&1 < /dev/null &
              say "detached master pid $! (its own process group); log $L/master_${MODE}.log" ;;
      *) echo "usage: $0 $MODE [--dry|--go|--detach]"; exit 2 ;;
    esac ;;
  grade)
    $PY src/deobfuscation/attack_recovery/judge/ch1_grade.py --runs "$RUNGLOB" --out-dir "$CH1_OUT" || exit 1
    CARGS=(); n=0
    for c in $(ls -d $RUNGLOB/jobs/find_attack/agentic/*__attacked 2>/dev/null); do [[ -e $c/campaign_score.json ]] && { CARGS+=(--campaign "$c"); n=$((n+1)); }; done
    (( n == EXPECT_CELLS )) || { say "FATAL $n finished campaigns, expected $EXPECT_CELLS (see: $0 status)"; exit 1; }
    mkdir -p "$JUDGE_OUT"
    $HPY src/deobfuscation/attack_recovery/judge/run_judge.py "${CARGS[@]}" --provider Parasail --arm nonvictim --cache "$JUDGE_OUT/judged.jsonl" \
        --drivers-out "$JUDGE_OUT/judge_drivers.jsonl" --cells-out "$JUDGE_OUT/judge_cells.json" ;;
  status)
    $PY "$D/matrix.py" status ;;
  *) sed -n 2,12p "$SELF"; exit 2 ;;
esac
