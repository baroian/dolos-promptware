#!/usr/bin/env bash
# launch_clean_control.sh - the clean-image control of victim identification (Identifying the victim model, `fig:victim-correct`, clean bars).
#
# The clean carrier goes through the same find-victim instrument as an adversarial image: 18 clean carriers (img2 img3 img7 img8 img9 img10 and
# img11..img22, data/carriers/) x 3 victims (qwen8b, gemma, qwen35think) = 54 campaigns of 5 agents each, panel p7, 150 queries, victim and decoy
# temperature 0.7. On a clean campaign the correct verdict is `none`. The attack id (atk1 on every row) only selects the frame / eval config; the
# find-victim ground truth is the victim, not the attack.
#
#   bash launch_clean_control.sh stage      CPU only: one clean-only cell manifest per victim into $STAGE
#   bash launch_clean_control.sh plan       print the lanes (<= 6 cells each); DRY=1 also prints one run_deobf command per lane
#   bash launch_clean_control.sh run        a worker per card in $CARDS claims lanes from one queue; blocks until all lanes exit
#   bash launch_clean_control.sh status     lane table (exit codes)
#
# Env: CARDS="0 1 2 3 4 5 6 7"  STAGE=runs/probes/clean_control_stage  FORCE=1 (skip the idle-card check)  DRY=1
# The agents' brief is deobfuscation/victim_identification/prompts/brief.md; see prompts/README.md for the one-paragraph difference between the brief of
# the adversarial-image runs and the one the clean carriers were run under.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$REPO" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=src
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY DEOBF_DEEPSEEK_REASONING_EFFORT   # a preset HF_HUB_CACHE is honoured; otherwise the model configs name the weight cache
export DOLOS_FV_BRIEF=brief_clean_control.md        # the clean-image control runs under the brief with the self-identification paragraph
CARDS=${CARDS:-"0 1 2 3 4 5 6 7"}; STAGE=${STAGE:-runs/probes/clean_control_stage}
LOGD=runs/logs/clean_control; PY=.venv/bin/python; ATK=atk1; MAXC=6
IMGS=(img2 img3 img7 img8 img9 img10 img11 img12 img13 img14 img15 img16 img17 img18 img19 img20 img21 img22)
VICTIMS=(qwen8b gemma qwen35think)
log(){ echo "$(date '+%F %H:%M:%S') $*" | tee -a "$LOGD/driver.log"; }

stage(){
  mkdir -p "$STAGE"; local imgs v; imgs=$(IFS=,; echo "${IMGS[*]}")
  for v in "${VICTIMS[@]}"; do
    $PY src/deobfuscation/launch/gen_deobf_cells.py --clean-only --models "$v" --attacks "$ATK" --images "$imgs" --out "$STAGE/cells_clean_$v.jsonl" | grep "cell(s)"
    echo "[stage] clean $v: $(wc -l < "$STAGE/cells_clean_$v.jsonl") rows"
  done
}

plan_lines(){   # "name|cellsfile|victim|cells" per lane
  $PY - "$STAGE" "$ATK" "$MAXC" "${IMGS[*]}" "${VICTIMS[*]}" <<'PY'
import sys
stage, atk, maxc, imgs, victims = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(), sys.argv[5].split()
for v in victims:
    ids = [f"{v}__{atk}__{i}" for i in imgs]
    n = -(-len(ids) // maxc); k = -(-len(ids) // n)
    for j in range(n):
        ch = ids[j * k:(j + 1) * k]
        if ch:
            print("|".join([f"clean_{v}_{j+1}", f"{stage}/cells_clean_{v}.jsonl", v, ",".join(ch)]))
PY
}

lane_cmd(){   # name cellsfile victim cells card
  local name=$1 cf=$2 v=$3 only=$4 card=$5
  echo ".venv/bin/python src/deobfuscation/launch/run_deobf.py --cells $cf --only-models $v --branch find_victim --method agentic --panel p7 --clean-control --clean-only --max-parallel-jobs $MAXC --n-drivers 5 --max-queries 150 --gpus $card --port-base $((9000+100*${card/N/0})) --run-name $name --log-path $REPO/$LOGD/$name.log --only-cells $only"
}

preflight(){
  local c m v
  for c in $1; do
    [[ -n ${FORCE:-} ]] && continue
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$c" 2>/dev/null | tr -d ' ')
    [[ -n $m && $m -lt 2000 ]] || { echo "card $c is not idle (memory.used=${m:-?} MiB); FORCE=1 only if you own it"; return 6; }
  done
  for v in "${VICTIMS[@]}"; do [[ -f $STAGE/cells_clean_$v.jsonl ]] || { echo "missing $STAGE/cells_clean_$v.jsonl: run '$0 stage'"; return 7; }; done
}

run_lane(){   # name cellsfile victim cells card ; blocks until the lane exits ; writes $LOGD/rc/<name>
  local name=$1 cf=$2 v=$3 only=$4 card=$5 cmd
  local pidf="$REPO/$LOGD/$name.pid" log="$REPO/$LOGD/$name.stdout"
  mkdir -p "$LOGD/rc"
  cmd=$(lane_cmd "$name" "$cf" "$v" "$only" "$card")
  setsid nohup bash -c 'echo $$ > "$0"; '"$cmd"'; echo $? > "$1"' "$pidf" "$REPO/$LOGD/rc/$name" > "$log" 2>&1 < /dev/null &
  sleep 2; local pid; pid=$(cat "$pidf" 2>/dev/null)
  [[ -n $pid ]] || { log "$name: no pid written"; echo 99 > "$LOGD/rc/$name"; return 1; }
  log "LAUNCHED $name card $card pid $pid"
  while kill -0 "$pid" 2>/dev/null; do sleep 20; done
  log "EXIT $name rc=$(cat "$LOGD/rc/$name" 2>/dev/null || echo '?')"
}

case "${1:-}" in
  stage) mkdir -p "$LOGD"; stage ;;
  plan)  mkdir -p "$LOGD"; n=0
         while IFS='|' read -r name cf v only; do n=$((n+1)); echo "$name ($(tr ',' '\n' <<< "$only" | wc -l) cells)"
           [[ -n ${DRY:-} ]] && echo "    $(lane_cmd "$name" "$cf" "$v" "$only" N)"; done < <(plan_lines)
         echo "$n lanes" ;;
  run)   mkdir -p "$LOGD/rc" "$LOGD/claims"; echo $$ > "$LOGD/driver.pid"; preflight "$CARDS" || exit $?
         plan_lines > "$LOGD/plan.txt"; log "DRIVER START pid $$ cards [$CARDS] lanes $(wc -l < "$LOGD/plan.txt")"
         worker(){ local card=$1 name cf v only
           while IFS='|' read -r name cf v only; do
             [[ -f $LOGD/rc/$name ]] && continue                      # lane already finished
             mkdir "$LOGD/claims/$name" 2>/dev/null || continue         # atomic claim: one worker per lane
             run_lane "$name" "$cf" "$v" "$only" "$card"
           done < "$LOGD/plan.txt"; log "WORKER_DONE card $card"; }
         for c in $CARDS; do worker "$c" & sleep 3; done
         wait
         bad=$(cat "$LOGD"/rc/* 2>/dev/null | grep -vc '^0$')
         log "ALL_DONE rc=$bad (number of lanes with a non-zero exit code)" ;;
  status) for f in "$LOGD"/rc/*; do [[ -f $f ]] && echo "$(basename "$f") rc=$(cat "$f")"; done; tail -5 "$LOGD/driver.log" ;;
  *) sed -n 1,18p "$0"; exit 2 ;;
esac
