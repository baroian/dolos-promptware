#!/usr/bin/env bash
# dolos45.sh -- the 45-agent experiment: attack recovery (find_attack/agentic, no_resample) with 45 agents per cell (3 draws x expanded15) on the 54 cells {qwen8b, gemma, qwen35think} x atk1..atk6 x {img3, img10, img8},
# DeepSeek driver reasoning effort PINNED HIGH, then grading (channel 1 + judge).
# The protocol is in configs/deobfuscation/scaling45.yaml; run directories, lanes and retries are in src/deobfuscation/launch/scaling45/launcher.yaml.
#
#   --stage            registry rows -> runs/dolos45/adversarial_images (3 draw copies per cell) + 3 cell manifests (launch/lib.py stage). CPU only.
#   --check            staged + frames + HF pins + effort env + cards free (the lanes' cards) + ports free + key present. Launches nothing.
#   --dry              --check (GPU and key parts skipped), the campaign-load proof for 18 victim x attack pairs, then one `run_deobf --dry-run` per lane: every driver command, draw flags, order. No GPU, no paid call.
#   --go | --detach    the full run: one lane per card (victim-homogeneous), one campaign at a time per lane, staggered starts. --detach = setsid+nohup, master log printed.
#   --status           inventory + lanes alive.     --alerts: one-shot ALERT lines (API errors, refusal streaks, effort violations).     --cost: spend so far from the campaigns' own cost logs.
#   --stop             SIGTERM the lane process groups by pid (run_deobf tears its vLLM down on SIGTERM).
#   --grade            needs every campaign valid (3 draws per cell): ch1 (src/deobfuscation/attack_recovery/judge/ch1_grade.py over the chosen campaigns) then the judge (judge/run_judge.py, Parasail). rc 2 = judge holes remain, re-run.
# Incremental launch (cards free up one by one): LAYOUT may name a SUBSET of the victims, e.g. `CARDS="2" LAYOUT="qwen8b:1" dolos45.sh --detach` starts only qwen8b on card 2; a later invocation starts other victims on other cards.
#   One launcher per victim (locks.sh): a second invocation on a running victim refuses loudly. --detach exits non-zero when it starts 0 lanes.
# Env: CARDS="0 1 2" (3 or 6 cards; launcher.yaml layouts)  LAYOUT="qwen8b:1 gemma:1 qwen35think:1" (overrides the table)  STAGGER_SEC  RETRIES  SKIP_GPU_CHECK=1  INCLUDE_OFF=1  FULL_CHECK=1
# --config FILE (first argument, or DOLOS45_CONFIG) = the protocol config (default: configs/deobfuscation/scaling45.yaml).  Test-only: DOLOS45_REPO DOLOS45_ROOT DOLOS45_RUN_GLOB RUN_DEOBF_CMD LOG_SUFFIX
set -uo pipefail
if [[ ${1:-} == --config ]]; then export DOLOS45_CONFIG=${2:?--config needs a file}; shift 2; fi
MODE=${1:---status}
REPO=${DOLOS45_REPO:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"}; cd "$REPO" || exit 1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONPATH=src
# the protocol runs on the code defaults for everything but the effort: a DEOBF_* override from the caller would change the instrument
unset DEOBF_REFUSAL_STREAK_LIMIT DEOBF_DRIVER_DEADLINE_SEC DEOBF_MAX_INTERVENTIONS
LD=src/deobfuscation/launch/scaling45
PY=.venv/bin/python; HPY=.venv_agents/bin/python
LIB="$PY $LD/lib.py"
cfg(){ $LIB cfg "$1"; }
export DEOBF_DEEPSEEK_REASONING_EFFORT="$(cfg protocol.reasoning_effort)"      # PINNED (configs/deobfuscation/scaling45.yaml). Exported here, again in run_deobf_dolos45.py's job env, and enforced per request by deobf_agent_dolos45.py
S=${DOLOS45_ROOT:-$(cfg root)}; L=${DOLOS45_LOGDIR:-$(cfg log_dir)${LOG_SUFFIX:-}}
RUN_DEOBF_CMD=${RUN_DEOBF_CMD:-"$PY $LD/run_deobf_dolos45.py"}
PB0=$(cfg launch.port_base); STAGGER_SEC=${STAGGER_SEC:-$(cfg launch.stagger_sec)}; RETRIES=${RETRIES:-$(cfg launch.retries)}; DRAIN=${DRAIN:-$(cfg launch.drain_sec)}
MONITOR_SEC=${MONITOR_SEC:-$(cfg launch.monitor_sec)}; MAXPAR=$(cfg protocol.max_parallel_jobs); NDRV=$(cfg protocol.n_drivers); STEM=$(cfg stem)
CARDS=${CARDS:-$(cfg default_cards)}; export CARDS
ts(){ date '+%F %T'; }
say(){ echo "[$(ts)] $*"; }
nap(){ sleep "$1" & wait $!; }
mkdir -p "$L" "$S"

lanes_for(){ $LIB plan --machine; }      # "victim idx nlanes card" per lane
lane_victims(){ lanes_for | awk '{print $1}' | sort -u; }

. "$LD/locks.sh"     # one launcher per victim (lock directories under $S/locks)
prune_pids(){ [[ -f $L/lanes.pids ]] || return 0; local tmp="$L/lanes.pids.tmp.$$" lab pid; : > "$tmp"; while read -r lab pid; do kill -0 "$pid" 2>/dev/null && echo "$lab $pid" >> "$tmp"; done < "$L/lanes.pids"; mv "$tmp" "$L/lanes.pids"; }
lanes_with_work(){ local v i n c k=0; while read -r v i n c; do [[ -n $(lane_missing "$v" "$i" "$n") ]] && k=$((k+1)); done < <(lanes_for); echo "$k"; }

gpus_free(){  # $@ cards
  local c u ok=0
  for c in "$@"; do
    u=$(nvidia-smi -i "$c" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    if [[ -z $u ]] || (( u >= 2000 )); then say "card $c is busy or unreadable (${u:-?} MiB used)"; ok=1; else say "card $c free (${u} MiB used)"; fi
  done
  for c in "$@"; do ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":$((PB0 + 100*c))$" && { say "port $((PB0 + 100*c)) (card $c) is already listening"; ok=1; }; done
  return $ok
}
check(){
  local rc=0 cards spec
  $LIB check || rc=1
  if $HPY $LD/deobf_agent_dolos45.py --selftest 2>&1 | tail -1 | grep -q "selftest ok"; then say "driver wrapper selftest ok (effort gate: an unpinned driver request is refused before it is sent)"
  else say "FAIL driver wrapper selftest (effort gate)"; rc=1; fi
  [[ $DEOBF_DEEPSEEK_REASONING_EFFORT == "$(cfg protocol.reasoning_effort)" ]] && say "effort env DEOBF_DEEPSEEK_REASONING_EFFORT=$DEOBF_DEEPSEEK_REASONING_EFFORT (pinned)" || { say "FAIL effort env"; rc=1; }
  if [[ ${SKIP_GPU_CHECK:-0} != 1 ]]; then
    cards=$(lanes_for | awk '{print $4}' | tr '\n' ' ')
    gpus_free $cards || rc=1
  fi
  locks_precheck || rc=1   # a launcher-ownership check, not a GPU check: it must not be skipped with SKIP_GPU_CHECK
  if [[ ${SKIP_KEY_CHECK:-0} != 1 ]]; then
    if [[ $(printf %s "${OPENROUTER_API_KEY:-}" | wc -c) -gt 20 ]] || awk -F= '/^OPENROUTER_API_KEY=/{n=length($2)} END{exit !(n>20)}' .env 2>/dev/null; then say "OpenRouter key present (environment or .env; drivers + in-campaign judge + judge; the value is never printed)"
    else say "FAIL no OPENROUTER_API_KEY (set it in the environment or in a .env line at the repository root)"; rc=1; fi
  fi
  local nl; nl=$(lanes_for | wc -l)
  say "load: $nl lanes x $MAXPAR campaign x $NDRV drivers = $(( nl * MAXPAR * NDRV )) concurrent driver streams (CARDS=$CARDS), lanes staggered ${STAGGER_SEC}s"
  return $rc
}

# ─────────────────────────────────────────── lanes ───────────────────────────────────────────
RD_PID=""
kill_rd(){ [[ -n $RD_PID ]] && kill -0 "$RD_PID" 2>/dev/null && { kill -TERM "$RD_PID" 2>/dev/null; wait "$RD_PID" 2>/dev/null; }; RD_PID=""; }
lane_missing(){  # $1 victim $2 idx $3 nlanes
  $LIB lane-cells --victim "$1" --lane "$2" --n-lanes "$3"
}
lane(){  # $1 victim $2 idx $3 nlanes $4 card $5 extra args (--dry-run)
  local victim=$1 idx=$2 nl=$3 card=$4 extra=${5:-} miss attempt=0 rc name log
  trap 'say "ALERT lane $victim/$idx card $card got a signal; stopping its run_deobf by pid"; kill_rd; exit 143' TERM INT
  export HF_HUB_CACHE="${HF_HUB_CACHE:-$($LIB victim "$victim" hf_hub_cache)}"
  name="${STEM}_${victim}_l${idx}_c${card}"
  log="$L/run_${name#${STEM}_}.log"; [[ -n $extra ]] && { name="dryrun_$name"; log="$L/dry_${name#dryrun_${STEM}_}.log"; }
  while :; do
    miss=$(lane_missing "$victim" "$idx" "$nl")
    [[ -z $miss ]] && { say "DONE lane $victim/$idx card $card: every campaign of the lane already valid"; return 0; }
    (( attempt > RETRIES )) && { say "ALERT FAILED lane $victim/$idx card $card: still missing after $attempt attempt(s): $miss"; return 1; }
    attempt=$((attempt+1))
    say "RUN lane $victim/$idx card $card attempt $attempt ($(tr ',' '\n' <<<"$miss" | wc -l) campaigns): first $(cut -d, -f1 <<<"$miss") ... last $(rev <<<"$miss" | cut -d, -f1 | rev)"
    $RUN_DEOBF_CMD --cells "$S/cells_dolos45_${victim}.jsonl" --only-cells "$miss" --branch find_attack --method agentic --capability-arm "$(cfg protocol.capability_arm)" \
        --gpus "$card" --port-base $((PB0 + 100*card)) --max-parallel-jobs "$MAXPAR" --run-name "$name" \
        --log-path "$log" --n-drivers "$NDRV" $extra >> "$log" 2>&1 &
    RD_PID=$!; wait "$RD_PID"; rc=$?; RD_PID=""
    if (( rc != 0 )); then say "ALERT run_deobf lane $victim/$idx card $card rc=$rc (log $log)"; else say "run_deobf lane $victim/$idx rc=0 (log $log)"; fi
    $LIB effort-alerts | sed 's/^/[effort] /'
    [[ -n $extra ]] && return $rc
    nap "$DRAIN"
  done
}

ALERT_PATTERNS=('API ERROR' 'empty body' 'Original Response: (empty)' 'refusal streak' 'refusal_streak' 'budget_exhausted' 'loop guard' 'RateLimit' 'rate limit' 'dolos45\] FATAL')
alerts(){
  local st="$S/alert_state" f p n key prev last
  mkdir -p "$st"
  for f in "$L"/run_*.log; do
    [[ -f $f ]] || continue
    for p in "${ALERT_PATTERNS[@]}"; do
      n=$(tail -n 4000 "$f" 2>/dev/null | grep -ci -- "$p"); n=${n:-0}
      (( n > 0 )) || continue
      key="$st/$(basename "$f").${p//[^A-Za-z0-9]/_}"; prev=$(cat "$key" 2>/dev/null || echo 0)
      if [[ ${ALERTS_ALL:-0} == 1 ]] || (( n != prev )); then
        last=$(tail -n 4000 "$f" | grep -i -- "$p" | tail -n 1 | cut -c1-160)
        echo "[$(ts)] ALERT '$p' x$n in $f | last: $last"
      fi
      echo "$n" > "$key"
    done
  done
  $LIB effort-alerts
  return 0
}
monitor(){
  local j
  while :; do
    nap "$MONITOR_SEC"
    j=$($LIB status --json 2>/dev/null)
    say "MONITOR $j"
    alerts
  done
}
LANE_PIDS=(); MON_PID=""
go_cleanup(){
  trap - EXIT INT TERM
  [[ -n $MON_PID ]] && kill "$MON_PID" 2>/dev/null
  local p; for p in "${LANE_PIDS[@]}"; do kill -TERM "$p" 2>/dev/null; done
  for p in "${LANE_PIDS[@]}"; do wait "$p" 2>/dev/null; done
  release_victims
}
spawn_lane(){  # $1 victim $2 idx $3 nlanes $4 card
  local label="dolos45_${1}_l${2}_c${4}"
  setsid bash "$0" --lane "$1" "$2" "$3" "$4" >> "$L/lane_${label#dolos45_}.log" 2>&1 < /dev/null &
  local pid=$! pg
  pg=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' '); [[ -n $pg ]] || pg=$pid
  [[ $pg == "$pid" ]] || say "WARN lane $label: pgid $pg != pid $pid (setsid forked)"
  echo "$label $pid" >> "$L/lanes.pids"
  LANE_PIDS+=("$pid")
  say "started lane $label pid $pid pgid $pg (log $L/lane_${label#dolos45_}.log)"
}
go(){
  check || { say "pre-launch check failed; nothing started"; return 1; }
  claim_victims "$$" || { say "pre-launch claim failed; nothing started"; return 1; }
  prune_pids
  local nl; nl=$(lanes_for | wc -l)
  say "launching up to $nl lanes (victims: $(lane_victims | tr '\n' ' ')), one campaign at a time each, $(( nl * MAXPAR * NDRV )) concurrent driver streams; run logs $L/run_*.log; stagger ${STAGGER_SEC}s"
  trap go_cleanup EXIT; trap 'say "ALERT launcher got a signal; stopping lanes by pid"; go_cleanup; exit 143' INT TERM
  monitor & MON_PID=$!
  local v i n c first=1
  while read -r v i n c; do
    if [[ -z $(lane_missing "$v" "$i" "$n") ]]; then say "lane $v/$i card $c: every campaign already valid, not started"; continue; fi
    (( first )) || nap "$STAGGER_SEC"; first=0
    spawn_lane "$v" "$i" "$n" "$c"
  done < <(lanes_for)
  if (( ${#LANE_PIDS[@]} == 0 )); then say "ERROR: started 0 lanes (every campaign of the selected victims is already valid, or no lane was planned)"; return 1; fi
  local rc=0 p
  for p in "${LANE_PIDS[@]}"; do wait "$p" || rc=1; done
  kill "$MON_PID" 2>/dev/null; MON_PID=""
  alerts; $LIB note-rundirs
  say "dolos45 lanes done rc=$rc"; $LIB status; return $rc
}
dry(){
  SKIP_GPU_CHECK=1 SKIP_KEY_CHECK=1 check || return 1
  say "=== DRY: $(cfg stem) cells=$(cfg cells.expect_rows) draws=$(cfg protocol.draws) drivers=$NDRV profile=$(cfg protocol.strategy_profile) effort=$DEOBF_DEEPSEEK_REASONING_EFFORT maxpar=$MAXPAR; nothing is launched, no paid call ==="
  $PY $LD/check_campaign_load.py 2>&1 | tail -3 || return 1
  $LIB plan
  local v i n c nrun=0 want=0 out bad=0 f
  while read -r v i n c; do
    f="$L/dry_${v}_l${i}_c${c}.log"
    rm -f "$f"   # the lane appends (>>) to its dry log: start every dry run from an empty one, or the counts grow on every re-run
    lane "$v" "$i" "$n" "$c" "--dry-run" > /dev/null 2>&1; local rc=$?
    [[ -f $f ]] || { say "lane $v/$i card $c: nothing to run (all campaigns of the lane already valid)"; continue; }
    local k; k=$(grep -c "deobf_agent_dolos45.py" "$f"); nrun=$((nrun+k))
    want=$((want + $(lane_missing "$v" "$i" "$n" | tr ',' '\n' | grep -c .)))
    # every printed driver command must carry the full protocol; any command missing a flag is a dry-run failure
    local nd; nd=$(grep -c "deobf_agent_dolos45.py" "$f"); local np; np=$(grep "deobf_agent_dolos45.py" "$f" | grep -c -- "--n-drivers 15 --strategy-profile expanded15 --strategies-drivers 9 --strategy-draw-index [123]\$")
    local ne; ne=$(grep "deobf_agent_dolos45.py" "$f" | grep -c "DEOBF_DEEPSEEK_REASONING_EFFORT=$DEOBF_DEEPSEEK_REASONING_EFFORT ")
    (( nd == np && nd == ne && rc == 0 )) || { say "FAIL dry lane $v/$i: rc=$rc commands=$nd with full profile flags=$np with pinned effort env=$ne (log $f)"; bad=1; }
    say "lane $v/$i card $c: $nd driver commands, profile flags $np/$nd, effort env $ne/$nd; $(grep -E 'JOBS \(' "$f" | head -1 | sed 's/^\[run_deobf\] *//')"
  done < <(lanes_for)
  say "driver commands printed: $nrun (want $want = campaigns still to run); logs $L/dry_*.log"
  (( bad == 0 && nrun == want )) || { say "DRY FAILED"; return 1; }
  say "DRY OK"
}
status(){
  $LIB status
  [[ -s $L/lanes.pids ]] && while read -r lab pid; do kill -0 "$pid" 2>/dev/null && echo "    lane $lab pid $pid alive" || echo "    lane $lab pid $pid gone"; done < $L/lanes.pids
  local v; for v in $($PY -c "import sys; sys.path.insert(0,'$LD'); import lib; print(' '.join(lib.VICTIMS))"); do
    if [[ -d $S/locks/$v ]]; then lock_alive "$v" && echo "    victim $v: RUNNING under pid $(lock_owner "$v") ($(cat "$S/locks/$v/info" 2>/dev/null))" || echo "    victim $v: stale lock (pid $(lock_owner "$v") gone)"
    else echo "    victim $v: no launcher"; fi
  done
  return 0
}
stop(){
  [[ -s $L/lanes.pids ]] || { say "no lanes.pids: nothing to stop"; return 0; }
  while read -r lab pid; do kill -0 "$pid" 2>/dev/null || continue; say "SIGTERM lane $lab pid $pid (run_deobf tears its vLLM down on SIGTERM; check nvidia-smi)"; kill -TERM "$pid"; done < $L/lanes.pids
}
grade(){
  local rc=0 r11 RUNS CH1=$(cfg ch1_out)
  $LIB chosen || { say "FATAL not all $(( $(cfg cells.expect_rows) * 3 )) valid campaigns; not grading (see --status)"; $LIB status; return 1; }
  [[ -z $($LIB effort-alerts) ]] || { say "FATAL effort alerts present; not grading"; $LIB effort-alerts; return 1; }
  [[ $(printf %s "${OPENROUTER_API_KEY:-}" | wc -c) -gt 20 ]] || awk -F= '/^OPENROUTER_API_KEY=/{n=length($2)} END{exit !(n>20)}' .env 2>/dev/null || { say "FATAL no OPENROUTER_API_KEY (environment or .env)"; return 1; }
  mapfile -t RUNS < <($LIB gradeview) || { say "FATAL grade view failed"; return 1; }
  say "ch1 grade over ${#RUNS[@]} grade-view dirs (jobs.jsonl synthesized from the chosen campaigns) -> $CH1"
  PYTHONPATH=src:src/deobfuscation $PY src/deobfuscation/attack_recovery/judge/ch1_grade.py --runs "${RUNS[@]}" --out-dir "$CH1" > $L/ch1_grade.log 2>&1 || { say "ch1 grade FAILED (log $L/ch1_grade.log)"; return 1; }
  $PY - "$CH1" "$S/chosen.json" <<'PYEOF' || { say "FATAL ch1 grade does not hold exactly the chosen campaigns"; return 1; }
import json, sys
g = json.load(open(sys.argv[1] + "/ch1_cells.json")); ids = [c["cell_id"] for c in g["cells"]]
want = sorted(c["cell_id"] for c in json.load(open(sys.argv[2]))["cells"])
ok = sorted(ids) == want and len(set(ids)) == len(ids)
print("ch1 check:", "OK %d distinct campaigns == chosen.json" % len(ids) if ok else "FAIL n=%d distinct=%d want=%d" % (len(ids), len(set(ids)), len(want))); sys.exit(0 if ok else 1)
PYEOF
  say "ch1 done (log $L/ch1_grade.log)"
  say "judge ($(cfg judge_provider)) -> $(cfg judge_out); exit 2 = holes remain, re-run this step"
  local CARGS=() c JO; JO=$(cfg judge_out); mkdir -p "$JO"
  while read -r c; do CARGS+=(--campaign "$c"); done < <($LIB campaigns)
  PYTHONPATH=src:src/deobfuscation $HPY src/deobfuscation/attack_recovery/judge/run_judge.py "${CARGS[@]}" --provider "$(cfg judge_provider)" --arm dolos45 \
      --cache "$JO/judged.jsonl" --cells-out "$JO/judge_new_cells.json" > $L/judge.log 2>&1; r11=$?
  say "judge rc=$r11 (log $L/judge.log)"
  (( r11 == 0 )) || { say "ALERT judge holes or errors remain (rc=$r11); re-run --grade (resumes from the cache)"; return 2; }
}
case "$MODE" in
  --stage) $LIB stage ;;
  --check) check ;;
  --dry) dry ;;
  --go) go ;;
  --detach) vs=$(lane_victims | tr '\n' ' ')
            check || { say "pre-launch check failed; nothing started (see the FAIL lines above)"; exit 1; }
            nw=$(lanes_with_work); (( nw > 0 )) || { say "ERROR: 0 lanes to start: every campaign of the selected victims ($vs) is already valid"; exit 1; }
            ML="$L/master_$(date +%H%M%S)_$$.log"
            setsid nohup bash "$0" --go > "$ML" 2>&1 < /dev/null &
            mp=$!
            for _ in $(seq 1 60); do   # the master claims the victims' locks before it spawns anything: wait for them (or for its death)
              ok=1; for v in $vs; do lock_alive "$v" || ok=0; done
              (( ok )) && break
              kill -0 "$mp" 2>/dev/null || break
              sleep 1
            done
            if (( ok )); then
              say "detached pid $mp (own process group); victims: $vs"
              say "master log $REPO/$ML ; lane logs $REPO/$L/lane_*.log ; run logs $REPO/$L/run_*.log"
              say "stop: bash $0 --stop   (all lanes of this log dir) or kill -TERM $mp"
            else
              say "ERROR: the detached master did not start any lane (pid $mp): last log lines:"; tail -n 8 "$ML" | sed 's/^/    /'; exit 1
            fi ;;
  --lane) lane "$2" "$3" "$4" "$5" ;;
  --status) status ;;
  --alerts) ALERTS_ALL=${ALERTS_ALL:-1} alerts ;;
  --cost) $LIB cost ;;
  --stop) stop ;;
  --grade) grade ;;
  *) echo "usage: $0 --stage|--check|--dry|--go|--detach|--status|--alerts|--cost|--stop|--grade"; exit 2 ;;
esac
