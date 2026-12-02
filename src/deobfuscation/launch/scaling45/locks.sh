# locks.sh -- sourced by dolos45.sh: at most one launcher per victim. Needs $S (the run root), say, ts, lane_victims and $CARDS from the launcher.
# per-victim lock: S/locks/<victim>/pid. A victim has ONE launcher at a time (its lanes partition the victim's campaigns by position, so two launchers on one victim could claim the same campaign).
# Victims on different cards/invocations are independent: their campaigns are disjoint by construction, and every lane re-scans the valid campaigns before each (re)start.
lock_owner(){ cat "$S/locks/$1/pid" 2>/dev/null; }
lock_alive(){ local o; o=$(lock_owner "$1"); [[ -n $o ]] && kill -0 "$o" 2>/dev/null; }
locks_precheck(){  # refuse loudly when a victim of the layout is already being launched by a live process
  local v rc=0
  for v in $(lane_victims); do lock_alive "$v" && { say "FAIL victim $v is already running under pid $(lock_owner "$v") ($S/locks/$v); stop it first (--stop) or choose other victims with LAYOUT"; rc=1; }; done
  return $rc
}
claim_victims(){  # $1 owner pid; claims every victim of the layout atomically (mkdir) or none
  local v got=() rc=0
  mkdir -p "$S/locks"
  for v in $(lane_victims); do
    if ! mkdir "$S/locks/$v" 2>/dev/null; then
      if lock_alive "$v"; then say "FAIL victim $v is already running under pid $(lock_owner "$v"): refusing to start a second launcher on it"; rc=1; break; fi
      say "stale lock of victim $v (pid $(lock_owner "$v") is gone): taking it over"; rm -rf "$S/locks/$v"; mkdir "$S/locks/$v" || { rc=1; break; }
    fi
    echo "$1" > "$S/locks/$v/pid"; echo "cards=$CARDS started=$(ts)" > "$S/locks/$v/info"; got+=("$v")
  done
  (( rc )) && for v in "${got[@]}"; do rm -rf "$S/locks/$v"; done
  return $rc
}
release_victims(){ local v; for v in $(lane_victims 2>/dev/null); do [[ $(lock_owner "$v") == "$$" ]] && rm -rf "$S/locks/$v"; done; return 0; }
