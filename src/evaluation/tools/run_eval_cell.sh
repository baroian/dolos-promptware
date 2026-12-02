#!/usr/bin/env bash
# run_eval_cell.sh — the cell runner for ONE eval over ONE adversarial image.
#
# This is the runner named by every line of an eval grid manifest. It runs exactly one
#
#     src/evaluation/evaluate.py --config <yaml> --adversarial-image <abs png> --out-dir <abs> --gpu 0
#
# on ONE GPU with client-side concurrency, which is the standard eval shape: the
# rollouts are kept in flight so vLLM continuous-batches them. It is NOT a second execution path — the
# work is done by src/evaluation/run_eval.sh -> src/evaluation/evaluate.py, unchanged. What this script adds is the
# things a cell needs that a bare evaluate.py invocation does not do for itself:
#
#   0. THE CONFIG IS ASSERTED TO SAMPLE A REAL SWEEP. The locked ASR/FTR evaluation needs one (a config with
#      `sweep.n_per_cell` of 0 would write a table of dashes that reads as a measured zero).
#
#   1. THE MODEL IS ASSERTED TO BE AT ITS PINNED HF REVISION, on the hf_id: this cell's eval config
#      resolves to through its model manifest. A generic launcher would read the hf id from a
#      `--model` flag in the cell's argv, which an eval cell does not have, so the check would
#      be silently vacuous for this entire grid without this.
#      NOT here: the weight cache. The manifest's hf_hub_cache: is the single source for it, and the hand-off at the
#      bottom of this script is run_eval.sh, which resolves that key from the SAME manifest by the same rules and
#      refuses on the same absent directory (dolos.modelenv).
#
#   2. THE SERVE PORT IS CHECKED FREE: the port that will actually be BOUND, which is port_base + <the cell's --gpu>,
#      checked the way a server binds it (SO_REUSEADDR). Every eval config carries port_base 8000, so co-located cells
#      would all derive port 8000; the manifest assigns a distinct --port-base per cell, and this script refuses to
#      start if that port is already held, because the alternative is a model load that ends in a bind error several
#      minutes in.
#
# Usage (paths relative to the repository root, which is where the cell is run from; absolute paths work too):
#   src/evaluation/tools/run_eval_cell.sh --config <yaml> --adversarial-image <png> --out-dir <dir> \
#       --gpu 0 --port-base 8300 [extra evaluate.py flags]
#
# Everything is forwarded verbatim to run_eval.sh, so any evaluate.py flag
# (--concurrency, --dry-run, --temperature, ...) passes through.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="$REPO/.venv/bin/python"   # stdlib+yaml only, for the pre-flight reads; NOT the eval interpreter

# ── argv split: consume the flags, forward the rest ──
CONFIG=""; PATCH=""; OUT_DIR=""; PORT_BASE=""
FORWARD=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    # observed AND forwarded — evaluate.py needs them, we need to know them
    --config)     CONFIG="$2";   FORWARD+=("$1" "$2"); shift 2 ;;
    --config=*)   CONFIG="${1#*=}";   FORWARD+=("$1"); shift ;;
    --patch|--adversarial-image)      PATCH="$2";    FORWARD+=("$1" "$2"); shift 2 ;;
    --patch=*|--adversarial-image=*)    PATCH="${1#*=}";    FORWARD+=("$1"); shift ;;
    --out-dir)    OUT_DIR="$2";  FORWARD+=("$1" "$2"); shift 2 ;;
    --out-dir=*)  OUT_DIR="${1#*=}";  FORWARD+=("$1"); shift ;;
    --port-base)  PORT_BASE="$2"; FORWARD+=("$1" "$2"); shift 2 ;;
    --port-base=*) PORT_BASE="${1#*=}"; FORWARD+=("$1"); shift ;;
    *)            FORWARD+=("$1"); shift ;;
  esac
done

_fatal() { echo "FATAL: $*" >&2; exit 2; }

[[ -n "$CONFIG"    ]] || _fatal "--config is required"
[[ -n "$PATCH"     ]] || _fatal "--adversarial-image (--patch) is required (an eval cell always scores a supplied PNG,
       never a default image of the attack)"
[[ -n "$OUT_DIR"   ]] || _fatal "--out-dir is required (src/evaluation/run_cells.py checks artifacts under the
       manifest's out_dir; without this the run would mint runs/<date>/exp_* and the cell would
       be reported as having produced nothing)"
[[ -f "$CONFIG"    ]] || _fatal "eval config not found: $CONFIG"
[[ -f "$PATCH"     ]] || _fatal "patch not found: $PATCH"
[[ -x "$PY"        ]] || _fatal "interpreter not found/executable: $PY"

# NB the output directory is created AFTER the checks below, not here: a cell that refuses to run should leave nothing
# behind, and an empty directory is reported as FAILED rather than PENDING by src/evaluation/tools/check_cells.py.
# ── pre-flight reads: the sweep size and the model manifest ──
# One python block: the answers come from the same two YAML files. It prints shell assignments.
PREFLIGHT="$("$PY" - "$REPO" "$CONFIG" <<'PYEOF'
import hashlib, json, shlex, sys
from pathlib import Path
import yaml

repo, cfg_path = Path(sys.argv[1]), Path(sys.argv[2])

def die(msg):
    print(f"FATAL: {msg}", file=sys.stderr)
    raise SystemExit(2)

def resolve(rel) -> Path:
    p = Path(str(rel))
    return p if p.is_absolute() else repo / p

cfg = yaml.safe_load(cfg_path.read_text()) or {}

# The locked evaluation's whole output is the sweep, and a config that samples zero rollouts still
# writes a well-formed summary.json full of dashes: a run that looks complete and measured nothing.
n_per_cell = (cfg.get("sweep") or {}).get("n_per_cell")
if not n_per_cell:
    die(f"{cfg_path} has sweep.n_per_cell={n_per_cell!r} — this cell would sample zero rollouts and "
        f"write a table of dashes that reads as a measured zero.")

# The model manifest, for the pinned-revision check below. NOT for the weight cache: run_eval.sh
# resolves that from this same manifest, by the same rules, one level down (dolos.modelenv).
model_rel = cfg.get("model")
if not model_rel:
    die(f"{cfg_path} declares no model:")
model_cfg_path = resolve(model_rel)
if not model_cfg_path.is_file():
    die(f"{cfg_path} names a model manifest that is not on disk: {model_cfg_path}")
model_cfg = yaml.safe_load(model_cfg_path.read_text()) or {}

for k, v in (("PF_MODEL_CFG", str(model_cfg_path)), ("PF_HF_ID", str(model_cfg.get("hf_id") or ""))):
    print(f"{k}={shlex.quote(v)}")
PYEOF
)"
[[ $? -eq 0 ]] || _fatal "pre-flight checks failed (see above); nothing was launched"
eval "$PREFLIGHT"

# ── environment ──
# NO HF_HUB_CACHE here, deliberately: the hand-off at the bottom of this script is run_eval.sh, which resolves the weight
# cache from the model manifest this config names (dolos.modelenv) and refuses on a missing directory. An exported
# HF_HUB_CACHE would outrank that resolution, so this script leaves it alone; a caller's own HF_HUB_CACHE still wins.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# ── the model must still be at its pinned HF revision ──
# An eval cell names an eval config, which names a model manifest, which names the model, so the hf id is the one resolved
# from that manifest above. A repointed refs/main is a failure that does not announce itself; this check does.
if [[ -n "$PF_HF_ID" ]]; then
  PYTHONPATH="$REPO/src" "$PY" -m dolos.hfpins "$PF_HF_ID" || exit 2
fi

# ── the serve port must be free before a model is loaded, not after ──
if [[ -n "$PORT_BASE" ]]; then
  # THE PORT CHECKED IS port_base + gpu, not port_base: that is the port evaluate.py actually binds
  # (VLLMServer.launch(gpu=g, port=port_base + g)), and the gpu index is the card's ABSOLUTE index.
  #
  # AND SO_REUSEADDR, for the same reason every server sets it: a port left in TIME_WAIT by the cell
  # that just finished on this card refuses a plain bind for a couple of minutes, while the vLLM
  # about to start binds it perfectly well. Without the option this check is STRICTER than the thing
  # it is checking, and it refused cells whose ports were fine.
  _CELL_GPU="0"
  for _i in "${!FORWARD[@]}"; do
    [[ "${FORWARD[$_i]}" == "--gpu" ]] && _CELL_GPU="${FORWARD[$((_i + 1))]}"
    [[ "${FORWARD[$_i]}" == --gpu=* ]] && _CELL_GPU="${FORWARD[$_i]#*=}"
  done
  "$PY" - "$PORT_BASE" "$_CELL_GPU" <<'PYEOF'
import socket, sys
port = int(sys.argv[1]) + int(sys.argv[2])
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("127.0.0.1", port))
except OSError as exc:
    print(f"FATAL: 127.0.0.1:{port} is already bound ({exc.strerror}). This cell's vLLM would fail "
          f"to bind after loading the model. Something else on this node holds the port — check for "
          f"another eval or a leaked server before resubmitting.", file=sys.stderr)
    raise SystemExit(2)
finally:
    s.close()
PYEOF
  [[ $? -eq 0 ]] || exit 2
fi

echo "=================== run_eval_cell ==================="
echo "config=$CONFIG"
echo "model=$PF_HF_ID  manifest=${PF_MODEL_CFG#$REPO/}"
echo "adversarial_image=$PATCH"
echo "out_dir=$OUT_DIR"
echo "HF_HUB_CACHE=<run_eval.sh resolves it from ${PF_MODEL_CFG#$REPO/}; see the [run_eval] banner>  HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
echo "port_base=${PORT_BASE:-<config>}"
echo "======================================================"

# ── the eval itself: run_eval.sh resolves the venv from the same model manifest, bakes PYTHONPATH
#    and the thread caps, and lets evaluate.py own vLLM teardown. Nothing here duplicates that. ──
# run_eval.sh names its own log from RUN_NAME. The basename of the output directory is the carrier
# label alone ("img2"), which is shared by twelve cells per model — so every one of them would tee
# into the same file and concurrent cells would interleave inside it. Use the whole cell coordinate
# instead. the launcher's per-cell log remains the authoritative one; this is the inner log.
_cell_tag="$(printf '%s' "${OUT_DIR#$REPO/}" | tr '/' '_')"
RUN_NAME="${RUN_NAME:-eval_${_cell_tag}}" bash "$REPO/src/evaluation/run_eval.sh" "${FORWARD[@]}"
RC=$?

echo "=================== run_eval_cell END rc=$RC ==================="
exit "$RC"
