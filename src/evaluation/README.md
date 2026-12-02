# `src/evaluation/`

| path | what it is |
|---|---|
| `evaluate.py` | one evaluation: loads an eval config, serves the victim with vLLM (or connects to a running server, or uses the offline mock), runs the sweep, scores it, writes one run directory |
| `run_eval.sh` | the foreground runner of one `evaluate.py` job (interpreter from the victim's model config, thread caps, log) |
| `run_cells.py` | the executor of a cell manifest on the local GPUs |
| `render_table.py` | renders the locked table from `summary.json` files |
| `tools/gen_manifest.py`, `tools/gen_registry_evals.py` | the two cell manifests: the 540 locked cells (`configs/evaluation/manifest.jsonl`) and the 108 single evaluations the cell table points at (`runs/eval/...`) |
| `tools/check_cells.py` | pre-flight of a manifest (`--preflight`: schema, configs, images, duplicate ids and output folders) and the artifact check of a finished one |
| `tools/run_eval_cell.sh` | the runner named by every manifest row: checks the config and the pinned model revision, then calls `run_eval.sh` |
| `tools/aggregate.py`, `tools/per_attack.py` | pool the five draws of every cell into `runs/evaluation/summary.json`; per-attack cuts |

The measurement, its definitions and its commands are in `configs/evaluation/README.md` and `DEFINITIONS.md`; this file is about how a manifest is executed.

## A manifest row

One JSON object per line: `cell_id`, `method`, `model` (the victim's directory name), `attack`, `image`, `draw`, `agent`, `runner`, `args` (the argument vector of the runner),
`out_dir` and `expect_artifacts` (`summary.json`, `traces.txt`, `table.txt`, `records.jsonl`). A cell is finished when every expected artifact is present and non-empty; a
re-invocation skips finished cells, so an interrupted run resumes without a ledger.

## Placement, ports and statuses (`run_cells.py`)

* One cell runs on one GPU, with client-side concurrency, and a GPU holds one cell at a time; the executor runs as many cells side by side as it is given GPUs (`--gpus 0,1,...`).
* The `--gpu 0` and `--port-base` in a row are placeholders. `evaluate.py --gpu N` takes an absolute device index and the vLLM port of a cell is `port_base + gpu`, so the executor
  replaces both with its own slot assignment (ports from 9200 in steps of 64; `DOLOS_RUN_CELLS_PORT_BASE` moves the band, for a second concurrent run) and checks that the port is free before it starts the cell.
* Each cell runs in its own process group; a timeout or an interrupt of the executor ends the runner and the vLLM server it started.
* Status of a cell: `ok` (the runner exited 0 and every artifact is on disk); `refused` (no summary was written and the log carries one of the repository's own guard refusals: frame
  or placement of the image disagree with the evaluation); `incomplete` (a summary exists but the integrity gate of `evaluate.py` refused to certify it); `errored` (anything else).
* One log per cell, `runs/logs/run_cells/<run>/<cell id with / written as __>.log`; `--dry-run` prints the plan without a GPU; `--pool-only` re-pools what is on disk.

## Lanes, locks and providers

The evaluation has none. The analyst experiments (`src/deobfuscation/launch/`) have their own launchers; their settings (lanes per card, ports, retries, the hosted-model provider) are in
`src/deobfuscation/launch/README.md`.

`<victim>` is the directory name (`qwen3-vl-8b`, `gemma-4-e4b`, `qwen3.5-9b`) in the 540-row manifest and in `runs/evaluation/`, and the registry key (`qwen8b`, `gemma`, `qwen35think`) in the 108-row registry manifest of `gen_registry_evals.py` and in `runs/eval/`.
