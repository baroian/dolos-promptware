# `src/deobfuscation/launch/`

| path | what it is |
|---|---|
| `run_deobf.py` | the matrix launcher: takes a cell manifest, serves each victim once, dispatches every job (`--dry-run` prints the plan) |
| `gen_deobf_cells.py`, `serve_target.py`, `deobf_agent.py`, `link_recovery.py` | the cell-sheet generator, the victim server, the agent entry point and the linker of the recovery outputs |
| `victim_identification/` | `stage.py`, `launch_find_victim.sh` (`dolos`; `DRY=1` prints the lane commands), `launch_clean_control.sh` |
| `scaling45/`, `non_victim/`, `clean_control/` | one launcher per experiment (`dolos45.sh`, `launch.sh`, `run_clean_control.sh`), each with a dry form |

The reading order and the commands are in `deobfuscation/README.md`; this file lists the launchers.

## Settings of the launcher

The settings of every launcher are `configs/deobfuscation/serving.yaml` (the served models, the hosted stand-ins and their cost caps, the first port, the files a finished campaign must have), merged with `protocol.yaml` and `panel.yaml` by `src/deobfuscation/runner_common.py`. Their keys are explained in `configs/deobfuscation/README.md`.

## 45-agent launcher (`scaling45/launcher.yaml`)

`stem` and the run directories, `judge_provider`, `layouts` (lanes per victim for a given number of cards), `default_cards`, `launch` (first vLLM port, seconds between starts, retries of a
failed campaign, drain and monitor intervals) and `protocol.max_parallel_jobs` (campaigns at a time per lane) say where and how fast the 54 x 3 campaigns run, not what they measure.
`locks.sh` keeps one lock directory per victim so that two launches do not serve the same victim twice.
