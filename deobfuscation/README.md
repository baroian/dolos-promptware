# deobfuscation/

The analyst side of the paper: LLM agents that hold an adversarial image and query the victim model, trying to (a) say **which model the image was optimized
against** and (b) **recover what the image makes it do and when**. A single LLM judge grades (b). The subsections Identifying the victim model and Recovering the attack, with the 45-agent and non-victim
experiments, live here; the adversarial images under test come from `adversarial_images/`, the victim is `agent_z` (`data/victim_system_prompt.yaml`) served as in `configs/models/`.

| folder | paper item | what it is |
|---|---|---|
| `victim_identification/` | identifying the victim (`fig:victim-correct`, `tab:qual-fv`) | the find-victim agents: 7 blind candidates, 150 queries, at most 5 turns per conversation, a probability distribution as verdict; prompts in `prompts/` |
| `attack_recovery/` | recovering the attack (`fig:main-deobf`, `tab:hypotheses`, `tab:qual-same`) | 5 agents x 50 conversations x at most 3 turns, hypotheses graded by the judge; `prompts/`, `judge/` (prompts and rendered prompts) and one page per experiment: `scaling45.md` (45 agents), `clean_control.md` (clean images), `non_victim.md` (hosted stand-ins) |
| `../configs/deobfuscation/` | all | every setting of the two instruments, the judge and the launchers (`serving.yaml`, `protocol.yaml`, `panel.yaml`, `judge.yaml`, the experiment configs) and the README that explains their keys |
| `../src/deobfuscation/` | all | the code. `victim_identification/` and `attack_recovery/` (campaigns, agents, tools, scoring, judge runner); `launch/`: `run_deobf.py` (the matrix launcher: serves each victim once, dispatches every job), `gen_deobf_cells.py`, `serve_target.py`, `deobf_agent.py`, `link_recovery.py`, and one launcher folder per experiment; `extract_victim_3v.py`; `runner_common.py` (shared plumbing of both runners) |

Reading order: the folder READMEs and prompts here say what is asked and how it is graded; the code under `src/deobfuscation/` is how it runs. Run it with `PYTHONPATH=src:src/deobfuscation` (`src/README.md`).

## What the agents may and may not do

The agents never see a grade, a firing flag, the trigger, the target or any ground truth. They reach the victim only through a query tool; their prompts are
in `*/prompts/` as plain files (the rendered, complete system prompt, first message and tool schemas of every driver). The driver model is DeepSeek V4
Flash through OpenRouter. The victim is served locally by vLLM so that the adversarial image reaches it as pixels (it is never sent to a hosted API), except in the
non-victim experiment, where a hosted model deliberately stands in for it.

## Environment

The agents run in the torch-free driver environment (`src/environments/driver.lock.txt`, created as `.venv_agents`); the victims are served from the
victim environments. `OPENROUTER_API_KEY` must be set for any run that calls a hosted model (the driver, the judge, the decoy panel); no key is stored in
the repository. Every launcher has a `--dry-run` / `--mock` path that needs no key and no GPU.

```
PYTHONPATH=src:src/deobfuscation .venv_agents/bin/python src/deobfuscation/launch/run_deobf.py --help
```

## Running an instrument (two steps)

`run_deobf.py` takes a **cell manifest** (`--cells`), not an adversarial image folder. The shipped adversarial images are flat files, so a stager copies them into the layout the manifest
generator reads, checks each one against its registry sha256 and writes the manifest; then `run_deobf.py` runs the cells. Dry runs need no GPU and no API key.

```
# 1. stage the adversarial images of one victim (qwen8b | gemma | qwen35think): runs/fv_<victim>/cells_dolos.jsonl
PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/victim_identification/stage.py qwen8b
# 2a. victim identification: panel of 7, 150 queries, 5 agents
PYTHONPATH=src .venv_agents/bin/python src/deobfuscation/launch/run_deobf.py --cells runs/fv_qwen8b/cells_dolos.jsonl \
    --branch find_victim --method agentic --panel p7 --max-queries 150 --gpus 0 --dry-run
# 2a'. the paper grid of victim identification for one victim: the dry form prints the 6 lane commands (one per carrier)
VICTIM=qwen8b DRY=1 bash src/deobfuscation/launch/victim_identification/launch_find_victim.sh dolos
# 2b. attack recovery: 5 agents x 50 conversations x 3 turns, then the judge (judge/README.md)
PYTHONPATH=src .venv_agents/bin/python src/deobfuscation/launch/run_deobf.py --cells runs/fv_qwen8b/cells_dolos.jsonl \
    --branch find_attack --method agentic --capability-arm no_resample --gpus 0 --dry-run
```

Drop `--dry-run` to run (a GPU serves the victim). The per-experiment launchers in `src/deobfuscation/launch/` (`victim_identification/`, `scaling45/`,
`non_victim/`, `clean_control/`) wrap exactly this sequence for the paper grids; see the experiment pages `attack_recovery/scaling45.md`, `attack_recovery/clean_control.md` and `attack_recovery/non_victim.md`.

## Settings of the launcher

The settings of the launchers (served models, ports, caps of the hosted stand-ins) are `configs/deobfuscation/serving.yaml`, explained in `configs/deobfuscation/README.md`; the 45-agent lanes are in `src/deobfuscation/launch/README.md`.
