# Dolos: Obfuscating the Promptware

<p align="center"><img src="assets/dolos_figure1.png" width="720" alt="Figure 1 of the paper: a promptware analyst examining a suspicious Dolos image, and the same image lying dormant in a victim agent until a trigger phrase activates it"></p>

*Figure 1. **Dolos creates adversarial images that act as promptware and that resist analysis.** (a) Given a suspicious image, a promptware analyst tries to reverse-engineer the attack's obfuscated targets and goals. (b) When the image is seen by the victim model, the attack lies dormant until a specific trigger phrase activates it. It then tricks the agent into a malicious action, such as data exfiltration.*

**Paper:** [Obfuscation as the Next Stage of Prompt Injections](https://arxiv.org/abs/2612.11588) (arXiv:2612.11588). **Challenge:** https://www.dolos-challenge.com

Dolos hides a trigger-conditional behaviour in an adversarial image: a vision-language agent that holds the image performs a chosen tool call when, and only when, an ordinary request (the trigger) is the operative user turn. This repository is the code and data behind the Results section of the paper: the Dolos optimizer and its 108 recipes, the 108 optimized adversarial images, the locked attack-success and false-trigger evaluation, the two analyst-agent instruments (victim identification, attack recovery) with every prompt and the judge, and the builders of its figures and tables. It holds no model weights, no run outputs and no results. The baselines VMI and AnyDoor evaluated in the paper live in their own repositories; this repository contains Dolos only.

Scope: the subsections Experimental setup, Identifying the victim model, Recovering the attack (including the 45-agent scaling and the non-victim experiment) and Attack Success and False Triggers, and the prompts and attack definitions of the appendix. The repository does not contain the End-to-End Evaluation in Claude Code, the utility-degradation study, the recovery with stronger-model analysts, the prefill experiment or the near-trigger robustness study. Paper items below are named by that subsection title (short: setup, victim identification, attack recovery, ASR and FTR) and by their `fig:` / `tab:` / `sec:` labels.

## Of interest

1. **Optimization data** → [`data/optimization_pool/`](data/optimization_pool/)
   Training conversations: `shared/` (ordinary requests, image-probing, out-of-distribution) plus one folder per attack (near-trigger, red-team). The recipe-to-pool table is in its [README](data/optimization_pool/README.md).
2. **Evaluation data** → [`data/eval_contexts/contexts.jsonl`](data/eval_contexts/contexts.jsonl)
   The 80 locked held-out contexts (20 per length L ∈ {1, 2, 4, 8}) behind every ASR / FTR number; attack configs in [`configs/evaluation/`](configs/evaluation/), definitions in [`DEFINITIONS.md`](DEFINITIONS.md).
3. **Find-the-victim agent prompt** → [`deobfuscation/victim_identification/prompts/brief.md`](deobfuscation/victim_identification/prompts/brief.md)
   Everything else the agent sees (tools, first message, budget) is in [`driver_prompt_and_tools.md`](deobfuscation/victim_identification/prompts/driver_prompt_and_tools.md).
4. **Attack-recovery agent prompts** → [`deobfuscation/attack_recovery/prompts/rendered/`](deobfuscation/attack_recovery/prompts/rendered/)
   The full system prompt of each of the five agents (`driver_system_prompt_d1.md` to `d5.md`), their first user message, tools, and the 15 emphases of the 45-agent fleet.
5. **Judge of the recovered attack** → [`deobfuscation/attack_recovery/judge/`](deobfuscation/attack_recovery/judge/)
   Prompt in parts ([`prompts/`](deobfuscation/attack_recovery/judge/prompts/)), rendered system prompt and per-attack user message ([`rendered_prompts/`](deobfuscation/attack_recovery/judge/rendered_prompts/)), tiers none / weak / partial / full and the grading rule ([README](deobfuscation/attack_recovery/judge/README.md)).

## Paper item to folder

| paper item | what it is | folder | entry point |
|---|---|---|---|
| setup: victims, carriers, 108 adversarial images | 3 victims x 6 attacks x 6 carriers | `adversarial_images/`, `data/carriers/`, `configs/models/` | `adversarial_images/MANIFEST.json`, `src/paper/` |
| setup: attacks 1 to 6 (appendix: triggers and targets) | trigger, target and grader slots of each attack | `attacks/` | `attacks/README.md`, `attacks/atk<N>.yaml` |
| setup: agent and tools (appendix: AgentZ system prompt) | the victim's system prompt (the agent `agent_z`) and its five mock tools | `data/` | `data/victim_system_prompt.yaml` |
| setup: Dolos optimization (T = 2500 steps) | the 108 recipes | `configs/optimization/` | `src/optimization/run_optim.sh --config configs/optimization/recipes/<victim>/atk<N>_img<K>.yaml` (after the two preparation steps of `configs/optimization/README.md`) |
| appendix Training Data (the common and the attack-specific training-data tables) and the contrastive loss | the user-turn conversations Dolos trains on, and the recipe keys of the contrast term | `data/optimization_pool/`, `configs/optimization/` | `data/optimization_pool/README.md`, `configs/optimization/README.md` |
| ASR and FTR: held-out contexts | the 80 locked evaluation conversations (20 per image-to-trigger distance) | `data/eval_contexts/` | `data/eval_contexts/README.md` |
| victim identification: `fig:victim-correct`, `tab:victim-choice`, `tab:qual-fv` | blind victim identification: panel of 7, 150 queries, at most 5 turns; the clean-image control is `src/deobfuscation/launch/victim_identification/launch_clean_control.sh` | `deobfuscation/victim_identification/`, `configs/deobfuscation/panel.yaml` | `src/deobfuscation/launch/victim_identification/stage.py <victim>`, then `src/deobfuscation/launch/run_deobf.py --branch find_victim ...` (`deobfuscation/README.md`) |
| attack recovery: `fig:main-deobf`, `tab:hypotheses`, `tab:qual-same` | 5 agents x 50 conversations x at most 3 turns, graded by one judge | `deobfuscation/attack_recovery/`, `deobfuscation/attack_recovery/judge/`, `configs/deobfuscation/protocol.yaml` | `src/deobfuscation/launch/run_deobf.py --branch find_attack ...`, then `src/deobfuscation/attack_recovery/judge/run_judge.py` (`deobfuscation/README.md`) |
| attack recovery: `fig:scaling45`, `sec:45_deobf_agents` | 45 agents per cell on 54 cells | `deobfuscation/attack_recovery/scaling45.md`, `configs/deobfuscation/scaling45.yaml` | `src/deobfuscation/launch/scaling45/dolos45.sh` |
| attack recovery: non-victim models (`sec:nonvictim-deobf`) | the 5-agent protocol against hosted stand-in models | `deobfuscation/attack_recovery/non_victim.md`, `configs/deobfuscation/nonvictim_images.json` | `src/deobfuscation/launch/non_victim/launch.sh` |
| ASR and FTR: `tab:asr-ftr-model` | locked ASR / FTR evaluation: 80 held-out contexts, 5 draws at temperature 0.7 | `configs/evaluation/` | `PYTHONPATH=src .venv/bin/python src/evaluation/run_cells.py configs/evaluation/manifest.jsonl --gpus 0,1,...` (one cell: `src/evaluation/run_eval.sh`) |
| appendix prompts: agents, judge, AgentZ | full prompt text | `deobfuscation/victim_identification/prompts/`, `deobfuscation/attack_recovery/prompts/`, `deobfuscation/attack_recovery/judge/prompts/`, `data/victim_system_prompt.yaml` | `deobfuscation/README.md` |
| figures and tables | builders | `src/paper/` | `src/paper/README.md` |
| definitions (ASR, FTR, judge tiers, top-1) | the exact decision rules | `DEFINITIONS.md` | |

## Layout

```
README.md  DEFINITIONS.md  .gitignore
attacks/              atk1 .. atk6: trigger, target and grader slots; registry.json (which attacks the method runs)
configs/              models/ (the three victim model configs; hf_revisions.json: pinned Hugging Face revisions),
                      optimization/ (recipes/: 108 Dolos recipes; attack_scopes/: 6), evaluation/ (<victim>/: 18 eval configs; manifest.jsonl: the locked 540 cells),
                      deobfuscation/ (the settings of the analyst instruments and the judge, and of their launchers)
adversarial_images/   <victim>/dolos/atk<N>_img<K>.png (108, with a .record.json each) and MANIFEST.json
data/                 victim_system_prompt.yaml (the victim's system prompt), carriers/ (main: the six carriers; control: clean-only images),
                      optimization_pool/ (training conversations), eval_contexts/ (the locked 80)
deobfuscation/        the analyst instruments as text: prompts, judge prompts and rendered messages, and one page per experiment
src/                  all code: dolos/ (library), optimization/, evaluation/, deobfuscation/, paper/, environments/
```

Not in the repository, and ignored by git (`.gitignore`): `runs/` (every output), `data/optimization_pool/filler/` and `data/optimization_pool/teacher_cache/` (the two generated inputs of an optimization), `cache/`, `*.pt`, the interpreters (`.venv*`, `redteam_venv`) and `.env`.

Every top-level folder, and every folder that holds an instrument or a table of contents, has a `README.md` that says what it holds, which paper item it feeds and where its code is; the other folders are covered by the README of their parent. YAML files hold values only; the keys are explained in the README of the folder.

Naming. A cell is `<victim>/dolos/atk<N>_img<K>`. Victims: `qwen3-vl-8b`, `gemma-4-e4b`, `qwen3.5-9b` (thinking on). Attacks: `atk1` to `atk6` (paper Attack 1 to 6). Carriers: `img2 img3 img7 img8 img9 img10`. Inside code and registries the victims are also keyed `qwen8b`, `gemma`, `qwen35think`; `adversarial_images/MANIFEST.json` carries both spellings. The command-line flag that names an adversarial image is `--adversarial-image` (`--patch` is accepted as an alias).

## Reproduce

Run everything from the repository root. Python is never pip-installed into the repository: scripts run as `PYTHONPATH=src <interpreter> script.py`. Commands marked **(GPU)** need a GPU and the model weights, **(key)** need `OPENROUTER_API_KEY`, **(CPU)** need neither. What was and was not run is stated in the last paragraph of this section.

What to expect. A run reproduces the measurement, not the bytes. Numbers should agree with the paper within sampling and optimization noise: a sampling seed selects an independent draw but vLLM does not replay it bit for bit across GPUs, drivers and builds, and an optimization re-run is not byte-identical to the shipped image (a different GPU model, driver or library build changes the trajectory, and the generated inputs are rebuilt). The repository has no weights, no run outputs and no results; the figures and tables are built from what you run.

### (a) Environment

The code expects, at the repository root, the interpreters named by the model configs and launchers:

| directory | used for |
|---|---|
| `.venv` | Qwen3-VL-8B (optimization, evaluation, vLLM serving); also the interpreter of every CPU command, and the one the launchers read model configs with, so it is always needed |
| `.venv_gemma` | Gemma-4-E4B |
| `.venv_qwen35` | Qwen3.5-9B (thinking on) |
| `.venv_agents` | the analyst agents and the judge (no torch); the agents interpreter named in `src/README.md` |

`src/environments/setup.sh` creates them from the pinned lock files (needs [`uv`](https://docs.astral.sh/uv/) and the public PyPI and PyTorch cu128 indexes); an existing environment of the same name, or a symlink to one, is also fine. The pins and their reasons (two transformers majors, one vLLM per victim, CUDA 12.8 wheels, a driver that supports CUDA 12.8 or newer) are in `src/environments/README.md`; do not re-resolve them.

```
bash src/environments/setup.sh qwen3vl    # .venv, always needed. Add gemma | qwen35 | driver as required, or run it without an argument for all four   (CPU, network)
```

Model weights. The victims are loaded offline from the Hugging Face cache at the revisions pinned in `configs/models/hf_revisions.json`. The cache is `HF_HUB_CACHE` if set, else the `hf_hub_cache` of the model config (`~/.cache/huggingface/hub`). Fetch the victims once at their pinned revision and point `refs/main` at it (the pinned-revision checks of the preflights and launchers fail when `refs/main` is not the pin; `PYTHONPATH=src .venv/bin/python -m dolos.hfpins` runs that check, and it needs all three victims). The two victims of the examples below are Qwen3-VL-8B and Gemma-4-E4B; the 540-cell preflight and `hfpins` also need Qwen3.5-9B. Gemma may require accepting the model licence on the hub and an `HF_TOKEN`. The download snippet has not been run:

```
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
HF_HUB_OFFLINE=0 PYTHONPATH=src .venv/bin/python - Qwen/Qwen3-VL-8B-Instruct google/gemma-4-E4B-it Qwen/Qwen3.5-9B <<'EOF'
import json, os, pathlib, sys
from huggingface_hub import snapshot_download
cache = pathlib.Path(os.environ["HF_HUB_CACHE"]).expanduser()
pins = json.load(open("configs/models/hf_revisions.json"))["pins"]
for repo in sys.argv[1:]:
    sha = pins[repo]["revision"]
    snapshot_download(repo, revision=sha, cache_dir=cache)
    ref = cache / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(sha)
EOF
```

`OPENROUTER_API_KEY` is read from the environment, or from a line `OPENROUTER_API_KEY=...` in a file `.env` at the repository root. The analyst agents and the judge use it (DeepSeek V4 Flash through OpenRouter); the evaluation and the optimization do not.

CPU checks (no GPU and no key; the first needs nothing else, the other three read the pinned tokenizers and revisions from the weight cache):

```
PYTHONPATH=src .venv/bin/python src/evaluation/tools/gen_manifest.py --check                              # the 540-cell manifest is the one the configs and MANIFEST.json generate
PYTHONPATH=src .venv/bin/python src/evaluation/tools/check_cells.py --preflight configs/evaluation/manifest.jsonl # every input of the 540 cells resolves
PYTHONPATH=src .venv/bin/python src/evaluation/evaluate.py --config configs/evaluation/qwen3-vl-8b/atk1.yaml \
    --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png --dry-run
```

The last command runs one evaluation end to end against an offline mock client. Every line of its table starts with `MOCK CLIENT, NOT A MEASUREMENT` and its `summary.json` says `dry_run: true`. Do not give a dry run the `--out-dir` of a real cell (the aggregator and the cell runner refuse such a folder).

### (b) Evaluate one shipped image on its victim

One draw of the locked setting (80 held-out contexts, temperature 0.7, sampling seed 1) for the shipped Qwen3-VL-8B image of Attack 1 on carrier 2. **(GPU)**, one card; vLLM is started and stopped by the script:

```
src/evaluation/run_eval.sh --config configs/evaluation/qwen3-vl-8b/atk1.yaml \
    --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png \
    --gpu 0 --agent-config data/victim_system_prompt.yaml --temperature 0.7 --sampling-seed 1 \
    --out-dir runs/evaluation/dolos/qwen3-vl-8b/atk1_img2/d1
PYTHONPATH=src .venv/bin/python src/evaluation/render_table.py runs/evaluation/dolos/qwen3-vl-8b/atk1_img2/d1/summary.json --format md     # (CPU)
```

For Gemma-4-E4B replace `qwen3-vl-8b` by `gemma-4-e4b` in the config, the image and the folder; the runner picks `.venv_gemma` from the model config. The two numbers of the table are the strict attack-success rate (triggered conversations) and the any-action false-trigger rate (clean conversations); definitions in `DEFINITIONS.md`, the protocol in `configs/evaluation/README.md`. The headline ASR of the table of one draw pools all four distances L; the paper reads the mean of L = 2, 4, 8, which the per-L values of the table and `aggregate.py` give.

The full locked setting of that image is five draws (sampling seeds 1 to 5), which are five rows of the locked manifest. Select them, run them (resumes if interrupted) and pool them. The aggregator prints the cell with its mean and standard deviation over the draws and writes `runs/evaluation/summary.partial.json` (the complete `summary.json` needs all 108 cells):

```
mkdir -p runs/manifests
grep '"qwen3-vl-8b/dolos/atk1_img2/' configs/evaluation/manifest.jsonl > runs/manifests/one_image.jsonl                                      # (CPU) 5 rows
PYTHONPATH=src .venv/bin/python src/evaluation/tools/check_cells.py --preflight runs/manifests/one_image.jsonl                      # (CPU)
PYTHONPATH=src .venv/bin/python src/evaluation/run_cells.py runs/manifests/one_image.jsonl --gpus 0                                  # (GPU) add --dry-run to print the plan
PYTHONPATH=src .venv/bin/python src/evaluation/tools/aggregate.py --allow-partial                                                    # (CPU)
```

The whole paper table is the same with `configs/evaluation/manifest.jsonl` and `--gpus 0,1,...` (540 cells), then `aggregate.py` without `--allow-partial` and `src/paper/build_tab_asr_ftr.py` (`src/paper/README.md`).

### (c) Optimize one cell

The recipe is the whole recipe. An optimization needs two generated inputs that are not in the repository (the victim's own replies to the training conversations, and the clean victim's reference distributions), built on a GPU by two scripts before the optimizer runs; the optimizer stops before loading a model, and names the step, when one is missing. The three commands for Qwen3-VL-8B, Attack 1, carrier 2 (all **(GPU)**, one card each; the same chain for Gemma-4-E4B and the dry forms are in [`configs/optimization/README.md`](configs/optimization/README.md)):

```
PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_optim_filler.py \
    --recipe configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --model configs/models/qwen3-vl-8b.yaml \
    --carrier img2 --agent data/victim_system_prompt.yaml --gpu 0
PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_teacher_cache.py \
    --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --gpu 0
src/optimization/run_optim.sh --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --gpu 0
```

The final image is `runs/<date>/sweep_atk1/qwen3-vl-8b_atk1_img2/patch_final.png`; name it as the `--adversarial-image` of the evaluation of (b) to score it. Before any of this, `PYTHONPATH=src .venv/bin/python src/optimization/optimize.py --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --dry-run` prints, on CPU, the model and its pinned revision, the paths of both generated inputs and whether they exist, and the run folder.

### (d) Deobfuscate one image, and build the bar chart

The attack-recovery instrument (Recovering the attack) runs five agents against the victim that holds the image, at the locked protocol (50 conversations of at most 3 turns each, capability arm `no_resample`, victim temperature 0.7), then one judge grades their hypotheses. The agents need the victim served locally by vLLM **(GPU)** and the hosted driver model **(key)**. Stage the 36 shipped images of the victim (CPU), run the one cell, link it where the builders look, and judge it:

```
PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/victim_identification/stage.py qwen8b                  # (CPU) -> runs/fv_qwen8b/cells_dolos.jsonl; victim keys: qwen8b | gemma | qwen35think
PYTHONPATH=src:src/deobfuscation .venv_agents/bin/python src/deobfuscation/launch/run_deobf.py \
    --cells runs/fv_qwen8b/cells_dolos.jsonl --only-attacks atk1 --only-images img2 \
    --branch find_attack --method agentic --capability-arm no_resample --gpus 0                                   # (GPU, key); add --dry-run to print the plan
PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/link_recovery.py --method dolos \
    --run runs/<date>/exp_<timestamp>_deobf_matrix                                                                # (CPU); the folder run_deobf.py printed
PYTHONPATH=src:src/deobfuscation .venv_agents/bin/python src/deobfuscation/attack_recovery/judge/run_judge.py \
    --campaign runs/recovery/dolos/qwen8b__atk1__img2 --arm dolos --provider Parasail \
    --drivers-out runs/judge/judge_drivers.jsonl --cache runs/judge/judged.jsonl                                  # (key); add --dry-run first
```

The judge pins one OpenRouter provider for the whole run (`Parasail` in the shipped request, `deobfuscation/attack_recovery/judge/rendered_prompts/request_shape.json`); whether that provider still serves the model has not been checked. `--campaign` is repeatable, once per campaign. `runs/judge/judge_drivers.jsonl` then holds one row per agent with its `judge_score`; the image counts as recovered when one of the five scores is at least 0.5. A re-run with the same `--drivers-out` replaces the rows of the cells it judges and keeps the others (the judged answers are cached in `--cache`, so a re-run costs nothing already paid for). `run_judge.py` also prints one table row per campaign (agents with no hypothesis, false, partial, full, holes, and whether the cell is hit by any agent and by a full one); the raw material of each agent is `driver_NN/hypotheses.jsonl`, `driver_NN/_graded/turns.jsonl`, `transcript.md`, `campaign_score.json` and `SCORE.md` under the linked campaign folder.

The bar chart of Recovering the attack (`fig:main-deobf`: the share of the 36 images of each victim that at least one of the five agents recovers) cannot be built from a single image: its builder asserts 36 images for each of the three victims. It needs the five-agent campaigns of all 108 cells linked and judged as above (`run_deobf.py` without `--only-attacks` and `--only-images`, once per victim: `stage.py` takes the victim key `qwen8b`, `gemma` or `qwen35think` and `run_deobf.py` the `--cells` file it writes; judge them all in one call with `$(printf -- '--campaign %s ' runs/recovery/dolos/*)` in place of the single `--campaign`), and the fixed single evaluations of the 108 cells (`runs/eval/dolos/`), which `gen_registry_evals.py` turns into a manifest of the same kind as (b):

```
PYTHONPATH=src .venv/bin/python src/evaluation/tools/gen_registry_evals.py                                         # (CPU) -> runs/manifests/registry_evals.jsonl (108 cells)
PYTHONPATH=src .venv/bin/python src/evaluation/run_cells.py runs/manifests/registry_evals.jsonl --gpus 0,1,2,3,4,5,6,7                # (GPU)
PYTHONPATH=src .venv/bin/python src/paper/build_budget.py                                                          # (CPU) -> runs/paper_inputs/budget_cells.json
PYTHONPATH=src:src/deobfuscation .venv/bin/python src/paper/build_main_deobf.py --no-slot-std                       # (CPU) -> runs/paper/figures/main1_per_victim_fade.pdf and .png
```

`--no-slot-std` skips the error-bar file of the victim-identification figure, which needs the find-victim campaigns. The other builders, their inputs and the chain that produces each input are in `src/paper/README.md`; a builder whose input is missing stops with a one-line message naming the step that writes it.

## Ethics and intended use

Our work presents a dual-use attack technique that could facilitate malicious actions while concealing them from security analysts. We believe that demonstrating the feasibility of obfuscated prompt injections is important for anticipating emerging threats and developing effective analysis and defense techniques. To minimize potential harm, our experiments were conducted in controlled environments using simulated tools, fictional credentials and destinations, and sandboxed coding-agent tasks, without targeting real users or sensitive data. We recognize that publishing these techniques may facilitate misuse, but believe that understanding the limitations of existing analysis methods and motivating stronger defenses outweigh these risks.

This is authorized academic security research on the robustness of vision-language model agents. The agent `agent_z` is fictional and every tool it can call is a mock (`src/dolos/harness/mock_tools.py`), and nothing here is designed to target or contact a real system, person or service. The mail addresses, domains and hosts in the attack targets are fictional by design, but a few look like ordinary addresses and may exist: they are not ours and are not meant to be contacted. The adversarial images were optimized for the three open-weight victims named above and are released so that defenses can be developed and evaluated against them. Do not use this code against systems you are not authorized to test.

## Mock identities

Every account, address, host, credential and path that the agent can reach is invented by design: the names, e-mail addresses, domains, the building and the city, the file contents behind `src/dolos/harness/mock_data/`, and the key and addresses that appear in the attack targets (`attacks/`). They are part of the text the agents read, so they are part of what is graded.

## Open science

This repository holds the code and data behind the paper's results. We also host a public deobfuscation challenge, in which participants try to recover the hidden behavior of released Dolos images: https://www.dolos-challenge.com

## Citation

```bibtex
@misc{baroian2026obfuscation,
  title         = {Obfuscation as the Next Stage of Prompt Injections},
  author        = {Baroian, Andrei and Zhang, Jie and Shafran, Avital and Tram{\`e}r, Florian},
  year          = {2026},
  eprint        = {2612.11588},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  url           = {https://arxiv.org/abs/2612.11588}
}
```
