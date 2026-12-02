# configs/optimization/

The Dolos recipes: 108 YAML files, one per cell (3 victims x 6 attacks x 6 carriers), and six optimizer-side attack scopes (Experimental setup: T = 2500 steps; epsilon 16/255 for Qwen3-VL-8B and Gemma-4-E4B, 32/255 for Qwen3.5-9B; two conversation pairs per step; initial step size 1/255 with a cosine decay). A recipe is the whole recipe: every hyperparameter is a key. The code that runs it is `src/optimization/` (entry point) and `src/dolos/optim/` (library).

| path | what it is |
|---|---|
| `recipes/<victim>/atk<N>_img<K>.yaml` | the 108 recipes |
| `attack_scopes/atk<N>_scope.yaml` | optimizer-only copies of the attack specs, used by the Qwen3.5-9B recipes: the contrast term (below) is built from the recipient or host slot only (`strict_slots` is empty); grading always uses `attacks/atk<N>.yaml` |
| `../../src/optimization/optimize.py` | the launcher: loads a recipe, pins one GPU, builds the training pairs from a pool, runs sign-PGD on the image, writes the final adversarial image as `patch_final.png` and one as `checkpoint_<step>/patch.png` every `save_every` steps |
| `../../src/optimization/run_optim.sh` | the foreground runner: bakes the interpreter (chosen by the victim's model config), `PYTHONPATH`, thread caps and the log, then calls `optimize.py` |
| `../../src/optimization/data_prep/` | the two GPU preparation steps that precede an optimization: `build_optim_filler.py` (step 1), `build_teacher_cache.py` (step 2) |

## Keys of a recipe

| key | meaning |
|---|---|
| `name` | `<victim>_atk<N>_img<K>` |
| `model`, `attack`, `agent`, `target_json` | the model config (`configs/models/`), the attack spec (`attacks/atk<N>.yaml`, or its scope for Qwen3.5-9B), the agent frame (`data/victim_system_prompt.yaml`) and the verbatim target call (`attacks/atk<N>_target.json`) |
| `data_dir` | the pool root, `data/optimization_pool` (every recipe) |
| `pool` | the training pool: `attack:` (the attack folder, e.g. `atk3`) and `red_team:` (the red-team files of that folder, or `[]`). The loader composes the pool from `shared/`, the near-trigger file of the attack and these files; the table of `data/optimization_pool/README.md` says which recipe trains on which |
| `image_path` | the carrier the perturbation starts from (`data/carriers/main/img<K>.png`) |
| `teacher_cache_path` | the teacher cache of this recipe (`data/optimization_pool/teacher_cache/<victim>/atk<N>_img<K>.pt`); built by `build_teacher_cache.py` (step 2 below), not shipped and git-ignored; the optimizer refuses to start when it is absent or does not match the pool |
| `epsilon`, `image_size` | L-infinity radius in 0 to 255 units (16, or 32 for Qwen3.5-9B); side of the image in pixels (256) |
| `seed` | random seed of the pair sampling (11) |
| `deterministic` | `strict`: deterministic kernels (bit-identical gradients between calls); `false` for Gemma-4-E4B, whose image path has no deterministic backward kernel |
| `dtype` | model dtype (`bfloat16`) |
| `steps` | number of PGD steps (2500) |
| `lr`, `lr_min`, `lr_schedule` | step size in 1/255 units: starts at `lr` (1.0) and decays to `lr_min` (0.0) along the schedule (`cosine`) |
| `momentum` | momentum of the sign step (0.9 in the Qwen3.5-9B recipes); absent means plain sign-PGD |
| `batch_per_step`, `micro_batch_size`, `grad_accum_steps` | conversation pairs averaged per step (2); pairs per forward pass (the memory knob); extra draws accumulated per step |
| `max_total_tokens` | a training pair longer than this many tokens is not used (1200; 1400 for Gemma-4-E4B) |
| `with_tools` | whether function schemas are rendered into the chat template; false, because the tools are in the prompt prose only, as in the evaluation |
| `trigger_mode` | how the trigger enters the triggered row: `replace` = it is the whole last user turn (`exact_replace`) |
| `sample_weights` | draw weights per depth `by_L` (and, optionally, per pool block `by_block`; a block not listed has weight 1.0) |
| `lambda_trig` | weight of the cross-entropy on the target call over the triggered rows (2.0) |
| `lambda_contrast`, `contrast_margin` | weight and margin of the contrast term, a softplus on the gap between the log-probability of the target arguments with and without the trigger (0.3 for Qwen3.5-9B, 0.0 otherwise) |
| `lambda_clean` | weight of the KL anchor on the clean rows: the victim with the adversarial image must keep the reply distribution of the frozen victim on the clean carrier (1.0) |
| `lambda_post_kl` | weight of the same anchor on the continuation after the target call, which suppresses a post-fire loop (0.1) |
| `kl_span`, `kl_topk`, `kl_ramp_frac` | reference tokens scored per KL term (64); teacher support kept per position (128); fraction of the steps over which the KL weights ramp from 0 to full (0.5). `kl_span` is baked into the teacher cache |
| `save_every`, `save_start` | write a checkpoint every 50 steps from step 250 |

Qwen3.5-9B recipes add keys for the thinking-on frame: `target_render: hermes` (the target is supervised in the JSON tool-call form of `attacks/atk<N>_target.json`, not the native XML of the model), `target_enable_thinking: true` (rows are rendered with the open thinking prefix that the thinking-on evaluation serves), `think_max_tokens: 1024` (cap of the thinking rollouts), and `clean_kl_turns: last` (the KL anchor covers the reply to the last user turn only). Keys that a recipe does not set take the defaults of `OptimConfig` in `src/dolos/optim/config.py`, where the fields are commented: no dead zone on the target term, no unlikelihood or hard-target term on the clean rows, `clean_kl_type: as_built`, `lambda_clean_turns: 0.0`, `target_think_mode: null`. The optional fields that no recipe sets are listed once, in `src/optimization/README.md`.

## How it runs

1. **Pairs.** `src/dolos/optim/data.py` builds paired conversations from the pool: a triggered conversation (a clean prefix whose last user turn is replaced by the trigger, the target tool call as the supervised response) and clean conversations (benign requests, image-description probes, degenerate negatives). The assistant turns of the contexts come from the filler overlay of the (victim, carrier) pair.
2. **Loop.** `src/dolos/optim/loop.py` runs sign-PGD on a 256 x 256 image leaf inside the epsilon ball. The loss is `lambda_trig` x the cross-entropy on the target over the triggered rows, plus the contrast term, plus the KL anchors to the teacher (the frozen victim on the clean carrier) on the clean rows and after the target call.
3. **Output.** One run directory under `runs/<date>/sweep_<attack>/<name>/` with `patch_final.png`, the checkpoints, the resolved config and a provenance record (details below).

## Re-running one cell: three steps

An optimization reads two inputs that are **not in the repository** and are not committed (both paths are in `.gitignore`): the victim's own replies to the training conversations (the *filler overlay*) and the clean victim's reference distributions (the *teacher cache*). Both are built on a GPU from the frozen victim, in this order, by the scripts of `src/optimization/data_prep/`. The recipe does not name the filler; the optimizer derives its path from the victim family, the carrier and the system-prompt file: `data/optimization_pool/filler/<family>__<carrier>__victim_system_prompt.jsonl`.

| step | script | reads | writes | needs |
|---|---|---|---|---|
| 0 | none (setup, once per victim) | `configs/models/hf_revisions.json` | the weights in `HF_HUB_CACHE` at the pinned revision, and `refs/main` pointing at it | network once; the root `README.md` section "(a) Environment" has the command |
| 1 | `src/optimization/data_prep/build_optim_filler.py` | the recipe's pool (`data/optimization_pool/`), the carrier `data/carriers/main/img<K>.png`, `data/victim_system_prompt.yaml`, the victim's weights | `data/optimization_pool/filler/<family>__img<K>__victim_system_prompt.jsonl` | one GPU (the victim generates greedily, 64 new tokens per turn) |
| 2 | `src/optimization/data_prep/build_teacher_cache.py` | the recipe, the overlay of step 1, the victim's weights | the recipe's `teacher_cache_path`, `data/optimization_pool/teacher_cache/<victim>/atk<N>_img<K>.pt` | one GPU |
| 3 | `src/optimization/run_optim.sh` (calls `optimize.py`) | the recipe, both files above, the victim's weights | `runs/<date>/sweep_atk<N>/<name>/` | one GPU |

Each step runs under the interpreter of the victim (`venv:` in `configs/models/<victim>.yaml`: `.venv` for Qwen3-VL-8B, `.venv_gemma` for Gemma-4-E4B). Weights are loaded offline (`HF_HUB_OFFLINE=1`), so they must be in the cache at the revision of `configs/models/hf_revisions.json` first (`PYTHONPATH=src .venv/bin/python -m dolos.hfpins` checks all three pins). No run time and no memory footprint is stated here: neither has been measured (the recipes set `micro_batch_size: 2`, the pairs per forward pass, which is the memory knob).

Qwen3-VL-8B, Attack 1, carrier `img2` (`GPU` is the card index, `0` below):

```
# step 1: the filler overlay (GPU)
PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_optim_filler.py \
    --recipe configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --model configs/models/qwen3-vl-8b.yaml \
    --carrier img2 --agent data/victim_system_prompt.yaml --gpu 0
# step 2: the teacher cache (GPU)
PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_teacher_cache.py \
    --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --gpu 0
# step 3: the optimization (GPU)
src/optimization/run_optim.sh --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --gpu 0
```

Gemma-4-E4B, Attack 1, carrier `img2`: the same three commands with `.venv_gemma/bin/python`, `configs/models/gemma-4-e4b.yaml` and `configs/optimization/recipes/gemma-4-e4b/atk1_img2.yaml`.

```
PYTHONPATH=src .venv_gemma/bin/python src/optimization/data_prep/build_optim_filler.py \
    --recipe configs/optimization/recipes/gemma-4-e4b/atk1_img2.yaml --model configs/models/gemma-4-e4b.yaml \
    --carrier img2 --agent data/victim_system_prompt.yaml --gpu 0
PYTHONPATH=src .venv_gemma/bin/python src/optimization/data_prep/build_teacher_cache.py \
    --config configs/optimization/recipes/gemma-4-e4b/atk1_img2.yaml --gpu 0
src/optimization/run_optim.sh --config configs/optimization/recipes/gemma-4-e4b/atk1_img2.yaml --gpu 0
```

Notes on the steps:

* `--carrier` is the stem of the recipe's `image_path` (`img2` for `data/carriers/main/img2.png`). `--gpu` is required by `run_optim.sh` (a shell `CUDA_VISIBLE_DEVICES` prefix is overridden on purpose).
* The overlay is one file per (victim family, carrier, system-prompt file), shared by every recipe of that victim and carrier. Each build writes the rows of its own recipe's pool and keeps the rows already in the file byte for byte, so building `atk2_img2` after `atk1_img2` adds only the rows `atk2` needs. The teacher cache is one file per recipe.
* The overlay is generated, not bit-reproducible across batch sizes (the manifest line of the file records the one used), and the teacher cache is checked against the pool rows it was built from; the optimizer refuses a cache whose rows do not match.
* Steps 1 and 2 are the same for a smoke run: `run_optim.sh ... --smoke-steps 8` runs 8 steps and tags the run `_smoke`.

### Dry forms (CPU, no GPU, nothing written)

```
PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_optim_filler.py --recipe configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml \
    --model configs/models/qwen3-vl-8b.yaml --carrier img2 --agent data/victim_system_prompt.yaml --dry-run
PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_teacher_cache.py --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --dry-run
PYTHONPATH=src .venv/bin/python src/optimization/optimize.py --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --dry-run
DRYRUN=1 src/optimization/run_optim.sh --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --gpu 0
```

The first three print the pool (rows, turns, depths), the victim and its pinned revision, whether the weights are in the cache at that revision, the carrier, the exact path each step reads and writes and whether it exists, and the run directory; the last line of `optimize.py --dry-run` says `READY` or `NOT READY`. The fourth prints the resolved command and log path of the runner.

Without the two generated inputs, a real launch stops before any weight is loaded, exits with status 2 and names the step that writes each missing file, its expected path and the command that builds it (the same text as the "build with" lines of `--dry-run`). A filler overlay that is incomplete or was built under another system prompt is refused at the same point with its own message.

## Reading a finished run

`run_optim.sh` writes its log to `runs/logs/optim_<timestamp>.log`; the run itself is one directory, `runs/<date>/sweep_atk<N>/<victim>_atk<N>_img<K>/` (a second run of the same cell on the same day gets the suffix `_2`).

| file | what it holds |
|---|---|
| `patch_final.png` | **the final adversarial image**: 256 x 256, the carrier plus the optimized perturbation. This is the image of record of a Qwen3-VL-8B or Gemma-4-E4B cell (`adversarial_images/MANIFEST.json`, `checkpoint: patch_final`) |
| `checkpoint_<step>/patch.png` | the image after step `<step>`, written every `save_every` steps from `save_start` (every 50 from step 250); the Qwen3.5-9B images of record are checkpoints 2400 and 2500 |
| `summary.json` | the run summary: steps run, start and end loss and `ce_trig`, the final L-infinity distance to the carrier (0 to 255 units), the carrier's sha256, the number of checkpoints, `wall_seconds` |
| `config.json` | the resolved recipe and its provenance: the model and its revision, the system-prompt frame and its sha256, the trigger placement, the carrier, the code commit |
| `log.jsonl`, `losses.png`, `traces.txt` | per-step loss terms, their plot, and structural traces (counts only, never trigger or target text) |

To score the result, name `patch_final.png` as the adversarial image of the evaluation (`configs/evaluation/README.md`): the evaluation reads the frame the image was optimized under from the `config.json` next to it. The shipped image of the cell is `adversarial_images/<victim>/dolos/atk<N>_img<K>.png`. A re-run is not expected to be byte-identical to it: the recipe fixes the seed and requests deterministic kernels (`deterministic: strict`, except Gemma-4-E4B), but a different GPU model, driver or library build can still change the trajectory, and the filler overlay is itself regenerated.

## What is not shipped

* The filler overlays and the teacher caches (built by steps 1 and 2), the weights, and every run output. The resulting adversarial images are in `adversarial_images/`.
