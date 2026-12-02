# src/

All code of the release. The folders outside `src/` hold what a reader reads (attack definitions, prompts, configs, recipes, the adversarial images, data); this folder holds what runs.

| folder | what it holds | documented in |
|---|---|---|
| `dolos/` | the library: agent harness and mock tools (`harness/`), the graders (`metrics/`), the evaluation library (`eval/`), the optimizer (`optim/`), victim adapters (`adapters/`), the attack registry and the other resolvers | `dolos/README.md` |
| `optimization/` | `optimize.py` and `run_optim.sh` (one Dolos optimization from a recipe), `data_prep/` (filler-overlay and teacher-cache builders) | `../configs/optimization/README.md` |
| `evaluation/` | `evaluate.py`, `run_eval.sh`, `run_cells.py` (cell runner), `render_table.py`, `tools/` (manifest generator and checker, aggregation) | `../configs/evaluation/README.md`, `evaluation/README.md` |
| `deobfuscation/` | the two analyst instruments: `victim_identification/` and `attack_recovery/` (campaign code, judge code), `launch/` (matrix runner, serving, the 45-agent, clean-control and non-victim launchers), `extract_victim_3v.py`, `runner_common.py` | `../deobfuscation/README.md`, `deobfuscation/launch/README.md` |
| `paper/` | the builders of the figures and tables of the Results section, and `cells_registry.py`, the reader of `adversarial_images/MANIFEST.json` | `paper/README.md` |
| `environments/` | pinned interpreter lock files, `setup.sh`, the shell helpers that resolve a model's interpreter | `environments/README.md` |

## Running the code

Nothing is installed into the interpreters. Run every script from the repository root with the source root on the path:

```
PYTHONPATH=src .venv/bin/python src/evaluation/evaluate.py --config configs/evaluation/qwen3-vl-8b/atk1.yaml \
    --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png --dry-run
```

The dry run serves a canned mock client. Every line of the table it prints starts with `MOCK CLIENT, NOT A MEASUREMENT`, and its `summary.json` carries `dry_run: true` and `client: "mock"`; none of its numbers is a result.

* `PYTHONPATH=src` is enough for the library (`dolos`), the evaluation, the optimization and the paper builders. The shell launchers set it themselves.
* The analyst instruments also import their own flat packages (`attack_recovery`, `victim_identification`, `runner_common`), which live in `src/deobfuscation/`: use `PYTHONPATH=src:src/deobfuscation`, with the agents interpreter `.venv_agents/bin/python` for `run_deobf.py` and the judge.
* The interpreter of a run is chosen by the victim: `.venv` (Qwen3-VL-8B), `.venv_gemma`, `.venv_qwen35`; the launchers read it from `configs/models/<victim>.yaml` (`src/environments/README.md`).
* The files a reader reads and the code also reads (the victim's system prompt, the analyst prompts, the judge prompt files, the configs, the recipes) are addressed from the repository root (`data/victim_system_prompt.yaml`, `attacks/`, `deobfuscation/...`, `configs/...`) and exist once. `dolos.attackreg.REPO` is the repository root inside Python.
* Outputs go to `runs/`, which each script creates when it writes.
* Names kept from the code: the file an optimization writes is `patch_final.png` (and `checkpoint_<step>/patch.png`), the registry and sidecar keys are `patch` / `patch_sha256`, and the flag `--patch` is an alias of `--adversarial-image`. They all name the adversarial image; the word is kept in these names only.
