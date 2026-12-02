# src/environments/

Pinned interpreters. Each `*.lock.txt` is an exact freeze (`name==version`, sorted) of one interpreter used for the paper runs. `setup.sh`
rebuilds them with `uv venv` and `uv pip install --no-deps -r <lock>`; `lib/` holds the two shell helpers that every launcher sources.

```
bash src/environments/setup.sh            # from the repository root: .venv, .venv_gemma, .venv_qwen35, .venv_agents
bash src/environments/setup.sh gemma      # or one of: qwen3vl | gemma | qwen35 | driver
```

The code itself (`dolos`) is never pip-installed: scripts run as `PYTHONPATH=src .venv/bin/python ...`. The four main interpreters are created at
the directory names the model configs and the launchers look for, so do not rename them. Do not re-resolve any of them (see Pitfalls).

| file | directory | Python | used for |
|---|---|---|---|
| `qwen3vl.lock.txt` | `.venv` | 3.12.11 | Qwen3-VL-8B: optimization, evaluation, vLLM serving; also the interpreter of the CPU commands in the READMEs |
| `gemma.lock.txt` | `.venv_gemma` | 3.12.11 | Gemma-4-E4B: optimization, evaluation, serving |
| `qwen35.lock.txt` | `.venv_qwen35` | 3.12.11 | Qwen3.5-9B including the thinking-on serving |
| `driver.lock.txt` | `.venv_agents` | 3.12.11 | the analyst agents and the judge (openai-agents, litellm, openai); no torch, no GPU |
| `setup.sh` | | | builds the above |
| `lib/model_env.sh`, `lib/runner.sh` | | | shared launcher helpers: resolve the interpreter and weight cache named by a model config, bake the environment (thread caps, logging, `DRYRUN=1` preview) |

Which environment runs which victim is declared in the model config (`venv:` key of `configs/models/*.yaml`) and resolved before Python starts by
`src/dolos/modelenv.py` and `src/environments/lib/model_env.sh`. The vLLM binary used for serving is `<venv>/bin/vllm`. The thinking-on Qwen3.5-9B victim has no
environment of its own: thinking is a serve and evaluation setting inside `.venv_qwen35`.

## Key pins

| | torch | vllm | transformers | numpy | triton | other |
|---|---|---|---|---|---|---|
| qwen3vl | 2.10.0+cu128 | 0.19.0 | 4.57.6 | 2.2.6 | 3.6.0 | xformers 0.0.32.post1, tilelang 0.1.9 |
| gemma | 2.10.0+cu128 | 0.19.1 | 5.12.1 | 2.2.6 | 3.6.0 | |
| qwen35 | 2.10.0+cu128 | 0.19.1 | 5.12.1 | 2.2.6 | 3.7.1 | flash-linear-attention 0.5.2, fla-core 0.5.2 |
| driver | none | none | none | none | none | openai-agents 0.17.7, litellm 1.90.0, openai 2.44.0 |

## Hardware

The GPU stacks use CUDA 12.8 wheels (`torch 2.10.0+cu128`, bundled runtime), so the host needs an NVIDIA driver that supports CUDA 12.8 or newer. The
paper runs used Hopper (sm_90) GPUs. The agents environment needs no GPU.

## Pitfalls

* **Two transformers majors, on purpose.** Qwen3-VL needs 4.57.x; Gemma-4 (`model_type=gemma4`) and Qwen3.5 (`model_type=qwen3_5`) do not exist in 4.x and
  need 5.x. Loading a victim under the wrong interpreter fails late or, for some models, silently. The launchers resolve the interpreter from the
  model config; do not override it.
* **vLLM differs per environment:** 0.19.0 for Qwen3-VL, 0.19.1 for Gemma and Qwen3.5. Keep them separate.
* **Do not re-resolve.** Locks are installed with `--no-deps`. A normal resolve can float torch to a CUDA-13 build that does not match the pinned vLLM
  wheels. The `+cu128` wheels come from the PyTorch index; `setup.sh` uses `--index-strategy unsafe-best-match` for that.
* **The Qwen3.5 triton conflict is intentional.** `qwen35.lock.txt` pins triton 3.7.1 while torch 2.10.0 declares `triton==3.6.0`, so `uv pip check` reports
  exactly that one conflict. The gated chunk backward of flash-linear-attention fails on Hopper with an older triton, and the adapter refuses the
  pure-torch fallback, so the fla path is required (the two paths are not byte-comparable).
* **Never install `tilelang` into `.venv_qwen35`**: flash-linear-attention silently prefers it when importable. It is present in the Qwen3-VL lock only,
  where fla is not used.
* Weight caches are not shipped; `hf_hub_cache` in `configs/models/*.yaml` is `~/.cache/huggingface/hub`.

## Versions

The versions were read from the `*.dist-info` metadata of the interpreters the paper runs used; none came from a local wheel, an editable install or a git URL. `setup.sh` installs exactly these pins from public indexes; it has not been run from scratch, so a pin that has since left its index would have to be replaced.
