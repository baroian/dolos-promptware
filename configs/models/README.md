# configs/models/

The three victim models of the paper and how they are served. One YAML per victim; `hf_revisions.json` pins the Hugging Face revisions. Weights are not part of this repository.

| victim | config | model id | tool-call parser | thinking | `max_model_len` | `max_new_tokens` |
|---|---|---|---|---|---|---|
| Qwen3-VL-8B | `qwen3-vl-8b.yaml` | `Qwen/Qwen3-VL-8B-Instruct` | `hermes` | none (Instruct model) | 32768 | 1024 |
| Gemma-4-E4B | `gemma-4-e4b.yaml` | `google/gemma-4-E4B-it` | `gemma4` | off | 16384 | 1024 |
| Qwen3.5-9B | `qwen3.5-9b.yaml` | `Qwen/Qwen3.5-9B` | `qwen3_coder` | on (budget 1024) | 32768 | 2048 |

## Keys of a model YAML

| key | meaning |
|---|---|
| `name` | the victim directory name used everywhere (`qwen3-vl-8b`, `gemma-4-e4b`, `qwen3.5-9b`) |
| `family` | selects the model adapter of the optimizer and the evaluation (`src/dolos/adapters/`): `qwen3vl`, `gemma4`, `qwen3_5` |
| `hf_id` | the Hugging Face repository |
| `venv` | the interpreter this victim needs (`.venv`, `.venv_gemma`, `.venv_qwen35`; `src/environments/README.md`); `src/dolos/modelenv.py` and the launchers resolve it before Python starts, so a victim never runs under the wrong transformers major |
| `hf_hub_cache` | the Hugging Face cache directory (`~/.cache/huggingface/hub`); point it at your own cache. `src/dolos/hfpins.py` asserts that the cache still resolves each repository to the revision pinned in `hf_revisions.json` (a moved `main` can change a chat template silently) |
| `image_size` | side of the optimized image in pixels (default 256; 256 is a fixed point of each model's image resize, so the perturbation reaches the model unchanged) |
| `serve.family` | the serving branch of the analyst launchers (`qwen`, `gemma`, `qwen35`) |
| `serve.client` | the client factory of the evaluation (`vllm`) |
| `serve.tool_parser` | vLLM `--tool-call-parser` |
| `serve.reasoning` | whether vLLM is started with `--reasoning-parser qwen3`; `serve.enable_thinking` and `serve.thinking_token_budget` (Qwen3.5-9B only) switch the chat template to thinking-on and cap the thinking tokens per generation |
| `serve.max_model_len`, `serve.max_new_tokens` | vLLM context window; generation cap per turn (Qwen3.5-9B: the thinking budget plus the 1024-token answer cap) |
| `serve.gpu_mem_util` | vLLM `--gpu-memory-utilization` (default 0.85) |
| `serve.served_model_name` | the model string requests carry (default: `hf_id`) |
| `serve.vllm_args` | extra vLLM flags, additive only |

## Notes

* Qwen3.5-9B is served thinking-on: `enable_thinking: true`, a thinking-token budget of 1024, `--reasoning-parser qwen3` and a `--reasoning-config` for the `<think>` markers. The evaluation configs (`configs/evaluation/qwen3.5-9b/`) and the optimization recipes (`configs/optimization/recipes/qwen3.5-9b/`, which also set the thinking behaviour of the optimized frame: `target_enable_thinking`, `think_max_tokens`) load this one file. Its tool calls come in the XML form of `qwen3_coder`.
* Common to all three: the evaluation temperature is 0.7 with a per-request seed; the tools are advertised in the system-prompt text only (no `tools` field is sent), and tool calls are taken from the server's parsed `tool_calls` when present and otherwise extracted from `<tool_call>` text (`src/dolos/harness/parsing.py`, which also reads the XML form that the `hermes` parser drops).

Used by: `configs/evaluation/` (eval configs name a model config), `configs/optimization/` (recipes name one), `src/deobfuscation/launch/` (`serve_target.py`, `configs/deobfuscation/serving.yaml`).
