# src/dolos/

The Python package of the release: the agent harness, the graders, the evaluation library, the optimizer and the resolvers that optimization and evaluation share. It is imported with `PYTHONPATH=src` from the repository root (`src/README.md`).

| subpackage / module | what it holds | used by |
|---|---|---|
| `harness/` | the mock agent: `agent.py` (agent config loader), `rollout.py` (build the messages from a conversation spec and the adversarial image, drive one multi-turn `agent_z` rollout with tool rounds, caps and seeding), `parsing.py` (extract tool calls from a reply, JSON and XML forms), `mock_tools.py` (the canned tool backend) and its data `mock_data/` (the inbox and six fake files), `serving.py` (launch or connect to a vLLM server) | evaluation, analyst campaigns |
| `metrics/` | `asr.py` (the grader: any-action and strict), `ftr.py`, `channel1.py` (the deterministic channel-1 grade the judge uses to pick evidence), `deobf.py` (the substring-leak grade `grade_leak` that channel 1 reads), `prose.py` (slot matching shared with the grader) | evaluation, judge |
| `eval/` | the evaluation library: `config.py` (load an eval config), `dataset.py` (materialise triggered and clean conversations), `pipeline.py` (plan, shard, execute, merge, score), `render.py` (summary, traces, tables), `integrity.py`, `mock.py` (offline mock client) | `src/evaluation/evaluate.py` |
| `optim/` | the Dolos optimizer: `loop.py` (sign-PGD with the paired-contrastive loss), `loss.py`, `pgd.py`, `data.py` (pool to training pairs), `teacher.py` (teacher cache for the KL anchors), `model.py`, `config.py` (the resolved recipe, `OptimConfig`: the hyperparameters of a recipe are its fields, each with a comment) | `src/optimization/optimize.py` |
| `adapters/` | one adapter per victim family (`qwen3vl.py`, `qwen3_5.py`, `gemma4.py`) behind `get_adapter`, and the client factories (`clients/`) | optimizer, evaluation |
| `attackreg.py`, `placement.py`, `sysprompt.py`, `rolloutplan.py` | the attack registry and its launch guards, trigger placement, the system-prompt regime, the recorded rollout plan; each is the one resolver read by both optimization and evaluation | optimizer, evaluation |
| `modelenv.py`, `hfpins.py`, `provenance.py`, `data.py` | model-to-interpreter resolution, Hugging Face revision pins, run provenance, the evaluation-row schema check | launchers |
| `orclient.py`, `panel.py` | the OpenRouter client and the symmetric panel call used by victim identification | `src/deobfuscation/victim_identification/` |

`python -m dolos.sysprompt` (with `PYTHONPATH=src`) checks that every attack and every evaluation config resolves to the one system-prompt regime, `agent_z`.
