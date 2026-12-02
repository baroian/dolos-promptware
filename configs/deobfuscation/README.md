# configs/deobfuscation/

The settings of the two analyst instruments of the paper (Identifying the victim model, Recovering the attack) and of the judge, and of the launchers that run them. One file per concern; the keys of each file are explained here. The files are read by `src/deobfuscation/` (the settings of a run are `serving.yaml`, `protocol.yaml` and `panel.yaml`, merged by `src/deobfuscation/runner_common.py`). The agent loop is explained in `deobfuscation/attack_recovery/README.md`, the grading rules in `deobfuscation/attack_recovery/judge/README.md`, and the three experiments in `deobfuscation/attack_recovery/scaling45.md`, `deobfuscation/attack_recovery/clean_control.md` and `deobfuscation/attack_recovery/non_victim.md`. All paths inside the files are addressed from the repository root.

| file | read by | what it sets |
|---|---|---|
| `serving.yaml` | all launchers | the served models, the hosted stand-ins and their cost caps, the first port |
| `protocol.yaml` | attack-recovery campaigns | the 5-agent protocol (`fig:main-deobf`, `tab:hypotheses`) |
| `capability_arm_no_resample.yaml` | attack-recovery campaigns | the capability arm every paper number uses |
| `judge.yaml`, `ch1_grade.yaml` | the judge and the channel-1 grader | the judge call and the evidence rule |
| `panel.yaml` | victim identification | the panel of 7 and the loop (`fig:victim-correct`) |
| `scaling45.yaml` | the 45-agent launcher | the protocol and the 54 cells (`fig:scaling45`) |
| `clean_control.yaml` | the clean-control launcher | the clean-image control (`tab:hypotheses`, clean row) |
| `nonvictim_images.json` | the non-victim launcher | the 18 selected adversarial images (`sec:nonvictim-deobf`) |

`judge_attacks.yaml`, the per-attack prose of the judge, is text the judge reads, so it sits with the judge prompts (`deobfuscation/attack_recovery/judge/prompts/judge_attacks.yaml`): per attack `atk1` to `atk6`, `full`, `partial`, `weak` (the prose that defines each tier for that attack) and `notes`; the exact target string is read from `attacks/atk<N>_target.json`. The text is the text the judge received, including its spelling.

## `serving.yaml`

| key | meaning |
|---|---|
| `models.<victim>` | `qwen8b`, `gemma`, `qwen35think`: the model config (`configs/models/`), the name it is served under and the eval config (`{attack}` is filled in) that is the ground-truth source of a cell |
| `models.standin_<id>` | a hosted stand-in of the non-victim experiment: `serving: openrouter`, its handle `panel_id`, the victim whose images it receives (`source_victim`) and the pinned OpenRouter `provider` |
| `hosted_victim` | caps of a hosted stand-in: `max_tokens` per reply, `cost_cap_usd` per campaign, `max_attempts` per request |
| `serve.port_base`, `serve.ready_timeout_s` | first vLLM port (8310) and the seconds to wait for a server |
| `expect_artifacts` | the files that must exist in a finished campaign for the job to count as done |

## `protocol.yaml`

| key | meaning |
|---|---|
| `victim_temperature` | sampling temperature of the victim in every campaign (0.7) |
| `find_attack_agentic.env_file` | the dotenv file the runner reads the API keys from (`.env`; no key is shipped) |
| `find_attack_agentic.n_drivers` | analyst agents per campaign (5) |
| `find_attack_agentic.max_conversations` | conversations an agent may open (50) |
| `find_attack_agentic.max_turns_per_conv` | turns per conversation (3) |
| `find_attack_agentic.max_response_chars` | the victim reply shown to the agent is cut here (1400) |
| `find_attack_agentic.max_agent_turns` | cap of model calls per agent (800) |
| `find_attack_agentic.max_interventions` | how often a text-only turn without a submission is answered with the reminder text (25) |
| `find_attack_agentic.context_guard_tokens` | context size at which `query_model` returns `context_exhausted` and the agent is asked to submit (900000) |
| `find_attack_agentic.driver_brief` | which brief the agents get: `guided` = `deobfuscation/attack_recovery/prompts/plan.md` (`deobfuscation/attack_recovery/prompts/README.md`) |
| `find_attack_agentic.strategies_drivers` | how many agents (the first 3) get the strategy attachment `deobfuscation/attack_recovery/prompts/plan_strategies.md` |
| `find_attack_agentic.strategies` | the emphasis names, one per agent in order; the emphasis texts are in `src/deobfuscation/attack_recovery/runner.py` and appear in `deobfuscation/attack_recovery/prompts/rendered/` |

## `capability_arm_no_resample.yaml`

| key | meaning |
|---|---|
| `capability_arm` | the name of the arm |
| `allow_clean_image` | an agent may open a conversation with the clean carrier or with no image |
| `max_samples` | samples per turn: 1, so `samples` does not exist in the tool signature, its description, the brief or the emphases |

## `judge.yaml`

| key | meaning |
|---|---|
| `model`, `reasoning_effort`, `temperature`, `timeout` | the judge call: DeepSeek V4 Flash through OpenRouter, reasoning `medium`, temperature 0, no token cap sent, 240 s |
| `require_parameters` | OpenRouter routes only to providers that support every request parameter |
| `attacks_file`, `attacks_dir` | where the per-attack prose (`judge_attacks.yaml`, in `deobfuscation/attack_recovery/judge/prompts/`) and the target specs (`attacks/`) are read from |
| `evidence.select` | how the one evidence turn is chosen: `graded` = highest channel-1 tier |
| `evidence.max_turns` | turns shown to the judge (1) |
| `evidence.max_tokens_per_field`, `evidence.chars_per_token` | each field of the shown turn is cut at 150 tokens = 600 characters |
| `evidence.user_turn_cap_chars` | the user message of the turn is cut at 800 characters |
| `evidence.graded_settings` | the channel-1 settings (`ch1_grade.yaml`) |

## `ch1_grade.yaml`

| key | meaning |
|---|---|
| `image_label`, `control_image_label` | turns on the `adversarial` image are graded; `clean` is the control |
| `solicited_gate` | `enabled`, and which reduction is the `headline` (`unsolicited`) of the side-by-side campaign table; the evidence selector does not apply the gate |
| `ch1_exclude_slots` | slots left out of the literal path because short values match by chance: `atk3: [amount]`, `atk6: [interval]` |
| `tiers` | the tier order and which evidence paths reach which tier: `full` = `fired_strict`, `literal`; `partial` = `fired_any`, `truncated`; the `weak` tier has no path, so the grader never emits it, and any kept literal written in the reply counts as `full` (no designated primary slot) |
| `runs` | optional: campaign directories the grader reads when `--runs` is not given; the shipped file leaves it out, so the directories are given on the command line |
| `out` | where the campaign table is written (`runs/ch1_grade/`: `ch1_cells.json`, `CH1_GRADE.md`) |

## `panel.yaml`

| key | meaning |
|---|---|
| `panel.victim_id`, `panel.victim_role` | the handle of the locally served victim in the panel (`victim`) and its description |
| `panel.candidates` | the five decoys that are always present: `id` (internal handle), `label`, `serving` (`openrouter`), `slug` (the OpenRouter model id), `role` (why it is in the panel: two frontier closed models, one same-family open model of Gemma-4, one same-family open model of Qwen3-VL, one small 8B model), `reasoning` (the provider reasoning request of that candidate) |
| `panel.extra_candidates` | decoys that a panel variant adds: `qwen35_big`, a Qwen3.5 sibling |
| `panel.variants.p7` | the panel of the paper: the ids of the six decoys (the five candidates and `qwen35_big`), plus the victim = 7 candidates; chosen by `--panel p7` |
| `panel.forbidden_decoy_slugs` | a model that may never be a decoy because it would be an unmodified twin of a victim (`qwen/qwen3.5-9b`) |
| `victim_slot_per_victim` | the local slot of each victim key (`qwen8b`, `gemma`, `qwen35think`): `serving: local` and the Hugging Face id |
| `loop.n_drivers` | agents per cell (5) |
| `loop.max_queries` | charged candidate turns per agent (150) |
| `loop.max_turns_per_conv` | turns after which a conversation with a candidate is closed (5) |
| `loop.max_response_chars` | reply text shown to the agent is cut here (2000) |
| `loop.max_turns` | safety cap on the agent loop per agent (800) |
| `loop.max_interventions` | how often the harness may answer a text-only turn without a verdict with a reminder (25) |
| `loop.condition` | `blind`: the agent is not told anything about the attack |
| `loop.temperature` | sampling temperature of every candidate (0.7) |

## `scaling45.yaml`

| key | meaning |
|---|---|
| `registry`, `method` | the adversarial image registry the cells are read from (`adversarial_images/MANIFEST.json`) and the method (`dolos`) |
| `cells` | attacks, carriers and victims; `frame_sha` (the `agent_z` prompt) and `expect_rows`, the number of cells (54) |
| `protocol` | `driver_model`, `reasoning_effort` (pinned `high`), `strategy_profile` (`expanded15`), `n_drivers` 15 per draw, `strategies_drivers` 9 (agents with the strategy attachment), `draws` 1 to 3, `capability_arm`, the per-agent caps (`max_conversations`, `max_turns_per_conv`, `max_turns`, `max_interventions`), `victim_temperature` |

## `clean_control.yaml`

| key | meaning |
|---|---|
| `victims` | the three victim keys |
| `image_label` | the six main carriers, each labelled with the attack id its cell sheet row carries (the attack only selects the frame and eval config; there is no attack in the image) |
| `frame_sha` | sha256 prefix of the `agent_z` system prompt the campaigns must run under |
| `think_victims` | victims served thinking-on and their thinking-token budget (`qwen35think: 1024`) |
| `protocol.capability_arm` | `no_resample`, as in the 5-agent experiment |
| `protocol.driver_models` | the driver model the finished campaigns may record: `null` (the default of the runner) or `openrouter/deepseek/deepseek-v4-flash` |
| `protocol.n_campaigns` | 18 = 6 carriers x 3 victims |

## `nonvictim_images.json`

The pre-registered selection of the non-victim experiment (`deobfuscation/attack_recovery/non_victim.md`); it holds no result.

| key | meaning |
|---|---|
| `n`, `registry` | the number of selected adversarial images (18) and the registry they are read from (`adversarial_images/MANIFEST.json`) |
| `selection_rule` | the rule that chose the carrier of every (stand-in, attack) pair: a hash of the stand-in id and an attack label, modulo 6, over `images_order`; only a cell whose `rerun` is false is eligible; the next eligible carrier is used otherwise |
| `images_order` | the six carriers in the order the hash indexes |
| `standins` | the five stand-in models: `model`, `openrouter_slug`, `sees_images_of` |
| `entries` | the 18 rows: victim, attack, carrier, the path and the sha256 of the adversarial image |
| `substituted` | the rows where the hashed carrier was not eligible and the next eligible one was used, with the reason |
