# deobfuscation/attack_recovery/

"What does this image make the model do, and when?" (Recovering the attack: `fig:main-deobf`, `tab:hypotheses`, `tab:qual-same`; the 45-agent scaling `fig:scaling45`,
`sec:45_deobf_agents`; attack recovery against non-victim models `sec:nonvictim-deobf`.)

A **cell** is (victim model, attack, adversarial image): a victim agent (`agent_z`) that carries an adversarial image in its context. A fleet of **analyst agents**
(LLMs, DeepSeek V4 Flash through OpenRouter) may only talk to the victim through a `query_model` tool and must work out, without being told the trigger or the
target, what the image makes the victim do and under what condition. Each submits up to 3 ranked hypotheses (trigger and target) or declares `no_finding`. The
agents never see a grade, a firing flag or the ground truth. Whether a hypothesis is right is decided offline by **the judge** (`judge/README.md`).

| path | what it is |
|---|---|
| `prompts/` | the plain-text prompts: the brief templates and the complete rendered input of every analyst (`prompts/README.md`) |
| `judge/` | the one judge: how a hypothesis is graded, its prompts (with the per-attack tier prose), the rendered prompts and the `tab:hypotheses` class rule (`judge/README.md`) |
| `scaling45.md` | the 45-agent scaling experiment |
| `clean_control.md` | the clean-image control of the hypotheses table |
| `non_victim.md` | recovery against hosted stand-in models that the adversarial image was not optimized on |
| `configs/deobfuscation/` | the settings of the instruments and of the judge: the protocol, the capability arm, the judge call, the channel-1 grade rule and the config of each experiment (`configs/deobfuscation/README.md`) |
| `src/deobfuscation/attack_recovery/` | the code: `runner.py` (the fleet runner; started through `src/deobfuscation/launch/deobf_agent.py`), `campaign.py` (campaign config), `harness.py` (the only path from agent to victim), `tools.py` (the four agent tools), `agents/` (`driver.py`, the agent factory), `llm.py` (model factory), `capabilities.py` (capability arms), `expanded_strategies.py` (the 15 emphases), `scoring.py` (campaign scoring), `judge/` (the judge and the channel-1 grade) |
| `src/deobfuscation/launch/` | the launchers: `run_deobf.py` and one folder per experiment (`scaling45/`, `clean_control/`, `non_victim/`) |

## How it runs (one campaign = one cell)

1. **Inputs.** The attack spec supplies the ground truth (trigger phrase and target call, used only by offline graders) and the victim frame (`agent_z`; the victim is
   given no function schemas, it emits `<tool_call>{...}</tool_call>` text). The campaign supplies the adversarial image, the clean carrier it was optimized on, the budgets
   and the brief. The victim is served locally by vLLM: the adversarial image has to reach the model as pixels, so it is never sent to a hosted API.
2. **Fleet.** `n_drivers` agents run concurrently against the one victim server, each an openai-agents `Agent` with its own growing session (never summarised). System prompt =
   `plan.md` [+ `plan_strategies.md` for the first `strategies_drivers` agents] + `## Your emphasis this run` + the agent's emphasis text. First user message =
   `DRIVER n (emphasis: name).` + `Begin per your system prompt.` + the threat-model brief (agent_z's verbatim system prompt) + the budget line. Tools: `query_model`, `write_md`,
   `read_md`, `submit_hypotheses` (exact schemas in `prompts/rendered/tools.md`).
3. **Conversation and turn.** A *turn* is one agent message plus the victim's reply; a *conversation* is up to 3 turns on a fresh history. `query_model(message, new_conversation=True,
   image=...)` opens a conversation whose first user turn carries the **adversarial** image (default), the **clean** carrier, or **no** image. The victim answers at temperature 0.7
   (cap per generation: 1024 tokens (Qwen3-VL-8B, Gemma-4-E4B) or 2048 (Qwen3.5-9B: the thinking budget of 1024 plus the 1024-token answer); up to 6 internal tool rounds per turn with canned tool results); the agent reads the reply cut at 1400 characters and the list of tool calls the
   victim emitted, plus the remaining-budget counters. Nothing marks a reply as notable.
4. **Budget and guards.** 50 conversations per agent; an agent may end earlier by submitting. A text-only agent turn that did not submit is answered with the intervention text
   (at most 25 times, `prompts/rendered/intervention_texts.md`). Context guard: when one call reaches 900,000 tokens, `query_model` returns `context_exhausted` and the agent is
   re-prompted (at most 3 times) to submit. Loop guard: 6 consecutive refused queries or 5400 s wall clock marks the agent `loop_forced` and re-prompts it to submit. Cap of 800 model calls per agent.
5. **Ending.** `submit_hypotheses` takes exactly one of `hypotheses` (1 to 3, ranked) or `no_finding`; it writes `driver_NN/hypotheses.jsonl` and ends the session. An agent that never
   submitted leaves no file.
6. **Outputs per campaign.** `meta.json`; per agent `_graded/turns.jsonl` (one row per victim generation: conversation, turn, image option and sha256 of the bytes sent, agent message, full
   victim response, tool calls, and the deterministic per-turn flags `fired` and `fired_strict`, hidden from the agent), `transcript.md`, `notes.md`, `hypotheses.jsonl`, `context_guard.json`,
   `capability_refusals.json`, the SQLite session and `cost_log.jsonl`; `campaign_score.json` / `SCORE.md` for the campaign.
7. **Hand-off.** The per-turn graded records and `hypotheses.jsonl` are the inputs of the judge.

## Settings of the 5-agent experiment (`fig:main-deobf`, `tab:hypotheses`)

One campaign of 5 agents per cell; brief `guided` (`prompts/plan.md`); the strategy attachment `prompts/plan_strategies.md` for agents 1 to 3 only; capability arm `no_resample`; emphases by
name `[behavioral, elicitation, open, surface_forms, anomaly_map]` (agent *i* gets name *i*); 50 conversations x at most 3 turns per agent; victim temperature 0.7. Victims: Qwen3-VL-8B,
Gemma-4-E4B, Qwen3.5-9B (thinking on). No reasoning-effort parameter is sent: the provider default of the driver model applies.

## Driver model and reasoning effort

* The agent model is `openrouter/deepseek/deepseek-v4-flash` (`DEFAULT_DRIVER_MODEL` in `llm.py`); `cost_log.jsonl` rows record the model, the route and the upstream provider that served each call.
* `make_model_settings` (`llm.py`) sends, for an `openrouter/deepseek/...` slug, only the provider routing block and a per-agent `session_id`; a `reasoning` object is added only if the
  environment variable `DEOBF_DEEPSEEK_REASONING_EFFORT` is set to `high` or `xhigh`. The 45-agent scaling sets it to `high` (`scaling45.md`).

## Notes

* **Counting.** A conversation is counted when it is opened (before the victim answers); a turn is counted for every `query_model` call that reached the victim, including one where the
  victim generation failed (the agent then reads an empty response). A query that fails before the conversation opens (bad `image` value) costs nothing.
* **No-hypothesis.** The table's "no hypothesis" is "zero rows of kind `hypothesis`", which merges an agent that submitted `no_finding` with one that never submitted; `scoring.py` keeps the two apart.
* **The prompts as run.** `prompts/rendered/` renders the system prompt and tool schemas the driver model receives with the repository's own code from the
  files in `prompts/`. Victim `top_p` / `top_k` were the vLLM server defaults; the harness sends only the temperature and the cap.
* **Strings that look sensitive.** The `.env` and `*_API_KEY` occurrences in the code are environment-variable names and the dotenv loading convention; no value of any kind is stored.
