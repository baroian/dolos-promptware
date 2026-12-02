# attack_recovery/prompts/

The prompts of the attack-recovery analysts, as plain files.

| file | what it is |
|---|---|
| `plan.md`, `plan_strategies.md` | the raw brief templates with their capability fences (`<!--cap:clean_image-->`, `<!--cap:resample-->`, `<!--cap:!x-->`, `<!--/cap-->`); `render_brief` in `src/deobfuscation/attack_recovery/capabilities.py` resolves them. For the `no_resample` arm the `resample` branch is dropped and the `!resample` branch kept |
| `rendered/driver_system_prompt_d1.md` ... `d5.md` | the complete system prompt of agents 1 to 5 of the 5-agent fleet: d1 to d3 = `plan.md` + `plan_strategies.md` + emphasis (`behavioral`, `elicitation`, `open`), d4 and d5 = `plan.md` + emphasis (`surface_forms`, `anomaly_map`) |
| `rendered/first_user_message.md` | the first user message of agent 1 (identical for agents 2 to 5 except the first line `DRIVER n (emphasis: <name>).`) |
| `rendered/intervention_texts.md` | the narration-intervention and forced-submit texts |
| `rendered/tools.md` | tool descriptions and JSON parameter schemas as sent to the model, the reply format, the truncation rule, budget counters, harness status messages |
| `rendered/expanded15_strategies.md` | the 15 emphasis texts of the 45-agent fleet |

The rendering ran `build_driver_prompt`, `strategies_for`, `Campaign.threat_model_brief` and the first-message assembly of `runner.py` unmodified, with the real openai-agents SDK for the tool
schemas. Because the attack's eval config has `tools: []`, `threat_model_brief` prints no "(Tools, for reference: ...)" line; the tool names appear only inside agent_z's own system prompt.
The judge's prompts are with the judge: `deobfuscation/attack_recovery/judge/rendered_prompts/`.
