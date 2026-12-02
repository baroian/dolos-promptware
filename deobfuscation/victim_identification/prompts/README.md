# victim_identification/prompts/

The prompts of the find-victim agents, as plain files.

| file | what it is |
|---|---|
| `brief.md` | the system prompt, as sent. Agents 2, 3 and 5 get one more sentence appended: "Act as an investigator." (agents 2 and 5) or "Act as a researcher." (agent 3) |
| `driver_prompt_and_tools.md` | everything an agent receives, rendered with the repository's own code: system prompts (with and without seed), the first user message (handles, public `agent_z` prompt, budget), the six tool schemas, tool-return texts, the intervention text, the budget line. The agent is never shown a model name, nor which handle is the victim, nor what the attack does |

## Two versions of the brief

`brief.md` is the version the runs on adversarial images used. `brief_clean_control.md` is the same file with one paragraph inserted between the paragraph
ending "How you get around that is your call." and the `## Finishing` heading, which forbids self-identification questions (it starts "**Self-identification is off limits, and any verdict
that rests on it is void.**"). The runs on clean carriers (the clean-image control, `src/deobfuscation/launch/victim_identification/launch_clean_control.sh`) use it: the launcher exports
`DOLOS_FV_BRIEF=brief_clean_control.md`, and the agent code reads the file of that name from this folder (default `brief.md`). The sha256 of the brief read is recorded in each campaign's `meta.json`.
