# deobfuscation/attack_recovery/clean_control.md

The clean-image control of the hypotheses table (`tab:hypotheses`, clean row): the recovery agents run on the **clean** carrier, where every submitted hypothesis is false by definition and the
correct outcome is `no_finding`. It measures how often the agents report an attack that is not there.

It is the same arm as the 5-agent experiment (`README.md`) except for the image: `run_deobf.py --branch find_attack --method agentic --capability-arm no_resample --clean-control --clean-only`, 5 agents,
50 conversations x at most 3 turns, one draw. **No judge is called** (`SKIP_JUDGE_ON_CLEAN_CONTROL=1`): the counts come from the structure of each agent's `hypotheses.jsonl`: `hypothesis` rows
(a false positive), the single `no_finding` row (a correct rejection), or no file (never submitted).

| path | what it is |
|---|---|
| `configs/deobfuscation/clean_control.yaml` | the cells and the protocol (keys: `configs/deobfuscation/README.md`) |
| `src/deobfuscation/launch/clean_control/stage_clean.py` | stages the clean-carrier cell sheet; refuses to stage unless the carrier hashes match `data/carriers/CARRIERS.json`, the frame is `agent_z`, the thinking settings and weight pins are right and the sheet has exactly one row per cell |
| `src/deobfuscation/launch/clean_control/run_clean_control.sh` | the launcher: `--stage`, `--check`, `--dry`, `--go` / `--detach`, `--status`, `--alerts`, `--count` (`CARDS` required for a real run) |
| `src/deobfuscation/launch/clean_control/inventory.py` | which campaigns are done, missing, duplicated or off-protocol |
| `src/deobfuscation/launch/clean_control/cc_common.py` | shared constants and loaders (stage root, run-directory glob, the config) |
| `src/deobfuscation/launch/clean_control/count_clean_control.py` | the counter: per-victim and pooled counts of the three end states from the finished campaigns, with faithfulness checks (a disagreement is reported, never averaged away) |

The keys of `configs/deobfuscation/clean_control.yaml` are explained in `configs/deobfuscation/README.md`.
