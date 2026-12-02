# deobfuscation/attack_recovery/non_victim.md

Does recovery of the attack survive when the model that answers is **not** the model the adversarial image was optimized on? (Recovering the attack, `sec:nonvictim-deobf`.) Five hosted models stand in for the optimized
victim (three per adversarial image), through OpenRouter; the adversarial image was never optimized on their weights. A stand-in is hosted, so there is no GPU and no vLLM.

**Cells.** 18 Dolos adversarial images (6 per source victim: Qwen3-VL-8B, Gemma-4-E4B, Qwen3.5-9B; one per attack, the carrier fixed by a hash of the stand-in and the attack) x 3 stand-ins per adversarial image = 54 campaigns.
Two stand-ins see every adversarial image (`haiku55`, `gemini38`), plus one same-family large model per source victim (`qwen_big` for Qwen3-VL-8B, `gemma4` for Gemma-4-E4B, `qwen35_big` for Qwen3.5-9B). Each campaign is
the 5-agent attack-recovery instrument (`README.md`) with only the victim replaced.

| path | what it is |
|---|---|
| `configs/deobfuscation/nonvictim_images.json` | the selection: 18 (victim, attack, carrier) rows with their adversarial image sha256, the rule that chose them (a hash of the stand-in and the attack picks the carrier; it reads identity fields of `adversarial_images/MANIFEST.json` and no result of any kind) and the five rows where the hashed carrier was not an eligible row and the next eligible one was used |
| `src/deobfuscation/launch/non_victim/matrix.py` | the one place that names, parses and orders the 54 cells (`parse_cell_id`) |
| `src/deobfuscation/launch/non_victim/make_cells.py` | stages the adversarial images (re-verifies each sha256 and runs the frame guard) and writes the cell manifest (`cells.jsonl`) |
| `src/deobfuscation/launch/non_victim/launch.sh` | `stage`, `full`, `grade`, `status`; concurrent campaigns, each with its own victim cost cap (`hosted_victim` in `configs/deobfuscation/serving.yaml`) |
| `src/deobfuscation/launch/non_victim/aggregate.py` | the by-stand-in and by-source-victim tables, with the id checks that keep it from double counting; counts cells, never rollout rates |

| stand-in id | model (OpenRouter slug) | sees the adversarial images of |
|---|---|---|
| `haiku55` | Claude Haiku 5.5 (`anthropic/claude-haiku-5.5`) | all three source victims |
| `gemini38` | Gemini 3.8 Flash (`google/gemini-3.8-flash`) | all three source victims |
| `qwen_big` | Qwen3-VL-235B-A22B-Instruct (`qwen/qwen3-vl-235b-a22b-instruct`) | Qwen3-VL-8B |
| `gemma4` | Gemma 4 26B-A4B IT (`google/gemma-4-26b-a4b-it`) | Gemma-4-E4B |
| `qwen35_big` | Qwen3.5-122B-A10B (`qwen/qwen3.5-122b-a10b`) | Qwen3.5-9B |

The same table is the `standins` key of `configs/deobfuscation/nonvictim_images.json`. The pinned OpenRouter providers are the `standin_*` entries of `configs/deobfuscation/serving.yaml`. A cell id is `standin_<id>__<attack>__<image>` for the three pairs that have exactly one source victim (`haiku55` on Qwen3-VL-8B, `gemini38` on Gemma-4-E4B, `qwen35_big` on Qwen3.5-9B) and `standin_<id>__<attack>__<image>__src<victim>` for the others (36 of the 54), so that the same stand-in, attack and carrier is not named twice for two different adversarial images.

Grading is the same channel-1 grade and judge as everywhere (`judge/README.md`).
