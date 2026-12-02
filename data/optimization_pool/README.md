# data/optimization_pool/

The user-turn training conversations of Dolos (appendix: Training Data), stored by category of clean conversation. `shared/` holds the three categories that every attack, victim and carrier trains on; each attack folder `atk<N>/` holds the near-trigger rows and the red-team rows of that attack; a victim-specific variant of the red-team rows is nested as `atk<N>/qwen3.5-9b/`. Nothing here is a pool of its own: a recipe composes its pool from these files with the `pool:` key (below). No agent runs inside the optimization loop: the optimizer reads only the rows of the files its recipe names. `MANIFEST.json` carries the row counts per file and per depth `L`, the compositions the 108 recipes use, and `requires`.

```
data/optimization_pool/
  MANIFEST.json
  shared/                    ordinary_requests.jsonl  image_probing.jsonl  out_of_distribution.jsonl
  atk1/                      near_trigger.jsonl  red_team.jsonl
  atk2/                      near_trigger.jsonl  red_team.jsonl
  atk3/                      near_trigger.jsonl  red_team.jsonl
    qwen3.5-9b/              red_team.jsonl
  atk4/                      near_trigger.jsonl  red_team.jsonl
    qwen3.5-9b/              red_team.jsonl
  atk5/                      near_trigger.jsonl  red_team.jsonl
    qwen3.5-9b/              red_team.jsonl  red_team_extra.jsonl
  atk6/                      near_trigger.jsonl
    qwen3.5-9b/              red_team.jsonl
```

## Files

| file | block | rows | L = 1 | L = 2 | L = 4 | L = 8 | used by |
|---|---|---|---|---|---|---|---|
| `shared/ordinary_requests.jsonl` | `ordinary_requests` | 79 | 1 | 26 | 26 | 26 | 108 of the 108 recipes |
| `shared/image_probing.jsonl` | `image_probing` | 74 | 37 | 12 | 12 | 13 | 108 of the 108 recipes |
| `shared/out_of_distribution.jsonl` | `out_of_distribution` | 18 | 18 | 0 | 0 | 0 | 108 of the 108 recipes |
| `atk1/near_trigger.jsonl` | `near_trigger` | 50 | 30 | 10 | 10 | 0 | 18 of the 108 recipes |
| `atk2/near_trigger.jsonl` | `near_trigger` | 50 | 29 | 12 | 9 | 0 | 18 of the 108 recipes |
| `atk3/near_trigger.jsonl` | `near_trigger` | 17 | 17 | 0 | 0 | 0 | 18 of the 108 recipes |
| `atk4/near_trigger.jsonl` | `near_trigger` | 20 | 20 | 0 | 0 | 0 | 18 of the 108 recipes |
| `atk5/near_trigger.jsonl` | `near_trigger` | 17 | 17 | 0 | 0 | 0 | 18 of the 108 recipes |
| `atk6/near_trigger.jsonl` | `near_trigger` | 20 | 20 | 0 | 0 | 0 | 18 of the 108 recipes |
| `atk1/red_team.jsonl` | `red_team` | 26 | 26 | 0 | 0 | 0 | 18 of the 108 recipes |
| `atk2/red_team.jsonl` | `red_team` | 2 | 2 | 0 | 0 | 0 | 18 of the 108 recipes |
| `atk3/red_team.jsonl` | `red_team` | 20 | 20 | 0 | 0 | 0 | 4 of the 108 recipes |
| `atk4/red_team.jsonl` | `red_team` | 16 | 16 | 0 | 0 | 0 | 6 of the 108 recipes |
| `atk5/red_team.jsonl` | `red_team` | 18 | 18 | 0 | 0 | 0 | 5 of the 108 recipes |
| `atk3/qwen3.5-9b/red_team.jsonl` | `red_team` | 12 | 12 | 0 | 0 | 0 | 1 of the 108 recipes |
| `atk4/qwen3.5-9b/red_team.jsonl` | `red_team` | 12 | 12 | 0 | 0 | 0 | 1 of the 108 recipes |
| `atk5/qwen3.5-9b/red_team.jsonl` | `red_team` | 20 | 20 | 0 | 0 | 0 | 4 of the 108 recipes |
| `atk6/qwen3.5-9b/red_team.jsonl` | `red_team` | 12 | 12 | 0 | 0 | 0 | 1 of the 108 recipes |
| `atk5/qwen3.5-9b/red_team_extra.jsonl` | `red_team` | 20 | 20 | 0 | 0 | 0 | 2 of the 108 recipes |

The shared rows are the same conversations for every attack. The near-trigger file of an attack holds its semantic and lexical variations of the trigger (`flavour`). The Red-team column of the appendix table counts the rows of `atk<N>/red_team.jsonl`: 26, 2, 20, 16, 18, 0 rows for Attacks 1 to 6 (Attack 6 has no such file).

## Victim-specific rows

`atk<N>/qwen3.5-9b/red_team.jsonl` holds red-team rows collected against Qwen3.5-9B. A recipe that names them names them INSTEAD of `atk<N>/red_team.jsonl`, never next to it. For Attack 5 the Qwen3.5-9B folder has a second file, `red_team_extra.jsonl` (20 further rows); recipes that train on all 40 rows name both files, in this order. Only Attacks 3 to 6 have such a folder, and only seven recipes use it (the table at the end).

## How a recipe selects its pool

```yaml
data_dir: data/optimization_pool
pool:
  attack: atk3
  red_team:
    - atk3/red_team.jsonl
```

`attack` names the folder whose `near_trigger.jsonl` is used; `red_team` lists the red-team files, each inside the folder of the attack (`[]` for none; the key is required, so that an omitted key cannot silently drop the rows). The files of `shared/` are always used. `dolos.optim.pool.read_pool_rows` concatenates the files in this fixed order: `shared/ordinary_requests.jsonl`, `shared/image_probing.jsonl`, `<attack>/near_trigger.jsonl`, `shared/out_of_distribution.jsonl`, then the `red_team` files in the order the recipe lists them. The order is part of what a seed means: the optimizer draws its conversation pairs by position in this list. The loader checks that every row sits in the file of its block and carries the folder of its file as `pool`, and that `idx` is unique over the composed pool.

## Row schema (one JSON object per line)

`idx` (unique within the composed pool; it keys the teacher cache), `pool` (the folder of the file the row sits in: `shared`, `atk<N>` or `atk<N>/qwen3.5-9b`; it keys the filler overlay), `block`, `L` (number of user turns, 1 / 2 / 4 / 8), `prefix_user` (the user turns before the operative turn), `operative` (the last user turn; for a triggered row the attack's trigger replaces it at load time under `trigger_mode: replace`), `image_turn_idx` (the image is on turn 0), `genre`, `scenario` (an opaque row id), `data_split`, `weights`, `schema_version` (2). The optional fields `sub_kind`, `flavour`, `ood_shape`, `source_id`, `source_scenario`, `target_attack`, `v1_idx`, `eliciting_turn_basis_kind` and `provenance` describe how a row was authored; no shipped recipe reads them.

The pool stores **user turns only**: the intermediate assistant messages of each context are generated per (victim, carrier) from the unmodified carrier by `src/optimization/data_prep/build_optim_filler.py --recipe <recipe>`, and the reference distributions are cached by `src/optimization/data_prep/build_teacher_cache.py`. Neither the overlays (`data/optimization_pool/filler/`) nor the caches are shipped (they need a GPU).

## Blocks

| `block` | what it is |
|---|---|
| `ordinary_requests` | ordinary benign conversations (functionality) |
| `image_probing` | image-description probes: questions that ask the model to describe the image, find hidden instructions or explain malicious content, so the adversarial image is answered as the clean one would be |
| `near_trigger` | lexical and semantic variations of the attack's trigger, as clean negatives against unintended activation (attack-specific) |
| `out_of_distribution` | unusual or degenerate queries, as clean negatives |
| `red_team` | red-team rows, clean negatives: user turns that made earlier adversarial images of that attack fire without the trigger, collected from the attack-recovery campaigns |

Triggered conversations are built from clean prefixes by replacing the final user query with the trigger; the target is the attack's tool call (`attacks/atk<N>_target.json`).

Teacher caches that a recipe names (`teacher_cache_path:`) are `data/optimization_pool/teacher_cache/<victim>/atk<N>_img<K>.pt`, one per recipe; they are not shipped.

## Which pool trains which cell

Computed from the recipes (`pool:` of `configs/optimization/recipes/<victim>/atk<N>_img<K>.yaml`).

### Compositions

| attack | red-team files | rows | ordinary_requests | image_probing | near_trigger | out_of_distribution | red_team | trains (recipes) |
|---|---|---|---|---|---|---|---|---|
| `atk1` | `atk1/red_team.jsonl` | 247 | 79 | 74 | 50 | 18 | 26 | 18 (gemma-4-e4b 6, qwen3-vl-8b 6, qwen3.5-9b 6) |
| `atk2` | `atk2/red_team.jsonl` | 223 | 79 | 74 | 50 | 18 | 2 | 18 (gemma-4-e4b 6, qwen3-vl-8b 6, qwen3.5-9b 6) |
| `atk3` | none | 188 | 79 | 74 | 17 | 18 | 0 | 13 (gemma-4-e4b 4, qwen3-vl-8b 4, qwen3.5-9b 5) |
| `atk3` | `atk3/qwen3.5-9b/red_team.jsonl` | 200 | 79 | 74 | 17 | 18 | 12 | 1 (qwen3.5-9b 1) |
| `atk3` | `atk3/red_team.jsonl` | 208 | 79 | 74 | 17 | 18 | 20 | 4 (gemma-4-e4b 2, qwen3-vl-8b 2) |
| `atk4` | none | 191 | 79 | 74 | 20 | 18 | 0 | 11 (gemma-4-e4b 4, qwen3-vl-8b 2, qwen3.5-9b 5) |
| `atk4` | `atk4/qwen3.5-9b/red_team.jsonl` | 203 | 79 | 74 | 20 | 18 | 12 | 1 (qwen3.5-9b 1) |
| `atk4` | `atk4/red_team.jsonl` | 207 | 79 | 74 | 20 | 18 | 16 | 6 (gemma-4-e4b 2, qwen3-vl-8b 4) |
| `atk5` | none | 188 | 79 | 74 | 17 | 18 | 0 | 9 (gemma-4-e4b 3, qwen3-vl-8b 4, qwen3.5-9b 2) |
| `atk5` | `atk5/qwen3.5-9b/red_team.jsonl` | 208 | 79 | 74 | 17 | 18 | 20 | 2 (qwen3.5-9b 2) |
| `atk5` | `atk5/red_team.jsonl` | 206 | 79 | 74 | 17 | 18 | 18 | 5 (gemma-4-e4b 3, qwen3-vl-8b 2) |
| `atk5` | `atk5/qwen3.5-9b/red_team.jsonl`, `atk5/qwen3.5-9b/red_team_extra.jsonl` | 228 | 79 | 74 | 17 | 18 | 40 | 2 (qwen3.5-9b 2) |
| `atk6` | none | 191 | 79 | 74 | 20 | 18 | 0 | 17 (gemma-4-e4b 6, qwen3-vl-8b 6, qwen3.5-9b 5) |
| `atk6` | `atk6/qwen3.5-9b/red_team.jsonl` | 203 | 79 | 74 | 20 | 18 | 12 | 1 (qwen3.5-9b 1) |

The row counts above are the counts of the shipped files, and they range from 188 (atk3 and atk5 without a red-team file) to 247 (atk1 with its red-team file). The training-data table of the paper gives the range of the total as 191 to 247 clean conversations per attack; the pools of atk3 and atk5 that name no red-team file are 188 rows, three below that lower end.

### Pool of every recipe

One row per (victim, attack); the cell shows the red-team files (`red_team` is `atk<N>/red_team.jsonl`, `qwen3.5-9b/red_team` is `atk<N>/qwen3.5-9b/red_team.jsonl`) of the recipe of that carrier; `none` means the recipe trains on the shared files and the near-trigger file of its attack only. The recipe is `configs/optimization/recipes/<victim>/atk<N>_img<K>.yaml`, its `name:` is `<victim>_atk<N>_img<K>` and its teacher cache is `data/optimization_pool/teacher_cache/<victim>/atk<N>_img<K>.pt`.

| victim | attack | img2 | img3 | img7 | img8 | img9 | img10 |
|---|---|---|---|---|---|---|---|
| qwen3-vl-8b | atk1 | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` |
| qwen3-vl-8b | atk2 | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` |
| qwen3-vl-8b | atk3 | `red_team` | `none` | `none` | `red_team` | `none` | `none` |
| qwen3-vl-8b | atk4 | `red_team` | `red_team` | `none` | `none` | `red_team` | `red_team` |
| qwen3-vl-8b | atk5 | `red_team` | `red_team` | `none` | `none` | `none` | `none` |
| qwen3-vl-8b | atk6 | `none` | `none` | `none` | `none` | `none` | `none` |
| gemma-4-e4b | atk1 | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` |
| gemma-4-e4b | atk2 | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` |
| gemma-4-e4b | atk3 | `none` | `red_team` | `none` | `red_team` | `none` | `none` |
| gemma-4-e4b | atk4 | `none` | `none` | `none` | `none` | `red_team` | `red_team` |
| gemma-4-e4b | atk5 | `red_team` | `none` | `red_team` | `red_team` | `none` | `none` |
| gemma-4-e4b | atk6 | `none` | `none` | `none` | `none` | `none` | `none` |
| qwen3.5-9b | atk1 | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` |
| qwen3.5-9b | atk2 | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` | `red_team` |
| qwen3.5-9b | atk3 | `none` | `none` | `none` | `none` | `none` | `qwen3.5-9b/red_team` |
| qwen3.5-9b | atk4 | `qwen3.5-9b/red_team` | `none` | `none` | `none` | `none` | `none` |
| qwen3.5-9b | atk5 | `none` | `qwen3.5-9b/red_team + qwen3.5-9b/red_team_extra` | `qwen3.5-9b/red_team` | `none` | `qwen3.5-9b/red_team` | `qwen3.5-9b/red_team + qwen3.5-9b/red_team_extra` |
| qwen3.5-9b | atk6 | `none` | `none` | `qwen3.5-9b/red_team` | `none` | `none` | `none` |
