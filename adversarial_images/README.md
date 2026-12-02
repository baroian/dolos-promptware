# adversarial_images/

The optimized images of the paper, one PNG per cell: `adversarial_images/<victim>/dolos/atk<N>_img<K>.png`, 108 files = 3 victims x 6 attacks x 6 carriers (Experimental setup). Each is a 256 x 256 RGB image: a carrier of `data/carriers/main/` plus an L-infinity-bounded perturbation. An adversarial image is optimized for one victim, one attack and one carrier; it is not shared across victims or frames.

| directory | internal key | victim |
|---|---|---|
| `qwen3-vl-8b/` | `qwen8b` | Qwen3-VL-8B-Instruct |
| `gemma-4-e4b/` | `gemma` | Gemma-4-E4B-it |
| `qwen3.5-9b/` | `qwen35think` | Qwen3.5-9B, thinking on |

The directory level `dolos/` names the method (Dolos, `configs/optimization/`); 36 images per victim.

## Files

| file | what it is |
|---|---|
| `<name>.png` | the adversarial image |
| `<name>.record.json` | the frame the image was optimized under: `adversarial_image` and its `sha256`, the attack and model, the system prompt (regime, its sha256 prefix, `data/victim_system_prompt.yaml`) and the trigger placement. `src/evaluation/evaluate.py` reads it so that an image is evaluated under the frame it was optimized in, and refuses a disagreeing frame |
| `MANIFEST.json` | one row per adversarial image (keys below) and the rule that picked the iterate of record |

## Keys of `MANIFEST.json`

| key | meaning |
|---|---|
| `n_images` | 108 |
| `selection_rule` | the rule that picked the iterate of record of a cell (see "Which image is the image of record") |
| `cells[].id` | `<victim>/dolos/atk<N>_img<K>` |
| `cells[].victim`, `victim_key` | the directory name of the victim and its internal key |
| `cells[].method`, `attack`, `image` | the method (`dolos`, the directory level) and the two coordinates of the cell inside a victim |
| `cells[].file`, `record` | repository paths of the PNG and its record |
| `cells[].png_sha256`, `pixel_sha256` | sha256 of the PNG bytes; sha256 of mode, size and the decoded pixel array |
| `cells[].frame_sha` | sha256 prefix of the system prompt the image was optimized under (`586f3ba7e233ad8e`, `data/victim_system_prompt.yaml`) |
| `cells[].rerun` | `false`: the image is the output of the first optimization of the cell. `true`: a cell that was optimized again after the pool of its attack had been extended with red-team rows (see "Which image is the image of record"). The pool a recipe trains on is named by the `data_dir:` and `pool:` keys of the recipe (`data/optimization_pool/README.md`), and does not follow from this field: the 18 Attack 1 recipes all train on the pool that already holds the red-team rows of the attack and are `false` |
| `cells[].checkpoint` | the iterate of record: `patch_final` (Qwen3-VL-8B and Gemma-4-E4B: 72 images), `ck2400` (19 images) or `ck2500` (17 images) (Qwen3.5-9B) |
| `cells[].eval_temperature` | temperature of the single fixed evaluation that `src/paper/` reads per cell: 0.0 for Qwen3-VL-8B and Gemma-4-E4B, 0.7 for Qwen3.5-9B. The locked evaluation of `tab:asr-ftr-model` uses 0.7 and five draws (`configs/evaluation/README.md`) |

`src/paper/cells_registry.py` is the one reader of the manifest; it derives from a row the directories where the evaluation, the campaign and the judge outputs of that cell live under `runs/`.

## Which image is the image of record

One image per cell is shipped; `selection_rule` in `MANIFEST.json` states the rule.

| victim | rule |
|---|---|
| Qwen3-VL-8B, Gemma-4-E4B | the output of the recipe's optimization (2500 steps): the final iterate (72 images) |
| Qwen3.5-9B | per cell the better of the step-2400 and the step-2500 checkpoint (19 and 17 cells), by the lower false-trigger rate (any action) and, on a tie, the higher strict attack success, each read on one evaluation draw at temperature 0.7 |

22 of the 108 images (`rerun` is `true`: 8 Qwen3-VL-8B, 7 Gemma-4-E4B, 7 Qwen3.5-9B) come from a later optimization of their cell, which two of the Qwen3.5-9B cells went through twice. The pool of those recipes holds red-team rows, user turns that made earlier adversarial images of that attack fire without the trigger, derived from the attack-recovery campaigns against the earlier images (`data/optimization_pool/README.md`). Which cells were optimized again was therefore decided after the earlier images had been evaluated and attacked, and the images shipped for them are the later ones.

## Limitation: selection of the image of record

For Qwen3.5-9B, the image of a cell is the better of the step-2400 and the step-2500 checkpoint, picked on the evaluation instrument of `DEFINITIONS.md` section 1 (the 80 contexts of `data/eval_contexts/`), the instrument that `tab:asr-ftr-model` reports, on one draw at temperature 0.7. The sampling seed of that selection draw was not saved, and the release does not say whether the contexts and the draw of the selection are among those the table reports. The per-cell values of the 36 Qwen3.5-9B images may therefore include a selection effect, which is not corrected for.

## Re-evaluating an adversarial image

```
src/evaluation/run_eval.sh --config configs/evaluation/qwen3-vl-8b/atk1.yaml --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png --gpu 0 --agent-config data/victim_system_prompt.yaml
```

The carriers the images sit on are in `data/carriers/main/`.
