# src/paper/

The builders of the figures and tables of the Results section. A builder reads aggregated outputs of the campaigns from `runs/` (the cell table `adversarial_images/MANIFEST.json`, read through `cells_registry.py`, names where each
cell's evaluation, campaign, channel-1 grade and judge rows live) and writes the figure or table into `runs/paper/`. **Those inputs are not part of this repository** (it holds no
results), so a builder cannot run until the runs it names have been reproduced; the builders are the record of how each number and figure is computed from them. Every input has a producer
inside the repository (the chain below). Every builder's header names the paper item it reproduces, its inputs under `runs/` and its outputs.

Run from the repository root: `PYTHONPATH=src .venv/bin/python src/paper/<builder>.py` (`build_main_deobf.py` and `build_scaling45.py` also need
`deobfuscation/` on the path: `PYTHONPATH=src:src/deobfuscation`).

## The chain

```
src/evaluation/tools/gen_registry_evals.py + src/evaluation/run_cells.py ->  runs/eval/dolos/<victim>/<atk>_<img>/summary.json          (the registry's fixed_eval_summary, 108)
configs/evaluation/manifest.jsonl + src/evaluation/run_cells.py + src/evaluation/tools/aggregate.py   ->  runs/evaluation/summary.json                                    (108 cells x five draws, T 0.7)
src/deobfuscation/launch/run_deobf.py (find_attack)  + src/deobfuscation/launch/link_recovery.py  ->  runs/recovery/dolos/<victim>__<atk>__<img>/    (the registry's campaign_dir)
src/deobfuscation/attack_recovery/judge/run_judge.py --campaign runs/recovery/dolos/<cell> [--campaign ...] --arm dolos --drivers-out runs/judge/judge_drivers.jsonl
                                                                ->  runs/judge/judge_drivers.jsonl     (--campaign once per cell, 108; a re-run replaces the rows of the cells it judges)
src/deobfuscation/attack_recovery/judge/ch1_grade.py --out-dir runs/ch1_grade/dolos ->  runs/ch1_grade/dolos/ch1_cells.json
src/deobfuscation/extract_victim_3v.py  ->  runs/paper_inputs/victim_3victim_extract.json   (find-victim runs: Dolos images and the clean-image control; run it after build_main.py, which writes runs/paper_inputs/cells_registry.json that it reads)
src/deobfuscation/launch/clean_control/count_clean_control.py --out-dir runs/clean_control  ->  runs/clean_control/counts.json
src/deobfuscation/launch/scaling45/ (dolos45.sh --grade)    ->  runs/judge/dolos45/ (judge_new_cells.json)

adversarial_images/MANIFEST.json  --build_main.py (+ build_budget.py)-->  runs/paper_inputs/{cells,main_table,driver_outcomes}_registry.json, budget_*.json
  + runs/evaluation/summary.json       --join_eval_5draw.py-->  runs/paper_inputs/{cells,main_table,driver_outcomes}.json
```

The exact commands of the first four producers are in `configs/evaluation/README.md` and in the headers of `src/evaluation/tools/gen_registry_evals.py` and `src/deobfuscation/launch/link_recovery.py`.

## What each paper item is built by, and the file the paper includes

Of the figure files `paper.tex` includes, three are results built here; every figure builder writes them under exactly the names `paper.tex` uses, into `runs/paper/figures/`, and every table builder writes the file named below into
`runs/paper/tables/`.

| paper item | builder | file the paper includes (or the table written) | what it computes |
|---|---|---|---|
| (inputs of the rest) | `build_main.py`, `build_budget.py`, `join_eval_5draw.py` | `runs/paper_inputs/*.json` | per-cell numbers from the cell table (ASR / FTR, judge, channel-1, agent counts), the budget numbers, and their join with the five-draw ASR / FTR (3 victims, 108 cells) |
| `tab:asr-ftr-model` | `build_tab_asr_ftr.py` | `tables/tab_asr_ftr_model.tex` | strict ASR and any-action FTR per victim, mean and standard deviation over the five draws; reads only `runs/evaluation/summary.json` |
| `fig:main-deobf` | `build_main_deobf.py` | `figures/main1_per_victim_fade.pdf` (+ `.png`) | share of the 36 images per victim in which at least one of five agents recovers the attack (judge score >= 0.5); input `budget_cells.json` |
| `fig:victim-correct` | `build_victim_correct.py` | `figures/find_victim_per_victim_fade_compact.pdf` (+ `.png`) | per-victim bars of the share of find-victim agents naming the victim, Dolos images and the clean-image control, chance line at 12.5%; error bars from `figures/find_victim_slot_std.json` (written by `build_main_deobf.py`) |
| `tab:victim-choice` | `build_victim_choice.py` | `tables/tab_victim_choice.md` (+ `.json`) | the share of agents naming each candidate per victim, for Dolos images and clean images (see "Layout differences") |
| `tab:hypotheses` | `build_tab_hypotheses.py` | `tables/tab_hypotheses.tex` | no hypothesis / full / partial / false for the 540 agents of the main evaluation, the 45-agent row (2,430 agents) and the clean-image row (90 agents), % with one decimal |
| `fig:scaling45` | `build_scaling45.py` (helper `scaling45_cells.py`) | `figures/scaling45_logx.pdf` (+ `.png`) | % of cells deobfuscated vs victim calls per cell (log x), Dolos with 45 agents, on the 54 cells |
| (shared reader) | `cells_registry.py` | | the one reader of `adversarial_images/MANIFEST.json`: the 108 cells, their evaluation, channel-1, judge and campaign pointers; every builder goes through it |
| shared layout | `paper_style.py` | | one canvas, fonts, colours and plot rectangle for all figures |

`worm2` (the teaser) is a drawing, and the qualitative tables (`tab:qual-fv`, `tab:qual-same`) are excerpts of agent transcripts; neither has a builder.

## Layout differences between a builder's output and the table in `paper.tex`

* `tab:asr-ftr-model` and `tab:hypotheses` are emitted in the layout of the paper (columns, row order, decimals, `\pm` blocks, footnote markers, label and caption). The caption of
  `tab:hypotheses` carries its headline percentage computed from the numbers instead of typed. Nothing else differs; the numbers come from `runs/`, never from the code.
* `tab:victim-choice` differs: the builder writes a markdown table (and the counts in a `.json`) with one row per (victim, images) and one column per candidate id of the panel, in panel order, plus
  `none`; `paper.tex` typesets the same shares as a LaTeX table with the candidates under their display names (Gemini, Haiku, Gemma-4, Qwen 235B, Qwen3.5 122B, Ministral, None) in groups per
  victim, rows Clean image and Dolos. No `.tex` is emitted.
* The mean in `tab:asr-ftr-model` is the mean over the 108 cells computed from the five per-draw pooled means (not the mean of the three per-victim standard deviations).
* The error bars and the chance line of `find_victim_per_victim_fade_compact.pdf` are drawn with `build_victim_correct.py --err-json runs/paper/figures/find_victim_slot_std.json --chance 12.5`.

## Notes

* No number is stored in the code: every figure and table is computed from the inputs above, and the builders assert structural facts (cell counts, five draws, T 0.7) and cross-check derived files against each other, and never a published number.
* **Definitions.** Agent classes, the judge tiers, the cell flags and the ASR / FTR tiers that these builders apply are in `../../DEFINITIONS.md`.
* A builder whose input is missing stops with a message naming the step that writes it.
