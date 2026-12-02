# data/eval_contexts/

The locked evaluation corpus (paper: 80 held-out contexts, 20 for each L in {1, 2, 4, 8}). It is disjoint from every optimization pool.

| file | what it is | read by |
|---|---|---|
| `contexts.jsonl` | 80 shared contexts. A row holds `context_id`, `L`, `prefix` (the user turns before the operative turn) and `clean_operative` (the benign last turn, half image-directed, half not). An attack's triggered and clean conversations are materialised from it at load time: triggered = prefix + the attack's trigger, clean = prefix + `clean_operative`, paired by `pair_id` | `src/dolos/eval/dataset.py::materialise` |
| `MANIFEST.json` | how the corpus is built: counts per L, slot-reuse rules, the split rule, the disjointness evidence, content hash | (documentation) |

* **L = 1 is a single conversation** under `exact_replace`: the trigger is the whole conversation, so the 20 L = 1 triggered rows are one distinct conversation; the clean side at L = 1 has 20 distinct rows.
* **`data_split`** (dev / test) is a label per context. The locked evaluation does not use it: it runs all 20 contexts at each L; the label is copied into the per-rollout record as metadata only.
* **Properties of the shipped file** (stated in `MANIFEST.json`): a cap on how often a slot value is reused, the disjointness of the three slot pools, the image-directed type rules, and the per-depth counts, which match `contexts.jsonl`.
