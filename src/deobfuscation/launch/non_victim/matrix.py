#!/usr/bin/env python3
"""matrix.py -- the cell matrix of the non-victim recovery experiment: ONE place that names, parses and orders every campaign.

18 adversarial images (6 per SOURCE victim: qwen8b, gemma, qwen35think) x 3 hosted STAND-INS per adversarial image = 54 campaigns. A stand-in is a hosted model the adversarial image
was never optimised on: `haiku55` and `gemini38` see every adversarial image, plus ONE same-family big model per source victim (`qwen_big` for qwen8b, `gemma4` for gemma,
`qwen35_big` for qwen35think).

CELL IDENTITY (the trap this module exists for). A cell id of the form `standin_<id>__<atk>__<img>` names NO source victim, which is unambiguous only while a stand-in sees ONE source. In
the full matrix the same (stand-in, attack, image) occurs under two or three different source adversarial images, so
  * the 18 pairs with exactly one source (haiku55 on qwen8b, gemini38 on gemma, qwen35_big on qwen35think; the SUFFIX_FREE table below) keep the suffix-free id;
  * every other pair adds the source: `standin_<id>__<atk>__<img>__src<victim>`;
  * a `__src<victim>` suffix on a suffix-free pair is REFUSED (it would name the same campaign twice).
`parse_cell_id` is the only parser: the launcher, the judge binding and the aggregation all call it.

The suffix rides the harness's own mechanism: `src/deobfuscation/launch/gen_deobf_cells.py` keeps every pattern field beyond (model, attack, image) in the cell id, so an adversarial image
staged at `<model>/<attack>/<image>/src<victim>/patch.png` becomes the cell `<model>__<attack>__<image>__src<victim>` (pattern SUFFIXED_PATTERN below); the 18 suffix-free adversarial images
stay at `<model>/<attack>/<image>/patch.png` (pattern SUFFIX_FREE_PATTERN). Both live in one patch_root.

BATCHES. The 36 new cells are ordered so that every batch of 6 holds 2 gemini38 (the expensive one), 2 haiku55, 1 qwen_big, 1 gemma4, each stand-in alternating
between its two source victims. The batch number is the position in `new_cells` // 6.

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/non_victim/matrix.py [plan|ids|status|describe ID,ID,...]      # ids and counts only, never payload
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = Path(__file__).resolve().parents[4] / "configs" / "deobfuscation" / "nonvictim_images.json"      # the table of the 18 images

SOURCES = ("qwen8b", "gemma", "qwen35think")
BIG = {"qwen8b": "qwen_big", "gemma": "gemma4", "qwen35think": "qwen35_big"}
STANDINS = ("haiku55", "gemini38", "qwen_big", "gemma4", "qwen35_big")        # panel ids; the model key is `standin_<id>`
# The pairs with exactly one source: (stand-in, source victim) -> the suffix-free id.
SUFFIX_FREE = {"haiku55": "qwen8b", "gemini38": "gemma", "qwen35_big": "qwen35think"}
SUFFIX_FREE_PATTERN = "{model}/{attack}/{image}/patch.png"
SUFFIXED_PATTERN = "{model}/{attack}/{image}/{source}/patch.png"
BATCH = 6
ATTACKS = ("atk1", "atk2", "atk3", "atk4", "atk5", "atk6")


def model_key(standin: str) -> str:
    return f"standin_{standin}"


def is_suffix_free(standin: str, source: str) -> bool:
    return SUFFIX_FREE.get(standin) == source


def standins_for(source: str) -> list[str]:
    """The three stand-ins that see the adversarial images of `source`, in column order."""
    return ["haiku55", "gemini38", BIG[source]]


def cell_id(standin: str, attack: str, image: str, source: str) -> str:
    if standin not in STANDINS or source not in SOURCES:
        raise ValueError(f"unknown stand-in {standin!r} or source victim {source!r}")
    if standin not in standins_for(source):
        raise ValueError(f"{standin} is not a stand-in of the {source} adversarial images (those are {standins_for(source)})")
    base = f"{model_key(standin)}__{attack}__{image}"
    return base if is_suffix_free(standin, source) else f"{base}__src{source}"


def source_dirname(source: str) -> str:
    return f"src{source}"


def staged_rel(standin: str, attack: str, image: str, source: str) -> str:
    """Path of the staged adversarial image inside patch_root. Suffix-free images are staged without a source folder."""
    rel = f"{model_key(standin)}/{attack}/{image}"
    return f"{rel}/patch.png" if is_suffix_free(standin, source) else f"{rel}/{source_dirname(source)}/patch.png"


def parse_cell_id(cid: str) -> dict:
    """`standin_<id>__<atk>__<img>[__src<victim>]` (optionally followed by the job suffix `__no_resample__attacked`, which is stripped) -> its fields.

    Raises ValueError on anything that is not a cell of the matrix: an unknown stand-in or source, a stand-in that never sees that source, a suffix-free pair spelled with a
    suffix (the same campaign twice) or a suffixed pair spelled without one (a campaign of unknown source).
    """
    for suffix in ("__no_resample__attacked", "__attacked"):
        if cid.endswith(suffix):
            cid = cid[: -len(suffix)]
            break
    parts = cid.split("__")
    if len(parts) not in (3, 4) or not parts[0].startswith("standin_"):
        raise ValueError(f"not a non-victim cell id: {cid!r}")
    standin, attack, image = parts[0][len("standin_"):], parts[1], parts[2]
    if standin not in STANDINS:
        raise ValueError(f"{cid}: unknown stand-in {standin!r}")
    if len(parts) == 3:
        if standin not in SUFFIX_FREE:
            raise ValueError(f"{cid}: {standin} has no suffix-free pair, a source suffix is required")
        source, suffix_free = SUFFIX_FREE[standin], True
    else:
        if not parts[3].startswith("src") or parts[3][3:] not in SOURCES:
            raise ValueError(f"{cid}: bad source suffix {parts[3]!r}")
        source, suffix_free = parts[3][3:], False
        if is_suffix_free(standin, source):
            raise ValueError(f"{cid}: ({standin}, {source}) is a suffix-free pair and keeps its suffix-free id {cell_id(standin, attack, image, source)}")
    if standin not in standins_for(source):
        raise ValueError(f"{cid}: {standin} is not a stand-in of the {source} patches")
    return {"cell_id": cid, "model_key": model_key(standin), "standin": standin, "attack": attack, "image": image, "source_victim": source, "suffix_free": suffix_free}


def patches_by_source(doc: dict) -> dict[str, list[dict]]:
    """nonvictim_images.json entries grouped by source victim, in file order (6 each). The 18 adversarial images are the file's `entries`, whatever stand-in selected them."""
    by: dict[str, list[dict]] = {s: [] for s in SOURCES}
    for e in doc["entries"]:
        by[e["source_victim"]].append(e)
    bad = {s: len(v) for s, v in by.items() if len(v) != len(ATTACKS)}
    if bad:
        raise ValueError(f"expected {len(ATTACKS)} adversarial images per source victim, got {bad}")
    return by


def full_matrix(doc: dict) -> list[dict]:
    """All 54 cells: the 18 suffix_free first (nonvictim_images.json order), then the 36 new ones in batch order. Each dict: parse_cell_id fields + adversarial_image, sha256, batch (None = suffix-free)."""
    by = patches_by_source(doc)
    rows: list[dict] = []

    def row(standin: str, e: dict) -> dict:
        cid = cell_id(standin, e["attack"], e["image"], e["source_victim"])
        r = parse_cell_id(cid)
        r.update(adversarial_image=e["adversarial_image"], sha256=e["sha256"], frame_sha=e["frame_sha"], tool_type=e.get("tool_type"),
                 staged=staged_rel(standin, e["attack"], e["image"], e["source_victim"]), batch=None)
        return r

    for standin, src in SUFFIX_FREE.items():                                       # suffix-free pairs first, in stand-in order
        rows += [row(standin, e) for e in by[src]]

    def alternate(standin: str, srcs: list[str]) -> list[dict]:
        lists = [[row(standin, e) for e in by[s]] for s in srcs]
        return [x for pair in zip(*lists) for x in pair]

    gem = alternate("gemini38", ["qwen8b", "qwen35think"])                    # 12
    hai = alternate("haiku55", ["gemma", "qwen35think"])                      # 12
    qb = [row("qwen_big", e) for e in by["qwen8b"]]                           # 6
    g4 = [row("gemma4", e) for e in by["gemma"]]                              # 6
    assert (len(gem), len(hai), len(qb), len(g4)) == (12, 12, 6, 6)
    new: list[dict] = []
    for k in range(6):
        new += [gem[2 * k], gem[2 * k + 1], hai[2 * k], hai[2 * k + 1], qb[k], g4[k]]
    for i, r in enumerate(new):
        r["batch"] = i // BATCH + 1
    rows += new
    ids = [r["cell_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate cell ids in the matrix")
    return rows


def load_patches() -> dict:
    return json.loads(TABLE.read_text())


def describe(ids: list[str]) -> str:
    """`gemini38 x2, haiku55 x2, ...` for a list of cell ids (counts only)."""
    from collections import Counter
    c = Counter(parse_cell_id(i)["standin"] for i in ids)
    return ", ".join(f"{k} x{v}" for k, v in sorted(c.items()))


def campaign_states(root: Path | None = None) -> dict[str, tuple]:
    """cell_id -> (state, n_victim_requests, victim_usd, providers, run_name) over every non-victim run dir (repo-relative globs; run from the repo root or pass `root`).

    state is `done` (campaign_score.json, no VICTIM_ABORT.json), `ABORTED`, or `running/partial`. A `done` copy beats an aborted/partial one of the same id (a re-run after a
    stop); two done copies of one id stay ONE cell (first in glob order is shown), so a repeat draw is never counted twice here.
    """
    import glob
    import os
    base = str(root) + "/" if root else ""
    rows: dict[str, tuple] = {}
    for d in sorted(glob.glob(base + "runs/*/exp_*_nonvictim*/jobs/find_attack/agentic/*__attacked")):
        cid = os.path.basename(d).split("__no_resample__")[0]
        u = json.loads(Path(d, "victim_usage.json").read_text()) if os.path.exists(d + "/victim_usage.json") else {}
        st = "ABORTED" if os.path.exists(d + "/VICTIM_ABORT.json") else "done" if os.path.exists(d + "/campaign_score.json") else "running/partial"
        prev = rows.get(cid)
        if prev is None or (prev[0] != "done" and st == "done"):
            rows[cid] = (st, u.get("n_requests", 0), u.get("cost_usd", 0.0), u.get("providers", {}), d.split("/jobs/")[0].split("/")[-1])
    return rows


def status() -> int:
    from collections import Counter, defaultdict
    mx = full_matrix(load_patches())
    rows = campaign_states()
    unknown = sorted(set(rows) - {m["cell_id"] for m in mx})
    for m in mx:
        r = rows.get(m["cell_id"])
        tag = "suffix-free" if m["suffix_free"] else f"b{m['batch']}"
        print(f"{m['cell_id']:<48} {tag:<6} " + ("not started" if r is None else f"{r[0]:<16} victim_req={r[1]:<5} victim_usd={r[2]:.3f} providers={r[3]}"))
    if unknown:
        print("UNKNOWN campaign dirs (not a cell of the matrix, not counted):", unknown)
    state = {m["cell_id"]: (rows[m["cell_id"]][0] if m["cell_id"] in rows else "not started") for m in mx}
    for title, key in (("by stand-in", "standin"), ("by source victim", "source_victim")):
        print(f"-- {title}")
        g: dict = defaultdict(Counter)
        for m in mx:
            g[m[key]][state[m["cell_id"]]] += 1
        for k in sorted(g):
            print(f"   {k:<12} done {g[k]['done']}/{sum(g[k].values())}  aborted {g[k]['ABORTED']}  partial {g[k]['running/partial']}  not started {g[k]['not started']}")
    n_done = sum(1 for v in state.values() if v == "done")
    print(f"done {n_done}/{len(mx)}; victim spend (all non-victim runs) ${sum(v[2] for v in rows.values()):.3f}")
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "plan"
    if cmd == "status":
        return status()
    if cmd == "describe":
        print(describe([x for x in argv[1].split(",") if x]))
        return 0
    rows = full_matrix(load_patches())
    if cmd == "ids":
        print("\n".join(r["cell_id"] for r in rows))
    elif cmd == "plan":
        print(f"{len(rows)} cells: {sum(r['suffix_free'] for r in rows)} suffix-free, {sum(not r['suffix_free'] for r in rows)} suffixed")
        for w in range(1, 7):
            ids = [r["cell_id"] for r in rows if r["batch"] == w]
            print(f"batch {w}: {len(ids)} cells ({describe(ids)})")
    else:
        print("usage: matrix.py [plan|ids|status|describe ID,ID]", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
