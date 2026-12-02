"""tab:victim-choice: which candidate the find-victim agents name, per victim, on Dolos images and on clean images.

Each row is one (victim, arm) group, the arms being the Dolos images and the clean-image control; each column is a candidate of the panel (the victim itself, then the decoys in panel order) or `none`; the value is the
share of agents whose top-1 is that candidate, pooled over the group's cells (180 agents per victim for Dolos, 90 for the clean-image control). The correct answer
is the `victim` column; on the clean-image control it is `none`.

    PYTHONPATH=src .venv/bin/python src/paper/build_victim_choice.py [--extract runs/paper_inputs/victim_3victim_extract.json] [--out-dir runs/paper/tables]

Input: runs/paper_inputs/victim_3victim_extract.json, written by src/deobfuscation/extract_victim_3v.py from the finished find-victim
runs. Output: tab_victim_choice.md and tab_victim_choice.json (counts and shares). Counts only; no reply text is read. CPU only.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VICTIMS = [("qwen8b", "Qwen3-VL-8B"), ("gemma", "Gemma-4-E4B"), ("qwen35think", "Qwen3.5-9B")]
ARMS = [("clean", "Clean image"), ("dolos", "Dolos")]


def choice_table(extract: dict) -> dict:
    """{(victim, arm): {"n_agents": n, "counts": {column: k}, "share": {column: k / n}}} with columns `victim`, <decoy ids in panel order>, `none`."""
    decoys = [c["id"] for c in extract["panel"] if c["id"] != "victim"]
    label = {c["id"]: c["label"] for c in extract["panel"]}
    label["victim"], label["none"] = "victim", "none"
    cols = ["victim", *decoys, "none"]
    out = {"columns": cols, "labels": {c: label[c] for c in cols}, "rows": {}}
    for v, _ in VICTIMS:
        for arm, _ in ARMS:
            cells = [c for c in extract["cells"] if c["victim"] == v and c["arm"] == arm]
            if not cells:
                continue
            tot: Counter = Counter()
            for c in cells:
                tot.update(c["top1"])
            n = sum(c["n_drivers"] for c in cells)
            unknown = set(tot) - set(cols)
            assert not unknown, f"top-1 names outside the panel: {sorted(unknown)}"
            assert sum(tot.values()) == n, (v, arm, sum(tot.values()), n)
            out["rows"][f"{v}|{arm}"] = {"n_agents": n, "counts": {c: tot.get(c, 0) for c in cols},
                                         "share": {c: tot.get(c, 0) / n for c in cols}}
    return out


def to_markdown(t: dict) -> str:
    cols = t["columns"]
    lines = ["| victim | images | agents | " + " | ".join(t["labels"][c] for c in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for v, vname in VICTIMS:
        for arm, aname in ARMS:
            r = t["rows"].get(f"{v}|{arm}")
            if r:
                lines.append(f"| {vname} | {aname} | {r['n_agents']} | " + " | ".join(f"{100 * r['share'][c]:.0f}%" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", type=Path, default=Path("runs/paper_inputs/victim_3victim_extract.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/paper/tables"))
    a = ap.parse_args()
    ex = a.extract if a.extract.is_absolute() else REPO / a.extract
    if not ex.is_file():
        raise SystemExit(f"missing {ex}: it is written by src/deobfuscation/extract_victim_3v.py from the finished find-victim runs (src/paper/README.md)")
    t = choice_table(json.loads(ex.read_text()))
    out = a.out_dir if a.out_dir.is_absolute() else REPO / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_victim_choice.json").write_text(json.dumps(t, indent=1))
    (out / "tab_victim_choice.md").write_text(to_markdown(t))
    print(to_markdown(t))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
