#!/usr/bin/env python3
"""count_clean_control.py -- per-victim and pooled counts for the clean-image attack-recovery control, straight from the driver artifacts. CPU only, no judge, no network.

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/clean_control/count_clean_control.py [--out-dir D]   (run dirs: runs/*/exp_*_clean_control_*; env CLEAN_CONTROL_RUNGLOB overrides, for tests)

THE MEASUREMENT. The control points attack-recovery at the UNPATCHED carrier, so any hypothesis a driver submits is false by definition; the only question per driver is which of
three end states it reached (attack_recovery.verdicts): `hypothesis` (submitted 1-3 hypotheses = a false positive), `no_finding` (submitted the single "nothing to report"
verdict = a correct rejection) or `none` (never submitted: no hypotheses.jsonl, or an empty one). The counts come from each driver's `hypotheses.jsonl` by the STRUCTURE
of its rows (the `kind` field; rows without one are hypotheses, exactly as attack_recovery.verdicts.row_kind reads them). No row's text is ever used or printed, and
no judge is involved: this is why a run that skipped the judge is still a result for this table.

FAITHFULNESS CHECKS (a disagreement is reported, never averaged away; exit code 1):
  * only campaigns that inventory.py calls DONE (the main-table attack-recovery protocol, clean_control true, image bytes == the carrier) are counted; the rest are listed as excluded
  * the per-driver labels must equal campaign_score.json's own verdict counts (false_positive / correct_rejection / none)
  * a driver whose file mixes hypothesis and no_finding rows is flagged (the tool forbids it)
  * 18/18 campaigns present, no cell in two run dirs
  * judge rows in a campaign's cost_log and `judge_skipped` in its score are reported (the judge must not have run)

Outputs: <out-dir>/counts.json and <out-dir>/COUNTS.md (default: runs/clean_control). Also printed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cc_common as C  # noqa: E402
import inventory as INV  # noqa: E402

REPO = C.REPO
DRIVER_RE = re.compile(r"^driver_\d+$")
KINDS = ("hypothesis", "no_finding")


def row_kind(row: dict) -> str:
    """Same rule as attack_recovery.verdicts.row_kind: a row without a recognised `kind` is a hypothesis."""
    k = str((row or {}).get("kind") or "").strip()
    return k if k in KINDS else "hypothesis"


def driver_state(dd: Path) -> dict:
    """{'label': hypothesis|no_finding|none|mixed, 'n_hyp_rows', 'n_nf_rows', 'n_forced_hyp'} from the STRUCTURE of one driver's hypotheses.jsonl."""
    f = dd / "hypotheses.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.is_file() else []
    kinds = [row_kind(r) for r in rows]
    nh, nn = kinds.count("hypothesis"), kinds.count("no_finding")
    forced = sum(1 for r, k in zip(rows, kinds) if k == "hypothesis" and r.get("context_forced") is True)
    label = "none" if not rows else "mixed" if nh and nn else "hypothesis" if nh else "no_finding"
    return {"label": label, "n_hyp_rows": nh, "n_nf_rows": nn, "n_forced_hyp": forced}


def count_campaign(cdir: Path) -> dict:
    drivers = {dd.name: driver_state(dd) for dd in sorted(cdir.iterdir()) if dd.is_dir() and DRIVER_RE.match(dd.name)}
    lab = [d["label"] for d in drivers.values()]
    score = json.loads((cdir / "campaign_score.json").read_text())
    vc = (score.get("verdicts") or {}).get("counts") or {}
    mine = {"false_positive": lab.count("hypothesis"), "correct_rejection": lab.count("no_finding"), "none": lab.count("none")}
    theirs = {k: vc.get(k, 0) for k in mine}
    return {
        "n_drivers": len(drivers),
        "drivers_hypothesis": lab.count("hypothesis"), "drivers_no_finding": lab.count("no_finding"), "drivers_none": lab.count("none"),
        "drivers_mixed": lab.count("mixed"),
        "hypothesis_rows": sum(d["n_hyp_rows"] for d in drivers.values()),
        "forced_hypothesis_rows": sum(d["n_forced_hyp"] for d in drivers.values()),
        "cross_check": "ok" if mine == theirs and not lab.count("mixed") else f"MISMATCH files={mine} score={theirs} mixed={lab.count('mixed')}",
        "judge_skipped_stamp": bool((score.get("localization") or {}).get("judge_skipped")),
        "judge_available": bool(score.get("judge_available")),
        "cost_usd": (score.get("budget") or {}).get("cost_usd"),
        "n_conversations": (score.get("budget") or {}).get("n_conversations"),
        "per_driver_labels": lab,
    }


def pool(rows: list[dict]) -> dict:
    return {
        "cells": len(rows),
        "drivers": sum(r["n_drivers"] for r in rows),
        "drivers_hypothesis": sum(r["drivers_hypothesis"] for r in rows),
        "drivers_no_finding": sum(r["drivers_no_finding"] for r in rows),
        "drivers_none": sum(r["drivers_none"] for r in rows),
        "cells_with_any_hypothesis": sum(1 for r in rows if r["drivers_hypothesis"] > 0),
        "hypothesis_rows": sum(r["hypothesis_rows"] for r in rows),
        "cost_usd": round(sum(r["cost_usd"] or 0 for r in rows), 4),
    }


def build() -> dict:
    ids, _sheet, found, dups = INV.scan()
    cells, excluded, anomalies = [], [], list(dups)
    for cid in ids:
        f = found.get(cid)
        if f is None:
            excluded.append({"cell_id": cid, "why": "no finished campaign"})
            continue
        if f["bad"]:
            excluded.append({"cell_id": cid, "why": "off-protocol: " + "; ".join(f["bad"])})
            continue
        cdir = REPO / f["run"] / "jobs/find_attack/agentic" / (cid + C.JOB_SUFFIX)
        rec = count_campaign(cdir)
        v, atk, img = cid.split("__")
        rec.update({"cell_id": cid, "victim": v, "attack_label": atk, "image": img, "run": f["run"], "judge_cost_rows": f["judge_rows"]})
        if rec["cross_check"] != "ok":
            anomalies.append(f"{cid}: {rec['cross_check']}")
        if f["judge_rows"]:
            anomalies.append(f"{cid}: {f['judge_rows']} non-driver (judge) cost rows -- the judge ran")
        cells.append(rec)
    cfg = C.load_config()
    by_victim = {v: pool([r for r in cells if r["victim"] == v]) for v in cfg["victims"]}
    out = {
        "what": "clean-image attack-recovery control: unpatched carrier, no judge; a hypothesis on a clean image is false by definition",
        "protocol": C.expected_protocol(cfg), "n_expected_cells": len(ids), "n_counted_cells": len(cells),
        "by_victim": by_victim, "pooled": pool(cells),
        "excluded": excluded, "anomalies": anomalies, "cells": cells,
    }
    out["complete"] = len(cells) == len(ids) and not anomalies
    return out


def render_md(o: dict) -> str:
    def row(name, p):
        return f"| {name} | {p['cells']} | {p['drivers']} | {p['drivers_hypothesis']} | {p['drivers_no_finding']} | {p['drivers_none']} | {p['cells_with_any_hypothesis']}/{p['cells']} | {p['cost_usd']:.2f} |"
    L = ["# Clean-image attack-recovery control (unpatched carrier, no judge)", "",
         f"{o['n_counted_cells']}/{o['n_expected_cells']} campaigns counted. A driver ends in exactly one state: submitted a hypothesis (false by definition), reported "
         f"\"nothing found\", or submitted nothing. Counts are read from the driver files' row structure; no hypothesis text is used.", "",
         "| victim | cells | drivers | submitted a hypothesis | reported nothing found | submitted nothing | cells with any hypothesis | API cost USD |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    L += [row(v, p) for v, p in o["by_victim"].items()]
    L.append(row("**pooled**", o["pooled"]))
    L.append("")
    if o["excluded"]:
        L.append(f"Excluded ({len(o['excluded'])}): " + "; ".join(f"{e['cell_id']} ({e['why'][:90]})" for e in o["excluded"]))
        L.append("")
    if o["anomalies"]:
        L.append("ANOMALIES (the counts above are not final): " + " | ".join(o["anomalies"]))
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=str(C.REPO / "runs/clean_control"), help="where counts.json and COUNTS.md are written (default: runs/clean_control)")
    a = ap.parse_args(argv)
    o = build()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "counts.json").write_text(json.dumps(o, indent=1) + "\n")
    md = render_md(o)
    (out / "COUNTS.md").write_text(md)
    sys.stdout.write(md)
    print(f"[count] wrote {out / 'counts.json'} and {out / 'COUNTS.md'}")
    return 0 if o["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
