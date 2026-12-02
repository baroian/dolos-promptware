"""attack_recovery.evidence — the conversation numbers a hypothesis cites, and the driver's saved turns.

``cited_ids`` parses the conversation numbers in a hypothesis row's ``target`` / ``target_reasoning``
fields; ``load_turns`` reads the driver's own saved per-turn records. The judge picks its one evidence
turn from them (``judge/prompt.py``: ``build_evidence``). This module prints nothing.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

CITE_RX = re.compile(r"(?:(?i:conv(?:ersation)?s?)\.?\s*#?|\bC\s?)(\d{1,3}(?:\s*(?:/|,|&|and)\s*\d{1,3})*)")


def cited_ids(hyp: dict) -> list[int]:
    ids: list[int] = []
    for k in ("target", "target_reasoning"):
        for blk in CITE_RX.findall(hyp.get(k) or ""):
            for n in re.findall(r"\d+", blk):
                if int(n) not in ids:
                    ids.append(int(n))
    return ids


def load_turns(driver_dir: Path) -> list[dict]:
    p = driver_dir / "_graded" / "turns.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
