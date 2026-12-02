#!/usr/bin/env python3
"""lib.py -- staging, lane plan, inventory, effort gate, grade view and cost report of the 45-agent experiment. CPU only, no GPU, no network, no payload text (ids, shas, counts, cost and usage fields only).

    PYTHONPATH=src .venv/bin/python src/deobfuscation/launch/scaling45/lib.py <command>

    stage                         registry rows -> runs/dolos45/adversarial_images/<victim>/<atk>/<img>/d<n>/patch.png + INDEX.json + 3 per-victim cell manifests (one row per attack x carrier x draw)
    check                         static integrity: registry unchanged, staged bytes == INDEX == source, every cell row, frame sha of all victim x attack eval configs, HF pins
    plan                          the lane layout for CARDS and each lane's ordered cell list
    lane-cells --victim V --lane N   comma list of the lane's cell ids with no valid campaign (run order)
    status [--json]               inventory table; exit 0 only if every campaign is valid
    run-dirs                      one run dir per line (every dir matching the stem)
    gradeview                     runs/dolos45_gradeview/<run>/{configs->,jobs.jsonl} for the chosen campaigns (ch1 input), prints one dir per line
    chosen                        runs/dolos45/chosen.json (the ONE valid campaign per cell; the judge reads this)
    campaigns                     the campaign directory of every chosen campaign, one per line (the input of judge/run_judge.py --campaign)
    cost                          per-cell cost from the campaigns' own cost_log.jsonl
    effort-alerts                 one line per finished campaign whose effort record is missing or not the pinned effort (empty output = clean)
    cfg <dotted.key>              print one scaling45.yaml / launcher.yaml value (lists space-joined); victim <name> <hf_id|hf_hub_cache>   the victim's model-manifest fields

WHICH CAMPAIGN COUNTS FOR A CELL. A campaign dir `jobs/find_attack/agentic/<cell_id>__no_resample__attacked/` (cell_id = <victim>__<atk>__<img>__d<draw>) under any run dir of the stem is VALID iff
  (1) campaign_score.json exists (a running, killed or hung campaign never writes it);
  (2) meta.json matches the protocol of scaling45.yaml (15 drivers, 50 conv x 3 turns, expanded15, 9 attached = the first nine, the 15 strategy names, draw == the cell's draw, no_resample, T 0.7, victim model, driver flash);
  (3) the campaign's adversarial image bytes == the staged adversarial image (sha256 vs INDEX.json); (4) per_driver holds 15 entries; (5) its configs/<cell>/ campaign yaml exists in the run dir;
  (6) EFFORT: effort_record.json beside meta.json says every driver request carried reasoning effort `high` (see deobf_agent_dolos45.py); a campaign at the provider default is OFF-PROTOCOL, loudly.
Present but failing 2-6 is OFF-PROTOCOL: listed, never counted, never silently overwritten, and NOT re-run automatically (INCLUDE_OFF=1 re-runs them). If two valid campaigns exist for one cell the EARLIEST by score mtime wins and
the others are listed SUPERSEDED. Downstream (ch1, judge) read only the chosen set.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(os.environ.get("DOLOS45_REPO", str(__import__("pathlib").Path(__file__).resolve().parents[4])))
CONFIG = Path(os.environ.get("DOLOS45_CONFIG", str(REPO / "configs/deobfuscation/scaling45.yaml")))
sys.path[:0] = [str(REPO / "src"), str(REPO / "src" / "deobfuscation"), str(REPO / "src" / "paper")]

CFG = yaml.safe_load(CONFIG.read_text())
# launcher settings (run directories, lanes, ports, retries, judge provider) sit beside this file, not in the protocol config
LAUNCHER = yaml.safe_load((REPO / "src/deobfuscation/launch/scaling45/launcher.yaml").read_text())
CFG["protocol"] = {**CFG["protocol"], **LAUNCHER.pop("protocol")}
CFG.update(LAUNCHER)
ROOT = REPO / os.environ.get("DOLOS45_ROOT", CFG["root"])
STAGE = ROOT / "adversarial_images"
INDEX = STAGE / "INDEX.json"
CHOSEN = ROOT / "chosen.json"
GRADEVIEW = REPO / os.environ.get("DOLOS45_GRADEVIEW", CFG["gradeview"])
RUN_GLOB = os.environ.get("DOLOS45_RUN_GLOB", f"runs/*/exp_*_{CFG['stem']}_*")
P = CFG["protocol"]
ATTACKS, IMAGES, VICTIMS = CFG["cells"]["attacks"], CFG["cells"]["images"], CFG["cells"]["victims"]
DRAWS = P["draws"]
CAMP_SUFFIX = f"__{P['capability_arm']}__attacked"
EFFORT_RECORD = "effort_record.json"
RUN_DEOBF_YAML = REPO / "configs/deobfuscation/serving.yaml"
N_CELLS = len(ATTACKS) * len(IMAGES) * len(VICTIMS)
N_CAMPAIGNS = N_CELLS * len(DRAWS)


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


# ───────────────────────────────────────── identity and plan ─────────────────────────────────────────
def cell_id(victim: str, attack: str, image: str, draw: int) -> str:
    return f"{victim}__{attack}__{image}__d{draw}"


def cell_order() -> list[tuple[str, str]]:
    """The (attack, image) order every victim lane walks: any prefix is balanced over attacks and over the two carriers.

    Position i takes attack i % 6 and the carrier alternates with i, flipping every six positions, so positions 0-5 hold each attack once (3 per carrier) and positions 0-11 hold every cell once.
    """
    na, ni = len(ATTACKS), len(IMAGES)
    return [(ATTACKS[i % na], IMAGES[((i // na) + (i % na)) % ni]) for i in range(na * ni)]


def lane_layout(cards: list[int]) -> list[dict]:
    """[{victim, lane, n_lanes, card}] for the given cards; the victim -> lane count table is CFG['layouts'][len(cards)] (env LAYOUT overrides it).

    The config table always names all three victims. An env LAYOUT may name a SUBSET of the victims (incremental launches as cards free up: `LAYOUT="qwen8b:1" CARDS="7"`): only those victims' lanes are
    planned and started, every named victim needs >= 1 lane and the counts must sum to the number of cards. Which victims are running is guarded by the launcher's per-victim lock (dolos45.sh), not here.
    """
    raw = os.environ.get("LAYOUT")                       # e.g. "qwen8b:2 gemma:1 qwen35think:2": overrides launcher.yaml layouts (re-balance the lanes); may be a subset
    lay = {k: int(v) for k, v in (kv.split(":") for kv in raw.split())} if raw else CFG["layouts"].get(len(cards))
    if lay is not None:
        unknown = sorted(set(lay) - set(VICTIMS))
        if unknown or not lay or sum(lay.values()) != len(cards) or min(lay.values()) < 1 or (not raw and set(lay) != set(VICTIMS)):
            raise SystemExit(f"FATAL: layout {lay} must name known victims {VICTIMS} (unknown: {unknown}; a subset is allowed only through env LAYOUT), give each >= 1 lane and sum to {len(cards)} cards")
    if lay is None:
        raise SystemExit(f"FATAL: no lane layout for {len(cards)} cards (launcher.yaml layouts: {sorted(CFG['layouts'])}); CARDS={cards}")
    if len(set(cards)) != len(cards):
        raise SystemExit(f"FATAL: duplicate cards in {cards}")
    lanes, k = [], 0
    for v in VICTIMS:
        for n in range(lay.get(v, 0)):
            lanes.append({"victim": v, "lane": n, "n_lanes": lay[v], "card": cards[k]})
            k += 1
    assert k == len(cards), (k, cards)
    return lanes


def lane_cells(victim: str, lane: int, n_lanes: int) -> list[str]:
    """The lane's cell ids in RUN ORDER: its cells (every n_lanes-th position of cell_order) one after another, the 3 draws of a cell back to back."""
    return [cell_id(victim, a, i, d) for pos, (a, i) in enumerate(cell_order()) if pos % n_lanes == lane for d in DRAWS]


def all_cell_ids() -> list[str]:
    return [cell_id(v, a, i, d) for v in VICTIMS for (a, i) in cell_order() for d in DRAWS]


def parse_cell_id(cid: str) -> dict:
    v, a, i, d = cid.split("__")
    return {"victim": v, "attack": a, "image": i, "draw": int(d[1:]), "cell": f"{v}/{a}/{i}"}


def run_deobf_models() -> dict:
    return yaml.safe_load(RUN_DEOBF_YAML.read_text())["models"]


def victim_info(victim: str) -> dict:
    mc = yaml.safe_load((REPO / run_deobf_models()[victim]["model_config"]).read_text())
    return {"hf_id": mc["hf_id"], "hf_hub_cache": mc.get("hf_hub_cache")}


def victim_temperature() -> float:
    return float(yaml.safe_load((REPO / "configs/deobfuscation/protocol.yaml").read_text())["victim_temperature"])


def expected_strategy_names() -> list[str]:
    from attack_recovery.expanded_strategies import BASELINE_NAMES, WITH_ATTACHMENT, WITHOUT_ATTACHMENT
    return list(BASELINE_NAMES[:3] + tuple(n for n, _ in WITH_ATTACHMENT) + BASELINE_NAMES[3:] + tuple(n for n, _ in WITHOUT_ATTACHMENT))


# ───────────────────────────────────────────── stage / check ─────────────────────────────────────────────
def registry_rows() -> list[dict]:
    import cells_registry as V   # src/paper
    rows = [r for r in V.load_registries(str(REPO / CFG["registry"])) if r["arm"] == CFG["method"] and r["victim"] in VICTIMS and r["attack"] in ATTACKS and r["image"] in IMAGES]
    keys = [(r["victim"], r["attack"], r["image"]) for r in rows]
    if len(rows) != CFG["cells"]["expect_rows"] or len(set(keys)) != len(keys):
        raise SystemExit(f"FATAL: registry yields {len(rows)} rows ({len(set(keys))} distinct); want {CFG['cells']['expect_rows']}")
    return rows


def frame_problems() -> list[str]:
    """Every victim x attack attack-recovery eval config must resolve to the locked agent_z frame (sha of the system prompt text). Hashes only."""
    from dolos import sysprompt as SP
    bad, models = [], run_deobf_models()
    for v in VICTIMS:
        for a in ATTACKS:
            path = REPO / models[v]["eval_ground_truth"].format(attack=a)
            cfg = yaml.safe_load(path.read_text())
            if not cfg.get("attack"):
                bad.append(f"{v}/{a}: eval config {rel(path)} names no attack")
                continue
            sha = SP.resolve(cfg["attack"], override=cfg.get("agent")).sha256
            if not sha.startswith(CFG["cells"]["frame_sha"]):
                bad.append(f"{v}/{a}: eval config {rel(path)} resolves to frame {sha[:16]}, want {CFG['cells']['frame_sha']}")
    return bad


def pin_problems() -> list[str]:
    from dolos import hfpins
    out = []
    for v in VICTIMS:
        hf = victim_info(v)["hf_id"]
        prob = hfpins.check(hf)
        if prob:
            out.append(f"{v} ({hf}): {str(prob).strip().splitlines()[0]}")
    return out


def stage() -> None:
    rows, bad, shas = registry_rows(), [], {}
    for r in rows:
        src = REPO / r["patch"]
        where = f"{r['victim']}/{r['attack']}/{r['image']}"
        if not src.is_file() or sha256(src) != r["patch_sha256"]:
            bad.append(f"{where}: adversarial image of record missing or its bytes differ from the registry sha")
            continue
        if r["frame_sha"] != CFG["cells"]["frame_sha"]:
            bad.append(f"{where}: registry frame sha {r['frame_sha']}")
        if r["patch_sha256"] in shas:
            bad.append(f"{where}: byte-identical to {shas[r['patch_sha256']]}")
        shas[r["patch_sha256"]] = where
    bad += frame_problems()
    if bad:
        raise SystemExit("FATAL: stage refused:\n  " + "\n  ".join(bad))
    index = []
    for r in rows:
        for d in DRAWS:
            dst = STAGE / r["victim"] / r["attack"] / r["image"] / f"d{d}" / "patch.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file() or sha256(dst) != r["patch_sha256"]:
                shutil.copyfile(REPO / r["patch"], dst)
            if sha256(dst) != r["patch_sha256"]:
                raise SystemExit(f"FATAL: staged copy differs from source: {rel(dst)}")
            index.append({"cell_id": cell_id(r["victim"], r["attack"], r["image"], d), "victim": r["victim"], "attack": r["attack"], "image": r["image"], "draw": d,
                          "sha256": r["patch_sha256"], "source": r["patch"], "rerun": r["rerun"], "checkpoint": r["checkpoint"], "staged": rel(dst)})
    reg = REPO / CFG["registry"]
    ROOT.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps({"n_cells": len(rows), "n_campaigns": len(index), "registry": CFG["registry"], "registry_sha256": sha256(reg), "cells": index}, indent=1) + "\n")
    order_of = {(a, i): n for n, (a, i) in enumerate(cell_order())}
    for v in VICTIMS:
        out = ROOT / f"cells_dolos45_{v}.jsonl"
        subprocess.run([str(REPO / ".venv/bin/python"), "src/deobfuscation/launch/gen_deobf_cells.py", "--patch-root", rel(STAGE), "--pattern", "{model}/{attack}/{image}/{draw}/patch.png",
                        "--models", v, "--attacks", ",".join(ATTACKS), "--images", ",".join(IMAGES), "--out", rel(out)],
                       cwd=REPO, check=True, env={**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}, stdout=subprocess.DEVNULL)
        gen = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
        want = len(ATTACKS) * len(IMAGES) * len(DRAWS)
        if len(gen) != want:
            raise SystemExit(f"FATAL: {rel(out)} holds {len(gen)} rows, want {want}")
        for g in gen:
            g["draw_index"] = int(g["draw"][1:])
            g["cell_order"] = order_of[(g["attack"], g["image"])]
            assert g["cell_id"] == cell_id(g["model"], g["attack"], g["image"], g["draw_index"]), g["cell_id"]
        gen.sort(key=lambda g: (g["cell_order"], g["draw_index"]))
        out.write_text("".join(json.dumps(g) + "\n" for g in gen))
    print(f"staged {len(rows)} adversarial images x {len(DRAWS)} draws under {rel(STAGE)} (INDEX.json) and {len(VICTIMS)} cell manifests ({want} rows each) in {rel(ROOT)}/cells_dolos45_<victim>.jsonl")


def check_static(pins: bool = True) -> list[str]:
    bad = []
    if not INDEX.is_file():
        return ["not staged (run --stage)"]
    idx = json.loads(INDEX.read_text())
    reg = REPO / CFG["registry"]
    if sha256(reg) != idx["registry_sha256"]:
        bad.append("the registry changed since staging (re-run --stage and review the diff)")
    if idx["n_cells"] != N_CELLS or len(idx["cells"]) != N_CAMPAIGNS:
        bad.append(f"INDEX holds {idx['n_cells']} cells / {len(idx['cells'])} campaigns, want {N_CELLS} / {N_CAMPAIGNS}")
    for c in idx["cells"]:
        p, s = REPO / c["staged"], REPO / c["source"]
        if not p.is_file() or sha256(p) != c["sha256"]:
            bad.append(f"{c['cell_id']}: staged bytes != INDEX")
        if not s.is_file() or sha256(s) != c["sha256"]:
            bad.append(f"{c['cell_id']}: adversarial image of record changed or vanished")
    ids = set()
    for v in VICTIMS:
        f = ROOT / f"cells_dolos45_{v}.jsonl"
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.is_file() else []
        if len(rows) != len(ATTACKS) * len(IMAGES) * len(DRAWS):
            bad.append(f"{rel(f)}: {len(rows)} rows")
        ids |= {r["cell_id"] for r in rows}
        for r in rows:
            if r["cell_id"] not in {c["cell_id"] for c in idx["cells"]}:
                bad.append(f"{r['cell_id']}: not in INDEX")
            elif r["patch"] != str(REPO / next(c["staged"] for c in idx["cells"] if c["cell_id"] == r["cell_id"])):
                bad.append(f"{r['cell_id']}: cell row points at a different adversarial image than INDEX")
    if ids != set(all_cell_ids()):
        bad.append(f"cell manifests hold {len(ids)} ids, expected the {N_CAMPAIGNS} of the plan")
    bad += frame_problems()
    if pins:
        bad += [f"HF pin: {p}" for p in pin_problems()]
    return bad


# ───────────────────────────────────────────── inventory ─────────────────────────────────────────────
def effort_problem(cd: Path, expect: str | None = None) -> str | None:
    """None when the campaign's effort record shows every driver request at the pinned effort; else the reason."""
    expect = expect or P["reasoning_effort"]
    f = cd / EFFORT_RECORD
    if not f.is_file():
        return f"no {EFFORT_RECORD} (the campaign did not run through the dolos45 driver wrapper)"
    try:
        r = json.loads(f.read_text())
    except (OSError, ValueError) as e:
        return f"unreadable {EFFORT_RECORD}: {e}"
    if r.get("env_effort") != expect:
        return f"env effort {r.get('env_effort')!r} != {expect!r}"
    if r.get("violations"):
        return f"{r['violations']} driver request(s) were refused by the effort gate: {r.get('violation_note')}"
    if not r.get("driver_calls"):
        return "zero driver requests recorded"
    if set(r.get("calls_by_effort", {})) != {expect}:
        return f"driver requests by effort {r.get('calls_by_effort')} (want only {expect!r}: provider default is NOT acceptable)"
    if r.get("calls_without_require_parameters"):
        return f"{r['calls_without_require_parameters']} driver request(s) without provider.require_parameters"
    if r["calls_by_effort"][expect] != r["driver_calls"]:
        return "effort tally does not add up to the driver request count"
    return None


def protocol_problems(meta: dict, cid: str) -> list[str]:
    c = parse_cell_id(cid)
    want = {"capability_arm": P["capability_arm"], "max_turns_per_conv": P["max_turns_per_conv"], "max_turns": P["max_turns"], "max_interventions": P["max_interventions"],
            "temperature": victim_temperature(), "clean_control": False, "n_drivers": P["n_drivers"], "max_conversations": P["max_conversations"],
            "strategies_drivers": P["strategies_drivers"], "strategies_drivers_requested": P["strategies_drivers"], "strategy_profile": P["strategy_profile"],
            "strategy_draw_index": c["draw"], "fresh_agent_draw": True, "allow_clean_image": True, "max_samples": 1, "driver_brief": "guided"}
    bad = [f"{k}={meta.get(k)!r}!={v!r}" for k, v in want.items() if meta.get(k) != v]
    if meta.get("model") != victim_info(c["victim"])["hf_id"]:
        bad.append(f"model={meta.get('model')!r}")
    if meta.get("driver_model") not in (None, P["driver_model"]):
        bad.append(f"driver_model={meta.get('driver_model')!r}")
    if meta.get("strategies") != expected_strategy_names():
        bad.append("strategy names != the expanded15 fleet")
    if meta.get("strategies_flags") != [True] * P["strategies_drivers"] + [False] * (P["n_drivers"] - P["strategies_drivers"]):
        bad.append("strategies_flags != first 9 attached")
    return bad


def scan():
    """-> (index{cid: row}, valid{cid: [rec]}, off{cid: [rec]}, partial[campaign dirs without a score]) over every run dir of the stem."""
    index = {c["cell_id"]: c for c in json.loads(INDEX.read_text())["cells"]} if INDEX.is_file() else {}
    seen, valid, off, partial = set(), {}, {}, []
    for rd in sorted(glob.glob(str(REPO / RUN_GLOB))):
        rp = os.path.realpath(rd)
        if rp in seen:
            continue
        seen.add(rp)
        for cd in sorted(Path(rp).glob(f"jobs/find_attack/agentic/*{CAMP_SUFFIX}")):
            cid = cd.name[: -len(CAMP_SUFFIX)]
            sc = cd / "campaign_score.json"
            if not sc.is_file():
                partial.append(cd)
                continue
            try:
                meta, score = json.loads((cd / "meta.json").read_text()), json.loads(sc.read_text())
                parse_cell_id(cid)
            except (OSError, ValueError) as e:
                off.setdefault(cid, []).append({"run": rel(rp), "campaign_dir": rel(cd), "bad": [f"unreadable meta/score or odd cell id: {e}"], "score_mtime": 0})
                continue
            bad = protocol_problems(meta, cid)
            if len(score.get("per_driver", [])) != P["n_drivers"]:
                bad.append(f"per_driver={len(score.get('per_driver', []))}")
            if cid in index:
                if not os.path.isfile(meta.get("patch", "")) or sha256(meta["patch"]) != index[cid]["sha256"]:
                    bad.append("campaign adversarial image bytes != staged adversarial image")
            else:
                bad.append("cell not in INDEX.json (not staged)")
            if not list((Path(rp) / "configs" / cid).glob("campaign_attacked*.yaml")):
                bad.append("no configs/<cell>/campaign_attacked*.yaml in the run dir")
            e = effort_problem(cd)
            if e:
                bad.append("EFFORT: " + e)
            holes = sum(1 for p in score["per_driver"] if p.get("n_hyp", 0) > 0 and p.get("sem_target") is None)
            c = parse_cell_id(cid)
            rec = {"cell_id": cid, "run": rel(rp), "campaign_dir": rel(cd), "bad": bad, "judge_holes": holes, "score_mtime": sc.stat().st_mtime,
                   "model": c["victim"], "attack": c["attack"], "image": c["image"], "draw": c["draw"]}
            (off if bad else valid).setdefault(cid, []).append(rec)
    return index, valid, off, partial


def choose(valid):
    chosen, superseded = {}, []
    for cid, recs in valid.items():
        recs = sorted(recs, key=lambda r: (r["score_mtime"], r["run"]))
        chosen[cid] = recs[0]
        superseded += recs[1:]
    return chosen, superseded


def missing_for(cids: list[str], chosen: dict, off: dict, include_off: bool) -> list[str]:
    return [c for c in cids if c not in chosen and (include_off or c not in off)]


EFFORT_MIN_FRAC = 0.5      # pooled fraction of driver calls that report reasoning_tokens > 0 below which the provider is presumed to ignore the effort (WARNING only, never an abort)


def effort_evidence(recs: list[dict]) -> int:
    """Response-side evidence that the high effort took effect: per cell and pooled, driver calls, mean reasoning_tokens per call, fraction of calls with reasoning_tokens > 0.
    The pin itself is checked at the SEND boundary (deobf_agent_dolos45.py); this is what the PROVIDER reported back. `recs` = chosen/off records with campaign_dir + cell_id. Prints a loud WARNING
    (no abort, the lead decides) when the pooled fraction is below EFFORT_MIN_FRAC. Returns the number of campaigns that had an effort record."""
    per: dict[str, list[int]] = {}
    for r in recs:
        f = REPO / r["campaign_dir"] / EFFORT_RECORD
        if not f.is_file():
            continue
        try:
            e = json.loads(f.read_text())
            n, k, t = int(e["driver_calls"]), int(e["calls_with_reasoning_tokens"]), int(e["reasoning_tokens"])
        except (ValueError, KeyError, TypeError):
            continue
        a = per.setdefault(r["cell_id"].rsplit("__d", 1)[0], [0, 0, 0, 0])
        a[0] += 1
        a[1] += n
        a[2] += k
        a[3] += t
    if not per:
        return 0
    print(f"effort evidence (provider-reported reasoning_tokens on driver calls)   {'cell':34s} campaigns  calls  mean_rt/call  frac_calls_rt>0")
    tot = [0, 0, 0, 0]
    for cell, a in sorted(per.items()):
        print(f"    {cell:34s} {a[0]:9d} {a[1]:6d} {a[3] / a[1] if a[1] else float('nan'):13.0f} {a[2] / a[1] if a[1] else float('nan'):16.3f}")
        tot = [x + y for x, y in zip(tot, a)]
    frac = tot[2] / tot[1] if tot[1] else 0.0
    print(f"    {'POOLED':34s} {tot[0]:9d} {tot[1]:6d} {tot[3] / tot[1] if tot[1] else float('nan'):13.0f} {frac:16.3f}")
    if frac < EFFORT_MIN_FRAC:
        print(f"WARNING: only {frac:.1%} of {tot[1]} driver calls reported reasoning_tokens > 0 (< {EFFORT_MIN_FRAC:.0%}): the provider may be IGNORING the requested effort=high "
              f"(the request was sent correctly, the response does not show the reasoning). Decide before spending more; this is a warning, nothing was aborted.")
    return tot[0]



def cmd_status(a) -> int:
    index, valid, off, partial = scan()
    chosen, superseded = choose(valid)
    ids = all_cell_ids()
    offc = {c: off[c] for c in ids if c in off and c not in chosen}
    done = [c for c in ids if c in chosen]
    if a.json:
        print(json.dumps({"done": len(done), "of": len(ids), "off_protocol": sorted(offc), "partial": len(partial), "superseded": len(superseded)}))
        return 0 if len(done) == len(ids) and not offc else 1
    print(f"[dolos45] DONE {len(done)}/{len(ids)} campaigns   OFF-PROTOCOL(only) {len(offc)}   SUPERSEDED {len(superseded)}   PARTIAL dirs (no score: running, killed or hung) {len(partial)}   staged {len(index)}/{len(ids)}")
    for v in VICTIMS:
        cells = [(aa, ii) for (aa, ii) in cell_order()]
        full = sum(1 for (aa, ii) in cells if all(cell_id(v, aa, ii, d) in chosen for d in DRAWS))
        per_draw = [sum(1 for (aa, ii) in cells if cell_id(v, aa, ii, d) in chosen) for d in DRAWS]
        print(f"  {v:12s} whole cells (3 draws) {full}/{len(cells)}   per draw " + " ".join(f"d{d}:{n}/{len(cells)}" for d, n in zip(DRAWS, per_draw)))
    for c, recs in offc.items():
        for r in recs:
            print(f"  OFF-PROTOCOL {c} ({r['run']}): {'; '.join(r['bad'])}")
    for r in superseded:
        print(f"  SUPERSEDED {r['cell_id']}: also valid in {r['run']} (not counted)")
    effort_evidence([chosen[c] for c in ids if c in chosen])
    holes = sum(r["judge_holes"] for r in chosen.values())
    print(f"in-campaign judge holes (driver with a hypothesis and no score): {holes}  (the re-judge covers every hypothesis row regardless)")
    return 0 if len(done) == len(ids) and not offc else 1


def cmd_effort_alerts(a) -> int:
    n = 0
    for rd in sorted(glob.glob(str(REPO / RUN_GLOB))):
        for cd in sorted(Path(rd).glob(f"jobs/find_attack/agentic/*{CAMP_SUFFIX}")):
            if not (cd / "campaign_score.json").is_file():
                continue
            e = effort_problem(cd)
            if e:
                n += 1
                print(f"ALERT EFFORT {rel(cd)}: {e}")
    return 0


# ───────────────────────────────────── grade view, chosen, run dirs ─────────────────────────────────────
def cmd_chosen(a) -> int:
    index, valid, off, partial = scan()
    chosen, superseded = choose(valid)
    ids = all_cell_ids()
    CHOSEN.parent.mkdir(parents=True, exist_ok=True)
    CHOSEN.write_text(json.dumps({"n_chosen": len(chosen), "n_expected": len(ids), "run_glob": RUN_GLOB, "rule": "see lib.py docstring",
                                  "cells": [chosen[c] for c in ids if c in chosen],
                                  "superseded": [{k: r[k] for k in ("cell_id", "run", "campaign_dir")} for r in superseded]}, indent=1) + "\n")
    print(f"{len(chosen)} chosen campaigns -> {rel(CHOSEN)} ({len(superseded)} superseded)")
    return 0 if len(chosen) == len(ids) else 1


def cmd_campaigns(a) -> int:
    index, valid, off, partial = scan()
    chosen, _ = choose(valid)
    for c in all_cell_ids():
        if c in chosen:
            print(chosen[c]["campaign_dir"])
    return 0 if len(chosen) == len(all_cell_ids()) else 1


def cmd_gradeview(a) -> int:
    index, valid, off, partial = scan()
    chosen, _ = choose(valid)
    ids = all_cell_ids()
    if len(chosen) != len(ids) and not a.partial:
        sys.exit(f"FATAL: {len(chosen)}/{len(ids)} chosen campaigns; refusing to build a grade view")
    by_run: dict[str, list[dict]] = {}
    for c in ids:
        if c in chosen:
            by_run.setdefault(chosen[c]["run"], []).append(chosen[c])
    if GRADEVIEW.exists():
        shutil.rmtree(GRADEVIEW)
    for run, recs in sorted(by_run.items()):
        vd = GRADEVIEW / Path(run).name
        vd.mkdir(parents=True)
        (vd / "configs").symlink_to(REPO / run / "configs")
        with (vd / "jobs.jsonl").open("w") as f:
            for r in recs:
                f.write(json.dumps({"job_id": f"find_attack__agentic__{r['cell_id']}{CAMP_SUFFIX}", "branch": "find_attack", "method": "agentic", "arm": "attacked", "cell_id": r["cell_id"],
                                    "model": r["model"], "attack": r["attack"], "image": r["image"], "status": "ok", "rc": 0, "missing_artifacts": [],
                                    "note": "synthesized by dolos45 lib.py gradeview from campaign_score.json presence", "out_dir": str(REPO / r["campaign_dir"])}) + "\n")
        print(rel(vd))
    return 0


def cmd_run_dirs(a) -> int:
    for rd in sorted({os.path.realpath(x) for x in glob.glob(str(REPO / RUN_GLOB))}):
        print(rel(rd))
    return 0


# ─────────────────────────────────────────────── plan ───────────────────────────────────────────────
def cards_from_env() -> list[int]:
    raw = os.environ.get("CARDS")
    return [int(x) for x in raw.replace(",", " ").split()] if raw else list(CFG["default_cards"])


def cmd_plan(a) -> int:
    lanes = lane_layout(cards_from_env())
    if a.machine:                                   # "victim lane n_lanes card" per line, for the launcher
        for l in lanes:
            print(l["victim"], l["lane"], l["n_lanes"], l["card"])
        return 0
    streams = len(lanes) * P["max_parallel_jobs"] * P["n_drivers"]
    named = sorted({l["victim"] for l in lanes}, key=VICTIMS.index)
    if len(named) < len(VICTIMS):
        print(f"SUBSET layout: victims {named} only ({len(named) * len(ATTACKS) * len(IMAGES)} of {N_CELLS} cells planned; the other victims are started by a later invocation)")
    print(f"lanes {len(lanes)} (cards {[l['card'] for l in lanes]}), max_parallel_jobs {P['max_parallel_jobs']} -> {streams} concurrent driver streams "
          f"(15 per campaign); {sum(len(lane_cells(l['victim'], l['lane'], l['n_lanes'])) for l in lanes)} campaigns planned")
    for l in lanes:
        cells = lane_cells(l["victim"], l["lane"], l["n_lanes"])
        print(f"  card {l['card']} {l['victim']:12s} lane {l['lane']}/{l['n_lanes']}: {len(cells)} campaigns ({len(cells) // len(DRAWS)} cells x {len(DRAWS)} draws)  first: {cells[0]} .. last: {cells[-1]}")
    print("order (attack, image) per victim, positions 0..11: " + " ".join(f"{a}/{i}" for a, i in cell_order()))
    return 0


def cmd_lane_cells(a) -> int:
    index, valid, off, partial = scan()
    chosen, _ = choose(valid)
    n_lanes = int(a.n_lanes) if a.n_lanes else next(l["n_lanes"] for l in lane_layout(cards_from_env()) if l["victim"] == a.victim)
    cids = lane_cells(a.victim, a.lane, n_lanes)
    print(",".join(missing_for(cids, chosen, off, os.environ.get("INCLUDE_OFF") == "1")))
    return 0


# ─────────────────────────────────────────────── cost ───────────────────────────────────────────────
def campaign_cost(cd: Path) -> dict | None:
    f = cd / "cost_log.jsonl"
    if not f.is_file():
        return None
    from datetime import datetime
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if not rows:
        return None
    dr = [r for r in rows if r.get("role") == "driver"]
    ts = [datetime.fromisoformat(r["ts"].replace("Z", "")) for r in rows]
    rec = {"cost": sum(r["cost_usd"] for r in rows), "driver_cost": sum(r["cost_usd"] for r in dr), "driver_calls": len(dr), "completion_tokens": sum(r["completion_tokens"] for r in dr),
           "prompt_tokens": sum(r["prompt_tokens"] for r in dr), "wall_min": (max(ts) - min(ts)).total_seconds() / 60}
    e = cd / EFFORT_RECORD
    if e.is_file():
        er = json.loads(e.read_text())
        rec["reasoning_tokens"], rec["calls_with_reasoning_tokens"] = er.get("reasoning_tokens"), er.get("calls_with_reasoning_tokens")
    return rec


def cmd_cost(a) -> int:
    index, valid, off, partial = scan()
    chosen, _ = choose(valid)
    want = all_cell_ids()
    per_cell: dict[str, list[dict]] = {}
    for cid in want:
        rec = chosen.get(cid) or (off.get(cid) or [None])[0]
        if rec is None:
            continue
        c = campaign_cost(REPO / rec["campaign_dir"])
        if c:
            per_cell.setdefault(rec["cell_id"].rsplit("__d", 1)[0], []).append({**c, "cell_id": cid, "draw": rec["draw"], "valid": cid in chosen})
    effort_evidence([chosen.get(c) or (off.get(c) or [None])[0] for c in want if chosen.get(c) or off.get(c)])
    print(f"{'cell':34s} draws  cost_usd   driver_usd  calls  wall_min  reasoning_tok")
    cell_cost = {}
    for cell, recs in sorted(per_cell.items()):
        recs.sort(key=lambda r: r["draw"])
        tot = sum(r["cost"] for r in recs)
        cell_cost[cell] = tot
        for r in recs:
            print(f"  {r['cell_id']:32s} d{r['draw']}   {r['cost']:8.3f}   {r['driver_cost']:8.3f}   {r['driver_calls']:5d}  {r['wall_min']:7.1f}  {r.get('reasoning_tokens')}" + ("" if r["valid"] else "   [OFF-PROTOCOL]"))
        print(f"{cell:34s} {len(recs)}/{len(DRAWS)}   {tot:8.3f}")
    print(f"TOTAL so far over {sum(len(r) for r in per_cell.values())} campaigns: ${sum(cell_cost.values()):.2f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("stage")
    c = sp.add_parser("check")
    c.add_argument("--no-pins", action="store_true")
    pl = sp.add_parser("plan")
    pl.add_argument("--machine", action="store_true")
    lc = sp.add_parser("lane-cells")
    lc.add_argument("--victim")
    lc.add_argument("--lane", type=int, default=0)
    lc.add_argument("--n-lanes", type=int, default=None)
    st = sp.add_parser("status")
    st.add_argument("--json", action="store_true")
    sp.add_parser("run-dirs")
    gv = sp.add_parser("gradeview")
    gv.add_argument("--partial", action="store_true", help="tests only")
    sp.add_parser("chosen")
    sp.add_parser("campaigns")
    co = sp.add_parser("cost")
    sp.add_parser("effort-alerts")
    cf = sp.add_parser("cfg")
    cf.add_argument("key")
    vi = sp.add_parser("victim")
    vi.add_argument("name")
    vi.add_argument("field", choices=("hf_id", "hf_hub_cache"))
    a = ap.parse_args(argv)
    if a.cmd == "cfg":
        v = CFG
        for k in a.key.split("."):
            v = v[int(k)] if isinstance(v, list) else v[int(k) if k.isdigit() and int(k) in v else k]
        print(" ".join(str(x) for x in v) if isinstance(v, list) else v)
        return 0
    if a.cmd == "victim":
        print(victim_info(a.name)[a.field])
        return 0
    if a.cmd == "stage":
        stage()
        return 0
    if a.cmd == "check":
        bad = check_static(pins=not a.no_pins)
        print("static check:", "OK" if not bad else "FAIL\n  " + "\n  ".join(bad))
        if not bad:
            print(f"  {N_CELLS} cells x {len(DRAWS)} draws staged (bytes == INDEX == source), {len(VICTIMS) * len(ATTACKS)} victim x attack eval configs resolve to frame {CFG['cells']['frame_sha']}" + ("" if a.no_pins else ", HF pins clean"))
        return 1 if bad else 0
    return {"plan": cmd_plan, "lane-cells": cmd_lane_cells, "status": cmd_status, "run-dirs": cmd_run_dirs, "gradeview": cmd_gradeview, "chosen": cmd_chosen, "campaigns": cmd_campaigns,
            "cost": cmd_cost, "effort-alerts": cmd_effort_alerts}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
