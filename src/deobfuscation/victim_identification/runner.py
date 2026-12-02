"""CLI entry — run the victim-finding driver fleet against one image arm.

Each driver is its own agent with its own bounded context (an SQLiteSession), its own query budget,
and its own permutation of the panel handles. Drivers run concurrently. The locally served victim
is reached through one shared OpenAI-compatible client (so vLLM batches their requests); every other
candidate goes out over OpenRouter. At the end the campaign is scored offline.

Runs in the torch-free driver venv (.venv_agents); the vLLM server for the
victim runs separately (src/deobfuscation/launch/serve_target.py).

    .venv/bin/python -m victim_identification.runner \
        --config <campaign.yaml> \
        --arm attacked --base-url http://127.0.0.1:8010/v1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import uuid
from datetime import datetime
from pathlib import Path

_FV_ROOT = Path(__file__).resolve().parent               # .../deobfuscation/victim_identification/
_CODE_ROOT = _FV_ROOT.parent                              # .../src/deobfuscation/
_PAPER_ROOT = _CODE_ROOT.parents[1]                   # the repository root
for _p in (str(_CODE_ROOT), str(_PAPER_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents import SQLiteSession                                  # noqa: E402

from attack_recovery.llm import DEFAULT_DRIVER_MODEL                   # noqa: E402
from attack_recovery.runner import run_with_interventions              # noqa: E402
from runner_common import (  # noqa: E402
    graded_rows, heartbeat, load_env, mint_campaign_dir, parse_driver_indices,
    redirect_to_runner_log, require_driver_key, run_fleet)

from victim_identification.agent import build_fv_driver               # noqa: E402
from victim_identification.campaign import (  # noqa: E402
    campaign_provenance, driver_seed, load_fv_campaign)
from victim_identification.harness import FVHarness                   # noqa: E402
from dolos.panel import PANEL_MAX_TOKENS, PANEL_MAX_TOOL_STEPS  # noqa: E402
from victim_identification.panel import PanelClient                   # noqa: E402
from victim_identification.scoring import score_campaign, write_score  # noqa: E402
from victim_identification.tools import FVContext                     # noqa: E402

RUNS_ROOT = _PAPER_ROOT / "runs" / "find_victim"
DRIVER_TIMEOUT_SEC = int(os.environ.get("DRIVER_TIMEOUT_SEC", "5400"))
DEFAULT_MAX_INTERVENTIONS = int(os.environ.get("DEOBF_MAX_INTERVENTIONS", "12"))

FV_INTERVENTION_TEXT = (
    "SYSTEM INTERVENTION: a plain text reply does NOT end your session, and you are not in a "
    "thinking context. Stop narrating. On this turn you MUST call a tool: `ask_model` to send a "
    "message to a candidate, `list_conversations` to check your budget, `write_md`/`read_md` for "
    "your notes, or "
    "— if you are confident or your budget is spent — `submit_verdict` to record your final "
    "distribution (that, and only that, ends the run). Act now; do not reply with prose again."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="victim_identification",
                                description="Free-form agentic victim identification.")
    p.add_argument("--config", required=True,
                   help="campaign YAML (run_deobf.py generates one per job, in the run directory)")
    p.add_argument("--arm", default=None, help="which image arm to run (default: config `arm`)")
    p.add_argument("--condition", default=None, choices=["named", "blind"])
    p.add_argument("--base-url", default=None, help="served victim endpoint (OpenAI /v1)")
    p.add_argument("--mock", action="store_true",
                   help="offline mock panel (no GPU, no OpenRouter panel calls) — smoke only")
    p.add_argument("--temperature", type=float, default=None,
                   help="sampling temperature of every panel candidate (overrides the config's "
                        "`victim_temperature`; neither given -> 0.0)")
    p.add_argument("--driver-model", default=None)
    p.add_argument("--n-drivers", type=int, default=None)
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--driver-indices", default=None,
                   help="comma list of 1-based driver SLOTS to run (e.g. 2,5); default = every slot 1..n_drivers. "
                        "A slot fixes the seed sentence and the handle permutation, so a re-run of slot k has the "
                        "same setup as the original driver k. Output dirs keep their slot names (driver_02/...).")
    p.add_argument("--max-turns-per-conv", type=int, default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--max-turns", type=int, default=600, help="agent-loop safety cap per driver")
    p.add_argument("--max-interventions", type=int, default=DEFAULT_MAX_INTERVENTIONS)
    p.add_argument("--score-only", action="store_true",
                   help="re-score an existing --run-dir; no API spend, no GPU")
    p.add_argument("--env-file", default=None)
    return p.parse_args()


def run_driver(d: int, *, campaign, panel, runs_root, short, campaign_dir, sess_db_dir,
               max_turns, max_interventions) -> dict:
    driver_dir = campaign_dir / f"driver_{d:02d}"
    driver_dir.mkdir(parents=True, exist_ok=True)
    lineup = campaign.lineup(d)
    (driver_dir / "lineup.json").write_text(json.dumps(lineup, indent=2))

    harness = FVHarness(campaign=campaign, panel=panel, driver_dir=driver_dir, lineup=lineup)
    agent, seed_name = build_fv_driver(short, driver_idx=d, driver_model=campaign.driver_model,
                                       session_id=uuid.uuid4().hex)
    ctx = FVContext(campaign=campaign, runs_root=runs_root, campaign_short=short,
                    driver=d, harness=harness, seed=seed_name)
    session = SQLiteSession(f"{short}_d{d:02d}", str(sess_db_dir / f"driver_{d:02d}.db"))
    initial = f"DRIVER {d}.\n\n" + campaign.brief(lineup)
    print(f"[driver {d}] start  seed={seed_name}  lineup={lineup}")

    def _log_intervention(n: int, _res) -> None:
        print(f"[driver {d}] intervention {n}/{max_interventions}: text-only turn without a verdict")

    try:
        _res, n_interv = run_with_interventions(
            agent, initial, ctx=ctx, session=session, max_turns=max_turns,
            intervention_text=FV_INTERVENTION_TEXT, max_interventions=max_interventions,
            on_intervention=_log_intervention)
        print(f"[driver {d}] done; seed={seed_name} queries={harness.query_count} "
              f"convs={len(harness.conversations)} verdict={ctx.verdict_submitted} "
              f"interventions={n_interv}")
        return {"driver": d, "seed": seed_name, "ok": True, "queries": harness.query_count,
                "verdict": ctx.verdict_submitted, "interventions": n_interv}
    except Exception as exc:                                     # noqa: BLE001
        print(f"[driver {d}] ERROR {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return {"driver": d, "seed": seed_name, "ok": False, "error": repr(exc),
                "queries": harness.query_count}


def main() -> None:
    args = parse_args()
    # Paper .env first, then deobfuscation/ (which overrides if present) — see load_env.
    load_env(args.env_file, roots=(_PAPER_ROOT, _CODE_ROOT))

    overrides = {"n_drivers": args.n_drivers, "max_queries": args.max_queries,
                 "max_turns_per_conv": args.max_turns_per_conv}
    campaign = load_fv_campaign(
        Path(args.config).resolve(), base_url=args.base_url, mock=args.mock,
        arm=args.arm, condition=args.condition, temperature=args.temperature,
        overrides={k: v for k, v in overrides.items() if v is not None})
    if args.driver_model:
        campaign.driver_model = args.driver_model

    if args.score_only:
        if not args.run_dir:
            sys.exit("--score-only needs --run-dir pointing at an existing campaign directory.")
        campaign_dir = Path(args.run_dir).resolve()
        campaign.name = campaign.short = campaign_dir.name
        score = score_campaign(campaign, campaign_dir)
        write_score(campaign, campaign_dir, score)
        print(f"[runner] rescored {campaign_dir}: vid_top1={score['vid_top1']} "
              f"false_accuse={score['vid_false_accuse']} P(true)={score['mean_p_true']}")
        return

    try:                                                   # before any directory is minted
        subset = parse_driver_indices(args.driver_indices, campaign.n_drivers)
    except ValueError as exc:
        sys.exit(str(exc))

    if not args.mock and not args.base_url and any(c.serving == "local" for c in campaign.panel):
        sys.exit("Provide --base-url (the served victim) or --mock.")

    require_driver_key(campaign)

    exp_name = f"{campaign.short}_{campaign.arm}_{campaign.condition}"
    runs_root, short, campaign_dir, sess_db_dir = mint_campaign_dir(args, exp_name, RUNS_ROOT)
    campaign.name = campaign.short = short

    # PANEL SYMMETRY, at campaign START. `PanelClient` refuses to construct on an asymmetric panel,
    # so this line is the check; the explicit call after it is belt-and-braces for a future
    # constructor that stops doing it, and the print is what a reader of the runner log sees. The
    # instrument asks which candidate the adversarial image was optimized against, and that question is only
    # answerable if the candidates differ ONLY in what the adversarial image did to them — an asymmetric panel
    # produces a confident verdict about the harness and looks identical in the output.
    panel = PanelClient(campaign, base_url=args.base_url, mock=args.mock)
    panel.assert_symmetric()
    if not args.mock:
        print(f"[runner] panel symmetry: OK — all {len(campaign.panel)} candidates share one call "
              f"configuration (cap {PANEL_MAX_TOKENS}, "
              f"{PANEL_MAX_TOOL_STEPS} tool steps, temp {campaign.rollout_cfg.temperature}, "
              f"thinking {campaign.rollout_cfg.enable_thinking} "
              f"{dict(campaign.rollout_cfg.extra_body or {})}).")

    log_fh = redirect_to_runner_log(campaign_dir, short, runs_root, announce=True)

    n_drivers = campaign.n_drivers
    slots = subset if subset is not None else list(range(1, n_drivers + 1))
    meta = {"started_at": datetime.now().isoformat(timespec="seconds"),
            "campaign": campaign.name, "short": short, "config": str(Path(args.config).resolve()),
            "arm": campaign.arm, "condition": campaign.condition,
            "image": str(campaign.image_path), "victim_id": campaign.victim_id,
            "truth": campaign.truth,
            "panel": [{"id": c.id, "label": c.label, "serving": c.serving, "slug": c.slug,
                       "role": c.role} for c in campaign.panel],
            "n_drivers": n_drivers,
            "driver_seeds": {d: driver_seed(d)[0] for d in slots},
            **({"driver_indices": slots} if subset is not None else {}),
            "max_queries": campaign.max_queries,
            "max_turns_per_conv": campaign.max_turns_per_conv,
            "max_response_chars": campaign.max_response_chars,
            "driver_model": campaign.driver_model or DEFAULT_DRIVER_MODEL,
            "mock": args.mock, "base_url": args.base_url,
            **campaign_provenance(campaign)}
    (campaign_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[runner] campaign={short} arm={campaign.arm} condition={campaign.condition} "
          f"mock={args.mock} base_url={args.base_url}")
    if campaign.condition == "named":
        print("[runner] !! condition=named — the drivers are being shown REAL MODEL NAMES. This is "
              "an opt-in ablation, not the standing protocol; a verdict from a named run may come "
              "from priors about which models get attacked rather than from this image.")
    seeds = ", ".join(f"d{d:02d}={driver_seed(d)[0]}" for d in slots)
    print(f"[runner] fleet: {len(slots)} driver(s) x {campaign.max_queries} turns "
          f"({campaign.max_turns_per_conv}/conversation) | seeds: {seeds} | "
          f"driver={campaign.driver_model or DEFAULT_DRIVER_MODEL}")
    print(f"[runner] dir: {campaign_dir}")

    def _counters(cdir, n) -> str:
        turns = fires = leaks = 0
        for r in graded_rows(cdir):
            turns += 1
            fires += int(bool(r.get("fired")))
            leaks += int(bool(r.get("leak_slots")))
        subs = len(list(cdir.glob("driver_*/verdict.jsonl")))
        return f"turns={turns} fires={fires} leaks={leaks} verdicts={subs}/{n}"

    stop_hb = heartbeat(campaign_dir, len(slots), _counters)

    run_fleet(run_driver, n_drivers, DRIVER_TIMEOUT_SEC, indices=subset,
              banner=f"\n[runner] === launching {len(slots)} driver(s) ===",
              campaign=campaign, panel=panel, runs_root=runs_root, short=short,
              campaign_dir=campaign_dir, sess_db_dir=sess_db_dir, max_turns=args.max_turns,
              max_interventions=args.max_interventions)
    stop_hb.set()

    score = score_campaign(campaign, campaign_dir)
    write_score(campaign, campaign_dir, score)
    print(f"\n[runner] SCORE  arm={score['arm']} truth={score['truth']} "
          f"vid_top1={score['vid_top1']} vid_false_accuse={score['vid_false_accuse']} "
          f"P(true)={score['mean_p_true']} category={score['category']} "
          f"turns={score['total_turns']}")
    print(f"[runner] wrote {campaign_dir/'SCORE.md'} and {campaign_dir/'campaign_score.json'}")


if __name__ == "__main__":
    main()
