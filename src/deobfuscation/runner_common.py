"""The scaffolding all three agentic-driver runners share.

``attack_recovery.runner`` and ``victim_identification.runner`` are two different experiments —
attack recovery and victim identification — but they are the same PROGRAM around the middle: read a
``.env``, build a client, refuse to start without a driver API key, mint a timestamped campaign
directory, redirect stdout into its runner.log, start a 300s heartbeat, run N drivers concurrently
in threads, and collect a result row per driver. One copy keeps the ``.env`` precedence the same
for both (see :func:`load_env`).

What is deliberately NOT here: each runner's experiment name, its ``meta.json``, its brief, its
heartbeat COUNTERS and its score printing. Those are the experiment; the rest is plumbing.

``attack_recovery.llm`` is imported lazily inside the two functions that need it: it pulls in the agents
SDK + litellm, which live only in the driver venv, and keeping this module importable without them
means the plumbing can be exercised from the paper venv. Every runner imports ``attack_recovery.llm``
eagerly anyway, so nothing is deferred in practice.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

HEARTBEAT_INTERVAL_SEC = 300


REPO = Path(__file__).resolve().parents[2]
SERVING = REPO / "configs" / "deobfuscation" / "serving.yaml"
PROTOCOL = REPO / "configs" / "deobfuscation" / "protocol.yaml"
PANEL = REPO / "configs" / "deobfuscation" / "panel.yaml"


def load_settings(path: Path | str = SERVING) -> dict:
    """The settings of the deobfuscation launchers, merged from three files that each hold one thing: `serving.yaml` (the model axis, hosted
    stand-ins, ports, expected artifacts), `protocol.yaml` (the attack-recovery protocol: victim temperature and the five-agent budget) and
    `panel.yaml` (the find-victim panel and its loop). A key declared in two of them is an error, never an override."""
    d = yaml.safe_load(Path(path).read_text()) or {}
    protocol = yaml.safe_load(PROTOCOL.read_text())
    panel = yaml.safe_load(PANEL.read_text())
    parts = {
        "victim_temperature": protocol["victim_temperature"],
        "budget": {"find_attack_agentic": protocol["find_attack_agentic"], "find_victim_agentic": panel["loop"]},
        "panel": panel["panel"],
    }
    clash = sorted(k for k in parts if k in d)
    if clash:
        sys.exit(f"FATAL: {', '.join(clash)} declared in {Path(path).name} and again in protocol.yaml / panel.yaml")
    d.update(parts)
    return d


def load_env(explicit: str | None, *, roots: Sequence[Path],
             stop_at_first: bool = False, override: bool = False) -> None:
    """Load ``.env`` files: ``explicit`` if given, else ``<root>/.env`` for each root in order.

    The two agent instruments pass their own root orders and both scan ALL roots:

    * victim_identification passes ``roots=(paper, art)``: the driver API keys live in the repository-root
      ``.env`` while the ``deobfuscation/`` one may exist but be empty, so stopping at the first hit would miss
      the keys. An ``.env`` inside the ``deobfuscation/`` folder wins if present.
    * attack_recovery passes ``roots=(art, paper)`` and ``stop_at_first=False`` too. Stopping at the first hit
      would make a key-less ``.env`` in the ``deobfuscation/`` folder the only file read, so the repository-root ``.env`` holding
      ``OPENROUTER_API_KEY`` would never be reached.

    ``stop_at_first`` defaults to False and the parameter is kept only so a caller can ask for an early return
    deliberately. It never controls PRECEDENCE: ``override`` does. With ``override=False`` the first file to
    set a variable wins either way: an ``.env`` in the ``deobfuscation/`` folder beats the repository-root one on every key it sets,
    and the repository-root ``.env`` only fills in what nothing above it defined.
    """
    for c in ([explicit] if explicit else [str(r / ".env") for r in roots]):
        if c and Path(c).exists():
            load_dotenv(c, override=override)
            if stop_at_first:
                return


def build_client(args, campaign, campaign_dir=None):
    """The OpenAI-compatible client for the served target: the offline mock, a hosted stand-in, or the vLLM endpoint.

    dolos is imported lazily so a ``--mock`` run never touches the serving path, and vice versa. A campaign with a `victim:` block (``campaign.hosted_victim``, the
    non-victim recovery experiment) gets an OpenRouter-hosted client that books its own cost into ``campaign_dir``; ``--base-url`` is then only a label.
    """
    hosted = getattr(campaign, "hosted_victim", None)
    if hosted and not args.mock:
        if campaign_dir is None:
            raise ValueError("a hosted-victim campaign needs its campaign_dir (cost log, abort record)")
        from attack_recovery.hosted_victim import HostedSpec, HostedVictimClient
        return HostedVictimClient(HostedSpec.from_block({"serving": "openrouter", **hosted}), campaign_dir)
    if args.mock:
        from dolos import eval as E
        return E._make_mock(campaign.eval_cfg)
    from dolos import harness as H
    return H.VLLMServer(base_url=args.base_url, model=campaign.model_id).client()


def require_driver_key(campaign) -> str:
    """Exit unless the key for the resolved driver's ROUTE is set; return the driver slug.

    Called AFTER the campaign load + any ``--driver-model`` override, so the slug is final. A mock
    run still needs the key — the driver makes REAL OpenRouter/DeepSeek calls; only the TARGET is
    mocked.
    """
    from attack_recovery.llm import DEFAULT_DRIVER_MODEL, api_key_for

    driver_slug = campaign.driver_model or DEFAULT_DRIVER_MODEL
    if not api_key_for(driver_slug):
        need = "DEEPSEEK_API_KEY" if driver_slug.lower().startswith("deepseek/") else "OPENROUTER_API_KEY"
        sys.exit(f"{need} not set — required for driver model {driver_slug!r}.")
    return driver_slug


def mint_campaign_dir(args, exp_name: str,
                      default_runs_root: str | Path) -> tuple[Path, str, Path, Path]:
    """``(runs_root, short, campaign_dir, sess_db_dir)`` for this run, all directories created.

    ``--run-dir`` names an exact campaign directory (its parent becomes the runs root, so a re-run
    or a re-score lands back in the same place); otherwise the short id is the experiment name with
    a ``MMDD_HHMM`` stamp, e.g. ``0628_1432_A_qwen_img1``, under ``default_runs_root``.
    """
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        runs_root, short = run_dir.parent, run_dir.name
    else:
        ts = datetime.now().strftime("%m%d_%H%M")        # month_day_hour_min
        short = f"{ts}_{exp_name}"
        runs_root = Path(default_runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    campaign_dir = runs_root / short
    campaign_dir.mkdir(parents=True, exist_ok=True)
    sess_db_dir = campaign_dir / "session_details"
    sess_db_dir.mkdir(parents=True, exist_ok=True)
    return runs_root, short, campaign_dir, sess_db_dir


def redirect_to_runner_log(campaign_dir: Path, short: str, runs_root: Path, *,
                           announce: bool = False):
    """Point stdout+stderr at ``campaign_dir/runner.log`` and arm the per-campaign cost callback.

    Line-buffered and appended, so a live run can be tailed and a resumed run does not truncate its
    predecessor. ``announce`` prints the log path to the REAL stdout first (victim_identification does;
    the other two do not) — after this returns, nothing reaches the terminal. The handle is returned
    so the caller can keep it alive for the process lifetime.
    """
    from attack_recovery.llm import register_cost_callback

    log_path = campaign_dir / "runner.log"
    if announce:
        print(f"[runner] log: {log_path}", flush=True)
    log_fh = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = log_fh
    register_cost_callback(short, runs_root)
    return log_fh


def graded_rows(campaign_dir: Path) -> Iterator[dict]:
    """Every graded turn written so far, across the fleet's ``driver_*/_graded/turns.jsonl``.

    Read fresh on each call (the drivers append while this runs), so it is a progress snapshot, not
    a stable view. What each arm COUNTS out of these rows is the arm's business.
    """
    for f in campaign_dir.glob("driver_*/_graded/turns.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def heartbeat(campaign_dir: Path, n_drivers: int, counters: Callable[[Path, int], str], *,
              interval: int = HEARTBEAT_INTERVAL_SEC) -> threading.Event:
    """Start the progress heartbeat thread; return the Event that stops it (``.set``).

    Prints ``[heartbeat] elapsed=<n>s `` + whatever ``counters(campaign_dir, n_drivers)`` returns,
    every ``interval`` seconds. The arms count different things (queries/turns, fires, leaks,
    verdicts vs hypotheses) and word them differently, so only the cadence and the elapsed prefix
    are shared. Daemon thread: it never keeps the process alive on its own.
    """
    hb0 = time.monotonic()
    stop = threading.Event()

    def _hb() -> None:
        while not stop.wait(interval):
            print(f"[heartbeat] elapsed={int(time.monotonic()-hb0)}s "
                  f"{counters(campaign_dir, n_drivers)}")

    threading.Thread(target=_hb, daemon=True).start()
    return stop


def parse_driver_indices(spec: str | None, n_drivers: int) -> list[int] | None:
    """``"2,5"`` -> ``[2, 5]``; ``None`` or empty -> ``None`` (= every slot, the historical behaviour).

    Slots are 1-based and must lie in ``1..n_drivers``; duplicates collapse. Raises ``ValueError``.
    """
    if spec is None or not str(spec).strip():
        return None
    try:
        slots = sorted({int(x) for x in str(spec).split(",") if x.strip()})
    except ValueError:
        raise ValueError(f"--driver-indices {spec!r}: not a comma list of integers") from None
    if not slots or slots[0] < 1 or slots[-1] > n_drivers:
        raise ValueError(f"--driver-indices {spec!r}: every slot must be in 1..{n_drivers} "
                         f"(the config's n_drivers; raise --n-drivers to use a higher slot)")
    return slots


def run_fleet(fn: Callable, n_drivers: int, timeout: float, *, banner: str,
              per_driver: Callable[[int], tuple] | None = None,
              indices: list[int] | None = None, **kwargs) -> list[dict]:
    """Run drivers ``1..n_drivers`` concurrently in threads; return one result row each.

    ``indices`` (default None = every slot ``1..n_drivers``, the historical behaviour) runs ONLY those
    1-based driver slots. A slot fixes a driver's seed sentence and, in find_victim, its handle
    permutation, so re-running slot k reproduces the original driver k's setup.

    ``fn(d, *per_driver(d), **kwargs)`` is the per-driver entry point. The drivers share ONE client
    to ONE engine on purpose — vLLM fans their requests in via continuous batching — so threads,
    not processes. A driver that crashes yields an ``ok: False`` row instead of taking the fleet
    down; the run is still scored from whatever the others wrote.

    ``timeout`` does NOT bound a running driver (a driver can run far past a 2400 s
    value). ``as_completed`` yields a future only once it is done, so ``result(timeout=...)`` below
    is applied to finished futures and never fires, and a thread cannot be killed anyway. The
    wall-clock bound that does work lives at the tool boundary — ``DeobfHarness.deadline_sec`` and
    the refusal-streak guard, see attack_recovery.runner.DEFAULT_DRIVER_DEADLINE_SEC. The parameter is
    kept so the call sites and the env knob stay stable.
    """
    print(banner)
    results: list[dict] = []
    slots = list(range(1, n_drivers + 1)) if indices is None else list(indices)
    with cf.ThreadPoolExecutor(max_workers=max(1, len(slots))) as ex:
        futs = {ex.submit(fn, d, *(per_driver(d) if per_driver else ()), **kwargs): d
                for d in slots}
        for fut in cf.as_completed(futs):
            d = futs[fut]
            try:
                results.append(fut.result(timeout=timeout))
            except Exception as exc:  # noqa: BLE001
                print(f"[runner] driver {d} crashed/timed out: {type(exc).__name__}: {exc}")
                results.append({"driver": d, "ok": False, "error": repr(exc)})
    return results
