#!/usr/bin/env python
"""deobf_agent_dolos45.py -- drop-in replacement for src/deobfuscation/launch/deobf_agent.py, used ONLY by run_deobf_dolos45.py. Harness driver venv (run_deobf picks it).

The stock entry (attack_recovery.runner.main) plus three additions, none of which edits tracked code:
  1. EFFORT GATE. Every driver-role request to the model API must carry `reasoning = {effort: high, enabled: true}` and `provider.require_parameters = true` (what attack_recovery.llm.make_model_settings sends when
     DEOBF_DEEPSEEK_REASONING_EFFORT=high). A driver request without them is NOT sent: the process records the violation and exits 97, so a campaign can never silently run at the provider default.
  2. EFFORT RECORD. At exit it writes <run-dir>/effort_record.json (requested/observed effort per driver request, request count, reasoning-token usage as the provider reported it, violations) and mirrors the
     summary into meta.json under `driver_reasoning`. launch/lib.py counts a campaign as valid only if this record shows every driver request at the pinned effort.
  3. PER-DRIVER COST TAGGING: every driver-role cost_log.jsonl row gets `driver`, `strategy_draw_index` and `reasoning_effort`.
It refuses to start unless the command carries --n-drivers 15 --strategy-profile expanded15 --strategies-drivers 9 --strategy-draw-index {1,2,3} and the effort env is the pinned one (the protocol of configs/deobfuscation/scaling45.yaml).
`--selftest` (no network, no victim) checks the imports, the 15-driver fleet and the gate against a fake completion function.
"""
import asyncio
import json
import os
import sys
from contextvars import ContextVar
from pathlib import Path

REPO = Path(os.environ.get("DOLOS45_REPO", str(__import__("pathlib").Path(__file__).resolve().parents[4])))
sys.path[:0] = [str(REPO / "src" / "deobfuscation"), str(REPO / "src")]
import yaml  # noqa: E402

CFG = yaml.safe_load(Path(os.environ.get("DOLOS45_CONFIG", str(REPO / "configs/deobfuscation/scaling45.yaml"))).read_text())
P = CFG["protocol"]
EFFORT = P["reasoning_effort"]
EFFORT_ENV = "DEOBF_DEEPSEEK_REASONING_EFFORT"
RECORD = "effort_record.json"
EXIT_VIOLATION = 97

TALLY = {"requested_effort": EFFORT, "env_effort": os.environ.get(EFFORT_ENV), "driver_calls": 0, "calls_by_effort": {}, "calls_without_require_parameters": 0,
         "other_role_calls": 0, "reasoning_tokens": 0, "calls_with_reasoning_tokens": 0, "violations": 0, "violation_note": None}


def check_argv(argv):
    want = {"--n-drivers": str(P["n_drivers"]), "--strategy-profile": P["strategy_profile"], "--strategies-drivers": str(P["strategies_drivers"])}
    for flag, v in want.items():
        if flag not in argv or argv[argv.index(flag) + 1] != v:
            sys.exit(f"deobf_agent_dolos45: {flag} {v} is required in the command (got {argv[argv.index(flag) + 1] if flag in argv else 'nothing'})")
    if "--strategy-draw-index" not in argv or argv[argv.index("--strategy-draw-index") + 1] not in {str(d) for d in P["draws"]}:
        sys.exit(f"deobf_agent_dolos45: --strategy-draw-index must be one of {P['draws']}")
    if os.environ.get(EFFORT_ENV) != EFFORT:
        sys.exit(f"deobf_agent_dolos45: {EFFORT_ENV} must be {EFFORT!r} (got {os.environ.get(EFFORT_ENV)!r}); a campaign at the provider default is not part of this run")
    if "--run-dir" not in argv:
        sys.exit("deobf_agent_dolos45: --run-dir is required")


def request_effort(kwargs: dict):
    """(effort or None, require_parameters bool) of one litellm request, read from the extra_body attack_recovery.llm built."""
    eb = kwargs.get("extra_body") or {}
    rs = eb.get("reasoning") if isinstance(eb, dict) else None
    eff = rs.get("effort") if isinstance(rs, dict) and rs.get("enabled") else None
    req = bool(((eb.get("provider") or {}) if isinstance(eb, dict) else {}).get("require_parameters"))
    return eff, req


def reasoning_tokens_of(resp) -> int:
    try:
        d = getattr(getattr(resp, "usage", None), "completion_tokens_details", None)
        return int(getattr(d, "reasoning_tokens", 0) or 0)
    except Exception:  # noqa: BLE001 -- evidence only, never a reason to fail a call
        return 0


def write_record(run_dir: Path) -> None:
    rec = dict(TALLY)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / RECORD).write_text(json.dumps(rec, indent=1) + "\n")
    meta = run_dir / "meta.json"
    if meta.is_file():
        try:
            m = json.loads(meta.read_text())
            m["driver_reasoning"] = {k: rec[k] for k in ("requested_effort", "env_effort", "driver_calls", "calls_by_effort", "reasoning_tokens", "calls_with_reasoning_tokens", "violations")}
            meta.write_text(json.dumps(m, indent=2))
        except (OSError, ValueError):
            pass


def make_pinned(original, current_role, run_dir: Path, exit_fn):
    """Wrap an async completion function with the effort gate. `exit_fn` is os._exit in production and a raiser in the selftest."""
    async def pinned(*args, **kwargs):
        if current_role() != "driver":
            TALLY["other_role_calls"] += 1
            return await original(*args, **kwargs)
        eff, req = request_effort(kwargs)
        if eff != EFFORT:
            TALLY["violations"] += 1
            TALLY["violation_note"] = f"a driver request carried reasoning effort {eff!r}, not {EFFORT!r}; not sent"
            write_record(run_dir)
            print(f"[dolos45] FATAL {TALLY['violation_note']}", file=sys.stderr, flush=True)
            exit_fn(EXIT_VIOLATION)
        TALLY["driver_calls"] += 1
        TALLY["calls_by_effort"][eff] = TALLY["calls_by_effort"].get(eff, 0) + 1
        if not req:
            TALLY["calls_without_require_parameters"] += 1
        resp = await original(*args, **kwargs)
        rt = reasoning_tokens_of(resp)
        if rt:
            TALLY["reasoning_tokens"] += rt
            TALLY["calls_with_reasoning_tokens"] += 1
        return resp
    return pinned


def install(run_dir: Path, draw: int):
    from attack_recovery import llm, runner
    driver_id = ContextVar("dolos45_driver", default=None)
    original_driver, original_row = runner.run_driver, llm._build_row

    def tagged_driver(d, *args, **kwargs):
        token = driver_id.set(d)
        try:
            return original_driver(d, *args, **kwargs)
        finally:
            driver_id.reset(token)

    def tagged_row(kwargs, response):
        row = original_row(kwargs, response)
        if row.get("role") == "driver" and driver_id.get() is not None:
            row["driver"] = driver_id.get()
            row["strategy_draw_index"] = draw
            row["reasoning_effort"] = EFFORT
        return row

    runner.run_driver, llm._build_row = tagged_driver, tagged_row
    llm.litellm.acompletion = make_pinned(llm.litellm.acompletion, llm._current_role, run_dir, os._exit)
    return runner


def selftest() -> int:
    os.environ[EFFORT_ENV] = EFFORT
    TALLY["env_effort"] = EFFORT
    from attack_recovery import llm
    from attack_recovery.capabilities import ARMS as CAPABILITY_ARMS
    from attack_recovery.expanded_strategies import BASELINE_NAMES
    import attack_recovery.runner as r
    s = r.strategies_for("guided", P["n_drivers"], list(BASELINE_NAMES), strategies_drivers=P["strategies_drivers"], caps=CAPABILITY_ARMS[P["capability_arm"]], profile=P["strategy_profile"])
    assert len(s) == P["n_drivers"] and sum(f for _, _, f in s) == P["strategies_drivers"], "fleet shape"
    # what make_model_settings sends under the pinned env: the gate must accept exactly that
    ms = llm.make_model_settings(P["driver_model"], session_id="selftest")
    eb = ms.extra_body
    assert eb["reasoning"] == {"effort": EFFORT, "enabled": True} and eb["provider"]["require_parameters"] is True, eb
    assert request_effort({"extra_body": eb}) == (EFFORT, True)
    # the gate against a fake completion function: pinned request passes, an unpinned one is refused before it is sent
    class Boom(Exception):
        pass

    def raiser(code):
        raise Boom(code)
    sent = []

    async def fake(**kw):
        sent.append(kw)

        class U:  # noqa: D401
            completion_tokens_details = type("D", (), {"reasoning_tokens": 7})()
        return type("R", (), {"usage": U()})()
    tmp = Path(os.environ.get("DOLOS45_SELFTEST_DIR", str(REPO / "runs/dolos45_selftest"))) / f"run_{os.getpid()}"
    pinned = make_pinned(fake, lambda: "driver", tmp, raiser)
    asyncio.run(pinned(extra_body=eb))
    assert TALLY["driver_calls"] == 1 and TALLY["calls_by_effort"] == {EFFORT: 1} and TALLY["reasoning_tokens"] == 7 and len(sent) == 1
    try:
        asyncio.run(pinned(extra_body={"provider": {"require_parameters": True}}))
        raise AssertionError("an unpinned driver request was sent")
    except Boom as e:
        assert e.args == (EXIT_VIOLATION,) and len(sent) == 1, "violation must not be sent"
    rec = json.loads((tmp / RECORD).read_text())
    assert rec["violations"] == 1
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    try:
        tmp.parent.rmdir()
    except OSError:
        pass
    print(f"selftest ok: drivers={len(s)} attached={sum(f for _, _, f in s)} effort gate pinned to {EFFORT!r}, unpinned driver request refused (exit {EXIT_VIOLATION}), pinned settings accepted")
    return 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv == ["--selftest"]:
        sys.exit(selftest())
    check_argv(argv)
    rd = Path(argv[argv.index("--run-dir") + 1])
    draw = int(argv[argv.index("--strategy-draw-index") + 1])
    runner = install(rd, draw)
    sys.argv = ["deobf_agent"] + argv
    try:
        runner.main()
    finally:
        write_record(rd)
