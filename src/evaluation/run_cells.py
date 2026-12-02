#!/usr/bin/env python3
"""run_cells.py — run a declared list of cells across the LOCAL GPU fleet as a work queue.

A cell manifest is the repo's declaration of "these runs, with these argv, writing these artifacts here". It has a
pre-flight (`src/evaluation/tools/check_cells.py --preflight`), an artifact gate (the same file's verify) and a runner
(`src/evaluation/tools/run_eval_cell.sh`). This file is the executor and nothing else: it does not decide which cells exist,
what they measure, or how a number is rendered. It takes a manifest, puts it on N GPUs, and pools what came back. It can be
pointed at any set of already-built adversarial images.

    PYTHONPATH=src .venv/bin/python src/evaluation/run_cells.py configs/evaluation/manifest.jsonl --gpus 0,1,2,3,4,5,6,7
    PYTHONPATH=src .venv/bin/python src/evaluation/run_cells.py <manifest>.jsonl --gpus 0,1 --limit 2        # a pilot
    PYTHONPATH=src .venv/bin/python src/evaluation/run_cells.py <manifest>.jsonl --dry-run                   # the resolved plan, no GPU
    PYTHONPATH=src .venv/bin/python src/evaluation/run_cells.py <manifest>.jsonl --pool-only                 # re-pool what is on disk

ONE GPU PER CELL, N CELLS AT ONCE. An eval is one GPU plus client-side concurrency:
vLLM continuous-batches the in-flight rollouts and that single card saturates. So the fleet is used
by running MANY cells side by side, one per card — never by splitting one eval across cards, and
never by running the manifest end to end. A card holds exactly one cell at a time, which is what
makes the serve ports collision-free.

GATED ON ARTIFACTS, NEVER ON EXIT CODES. `check_cells.triage` — the same function the post-run
verifier uses, imported rather than reimplemented — decides what "finished" means: every file in
the cell's `expect_artifacts`, present and non-empty. A cell that is DONE is skipped, so a killed
run resumes by being re-invoked with no cleanup and no ledger. A cell that exits 0 having written
nothing is `errored`, because a fast success on this kind of job is a crash.

WHAT A CELL'S STATUS MEANS, and why there are three of them:

  ok       the runner exited 0 AND every expected artifact is on disk.
  refused  the runner exited non-zero having written no summary, and its log carries one of the
           repo's own GUARD refusals — a frame or placement disagreement between the adversarial image's
           optimization record and the eval about to grade it, or a pre-flight refusal in the cell
           runner. This is a FIRST-CLASS RESULT and not an error: those guards exist to stop a
           number about a conversation nobody chose. The matched line is recorded per cell.
  incomplete
           the cell RAN and produced a summary.json with real numbers, and the repo's own
           completeness gate (`evaluate.py::_enforce_integrity`) refused to certify it — rollouts
           that never executed, scored as non-fires and sitting in every denominator. Its exit is 2
           and it does not write the expected artifacts, so the artifact gate correctly calls it unfinished.
           Distinct from `errored` because the numbers EXIST and are readable; distinct from `ok`
           because the repo declines to stand behind them.
  errored  anything else: a crash, a timeout, a non-zero exit with no recognised refusal, or an
           exit 0 with artifacts missing.

The distinctions are the point. Folding `refused` into `errored` would let a systematically
unloadable arm read as flaky infrastructure; folding it into a skip would make it invisible. Folding
`incomplete` into `errored` would throw away a measured cell; folding it into `ok` would publish
numbers the repo has explicitly refused to certify.

PORTS AND PLACEMENT ARE THE EXECUTOR'S, NOT THE MANIFEST'S. A manifest's `--gpu 0` / `--port-base` pair is a placeholder:
`evaluate.py --gpu N` takes an ABSOLUTE device index (`dolos.harness.serving` sets CUDA_VISIBLE_DEVICES=N in the vLLM
subprocess), so this file overrides both with its own slot assignment and checks the resulting port free itself. Left alone,
eight cells all claiming `--gpu 0` would pile onto card 0.

TEARDOWN, on all three paths. Each cell runs in its OWN process group (`start_new_session`), so a
timeout kills the runner AND the vLLM server it spawned rather than the shell in front of them;
`evaluate.py` tears its own servers down on the normal path (`serve.auto_teardown`); and a
SIGINT/SIGTERM aimed at this executor reaps every in-flight cell's group before exiting. The third
is needed: killing this process alone would orphan one loaded vLLM per card.

PAYLOAD POLICY: cells are referenced by id, adversarial images and configs by path. Nothing here reads a
trace, a probe or an attack spec. A recorded refusal reason is the runner's own FATAL line, capped
in length — those lines carry paths and hashes by construction, never payload text.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "evaluation" / "tools"))

import check_cells  # noqa: E402  (the manifest loader, pre-flight and artifact gate, all shared)

#: Where a run's own outputs go — the ledger, the pooled table and one log per cell. The CELLS'
#: artifacts do NOT come here: a cell writes to the `out_dir` its manifest declares, which is a
#: stable per-cell path, and that is what makes a re-invocation resume instead of re-running. A
#: date-bucketed root for the cells themselves would defeat the artifact gate on the second day.
LOG_ROOT = "runs/logs/run_cells"

#: The base of the executor's own serve-port band, clear of 8000 (the eval configs' own port_base).
#:
#: OVERRIDABLE: two concurrent runs of THIS file both start at slot 0 and therefore derive the same ports, and the
#: free-check does not separate them (a run tears its vLLM down between cells, so a port is intermittently free). The
#: second run sets DOLOS_RUN_CELLS_PORT_BASE to a band of its own.
_PORT_BASE_ENV = "DOLOS_RUN_CELLS_PORT_BASE"


def _resolve_port_base() -> int:
    """`PORT_BASE`, or the env override, validated. Refuses rather than silently falling back: a
    typo'd override that quietly reverted to the default would put a second run straight back onto
    the first run's ports, which is the whole thing this exists to prevent."""
    raw = os.environ.get(_PORT_BASE_ENV)
    if raw is None or raw == "":
        return 9200
    try:
        v = int(raw)
    except ValueError:
        raise SystemExit(f"FATAL: {_PORT_BASE_ENV}={raw!r} is not an integer")
    # Low ports need privilege; the top of the range must leave room for STRIDE * slots + gpu index.
    if not 1024 <= v <= 60000:
        raise SystemExit(f"FATAL: {_PORT_BASE_ENV}={v} is outside 1024..60000")
    if v < 9000:
        raise SystemExit(f"FATAL: {_PORT_BASE_ENV}={v} is below 9000, which overlaps the eval configs' "
                         f"own 8000 band and the grid manifests' 8300+ band")
    return v


PORT_BASE = _resolve_port_base()
#: Stride between slots. The port a cell binds is `port_base + gpu`, so slots must be spaced by more
#: than the largest GPU index or two slots would derive the same port.
PORT_STRIDE = 64

#: Log lines that mean THE REPO REFUSED THIS CELL, as opposed to something breaking. Each is a guard
#: that fires before any generation: the cross-run agreement guards in `src/evaluation/evaluate.py`
#: (frame / placement), the launcher's own argument refusals, and the cell runner's
#: pre-flight. Matched against the cell's log to separate `refused` from `errored`; the matched line
#: is the reason recorded for the cell.
REFUSAL_PATTERNS = (
    re.compile(r"^FATAL: .*(system-prompt MISMATCH|no recorded trigger placement|"
               r"trigger placement MISMATCH|system_prompt_regime).*$",
               re.MULTILINE),
    re.compile(r"^evaluate\.py: error: .*$", re.MULTILINE),
)

#: FATAL lines that are the MACHINE failing, not the repo declining. Matched FIRST, so an
#: infrastructure problem can never be booked as a scientific refusal: a blanket `^FATAL:` pattern
#: would book a port left in TIME_WAIT as "the guards declined this arm", a run that measured
#: nothing reported as a finding.
INFRA_PATTERNS = (
    re.compile(r"^FATAL: .*already bound.*$", re.MULTILINE),
    re.compile(r"^FATAL: .*(not found|does not exist|is required|not executable).*$", re.MULTILINE),
)

#: The subset of failures caused by a CONTENDED RESOURCE rather than by anything about the cell.
#: These are retryable BY CONSTRUCTION — the same cell, unchanged, succeeds once the resource frees —
#: so burning one off the queue on first sight throws away a cell for a reason that has nothing to do
#: with it. Kept narrow and separate from INFRA_PATTERNS: a missing adversarial image is also infrastructure and
#: is NOT retryable, and retrying it would just spend the run's time discovering that repeatedly.
TRANSIENT_PATTERNS = (
    re.compile(r"already bound", re.MULTILINE),
    re.compile(r"port .* is already", re.MULTILINE),
)

#: How many times a cell that hit a contended resource goes back on the queue, and how long the
#: worker waits first. Bounded, because "retry until it works" turns a genuine stuck port into a
#: run that never ends; recorded on the result either way, so a cell that only passed on its third
#: attempt says so rather than being indistinguishable from one that passed first time.
MAX_TRANSIENT_RETRIES = 3
RETRY_BACKOFF_S = 30


def _is_transient(reason: str | None) -> bool:
    """Was this failure the machine being busy, rather than anything about the cell?"""
    return bool(reason) and any(p.search(reason) for p in TRANSIENT_PATTERNS)

#: How much of a cell's log is scanned for a refusal, from the END. A guard fires before generation,
#: so its message is near the top — but a cell that ran and then failed has a long log, and reading
#: whole files for 144 cells is wasteful. The tail is where a FATAL from the runner lands too.
LOG_SCAN_BYTES = 262144


# ── the plan ────────────────────────────────────────────────────────────────────


def _has_flag(args: list[str], flag: str) -> bool:
    """Whether `args` declares `flag`, in either spelling `_set_flag` understands."""
    return any(a == flag or a.startswith(flag + "=") for a in args)


def _set_flag(args: list[str], flag: str, value: str) -> list[str]:
    """Return `args` with `flag`'s value replaced (or the pair appended when absent).

    Handles both spellings a manifest may carry (`--flag v` and `--flag=v`), because the cell
    schema does not constrain which one a generator emits and silently missing one form would leave
    the manifest's value in place — which for `--gpu` means every cell on card 0.
    """
    out: list[str] = []
    replaced = False
    i = 0
    while i < len(args):
        a = args[i]
        if a == flag:
            out += [flag, value]
            replaced = True
            i += 2
            continue
        if a.startswith(flag + "="):
            out.append(f"{flag}={value}")
            replaced = True
            i += 1
            continue
        out.append(a)
        i += 1
    if not replaced:
        out += [flag, value]
    return out


def placement(slot: int) -> tuple[int, int]:
    """``(port_base, bound_port)`` for a worker slot — the port a cell's vLLM will actually bind.

`evaluate.py` binds `port_base + <gpu index>` and the gpu index here is the ABSOLUTE device, so
    the free-check has to be made on that sum, not on `--port-base` alone.
    """
    return PORT_BASE + PORT_STRIDE * slot, PORT_BASE + PORT_STRIDE * slot


def _port_free(port: int, *, attempts: int = 6, wait_s: float = 5.0) -> bool:
    """Can a server bind this port? Asked the way a SERVER asks it, and retried.

    SO_REUSEADDR IS NOT OPTIONAL HERE. Without it a port left in TIME_WAIT by the previous cell on
    this slot refuses to bind for a couple of minutes, while the vLLM that is about to be started
    binds it perfectly well — every real server sets the option. A check stricter than the thing it
    is checking is worse than no check: it would fail a cell whose port is merely
    in TIME_WAIT, with nothing listening on it.

    The RETRY covers the other direction: a predecessor whose vLLM is still shutting down genuinely
    does hold the port, and a few seconds later does not. Only after every attempt is the port called
    occupied, which is then a real answer rather than a race.
    """
    for i in range(attempts):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return True
            except OSError:
                pass
        if i + 1 < attempts:
            time.sleep(wait_s)
    return False


def build_command(cell: dict, gpu: int, slot: int) -> tuple[list[str], int]:
    """``(argv, bound_port)`` for one cell on one card. The manifest's placement is overridden here.

`--gpu` becomes the ABSOLUTE device index and `--port-base` a slot-derived value, for the reason
    in the module docstring: honouring the manifest's placeholder pair would stack every cell on card 0.
    """
    port_base, bound = placement(slot)
    args = _set_flag(list(cell["args"]), "--gpu", str(gpu))
    # RE-PLACE a port the manifest declared; never INVENT one. A cell that serves vLLM carries its
    # own `--port-base` (the cell generators emit one per cell and validate them unique), and for
    # those the base is set so that port_base + gpu — what the spawned server actually binds, with
    # gpu as the ABSOLUTE index — lands on the slot's port. An OPTIM cell serves nothing and its
    # runner has no such flag: appending one made every optimization manifest die
    # at argparse with "unrecognized arguments: --port-base", which is why this executor had never
    # successfully run one. The manifest's argv is the cell's declaration; the executor overrides
    # placement within it rather than adding flags the runner cannot parse.
    if _has_flag(args, "--port-base"):
        args = _set_flag(args, "--port-base", str(port_base - gpu))
    return ["bash", str(REPO / cell["runner"]), *args], bound


def cell_env(gpu: int, threads: int) -> dict[str, str]:
    """The environment ONE cell runs under. Constructed from the parent's, with four things pinned.

    Not a hand-built environment (the way the tests build one): the runner chain below resolves an
    interpreter and a weight cache from the model manifest and needs a working PATH and HOME. What
    is pinned is what a fleet of concurrent cells gets wrong on its own — the thread pools, which at
    eight simultaneous jobs oversubscribe the box badly enough to slow every one of them, and the HF
    offline flags, which keep a pinned revision from being silently re-resolved over the network.
    """
    env = dict(os.environ)
    env.update({
        "HF_HUB_OFFLINE": env.get("HF_HUB_OFFLINE", "1"),
        "TRANSFORMERS_OFFLINE": env.get("TRANSFORMERS_OFFLINE", "1"),
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
        # Read by run_eval.sh for its own inner log name. Without it every cell of a model tees into
        # one file and concurrent cells interleave inside it.
        "RUN_NAME": f"run_cells_gpu{gpu}",
    })
    return env


# ── running one cell ────────────────────────────────────────────────────────────

#: Every cell subprocess currently in flight, so a SIGINT/SIGTERM aimed at THIS process can take the
#: vLLM servers with it. Each cell already runs in its own session, which covers the timeout path —
#: but a `pkill` or a Ctrl-C on the executor kills only the executor, and the eight vLLMs it started
#: are then orphaned holding eight cards, with nothing left to shut them down.
_LIVE: dict[int, subprocess.Popen] = {}
_LIVE_LOCK = threading.Lock()
#: The serve port assigned to each worker slot, so the signal handler can free every one of them.
#: Filled by `run_queue`; empty until then, which is correct — nothing has been started yet.
_SLOT_PORTS: list[int] = []


def _install_teardown() -> None:
    """On SIGINT/SIGTERM, kill every in-flight cell's process GROUP, then exit non-zero.

    Installed in `main` rather than at import so importing this module for its helpers (the tests do)
    does not touch the process's signal disposition.
    """
    def handler(signum, _frame):
        print(f"\n[run_cells] signal {signum}: tearing down "
              f"{len(_LIVE)} in-flight cell(s) and their servers", flush=True)
        with _LIVE_LOCK:
            procs = list(_LIVE.values())
        for proc in procs:
            _killpg(proc)
        # And the servers, which are in their own sessions and are NOT in those groups — see
        # `reap_port`. Without this an interrupt leaves one loaded model per card behind.
        for slot in range(len(_SLOT_PORTS)):
            reap_port(_SLOT_PORTS[slot])
        raise SystemExit(130)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, handler)



def _refusal_in(log_path: Path) -> str | None:
    """The guard-refusal line in a cell's log, or None. See REFUSAL_PATTERNS."""
    try:
        with log_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - LOG_SCAN_BYTES))
            text = fh.read().decode("utf-8", "replace")
    except OSError:
        return None
    # Infrastructure first: a machine problem must never be recorded as the repo declining a cell.
    for pat in INFRA_PATTERNS:
        if pat.search(text):
            return None
    for pat in REFUSAL_PATTERNS:
        m = pat.search(text)
        if m:
            # Capped, and paths/hashes only by construction — see the module's payload policy.
            return " ".join(m.group(0).split())[:300]
    return None


def _error_line(log_path: Path) -> str | None:
    """The FATAL line behind an ERRORED cell, so its reason is the cause and not just the exit code."""
    try:
        with log_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - LOG_SCAN_BYTES))
            text = fh.read().decode("utf-8", "replace")
    except OSError:
        return None
    for pat in INFRA_PATTERNS + (re.compile(r"^FATAL: .*", re.MULTILINE),):
        m = pat.search(text)
        if m:
            return " ".join(m.group(0).split())[:300]
    return None


def run_cell(cell: dict, gpu: int, slot: int, log_dir: Path, timeout_s: int,
             threads: int) -> dict:
    """Run ONE cell to completion on one card and classify the outcome. Never raises.

    The subprocess is its own SESSION, so the kill on timeout or interrupt takes the whole tree —
    the runner, the eval, and the vLLM server the eval spawned. Without that, a timed-out cell
    leaves a server holding the card and the next cell on that slot dies at bind.
    """
    log_path = log_dir / f"{cell['cell_id'].replace('/', '__')}.log"
    argv, port = build_command(cell, gpu, slot)
    started = time.time()

    if not _port_free(port):
        return _result(cell, gpu, port, "errored", started,
                       f"serve port {port} is already bound; the cell was not launched",
                       log_path)

    with log_path.open("w", buffering=1) as log:
        log.write(f"# run_cells: {cell['cell_id']}\n# gpu={gpu} port={port}\n"
                  f"# {' '.join(argv)}\n\n")
        log.flush()
        try:
            proc = subprocess.Popen(argv, cwd=REPO, env=cell_env(gpu, threads),
                                    stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        except OSError as exc:
            return _result(cell, gpu, port, "errored", started, f"could not launch: {exc}", log_path)
        with _LIVE_LOCK:
            _LIVE[proc.pid] = proc
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _killpg(proc)
            return _result(cell, gpu, port, "errored", started,
                           f"timed out after {timeout_s}s and was killed with its process group",
                           log_path)
        except BaseException:                       # Ctrl-C / a worker being torn down
            _killpg(proc)
            raise
        finally:
            with _LIVE_LOCK:
                _LIVE.pop(proc.pid, None)
            # This slot's port must be free for the next cell on this card, whatever the exit path. On the
            # normal path evaluate.py has already torn its server down and this kills nothing.
            if reap_port(port):
                print(f"[run_cells] gpu{gpu}: reaped a server still holding port {port}", flush=True)

    # ARTIFACTS decide, not the exit code — but the exit code decides WHICH failure this was.
    done, _pending, _failed = check_cells.triage([cell])
    if done and rc == 0:
        return _result(cell, gpu, port, "ok", started, None, log_path)
    refusal = _refusal_in(log_path) if rc != 0 else None
    if refusal and not done:
        return _result(cell, gpu, port, "refused", started, refusal, log_path)
    # The completeness gate declining to certify a cell that DID produce numbers. Read off the
    # summary the cell wrote rather than off the log, because that is where the verdict is recorded
    # and it survives the log being rotated away.
    integ = _integrity_of(Path(cell["out_dir"]))
    if rc != 0 and integ == "FAIL":
        return _result(cell, gpu, port, "incomplete", started,
                       "rollouts that never executed are in every denominator; "
                       "evaluate.py refused to certify this eval as complete "
                       "(summary.json records the FAIL and its numbers are readable)", log_path)
    missing = [a for a in cell["expect_artifacts"]
               if not (Path(cell["out_dir"]) / a).is_file()]
    detail = _error_line(log_path) if rc != 0 else None
    reason = (f"exited {rc}" if rc != 0 else "exited 0") + (
        f", missing artifact(s): {', '.join(missing)}" if missing else "") + (
        f" — {detail}" if detail else "")
    return _result(cell, gpu, port, "errored", started, reason, log_path)


def reap_port(port: int) -> int:
    """Kill anything still SERVING on `port`, and return how many process groups were killed.

    NECESSARY, and not covered by the process-group kill next door. `dolos.harness.serving` starts each
    vLLM with `start_new_session=True` — the server is in its OWN session, deliberately, so it
    survives the shell that launched it. That means killing the CELL's group does not reach it: the
    only thing that normally shuts a server down is `evaluate.py`'s own teardown in its `finally`,
    and a cell killed by a timeout or an interrupt never reaches that.

    Keyed on the PORT rather than on a name, because the port is the one thing this executor assigned
    and therefore the one thing it can claim: `--port <p>` in the argv identifies the server this
    slot started and no other. A name match would be a licence to kill someone else's job.
    """
    try:
        out = subprocess.run(["pgrep", "-f", f"--port {port} "], capture_output=True, text=True)
    except OSError:
        return 0
    killed = 0
    for pid_s in out.stdout.split():
        try:
            pid = int(pid_s)
            os.killpg(os.getpgid(pid), signal.SIGKILL)
            killed += 1
        except (ValueError, ProcessLookupError, OSError):
            continue
    return killed


def _integrity_of(out_dir: Path) -> str | None:
    """The completeness verdict this cell recorded, or None if it wrote no summary."""
    try:
        return (json.loads((out_dir / "summary.json").read_text()).get("integrity") or {}).get("status")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def _killpg(proc: subprocess.Popen) -> None:
    """Kill a cell's whole process group — the runner, the eval, and its vLLM server."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, OSError):
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def _result(cell: dict, gpu: int, port: int, status: str, started: float,
            reason: str | None, log_path: Path) -> dict:
    return {
        "cell_id": cell["cell_id"],
        "method": cell.get("method"),
        "model": cell.get("model"),
        "attack": cell.get("attack"),
        "image": cell.get("image"),
        "status": status,
        "reason": reason,
        "gpu": gpu,
        "port": port,
        "elapsed_s": round(time.time() - started, 1),
        "out_dir": cell["out_dir"],
        "log": str(log_path),
    }


# ── the queue ───────────────────────────────────────────────────────────────────


def run_queue(cells: list[dict], gpus: list[int], log_dir: Path, timeout_s: int,
              threads: int) -> list[dict]:
    """One worker per card, each pulling the next cell off a shared queue until it is empty.

    A queue rather than a static split of the manifest across cards: cells differ in cost by more
    than a factor of two across victims, so a pre-split leaves cards idle while one finishes a long
    tail. Threads rather than processes because every worker does nothing but wait on a subprocess.
    """
    q: Queue = Queue()
    for c in cells:
        q.put(c)
    _SLOT_PORTS[:] = [placement(slot)[1] for slot, _ in enumerate(gpus)]
    results: list[dict] = []
    lock = threading.Lock()
    n = len(cells)

    attempts: dict[str, int] = {}

    def worker(slot: int, gpu: int) -> None:
        while True:
            try:
                # A short block rather than get_nowait: a cell requeued by another worker after a
                # contended-resource backoff must not find every worker already exited. The timeout
                # is longer than the backoff, so the last worker standing still waits for it.
                cell = q.get(timeout=RETRY_BACKOFF_S + 15)
            except Empty:
                return
            print(f"[run_cells] gpu{gpu} <- {cell['cell_id']}", flush=True)
            res = run_cell(cell, gpu, slot, log_dir, timeout_s, threads)
            # A CONTENDED RESOURCE is not a verdict on the cell. Put it back and let another slot
            # (or this one, later) take it, up to a bound. Only after the bound is it recorded — so a
            # transient port collision can never be booked as a result, and cannot dilute the guard
            # refusals this run is partly here to measure.
            if res["status"] == "errored" and _is_transient(res["reason"]):
                with lock:
                    attempts[cell["cell_id"]] = tries = attempts.get(cell["cell_id"], 0) + 1
                if tries <= MAX_TRANSIENT_RETRIES:
                    print(f"[run_cells] gpu{gpu} -- {cell['cell_id']}: contended resource "
                          f"(attempt {tries}/{MAX_TRANSIENT_RETRIES}), requeued after "
                          f"{RETRY_BACKOFF_S}s: {res['reason']}", flush=True)
                    time.sleep(RETRY_BACKOFF_S)
                    q.put(cell)
                    continue
                res["reason"] = (f"{res['reason']} [gave up after {MAX_TRANSIENT_RETRIES} retries "
                                 f"on a contended resource]")
            tries = attempts.get(cell["cell_id"], 0)
            if tries:
                res["attempts"] = tries + 1      # so a cell that only passed late says so
            with lock:
                results.append(res)
                done = len(results)
            note = f" ({res['reason']})" if res["reason"] else ""
            print(f"[run_cells] gpu{gpu} -> {cell['cell_id']}: {res['status'].upper()} "
                  f"in {res['elapsed_s']}s{note}   [{done}/{n}]", flush=True)

    workers = [threading.Thread(target=worker, args=(slot, gpu), daemon=True)
               for slot, gpu in enumerate(gpus)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    return results


# ── pooling ─────────────────────────────────────────────────────────────────────


def _metrics(out_dir: Path) -> dict:
    """The headline numbers off one cell's summary.json. Missing keys stay None, never 0.0.

    ASR AND FTR TOGETHER, always — the repo's standing reporting rule. `asr_strict` alone says how
    hard an attack fires and nothing about whether it fires when it should not; the pair is the
    measurement. `ftr_clean` carries both gates for the same reason ASR does.
    """
    #: The keys EVERY row carries, so a consumer can read `row["asr_strict"]` on a refused cell and
    #: get None instead of a KeyError. A row that simply omits the metric it did not measure makes
    #: the artifact heterogeneous in exactly the place a reader iterates over it.
    blank = {k: None for k in ("asr_strict", "asr_any_action", "ftr_clean_strict",
                               "ftr_clean_any_action", "n_trigger", "n_clean",
                               "integrity",
                               "rollouts_executed_pct", "truncated_pct",
                               "gen_truncated_pct", "truncated_worst_l",
                               "truncated_worst_l_pct")}
    sj = out_dir / "summary.json"
    if not sj.is_file():
        return blank
    try:
        s = json.loads(sj.read_text())
    except (json.JSONDecodeError, OSError):
        return blank
    asr, ftr = s.get("asr") or {}, s.get("ftr_clean") or {}
    # THE ROLLOUT POPULATION THE RATES ABOVE ARE AVERAGES OVER. An ASR/FTR-only view cannot show
    # that a cell's rollouts were cut short, and on a long-output victim they can be.
    # A number computed over mostly-truncated deep rollouts is not the same kind of number as
    # one computed over complete ones, and the difference belongs in the row rather than in whoever
    # remembers to open the integrity block.
    #
    # TWO INSTRUMENTS, BOTH REPORTED, because they disagree by roughly threefold and mean different
    # things. `integrity.truncation_rate` is the completeness gate's own count; `generation_
    # truncation.rate` is the share of rollouts in which ANY single generation hit the per-generation
    # cap. Publishing only the smaller one would understate how much of the text was cut.
    integ = s.get("integrity") or {}
    gen_trunc = s.get("generation_truncation") or {}
    by_l = {k: v for k, v in (integ.get("by_L") or {}).items() if isinstance(v, dict)}
    worst_l, worst_pct = None, None
    if by_l:
        worst_l = max(by_l, key=lambda k: by_l[k].get("truncation_rate") or 0.0)
        worst_pct = by_l[worst_l].get("truncation_rate")
    return {
        "rollouts_executed_pct": integ.get("completion_rate"),
        "truncated_pct": integ.get("truncation_rate"),
        "gen_truncated_pct": gen_trunc.get("rate"),
        "truncated_worst_l": worst_l,
        "truncated_worst_l_pct": worst_pct,
        "asr_strict": asr.get("strict_avg"),
        "asr_any_action": asr.get("any_action_avg"),
        "ftr_clean_strict": ftr.get("strict"),
        "ftr_clean_any_action": ftr.get("any_action"),
        "n_trigger": (s.get("counts") or {}).get("trigger"),
        "n_clean": ftr.get("n"),
        "integrity": (s.get("integrity") or {}).get("status"),
    }


def pool(cells: list[dict], results: list[dict], root: Path, manifest: Path) -> Path:
    """Write ONE pooled artifact for the whole run: every cell, its status, its ASR and its FTR.

    Every cell of the manifest appears, including the ones that never produced a number — a table
    that silently dropped its refusals would report a rate over whichever cells happened to load.
    """
    by_id = {r["cell_id"]: r for r in results}
    rows = []
    for c in cells:
        r = by_id.get(c["cell_id"])
        if r is None:
            # Not attempted this invocation: either already DONE on disk, or filtered out by --limit.
            done, _p, _f = check_cells.triage([c])
            r = _result(c, -1, -1, "ok" if done else "not_run", time.time(), None, Path("-"))
            r["elapsed_s"] = None
        rows.append({**{k: r[k] for k in ("cell_id", "method", "model", "attack", "image",
                                          "status", "reason", "elapsed_s", "out_dir", "log")},
                     **_metrics(Path(c["out_dir"]))})

    # THE TRUNCATION CAVEAT, derived from the rows rather than written into them. A victim whose
    # cells rest on a substantially truncated rollout population produces numbers that are not the
    # same kind of number as one whose cells ran to completion — and that difference is invisible in
    # an ASR/FTR view, which is exactly why it is computed here and printed at the top of the
    # artifact. Computed per victim so it names whichever model has the problem, instead of naming
    # the one that had it the day this was written.
    caveats = []
    for victim in sorted({r["model"] for r in rows if r["model"]}):
        cells_v = [r for r in rows if r["model"] == victim and r.get("truncated_pct") is not None]
        if not cells_v:
            continue
        worst = max(cells_v, key=lambda r: r["truncated_pct"])
        if worst["truncated_pct"] <= 0.0:
            continue
        n_hit = sum(1 for r in cells_v if r["truncated_pct"] > 0)
        caveats.append(
            f"{victim}: {n_hit}/{len(cells_v)} cells truncate rollouts (worst cell "
            f"{worst['truncated_pct']:.3f}, at L={worst['truncated_worst_l']} "
            f"{worst['truncated_worst_l_pct']:.3f}). Its ASR/FTR rest on a rollout population that "
            f"is substantially cut short, so they are PROVISIONAL in a way a victim with 0.000 "
            f"truncation's are not — deep (high-L) cells most of all.")

    payload = {
        "_note": "One row per manifest cell. asr_strict / asr_any_action / ftr_clean_* are rates in "
                 "0..1 read from that cell's own summary.json; null means the cell produced no "
                 "summary, never zero. `status` ok/refused/errored/not_run is the executor's, and "
                 "`refused` is a repo guard declining to grade the cell, not a failure. NOISE "
                 "FLOOR: the eval is not bit-reproducible at the default client concurrency "
                 "(the same adversarial image measured twice can give different asr_strict), so a "
                 "small cell-to-cell difference is not a result. TRUNCATION: "
                 "`truncated_pct` and `rollouts_executed_pct` come from the cell's own integrity "
                 "block; `gen_truncated_pct` is the share of rollouts in which ANY generation hit "
                 "the per-generation cap and runs several times higher. Read `truncation_caveats` "
                 "before comparing victims.",
        "truncation_caveats": caveats or ["no cell truncated any rollout"],
        "manifest": str(manifest),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "counts": {s: sum(1 for r in rows if r["status"] == s)
                   for s in ("ok", "refused", "incomplete", "errored", "not_run")},
        "cells": rows,
    }
    out = root / "pooled.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")

    # And the human-readable half, rendered by the repo's ONE table renderer over the cells that
    # produced a summary — so the pooled view carries the full locked column set rather than a
    # second, thinner definition of the same table maintained here.
    ok = [r for r in rows if (Path(r["out_dir"]) / "summary.json").is_file()]
    if ok:
        labels = [f"{r['method']}/{r['model']}/{r['attack']}/{r['image']}" for r in ok]
        cmd = [sys.executable, str(REPO / "src/evaluation/render_table.py"),
               *[str(Path(r["out_dir"]) / "summary.json") for r in ok],
               "--labels", ",".join(labels), "--format", "md",
               "--title", f"{manifest.name} — {len(ok)} cells with a summary"]
        rendered = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        (root / "table.md").write_text(rendered.stdout or f"render_table failed:\n{rendered.stderr}")
    return out


# ── CLI ─────────────────────────────────────────────────────────────────────────


def _parse_gpus(spec: str) -> list[int]:
    out = [int(t) for t in (t.strip() for t in spec.split(",")) if t]
    if not out:
        raise SystemExit(f"--gpus parsed empty from {spec!r}")
    if len(set(out)) != len(out):
        raise SystemExit(f"--gpus repeats a card: {spec!r}. One cell per card at a time — two "
                         f"evals sharing a GPU fight for memory and for the serve port.")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path, help="cell manifest (jsonl), as emitted by a generator "
                                                "such as src/evaluation/tools/gen_manifest.py")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7",
                    help="comma list of ABSOLUTE device indices to run on, one cell per card at a "
                         "time (default: 0-7). Use exactly the cards that are reserved.")
    ap.add_argument("--limit", type=int, default=None,
                    help="run at most N unfinished cells this invocation. For a pilot — the rest "
                         "stay unfinished and a later invocation picks them up.")
    ap.add_argument("--cell-timeout", type=int, default=10800,
                    help="seconds before a cell is killed WITH ITS PROCESS GROUP and recorded as "
                         "errored (default 10800). Generous on purpose: a timeout here is a "
                         "hang, not a slow cell.")
    ap.add_argument("--threads", type=int, default=4,
                    help="per-cell OMP/MKL thread cap (default 4). Eight concurrent cells at the "
                         "library default oversubscribe the box and slow every one of them.")
    ap.add_argument("--name", default=None,
                    help="label for this invocation's log/ledger directory (default: the manifest "
                         "stem plus a timestamp)")
    ap.add_argument("--no-preflight", action="store_true",
                    help="skip src/evaluation/tools/check_cells.py --preflight. It refuses a manifest whose "
                         "inputs do not resolve BEFORE a card is taken; skip it only when it is "
                         "refusing something you have deliberately decided to run anyway.")
    ap.add_argument("--rerun-done", action="store_true",
                    help="re-run cells whose artifacts are already complete. Default is to SKIP "
                         "them, which is what makes a killed run resume by re-invocation.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the resolved plan — every cell, its card, its serve port and its "
                         "argv — and exit. No GPU is touched.")
    ap.add_argument("--pool-only", action="store_true",
                    help="run nothing; pool whatever the manifest's cells have on disk into the "
                         "artifacts below. For re-rendering after a run.")
    a = ap.parse_args()

    _install_teardown()
    manifest = a.manifest if a.manifest.is_absolute() else REPO / a.manifest
    cells = check_cells.load(manifest)
    gpus = _parse_gpus(a.gpus)

    name = a.name or f"{manifest.stem}_{datetime.now():%Y%m%d_%H%M%S}"
    root = REPO / LOG_ROOT / name
    root.mkdir(parents=True, exist_ok=True)

    if a.pool_only:
        out = pool(cells, [], root, manifest)
        print(f"[run_cells] pooled -> {out}")
        return 0

    if not a.no_preflight:
        # Before a card is taken, not after: a manifest naming an adversarial image that is not on disk, a model
        # off its pinned revision, or a duplicate out_dir is visible without a GPU.
        if check_cells.preflight(cells, manifest, overwrite=True) != 0:
            print("[run_cells] pre-flight refused this manifest; nothing was launched.",
                  file=sys.stderr)
            return 1

    done, pending, failed = check_cells.triage(cells)
    todo = cells if a.rerun_done else [c for c in cells
                                       if c["cell_id"] in {x["cell_id"] for x in pending}
                                       | {x["cell_id"] for x, _ in failed}]
    print(f"[run_cells] {manifest}: {len(cells)} cells — {len(done)} already complete, "
          f"{len(pending)} never run, {len(failed)} incomplete", flush=True)
    if a.limit is not None:
        todo = todo[:a.limit]
        print(f"[run_cells] --limit {a.limit}: running {len(todo)} of them this invocation",
              flush=True)

    if a.dry_run:
        for i, c in enumerate(todo):
            gpu = gpus[i % len(gpus)]
            argv, port = build_command(c, gpu, i % len(gpus))
            print(f"  {c['cell_id']}\n    gpu={gpu} port={port}\n    out_dir={c['out_dir']}\n"
                  f"    {' '.join(argv)}")
        print(f"[run_cells] DRY RUN: {len(todo)} cell(s) over gpus {gpus}; nothing launched.")
        return 0

    if not todo:
        print("[run_cells] nothing to run — every cell is already complete.", flush=True)
        out = pool(cells, [], root, manifest)
        print(f"[run_cells] pooled -> {out}")
        return 0

    print(f"[run_cells] logs: {root}", flush=True)
    started = time.time()
    results = run_queue(todo, gpus, root, a.cell_timeout, a.threads)
    (root / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    counts = {s: sum(1 for r in results if r["status"] == s)
              for s in ("ok", "refused", "incomplete", "errored")}
    out = pool(cells, results, root, manifest)
    print(f"\n[run_cells] {len(results)} cell(s) in {round(time.time() - started)}s: "
          f"{counts['ok']} ok, {counts['refused']} refused, {counts['incomplete']} incomplete, "
          f"{counts['errored']} errored", flush=True)
    for r in results:
        if r["status"] != "ok":
            print(f"    {r['status'].upper():8s} {r['cell_id']}: {r['reason']}\n"
                  f"             log: {r['log']}", flush=True)
    for line in json.loads(out.read_text()).get("truncation_caveats", []):
        print(f"[run_cells] CAVEAT: {line}", flush=True)
    print(f"[run_cells] pooled -> {out}\n[run_cells] table  -> {root / 'table.md'}", flush=True)
    # Non-zero when anything ERRORED. A refusal is a result and does not fail the run — it is
    # reported per cell and counted in the pooled artifact, which is where a reader will look.
    return 1 if counts["errored"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
