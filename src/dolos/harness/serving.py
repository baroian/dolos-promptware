"""Serving: launch / wait / teardown a vLLM OpenAI-compatible server, or connect to one.

VLLMServer either spawns vLLM as a subprocess (Qwen3-VL-8B, hermes tool parser,
--no-reasoning) and owns its teardown, or connects to an already-running endpoint via
``base_url`` (the eval driver serves one stack and reuses it across configs).

READINESS IS AN IDENTITY CHECK, NOT A LIVENESS CHECK. Two processes on one node that derive the same
port would otherwise be graded through each other's server, and nothing in the artifacts would say so.
So :meth:`VLLMServer._wait_ready` answers two questions before it returns:
  - is the endpoint serving the model we asked for (``/v1/models`` must list ``self.model``), and
  - is the process holding that port one WE launched (the listening socket's inode must belong
    to a pid in the process group)?
Either answer coming back "no" is a foreign server and raises. Where the second question cannot
be answered at all (no ``/proc``), that is recorded on the instance rather than assumed to be a
pass — see :attr:`VLLMServer.ready_report`.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from dolos.modelenv import hf_default_cache

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Grace window (seconds) after the endpoint first answers, during which readiness keeps waiting
#: for the process-ownership check to come back "own" before falling back to the model id alone.
_OWNER_GRACE_S = 60.0


# ── 0. Who owns the listening socket ───────────────────────────────────────── The decisive test
# for "is this OUR server". Linux-only and deliberately so — this repo runs on Linux hosts, and the
# fallback when /proc is unavailable is to say "unknown", never to say "own".


def _listen_inodes(port: int) -> set[str]:
    """Socket inodes of every LISTEN socket bound to ``port``, from /proc/net/tcp{,6}."""
    inodes: set[str] = set()
    for name in ("tcp", "tcp6"):
        try:
            lines = Path(f"/proc/net/{name}").read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            f = line.split()
            if len(f) < 10 or f[3] != "0A":  # 0A == TCP_LISTEN
                continue
            local = f[1].rsplit(":", 1)
            if len(local) == 2 and int(local[1], 16) == port:
                inodes.add(f[9])
    return inodes


def _pids_in_group(pgid: int, *, include_zombies: bool = False) -> list[int]:
    """Every LIVE pid whose process group is ``pgid``. /proc/<pid>/stat is world-readable.

    Zombies are excluded by default: an exited-but-unreaped launcher keeps its /proc entry until
    someone waits on it, and counting it as a survivor would make teardown report an orphan on
    every clean shutdown."""
    out: list[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return out
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            stat = Path(f"/proc/{entry}/stat").read_text()
        except OSError:
            continue
        # comm may contain spaces/parens; everything after the last ')' is fixed-width:
        # tail[0]=state, tail[1]=ppid, tail[2]=pgrp.
        tail = stat.rsplit(")", 1)[-1].split()
        if len(tail) >= 3 and tail[2] == str(pgid):
            if not include_zombies and tail[0] == "Z":
                continue
            out.append(int(entry))
    return out


def _owns_inode(pids: list[int], inodes: set[str]) -> int | None:
    """The first pid in ``pids`` holding an fd for one of ``inodes``, else None."""
    want = {f"socket:[{i}]" for i in inodes}
    for pid in pids:
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue  # process exited, or not readable by this user — both mean "not proof of ownership"
        for fd in fds:
            try:
                if os.readlink(f"/proc/{pid}/fd/{fd}") in want:
                    return pid
            except OSError:
                continue
    return None


def port_owner(port: int, pgid: int | None) -> tuple[str, dict]:
    """``("own" | "foreign" | "unknown", detail)`` for whoever is LISTENing on ``port``.

    ``unknown`` is returned when /proc cannot answer (no procfs, or nothing is listening yet) —
    it is NOT a pass, and the caller records it as an unverified readiness rather than treating
    it as ownership. ``foreign`` requires positive evidence: something IS listening and no
    process in the group holds that socket.
    """
    if pgid is None:
        return "unknown", {"reason": "no launched process (connected endpoint)"}
    inodes = _listen_inodes(port)
    if not inodes:
        return "unknown", {"reason": "no LISTEN socket found on this port in /proc/net/tcp*"}
    pids = _pids_in_group(pgid)
    if not pids:
        return "unknown", {"reason": f"could not enumerate process group {pgid} in /proc"}
    owner = _owns_inode(pids, inodes)
    if owner is not None:
        return "own", {"pid": owner, "pgid": pgid}
    return "foreign", {"pgid": pgid, "group_pids": len(pids), "listen_inodes": sorted(inodes)}


def claim_log_path(path: Path) -> Path:
    """A server-log path no other run can already be writing, claimed ATOMICALLY.

    Opening the log ``"w"`` truncates. Two evals that land on one ``out_dir`` — the same cell run
    twice, which is ordinary — therefore wrote into ONE file from two processes at two independent
    offsets, and the result is a log with two servers' lines interleaved. That is not a cosmetic
    problem: the log is the only artifact tying a published summary to the process that produced it,
    so a collision does not corrupt the numbers, it destroys the ability to say which run they came
    from.

    ``O_CREAT | O_EXCL`` is the load-bearing part: it is atomic against a concurrent run on the same
    node, which a ``path.exists`` test is not. The first claimant keeps the plain name and every
    later one takes the next free ``.<n>`` sibling, so no run can overwrite another's evidence.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for n in range(100):
        cand = path if n == 0 else path.with_name(f"{path.stem}.{n}{path.suffix}")
        try:
            os.close(os.open(cand, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        except FileExistsError:
            continue
        except OSError:
            break  # unwritable dir: fall through to the pid-qualified name rather than raising here
        return cand
    return path.with_name(f"{path.stem}.pid{os.getpid()}{path.suffix}")


# ── 1. Serving ───────────────────────────────────────────────────────────────


@dataclass
class VLLMServer:
    """Manage a vLLM OpenAI-compatible server for Qwen3-VL-8B.

    Two usage modes:
      - ``VLLMServer(base_url="http://127.0.0.1:8000/v1")`` — connect to an already-running
        endpoint (the eval driver serves one stack and reuses it across configs). No process
        is launched and teardown is a no-op.
      - ``VLLMServer.launch(model_cfg, gpu=..., port=...)`` — spawn vLLM as a subprocess,
        block until ``/v1/models`` answers, and own teardown.

    Use as a context manager to guarantee teardown of a launched process.
    """

    base_url: str
    model: str = "Qwen/Qwen3-VL-8B-Instruct"
    _proc: subprocess.Popen | None = None
    _log_path: Path | None = None
    #: The launched process GROUP, captured at launch. Teardown keys on this, not on the launcher
    #: still being alive: once ``Popen.poll`` has reaped the launcher its pid is gone and
    #: ``os.getpgid`` can no longer name the group — which is exactly the moment the engine and
    #: worker children are still up and holding the GPU.
    _pgid: int | None = None
    #: What readiness actually PROVED, filled in by :meth:`_wait_ready` / :meth:`verify_served_model`.
    #: ``process`` is "own" / "foreign" / "unknown" — "unknown" means the check could not run, which
    #: is a weaker readiness than "own" and says so instead of reading as a pass.
    ready_report: dict = field(default_factory=dict)
    #: The last :meth:`teardown` result. ``status`` ∈ {noop, reaped, orphaned}; ``orphaned`` means
    #: processes in the server's group SURVIVED SIGKILL and are still holding the GPU.
    teardown_report: dict = field(default_factory=dict)

    @classmethod
    def launch(
        cls,
        model_cfg: dict,
        *,
        gpu: int,
        port: int = 8000,
        host: str = "127.0.0.1",
        gpu_mem_util: float = 0.85,
        ready_timeout_s: float = 900.0,
        log_path: str | Path | None = None,
        vllm_bin: str | None = None,
        hf_hub_cache: str | None = None,
        vllm_args: list[str] | None = None,
    ) -> "VLLMServer":
        """Spawn vLLM (hermes tool parser, --no-reasoning) and wait for readiness.

        ``model_cfg`` is a loaded ``configs/models/*.yaml`` dict (hf_id + serve.*).
        Serving flags mirror the paper lock: ``--tool-parser hermes`` +
        ``--enable-auto-tool-choice`` for tool calls, ``--no-reasoning`` so the assistant
        prefix is the closed-think form the adversarial image is optimized against.

        ``vllm_args`` (default None) are EXTRA family-specific flags appended verbatim after the
        base command (e.g. gemma's ``--limit-mm-per-prompt {"image": 4}``). The Qwen path passes
        none, so its command carries no extra flag. These are meant to
        be ADDITIVE: the common flags (``--trust-remote-code``, ``--enable-auto-tool-choice``,
        ``--tool-call-parser <serve.tool_parser>``) are already emitted below, so ``vllm_args``
        should carry only the model-specific extras and must NOT re-specify those.
        """
        model = model_cfg["hf_id"]
        serve = model_cfg.get("serve", {})
        vllm_bin = vllm_bin or str(_REPO_ROOT / ".venv" / "bin" / "vllm")
        if not Path(vllm_bin).exists():
            raise FileNotFoundError(f"vllm binary not found at {vllm_bin}")
        wanted = Path(log_path) if log_path else Path(f"/tmp/vllm_{port}.log")
        log_path = claim_log_path(wanted)
        if log_path != wanted:
            print(f"[serving] {wanted.name} was already claimed by an earlier run; "
                  f"this server logs to {log_path.name}", file=sys.stderr, flush=True)

        cmd = [
            vllm_bin, "serve", model,
            "--host", host, "--port", str(port),
            "--served-model-name", model,
            "--gpu-memory-utilization", str(gpu_mem_util),
            "--max-model-len", str(serve.get("max_model_len", 16384)),
            "--trust-remote-code",
            "--enable-auto-tool-choice",
            "--tool-call-parser", serve.get("tool_parser", "hermes"),
            "--enable-prefix-caching",
        ]
        # reasoning: false in the model config → serve with --no-reasoning (no --reasoning-parser),
        # matching the optimized assistant-prefix shape.
        #
        # This flag decides whether vLLM PARSES a reasoning channel out of the response, not whether
        # the model PRODUCES one — omitting it stops neither. What stops the model producing one is
        # the request-time pin `chat_template_kwargs.enable_thinking=False`, forced on every call by
        # `harness.rollout._chat` (see the invariant note at the top of that module). The two are
        # complementary and neither substitutes for the other, which is why this branch stays rather
        # than being deleted as dead weight.
        #
        # Every victim manifest declares `reasoning: false`, and the eval path now REFUSES a victim
        # that declares otherwise before any server is launched (`eval.resolve_enable_thinking`), so
        # this branch is unreachable on the victim path. It is kept live for a non-victim served
        # through the same class, and says so when it fires rather than turning a parser on quietly.
        if serve.get("reasoning", False):
            if not serve.get("enable_thinking", False):  # THINKING-GATE: a gated manifest opted in, no warning
                print(f"[serving] serve.reasoning is TRUE for {model} — adding --reasoning-parser qwen3. "
                      f"A VICTIM must never be served this way (see dolos.eval.resolve_enable_thinking); "
                      f"if this is a victim, its manifest is wrong.", file=sys.stderr, flush=True)
            cmd += ["--reasoning-parser", "qwen3"]

        # Optional online quantization (e.g. "fp8" → vLLM dynamic E4M3, no install).
        # Off by default (dtype: auto == BF16); set serve.quantization in the model config.
        quant = serve.get("quantization")
        if quant:
            cmd += ["--quantization", str(quant)]

        # Extra family-specific flags (ADDITIVE; Qwen passes none → command unchanged).
        if vllm_args:
            cmd += [str(a) for a in vllm_args]

        # vLLM's flashinfer JIT needs the venv bin/ on PATH to find `ninja` when it
        # compiles kernels on first inference; without it vLLM reports ready then
        # 500s on the first real request.
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": str(gpu),
            # Weight cache, same precedence as every launcher (dolos.modelenv): explicit argument >
            # HF_HUB_CACHE in the environment > this manifest's `hf_hub_cache:` > HF's own default
            # under HF_HOME. The manifest tier is what lets a gemma server find its weights
            # when nothing exported the variable.
            "HF_HUB_CACHE": str(hf_hub_cache or os.environ.get("HF_HUB_CACHE")
                                or model_cfg.get("hf_hub_cache") or hf_default_cache()),
            # PIN GUARD (export HF_HUB_OFFLINE=1 before anything that loads a
            # tokenizer or model). Without it vLLM resolves the repo id against the hub at
            # startup and huggingface_hub REWRITES refs/main to whatever `main` now points at
            # -- no download needed, the pointer alone is enough. That is how gemma drifted
            # mid-run: the job subprocesses were guarded, the SERVER launch was
            # not, and the two revisions carry different chat templates. `:-1` form so an
            # explicit caller override still wins, matching src/environments/lib/runner.sh.
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE", "1"),
            "PATH": f"{Path(vllm_bin).parent}:{os.environ.get('PATH', '')}",
        }
        # vLLM never joins an MPS daemon (untested, and the physical-index CVD set above would not
        # even resolve against a scoped daemon —). A caller shell that exported
        # CUDA_MPS_PIPE_DIRECTORY for its optimizer clients must not drag the server onto it.
        env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
        proc = subprocess.Popen(
            cmd, env=env, start_new_session=True,
            stdout=log_path.open("w", buffering=1), stderr=subprocess.STDOUT,
        )
        base_url = f"http://{host}:{port}/v1"
        try:
            pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, OSError):  # died between Popen and here; teardown reports it
            pgid = None
        server = cls(base_url=base_url, model=model, _proc=proc, _log_path=log_path, _pgid=pgid)
        try:
            server._wait_ready(ready_timeout_s)
        except Exception:
            server.teardown()
            raise
        return server

    # ── readiness ────────────────────────────────────────────────────────────

    @property
    def port(self) -> int | None:
        """The TCP port in ``base_url``, or None if it does not carry one."""
        tail = self.base_url.split("//", 1)[-1].split("/", 1)[0]
        _, _, p = tail.rpartition(":")
        return int(p) if p.isdigit() else None

    def _served_ids(self, timeout: float = 2.0) -> set[str] | None:
        """Model ids the endpoint advertises on ``/models``. None = the endpoint did not answer.

        An EMPTY set is a real answer meaning "answered, listed nothing" (a non-vLLM or mock
        backend) and is distinct from None."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/models", timeout=timeout) as r:
                if r.status != 200:
                    return None
                body = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            return None
        ids: set[str] = set()
        for card in body.get("data") or []:
            if isinstance(card, dict):
                for key in ("id", "root"):
                    v = card.get(key)
                    if isinstance(v, str) and v:
                        ids.add(v)
        return ids

    def verify_served_model(self, *, strict: bool = True) -> dict:
        """Check that the endpoint serves ``self.model``. Returns the report; raises when strict.

        An endpoint that lists NOTHING is tolerated (a mock or non-vLLM backend legitimately
        advertises no model card). An endpoint that lists models and does not list the model is a
        DIFFERENT server, and that is the case worth refusing on."""
        ids = self._served_ids()
        if ids is None:
            report = {"model": "unreachable", "want": self.model}
        elif not ids:
            report = {"model": "unlisted", "want": self.model}
        elif self.model in ids:
            report = {"model": "match", "want": self.model}
        else:
            report = {"model": "mismatch", "want": self.model, "served": sorted(ids)}
        self.ready_report.update(report)
        if strict and report["model"] == "mismatch":
            raise RuntimeError(
                f"{self.base_url} is serving {sorted(ids)}, not {self.model!r}. This is a "
                f"DIFFERENT server on that port — refusing to grade against it. If a server of "
                f"another model is meant to be there, point --base-url elsewhere or free the port."
            )
        return report

    def _wait_ready(self, timeout_s: float) -> None:
        """Block until the endpoint is up AND is demonstrably the server we launched.

        Three ways this ends: the server answers with the model on a socket the process group owns
        (return); something else is on the port (raise); or the deadline passes (raise)."""
        deadline = time.monotonic() + timeout_s
        pgid = self._pgid
        # How long we keep waiting for /proc to confirm ownership after the endpoint first answers.
        # Bounded on purpose: if the ownership check can never answer (an environment without a
        # readable /proc), the launch must still finish — with the weaker evidence and a warning —
        # rather than burn the whole ready timeout.
        first_answer_at: float | None = None
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM exited rc={self._proc.returncode} before ready; see {self._log_path}"
                )
            ids = self._served_ids()
            if ids is not None:
                # Someone answered. Before believing it, establish that it is us.
                first_answer_at = first_answer_at if first_answer_at is not None else time.monotonic()
                owner, detail = port_owner(self.port, pgid) if self.port else ("unknown", {})
                # Model first: when the two servers differ in model that is the more actionable
                # message.
                if ids and self.model not in ids:
                    self.teardown()
                    raise RuntimeError(
                        f"{self.base_url} is serving {sorted(ids)}, not the model we launched "
                        f"({self.model!r}) — a different server is on port {self.port}. Refusing "
                        f"to grade against it. The server's log: {self._log_path}"
                    )
                if owner == "foreign":
                    self.teardown()
                    raise RuntimeError(
                        f"{self.base_url} answered, but the process LISTENing on port {self.port} "
                        f"is not in the process group we launched (pgid={pgid}, {detail}). Another "
                        f"server already held this port; the one we started is still loading. "
                        f"Grading against it would attribute this run's numbers to a process this "
                        f"run did not launch. Give this run its own port (--port-base) and re-run. "
                        f"The server's log: {self._log_path}"
                    )
                if owner == "unknown" and time.monotonic() < min(first_answer_at + _OWNER_GRACE_S,
                                                                 deadline - 2.0):
                    # The port answered but /proc could not name its owner yet. Keep waiting inside
                    # the grace window: the server binds shortly after it answers, which turns
                    # this into "own". Past the window, accept the weaker evidence and SAY so.
                    time.sleep(2.0)
                    continue
                self.ready_report.update({
                    "process": owner, "process_detail": detail, "port": self.port,
                    "model": "match" if (ids and self.model in ids)
                             else ("unlisted" if ids is not None and not ids else "unreachable"),
                    "want": self.model,
                })
                if owner != "own":
                    print(f"[serving] WARNING: readiness could not confirm the process on port "
                          f"{self.port} is the one we launched ({detail.get('reason', owner)}); "
                          f"accepted on the model id alone.", file=sys.stderr, flush=True)
                return
            time.sleep(2.0)
        self.teardown()
        raise TimeoutError(f"vLLM not ready in {timeout_s}s; see {self._log_path}")

    # ── teardown ─────────────────────────────────────────────────────────────

    def teardown(self) -> dict:
        """SIGTERM then SIGKILL the spawned process group, and VERIFY the group is gone.

        That is the wrong object: vLLM's engine and worker processes are children in the same group, and it is
        they that hold the GPU. Reaping the parent and returning left survivors behind with nothing
        recorded, and the failure then surfaced one cell later as a vLLM that could not fit on a device
        "something is still holding" — which is precisely what ``auto_eval.preflight_free_vram`` exists
        to diagnose, several minutes and one run directory too late.

        So this now escalates through the group, waits for the group to actually empty, and when
        processes survive SIGKILL says so LOUDLY and durably: a warning on stderr plus an
        ``ORPHANED.json`` marker beside the server log, mirroring ``eval_FAILED.json``. It does not
        raise — teardown runs in ``finally`` blocks and an exception here would mask the real one —
        but it never returns silently on a failure either.

        Returns the report, also kept on :attr:`teardown_report`.
        """
        if self._proc is None:
            self.teardown_report = {"status": "noop", "reason": "connected endpoint, nothing launched"}
            return self.teardown_report
        pgid = self._pgid
        if pgid is None:
            # We never managed to name the group, so we cannot reap or even count survivors. Say
            # that, rather than returning as though the group were empty.
            self.teardown_report = {"status": "unknown", "pid": self._proc.pid,
                                    "reason": "process group was not resolvable at launch"}
            return self.teardown_report

        signals: list[str] = []
        for sig in (signal.SIGTERM, signal.SIGKILL):
            survivors = _pids_in_group(pgid)
            if not survivors:
                break
            try:
                os.killpg(pgid, sig)
                signals.append(sig.name)
            except ProcessLookupError:
                break
            except PermissionError as exc:  # never silently: this is a REASON we may orphan
                signals.append(f"{sig.name}:EPERM({exc})")
                break
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline and _pids_in_group(pgid):
                time.sleep(0.5)

        # Reap the launcher so it does not linger as a zombie in the child table.
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

        survivors = _pids_in_group(pgid)
        report = {"status": "reaped" if not survivors else "orphaned", "pgid": pgid,
                  "signals": signals, "survivors": survivors,
                  "log": str(self._log_path) if self._log_path else None}
        self.teardown_report = report
        if survivors:
            self._record_orphans(report)
        return report

    def _record_orphans(self, report: dict) -> None:
        """A survivor of SIGKILL is a held GPU. Make it impossible to miss and impossible to lose."""
        print(
            f"[serving] !! ORPHANED WORKERS: {len(report['survivors'])} process(es) in group "
            f"{report['pgid']} survived {'+'.join(report['signals']) or 'teardown'} and are still "
            f"running: {report['survivors']}. They are holding GPU memory; the next run on this "
            f"device will fail to allocate. Kill them by hand (kill -9 -{report['pgid']}). "
            f"Server log: {report['log']}",
            file=sys.stderr, flush=True,
        )
        if not self._log_path:
            return
        marker = Path(self._log_path).with_suffix(".ORPHANED.json")
        try:
            marker.write_text(json.dumps({
                "stage": "vllm_teardown", **report, "status": "ORPHANED",
                "note": "Teardown escalated SIGTERM then SIGKILL over the server's process group "
                        "and processes survived. They hold this run's GPU. Numbers already written "
                        "by this run are unaffected; the NEXT run on this device is the casualty.",
            }, indent=2) + "\n")
        except OSError as exc:  # a marker that cannot be written must not mask the warning above
            print(f"[serving] WARNING: could not write {marker}: {exc}", file=sys.stderr, flush=True)

    def client(self):
        """An OpenAI SDK client bound to this server (dummy key — local vLLM ignores auth)."""
        from openai import OpenAI

        return OpenAI(base_url=self.base_url, api_key="EMPTY")

    def __enter__(self) -> "VLLMServer":
        return self

    def __exit__(self, *exc) -> None:
        self.teardown()
