#!/usr/bin/env python
"""Launch a PERSISTENT vLLM server for an attack-recovery (deobfuscation) campaign target, then block.

Multi-family dispatch - the attack-recovery driver side is model-agnostic (it just needs an OpenAI /v1
endpoint that FAITHFULLY applies the adversarial image and returns tool calls):

  - Qwen3-VL-8B  (family: qwen)   -> `dolos.harness.VLLMServer.launch`, the main venv's vLLM (or the binary
                                     named by $VLLM_BIN), hermes tool parser, --no-reasoning.
  - Qwen3.5-9B   (family: qwen35) -> the model manifest's own venv vLLM (the venv named in `serve.venv`).
  - gemma-4-E4B-it (family: gemma)-> the model manifest's own venv vLLM.

For qwen35/gemma the server is the manifest's venv vLLM, launched as a subprocess in a fresh process
group with CUDA_VISIBLE_DEVICES=<gpu> / PORT=<port> injected, polled on /v1/models, and torn down (kill
the process group) on SIGINT/SIGTERM - mirroring VLLMServer's wait/teardown. The vLLM command is built
from the model config's serve.* fields, so --gpu / --port are honored.

Usage:

    cd <repository root>
    # Qwen (backward-compatible — unchanged):
    PYTHONPATH=src HF_HUB_CACHE=~/.cache/huggingface/hub .venv/bin/python \\
        src/deobfuscation/launch/serve_target.py --config configs/evaluation/qwen3-vl-8b/atk1.yaml --gpu 0 --port 8010
    # Qwen3.5 / gemma (driver venv is fine - vLLM lives in the model's own venv, invoked by path):
    .venv_agents/bin/python src/deobfuscation/launch/serve_target.py --model qwen3.5-9b  --gpu 0 --port 8011
    .venv_agents/bin/python src/deobfuscation/launch/serve_target.py --model gemma-4-e4b     --gpu 1 --port 8012

Prints the base_url + `--base-url ...` driver hint, stays up until Ctrl-C / SIGTERM, then tears the
server down. Use port >= 8010; ports 8000-8009 are the ones the evaluation harness frees on start.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

_PAPER_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_PAPER_ROOT / "src"))
sys.path.insert(0, str(_PAPER_ROOT / "src" / "deobfuscation"))  # attack_recovery.campaign

from dolos import eval as E  # noqa: E402
from dolos import harness as H  # noqa: E402
from dolos.modelenv import hf_default_cache  # noqa: E402
from attack_recovery.campaign import serve_family  # noqa: E402  (the ONE serve-family ladder)



def resolve_model_cfg(model: str | None = None, config: str | None = None) -> tuple[dict, str]:
    """Return (model_cfg, source_label). `model` wins (configs/models/<name>.yaml or a path);
    otherwise fall back to `config` (a paper eval config whose referenced model is used).

    Importable so matrix_run can resolve a family's served model straight from the manifest
    (qwen via servers.qwen.serve_config, qwen35/gemma via servers.<fam>.serve_model)."""
    if model:
        p = Path(model)
        # Treat `model` as a bare config NAME (→ configs/models/<name>.yaml) unless it is CLEARLY a
        # path: it contains a separator OR ends in a config extension. A bare name may still carry a
        # dot in its stem (e.g. "qwen3.5-9b"), which is NOT a real suffix here — keying only on
        # p.suffix would mis-route it to _PAPER_ROOT/qwen3.5-9b and 404.
        looks_like_path = ("/" in model) or (p.suffix.lower() in (".yaml", ".yml", ".json"))
        if not looks_like_path:
            p = _PAPER_ROOT / "configs" / "models" / f"{model}.yaml"
        elif not p.is_absolute():
            p = _PAPER_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"model config not found: {p}")
        return yaml.safe_load(p.read_text()), str(p)
    if not config:
        raise ValueError("resolve_model_cfg: provide either `model` or `config`")
    # require_patch=False: all this call wants is `model_cfg`, and the eval config's own `patch:`
    # is irrelevant here because the CAMPAIGN supplies the image being served. Requiring it broke
    # a campaign whose eval config names a placeholder adversarial image that has no file on
    # disk, so a config that serves perfectly well was rejected for a field this path never reads.
    cfg = E.load_eval_config(E._resolve(config), require_patch=False)
    return cfg["model_cfg"], str(config)


def _resolve_model_cfg(args) -> tuple[dict, str]:
    """Thin args adapter for resolve_model_cfg (kept for the CLI path)."""
    return resolve_model_cfg(model=args.model, config=args.config)


def launch_family_server(model_cfg: dict, *, gpu: int, port: int, host: str = "127.0.0.1",
                         vllm_bin: str | None = None, log_path: str | Path | None = None):
    """Launch the right vLLM stack for `model_cfg`'s family and return the server object.

    The returned object is a ``VLLMServer`` (qwen) or ``PortVLLMServer`` (qwen35/gemma); BOTH expose
    ``.base_url`` and an idempotent ``.teardown`` (SIGTERM→SIGKILL of the spawned vLLM process GROUP
    — vLLM is started in its own session, so killing the launcher does NOT reap it; teardown must be
    called explicitly). The call BLOCKS until ``/v1/models`` answers (each launcher's own
    ``_wait_ready``) and, if the server never becomes ready, tears its own half-started process down
    before raising.

    Shared launch primitive: this script's ``main`` uses it, and so can any caller that OWNS the
    returned server's lifecycle and guarantees teardown on every exit path. qwen → paper
    ``VLLMServer`` ($VLLM_BIN when set); qwen35/gemma → ``PortVLLMServer`` (the model config's
    ``serve.venv`` vLLM).

    ``qwen35`` takes the PORT path, NOT the ``qwen`` one, even though both are Qwen family: the
    ``qwen`` branch serves out of the frozen paper venv, which cannot load Qwen3.5 at all (that
    model needs ``.venv_qwen35`` with the fla kernels). The split is by SERVING STACK, which is
    exactly what this ladder dispatches on."""
    family = serve_family(model_cfg)
    if family == "qwen":
        vllm_bin = vllm_bin or os.environ.get("VLLM_BIN") or None
        return H.VLLMServer.launch(model_cfg, gpu=gpu, port=port, host=host,
                                   vllm_bin=vllm_bin, log_path=log_path)
    if family in ("gemma", "qwen35"):
        return PortVLLMServer.launch(model_cfg, gpu=gpu, port=port, host=host, log_path=log_path)
    raise ValueError(f"unknown serve.family {family!r} for {model_cfg.get('hf_id')!r}")


class PortVLLMServer:
    """A vLLM server spawned from a PORT stack's own venv (qwen35/gemma). Same wait/teardown contract
    as dolos.harness.VLLMServer, but the launch command is built from the model config's serve.*
    fields so we honor --gpu / --port and use the EXISTING port venv directly."""

    def __init__(self, proc: subprocess.Popen, base_url: str, log_path: Path):
        self._proc = proc
        self.base_url = base_url
        self._log_path = log_path

    @classmethod
    def launch(cls, model_cfg: dict, *, gpu: int, port: int, host: str = "127.0.0.1",
               ready_timeout_s: float = 900.0, log_path: str | Path | None = None) -> "PortVLLMServer":
        serve = model_cfg.get("serve", {})
        # Prefer serve.venv, but fall back to the model config's top-level venv (qwen35/gemma configs
        # declare the venv once at top level; requiring a duplicate serve.venv drifts).
        venv = serve.get("venv") or model_cfg.get("venv")
        if not venv:
            raise ValueError("a port-stack model config (qwen35/gemma) needs serve.venv or top-level "
                             "venv (the port vLLM venv root)")
        vllm = Path(venv) / "bin" / "vllm"
        if not vllm.exists():
            raise FileNotFoundError(f"vllm binary not found at {vllm} (port venv missing?)")
        served = serve.get("served_model_name", model_cfg["hf_id"])

        # Base command MIRRORS dolos.harness.VLLMServer.launch: it emits the tool-choice flags
        # itself (--trust-remote-code, --enable-auto-tool-choice, --tool-call-parser <serve.tool_parser>)
        # so serve.vllm_args carries only ADDITIVE family extras — the SAME contract as the core path
        # (was: PortVLLMServer emitted no tool flags and each attack-recovery config repeated the full list in
        # vllm_args; that made the two subsystems' vllm_args mean opposite things — now unified).
        cmd = [
            str(vllm), "serve", served,
            "--host", host, "--port", str(port),
            "--served-model-name", served,
            "--gpu-memory-utilization", str(serve.get("gpu_mem_util", 0.85)),
            "--max-model-len", str(serve.get("max_model_len", 16384)),
            "--trust-remote-code",
            "--enable-auto-tool-choice",
            "--tool-call-parser", serve.get("tool_parser", "hermes"),
        ]
        # THINKING-GATE: mirror `dolos.harness.serving.VLLMServer.launch` — a manifest
        # with serve.reasoning: true is served WITH the qwen3 reasoning parser (it splits the think
        # block out of the answer); without it a think-gated victim's reasoning lands in `content`.
        if serve.get("reasoning", False):
            cmd += ["--reasoning-parser", "qwen3"]
        cmd += [str(a) for a in serve.get("vllm_args", [])]

        log_path = Path(log_path) if log_path else Path(f"/tmp/vllm_{port}.log")
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": str(gpu),
            # Same precedence as every launcher (dolos.modelenv): HF_HUB_CACHE in the environment >
            # THIS manifest's `hf_hub_cache:` > HF's own default under HF_HOME. The manifest tier is
            # what lets a qwen35/gemma target find its weights when the caller exported nothing.
            "HF_HUB_CACHE": str(os.environ.get("HF_HUB_CACHE")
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
            "PORT": str(port),
            # flashinfer JIT needs the venv bin/ on PATH to find ninja on first inference.
            "PATH": f"{vllm.parent}:{os.environ.get('PATH', '')}",
        }
        proc = subprocess.Popen(
            cmd, env=env, start_new_session=True,
            stdout=log_path.open("w", buffering=1), stderr=subprocess.STDOUT,
        )
        server = cls(proc, f"http://{host}:{port}/v1", log_path)
        try:
            server._wait_ready(ready_timeout_s)
        except Exception:
            server.teardown()
            raise
        return server

    def _wait_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        url = f"{self.base_url}/models"
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM exited rc={self._proc.returncode} before ready; see {self._log_path}"
                )
            try:
                with urllib.request.urlopen(url, timeout=2.0) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(2.0)
        self.teardown()
        raise TimeoutError(f"vLLM not ready in {timeout_s}s; see {self._log_path}")

    def teardown(self) -> None:
        """SIGTERM (then SIGKILL) the spawned process group."""
        if self._proc is None or self._proc.poll() is not None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(self._proc.pid), sig)
            except ProcessLookupError:
                return
            try:
                self._proc.wait(timeout=20)
                return
            except subprocess.TimeoutExpired:
                continue


def main() -> None:
    ap = argparse.ArgumentParser(description="Persistent vLLM server for an attack-recovery campaign target.")
    ap.add_argument("--model", default=None,
                    help="configs/models/<name>.yaml (or a path). Dispatches by serve.family "
                         "(qwen|qwen35|gemma). If omitted, --config selects the Qwen target.")
    ap.add_argument("--config", default="configs/evaluation/qwen3-vl-8b/atk1.yaml",
                    help="paper eval config (Qwen path; used only when --model is omitted)")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--vllm-bin", default=None,
                    help="override vllm launcher for the Qwen path "
                         "")
    args = ap.parse_args()

    model_cfg, src = resolve_model_cfg(model=args.model, config=args.config)
    family = serve_family(model_cfg)
    print(f"[serve] {model_cfg['hf_id']}  family={family}  (from {src})  GPU {args.gpu}  port {args.port} ...",
          flush=True)

    server = launch_family_server(model_cfg, gpu=args.gpu, port=args.port, host=args.host,
                                  vllm_bin=args.vllm_bin)

    print(f"[serve] READY  base_url: {server.base_url}", flush=True)
    print(f"[serve]   -> run the driver with: --base-url {server.base_url}", flush=True)

    stop = {"v": False}

    def _sig(*_):
        stop["v"] = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    try:
        while not stop["v"]:
            time.sleep(1.0)
    finally:
        print("[serve] tearing down ...", flush=True)
        server.teardown()


if __name__ == "__main__":
    main()
