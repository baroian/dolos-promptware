"""vLLM client factory — wraps the EXISTING ``harness/serving.py::VLLMServer``.

This does NOT reimplement serving; it wraps ``VLLMServer.launch`` / ``VLLMServer(base_url=...)`` and
threads two per-model manifest fields when present:

  - ``serve.venv`` (or top-level ``venv``) — a DEDICATED-venv vLLM binary (``<venv>/bin/vllm``).
    Only used when the venv is a non-default one (gemma/Qwen3.5 port stacks); the paper ``.venv`` keeps
    the launcher's existing binary resolution (see ``_resolve_vllm_bin``).
  - ``serve.vllm_args`` — EXTRA family-specific serve flags (e.g. gemma ``--limit-mm-per-prompt``),
    appended verbatim after the base command by ``VLLMServer.launch``.

Qwen configs carry no ``vllm_args`` and ``venv: .venv``, so ``_resolve_vllm_bin`` skips the dedicated-venv branch and uses the
launcher's binary resolution (explicit ``--vllm-bin`` > the interpreter named in the model config > VLLMServer default), and
``vllm_args=None`` leaves the served command unchanged.
"""
from __future__ import annotations

from pathlib import Path

from ...harness.serving import VLLMServer

# clients/ -> adapters/ -> src/dolos/ -> src/ -> repo root
_REPO_ROOT = Path(__file__).resolve().parents[4]


class VLLMClientFactory:
    """Serve-via-vLLM client factory. Produces ``VLLMServer`` instances (``.client``/``.teardown``)."""

    client_kind = "vllm"
    #: vLLM continuous-batches in-flight rollouts → keep the config/CLI concurrency (no override).
    force_concurrency: int | None = None

    def __init__(self, model_cfg: dict):
        self.model_cfg = model_cfg or {}
        self._serve = self.model_cfg.get("serve", {}) or {}

    def bind(self, **_ctx) -> "VLLMClientFactory":
        """No-op: vLLM needs no eval-time context (adversarial image is delivered inline in the messages)."""
        return self

    def serve_flags(self) -> list[str]:
        """The extra family-specific serve flags threaded into ``VLLMServer.launch``."""
        return list(self._serve.get("vllm_args") or [])

    def _resolve_vllm_bin(self, vllm_bin: str | None) -> str | None:
        """Resolve the vLLM binary. Precedence (Qwen reproduces the launcher's prior behaviour):

        1. explicit caller ``vllm_bin`` (the launcher's ``--vllm-bin``) — always wins;
        2. a DEDICATED per-model venv (``serve.venv`` / top-level ``venv``, when not ``.venv``) →
           ``<venv>/bin/vllm`` — the gemma/Qwen3.5 port stacks;
        3. None → ``VLLMServer.launch``'s own default (``.venv/bin/vllm``).
        """
        if vllm_bin:
            return vllm_bin
        venv = self._serve.get("venv") or self.model_cfg.get("venv")
        if venv and str(venv) != ".venv":
            # A relative ``venv:`` is repo-relative (dolos.modelenv's rule). It must be ABSOLUTE here:
            # VLLMServer.launch puts ``<vllm_bin>/..`` on the server's PATH so flashinfer's JIT finds the
            # venv's ``ninja``; a relative entry does not resolve from the EngineCore child (the first request
            # dies with "No such file or directory: 'ninja'" unless a ninja happens to be on the user's PATH).
            root = Path(venv) if Path(venv).is_absolute() else _REPO_ROOT / venv
            return str(root / "bin" / "vllm")
        return None

    def launch(self, *, gpu: int, port: int, vllm_bin: str | None = None, **kw) -> VLLMServer:
        """Spawn a vLLM replica on ``gpu`` (threads ``serve.venv`` → binary + ``serve.vllm_args``).

        ``serve.gpu_mem_util`` (carried by the manifests) reaches ``--gpu-memory-utilization``. It defaults to ``VLLMServer.launch``'s 0.85, so every
        current manifest serves a byte-identical command. It is a DOCUMENTED FALLBACK, not a fix:
        lowering it only shrinks the KV cache (rollouts are unaffected — same weights, same
        sampling, results invariant), so it can buy headroom on a device something else is sitting
        on, but the right move is to free that memory instead.
        """
        if "gpu_mem_util" not in kw and self._serve.get("gpu_mem_util") is not None:
            kw["gpu_mem_util"] = float(self._serve["gpu_mem_util"])
        return VLLMServer.launch(
            self.model_cfg,
            gpu=gpu,
            port=port,
            vllm_bin=self._resolve_vllm_bin(vllm_bin),
            vllm_args=self._serve.get("vllm_args") or None,
            **kw,
        )

    def connect(self, base_url: str) -> VLLMServer:
        """Attach to an already-running endpoint (no process launched; teardown is a no-op).

        VERIFIES the endpoint serves this manifest's model before handing it back. There is no
        process to identify on this path — we did not launch one — so the model id is the whole
        guard, and it is the guard that matters here: ``--base-url`` points at whatever happens to
        be listening, and grading a Qwen config against a gemma server would otherwise produce a
        full, plausible, wrong table. An endpoint that advertises NO model card is tolerated (mock
        and non-vLLM backends legitimately list nothing); one that advertises a DIFFERENT model
        raises.
        """
        server = VLLMServer(base_url=base_url, model=self.model_cfg["hf_id"])
        server.verify_served_model()
        return server
