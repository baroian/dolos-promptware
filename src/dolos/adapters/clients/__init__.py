"""Eval/serve client-factory dispatch.

``select_client_factory(model_cfg)`` reads ``model_cfg["serve"]["client"]`` (default ``"vllm"``)
and returns a CONSTRUCTED factory instance bound to that model config. Dispatch uses per-branch
LAZY imports so selecting ``vllm`` never imports the in-process transformers client (and its
method-local heavy deps), and vice-versa — the same invariant the ModelAdapter dispatch relies on.

Both factories expose the SAME minimal surface the eval launcher consumes:

  - ``force_concurrency`` — int|None. vLLM continuous-batches, so it keeps the config/CLI
    concurrency (None); the sequential in-proc client is batch-1 (1). The launcher honours this.
  - ``bind(**ctx)`` — stash eval-time context the factory needs (patch_path, enable_thinking, …).
    vLLM ignores it (no-op); in-proc stores it. Keeps the launcher's vLLM path untouched.
  - ``connect(base_url) -> server`` — attach to an already-serving endpoint (vLLM only).
  - ``launch(*, gpu, port, vllm_bin=None) -> server`` — bring a replica up on ``gpu``.

where ``server`` has ``.client`` (an OpenAI-compatible client) and ``.teardown`` — the exact
surface ``src/evaluation/evaluate.py`` already used for ``VLLMServer``, so the launcher change is minimal.

The default ``vllm`` path serves Qwen through ``VLLMServer`` unchanged.
"""
from __future__ import annotations

__all__ = ["select_client_factory", "get_client_factory"]


def get_client_factory(client: str | None):
    """Return the client-factory CLASS for ``client`` (default ``vllm`` when None/empty).

    The import for the selected kind happens INSIDE its branch (lazy), so choosing ``vllm`` does
    not import the in-process transformers client and choosing ``inproc`` does not import the
    vLLM-serving wrapper. Unknown kinds raise a clear ``ValueError``.
    """
    kind = (client or "vllm").strip().lower()
    if kind == "vllm":
        from .vllm import VLLMClientFactory
        return VLLMClientFactory
    raise ValueError(
        f"unknown serve.client {client!r}; known clients: vllm"
    )


def select_client_factory(model_cfg: dict):
    """Construct the client factory for a loaded model config (``configs/models/*.yaml`` dict).

    Reads ``serve.client`` (default ``vllm``) and returns an INSTANCE bound to ``model_cfg``.
    """
    serve = (model_cfg or {}).get("serve", {}) or {}
    return get_client_factory(serve.get("client"))(model_cfg)
