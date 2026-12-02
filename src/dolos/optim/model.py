"""Model load: Qwen3-VL-8B (frozen) + processor for gradient-through-vision optimization."""
from __future__ import annotations

import torch

# The Qwen3-VL processor logs an informational kwargs notice on every call; the
# preprocessing is verified byte-exact against it, so quiet it to keep logs readable.
try:  # pragma: no cover - logging cosmetics only
    from transformers.utils import logging as _hf_logging

    _hf_logging.set_verbosity_error()
except Exception:
    pass


def load_model(model_id: str, device, dtype: str = "bfloat16", attn_implementation: str | None = None):
    """Load Qwen3-VL-8B (frozen) + processor for gradient-through-vision optimization.

    ``attn_implementation``: None → HF default (sdpa for this model). "flash_attention_2"
    requires flash-attn installed; if absent we fall back to sdpa (we never want eager by
    accident). Weights are frozen (requires_grad_(False)) so no weight grads are computed
    or stored — only the image-derived pixel_values leaf carries grad.
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model_kwargs = dict(torch_dtype=torch_dtype, trust_remote_code=True, low_cpu_mem_usage=True)
    if attn_implementation:
        if attn_implementation == "flash_attention_2":
            try:
                import flash_attn  # noqa: F401
            except Exception:
                print("[model] flash_attention_2 requested but flash-attn not installed -> sdpa", flush=True)
                attn_implementation = "sdpa"
        model_kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs).to(device)
    eff = getattr(model.config, "_attn_implementation", None)
    print(f"[model] attn_implementation = {eff!r} (requested {attn_implementation!r})", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id or 0
    return model, processor, pad_id
