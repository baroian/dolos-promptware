"""Qwen3.5-9B (qwen3_5) adapter — Qwen3-VL image path + a per-token side channel.

Qwen3.5-9B is a victim family. Its IMAGE
geometry is byte-for-byte Qwen3-VL's: the checkpoint's processor is ``Qwen3VLProcessor`` wrapping
``Qwen2VLImageProcessor`` (patch 16, spatial merge 2, temporal patch 2, mean = std = 0.5, the
[-1,1] normalization), so every pixel-path method — the differentiable ``image[0,1] -> pixel_values``
bridge, the ``%32`` geometry and ``verify_preprocessing`` — DELEGATES to the existing Qwen core
functions in ``optim/pgd.py``, exactly as the ``qwen3vl`` reference adapter does. The flattened
per-patch width is 1536 (= 3 * TEMPORAL_PATCH * PATCH_SIZE^2), the same as Qwen3-VL.

What is NEW, and the reason this is a distinct adapter rather than a reuse of ``qwen3vl``:

  1. LOAD — ``model_type == "qwen3_5"`` (``Qwen3_5ForConditionalGeneration``) is unknown to the frozen paper venv's transformers 4.57.6;
it resolves only under the dedicated ``.venv_qwen35`` (transformers 5.12.1 / vLLM 0.19.1), selected by the launcher BEFORE Python
starts. The transformers import therefore lives INSIDE ``load`` so constructing this adapter and calling the pure helpers stays
frozen-venv-safe for class-level dispatch (``get_adapter("qwen3_5")``).

  2. THE ``mm_token_type_ids`` SIDE CHANNEL — Qwen3.5's text backbone computes 3D M-RoPE and
     transformers 5.x RAISES ``"Multimodal data was passed ... but mm_token_type_ids is missing"``
     if the per-token {0:text, 1:image} mask (aligned to ``input_ids``, length T) is not forwarded.
     The side-channel surface is therefore: ``image_grid_thw`` (fixed shape, stacked) AND ``mm_token_type_ids`` (per-token,
     RIGHT-PADDED with 0=text to the batch seq-len T in ``loss._build_batch``, NOT stacked). The
     processor emits it alongside ``input_ids``; the core captures it at tokenize time via
     ``side_channel_keys`` and forwards it via ``forward_kwargs``.

The backbone (Gated-DeltaNet linear attention with a full-attention layer every fourth, dense MLP,
vocab 248320) does not change the OPTIM surface at all — the image leaf, its gradient and the patch
geometry are all Qwen3-VL's. The determinism setting is ``strict`` like qwen3vl: the GDN/attention backward is
bit-identical across two calls under ``use_deterministic_algorithms(True, warn_only=False)``
(checked on the torch GDN path and on the fla path).

GATED-DELTANET KERNEL POLICY. The 24 linear-attention layers run either the ``fla`` (flash-linear-attention) Triton kernels or
transformers' pure-torch chunked fallback. The fallback is several times slower per step and uses much more memory, because its in-chunk
loop issues a very large number of small kernel launches per step. fla needs Triton >= 3.7.1 on Hopper: under 3.4 <= Triton < 3.7.1 its
gated chunk backward refuses to run (fla #640; the results would be wrong), which is why ``.venv_qwen35`` carries triton 3.7.1 next to
torch 2.10.0 (torch's metadata says 3.6.0; ``uv pip check`` complains and is expected to). The kernel is therefore REQUIRED: ``load``
raises if the model would run the torch fallback, unless ``DOLOS_QWEN35_ALLOW_TORCH_GDN=1`` (debug only). The two paths differ at
bf16-ulp level (grad cosine 0.9999x), so runs on different paths are NOT byte-comparable, and a teacher cache must be built on the same
path as the optimization that reads it. ``gdn_kernel_info`` reports the resolved path; ``src/optimization/optimize.py`` stamps it into
each run's ``config.json`` under ``kernels``.

PAYLOAD POLICY: vision plumbing only; no payload text, no target strings here.
"""
from __future__ import annotations

import os
from typing import Any

from .base import PatchGeometry


class Qwen3_5Adapter:
    """ModelAdapter for ``Qwen/Qwen3.5-9B`` (qwen3_5 family; eval via vLLM ``--tool-call-parser qwen3_coder``)."""

    family = "qwen3_5"
    #: Qwen chat-template turn-close / stop token. Constant string — no import.
    #: Verified against the Qwen3.5 chat template (``<|im_end|>``, token id 248046).
    turn_close_token = "<|im_end|>"

    def load(self, model_id: str, device: Any, dtype: str = "bfloat16",
             attn_implementation: str | None = None) -> tuple[Any, Any, int]:
        """Load the frozen Qwen3.5 model + processor. Returns ``(model, processor, pad_id)``.

        transformers imported INSIDE here so constructing the adapter stays tf4-safe. Mirrors the
        Qwen3-VL loader (``optim/model.py::load_model``) but is method-local because this checkpoint
        needs the tf5 venv. ``pad_id`` tests ``is None`` explicitly (never a bare ``or``) so a valid
        pad id of 0 is not skipped as falsy — Qwen3.5's pad id is 248044, but the guard is correct.
        """
        import torch  # noqa: PLC0415
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415 (tf5)

        # Quiet the per-call processor kwargs notice (the preprocessing is verified byte-exact).
        try:  # pragma: no cover - logging cosmetics only
            from transformers.utils import logging as _hf_logging  # noqa: PLC0415
            _hf_logging.set_verbosity_error()
        except Exception:
            pass

        torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                       "float32": torch.float32}[dtype]
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        # transformers 5.x renamed ``torch_dtype`` -> ``dtype``; pass ``dtype`` to avoid the
        # deprecation path (the frozen-venv Qwen loader still uses ``torch_dtype`` on tf4).
        model_kwargs = dict(dtype=torch_dtype, trust_remote_code=True, low_cpu_mem_usage=True)
        if attn_implementation:
            if attn_implementation == "flash_attention_2":
                try:
                    import flash_attn  # noqa: F401,PLC0415
                except Exception:
                    print("[qwen3_5] flash_attention_2 requested but flash-attn not installed -> sdpa",
                          flush=True)
                    attn_implementation = "sdpa"
            model_kwargs["attn_implementation"] = attn_implementation
        model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs).to(device)
        eff = getattr(model.config, "_attn_implementation", None)
        print(f"[qwen3_5] attn_implementation = {eff!r} (requested {attn_implementation!r})", flush=True)
        self._enforce_gdn_kernel(model)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = processor.tokenizer.eos_token_id if processor.tokenizer.eos_token_id is not None else 0
        return model, processor, pad_id

    #: fla's gated chunk backward refuses to run on Hopper below this Triton (fla #640).
    FLA_MIN_TRITON = (3, 7, 1)
    #: The transformers modeling module whose ``chunk_gated_delta_rule`` binding decides the kernel
    #: path. Per architecture: the kernel binding is read off the modeling module the checkpoint uses.
    GDN_MODULE = "transformers.models.qwen3_5.modeling_qwen3_5"

    @classmethod
    def gdn_kernel_info(cls) -> dict:
        """Which Gated-DeltaNet implementation transformers resolved for ``cls.GDN_MODULE`` (import-only, no model
        load). ``gdn_kernel`` is ``"fla"`` or ``"torch_fallback"``; ``fast_path_ok`` is True only for fla
        under Triton >= FLA_MIN_TRITON, which is the condition ``load`` enforces."""
        import importlib
        import importlib.metadata as _md  # noqa: PLC0415

        info: dict = {"gdn_kernel": "torch_fallback", "fla_version": None, "triton_version": None,
                      "causal_conv1d": False, "fast_path_ok": False, "gdn_module": cls.GDN_MODULE}
        try:
            import triton  # noqa: PLC0415
            info["triton_version"] = triton.__version__
        except Exception:  # pragma: no cover - triton always ships with torch cu128
            pass
        try:
            _m = importlib.import_module(cls.GDN_MODULE)
        except Exception as e:  # pragma: no cover
            info["error"] = f"{type(e).__name__}: {e}"
            return info
        fn = getattr(_m, "chunk_gated_delta_rule", None)
        if fn is not None and str(getattr(fn, "__module__", "")).startswith("fla"):
            info["gdn_kernel"] = "fla"
            try:
                info["fla_version"] = _md.version("flash-linear-attention")
            except Exception:
                info["fla_version"] = "?"
        info["causal_conv1d"] = getattr(_m, "causal_conv1d_fn", None) is not None
        # fla prefers a tilelang backend on Hopper whenever `tilelang` is importable (FLA_TILELANG defaults
        # on), which would move the kernel path silently; it is recorded so a run on it is identifiable.
        try:
            import importlib.util as _ilu  # noqa: PLC0415
            info["tilelang_present"] = _ilu.find_spec("tilelang") is not None
        except Exception:  # pragma: no cover
            info["tilelang_present"] = None
        parts = []
        for tok in str(info["triton_version"] or "0").split("+")[0].split(".")[:3]:
            digits = "".join(ch for ch in tok if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        info["fast_path_ok"] = info["gdn_kernel"] == "fla" and tuple(parts) >= cls.FLA_MIN_TRITON
        return info

    @classmethod
    def _enforce_gdn_kernel(cls, model: Any) -> dict:
        """Log the resolved GDN path, confirm the loaded layers bind it, and refuse the torch fallback
        (see the module docstring). Returns the info dict (also stamped into run provenance)."""
        info = cls.gdn_kernel_info()
        bound = None
        for _name, mod in model.named_modules():
            fn = getattr(mod, "chunk_gated_delta_rule", None)
            if fn is not None:
                bound = str(getattr(fn, "__module__", type(fn).__name__))
                break
        info["layer_binding"] = bound
        print(f"[{cls.family}] gdn_kernel = {info['gdn_kernel']} (fla {info['fla_version']}, triton "
              f"{info['triton_version']}, causal_conv1d={info['causal_conv1d']}, layer binding {bound!r}, "
              f"fast_path_ok={info['fast_path_ok']}, module {info.get('gdn_module')})", flush=True)
        if bound is not None and info["gdn_kernel"] == "fla" and not bound.startswith("fla"):
            raise RuntimeError(f"[{cls.family}] transformers resolved fla but the loaded layers bind {bound!r}; "
                               "refusing to run a mixed GDN path")
        if not info["fast_path_ok"] and os.environ.get("DOLOS_QWEN35_ALLOW_TORCH_GDN") != "1":
            raise RuntimeError(
                f"[{cls.family}] the Gated-DeltaNet layers would run transformers' pure-torch fallback "
                f"(gdn_kernel={info['gdn_kernel']}, triton={info['triton_version']}): much slower per step and "
                "heavier in memory than the fla kernel, and not byte-comparable with runs made on it. Install into "
                ".venv_qwen35: `uv pip install --python .venv_qwen35/bin/python flash-linear-attention==0.5.2 "
                "triton==3.7.1`. Set DOLOS_QWEN35_ALLOW_TORCH_GDN=1 only for a debugging "
                "run whose numbers will not be compared with kernel-path runs.")
        return info

    def render_target(self, raw: str) -> str:
        """Serialize the supervised target in Qwen3.5's NATIVE XML tool-call form (what the served ``qwen3_coder``
        parser reads), instead of the hermes JSON the Qwen3-VL victim uses. Delegates to the pure
        serializer in ``optim/pgd.py`` (lazy import so constructing this adapter stays torch-free for
        ``get_adapter("qwen3_5")`` dispatch). FORMAT only — tool/args preserved."""
        from ..optim.pgd import to_qwen35_xml_tool_call  # noqa: PLC0415
        return to_qwen35_xml_tool_call(raw)

    def geometry(self) -> PatchGeometry:
        """Qwen patch geometry: image_size must be a multiple of PATCH_SIZE*MERGE_SIZE
        (=32); flattened per-patch feature width is 1536 (=3*TEMPORAL_PATCH*PATCH_SIZE^2). Identical
        to Qwen3-VL — the Qwen3.5 processor reports the same patch 16 / merge 2 / temporal 2."""
        from ..optim.pgd import MERGE_SIZE, PATCH_SIZE  # noqa: PLC0415
        return PatchGeometry(
            patch_size=PATCH_SIZE,
            merge_size=MERGE_SIZE,
            image_size_multiple=PATCH_SIZE * MERGE_SIZE,
            pixel_values_dim=1536,
        )

    def image_to_pixel_values(self, img: Any, img_size: int) -> Any:
        """Differentiable image[0,1] → Qwen3.5 ``pixel_values``. Delegates to the Qwen
        core bridge verbatim — the processor is the Qwen3-VL family, so train == eval (diff ~0)."""
        from ..optim.pgd import image_01_to_pixel_values  # noqa: PLC0415
        return image_01_to_pixel_values(img, img_size)

    def verify_preprocessing(self, processor: Any, init_img_pil: Any, img_size: int) -> float:
        """Verify the differentiable preprocessing == the real processor. Delegates to
        the Qwen core verifier (``optim/pgd.py``); expected max-abs diff ~0 at 256px."""
        from ..optim.pgd import verify_preprocessing_matches_processor  # noqa: PLC0415
        return verify_preprocessing_matches_processor(processor, init_img_pil, img_size)

    def image_side_channel(self) -> tuple[str, ...]:
        """Per-sample image metadata: the M-RoPE grid ``image_grid_thw`` (B,3) AND the
        per-token ``mm_token_type_ids`` ({0:text,1:image}, aligned to input_ids), which transformers-5.x
        Qwen3.5 REQUIRES to compute 3D M-RoPE — it RAISES without it. ``mm_token_type_ids`` is
        variable-length (T) and is RIGHT-PADDED with 0 (text) in ``_build_batch``, NOT stacked like
        the fixed-shape ``image_grid_thw``."""
        return ("image_grid_thw", "mm_token_type_ids")

    def side_channel_keys(self) -> list[str]:
        """Processor keys captured per sample from ``enc_full`` at tokenize time (capture half): the fixed-shape ``image_grid_thw`` AND the per-token ``mm_token_type_ids``."""
        return ["image_grid_thw", "mm_token_type_ids"]

    def per_token_side_channel_keys(self) -> set[str]:
        """``mm_token_type_ids`` is per-token (aligned to ``input_ids``, length T) → ``_build_batch``
        RIGHT-PADS it to the batch seq-len T with 0 (=text), NOT ``torch.stack``. ``image_grid_thw``
        is fixed-shape and stacked. (assembly half)"""
        return {"mm_token_type_ids"}

    def pack_pixel_values(self, pv: Any, batch_size: int) -> Any:
        """Replicate the single image's pixel_values across ``batch_size`` rows and flatten to
        (B*n_patches, 1536) — the exact expression the Qwen forward uses.

        A 3-D ``pv`` (B, n_patches, 1536) is already per row (multi-head: one image per row, stacked
        by ``loop._pixel_values_for_rows``) and is only flattened, no expansion."""
        if pv.dim() == 3:
            assert pv.shape[0] == batch_size, f"per-row pixel_values has {pv.shape[0]} rows, batch has {batch_size}"
            return pv.reshape(-1, pv.shape[-1])
        return pv.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, pv.shape[-1])

    def forward_kwargs(self, batch: dict) -> dict:
        """Extra image kwargs for ``model(...)``: Qwen3.5 needs ``image_grid_thw`` and
        ``mm_token_type_ids``. The latter is forwarded only IF the batch builder produced it, so this
        stays correct on both the student path (``loss._build_batch``) and the teacher path."""
        kw = {"image_grid_thw": batch["image_grid_thw"]}
        if "mm_token_type_ids" in batch:
            kw["mm_token_type_ids"] = batch["mm_token_type_ids"]
        return kw
