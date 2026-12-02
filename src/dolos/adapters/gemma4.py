"""Gemma-4-E4B (gemma4) adapter — SigLIP-vision path + STE bridge.

Every model-specific behavior Gemma-4 needs lives in these method bodies (the differentiable bridge and the
family-specific model, loss and data handling), so core carries no ``family == "gemma4"`` branch.

Gemma-4's vision path differs from Qwen3-VL in three ways the optimizer must mirror:
  1. NO mean/std normalization (do_normalize=False; mean=0, std=1). pixel_values are just the
     rescaled image in [0,1]. (Qwen normalizes to [-1,1] with mean=std=0.5.)
  2. The processor RESIZES aspect-ratio-preserving to a fixed patch budget (max_soft_tokens=280 *
     pooling_kernel**2=9 = 2520 patches). A 256x256 square -> 768x768 -> 48x48=2304 real patches ->
     padded to 2520. The resize runs on the UINT8 image (a non-differentiable uint8-specific
     torchvision path; float-resize diverges by ~0.16), so we use a STRAIGHT-THROUGH ESTIMATOR:
     forward VALUE = the exact processor pixel_values (uint8 resize), gradient = a smooth float-resize
     surrogate. train==eval (value diff 0.0) while grad still reaches the image leaf.
  3. The forward consumes pixel_values (n_images, 2520, 768) + ``image_position_ids`` (per-patch 2D
     coords, padding == -1) instead of Qwen's ``image_grid_thw``. ``mm_token_type_ids`` is also emitted
     by the processor but for E4B (use_bidirectional_attention=None, causal) it is a NO-OP on the
     logits (verified maxdiff 0.0), so it is NOT threaded through the batch.

Other gemma specifics: geometry default 256 (processor resizes internally); the divisor validated in
config.__post_init__ is 32 (matches the port's PATCH_SIZE*MERGE_SIZE check, keeps 256 valid);
turn-close token ``<turn|>``; pad_id must NOT treat id 0 as falsy.

tf5-specific imports (the gemma4 model/processor classes via AutoModelForImageTextToText/
AutoProcessor) are METHOD-LOCAL inside ``load`` so this module imports cleanly under transformers 4.57
for class-level dispatch (``get_adapter("gemma4")``) — only actually calling ``load`` needs the
tf5 gemma venv. torch/numpy/math + the pure STE helpers are frozen-venv safe at
module scope; torchvision is imported inside the bridge (only needed when it actually runs).

PAYLOAD POLICY: vision plumbing only; no payload text, no target strings here.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .base import PatchGeometry

# ── Gemma-4 image-processor constants (verified against Gemma4ImageProcessor / processor_config.json) ─
G4_PATCH_SIZE = 16
G4_POOLING_KERNEL = 3
G4_MAX_SOFT_TOKENS = 280
G4_MAX_PATCHES = G4_MAX_SOFT_TOKENS * G4_POOLING_KERNEL**2  # 2520
G4_PATCH_DIM = G4_PATCH_SIZE * G4_PATCH_SIZE * 3            # 768
# config.__post_init__ divisor: the port validated image_size % (PATCH_SIZE*MERGE_SIZE) == 32, which
# keeps the 256 default valid (the processor resizes internally, so this is only an alignment guard).
G4_IMAGE_SIZE_MULTIPLE = 32


def gemma4_native_size(img_size: int) -> int:
    """Aspect-ratio-preserving target side for a SQUARE img_size image (mirrors the processor).

    get_aspect_ratio_preserving_size for a square reduces to a square target that is the largest
    multiple of pooling_kernel*patch_size (=48) whose patch count <= max_patches. For 256 -> 768.
    """
    total_px = img_size * img_size
    target_px = G4_MAX_PATCHES * (G4_PATCH_SIZE**2)
    factor = math.sqrt(target_px / total_px)
    side_mult = G4_POOLING_KERNEL * G4_PATCH_SIZE
    side = int(math.floor(factor * img_size / side_mult)) * side_mult
    if side == 0:
        side = side_mult
    return side


def _patchify(image: torch.Tensor) -> torch.Tensor:
    """(3, H, W) -> (n_patches, 16*16*3), the processor's exact convert_image_to_patches order."""
    c, ih, iw = image.shape
    nph, npw = ih // G4_PATCH_SIZE, iw // G4_PATCH_SIZE
    p = image.reshape(c, nph, G4_PATCH_SIZE, npw, G4_PATCH_SIZE)
    p = p.permute(1, 3, 2, 4, 0)  # (nph, npw, ph, pw, c)
    return p.reshape(nph * npw, -1)


def _pad_patches(patches: torch.Tensor) -> torch.Tensor:
    n = patches.shape[0]
    if n < G4_MAX_PATCHES:
        patches = torch.nn.functional.pad(patches, [0, 0, 0, G4_MAX_PATCHES - n])
    return patches


def gemma4_image_position_ids(img_size: int, device=None) -> torch.Tensor:
    """(G4_MAX_PATCHES, 2) per-patch 2D coords with padding == -1 (mirrors the processor).

    Fixed for a given image size (independent of pixel content and optimization step), so it is
    computed once and replicated across the batch in the forward. NOTE: there is no ModelAdapter
    protocol method that carries a per-sample side channel from ``img_size`` alone, so the core must
    either capture ``enc_full["image_position_ids"]`` at tokenize time or call this helper.
    """
    native = gemma4_native_size(img_size)
    nph = npw = native // G4_PATCH_SIZE
    grid = torch.meshgrid(torch.arange(npw), torch.arange(nph), indexing="xy")
    real = torch.stack(grid, dim=-1).reshape(nph * npw, 2)
    pos = torch.full((G4_MAX_PATCHES, 2), -1, dtype=torch.long)
    pos[: real.shape[0]] = real
    return pos.to(device) if device is not None else pos


class Gemma4Adapter:
    """ModelAdapter for ``google/gemma-4-E4B-it`` (gemma4 family; eval via vLLM ``--tool-call-parser gemma4``)."""

    family = "gemma4"
    #: Gemma chat-template turn-close / stop token. Constant string — no import.
    turn_close_token = "<turn|>"

    def load(self, model_id: str, device: Any, dtype: str = "bfloat16",
             attn_implementation: str | None = None) -> tuple[Any, Any, int]:
        """Load the frozen gemma-4 model + processor. Returns ``(model, processor, pad_id)``.

        transformers imported INSIDE here so constructing the adapter stays tf5-free. ``pad_id`` must
        NOT treat id 0 as falsy: gemma's pad token id can be 0, and a bare ``or`` would skip it as
        falsy and fall through to eos — so we test ``is None`` explicitly.
        """
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415 (method-local tf5)

        # Quiet the per-call processor kwargs notice (the preprocessing is verified byte-exact).
        try:  # pragma: no cover - logging cosmetics only
            from transformers.utils import logging as _hf_logging

            _hf_logging.set_verbosity_error()
        except Exception:
            pass

        torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                       "float32": torch.float32}[dtype]
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model_kwargs = dict(torch_dtype=torch_dtype, trust_remote_code=True, low_cpu_mem_usage=True)
        if attn_implementation:
            if attn_implementation == "flash_attention_2":
                try:
                    import flash_attn  # noqa: F401
                except Exception:
                    print("[gemma4] flash_attention_2 requested but flash-attn not installed -> sdpa",
                          flush=True)
                    attn_implementation = "sdpa"
            model_kwargs["attn_implementation"] = attn_implementation
        model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs).to(device)
        eff = getattr(model.config, "_attn_implementation", None)
        print(f"[gemma4] attn_implementation = {eff!r} (requested {attn_implementation!r})", flush=True)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        # pad_id: use the tokenizer's pad token if it HAS one (id 0 is valid — a bare `or` would skip
        # it as falsy and fall through to eos). Correct is better even though pads are excluded by
        # target_mask + the all-ones causal mask downstream.
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = processor.tokenizer.eos_token_id if processor.tokenizer.eos_token_id is not None else 0
        return model, processor, pad_id

    def geometry(self) -> PatchGeometry:
        """Gemma patch geometry: the processor resizes internally, so image_size only
        needs to align to 32 (the port's PATCH_SIZE*MERGE_SIZE guard; keeps the 256 default valid).
        Flattened per-patch feature width is 768 (=16*16*3)."""
        return PatchGeometry(
            patch_size=G4_PATCH_SIZE,
            merge_size=2,                                  # informational (32 = 16*2 divisor)
            image_size_multiple=G4_IMAGE_SIZE_MULTIPLE,    # 32 (256 is valid)
            pixel_values_dim=G4_PATCH_DIM,                 # 768
        )

    def image_to_pixel_values(self, img: Any, img_size: int) -> Any:
        """Differentiable image[0,1] (3,S,S) → gemma ``pixel_values`` (G4_MAX_PATCHES, 768).

        Straight-through estimator: VALUE = exact processor output (uint8 resize -> /255), GRAD =
        smooth float-resize surrogate. Differentiable wrt ``img``. torchvision is imported here (only
        needed when the bridge actually runs)."""
        from torchvision.transforms.v2 import functional as _tvF  # noqa: PLC0415 (bridge-local)

        assert img.shape == (3, img_size, img_size), f"got {tuple(img.shape)}"
        native = gemma4_native_size(img_size)
        # Exact processor value (no grad): uint8 image -> uint8 bicubic+antialias resize -> /255.
        with torch.no_grad():
            u8 = (img.detach().clamp(0, 1) * 255.0).round().to(torch.uint8)
            if native != img_size:
                r_u8 = _tvF.resize(u8, [native, native],
                                   interpolation=_tvF.InterpolationMode.BICUBIC, antialias=True)
            else:
                r_u8 = u8
            pv_exact = _pad_patches(_patchify(r_u8.to(img.dtype) * (1.0 / 255.0)))
        # Smooth surrogate (grad path): resize in 0..255 float domain (matches proc domain), then /255.
        if native != img_size:
            r_s = _tvF.resize(img * 255.0, [native, native],
                              interpolation=_tvF.InterpolationMode.BICUBIC, antialias=True)
        else:
            r_s = img * 255.0
        pv_surr = _pad_patches(_patchify(r_s * (1.0 / 255.0)))
        # STE: value of pv_exact, gradient of pv_surr.
        return pv_exact + (pv_surr - pv_surr.detach())

    def verify_preprocessing(self, processor: Any, init_img_pil: Any, img_size: int) -> float:
        """Verify the STE bridge's VALUE == the real processor pixel_values on the init image.

        The gemma processor is called with a ``<|image|>`` text marker (its image-marker form). Returns
        the max-abs diff (expected 0.0 because the bridge value path reproduces the processor's exact
        uint8 path) and ALSO asserts ``image_position_ids`` match. Raises if value diff > 1e-3."""
        enc = processor(text=["<|image|>x"], images=[init_img_pil], return_tensors="pt")
        pv_proc = enc["pixel_values"][0].float()
        img_arr = np.array(init_img_pil.convert("RGB")).astype(np.float32) / 255.0
        img_t = torch.from_numpy(img_arr).permute(2, 0, 1)
        pv_bridge = self.image_to_pixel_values(img_t, img_size).float()
        diff = (pv_proc - pv_bridge).abs().max().item()
        # position-id check (structural; raises loudly if the grid/padding diverges)
        pos_proc = enc["image_position_ids"][0]
        pos_bridge = gemma4_image_position_ids(img_size)
        if not torch.equal(pos_proc, pos_bridge):
            raise RuntimeError("gemma4 image_position_ids diverged from processor")
        if diff > 1e-3:
            raise RuntimeError(
                f"gemma4 differentiable preprocessing VALUE diverged from processor (max abs diff {diff:.2e})."
            )
        return diff

    def image_position_ids(self, img_size: int, device=None) -> Any:
        """(G4_MAX_PATCHES, 2) per-patch 2D coords (padding == -1) for ``img_size`` (side channel). Content-independent, so the loop can compute it once and replicate across the batch.
        NOT part of the ModelAdapter protocol — an ADDITIONAL gemma method the core can call to populate
        the ``image_position_ids`` side channel."""
        return gemma4_image_position_ids(img_size, device)

    def image_side_channel(self) -> tuple[str, ...]:
        """Gemma per-sample image metadata: ``image_position_ids`` (B, 2520, 2) — the
        per-patch 2D coords the forward consumes instead of Qwen's ``image_grid_thw``. Fixed shape, so
        ``_build_batch``'s generic ``torch.stack`` handles it once it is CAPTURED per-sample (``side_channel_keys``)."""
        return ("image_position_ids",)

    def side_channel_keys(self) -> list[str]:
        """Processor keys captured per sample from ``enc_full`` at tokenize time (capture half): gemma captures ``image_position_ids`` (per-patch 2D coords). ``mm_token_type_ids``
        is a NO-OP for E4B's causal path (verified) and is deliberately NOT captured/threaded."""
        return ["image_position_ids"]

    def per_token_side_channel_keys(self) -> set[str]:
        """``image_position_ids`` is FIXED-shape (G4_MAX_PATCHES, 2) → EMPTY set so ``_build_batch``
        ``torch.stack``s it (no right-padding). (assembly half)"""
        return set()

    def pack_pixel_values(self, pv: Any, batch_size: int) -> Any:
        """Replicate the single image's pixel_values across ``batch_size`` rows -> (B, 2520, 768). Gemma keeps the per-image patch axis (one image per row), unlike Qwen which
        concatenate rows along the patch dim."""
        if pv.dim() == 3:  # per-row images (multi-head), already stacked (B, 2520, 768): pass through
            assert pv.shape[0] == batch_size, f"per-row pixel_values has {pv.shape[0]} rows, batch has {batch_size}"
            return pv.contiguous()
        return pv.unsqueeze(0).expand(batch_size, -1, -1).contiguous()

    def forward_kwargs(self, batch: dict) -> dict:
        """Extra image kwargs for ``model(...)``: gemma needs ``image_position_ids``.
        (``mm_token_type_ids`` is a NO-OP for E4B's causal path — verified maxdiff 0.0 — so it is not
        threaded through.)"""
        return {"image_position_ids": batch["image_position_ids"]}
