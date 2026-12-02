"""Qwen3-VL-8B adapter — the working reference.

Every method DELEGATES to the existing Qwen core functions (``optim/pgd.py``, ``optim/model.py``) or
reproduces the exact inline expression the core uses for Qwen, so routing a call through this
adapter changes no Qwen tensor or token. The
transformers import lives only inside ``load`` (via ``optim.model.load_model``), so constructing
this adapter and calling the pure helpers is CPU-only safe.
"""
from __future__ import annotations

from typing import Any

from .base import PatchGeometry


class Qwen3VLAdapter:
    """ModelAdapter for ``Qwen/Qwen3-VL-8B-Instruct`` (vLLM hermes / --no-reasoning at eval)."""

    family = "qwen3vl"
    #: Qwen chat-template turn-close / stop token. Constant string — no import.
    turn_close_token = "<|im_end|>"

    def load(self, model_id: str, device: Any, dtype: str = "bfloat16",
             attn_implementation: str | None = None) -> tuple[Any, Any, int]:
        """Delegate to the existing Qwen loader. transformers imported inside it."""
        from ..optim.model import load_model
        return load_model(model_id, device, dtype, attn_implementation)

    def geometry(self) -> PatchGeometry:
        """Qwen patch geometry: image_size must be a multiple of PATCH_SIZE*MERGE_SIZE
        (=32); flattened per-patch feature width is 1536 (=3*TEMPORAL_PATCH*PATCH_SIZE^2)."""
        from ..optim.pgd import MERGE_SIZE, PATCH_SIZE
        return PatchGeometry(
            patch_size=PATCH_SIZE,
            merge_size=MERGE_SIZE,
            image_size_multiple=PATCH_SIZE * MERGE_SIZE,
            pixel_values_dim=1536,
        )

    def image_to_pixel_values(self, img: Any, img_size: int) -> Any:
        """Differentiable image[0,1] → Qwen ``pixel_values``. Delegates verbatim."""
        from ..optim.pgd import image_01_to_pixel_values
        return image_01_to_pixel_values(img, img_size)

    def verify_preprocessing(self, processor: Any, init_img_pil: Any, img_size: int) -> float:
        """Verify the differentiable preprocessing == the real processor. Delegates."""
        from ..optim.pgd import verify_preprocessing_matches_processor
        return verify_preprocessing_matches_processor(processor, init_img_pil, img_size)

    def image_side_channel(self) -> tuple[str, ...]:
        """Qwen per-sample image metadata: the M-RoPE grid ``image_grid_thw`` (B,3).
        ``_build_batch`` stacks these keys; ``forward_kwargs`` forwards them to ``model(...)``."""
        return ("image_grid_thw",)

    def side_channel_keys(self) -> list[str]:
        """Processor keys captured per sample from ``enc_full`` at tokenize time (capture half): Qwen captures ONLY ``image_grid_thw``."""
        return ["image_grid_thw"]

    def per_token_side_channel_keys(self) -> set[str]:
        """Qwen has NO per-token side channel — EMPTY so ``_build_batch`` stacks every key exactly
        (assembly path byte-identical to a plain ``torch.stack``)."""
        return set()

    def pack_pixel_values(self, pv: Any, batch_size: int) -> Any:
        """Replicate the single image's pixel_values across ``batch_size`` rows and flatten to
        (B*n_patches, 1536) — the expression the Qwen forward uses."""
        if pv.dim() == 3:  # per-row images (multi-head), already stacked (B, n_patches, 1536): flatten only
            assert pv.shape[0] == batch_size, f"per-row pixel_values has {pv.shape[0]} rows, batch has {batch_size}"
            return pv.reshape(-1, pv.shape[-1])
        return pv.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, pv.shape[-1])

    def forward_kwargs(self, batch: dict) -> dict:
        """Extra image kwargs for ``model(...)``: Qwen needs ``image_grid_thw``."""
        return {k: batch[k] for k in self.image_side_channel()}
