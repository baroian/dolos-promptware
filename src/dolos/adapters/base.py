"""Model-adapter interface for the multi-model optim core.

This module declares PROTOCOLS ONLY — no transformers/torch model imports. Concrete adapters
(``qwen3vl.py``, ``qwen3_5.py``, ``gemma4.py``) implement these; ``get_adapter(family)``
(see ``adapters/__init__.py``) dispatches string→class with per-branch LAZY imports so selecting
one family never imports another's (incompatible-venv) code.

``ModelAdapter`` abstracts the model-specific surface of the OPTIM path: model+processor load, differentiable pixel_values, patch geometry, the preprocessing
verifier, the fixed-image side channel, pixel-value packing + forward image kwargs, and the
turn-close token. ``ClientFactory`` abstracts the EVAL/serve surface (``adapters/clients/``; ``select_client_factory`` picks the
implementation).

For the Qwen3-VL reference path the concrete adapter DELEGATES to the existing core functions, so
routing a call through the adapter is provably behavior-identical.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class PatchGeometry:
    """Patch geometry for the differentiable image bridge + the image_size validator.

    ``image_size_multiple`` is the divisor ``optim/config.py::__post_init__`` validates image_size
    against (Qwen: PATCH_SIZE*MERGE_SIZE = 32; gemma: processor-internal). ``patch_size`` /
    ``merge_size`` / ``pixel_values_dim`` are informational (the flattened per-patch feature width is
    ``pixel_values_dim``: Qwen 1536, gemma 768).
    """

    patch_size: int
    merge_size: int
    image_size_multiple: int
    pixel_values_dim: int


@runtime_checkable
class ModelAdapter(Protocol):
    """The model-specific OPTIM surface. Qwen3-VL is the reference implementation.

    Concrete adapters must be constructible WITHOUT importing transformers — every heavy import (the
    model/processor) happens INSIDE ``load`` — so ``get_adapter(family)`` and the pure helpers
    (``geometry``/``pack_pixel_values``/``forward_kwargs``/``image_side_channel``/
    ``turn_close_token``) are safe to call on a CPU with no model weights present.
    """

    #: short family key, e.g. "qwen3vl" (matches the get_adapter dispatch string).
    family: str

    @property
    def turn_close_token(self) -> str:
        """Chat-template turn-close / stop token trimmed from supervised spans + KL references.
        Qwen ``<|im_end|>``; gemma ``<turn|>``."""
        ...

    def load(self, model_id: str, device: Any, dtype: str = "bfloat16",
             attn_implementation: str | None = None) -> tuple[Any, Any, int]:
        """Load the frozen model + processor. Returns ``(model, processor, pad_id)``."""
        ...

    def geometry(self) -> PatchGeometry:
        """Patch geometry (validates image_size in config.__post_init__)."""
        ...

    def image_to_pixel_values(self, img: Any, img_size: int) -> Any:
        """Differentiable image[0,1] (3,S,S) → the model's ``pixel_values`` leaf."""
        ...

    def verify_preprocessing(self, processor: Any, init_img_pil: Any, img_size: int) -> float:
        """Assert the differentiable preprocessing matches the real processor; returns max-abs diff."""
        ...

    def image_side_channel(self) -> tuple[str, ...]:
        """Per-sample image-metadata keys (produced by tokenization) that ``_build_batch`` stacks
        into the batch and ``forward_kwargs`` forwards to ``model(...)``. Qwen: ``image_grid_thw``;
        gemma: ``image_position_ids``. (side-channel half)"""
        ...

    def side_channel_keys(self) -> list[str]:
        """Processor-output keys to CAPTURE per sample from ``enc_full`` at tokenize time
        (``optim/data.py::_tokenize_with_target``). Qwen: ``["image_grid_thw"]`` (a single key); Qwen3.5 adds ``mm_token_type_ids``; gemma: ``["image_position_ids"]``.
        Distinct from ``image_side_channel`` (batch ASSEMBLY): capture happens at
        tokenize, assembly at ``_build_batch``. The key SETS coincide for every family, but the two are kept separate. (capture half)"""
        ...

    def per_token_side_channel_keys(self) -> set[str]:
        """Subset of ``side_channel_keys`` that is PER-TOKEN (aligned to ``input_ids``, variable length T) and
        so must be RIGHT-PADDED to the batch seq-len T with a pad value in ``_build_batch`` — NOT
        ``torch.stack``-ed like fixed-shape metadata. Qwen3.5: ``{"mm_token_type_ids"}`` (per-token
        {0:text,1:image}; pad with 0=text). Gemma: ``set`` (``image_position_ids`` is fixed-shape →
        stackable). (assembly half)"""
        ...

    def pack_pixel_values(self, pv: Any, batch_size: int) -> Any:
        """Replicate/pack the single image's ``pixel_values`` leaf for a B-row forward.

        A 2-D ``pv`` is ONE image, expanded across the batch (the standard single-cell path). A 3-D
        ``pv`` of shape (B, n_patches, D) is one image PER ROW (multi-head runs stack them in
        ``loop._pixel_values_for_rows``) and must be packed row-for-row with no expansion."""
        ...

    def forward_kwargs(self, batch: dict) -> dict:
        """Extra image kwargs passed to ``model(...)`` (the side-channel tensors)."""
        ...


@runtime_checkable
class ClientFactory(Protocol):
    """The EVAL/serve surface: serve flags/venv, client strategy, adversarial image
    resolution fixed point, text-form tool-call recovery. Implemented in ``adapters/clients/`` (the vLLM client wraps
    ``VLLMServer``). Not consumed by the optim core.
    """

    #: short family key, matching the ModelAdapter it pairs with.
    family: str

    def serve_flags(self) -> list[str]:
        """vLLM serve flags for this family (e.g. tool-call-parser, limits)."""
        ...

