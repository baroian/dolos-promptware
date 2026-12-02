"""Adapter dispatch: ``get_adapter(family)`` → the concrete ModelAdapter CLASS.

Pure string→class dispatch with per-branch LAZY imports: selecting ``qwen3vl`` executes ZERO
gemma imports (and vice-versa), which is what lets one core run under each model's mutually
incompatible venv. An unknown family raises a clear error rather than an obscure ImportError — and, crucially,
never triggers a transformers import for the WRONG family.
"""
from __future__ import annotations

from .base import ClientFactory, ModelAdapter, PatchGeometry

__all__ = ["get_adapter", "ModelAdapter", "ClientFactory", "PatchGeometry"]


def get_adapter(family: str | None):
    """Return the ModelAdapter CLASS for ``family`` (default ``qwen3vl`` when None/empty).

    Instantiate the returned class to use it: ``get_adapter("qwen3vl")``. The import for the selected
    family happens INSIDE its branch, so no other family's (incompatible-venv) code is imported.
    ``qwen3vl``, ``qwen3_5`` and ``gemma4`` are the three victim families.
    """
    fam = (family or "qwen3vl").strip().lower()
    if fam == "qwen3vl":
        from .qwen3vl import Qwen3VLAdapter
        return Qwen3VLAdapter
    if fam == "qwen3_5":
        # Qwen3.5-9B: Qwen3-VL image geometry + a per-token mm_token_type_ids side channel. The
        # module imports no transformers at module scope (only load does), so selecting it on the
        # frozen paper venv is safe for class-level dispatch — only the tf5 .venv_qwen35 can
        # actually load the qwen3_5 checkpoint.
        from .qwen3_5 import Qwen3_5Adapter
        return Qwen3_5Adapter
    if fam == "gemma4":
        try:
            from .gemma4 import Gemma4Adapter
        except ModuleNotFoundError as e:
            raise NotImplementedError(
                "the gemma4 adapter module src/dolos/adapters/gemma4.py is missing."
            ) from e
        return Gemma4Adapter
    raise ValueError(
        f"unknown model family {family!r}; known families: qwen3vl, qwen3_5, gemma4"
    )
