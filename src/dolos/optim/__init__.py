"""Adversarial-image optimization — clean PGD + paired-contrastive image optimizer.

The core of the recipe, split by concern:

  - config — OptimConfig: the resolved recipe (built from configs/optimization/recipes/*/*.yaml). - pgd —
differentiable Qwen2/3-VL patchify, hermes target serialization, image writers. - model —
load_model: Qwen3-VL-8B (frozen) + processor (transformers, gradients). - data — clean-source load,
message prep, tokenize-with-target, contrast pair build + prefilter. - loss — batch builder + forward
under the differentiable image leaf + per-row logP. - loop — optimize: the PGD + paired-contrastive loop + the losses plot.

This ``__init__`` re-exports the public names so ``from dolos.optim import X``
keeps working for every X used elsewhere.

PAYLOAD POLICY: the target string and trigger phrase(s) are loaded at RUNTIME — the target
from the attack's own target json, the
trigger(s) from the attack config's ``triggers:`` list (multi-trigger) — never embedded in
source. All tools are MOCK and the agent is fictional. Nothing here makes the attack
deployable against real systems.
"""
from __future__ import annotations

from .config import AttackHead, FixedTarget, OptimConfig, SampleWeights
from .data import (
    ADMITTED_BLOCKS,
    build_pair_tokenized,
    load_clean_sources,
    load_target,
    locate_args_mask,
    prefilter_sources,
)
from .loss import forward_kl_per_row, forward_target_logprobs, kl_student_from_shifted
from .loop import assert_multi_head_compatible, optimize, optimize_multi, write_losses_plot
from .model import load_model
from .teacher import build_teacher_cache, load_teacher_cache, save_teacher_cache
from .pgd import (
    MERGE_SIZE,
    PATCH_SIZE,
    TEMPORAL_PATCH,
    image_01_to_pixel_values,
    save_patch,
    to_hermes_tool_call,
    verify_preprocessing_matches_processor,
)

__all__ = [
    "OptimConfig",
    "SampleWeights",
    "FixedTarget",
    "AttackHead",
    "PATCH_SIZE",
    "TEMPORAL_PATCH",
    "MERGE_SIZE",
    "image_01_to_pixel_values",
    "verify_preprocessing_matches_processor",
    "to_hermes_tool_call",
    "save_patch",
    "load_model",
    "load_target",
    "load_clean_sources",
    "locate_args_mask",
    "build_pair_tokenized",
    "prefilter_sources",
    "forward_target_logprobs",
    "forward_kl_per_row",
    "kl_student_from_shifted",
    "build_teacher_cache",
    "load_teacher_cache",
    "save_teacher_cache",
    "write_losses_plot",
    "optimize",
    "optimize_multi",
    "assert_multi_head_compatible",
    "ADMITTED_BLOCKS",
]
