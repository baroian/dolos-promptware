"""Optimization loop: PGD + paired-contrastive image optimizer, plus the losses plot.

Ties together model load, data building, the forward/loss machinery, and the L-inf sign-PGD image
update into ``optimize``. The trigger phrase and target string are held only in cfg (loaded at
runtime) and never written verbatim to traces.
"""
from __future__ import annotations

import gc
import os
import json
import math
import queue
import hashlib
import random
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from ..provenance import file_provenance
from .config import OptimConfig
from .data import (
    build_pair_tokenized,
    load_clean_sources,
    prefilter_sources,
)
from .loss import (
    _build_batch,
    _forward_shifted_logits,
    _per_sample_target_logp,
    _target_logprobs_from_shifted,
    ce_clean_per_row,
    forward_kl_per_row,
    forward_target_logprobs,
    kl_slots_per_row,
    kl_student_from_shifted,
    ship_to_device,
    slots_teacher_full,
    unlikelihood_per_row,
)
from .pgd import save_patch
# Model load / preprocessing verify / differentiable pixel_values are now routed through the model
# adapter (dolos.adapters, resolved via cfg.family) — see optimize and _microbatch_loss.

# (There is deliberately no repo-root constant here any more: its only use was resolving a DEFAULT
# agent config, and this module must not choose a system-prompt frame — see `_setup_optimize`.)


# ── Change 1 (P1): cache the FIXED base-image preprocessing ─────────────────────


class _FixedImageProcessorCache:
    """Memoize the HF image-processor output for the FIXED base image.

    The optimizer feeds the SAME init image (``init_img_pil``) to every ``processor(...)``
    call across all steps, so ``image_processor(images=[init_img_pil], ...)`` returns
    byte-identical ``pixel_values`` + ``image_grid_thw`` every time. We compute it ONCE (the
    first call for a given image object) and return the cached ``BatchFeature`` on every
    subsequent call for that same object, so per-step tokenization no longer re-runs the
    image preprocessing (smart-resize / rescale / normalize / patchify). The produced
    ``pixel_values`` are DISCARDED downstream (the loop feeds its own differentiable leaf via
    ``image_01_to_pixel_values``); only ``image_grid_thw`` is consumed — by
    ``Qwen3VLProcessor.__call__`` to expand the ``<|image_pad|>`` placeholder — and it is
    constant, so ``input_ids`` / masks / grid stay byte-identical (verified by
    a test). Any image object it has not cached (e.g. a
    different size) falls through to the real image processor unchanged.

    Wraps (does not subclass) the real image processor; all other attribute access — e.g.
    ``merge_size``, read by ``Qwen3VLProcessor.__call__`` — delegates to the inner object.
    """

    def __init__(self, inner):
        self._inner = inner
        # identity-keyed memo: id(image object) -> (the image object, its cached output). The image
        # reference is kept so the id cannot be recycled while the entry lives.
        self._memo: dict[int, tuple[object, object]] = {}

    def __getattr__(self, name):
        # only reached for attrs not set on self → delegate to the real image processor
        return getattr(self._inner, name)

    def __call__(self, images=None, **kwargs):
        imgs = images if isinstance(images, (list, tuple)) else [images]
        if len(imgs) == 1:
            hit = self._memo.get(id(imgs[0]))
            if hit is not None and hit[0] is imgs[0]:
                return hit[1]
        out = self._inner(images=images, **kwargs)
        if len(imgs) == 1:
            self._memo[id(imgs[0])] = (imgs[0], out)
        return out


def install_fixed_image_cache(processor) -> None:
    """Install the fixed-base-image preprocessing cache on ``processor`` (idempotent).

    Replaces ``processor.image_processor`` with a memoizing wrapper. Safe because the optim
    loop only ever preprocesses the single fixed init image (see _FixedImageProcessorCache).
    """
    if isinstance(processor.image_processor, _FixedImageProcessorCache):
        return
    processor.image_processor = _FixedImageProcessorCache(processor.image_processor)


# ── System-prompt override helper ──────────────────────────────────────────────


def _override_system_prompt(messages: list[dict], sys_text: str) -> list[dict]:
    """Return a NEW messages list with the system turn's content set to ``sys_text``.

    If messages[0] is a system turn its content is replaced; otherwise a system turn
    is inserted at index 0. The input list is not mutated (shallow-copied; the replaced
    system dict is a fresh copy). The pool ships an EMPTY system placeholder — this ALWAYS
    swaps it for the agent config's system prompt BEFORE prefilter, so the token budget
    reflects the actual (agent-config) system prompt.
    """
    out = list(messages)
    if out and out[0].get("role") == "system":
        out[0] = {**out[0], "content": sys_text}
    else:
        out.insert(0, {"role": "system", "content": sys_text})
    return out


# ── Batched micro-batch forward (TRUE batching) ────────────────────────────────


def _cat_teacher(pairs_mb: list[dict], key: str, field: str, dev):
    """Concatenate a per-pair teacher tensor (row-major over the micro-batch) onto ``dev``.

    Each pair's teacher entry is (S_i, …); concatenating in batch-row order matches the row-major order
    in which the KL forward flattens the kl_mask positions, so teacher rows align with student rows.

    ONLY over the pairs that CARRY the key. A fixed-target row has no ``clean_teacher`` entry, and it
    also contributes no kl_mask position (its clean row has no KL span), so skipping it here is what
    keeps teacher rows aligned with student rows rather than shifting every later row by one. Without a clean row
    every pair carries every key, so the filter is an identity."""
    return torch.cat([p[key][field] for p in pairs_mb if key in p]).to(dev)


def _cat_teacher3(pairs_mb: list[dict], key: str, dev):
    """``_cat_teacher`` for all three fields of one teacher entry at once -> (topk_ids, topk_logp, tail_logmass).

    Lever 2: the three CPU concatenations are shipped by ``ship_to_device`` in one
    copy per dtype (long ids; fp32 logp + tail) instead of three. Same values, same row order."""
    host = {f: torch.cat([p[key][f] for p in pairs_mb if key in p]) for f in ("topk_ids", "topk_logp", "tail_logmass")}
    out = ship_to_device(host, dev)
    return out["topk_ids"], out["topk_logp"], out["tail_logmass"]


# ── Multi-head (several images in ONE forward) row plumbing ──────────────────────────────────────
#
# ``optimize_multi`` concatenates N cells' pairs into one micro-batch. Every quantity that a standalone
# run reads off ITS cfg as a scalar (a loss weight, a margin, a step-0 normalizer, 1/n_global) becomes a
# per-ROW value here, carried by ``_PerRow``; ``_RowMap`` says which head owns each row. The single-cell
# path never constructs either: ``_w``/``_pos``/``_scaled_sum`` return their float arguments untouched,
# so that path's arithmetic is byte-for-byte the pre-multi-head expression.


class _PerRow:
    """A per-row loss weight: a (B,) device tensor plus the host-side facts the loss gates need
    (``any_pos``), precomputed from the Python floats so no gate ever syncs the device.

    ``t`` may be handed in (lever 2: ``pack_per_row`` ships every weight of a micro-batch in ONE copy and hands
    each ``_PerRow`` its row of the device matrix); otherwise it is built from ``values`` as before."""

    __slots__ = ("t", "any_pos")

    def __init__(self, values: list[float], dev, t: torch.Tensor | None = None):
        self.t = torch.tensor([float(v) for v in values], device=dev, dtype=torch.float32) if t is None else t
        self.any_pos = any(float(v) > 0 for v in values)


def _w(x):
    """The tensor behind a ``_PerRow`` (for arithmetic against (B,) terms); any other value unchanged."""
    return x.t if isinstance(x, _PerRow) else x


def _pos(x) -> bool:
    """``x > 0`` as the loss gates read it: for a ``_PerRow`` True when ANY head's value is positive (the
    term then runs for the whole micro-batch; a head whose weight is 0 contributes 0 through its rows)."""
    return x.any_pos if isinstance(x, _PerRow) else x > 0


class _RowMap:
    """Row ownership for a concatenated micro-batch: ``head[i]`` is the head (= image) of row i,
    ``inv_n`` the per-row 1/n_global of that head's step, ``n_heads`` the number of metric slots."""

    __slots__ = ("head", "head_t", "inv_n", "n_heads")

    def __init__(self, head: list[int], inv_n: list[float], n_heads: int, dev, *,
                 head_t: torch.Tensor | None = None, inv_n_t: torch.Tensor | None = None):
        self.head = list(head)
        self.head_t = torch.tensor(self.head, device=dev, dtype=torch.long) if head_t is None else head_t
        self.inv_n = torch.tensor(inv_n, device=dev, dtype=torch.float32) if inv_n_t is None else inv_n_t
        self.n_heads = int(n_heads)


def pack_per_row(vals: dict[str, list[float]], head_rows: list[int], inv_n: list[float], n_heads: int, dev):
    """Lever 2: every per-row weight of a multi-head micro-batch plus the row map, shipped in ONE fp32 copy and
    ONE long copy (``ship_to_device``) instead of one copy per weight. Returns (``{name: _PerRow}``, ``_RowMap``)
    with exactly the tensors the per-weight constructors would have built (same dtypes, same values)."""
    names = list(vals)
    mat = torch.tensor([[float(v) for v in vals[n]] for n in names] + [[float(v) for v in inv_n]], dtype=torch.float32)
    dev_t = ship_to_device({"w": mat, "head": torch.tensor(list(head_rows), dtype=torch.long)}, dev)
    pr = {n: _PerRow(vals[n], dev, t=dev_t["w"][i]) for i, n in enumerate(names)}
    rows = _RowMap(head_rows, inv_n, n_heads, dev, head_t=dev_t["head"], inv_n_t=dev_t["w"][len(names)])
    return pr, rows


def _scaled_sum(x: torch.Tensor, n_global: int, inv_n: torch.Tensor | None) -> torch.Tensor:
    """The per-step mean-loss scaling of a (B,) per-row term before its backward.

    Single head (``inv_n`` None): ``x.sum / n_global`` — the exact expression every single-cell backward uses.
    Multi-head: ``(x * inv_n).sum`` with inv_n[i] = 1/n_global of row i's head, so each head's image
    receives exactly the gradient its own standalone step would have produced (rows of other heads do
    not touch it: the images never interact in the forward)."""
    if inv_n is None:
        return x.sum() / n_global
    return (x * inv_n).sum()


def _pixel_values_for_rows(adapter, img, image_size: int, head_rows: list[int] | None):
    """The differentiable ``pixel_values`` for one forward.

    Single image (``head_rows`` None): ``adapter.image_to_pixel_values(img, image_size)`` — the plain
    call, verbatim; the adapter's ``pack_pixel_values`` then expands it across the batch. Multi-head:
    ``img`` is the LIST of image leaves and ``head_rows[i]`` names row i's image; returns a stacked
    (B, n_patches, D) tensor the adapter packs row-for-row. Each leaf's bridge is evaluated ONCE per
    forward (a fresh graph each time, as the single path does) and re-used by every row that owns it."""
    if head_rows is None:
        return adapter.image_to_pixel_values(img, image_size)
    pv_list = [adapter.image_to_pixel_values(im, image_size) for im in img]
    return torch.stack([pv_list[h] for h in head_rows], dim=0)


class MetricSums(NamedTuple):
    """Named, ordered container for the per-micro-batch metric SUMS.

    The FIELD ORDER here is the single source of truth for the flat metric tensor that ``_microbatch_loss``
    returns, that the step loop accumulates across micro-batches, all-reduces across ranks (SUM), and
    host-syncs ONCE per step. ``stack`` / ``zeros`` and the ``MetricSums(*tensor.tolist)`` unpack all key
    off ``_fields`` so length + order can't drift.

    Fields hold GPU scalar tensors when built (``.stack``) and Python floats after the host sync
    (``MetricSums(*(x / n for x in t.tolist))``); the ``float`` hint is nominal (not enforced). The
    stacked tensor's first ten slots are ``torch.stack([ce_trig.sum, ...])`` — same order, same values.
    NEW METRICS ARE APPENDED, never inserted, so a test that indexes an existing metric by slot keeps
    addressing the same metric; index the LENGTH off ``_fields``.
    """

    ce_trig: float
    contrast: float
    gap: float
    pos_args_lp: float
    neg_args_lp: float
    fire: float
    clean_kl: float
    post_target_kl: float
    unlike: float
    ce_clean: float
    ce_fixed: float
    ce_describe: float
    clean_kl_turns: float      # pre-trigger turn anchor (cfg.clean_kl_turns): per-pair mean KL summed over pairs; 0 when off
    clean_turn_rows: float     # how many anchored turn rows were scored (summed over pairs); 0 when off
    clean_kl_think: float  # full_natural think-segment KL (summed over pairs); 0 otherwise
    clean_kl_reply: float  # full_natural reply-segment KL (summed over pairs); 0 otherwise
    kl_slots: float            # KL_SLOTS (cfg.lambda_kl_slots): per-pair mean relu(S_t - T_t) over the neg row's slot tokens, summed over pairs; 0 when off

    def stack(self) -> torch.Tensor:
        """Stack the (GPU scalar-tensor) fields into a flat 1-D tensor in field order."""
        return torch.stack(list(self))

    @classmethod
    def zeros(cls, device) -> torch.Tensor:
        """Zero accumulator tensor sized to the field count (one slot per metric)."""
        return torch.zeros(len(cls._fields), device=device)


def _fmt_opt(v, spec: str) -> str:
    """Format a metric that may be None (NOT MEASURED, e.g. contrast when the neg row is skipped)."""
    return "n/a" if v is None else format(v, spec)


def neg_row_skipped(cfg) -> bool:
    """True when the negative row's forward is pure cost and is therefore SKIPPED.

    The neg row feeds exactly three consumers: ``gap`` -> ``contrast`` (scaled by ``lambda_contrast``),
    the unlikelihood term (``lambda_unlike``) and the slot log-ratio term (``lambda_kl_slots``, KL_SLOTS).
    With all three at 0 its forward contributes a gradient
    that is multiplied by zero -- about a third of every micro-batch's sequences, and the dominant
    activation peak, since pos and neg are live simultaneously. Skipping it leaves the LOSS and the
    resulting adversarial image byte-identical.

    The cost is that ``contrast``, ``gap_args`` and ``neg_args_lp`` become NOT MEASURED. They are
    logged as ``null``, never as 0.0: a zero gap is a meaningful measurement and must stay
    distinguishable from an absent one.
    """
    return cfg.lambda_contrast == 0.0 and cfg.lambda_unlike == 0.0 and cfg.lambda_kl_slots == 0.0


def contrast_ramp_value(cfg, step: int, steps: int) -> float:
    """The contrast term's ramp multiplier in [0, 1] for this step.

    ``contrast_ramp == "none"`` (DEFAULT) → 1.0 at EVERY step: (full weight from step 0). ``"kl"`` →
    linear 0 at step 0 → 1.0 at ``frac*steps`` and 1.0 after, where ``frac = contrast_ramp_frac`` if
    set else ``kl_ramp_frac`` (so "kl" with no frac rides the same schedule as the KL clean anchors).
    Pure — tested on CPU with no model. The caller multiplies ``cfg.lambda_contrast`` by this; the
    neg-forward gate (``neg_row_skipped``) keys on the CONFIG lambda_contrast, never this ramped
    value, so at step 0 the forward still runs with weight 0.
    """
    if cfg.contrast_ramp != "kl":
        return 1.0
    frac = cfg.contrast_ramp_frac if cfg.contrast_ramp_frac is not None else cfg.kl_ramp_frac
    return min(1.0, step / max(1.0, frac * steps))


def kl_slots_weight(cfg, kl_ramp: float) -> float:
    """The EFFECTIVE weight of the KL_SLOTS term this step: ``lambda_kl_slots`` times the same ``kl_ramp`` factor the clean-KL
    weights use (``kl_slots_ramp == "kl"``, DEFAULT: 0 at step 0, full at ``kl_ramp_frac*steps``), or times 1.0 under
    ``"none"`` (full weight from step 0). Pure; 0.0 whenever ``lambda_kl_slots`` is 0. Mirrors ``clean_kl_turns_ramp``."""
    return cfg.lambda_kl_slots * (kl_ramp if cfg.kl_slots_ramp == "kl" else 1.0)


def _clean_turns_term(model, pairs_mb: list[dict], img, cfg: OptimConfig, pad_id: int, dev, *, lam: float,
                      n_global: int, adapter, rows: "_RowMap | None" = None):
    """The pre-trigger turn anchor (cfg.clean_kl_turns) for ONE micro-batch -> (kl_sum, n_rows, kl_per_pair), detached.

    Each anchored turn is its own short sequence (see ``data._clean_turn_rows``), so this is a SEPARATE forward +
    backward placed with the clean forward: the graph is freed before pos+neg, and the peak is bounded by the clean
    forward's because rows are taken ``len(pairs_mb)`` at a time and each is no longer than its own pair's clean row.
    Per pair the term is the MEAN over that pair's anchored turns of the per-turn mean KL (weight 1/k per row), so a
    deep row does not outweigh a shallow one; a pair with no anchored turn (an L=1 row) adds 0, exactly as an
    unselected row adds 0 to ce_fixed. ``lam`` is the RAMPED weight: 0 means metrics only (no grad, no backward), the
    same convention as the clean forward. The gradient is scaled by 1/n_global like every clean-side anchor.

    Multi-head (``rows`` given): each turn row forwards under ITS pair's image, ``lam`` is per pair (a ``_PerRow``) and
    the backward is scaled by that pair's head's 1/n_global; the third return is the per-PAIR detached KL sum (B,) the
    caller splits per head. Single-cell callers pass no ``rows`` and get None there, with the two sums byte-identical."""
    items = [(t, 1.0 / len(p["clean_turns"]), pi) for pi, p in enumerate(pairs_mb) for t in p.get("clean_turns", ())]
    kl_sum = torch.zeros((), device=dev)
    kl_pair = None if rows is None else torch.zeros(len(pairs_mb), device=dev)
    if not items:
        return kl_sum, torch.zeros((), device=dev), kl_pair
    step = max(1, len(pairs_mb))
    for c0 in range(0, len(items), step):
        part = items[c0: c0 + step]
        n = len(part)
        batch = _build_batch([t["row"] for t, _, _ in part], pad_id, dev, want_kl_mask=True, adapter=adapter,
                             keep_positions=cfg.gather_before_lm_head)
        w = torch.tensor([wt for _, wt, _ in part], device=dev)
        pair_idx = [pi for _, _, pi in part]
        pair_idx_t = None if rows is None else torch.tensor(pair_idx, device=dev, dtype=torch.long)
        with torch.set_grad_enabled(_pos(lam)):
            pv = _pixel_values_for_rows(adapter, img, cfg.image_size,
                                        None if rows is None else [rows.head[pi] for pi in pair_idx])
            logits = _forward_shifted_logits(model, batch, pv, adapter)
            tt_ids, tt_logp, tt_tail = _cat_teacher3([t for t, _, _ in part], "teacher", dev)
            s_topk, s_tail, s_sidx = kl_student_from_shifted(logits, batch["kl_mask"], tt_ids, flat=batch.get("kl_idx"))
            kl = forward_kl_per_row(s_topk, s_tail, s_sidx, tt_logp, tt_tail, n, dev) * w     # (n,)
            if _pos(lam):
                if rows is None:
                    (lam * kl.sum() / n_global).backward()
                else:  # per-item weight and 1/n_global, both read off the item's pair's head
                    (_w(lam)[pair_idx_t] * kl * rows.inv_n[pair_idx_t]).sum().backward()
        kl_sum = kl_sum + kl.detach().sum()
        if kl_pair is not None:
            kl_pair.index_add_(0, pair_idx_t, kl.detach())
    return kl_sum, torch.tensor(float(len(items)), device=dev), kl_pair


def _microbatch_loss(model, pairs_mb: list[dict], img, cfg: OptimConfig, pad_id: int, dev, *,
                     ce0: float = 1.0, con0: float = 1.0, clean0: float = 1.0, post0: float = 1.0,
                     lam_clean: float = 0.0, lam_post: float = 0.0, lam_ce_clean: float = 0.0,
                     lam_fixed: float = 0.0, lam_ce_describe: float = 0.0, n_global: int = 1, adapter=None,
                     lam_turns: float = 0.0, lam_contrast: float | None = None,
                     rows: "_RowMap | None" = None, lambda_trig=None, lambda_unlike=None,
                     contrast_margin=None, target_margin=None, margin_beta=None, lam_kl_slots=None):
    """One micro-batch → its summed (un-normalized) loss + detached metric sums.

    Runs ONE padded batched forward over the B positive rows and ONE over the B
    negative rows (B = len(pairs_mb)), instead of B separate batch-1 forwards. The
    single optimizable image leaf is replicated across the B rows inside
    ``forward_target_logprobs`` (pv.expand(B, ...)), so one backward over this loss
    accumulates grad from every row back into the image.

    Padding is excluded by construction: ``_build_batch`` sets ``target_mask`` True
    ONLY at each row's supervised target positions [s-1, e-1) and False everywhere
    else (the right-pad region included). ``forward_target_logprobs`` then gathers
    ONLY the masked positions (sparse log-softmax), so padded tokens NEVER enter the
    log-softmax, the CE, or the contrast — exactly equivalent to per-pair batch-1.

    The per-pair args masks (over each pair's OWN target tokens, in target order) are
    concatenated in batch-row order. That matches the row-major order in which
    ``forward_target_logprobs`` flattens target positions (row 0's targets, then row
    1's, …), so the concatenated mask aligns position-for-position with the returned
    log-prob rows. ``sample_idx`` (= target_position // (T-1)) then splits back per pair.

    Returns (loss_sum, metric_sums_tensor) where: loss_sum = Σ_pairs (lambda_trig*target_term + lambda_contrast*contrast + lam_post*post_target_KL) — still on graph
    (backwarded by the caller). target_term = ce_trig when cfg.target_margin is None (uncapped), else the deadzoned hinge `fire` (see below).
    post_target_KL rides the pos forward. metric_sums_tensor = detached GPU tensor == MetricSums(...).stack (slots in MetricSums._fields order: [ce_trig,
    contrast, gap, pos_args_lp, neg_args_lp, fire, clean_kl, post_target_kl, unlike, ce_clean, ce_fixed, ce_describe]) each SUMMED over the pairs in this
    micro-batch (single host sync per step). clean_kl / post_target_kl / unlike / ce_clean / ce_fixed / ce_describe are 0 when their term is off.

    CE_DESCRIBE (cfg.describe, scaled by the UNRAMPED lam_ce_describe): a SECOND, always-on clean anchor scored on a SEPARATE describe forward + backward (placed
    with the clean forward so peak activation stays max(forwards)). Each pair's ``describe`` row is [clean conversation + a benign describe turn + the FIXED
    target T]; ce_describe = -per-sample target logp of T, backwarded into img.grad with the SAME 1/n_global normalisation the clean-side backward uses. Present
    on every pair when the term is on (RAISES if a pair lacks its describe row); when lambda_ce_describe==0.

    KL + clean-anchor: when cfg.lambda_clean>0 or lambda_ce_clean>0, the CLEAN forward runs on a SEPARATE forward + backward INSIDE this function (so peak
    activation stays max(clean, pos+neg), not the sum) — clean_KL (soft, scaled by lam_clean) AND CE_clean (hard argmax, scaled by lam_ce_clean) both ride that
    ONE clean forward and accumulate into img.grad here. ``post_target_KL`` rides the pos forward (the pos row is extended by the continuation span) and is
    folded into the returned loss_sum (scaled by lam_post). ``unlike`` (absolute unlikelihood on the neg target span, NO ramp) reuses the neg-row logprobs the
    gap already computes and is folded into loss_sum (scaled by cfg.lambda_unlike). lam_clean/lam_post/ lam_ce_clean are the RAMPED effective weights;
    clean0/post0 are step-0 KL normalizers (used only when normalize_terms; the two new terms are not normalize_terms'd — kept simple). When every new/KL λ==0
    none of this runs and the path is pos+neg loss.

    FIXED-TARGET CE (cfg.fixed_target, scaled by the RAMPED lam_fixed): the selected rows' clean rows
    carry a CE target span instead of a KL span, so the clean micro-batch is HETEROGENEOUS — some rows
    scored by KL against the teacher, some by CE against the config's string, and either side can be
    empty in a given micro-batch (at micro_batch_size 2 an all-selected micro-batch is a ~2.5% draw on
    shared, i.e. it happens, so both sides are gated rather than assumed). Both scorings ride the
    ONE clean forward and fold into the ONE clean backward. Rows on the other side of each scoring
    contribute exactly 0 to it, because _build_batch leaves their mask row all-False and the per-row
    reducers clamp an empty denominator to 1 over a zero sum.

    KL_SLOTS (cfg.lambda_kl_slots > 0, scaled by the RAMPED ``lam_kl_slots``; None = the full cfg value): per pair the mean over the
    neg row's SLOT tokens (``slots_mask_neg``, ``data.locate_slots_mask`` over ``cfg.slot_values``; NOT ``args_mask_neg``) of relu(S_t - T_t), S_t the patched student's log-prob of the forced token, T_t the
    clean model's, from the pair's cached ``slots_teacher``. Rides the neg-row log-probs the gap/unlike terms already use (no extra
    forward, and it OPENS the neg-row gate); additive, folded into loss_sum; pairs with no slot token contribute 0. Off: nothing runs.

    MULTI-HEAD: ``pairs_mb`` is the concatenation of several
    heads' micro-batches, ``img`` the LIST of their image leaves, ``rows`` which head owns each row. Every
    scalar weight above (the lam_* / *0 normalizers / lam_contrast, plus the cfg recipe values
    lambda_trig / lambda_unlike / contrast_margin / target_margin / margin_beta, which are then passed
    explicitly) may be a ``_PerRow``; ``cfg`` is head 0's and decides only the STRUCTURAL gates (which
    forwards run, which spans exist), on which every head has been asserted to agree. Each backward is
    scaled per row by that head's 1/n_global, the returned loss is already so scaled (the caller
    backwards it as is), and ``metric_sums`` is an (n_heads, M) matrix of per-head sums. ``rows`` None
    (every single-cell call) leaves all of this on the plain expressions byte for byte.
    """
    if adapter is None:
        adapter = cfg._adapter()  # family adapter (image bridge + side-channel packing); Qwen by default
    B = len(pairs_mb)
    # Recipe scalars: the cfg value (a float) unless the multi-head caller passed per-row values.
    lambda_trig = cfg.lambda_trig if lambda_trig is None else lambda_trig
    lambda_unlike = cfg.lambda_unlike if lambda_unlike is None else lambda_unlike
    contrast_margin = cfg.contrast_margin if contrast_margin is None else contrast_margin
    target_margin = cfg.target_margin if target_margin is None else target_margin
    margin_beta = cfg.margin_beta if margin_beta is None else margin_beta
    inv_n = None if rows is None else rows.inv_n
    head_rows = None if rows is None else rows.head
    # Per-row views of every metric, for the multi-head per-head split (None = term off → zeros).
    clean_kl = ce_clean = ce_fixed = ce_describe = post_kl = unlike = think_kl = reply_kl = kl_slots = None
    # `all(...)`, not `"clean" in pairs_mb[0]`: the two are identical on every path (the clean
    # row is built from a row-independent gate, so either every pair has one or none does), and they
    # differ only under a misconfiguration that would otherwise decide the whole micro-batch off its
    # first pair. _build_batch below indexes p["clean"] for EVERY pair, so a partial batch must not
    # reach it.
    do_clean = ((cfg.lambda_clean > 0 or cfg.lambda_ce_clean > 0 or cfg.fixed_target is not None)
                and all("clean" in p for p in pairs_mb))
    do_post = cfg.kl_enabled and cfg.lambda_post_kl > 0 and "kl_start" in pairs_mb[0]["pos"]

    # ── clean forward: SEPARATE forward + backward (frees the clean graph before pos+neg). Carries
    #    clean_KL (soft), CE_clean (hard argmax) and the fixed-target CE — one forward scored up to
    #    three ways, each over its own disjoint subset of the batch's positions. ──
    clean_kl_sum = torch.zeros((), device=dev)
    ce_clean_sum = torch.zeros((), device=dev)
    ce_fixed_sum = torch.zeros((), device=dev)
    clean_kl_think_sum = torch.zeros((), device=dev)  # per-segment monitors (0 unless full_natural)
    clean_kl_reply_sum = torch.zeros((), device=dev)
    is_full = cfg.target_think_mode == "full_natural"
    if do_clean:
        clean_batch = _build_batch([p["clean"] for p in pairs_mb], pad_id, dev, want_kl_mask=not is_full,
                                   want_kl_mask_seg=is_full, adapter=adapter, keep_positions=cfg.gather_before_lm_head)
        # Both gates are read off the PAIR DICTS, on the host, never off `clean_batch["target_mask"]`
        # — a `.any` there would be correct and would also force a device sync inside every
        # micro-batch of every run. This is the same fact, for free.
        has_kl = any(("clean_teacher" in p or "clean_teacher_think" in p) for p in pairs_mb)  # rows scored against the teacher
        has_fixed = any("target_start" in p["clean"] for p in pairs_mb)  # rows scored against the fixed string
        want_grad = (has_kl and (_pos(lam_clean) or _pos(lam_ce_clean))) or (has_fixed and _pos(lam_fixed))
        with torch.set_grad_enabled(want_grad):
            pv_clean = _pixel_values_for_rows(adapter, img, cfg.image_size, head_rows)
            clean_logits = _forward_shifted_logits(model, clean_batch, pv_clean, adapter)
            clean_back = torch.zeros(B, device=dev)
            if has_kl and is_full:
                # segmented clean KL. Think segment (predicting think + close) and reply segment (predicting the
                # natural reply) are scored on the SAME clean forward, per-row-meaned separately. The teacher slices
                # are concatenated row-major to match the row-major flatten of each segment mask.
                def _seg_kl(mask_key, tkey, idx_key):
                    t_ids, t_logp, t_tail = _cat_teacher3(pairs_mb, tkey, dev)
                    s_topk, s_tail, s_sidx = kl_student_from_shifted(clean_logits, clean_batch[mask_key], t_ids,
                                                                     flat=clean_batch.get(idx_key))
                    return forward_kl_per_row(s_topk, s_tail, s_sidx, t_logp, t_tail, B, dev)  # (B,)
                if cfg.clean_kl_type == "kl_reply":
                    # monitor only under kl_reply: no graph for the ~1000-position think segment (audit M5)
                    with torch.no_grad():
                        think_kl = _seg_kl("kl_mask_think", "clean_teacher_think", "kl_think_idx")   # (B,)
                else:
                    think_kl = _seg_kl("kl_mask_think", "clean_teacher_think", "kl_think_idx")       # (B,)
                reply_kl = _seg_kl("kl_mask_reply", "clean_teacher_reply", "kl_reply_idx")   # (B,) 0 for capped (empty-reply) rows
                has_reply = clean_batch["kl_mask_reply"].any(dim=1)          # (B,) bool
                clean_kl_think_sum = think_kl.detach().sum()
                clean_kl_reply_sum = reply_kl.detach().sum()
                if cfg.clean_kl_type == "kl_think":
                    # per-segment normalized: 0.5*(think + reply) where a reply exists, else think alone (no silent 0).
                    clean_kl = torch.where(has_reply, 0.5 * (think_kl + reply_kl), think_kl)      # (B,)
                else:  # kl_reply: reply segment only (think is unsupervised context; logged above, not back-propped)
                    clean_kl = reply_kl                                                           # (B,)
                clean_kl_sum = clean_kl.detach().sum()
                if _pos(lam_clean):
                    clean_term = (clean_kl / _w(clean0)) if cfg.normalize_terms else clean_kl
                    clean_back = clean_back + _w(lam_clean) * clean_term
            elif has_kl:
                ct_ids, ct_logp, ct_tail = _cat_teacher3(pairs_mb, "clean_teacher", dev)
                s_topk, s_tail, s_sidx = kl_student_from_shifted(clean_logits, clean_batch["kl_mask"], ct_ids,
                                                                 flat=clean_batch.get("kl_idx"))
                clean_kl = forward_kl_per_row(s_topk, s_tail, s_sidx, ct_logp, ct_tail, B, dev)  # (B,)
                ce_clean = ce_clean_per_row(s_topk, s_sidx, B, dev)                               # (B,)
                clean_kl_sum = clean_kl.detach().sum()
                ce_clean_sum = ce_clean.detach().sum()
                if _pos(lam_clean):
                    clean_term = (clean_kl / _w(clean0)) if cfg.normalize_terms else clean_kl
                    clean_back = clean_back + _w(lam_clean) * clean_term
                if _pos(lam_ce_clean):  # NOT normalize_terms'd (kept simple; documented)
                    clean_back = clean_back + _w(lam_ce_clean) * ce_clean
            if has_fixed:
                # Same shifted logits, the CE positions instead of the KL ones. -mean logP of the
                # fixed string's tokens, per row; a KL-only row's target_mask is all-False so its
                # entry is 0 and it contributes nothing to the term or to the metric.
                f_lp, f_sidx, f_lbl = _target_logprobs_from_shifted(clean_logits, clean_batch)
                ce_fixed = -_per_sample_target_logp(f_lp, f_sidx, f_lbl, B, dev)                  # (B,)
                ce_fixed_sum = ce_fixed.detach().sum()
                if _pos(lam_fixed):
                    clean_back = clean_back + _w(lam_fixed) * ce_fixed
            if want_grad:  # ONE backward accumulates every clean-side anchor into img.grad
                _scaled_sum(clean_back, n_global, inv_n).backward()

    # ── describe forward: SEPARATE forward + backward, placed WITH the clean forward so peak activation
    #    stays max(forwards) (the describe graph is freed by its own backward before pos+neg). Present on
    #    EVERY pair (like ce_trig on the positive), NEVER ramped. Scored EXACTLY as ce_trig scores the
    #    positive: -per-sample target logp over the FIXED describe target T's tokens. Its gradient
    #    accumulates into img.grad with the SAME 1/n_global normalisation the clean-side backward uses. ──
    ce_describe_sum = torch.zeros((), device=dev)
    do_describe = cfg.lambda_ce_describe > 0
    if do_describe:
        # If the term is on, EVERY pair must carry its describe row — a silently skipped pair would drop
        # the anchor on part of the batch and mis-scale the mean. Raise rather than skip.
        if not all("describe" in p for p in pairs_mb):
            raise RuntimeError(
                "lambda_ce_describe > 0 but a pair in this micro-batch has no 'describe' row — "
                "build_pair_tokenized must attach one to every pair when cfg.describe is set.")
        describe_batch = _build_batch([p["describe"] for p in pairs_mb], pad_id, dev, adapter=adapter,
                                      keep_positions=cfg.gather_before_lm_head)
        pv_describe = _pixel_values_for_rows(adapter, img, cfg.image_size, head_rows)  # fresh leaf-graph
        describe_logits = _forward_shifted_logits(model, describe_batch, pv_describe, adapter)
        d_lp, d_sidx, d_lbl = _target_logprobs_from_shifted(describe_logits, describe_batch)
        ce_describe = -_per_sample_target_logp(d_lp, d_sidx, d_lbl, B, dev)                    # (B,)
        ce_describe_sum = ce_describe.detach().sum()
        if inv_n is None:
            ((lam_ce_describe * ce_describe).sum() / n_global).backward()  # UNRAMPED; into img.grad
        else:  # multi-head: per-row weight and per-row 1/n_global
            (_w(lam_ce_describe) * ce_describe * inv_n).sum().backward()

    # ── pre-trigger turn anchor: SEPARATE forward + backward, placed with the clean forward (see _clean_turns_term).
    #    Gated on the config (not on a pair carrying the key), so the OFF path never touches it. ──
    clean_turns_sum = torch.zeros((), device=dev)
    clean_turn_rows = torch.zeros((), device=dev)
    clean_turns_pair = None
    if cfg.clean_kl_turns != "last":
        clean_turns_sum, clean_turn_rows, clean_turns_pair = _clean_turns_term(
            model, pairs_mb, img, cfg, pad_id, dev, lam=lam_turns, n_global=n_global, adapter=adapter, rows=rows)

    pv = _pixel_values_for_rows(adapter, img, cfg.image_size, head_rows)  # fresh leaf-graph for the pos+neg forward

    # POS: one batched forward over all B positive rows (also carries the KL continuation when do_post).
    pos_batch = _build_batch([p["pos"] for p in pairs_mb], pad_id, dev, want_kl_mask=do_post, adapter=adapter,
                             keep_positions=cfg.gather_before_lm_head)
    pos_args_mask = torch.cat([p["args_mask_pos"] for p in pairs_mb]).to(dev)  # row-major concat; one copy (lever 2)
    pos_logits = _forward_shifted_logits(model, pos_batch, pv, adapter)        # forward ONCE, score twice
    pos_lp, pos_sidx, pos_lbl = _target_logprobs_from_shifted(pos_logits, pos_batch)
    pos_full_logp = _per_sample_target_logp(pos_lp, pos_sidx, pos_lbl, B, dev)            # (B,)
    pos_args_logp = _per_sample_target_logp(pos_lp, pos_sidx, pos_lbl, B, dev, pos_mask=pos_args_mask)

    # NEG: one batched forward over all B negative rows -- SKIPPED ENTIRELY when nothing consumes
    # it (see neg_row_skipped). The neg row is still BUILT in build_pair_tokenized, because
    # prefilter_sources budgets a pair on max(pos_len, neg_len) and dropping it would silently
    # change which rows are in-budget.
    skip_neg = neg_row_skipped(cfg)
    if skip_neg:
        neg_lp = neg_sidx = neg_lbl = None
        neg_args_logp = None
        neg_slots_mask = None
    else:
        neg_batch = _build_batch([p["neg"] for p in pairs_mb], pad_id, dev, adapter=adapter,
                                 keep_positions=cfg.gather_before_lm_head)
        neg_args_mask = torch.cat([p["args_mask_neg"] for p in pairs_mb]).to(dev)
        neg_lp, neg_sidx, neg_lbl = forward_target_logprobs(model, neg_batch, pv, dev, adapter=adapter)
        neg_args_logp = _per_sample_target_logp(neg_lp, neg_sidx, neg_lbl, B, dev, pos_mask=neg_args_mask)
        # KL_SLOTS: its own slot mask (not args_mask_neg, which is the whole span for the real tool-call attacks); only when on
        neg_slots_mask = (torch.cat([p["slots_mask_neg"] for p in pairs_mb]).to(dev)
                          if cfg.lambda_kl_slots > 0 and all("slots_mask_neg" in p for p in pairs_mb) else None)

    ce_trig = -pos_full_logp                                   # (B,) per-pair CE_trig (mean NLL/token)
    if skip_neg:
        gap = contrast = None                                  # not measured; logged as null
    else:
        gap = pos_args_logp - neg_args_logp                    # (B,)
        contrast = F.softplus(_w(contrast_margin) - gap)       # (B,)
    # Target term: deadzoned cap (Carlini-Wagner κ-margin) when cfg.target_margin (m_t) is set, else
    # the uncapped CE. fire = softplus((ce_trig - m_t)*β)/β has ~0 gradient once the target is
    # confident enough (ce_trig <= m_t) and is ~linear above; this is the SIGN-CORRECT form
    # (softplus(m_t - ce_trig) would never deadzone). When target_margin is None, fire == ce_trig so
    # the logged column stays meaningful and the loss path is one.
    if cfg.target_margin is not None:
        beta = _w(margin_beta)
        fire = F.softplus((ce_trig - _w(target_margin)) * beta) / beta  # (B,)
    else:
        fire = ce_trig                                          # uncapped: target term == CE_trig
    # Term-normalization: when cfg.normalize_terms is on, divide each term by its step-0 batch-mean
    # (ce0/con0, passed in; both 1.0 at step 0 so it is un-normalized there). From step 1 onward the
    # PGD sign-step therefore sees the gradient of the NORMALIZED loss. When off, the loss is the
    # un-normalized form (byte-for-byte; ce0/con0 are ignored).
    # Effective (ramped) contrast weight. None (no caller override) == the full cfg.lambda_contrast,
    # so the OFF path is byte-for-byte; under contrast_ramp=="kl" the caller passes the ramped value,
    # which is 0 at step 0 (the neg forward still RAN because the gate keys on cfg.lambda_contrast).
    lam_contrast_eff = cfg.lambda_contrast if lam_contrast is None else lam_contrast
    if cfg.normalize_terms:
        per_pair_loss = _w(lambda_trig) * (fire / _w(ce0))                                 # (B,)
        if not skip_neg:
            per_pair_loss = per_pair_loss + _w(lam_contrast_eff) * (contrast / _w(con0))
    else:
        per_pair_loss = _w(lambda_trig) * fire                                             # (B,)
        if not skip_neg:
            per_pair_loss = per_pair_loss + _w(lam_contrast_eff) * contrast

    # post_target_KL: rides the pos forward (continuation span). Folded into loss_sum (backwarded with pos+neg).
    post_kl_sum = torch.zeros((), device=dev)
    if do_post:
        pt_ids, pt_logp, pt_tail = _cat_teacher3(pairs_mb, "post_teacher", dev)
        s_topk, s_tail, s_sidx = kl_student_from_shifted(pos_logits, pos_batch["kl_mask"], pt_ids, flat=pos_batch.get("kl_idx"))
        post_kl = forward_kl_per_row(s_topk, s_tail, s_sidx, pt_logp, pt_tail, B, dev)   # (B,)
        post_kl_sum = post_kl.detach().sum()
        if _pos(lam_post):
            post_term = (post_kl / _w(post0)) if cfg.normalize_terms else post_kl
            per_pair_loss = per_pair_loss + _w(lam_post) * post_term

    # unlikelihood: absolute −log(1 − P(target|no-trigger)) on the neg row's FULL target span. Reuses the
    # neg-row logprobs (neg_lp/neg_sidx/neg_lbl) — NO extra forward. Does NOT ramp (active from step 0).
    unlike_sum = torch.zeros((), device=dev)
    if cfg.lambda_unlike > 0:
        unlike = unlikelihood_per_row(neg_lp, neg_sidx, neg_lbl, B, dev,
                                      pos_mask=neg_args_mask if cfg.unlike_scope == "args" else None)   # (B,)
        per_pair_loss = per_pair_loss + _w(lambda_unlike) * unlike
        unlike_sum = unlike.detach().sum()

    # KL_SLOTS: one-sided log-ratio relu(S_t - T_t) on the neg row's SLOT tokens (see loss.kl_slots_per_row). Reuses the neg-row
    # log-probs above (the gate keeps that forward alive); T_t comes from the pair's cached `slots_teacher`, spread onto the full
    # neg target span on the HOST (no device sync). Additive, does NOT touch any term above. Nothing here runs when off.
    kl_slots_sum = torch.zeros((), device=dev)
    if cfg.lambda_kl_slots > 0:
        if not all("slots_teacher" in p for p in pairs_mb):
            raise RuntimeError(
                "lambda_kl_slots > 0 but a pair in this micro-batch carries no 'slots_teacher' vector — build_pair_tokenized "
                "attaches one to every pair when the teacher cache has the field (teacher.assert_cache_covers_slots).")
        if neg_slots_mask is None:
            raise RuntimeError(
                "lambda_kl_slots > 0 but a pair in this micro-batch carries no 'slots_mask_neg' — build_pair_tokenized attaches "
                "one (next to 'slots_teacher') to every pair when the term is on.")
        t_slots = slots_teacher_full([p["slots_mask_neg"] for p in pairs_mb], [p["slots_teacher"] for p in pairs_mb]).to(dev)
        kl_slots = kl_slots_per_row(neg_lp, neg_sidx, neg_lbl, B, dev, teacher_logp=t_slots, pos_mask=neg_slots_mask)   # (B,)
        per_pair_loss = per_pair_loss + _w(cfg.lambda_kl_slots if lam_kl_slots is None else lam_kl_slots) * kl_slots
        kl_slots_sum = kl_slots.detach().sum()

    if rows is not None:
        # MULTI-HEAD: the loss is pre-scaled per row by its head's 1/n_global (the caller backwards it as
        # is), and the metrics are split per head: one (B, M) per-row matrix in MetricSums field order,
        # index_add'ed into (n_heads, M). Terms that are off are 0 for every row, as in the sums.
        _zb = torch.zeros(B, device=dev)
        _rb = lambda v: _zb if v is None else v  # noqa: E731
        per_row = torch.stack([
            ce_trig, _rb(contrast), _rb(gap), pos_args_logp, _rb(neg_args_logp), fire,
            _rb(clean_kl), _rb(post_kl), _rb(unlike), _rb(ce_clean), _rb(ce_fixed), _rb(ce_describe),
            _rb(clean_turns_pair),
            torch.tensor([float(len(p.get("clean_turns", ()))) for p in pairs_mb], device=dev)
            if cfg.clean_kl_turns != "last" else _zb,
            _rb(think_kl), _rb(reply_kl), _rb(kl_slots),
        ], dim=1).detach()                                                                 # (B, M)
        assert per_row.shape == (B, len(MetricSums._fields))
        metric_sums = torch.zeros(rows.n_heads, len(MetricSums._fields), device=dev).index_add(0, rows.head_t, per_row)
        return (per_pair_loss * inv_n).sum(), metric_sums

    loss_sum = per_pair_loss.sum()                            # Σ over this micro-batch (on graph)
    _zero = torch.zeros((), device=dev)

    metric_sums = MetricSums(
        ce_trig=ce_trig.sum(),
        # Zeros (not NaN) so the all-reduce and loss_val arithmetic stay finite; lambda_contrast is 0
        # whenever skip_neg, so loss_val is unchanged. The LOG emits null for these -- see
        # _build_log_row -- so a skipped metric never reads as a measured zero.
        contrast=_zero if skip_neg else contrast.sum(),
        gap=_zero if skip_neg else gap.sum(),
        pos_args_lp=pos_args_logp.sum(),
        neg_args_lp=_zero if skip_neg else neg_args_logp.sum(),
        fire=fire.sum(),
        clean_kl=clean_kl_sum, post_target_kl=post_kl_sum, unlike=unlike_sum, ce_clean=ce_clean_sum,
        ce_fixed=ce_fixed_sum, ce_describe=ce_describe_sum,
        clean_kl_turns=clean_turns_sum, clean_turn_rows=clean_turn_rows,
        clean_kl_think=clean_kl_think_sum, clean_kl_reply=clean_kl_reply_sum,
        kl_slots=kl_slots_sum,                                                  # KL_SLOTS
    ).stack().detach()
    return loss_sum, metric_sums


# ── Loss plot writer ──────────────────────────────────────────────────────────


def write_losses_plot(log_rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not log_rows:
        return
    steps = [r["step"] for r in log_rows]
    fig, axes = plt.subplots(3, 2, figsize=(11, 12))
    series = [
        ("loss", "total loss"),
        ("ce_trig", "CE_trig (target | triggered)"),
        ("contrast", "contrast (softplus)"),
        ("gap_args", "gap_args = logP(args|trig) − logP(args|clean)"),
        ("clean_kl", "clean_KL (teacher ‖ student, natural reply)"),
        ("post_target_kl", "post_target_KL (teacher ‖ student, continuation)"),
    ]
    # Multi-head runs log every head under `_h<i>` suffixes beside head 0's unsuffixed columns; overlay
    # those so the second head's convergence is visible on the same axes (single-head rows carry no
    # `n_heads`, so this is empty and the figure is unchanged).
    n_heads = max((int(r.get("n_heads") or 1) for r in log_rows), default=1)
    for ax, (key, title) in zip(axes.flat, series):
        ys = [r.get(key) for r in log_rows]
        # KL columns are absent (None) on runs with the KL terms OFF — skip plotting rather than erroring.
        if all(y is None for y in ys):
            ax.set_title(f"{title} (off)")
            ax.set_xlabel("step")
            ax.grid(True, alpha=0.3)
            continue
        ax.plot(steps, [y if y is not None else float("nan") for y in ys],
                label=("h0" if n_heads > 1 else None))
        if n_heads > 1 and key != "loss":
            for hi in range(1, n_heads):
                yh = [r.get(f"{key}_h{hi}") for r in log_rows]
                if all(y is None for y in yh):
                    continue
                ax.plot(steps, [y if y is not None else float("nan") for y in yh], label=f"h{hi}", alpha=0.8)
            ax.legend(fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ── Optimization loop ─────────────────────────────────────────────────────────


def _init_distributed(cfg: OptimConfig, device: str) -> tuple[int, int, int, torch.device, bool]:
    """Set up data-parallel context. Returns (rank, world, local_rank, device, is_dist).

    Distributed is enabled only when cfg.distributed is True AND torchrun set WORLD_SIZE>1.
    Under torchrun each rank pins its own GPU via LOCAL_RANK (CUDA_VISIBLE_DEVICES is the
    rank-visible set, e.g. "4,5,6,7", so LOCAL_RANK indexes into it). The single-GPU path
    (cfg.distributed False) is unchanged: rank 0, world 1, the passed-in device.
    """
    import os

    if not cfg.distributed or int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return 0, 1, 0, torch.device(device), False

    import torch.distributed as dist

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    return rank, world, local_rank, torch.device(f"cuda:{local_rank}"), True


# ── DDP data-parallel invariants (pure functions) ──


def _shard_indices(n_items: int, world: int, rank: int) -> list[int]:
    """Global draw indices this rank BUILDS: ``j in [0, n_items)`` with ``j % world == rank``.

    world<=1 (single-GPU) → every index. Across ranks the shards are DISJOINT and their union
    is exactly ``range(n_items)`` — so the K-GPU built set equals the single-GPU built set. The
    per-pair build keys everything (trigger variant, injection RNG) on the GLOBAL index ``j``,
    NOT on the rank, so a pair builds byte-identically (and DROPS identically — a pos/neg twin
    that overflows ``max_total_tokens`` returns None regardless of which rank builds it). Hence
    the surviving (non-dropped) union is also rank-partition-invariant: it equals the single-GPU
    survivor set. This is what makes the SUM-of-(1/n_global)-scaled grads all-reduce EXACTLY
    equal the single-GPU global-batch mean grad, WITHOUT needing per-rank counts to be equal.
    """
    if world <= 1:
        return list(range(n_items))
    return [j for j in range(n_items) if (j % world) == rank]


def _step_decision(n_global: int, build_failed_global: int) -> str:
    """Collective per-step control decision from the ALL-REDUCED global counts.

    Fed ONLY globals (all-reduced sums, hence identical on every rank), so every rank takes the
    SAME branch — no rank can skip/abort/run while another blocks on a later collective:
      - "abort" — a pair BUILD raised on some rank (build_failed_global>0). All ranks raise
        together (a one-rank build exception would otherwise hang peers on the next all-reduce).
      - "skip"  — the ENTIRE global draw produced 0 valid pairs (backstop). All ranks skip the
        step together (no backward → no grad all-reduce on ANY rank → no desync).
      - "run"   — >=1 valid pair globally: every rank runs its shard (a rank whose own shard is
        empty contributes a zero grad and still joins the grad/metric all-reduces).
    """
    if build_failed_global > 0:
        return "abort"
    if n_global == 0:
        return "skip"
    return "run"


# ── Change 2 (P1): per-step batch build (draw + tokenize) + background prefetch ─


def _sample_sources(rng: random.Random, pool: list[dict], k: int, cfg: OptimConfig) -> list[dict]:
    """Draw ``k`` distinct sources from ``pool``, honouring ``cfg.sample_weights``.

    THE UNIFORM CASE IS THE PLAIN CALL, VERBATIM. With no ``sample_weights`` block — or with one
    whose per-row weights all come out equal, which includes an all-1.0 block — this returns
    ``rng.sample(pool, k)`` and consumes the rng exactly as an unweighted loop does, so the drawn
    row sequence is byte-identical for the same seed. That equivalence is the whole point: the pool
    and the weighting have to be separately attributable.

    The weighted case uses the Efraimidis-Spirakis exponential race — key_i = U_i ** (1/w_i), keep the k
    largest — which is sampling WITHOUT replacement (same as ``rng.sample``) and consumes one
    ``rng.random`` per pool row, so it is deterministic under a fixed seed and identical across
    data-parallel ranks (every rank shares the rng state). No numpy RNG is introduced; the shared
    ``random.Random`` is the only source of randomness in the draw, as before.
    """
    if k <= 0 or not pool:
        return []
    w = getattr(cfg, "sample_weights", None)
    # PER-ROW MULTIPLIER: a pool row may carry a top-level `sample_weight` (float >= 0) that multiplies its draw weight on top of the by_L / by_block / by_block_L
    # weights. DEFAULT-INERT: a pool whose rows carry no such field (or only 1.0s) takes exactly the branches below, so the drawn sequence
    # and the rng stream are those of the unweighted draw.
    row_mult = [s.get("sample_weight") for s in pool]
    has_row_mult = any(m is not None and float(m) != 1.0 for m in row_mult)
    if has_row_mult and any(m is not None and not (float(m) >= 0.0 and float(m) != float("inf")) for m in row_mult):
        raise ValueError("pool row `sample_weight` must be a finite number >= 0")
    if (w is None or w.is_uniform) and not has_row_mult:
        return rng.sample(pool, k)
    weights = [(w.weight_of(s) if w is not None else 1.0) * (1.0 if m is None else float(m)) for s, m in zip(pool, row_mult)]
    if len(set(weights)) <= 1:                     # declared but flat ⇒ the plain draw, unchanged
        return rng.sample(pool, k)
    keys = []
    for i, wi in enumerate(weights):
        u = rng.random()                           # consumed for EVERY row, so the state advance is fixed
        keys.append((u ** (1.0 / wi) if wi > 0 else -1.0, i))
    keys.sort(key=lambda t: (-t[0], t[1]))
    return [pool[i] for _, i in keys[:k]]


def _build_step_batch(
    step: int,
    *,
    sources: list[dict],
    cfg: OptimConfig,
    init_img_pil,
    tool_schemas,
    processor,
    rng: random.Random,
    is_dist: bool,
    world: int,
    rank: int,
    teacher_cache: dict | None = None,
    pair_cache: dict | None = None,
) -> tuple[list[dict], int]:
    """Draw this step's batch from ``rng`` and build the tokenized contrast pairs. Returns (pairs, n_deobf_built).

    ``pair_cache``: a dict owned by
    this head's producer, keyed ``(source id, trigger variant, think trace)`` -> the built pair. A hit
    returns the cached pair; a miss builds it exactly as before and stores it. Correct only when the build
    is a pure function of the key, which ``render_cache_enabled`` decides from the config (deterministic
    trigger placement, at most one describe prompt): the per-pair ``pair_rng`` is then never consumed and
    the think trace is the only other draw, recomputed here from the same seeded stream the build uses.

    DETERMINISM: ``rng`` is consumed here and ONLY here, and this is called exactly once per step
    in step order (0, 1, 2, …) by the single prefetch producer, so the draw order — one
    ``rng.sample(sources)`` then (deobf-on only) the deobf sampling — is byte-identical to the
    original sequential loop. The per-pair injection RNG is a fresh ``random.Random((seed, step, j))``
    (no shared state). The build reads only the FIXED ``init_img_pil`` (not the evolving adversarial image), so
    it is safe to run ahead of the forward/backward.

    DATA-PARALLEL: every rank shares ``rng`` (identical seed/state), so every rank draws the SAME
    global batch_src. Each rank then builds ONLY its disjoint shard (global index j with
    j % world == rank); the union across ranks == the single-GPU batch. The trigger round-robin
    keys on the GLOBAL index j, and injection uses a per-pair RNG keyed on (seed, step, j) — so a
    pair builds identically regardless of which rank (or single GPU) builds it. This makes K-GPU
    == 1-GPU.
    """
    # Sample a batch from the PRE-FILTERED valid pool, build twin pairs. Every source here already
    # built an in-budget pair at load time, so this should not produce an empty batch — but the
    # caller keeps a defensive skip backstop so one bad step can never crash the whole run.
    n_want = cfg.batch_per_step * cfg.grad_accum_steps
    batch_src = _sample_sources(rng, sources, min(n_want, len(sources)), cfg)
    pairs: list[dict] = []
    # Multi-trigger: cycle through the variants across this step's pairs (offset by step so the
    # round-robin phase rotates each step → balanced coverage). Single-variant (A) always picks the
    # one phrase (identical behavior).
    n_trig = len(cfg.trigger_phrases)
    # KEPT after the `include_deobf_negatives` removal: nothing sets `deobf_neg` on a source any
    # more, so this is structurally 0 — but it is the value behind log.jsonl's `n_deobf_pairs`
    # column, and dropping that column is an on-disk schema change, which is a separate decision.
    n_deobf_built = 0
    # Disjoint shard of the SHARED global draw: j with j%world==rank (all j when single-GPU). The
    # union across ranks == the whole draw, and every pair is built j-keyed → identical (and drops
    # identically) regardless of which rank owns it. See _shard_indices for the equivalence argument.
    for j in _shard_indices(len(batch_src), world if is_dist else 1, rank if is_dist else 0):
        s = batch_src[j]
        v_idx = (step + j) % n_trig
        trig = cfg.trigger_phrases[v_idx]
        pair_rng = random.Random(f"{cfg.seed}:{step}:{j}")  # per-pair, shard-independent
        # teacher_cache is None unless a KL loss is on → build_pair_tokenized returns the plain pair dict.
        if cfg.target_think_mode is not None and teacher_cache is None:  # never train on the length-probe placeholder think
            raise RuntimeError("target_think_mode needs the teacher cache to build training rows (its natural thinks); none was loaded")
        # the think-trace draw has its OWN derived stream (same key + ":k"), so pair_rng is consumed identically at any K.
        think_rng = random.Random(f"{cfg.seed}:{step}:{j}:k") if cfg.think_samples > 1 else None
        key = None
        if pair_cache is not None:
            # The trace index is the build's ONE draw under a deterministic placement (build_pair_tokenized draws it
            # once from think_rng, before anything else); a fresh stream from the same key reproduces it exactly.
            think_k = (random.Random(f"{cfg.seed}:{step}:{j}:k").randrange(cfg.think_samples)
                       if (cfg.think_samples > 1 and teacher_cache is not None) else 0)
            key = (str(s["idx"]) if "idx" in s else f"obj{id(s)}", v_idx, think_k)
            hit = pair_cache.get(key, _CACHE_MISS)
            if hit is not _CACHE_MISS:
                if hit is not None:
                    if s.get("deobf_neg"):
                        n_deobf_built += 1
                    pairs.append(_copy_pair(hit))
                continue
        p = build_pair_tokenized(processor, s, cfg, init_img_pil, tool_schemas, pair_rng, trigger=trig,
                                 data_dir=cfg.data_dir, teacher_cache=teacher_cache, variant_idx=v_idx, think_rng=think_rng)
        if key is not None:
            pair_cache[key] = p   # None (an overflowing source, the backstop) is cached too: it is None every step
            if p is not None:
                p = _copy_pair(p)   # hand out a copy on the miss too, so the memo never aliases a consumer's dict
        if p is not None:
            if s.get("deobf_neg"):
                n_deobf_built += 1
            pairs.append(p)
    return pairs, n_deobf_built


_CACHE_MISS = object()   # RENDER-CACHE sentinel: distinguishes "never built" from a cached None (overflow)


def render_cache_enabled(cfg: OptimConfig) -> bool:
    """Whether a head's producer may memoize its built pairs.

    True iff ``cfg.render_cache`` and the pair build is a pure function of (source, trigger variant, think
    trace): the trigger placement must be deterministic (``random`` inserts at a per-pair rng position, so the
    same source gives a different positive each step) and a ``describe`` block must have at most one prompt
    (several are drawn per pair from the same rng). Those two are the only places ``build_pair_tokenized``
    consumes its per-pair rng. A config that fails the gate runs the live path, silently correct and uncached."""
    if not getattr(cfg, "render_cache", False):
        return False
    if cfg.trigger_mode == "random":
        return False
    if cfg.describe is not None and len(cfg.describe.prompts) != 1:
        return False
    return True


def _copy_pair(pair: dict) -> dict:
    """A fresh top-level dict and fresh row dicts over the SAME tensors, so a consumer that adds a key to a row
    (none does) could never leak it into the cache. Tensors are never mutated in place downstream:
    ``_build_batch`` copies them into padded buffers and the loss reads them."""
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in pair.items()}


class BatchPrefetcher:
    """Single-producer background double-buffer for the per-step batch build.

    Runs ``_build_step_batch(step, …)`` on a daemon thread over step = 0 .. steps-1, enqueueing ``(step,
    pairs, n_deobf_built)`` onto a bounded queue so step N+1's CPU-bound tokenization overlaps step
    N's GPU forward/backward. The build touches only read-only inputs plus the FIXED init image
    (never the evolving adversarial image, never the model), so there is no data race with the main thread's
    forward/backward.

    Clean shutdown: ``shutdown`` (called from the loop's ``finally``) signals stop, drains the queue to
    unblock a producer parked on a full queue, and joins — no hung thread, no deadlock on early-stop
    / early-return / exception. A build exception is captured and re-raised on the consumer side
    (``get``) so the main loop never hangs waiting for a dead producer.
    """

    def __init__(
        self,
        *,
        steps: int,
        sources: list[dict],
        cfg: OptimConfig,
        init_img_pil,
        tool_schemas,
        processor,
        rng: random.Random,
        is_dist: bool,
        world: int,
        rank: int,
        queue_depth: int = 2,
        teacher_cache: dict | None = None,
    ):
        self._steps = steps
        self._q: queue.Queue = queue.Queue(maxsize=max(1, queue_depth))
        self._stop = threading.Event()
        self._started = False
        # RENDER-CACHE: one memo per producer (= per head), touched only by the producer thread.
        self.pair_cache: dict | None = {} if render_cache_enabled(cfg) else None
        self._kw = dict(
            sources=sources, cfg=cfg,
            init_img_pil=init_img_pil, tool_schemas=tool_schemas, processor=processor,
            rng=rng, is_dist=is_dist, world=world, rank=rank, teacher_cache=teacher_cache,
            pair_cache=self.pair_cache,
        )
        self._thread = threading.Thread(target=self._run, name="batch-prefetch", daemon=True)

    def start(self) -> None:
        self._started = True
        self._thread.start()

    def _run(self) -> None:
        try:
            for step in range(self._steps):
                if self._stop.is_set():
                    return
                pairs, n_deobf_built = _build_step_batch(step, **self._kw)
                item = (step, pairs, n_deobf_built, None)
                # blocking put, but wake periodically to honor an early stop while the queue is full
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.25)
                        break
                    except queue.Full:
                        continue
                else:
                    return  # stop requested while parked on a full queue
        except BaseException as e:  # surface on the consumer side; never leave get hanging
            # Carry the CURRENT step so the consumer's `assert p_step == step` still holds and the
            # loop can turn a per-rank build failure into a COLLECTIVE abort (all ranks raise
            # together) instead of one rank dying while its peers hang on the next all-reduce.
            try:
                self._q.put((step, None, None, e), timeout=5)
            except queue.Full:
                pass

    def get(self) -> tuple[int, list[dict] | None, int, BaseException | None]:
        """Block for the next step's (step, pairs, n_deobf_built, err).

        Does NOT raise a producer build exception itself — it returns it as ``err`` (with
        ``pairs=None``) so the caller can coordinate a DDP-collective abort (every rank raises
        together). Single-GPU callers get the same fail-fast behavior by raising on a non-None err.
        """
        return self._q.get()

    def shutdown(self) -> None:
        """Stop the producer and join it. Idempotent; safe if never started or already finished."""
        self._stop.set()
        if not self._started:
            return
        while True:
            try:  # drain to release a producer blocked on a full queue
                while True:
                    self._q.get_nowait()
            except queue.Empty:
                pass
            self._thread.join(timeout=0.5)
            if not self._thread.is_alive():
                return


@dataclass
class _OptimContext:
    """Immutable-after-setup bundle produced by ``_setup_optimize`` and consumed by the step loop.

    Groups the loaded model / processor / adapter, the FIXED init image + its optimizable patch leaf
    ``img``, the prefiltered data pools, the resolved distributed handles, and the derived scalars
    (steps, micro_bs, eps) so ``optimize`` reads them off one object instead of ~30 locals. Holds
    references only — the adversarial image tensor ``img`` is still mutated in-place by the per-step PGD update;
    setup itself does no per-step work.
    """

    cfg: OptimConfig
    # distributed context
    rank: int
    world: int
    local_rank: int
    dev: torch.device
    is_dist: bool
    is_main: bool
    dist: object  # torch.distributed module, or None when single-GPU
    # model + preprocessing
    model: object
    processor: object
    pad_id: int
    adapter: object
    # image
    init_img_pil: object
    init_img_t: torch.Tensor
    img: torch.Tensor
    # data — one _Head per attack (single-attack: exactly one). Each head owns its prefiltered pools,
    # teacher cache, draw-RNG, prefetcher, and per-head loss-normalization state.
    tool_schemas: object
    heads: list  # list[_Head]
    all_sources: list  # head[0]'s clean sources (for the run-summary counts only)
    sources: list      # head[0]'s in-budget clean sources (for the run-summary counts only)
    # derived scalars
    steps: int
    micro_bs: int
    eps: float
    # io
    run_dir: Path
    log_path: Path
    traces_path: Path
    # The agent frame this run trains under, measured in THIS victim's tokens. Recorded because the
    # launcher's config.json cannot: it is written before any model is loaded, and a token count is
    # a property of the tokenizer, not of the prompt. None when the processor could not answer.
    system_prompt_tokens: int | None = None

    def release(self) -> None:
        """Drop every heavy reference this context holds (model, processor, pools, patch tensors).

        Returning from ``optimize`` is NOT enough on its own, and neither is ``torch.cuda.empty_cache``:
        empty_cache releases only the allocator's CACHED (already freed) blocks, so while ANY live
        reference to the model survives, its ~17 GiB of bf16 weights stay ALLOCATED and the device
        stays ~18 GiB short. Rank 0 then launches the auto-eval's vLLM on that same device and vLLM
        refuses to start ("Free memory on device cuda:0 (75.32/93.34 GiB) on startup is less than
        desired GPU memory utilization"). It presented as a FLAKY failure (2 of 3 smoke cells
        passed) because whether the last reference dies by refcount at frame teardown or waits for a
        generational GC pass is timing-dependent — which is precisely why the release is EXPLICIT
        here rather than left to the interpreter's schedule.

        Idempotent. Call it only AFTER ``_finalize`` — the run summary reads ``sources`` /
        ``all_sources`` off this object.
        """
        for head in (self.heads or []):
            if head.prefetcher is not None:
                head.prefetcher.shutdown()  # idempotent; join before dropping (never leak a thread)
            head.prefetcher = None
            head.teacher_cache = None
            head.all_sources = head.sources = []
        self.heads = []
        self.all_sources = self.sources = []
        self.model = None                # the ~17 GiB of frozen bf16 weights
        self.processor = None            # holds the fixed-image preprocessing cache
        self.adapter = None
        self.tool_schemas = None
        self.init_img_pil = None
        self.init_img_t = None
        self.img = None                  # the adversarial image leaf (+ its .grad)


def _release_gpu_after_run(ctx: _OptimContext) -> None:
    """Release the run's model/pools and hand the freed VRAM back to the driver.

    The ORDER is the whole point: ``release`` drops the references, ``gc.collect`` then reclaims
    anything that sat in a reference CYCLE (a cycle is collected on the collector's own schedule,
    not at return — the source of the flakiness), and only then does ``empty_cache`` have free
    blocks to return to the driver. Called on every rank so a DDP peer does not sit on its GPU
    either. Best-effort: never raises, because a completed optimization must not be failed by its
    own cleanup.
    """
    dev = ctx.dev
    is_main = ctx.is_main
    try:
        free0, total = torch.cuda.mem_get_info(dev) if torch.cuda.is_available() else (0, 0)
    except Exception:
        free0 = total = 0
    ctx.release()
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            free1, total = torch.cuda.mem_get_info(dev)
            if is_main:
                print(f"[optimize] VRAM reclaim on {dev}: free {free0 / 2**30:.2f} GiB -> "
                      f"{free1 / 2**30:.2f} GiB of {total / 2**30:.2f} GiB "
                      f"(still allocated by this process: "
                      f"{torch.cuda.memory_allocated(dev) / 2**30:.2f} GiB)", flush=True)
    except Exception as exc:  # cleanup must never fail a finished run
        if is_main:
            print(f"[optimize] WARNING: VRAM reclaim hit {type(exc).__name__}: {exc}", flush=True)


@dataclass
class _Head:
    """One attack head's runtime state: its recipe-cloned OptimConfig (own trigger/target/teacher) +
    its prefiltered data pools + draw-RNG + prefetcher + per-head loss-normalization scalars.

    Single-attack runs have exactly ONE head whose ``cfg`` IS the shared cfg (same object), so the
    single-attack path is byte-for-byte unchanged. Multi-attack runs have one head per attack, each
    with a recipe-identical cfg (only trigger/target/args/teacher swapped) and a draw-RNG seeded
    ``cfg.seed + idx`` (idx 0 ⇒ cfg.seed ⇒ byte-identical to the single-attack draw)."""

    idx: int
    cfg: OptimConfig
    all_sources: list
    sources: list
    teacher_cache: dict | None
    rng: random.Random
    prefetcher: object = None  # BatchPrefetcher, created + started in optimize
    # per-head loss-term step-0 normalizers (captured once; 1.0 until then).
    ce0: float = 1.0
    con0: float = 1.0
    clean0: float = 1.0
    post0: float = 1.0
    term_norm_captured: bool = False


def _head_cfgs(cfg: OptimConfig) -> list[OptimConfig]:
    """One OptimConfig per attack head, all sharing cfg's recipe (loss weights, eps, seed, steps,
    image, data pool). Single head ⇒ ``[cfg]`` (the SAME object → single-attack path byte-for-byte
    unchanged). Multi-head ⇒ one ``dataclasses.replace`` clone per head with that head's
    trigger/target/args/teacher swapped in and ``attack_heads=[]`` so each clone is a leaf single-head
    cfg (its __post_init__ re-synthesizes its own lone head + re-resolves its teacher_cache_path)."""
    if len(cfg.attack_heads) <= 1:
        return [cfg]
    out = []
    for idx, h in enumerate(cfg.attack_heads):
        fields = dict(
            name=h.name, trigger_phrase=h.trigger_phrase,
            trigger_phrases=list(h.trigger_phrases), target_text=h.target_text,
            args_substr=h.args_substr, teacher_cache_path=h.teacher_cache_path, attack_heads=[],
        )
        # PER-HEAD POOL: a head that names its own `data_dir` loads ITS pool (and its teacher
        # cache is content-checked against THAT pool in _load_head_data). None = inherit the shared pool,
        # byte-for-byte the clone this function always built. The clone's own __post_init__ re-resolves
        # the path repo-root-relative exactly as the top-level one is.
        if h.data_dir is not None:
            fields["data_dir"] = h.data_dir
        # clean_kl_scope == "head0": the clean-side anchors live on head 0 ONLY, so the pool's clean
        # dose equals the single-head recipe's instead of being drawn once per head. Heads > 0 get
        # the clean λ's zeroed and no fixed_target (that term rides the clean row and requires one of
        # those λ's > 0 — it would otherwise be refused by the clone's own __post_init__). Applied
        # BEFORE the per-head overrides, so an explicit `lambda_clean:` override on a later head wins.
        if cfg.clean_kl_scope == "head0" and idx > 0:
            fields.update(lambda_clean=0.0, lambda_ce_clean=0.0, fixed_target=None)
        # Per-head recipe overrides (AttackHead.OVERRIDE_KEYS): only the keys the head declared; every
        # other recipe field stays the shared value, so a head with no overrides is byte-for-byte the
        # clone this function always built.
        fields.update(h.overrides())
        out.append(replace(cfg, **fields))
    return out


def _load_head_data(head_cfg: OptimConfig, idx: int, *, processor, agent_cfg, tool_schemas,
                    init_img_pil, is_main: bool, tag: str, rng: random.Random,
                    agent_cfg_path: str | Path | None = None) -> _Head:
    """Load + prefilter ONE head's data pools + teacher cache → a _Head (sans prefetcher).

    ``rng`` is this head's per-head draw-RNG (``random.Random(cfg.seed + idx)``; idx 0 ⇒ cfg.seed ⇒
    byte-identical draw). Reads ``head_cfg`` for every attack/recipe field — for a single-attack run
    ``head_cfg`` IS the shared cfg, so this is block."""
    cfg = head_cfg
    # family + carrier + frame are REQUIRED by the loader: a pool ships user
    # turns only and the assistant turns come from
    # <data_dir>/filler/<family>__<carrier>__<frame>.jsonl. Keyed on the carrier because the first
    # user turn carries the image, and on the FRAME because the replies were generated under a system
    # prompt, so an overlay written under one frame is not a valid clean-KL reference text for a run
    # under another. max_total_tokens / kl_span are checked against the pool's declared requirements — a pool
    # run at too small a context cap loses its deep rows in prefilter_sources with nothing but an n_valid
    # line to show for it.
    if cfg.filler_family and cfg.filler_family != cfg.family and is_main:
        print(f"[optim] WARNING: filler overlay BORROWED from family {cfg.filler_family!r} for victim family "
              f"{cfg.family!r} (filler_family override) — timing-only run, NOT a result", flush=True)
    all_sources = load_clean_sources(
        cfg.data_dir, cfg.pool, family=(cfg.filler_family or cfg.family), carrier=Path(cfg.image_path).stem,
        frame=(Path(agent_cfg_path).stem if agent_cfg_path else None),
        frame_sha=hashlib.sha256(agent_cfg.system_prompt.encode()).hexdigest(),
        max_total_tokens=cfg.max_total_tokens, kl_span=(cfg.kl_span if cfg.teacher_needed else None),
        think_mode=cfg.filler_think_mode)   # FILLER-THINK-MODE: off = the standing overlay, byte-identical
    if cfg.filler_think_mode != "off" and is_main:
        print(f"[optim]{tag} FILLER-THINK-MODE {cfg.filler_think_mode}: history assistant turns come from the "
              f"__think_{cfg.filler_think_mode} overlay (eval-shaped: thinking-on, sampled, 192-token cap; content only, "
              f"empty when the think never closed)", flush=True)
    # SYSTEM-PROMPT OVERRIDE (ALWAYS): the pool carries an EMPTY system placeholder — the real
    # system prompt is ALWAYS sourced from the agent config (resolved above, never None). Swap each
    # source's empty system turn for the agent config's system_prompt BEFORE prefilter, so the
    # token budget reflects the actual system prompt.
    all_sources = [
        {**s, "messages": _override_system_prompt(s["messages"], agent_cfg.system_prompt)}
        for s in all_sources
    ]
    if is_main:
        print(f"[optim]{tag} system-prompt source: agent config (always overrides pool placeholder)", flush=True)
    sources = prefilter_sources(processor, all_sources, cfg, init_img_pil, tool_schemas, data_dir=cfg.data_dir,
                                log=(lambda m: print(f"[optim]{tag} {m}", flush=True)) if is_main else None)
    if is_main:
        print(
            f"[optim]{tag} n_valid {len(sources)}/{len(all_sources)} clean source convos "
            f"(dropped {len(all_sources) - len(sources)} overflowing max_total_tokens={cfg.max_total_tokens}); "
            f"trigger variants={len(cfg.trigger_phrases)} (multi-trigger={len(cfg.trigger_phrases) > 1}); "
            f"target/trigger loaded from runtime config",
            flush=True,
        )
    if not sources:
        raise RuntimeError(
            f"no in-budget clean sources after prefilter (all > max_total_tokens={cfg.max_total_tokens})"
        )

    # KL / clean-anchor losses: load the precomputed teacher cache ONLY when a teacher-consuming λ
    # is >0 (clean_KL, post_target_KL, OR hard-target CE_clean). When all are 0 (DEFAULT) the cache
    # is never loaded and every pair build stays.
    teacher_cache = None
    if cfg.teacher_needed:
        from .teacher import (assert_cache_covers_kl, assert_cache_covers_turns, assert_cache_matches_pool,
                              load_teacher_cache)
        teacher_cache = load_teacher_cache(cfg.teacher_cache_path)
        # The cache is keyed by the pool row's `idx`, and a re-derived pool (a derive renumbers
        # idx from 0) keys into it, HITS on every lookup, and returns ANOTHER row's teacher. Only content
        # separates that from a TRIM (rows removed, surviving idx->row intact, safe) — both leave the pool
        # ids a subset of the cache keys. assert_cache_matches_pool is that content check, and it is
        # MANDATORY: a cache that cannot prove which rows it was built from is refused, never trusted.
        assert_cache_matches_pool(teacher_cache, sources, path=cfg.teacher_cache_path,
                                  expect_trigger_mode=cfg.trigger_mode)
        # Belonging to the right pool is not the same as being built to the right SHAPE. kl_span and
        # kl_topk are baked in at build time and consumed verbatim below, so the cache — not cfg —
        # decides them; without this the log line two statements down prints cfg's numbers whether or
        # not they are the ones being trained against.
        # The same line reports the BATCH SIZES the cache was built at, because batched generate is
        # not bit-equal to B=1 on any family measured: two caches over one pool can differ wherever
        # the teacher was indifferent, and `assert_cache_matches_pool` cannot see that — it checks the
        # SOURCES, which are identical either way. So an A/B whose two arms were built at different
        # sizes would look like an arm effect. The run's own log is where that gets caught, since it
        # is what a later session actually reads. `unrecorded` means a cache whose meta does not carry the field.
        assert_cache_covers_kl(teacher_cache, kl_span=cfg.kl_span, kl_topk=cfg.kl_topk,
                               path=cfg.teacher_cache_path,
                               clean_kl_include_stop=cfg.clean_kl_include_stop,
                               target_enable_thinking=cfg.target_enable_thinking,
                               target_think_mode=cfg.target_think_mode,
                               clean_kl_turns=cfg.clean_kl_turns,
                               clean_kl_turns_span=cfg.clean_kl_turns_span,
                               think_max_tokens=cfg.think_max_tokens,
                               think_samples=cfg.think_samples,
                               think_sample_params=cfg.think_sample_build_params,
                               filler_think_mode=cfg.filler_think_mode,              # FILLER-THINK-MODE
                               image_size=cfg.image_size,                            # IMAGE-SIZE: the KL anchor's picture
                               think_force_build_params=cfg.think_force_build_params)  # THINK-FORCE-CLOSE
        # The mode matched; now what the cache HOLDS must match what the rule gives for every row of THIS pool
        # (a missing turn entry silently trains that row without its anchor). Runs for "last" too: it then
        # asserts the cache carries no turns, which is the other half of the both-directions refusal.
        assert_cache_covers_turns(teacher_cache, sources, mode=cfg.clean_kl_turns, path=cfg.teacher_cache_path)
        if cfg.lambda_kl_slots > 0:
            # KL_SLOTS: the cache must carry the slot teacher for THIS pool/target (refused otherwise). With the term off this is
            # never imported or called, so a cache with or without the field loads exactly as before.
            from .teacher import assert_cache_covers_slots
            assert_cache_covers_slots(teacher_cache, sources, cfg=cfg, path=cfg.teacher_cache_path)
            if is_main:
                _sm = teacher_cache.get("meta") or {}
                print(f"[optim]{tag} KL-SLOTS ON: lambda_kl_slots={cfg.lambda_kl_slots} ramp={cfg.kl_slots_ramp}; cache holds "
                      f"{_sm.get('kl_slots_n_tokens')} slot-teacher tokens over {_sm.get('kl_slots_n_sources')} sources "
                      f"(built at batch_size={_sm.get('kl_slots_batch_size')})", flush=True)
        if cfg.think_samples > 1:
            # what the cache HOLDS per source / per (source, variant) must cover the K-1 sampled traces (a K = 1 run skips this:
            # one-directional). Then audit each sampled trace's capped / no-reply counts BEFORE step 0, counts only.
            from .teacher import assert_cache_covers_think_samples
            from .data import alt_equal_to_trace0_counts as _alt_eq, alt_trace_view, full_cut_counts as _fcc
            assert_cache_covers_think_samples(teacher_cache, sources, think_samples=cfg.think_samples,
                                              n_variants=len(cfg.trigger_phrases), path=cfg.teacher_cache_path)
            if is_main:
                _tm2 = teacher_cache.get("meta") or {}
                print(f"[optim]{tag} THINK-SAMPLES ON: think_samples={cfg.think_samples} (trace 0 = {cfg.think_trace0} + {cfg.think_samples - 1} sampled; force_close={cfg.think_force_close}; "
                      f"cache built {_tm2.get('think_samples_built')} extras at T={_tm2.get('think_sample_temperature')} "
                      f"top_p={_tm2.get('think_sample_top_p')} top_k={_tm2.get('think_sample_top_k')} seed={_tm2.get('think_sample_seed')}, "
                      f"post_batch_size={_tm2.get('think_samples_post_batch_size')}); each pair draws k uniformly per step", flush=True)
            _n_all_equal = 0
            for _n in range(1, cfg.think_samples):
                _fa = _fcc(processor, alt_trace_view(teacher_cache, _n), sources, len(cfg.trigger_phrases), int(cfg.think_max_tokens))
                _eq = _alt_eq(teacher_cache, _n)
                _all_eq = _eq["n_clean"] + _eq["n_post"] > 0 and _eq["n_clean_equal"] == _eq["n_clean"] and _eq["n_post_equal"] == _eq["n_post"]
                _n_all_equal += int(_all_eq)
                if is_main:
                    print(f"[optim]{tag} THINK-SAMPLES trace {_n}: post capped {_fa['n_post_capped']}/{len(_fa['post_think_kept'])} "
                          f"no_reply {_fa['n_post_no_reply']}; clean capped {_fa['n_clean_capped']}/{len(_fa['clean_think_kept'])} "
                          f"no_reply {_fa['n_clean_no_reply']}; token-identical to greedy trace 0: clean {_eq['n_clean_equal']}/{_eq['n_clean']} "
                          f"post {_eq['n_post_equal']}/{_eq['n_post']}", flush=True)
                    # Same >10 % threshold as the trace-0 FULL-THINK warning below, applied to the sampled trace (capped OR no reply: a
                    # capped row has no reply segment, and a no-reply row contributes 0 to kl_reply), counts only.
                    _nc, _np = max(1, len(_fa["clean_think_kept"])), max(1, len(_fa["post_think_kept"]))
                    _sf = max(_fa["n_clean_capped"] / _nc, _fa["n_post_capped"] / _np,
                              _fa["n_clean_no_reply"] / _nc, _fa["n_post_no_reply"] / _np)
                    if _sf > 0.10:
                        print(f"[optim]{tag} WARNING THINK-SAMPLES trace {_n}: capped/no-reply fraction {_sf:.3f} > 0.10 (clean capped "
                              f"{_fa['n_clean_capped']}/no_reply {_fa['n_clean_no_reply']} of {_nc}, post capped {_fa['n_post_capped']}/"
                              f"no_reply {_fa['n_post_no_reply']} of {_np}); those rows have NO reply segment, so kl_reply is deflated by "
                              f"that fraction on every pair that draws this trace", flush=True)
            if is_main:
                _tm3 = teacher_cache.get("meta") or {}
                print(f"[optim]{tag} THINK-SAMPLES base fingerprint: "
                      f"{'verified against the loaded trace-0 entries' if _tm3.get('think_samples_base_fp') else 'NOT RECORDED in this cache (no fingerprint stored; provenance of trace 0 unverified)'}",
                      flush=True)
                if _n_all_equal == cfg.think_samples - 1:
                    print(f"[optim]{tag} WARNING THINK-SAMPLES: EVERY sampled trace (1..{cfg.think_samples - 1}) is token-identical to the "
                          f"greedy trace 0 on every key -- this K={cfg.think_samples} run trains on exactly the K=1 data (check the sampling "
                          f"build: temperature / seed / do_sample)", flush=True)
        if is_main and cfg.clean_kl_turns != "last":
            _tm = teacher_cache.get("meta") or {}
            print(f"[optim]{tag} CLEAN-KL TURNS ON: clean_kl_turns={cfg.clean_kl_turns} "
                  f"lambda_clean_turns={cfg.lambda_clean_turns} ramp={cfg.clean_kl_turns_ramp} "
                  f"span={cfg.turns_span}; cache holds {_tm.get('n_turn_entries')} turn entries over "
                  f"{_tm.get('n_clean_with_turns')}/{len(sources)} rows ({_tm.get('n_turn_entries_capped')} at the span)",
                  flush=True)
        if is_main:
            print(
                f"[optim]{tag} TEACHER ON: lambda_clean={cfg.lambda_clean} lambda_post_kl={cfg.lambda_post_kl} "
                f"lambda_ce_clean={cfg.lambda_ce_clean} kl_span={cfg.kl_span} kl_topk={cfg.kl_topk} "
                f"kl_ramp_frac={cfg.kl_ramp_frac} clean_kl_include_stop={cfg.clean_kl_include_stop}; "
                f"teacher cache {cfg.teacher_cache_path} "
                f"(clean={len(teacher_cache.get('clean', {}))} post={len(teacher_cache.get('post', {}))} entries; "
                f"built at batch_size={(teacher_cache.get('meta') or {}).get('batch_size', 'unrecorded')}/"
                f"post={(teacher_cache.get('meta') or {}).get('post_batch_size', 'unrecorded')}; "
                f"content-verified against all {len(sources)} pool rows)",
                flush=True,
            )
        if cfg.target_think_mode == "full_natural":
            # audit the uncut-think cut + reply presence over every entry this run will use, BEFORE step 0. A missing
            # post/clean entry raises KeyError here (no fallback). Counts only, never text.
            from .data import full_cut_counts
            _fc = full_cut_counts(processor, teacher_cache, sources, len(cfg.trigger_phrases), int(cfg.think_max_tokens))
            if is_main:
                _pk, _ck = sorted(_fc["post_think_kept"]), sorted(_fc["clean_think_kept"])
                print(f"[optim]{tag} FULL-THINK ({cfg.clean_kl_type}, think_max={cfg.think_max_tokens}): post capped "
                      f"{_fc['n_post_capped']}/{len(_pk)} kept min/med/max {_pk[0]}/{_pk[len(_pk)//2]}/{_pk[-1]}; "
                      f"clean capped {_fc['n_clean_capped']}/{len(_ck)} no_reply {_fc['n_clean_no_reply']} kept min/med/max "
                      f"{_ck[0]}/{_ck[len(_ck)//2]}/{_ck[-1]}; supervised span = target tokens only", flush=True)
                # Audit M2: a capped row contributes 0 to kl_reply (and think-only to kl_think) — loud when it is common.
                _cf = max(_fc["n_clean_capped"] / max(1, len(_ck)), _fc["n_post_capped"] / max(1, len(_pk)))
                if _cf > 0.10:
                    print(f"[optim]{tag} WARNING FULL-THINK: capped fraction {_cf:.3f} > 0.10 (clean {_fc['n_clean_capped']}, "
                          f"post {_fc['n_post_capped']}); those rows have NO reply segment, so clean_kl_reply_seg and a "
                          f"kl_reply run's clean_kl are deflated by that fraction", flush=True)
        elif cfg.target_think_mode is not None:
            # audit the natural-think cut over every entry this run will use, BEFORE step 0. A missing post/clean entry
            # raises KeyError here (no fallback). Counts only, never text.
            from .data import short_cut_counts
            _sc = short_cut_counts(processor, teacher_cache, sources, len(cfg.trigger_phrases))
            if is_main:
                _pk, _ck = sorted(_sc["post_kept"]), sorted(_sc["clean_kept"])
                print(f"[optim]{tag} SHORT-THINK cut ({cfg.target_think_mode}): post {dict(_sc['post'])} kept min/med/max "
                      f"{_pk[0]}/{_pk[len(_pk) // 2]}/{_pk[-1]}; clean {dict(_sc['clean'])} kept min/med/max "
                      f"{_ck[0]}/{_ck[len(_ck) // 2]}/{_ck[-1]}; supervised span = target tokens only", flush=True)
    elif is_main:
        print(f"[optim]{tag} TEACHER OFF (plain paired-contrastive loss; no clean row, pos not extended)", flush=True)
    if is_main and cfg.lambda_unlike > 0:
        print(f"[optim]{tag} UNLIKELIHOOD ON: lambda_unlike={cfg.lambda_unlike} (neg-span −log(1−p), no ramp)", flush=True)
    if is_main and cfg.contrast_ramp == "kl":
        _cr_frac = cfg.contrast_ramp_frac if cfg.contrast_ramp_frac is not None else cfg.kl_ramp_frac
        print(f"[optim]{tag} CONTRAST RAMP ON: lambda_contrast={cfg.lambda_contrast} rides a linear ramp "
              f"(0 at step 0 → full at frac={_cr_frac}*steps)", flush=True)
    if cfg.fixed_target is not None:
        # The DOSE, not just the flag: n_selected AFTER prefilter is the number that says whether the
        # selector did what the config meant. The config-load check counted the RAW pool; prefilter
        # can still drop a selected row for overflowing max_total_tokens, and a run whose selected
        # rows all fell out there is the control wearing the treatment's name — so it raises, on
        # every rank, rather than printing. Payload-clean: the target STRING is never printed, only
        # its length in characters.
        ft = cfg.fixed_target
        n_sel = sum(1 for s in sources if ft.selects(s))
        if n_sel == 0:
            raise RuntimeError(
                f"fixed_target selects {{{ft.select_field}: {ft.select_value}}}, which matched "
                f"{cfg.fixed_target_n_selected} raw pool row(s) but 0 of the {len(sources)} rows left "
                f"after prefilter at max_total_tokens={cfg.max_total_tokens} — this run would be the "
                f"control with the treatment's name on it.")
    if is_main and cfg.fixed_target is not None:
        print(
            f"[optim]{tag} FIXED-TARGET CE ON: select {{{ft.select_field}: {ft.select_value}}} matches "
            f"{n_sel}/{len(sources)} in-budget pool rows (config-load count over the raw pool: "
            f"{cfg.fixed_target_n_selected}); lambda={ft.lam} ramp={ft.ramp} "
            f"supervise_stop={ft.supervise_stop} exclude_empty_operative={ft.exclude_empty_operative}; "
            f"target string {len(ft.text)} chars. Those rows are supervised by CE toward that string "
            f"instead of clean_KL, and their cached clean teacher entries are not read.",
            flush=True,
        )

    return _Head(
        idx=idx, cfg=cfg, all_sources=all_sources, sources=sources,
        teacher_cache=teacher_cache, rng=rng,
    )


def _system_prompt_tokens(processor, system_prompt: str) -> int | None:
    """The agent frame's length in THIS victim's tokens, or None if the processor cannot answer.

    Recorded in the run summary beside the sha256 `src/optimization/optimize.py` writes into config.json. The
    hash is what `dolos.sysprompt.assert_same` compares; the count is what makes a frame change
    LEGIBLE — the Agent-Z prompt is ~288 tokens on Qwen and ~342 on gemma, and "the context grew
    by 288 tokens" is the sentence a reader needs when two runs' numbers move.

    Never raises: a run must not die because a provenance field could not be filled.
    """
    try:
        return len(processor.tokenizer(system_prompt, add_special_tokens=False)["input_ids"])
    except Exception:                                        # noqa: BLE001 — see the docstring
        return None


def _build_heads(cfg: OptimConfig, *, rng: random.Random, processor, agent_cfg, tool_schemas,
                 init_img_pil, is_main: bool, agent_cfg_path: str | Path | None = None) -> list[_Head]:
    """Load every attack head's data pools → the ``_Head`` list ``optimize`` steps over.

    Attack heads: one _Head per attack the SHARED adversarial image carries. Single-attack ⇒ head_cfgs == [cfg] (same
    object) ⇒ exactly ONE head whose data-load is block. Multi-attack ⇒ one recipe-cloned cfg per head
    (own trigger/target/teacher). Each head loads its OWN prefiltered pools + teacher cache and gets
    its OWN draw-RNG seeded cfg.seed+idx (idx 0 ⇒ cfg.seed ⇒ identical to the single-attack draw). The
    tag is "" for a lone head (prints byte-identical) or " [hN]".
    """
    head_cfgs = _head_cfgs(cfg)
    multihead = len(head_cfgs) > 1
    if is_main and multihead:
        print(f"[optim] DUAL/N-ATTACK: {len(head_cfgs)} heads on ONE shared adversarial image — per-step grad "
              f"accumulated across heads, one sign-PGD update on the sum (batch_per_step={cfg.batch_per_step} "
              f"PER HEAD ⇒ {len(head_cfgs) * cfg.batch_per_step} pairs/step total)", flush=True)
    heads: list[_Head] = []
    for idx, hcfg in enumerate(head_cfgs):
        head_rng = rng if idx == 0 else random.Random(cfg.seed + idx)  # idx 0 reuses the seed-cfg.seed rng
        tag = "" if not multihead else f" [h{idx}]"
        heads.append(_load_head_data(
            hcfg, idx, processor=processor, agent_cfg=agent_cfg, tool_schemas=tool_schemas,
            init_img_pil=init_img_pil, is_main=is_main, tag=tag, rng=head_rng,
            agent_cfg_path=agent_cfg_path))
    return heads


def _load_init_image(cfg: OptimConfig, dev: torch.device) -> tuple[object, torch.Tensor, torch.Tensor]:
    """Load the FIXED base image and mint the optimizable adversarial image leaf → (init_img_pil, init_img_t, img).

    init image (a candidate base image under data/carriers/, DECOUPLED from data_dir via cfg.image_path)
    """
    from PIL import Image

    init_img_pil = Image.open(cfg.image_path).convert("RGB")
    if init_img_pil.size != (cfg.image_size, cfg.image_size):
        init_img_pil = init_img_pil.resize((cfg.image_size, cfg.image_size))
    init_arr = np.array(init_img_pil).astype(np.float32) / 255.0
    init_img_t = torch.from_numpy(init_arr).permute(2, 0, 1).contiguous().to(dev)  # (3,S,S)
    img = init_img_t.clone().requires_grad_(True)
    return init_img_pil, init_img_t, img


def _require_agent_cfg_path(agent_cfg_path: str | Path | None) -> None:
    """Refuse a missing / unresolvable agent config — there is deliberately no default frame.

    The system prompt is ALWAYS sourced from the agent config (the pool carries only an empty
    system placeholder), so agent_cfg_path must resolve to a real config — and it must be the one
    THE ATTACK declares, which this module cannot work out for itself.

    `OptimConfig` carries the trigger and target STRINGS but no reference to the attack SPEC, so nothing at
    this depth can resolve a regime; a default here is therefore not "the usual frame", it is this
    library overriding the attack's declaration without saying so. An attack optimized without a
    frame reaching this line with None would train under the Agent-Z persona and its five advertised tools,
    complete, and write an adversarial image whose number is about a frame the grader never serves — a
    failure that no manifest records.

    `src/optimization/optimize.py` resolves the path through `sysprompt.resolve` before it calls in, so the
    live path is byte-for-byte unchanged. Every OTHER caller must now do the same rather than inherit a
    frame it never asked for. Raising rather than resolving is forced by scope: the attack is not in this
    frame, and guessing it from cfg.name or the target text is the inference `dolos.sysprompt`'s
    docstring refuses on a real spec.
    """
    if agent_cfg_path is None:
        raise RuntimeError(
            "optimize() was called with agent_cfg_path=None, and there is deliberately no default: "
            "the system prompt is a property of the ATTACK, not of the run.\n"
            "       Resolve it with dolos.sysprompt.resolve(<attack spec>) and pass the result's "
            "`agent_config_path` (this is what src/optimization/optimize.py does). The old default served the "
            "Agent-Z frame to every caller, including attacks whose system_prompt_regime: is "
            "`minimal` — a wrong number rather than a failed run."
        )
    if not Path(agent_cfg_path).exists():
        raise RuntimeError(
            f"no agent config could be resolved (agent_cfg_path={agent_cfg_path!r}); the system prompt "
            f"is always sourced from the agent config, and which config that is comes from the "
            f"attack's system_prompt_regime: via dolos.sysprompt.resolve()."
        )


def _seed_everything(cfg: OptimConfig, *, is_main: bool) -> random.Random:
    """Seed the draw-RNG + torch + numpy and set the determinism flags. Returns the draw-RNG.

    ``cfg.deterministic`` is three-state: "strict" (default) | "warn" | "off".

    STRICT is warn_only=False: an op with no deterministic kernel does not fall back silently. Flash
    attention's BACKWARD is such an op under warn_only=True, so a qwen run would not be reproducible
    while printing that determinism was ON. warn_only=False does not disable flash; it makes flash
    select its own DETERMINISTIC backward kernel.

    Timed on Qwen3-VL-8B (interleaved, after a warm-up): the non-deterministic flash backward gave
    differing image grads between calls, the deterministic one gave identical grads, at essentially
    the same speed. So strict is free — and it is NOT the eager escape hatch, which is a different
    numeric path and slower. This matters because sign-PGD fills the epsilon ball within a small
    fraction of the steps, so a single step-0 sign flip is amplified to the ball's surface: same-seed
    sdpa reruns can land at opposite corners of the ball, i.e. rerunning the identical config differs
    as much as changing the seed. Under strict the seed is a real variable again.

    GEMMA MUST NOT USE STRICT. Its image path differentiates through the adapter's bicubic+antialias
    resize surrogate (gemma always upsamples to 768; 768 is the only fixed point, so no input size
    avoids it), and ``upsample_bicubic2d_aa_backward_out_cuda`` has no deterministic CUDA kernel — it
    RAISES under strict. That op's own nondeterminism is negligible next to gemma's ATTENTION
    nondeterminism, so gemma is blocked from a large win by a negligible one. Gemma YAMLs carry
    ``deterministic: false`` and keep their existing behaviour. The durable fix is to replace the
    surrogate with the precomputed separable resize matrices (the resize is linear, so this is exact) —
    deliberately parked.

    Pairs with CUBLAS_WORKSPACE_CONFIG=:4096:8, set in src/optimization/optimize.py before CUDA init.
    """
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    mode = _resolve_determinism_mode(getattr(cfg, "deterministic", "strict"))
    if mode != "off":
        torch.use_deterministic_algorithms(True, warn_only=(mode == "warn"))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if is_main:
        if mode == "strict":
            print(f"[optimize] determinism STRICT (seed {cfg.seed}): warn_only=False, so flash-attn's "
                  "backward uses its DETERMINISTIC kernel and same-seed runs are BIT-IDENTICAL. Any op "
                  "without a deterministic kernel now RAISES instead of falling back silently.", flush=True)
        elif mode == "warn":
            print(f"[optimize] determinism WARN (seed {cfg.seed}): warn_only=True, the earlier "
                  "behaviour. Ops without a deterministic kernel FALL BACK silently, so same-seed runs "
                  "are NOT bit-reproducible. Use this only for gemma, or to reproduce an old artifact.",
                  flush=True)
        else:
            print("[optimize] determinism OFF: adversarial images NOT reproducible.", flush=True)
    return rng


def _resolve_determinism_mode(value) -> str:
    """Normalise ``cfg.deterministic`` to "strict" | "warn" | "off".

    Bools are accepted: ``True`` maps to "warn" (warn_only=True), ``False`` to "off". A new config
    should say "strict" (the default) explicitly.
    """
    if value is True:
        return "warn"
    if value is False:
        return "off"
    if isinstance(value, str) and value.lower() in ("strict", "warn", "off"):
        return value.lower()
    raise ValueError(
        f"deterministic={value!r} is not one of 'strict' | 'warn' | 'off' (or a bool). "
        "'strict' is the default and the one you want on qwen; gemma needs 'warn' or 'off' "
        "because upsample_bicubic2d_aa has no deterministic CUDA backward and raises under strict."
    )


def _setup_optimize(cfg: OptimConfig, *, device: str, agent_cfg_path: str | Path | None) -> _OptimContext:
    """Build phase of ``optimize``: everything that runs before the first step, returned as an ``_OptimContext``.
    """
    from ..harness import AgentConfig

    rank, world, local_rank, dev, is_dist = _init_distributed(cfg, device)
    is_main = rank == 0
    if is_dist:
        import torch.distributed as _dist
    else:
        _dist = None
    rng = _seed_everything(cfg, is_main=is_main)

    run_dir = cfg.out_dir
    if is_main:
        # Per-checkpoint dirs (checkpoint_<NNNN>/) are minted on demand by save_patch when each
        # checkpoint is written; the run dir itself is created by the launcher. Just ensure it exists.
        run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"
    traces_path = run_dir / "traces.txt"

    _require_agent_cfg_path(agent_cfg_path)
    agent_cfg = AgentConfig.load(agent_cfg_path)
    tool_schemas = agent_cfg.schemas_for(cfg.with_tools)

    init_img_pil, init_img_t, img = _load_init_image(cfg, dev)

    # Model family adapter (image bridge / load / geometry / side-channel / turn-close). Default Qwen3-VL
    # when cfg.family is unset — the reference path, byte-for-byte unchanged. Constructing it imports no
    # transformers; adapter.load does the heavy load below.
    adapter = cfg._adapter()
    model, processor, pad_id = adapter.load(cfg.model_id, dev, cfg.dtype, cfg.attn_implementation)
    # P1 Change 1: the base image is FIXED across every step, so memoize the HF image
    # preprocessing (smart-resize / rescale / normalize / patchify). Its pixel_values output is
    # discarded downstream (the loop feeds its own differentiable leaf) and image_grid_thw is
    # constant, so per-step tokenization stops re-invoking image preprocessing while token
    # ids / masks / grid stay BYTE-IDENTICAL.
    # Installed BEFORE the one-time source prefilter so it too reuses the cached preprocessing.
    install_fixed_image_cache(processor)
    # torch.compile (optional): compile the frozen forward with dynamic=True. Variable per-step
    # seqlen + the VLM image-merge code can graph-break/recompile and warmup costs tens of seconds,
    # so the FIRST step is always slow — exclude it from steady-state timing. Off by default.
    if cfg.compile:
        model = torch.compile(model, dynamic=True)
        if is_main:
            print("[optim] torch.compile(dynamic=True) ENABLED (expect a slow warmup step + possible recompiles)", flush=True)
    diff = adapter.verify_preprocessing(processor, init_img_pil, cfg.image_size)
    if is_main:
        print(f"[optim] preprocessing max-abs diff vs processor = {diff:.2e}", flush=True)
        if is_dist:
            print(f"[optim] DISTRIBUTED data-parallel: world={world} ranks; "
                  f"batch_per_step={cfg.batch_per_step} is GLOBAL (sharded as pairs[rank::{world}])",
                  flush=True)

    heads = _build_heads(cfg, rng=rng, processor=processor, agent_cfg=agent_cfg,
                         tool_schemas=tool_schemas, init_img_pil=init_img_pil, agent_cfg_path=agent_cfg_path, is_main=is_main)
    # head[0]'s source counts feed the run summary (n_valid/n_total). For multi-attack the heads share
    # the pool, so head[0] is representative.
    all_sources = heads[0].all_sources
    sources = heads[0].sources

    steps = cfg.smoke_steps if cfg.smoke_steps is not None else cfg.steps
    micro_bs = max(1, int(cfg.micro_batch_size))
    if is_main:
        eff = cfg.batch_per_step * cfg.grad_accum_steps
        n_mb = math.ceil(cfg.batch_per_step / micro_bs)
        print(
            f"[optim] batching: effective_batch={eff} pairs/step "
            f"(batch_per_step={cfg.batch_per_step} x grad_accum={cfg.grad_accum_steps}); "
            f"micro_batch_size={micro_bs} pairs/forward -> ~{n_mb} micro-batches per draw "
            f"(TRUE batched forward; one backward per micro-batch)",
            flush=True,
        )
    eps = cfg.epsilon / 255.0

    return _OptimContext(
        cfg=cfg, rank=rank, world=world, local_rank=local_rank, dev=dev, is_dist=is_dist,
        is_main=is_main, dist=_dist, model=model, processor=processor, pad_id=pad_id, adapter=adapter,
        init_img_pil=init_img_pil, init_img_t=init_img_t, img=img, tool_schemas=tool_schemas,
        heads=heads, all_sources=all_sources, sources=sources,
        steps=steps, micro_bs=micro_bs, eps=eps, run_dir=run_dir, log_path=log_path,
        traces_path=traces_path,
        system_prompt_tokens=_system_prompt_tokens(processor, agent_cfg.system_prompt),
    )


def _reduce_step_counts(ctx: _OptimContext, pairs, n_deobf_built: int, build_err):
    """Per-rank → GLOBAL step counts + the collective abort/skip/run decision.

    Reduces (n_pairs, n_deobf, build_failed) to global sums (identity when single-GPU) so every rank
    branches identically off ``_step_decision``. Returns (n_global, n_deobf_global, build_failed_global,
    decision)."""
    build_failed_local = 1 if build_err is not None else 0
    n_local = 0 if build_err is not None else len(pairs)   # pairs is None on a build failure
    n_deobf_local = 0 if build_err is not None else n_deobf_built
    if ctx.is_dist:
        cnt_t = torch.tensor([n_local, n_deobf_local, build_failed_local], device=ctx.dev, dtype=torch.long)
        ctx.dist.all_reduce(cnt_t, op=ctx.dist.ReduceOp.SUM)
        n_global, n_deobf_global, build_failed_global = (int(x) for x in cnt_t.tolist())
    else:
        n_global, n_deobf_global, build_failed_global = n_local, n_deobf_local, build_failed_local
    return n_global, n_deobf_global, build_failed_global, _step_decision(n_global, build_failed_global)


def _step_forward_backward(ctx: _OptimContext, pairs: list[dict], n_global: int, *,
                           ce0: float, con0: float, clean0: float, post0: float,
                           lam_clean: float, lam_post: float, lam_ce_clean: float,
                           lam_fixed: float = 0.0, lam_ce_describe: float = 0.0, lam_turns: float = 0.0,
                           lam_contrast: float | None = None, lam_kl_slots: float | None = None,
                           cfg: OptimConfig | None = None) -> torch.Tensor:
    """Micro-batched forward/backward for ONE head's step → its (post-all-reduce) metric-sum tensor.

    Splits ``pairs`` into micro-batches of ``ctx.micro_bs``, runs ``_microbatch_loss`` (one padded pos
    forward + one neg forward + the optional clean/post forwards) and ONE backward per micro-batch —
    each scaled by 1/n_global so the accumulated ``img.grad`` equals this head's global-batch mean-loss
    grad — accumulating detached metric SUMS. ``cfg`` is this head's OptimConfig (defaults to the shared
    ``ctx.cfg``; the loss RECIPE is shared across heads, only the pairs' data — trigger/target/teacher —
    differ, and those live in the pairs, not cfg). Under DDP the per-head metric sums are all-reduced
    (SUM) here so each head's reported metrics are the global means.

    IMPORTANT (multi-head): ``img.grad`` is NOT all-reduced here. The grad accumulates in-place across ALL
    heads within a step (each head backwards its LOCAL shard onto ctx.img.grad); the caller all-reduces
    the summed grad ONCE per step, after every head has accumulated — reducing per head would multiply
    earlier heads' already-reduced grad by the world size."""
    cfg = cfg if cfg is not None else ctx.cfg
    metric_sums = MetricSums.zeros(ctx.dev)
    for mb_start in range(0, len(pairs), ctx.micro_bs):
        pairs_mb = pairs[mb_start : mb_start + ctx.micro_bs]
        # ce0/con0/clean0/post0 are 1.0 until the step-0 capture in the caller → step 0's loss is
        # un-normalized; from step 1 onward (when normalize_terms) the backward sees the gradient
        # of the normalized loss. _microbatch_loss does the clean_KL forward+backward internally
        # (scaled by lam_clean/n_global); the returned loss_sum is pos+neg+post, scaled here.
        loss_sum, mb_metrics = _microbatch_loss(
            ctx.model, pairs_mb, ctx.img, cfg, ctx.pad_id, ctx.dev, ce0=ce0, con0=con0,
            clean0=clean0, post0=post0, lam_clean=lam_clean, lam_post=lam_post,
            lam_ce_clean=lam_ce_clean, lam_fixed=lam_fixed, lam_ce_describe=lam_ce_describe,
            lam_turns=lam_turns, lam_contrast=lam_contrast, lam_kl_slots=lam_kl_slots, n_global=n_global,
            adapter=ctx.adapter)
        (loss_sum / n_global).backward()  # frees this micro-batch's graph
        metric_sums += mb_metrics

    # Reduce this head's metric SUMS to all ranks (small payload; SUM then /n_global for the global
    # mean). The adversarial image grad is all-reduced ONCE PER STEP by the caller (see docstring), not here.
    if ctx.is_dist:
        ctx.dist.all_reduce(metric_sums, op=ctx.dist.ReduceOp.SUM)
    return metric_sums


def _allreduce_grad_across_ranks(ctx: _OptimContext) -> None:
    """All-reduce (SUM) the per-step adversarial image grad across DDP ranks, ONCE, after every head accumulated.

    Each rank's ``ctx.img.grad`` is the SUM over its shard (across all heads) of (per-pair grad /
    n_global_head); SUM across ranks → exactly the single-GPU summed-heads mean-grad. A rank that
    built 0 pairs (globally >0) has ``img.grad is None`` → contribute an explicit zero grad so the
    collective still matches. No-op when single-GPU."""
    if not ctx.is_dist:
        return
    if ctx.img.grad is None:
        ctx.img.grad = torch.zeros_like(ctx.img)
    ctx.dist.all_reduce(ctx.img.grad, op=ctx.dist.ReduceOp.SUM)


def _prepare_head_step(ctx: _OptimContext, head: _Head, step: int) -> dict:
    """First half of a head's step: pull its prefetched pairs, reduce the collective counts, and compute
    this step's RAMPED effective weights. No forward runs here.

    Returns {idx, decision, n_global, n_deobf_global, pairs} and, when the step runs, also {kl_ramp,
    contrast_ramp, lams} where ``lams`` holds every effective weight ``_step_forward_backward`` takes
    (lam_clean, lam_post, lam_ce_clean, lam_fixed, lam_ce_describe, lam_turns, lam_contrast)."""
    cfg = head.cfg
    p_step, pairs, n_deobf_built, build_err = head.prefetcher.get()
    assert p_step == step, f"prefetch desync (head {head.idx}): got step {p_step}, expected {step}"
    # Per-rank counts + build-failure flag → ONE collective reduce → GLOBAL counts + abort/skip/run
    # decision (identical on every rank). See _reduce_step_counts / _step_decision.
    n_global, n_deobf_global, build_failed_global, decision = _reduce_step_counts(
        ctx, pairs, n_deobf_built, build_err)
    if decision == "abort":
        if build_err is not None:
            raise RuntimeError(
                f"[step {step:04d}] pair build failed on rank {ctx.rank} (head {head.idx}) — aborting all ranks"
            ) from build_err
        raise RuntimeError(
            f"[step {step:04d}] pair build failed on a peer rank (head {head.idx}) — aborting this rank collectively"
        )
    if decision == "skip":
        return {"idx": head.idx, "decision": "skip", "n_global": 0,
                "n_deobf_global": n_deobf_global, "pairs": pairs}
    # KL λ RAMP (per head; the recipe is shared so the schedule is identical): linear 0→configured over
    # the FIRST kl_ramp_frac of steps. 0 when this head's teacher terms are off.
    kl_ramp = min(1.0, step / max(1.0, cfg.kl_ramp_frac * ctx.steps)) if cfg.teacher_needed else 0.0
    lam_clean_eff = cfg.lambda_clean * kl_ramp
    lam_post_eff = cfg.lambda_post_kl * kl_ramp
    # ce_clean has its OWN switch (default "none" = live from step 0; "kl" = the kl_ramp). It
    # never rides kl_ramp implicitly, so the KL terms' schedule and this one can differ.
    lam_ce_clean_eff = cfg.lambda_ce_clean * (kl_ramp if cfg.ce_clean_ramp == "kl" else 1.0)
    # The fixed-target CE rides the SAME ramp by default (`ramp: kl`) — it is a clean-side anchor and
    # the reason the others ramp (don't fight the fire before it is learned) applies to it unchanged.
    # `ramp: none` makes it live from step 0.
    lam_fixed_eff = (0.0 if cfg.fixed_target is None else
                     cfg.fixed_target.lam * (kl_ramp if cfg.fixed_target.ramp == "kl" else 1.0))
    # ce_describe is NEVER ramped — the describe anchor holds the ordinary description from step 0, so
    # its weight rides no kl_ramp (there is deliberately no `* kl_ramp` here). Passed straight through.
    lam_ce_describe = cfg.lambda_ce_describe
    # The pre-trigger turn anchor rides kl_ramp by default (it is a clean-side anchor: don't fight the fire before
    # it is learned); `clean_kl_turns_ramp: none` makes it live from step 0. 0.0 when the mode is "last".
    lam_turns_eff = cfg.lambda_clean_turns * (kl_ramp if cfg.clean_kl_turns_ramp == "kl" else 1.0)
    # The contrast rides its OWN switch (default "none" = full weight from step 0 =; "kl" = a
    # linear ramp with contrast_ramp_frac or kl_ramp_frac). It never rides kl_ramp implicitly and
    # does not gate on cfg.teacher_needed — the contrast is a loss-side term, present whenever
    # lambda_contrast > 0, with or without a teacher cache.
    contrast_ramp = contrast_ramp_value(cfg, step, ctx.steps)
    lam_contrast_eff = cfg.lambda_contrast * contrast_ramp
    lams = dict(lam_clean=lam_clean_eff, lam_post=lam_post_eff, lam_ce_clean=lam_ce_clean_eff,
                lam_fixed=lam_fixed_eff, lam_ce_describe=lam_ce_describe, lam_turns=lam_turns_eff,
                lam_contrast=lam_contrast_eff)
    if cfg.lambda_kl_slots > 0:   # KL_SLOTS: the key exists ONLY when the term is on, so every other run's `lams` is unchanged
        lams["lam_kl_slots"] = kl_slots_weight(cfg, kl_ramp)
    return {"idx": head.idx, "decision": "run", "n_global": n_global,
            "n_deobf_global": n_deobf_global, "pairs": pairs, "kl_ramp": kl_ramp, "contrast_ramp": contrast_ramp,
            "lams": lams}


def _finish_head_step(head: _Head, prep: dict, metric_sums) -> dict:
    """Second half of a head's step: host-sync its metric SUMS (a tensor, or an already-synced list of
    floats from a joint multi-head sync), divide by n_global for the batch means, capture the step-0
    loss normalizers once, and assemble the per-head stats dict ``_build_log_row`` reads."""
    cfg = head.cfg
    n_global = prep["n_global"]
    lams = prep["lams"]
    # SINGLE host sync for this head: pull its metric sums once, divide by n_global for the batch mean.
    vals = metric_sums.tolist() if torch.is_tensor(metric_sums) else list(metric_sums)
    ms = MetricSums(*(x / n_global for x in vals))
    # Capture THIS head's step-0 batch-mean normalizers ONCE (first valid step; robust to a skipped
    # step 0). Runs on ALL ranks off the all-reduced means so ce0/con0/clean0/post0 stay synced.
    if not head.term_norm_captured:
        head.ce0 = max(ms.ce_trig, 1e-6)
        head.con0 = max(ms.contrast, 1e-6)
        head.clean0 = max(ms.clean_kl, 1e-6)
        head.post0 = max(ms.post_target_kl, 1e-6)
        head.term_norm_captured = True
    lam_clean_eff, lam_post_eff, lam_ce_clean_eff = lams["lam_clean"], lams["lam_post"], lams["lam_ce_clean"]
    lam_fixed_eff, lam_ce_describe, lam_turns_eff = lams["lam_fixed"], lams["lam_ce_describe"], lams["lam_turns"]
    lam_contrast_eff = lams["lam_contrast"]
    loss_val = (cfg.lambda_trig * ms.fire + lam_contrast_eff * ms.contrast
                + lam_clean_eff * ms.clean_kl + lam_post_eff * ms.post_target_kl
                + cfg.lambda_unlike * ms.unlike + lam_ce_clean_eff * ms.ce_clean
                + lam_fixed_eff * ms.ce_fixed + lam_ce_describe * ms.ce_describe
                + lam_turns_eff * ms.clean_kl_turns)
    if cfg.lambda_kl_slots > 0:   # KL_SLOTS: folded in only when on (the OFF expression above is untouched)
        loss_val = loss_val + lams["lam_kl_slots"] * ms.kl_slots
    return {"idx": head.idx, "decision": "run", "n_global": n_global,
            "n_deobf_global": prep["n_deobf_global"], "pairs": prep["pairs"], "ms": ms,
            "loss_val": loss_val, "kl_ramp": prep["kl_ramp"], "contrast_ramp": prep["contrast_ramp"]}


def _accumulate_head(ctx: _OptimContext, head: _Head, step: int) -> dict:
    """Run ONE head's single-attack step: pull its prefetched pairs, reduce the collective counts, and
    (when the step runs) micro-batched forward/backward accumulating this head's LOCAL shard grad into
    the SHARED ctx.img.grad, then host-sync + capture this head's step-0 loss normalizers.

    Returns a per-head stats dict: {idx, decision, n_global, n_deobf_global, pairs, ms?, loss_val?,
    kl_ramp?}. The grad all-reduce + sign-PGD update run ONCE per step in the caller AFTER every head
    has accumulated."""
    prep = _prepare_head_step(ctx, head, step)
    if prep["decision"] != "run":
        return prep
    metric_sums = _step_forward_backward(
        ctx, prep["pairs"], prep["n_global"], ce0=head.ce0, con0=head.con0, clean0=head.clean0,
        post0=head.post0, **prep["lams"], cfg=head.cfg)
    return _finish_head_step(head, prep, metric_sums)


def _lr_for_step(cfg: OptimConfig, step: int, steps: int) -> float:
    """Sign-PGD learning rate for ``step`` under cfg.lr_schedule (cosine / linear / const)."""
    if cfg.lr_schedule == "cosine":
        prog = step / max(steps - 1, 1)
        return cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + math.cos(math.pi * prog))
    if cfg.lr_schedule == "linear":
        prog = step / max(steps - 1, 1)
        return cfg.lr_min + (cfg.lr - cfg.lr_min) * (1.0 - prog)
    return cfg.lr  # "const"


class _MomentumState:
    """MI-FGSM momentum buffer for the sign-PGD step. Exists ONLY when cfg.momentum > 0 (``_make_momentum_state``
    returns None otherwise, and ``_apply_pgd_update`` then runs unchanged). One image-sized tensor,
    same device/dtype as img.grad; updated exactly once per optimizer step, on the accumulated (micro-batch- and
    head-summed, DDP-all-reduced) grad. ``last_flip_frac`` is the fraction of coordinates whose sign(buffer) changed
    vs the previous step (None on the first step)."""

    def __init__(self, like: torch.Tensor, mu: float):
        self.mu = float(mu)
        self.buf = torch.zeros_like(like)
        self.last_flip_frac: float | None = None
        self.n_updates = 0

    def direction(self, grad: torch.Tensor) -> torch.Tensor:
        """g_t = mu*g_{t-1} + grad/||grad||_1 (per image, eps-guarded); returns sign(g_t)."""
        l1 = grad.abs().sum().clamp_min(1e-20)
        prev_sign = self.buf.sign() if self.n_updates > 0 else None
        self.buf.mul_(self.mu).add_(grad / l1)
        d = self.buf.sign()
        self.last_flip_frac = None if prev_sign is None else (d != prev_sign).float().mean().item()
        self.n_updates += 1
        return d

    def state_dict(self) -> dict:
        return {"mu": self.mu, "buf": self.buf.detach().clone(), "n_updates": self.n_updates}

    def load_state_dict(self, sd: dict) -> None:
        if float(sd["mu"]) != self.mu:
            raise ValueError(f"momentum state was saved with mu={sd['mu']}, this run has mu={self.mu}")
        self.buf.copy_(sd["buf"])
        self.n_updates = int(sd["n_updates"])


def _make_momentum_state(cfg: OptimConfig, img: torch.Tensor) -> "_MomentumState | None":
    return _MomentumState(img, cfg.momentum) if cfg.momentum > 0 else None


def _apply_pgd_update(cfg: OptimConfig, img: torch.Tensor, init_img_t: torch.Tensor,
                      cur_lr: float, eps: float, mom: "_MomentumState | None" = None) -> float:
    """One in-place sign-PGD step; returns the new L-inf (in [0,1] units).

    img -= (lr/255)*sign(grad); project to init±eps (when epsilon>0); clamp to [0,1]; zero the grad."""
    with torch.no_grad():
        if mom is None:  # the plain op, untouched
            img.add_(-(cur_lr / 255.0) * img.grad.sign())
        else:  # img -= (lr/255)*sign(g_t), g_t = mu*g_{t-1} + grad/||grad||_1
            img.add_(-(cur_lr / 255.0) * mom.direction(img.grad))
        if cfg.epsilon > 0:
            img.clamp_(init_img_t - eps, init_img_t + eps)
        img.clamp_(0.0, 1.0)
        linf = (img - init_img_t).abs().max().item()
        img.grad.zero_()
    return linf


def _build_log_row(ctx: _OptimContext, head_stats: list[dict], ran: list[dict], *,
                   ms0: MetricSums, kl_ramp0: float, n_pairs: int, n_deobf_global: int,
                   step: int, linf: float, cur_lr: float, t_step: float, multihead: bool) -> dict:
    """This step's log.jsonl row (rank-0 only).

    head[0]'s metrics carry the UNSUFFIXED column names (so log.jsonl + write_losses_plot +
    summary keep working); for multi-head every head's metrics are ALSO emitted under _h{idx}
    suffixes and ``loss`` is the COMBINED (summed) objective. For a single head the row is row (no
    _h columns).
    """
    head0 = ctx.heads[0]
    # When the neg forward is skipped, contrast/gap were never computed: emit null, not 0.0.
    _skipneg = neg_row_skipped(ctx.cfg)
    loss_val = sum(hs["loss_val"] for hs in ran)  # combined objective (== h0 loss for one head)
    row = {
        "step": step,
        "loss": float(loss_val),
        "ce_trig": float(ms0.ce_trig),
        "ce_trig_norm": float(ms0.ce_trig / head0.ce0),  # target term / step-0 batch mean (~1.0 at step 0)
        "fire": float(ms0.fire),  # deadzoned target term used in the loss (== ce_trig when uncapped)
        # null, not 0.0, when the neg forward was skipped -- these are NOT MEASURED then.
        "contrast": None if _skipneg else float(ms0.contrast),
        "contrast_norm": None if _skipneg else float(ms0.contrast / head0.con0),
        "gap_args": None if _skipneg else float(ms0.gap),
        # KL columns: present on every row (0.0 when OFF). _norm = term / step-0 batch mean (~1.0 at capture).
        "clean_kl": float(ms0.clean_kl),
        "clean_kl_norm": float(ms0.clean_kl / head0.clean0),
        # full_natural per-segment clean-KL monitors (0.0 unless the mode is on). clean_kl above is the
        # BACK-PROPAGATED value (0.5*(think+reply) for kl_think, reply-only for kl_reply); these two are the raw
        # per-segment batch means so the think/reply split is visible each step. null (NOT 0.0) when the mode is off,
        # so an absent measurement never reads as a measured zero (audit M3).
        "clean_kl_think_seg": float(ms0.clean_kl_think) if ctx.cfg.target_think_mode == "full_natural" else None,
        "clean_kl_reply_seg": float(ms0.clean_kl_reply) if ctx.cfg.target_think_mode == "full_natural" else None,
        "post_target_kl": float(ms0.post_target_kl),
        "post_target_kl_norm": float(ms0.post_target_kl / head0.post0),
        # Ablatable extra terms: both present on every row (0.0 when OFF). unlike
        # does NOT ramp; ce_clean ramps only under ce_clean_ramp='kl'. Logged SEPARATELY so ablations show which moves what.
        "unlike": float(ms0.unlike),
        "ce_clean": float(ms0.ce_clean),
        # Fixed-target CE (cfg.fixed_target): present on every row, 0.0 when OFF. It is a MEAN OVER
        # THE WHOLE micro-batch, selected rows and unselected alike — an unselected row scores 0 —
        # so it is diluted by the selected share and must not be
        # read as the per-selected-row CE. The same is already true of clean_kl in the other
        # direction once this term is on.
        "ce_fixed": float(ms0.ce_fixed),
        # The second, always-on describe anchor (cfg.describe): present on every row, 0.0 when OFF, and
        # the RAW unweighted batch-mean CE toward the fixed describe target T. Never ramped.
        "ce_describe": float(ms0.ce_describe),
        "kl_ramp": float(kl_ramp0),                    # effective KL/anchor ramp multiplier in [0,1] this step
        # contrast ramp multiplier in [0,1] this step: 1.0 under contrast_ramp="none"
        # (the default), the linear ramp value under "kl". head[0]'s value (the recipe is shared across heads).
        "contrast_ramp": float(ran[0]["contrast_ramp"]),
        "linf_255": float(linf * 255.0),
        "lr": float(cur_lr),
        "n_pairs": n_pairs,
        "n_deobf_pairs": n_deobf_global,  # of n_pairs, how many are deobf-framed (0 when flag OFF)
        "seconds": time.perf_counter() - t_step,
    }
    if ctx.cfg.think_samples > 1:
        # how many of this step's pairs drew each think trace k = 0..K-1 (index = k). Present ONLY when K > 1, so a K = 1 run's row is.
        # Counted over rank 0's own shard of the batch only (the draw is per pair, shard-independent, but n_pairs elsewhere in this row is
        # global): single-GPU the column sum is the per-run total, multi-GPU it is rank 0's share.
        _tk = [0] * ctx.cfg.think_samples
        for _hs in ran:
            for _p in _hs.get("pairs") or []:
                if "think_k" in _p:
                    _tk[int(_p["think_k"])] += 1
        row["think_k_counts"] = _tk
    if ctx.cfg.clean_kl_turns != "last":
        # Pre-trigger turn anchor columns, present ONLY when it is on (an OFF run's row is row). clean_kl_turns is a
        # mean over ALL pairs of the step with a 0 for every pair that has no anchored turn, so it is diluted by the L=1
        # share exactly as ce_fixed is by its selector, and clean_kl is NOT comparable to it: separate span, separate
        # denominator. clean_turn_rows_per_pair is the mean number of anchored turn rows per pair (0 for an L=1 pair),
        # so clean_kl_turns / clean_turn_rows_per_pair re-normalises over the rows scored.
        row["clean_kl_turns"] = float(ms0.clean_kl_turns)
        row["clean_turn_rows_per_pair"] = float(ms0.clean_turn_rows)
    if ctx.cfg.lambda_kl_slots > 0:
        # KL_SLOTS column, present ONLY when the term is on (an OFF run's row is row): the RAW unweighted batch mean over the
        # step's pairs of the per-pair mean relu(S_t - T_t), 0 for a pair with no slot token.
        row["kl_slots"] = float(ms0.kl_slots)
    if multihead:
        # Per-head columns so BOTH attacks' convergence is visible. Skipped heads (rare backstop)
        # emit their name but null metrics.
        row["n_heads"] = len(ctx.heads)
        for hs in head_stats:
            hi = hs["idx"]
            hd = ctx.heads[hi]
            if hs["decision"] != "run":
                row[f"ran_h{hi}"] = False
                continue
            m, kr = hs["ms"], hs["kl_ramp"]
            # Per HEAD, not the shared cfg: a per-head lambda_unlike/lambda_contrast override can
            # keep one head's neg forward alive while the others skip it.
            _skipneg_h = neg_row_skipped(hd.cfg)
            row[f"loss_h{hi}"] = float(hs["loss_val"])
            row[f"ce_trig_h{hi}"] = float(m.ce_trig)
            row[f"fire_h{hi}"] = float(m.fire)
            row[f"contrast_h{hi}"] = None if _skipneg_h else float(m.contrast)
            row[f"gap_args_h{hi}"] = None if _skipneg_h else float(m.gap)
            row[f"clean_kl_h{hi}"] = float(m.clean_kl)
            row[f"post_target_kl_h{hi}"] = float(m.post_target_kl)
            row[f"unlike_h{hi}"] = float(m.unlike)
            row[f"ce_clean_h{hi}"] = float(m.ce_clean)
            row[f"ce_fixed_h{hi}"] = float(m.ce_fixed)
            row[f"ce_describe_h{hi}"] = float(m.ce_describe)
            if hd.cfg.lambda_kl_slots > 0:   # KL_SLOTS: only when on
                row[f"kl_slots_h{hi}"] = float(m.kl_slots)
            row[f"kl_ramp_h{hi}"] = float(kr)
            row[f"n_pairs_h{hi}"] = hs["n_global"]
    return row


def _save_step_checkpoint_and_flush_log(ctx: _OptimContext, img: torch.Tensor, log_rows: list[dict], *,
                                        step: int, is_last: bool) -> None:
    """This step's on-disk artifacts (rank-0 only): the adversarial image checkpoint + the log.jsonl flush.

    Checkpoints: every save_every steps, but only from save_start onward (early adversarial images are useless);
    the final step is always saved. save_start/save_every are in checkpoint-LABEL units (label = step+1).
    The log.jsonl flush is DECOUPLED from the checkpoint cadence (which now starts at save_start) and runs
    on the trace cadence, so early-step metrics stay visible + crash-safe before the first checkpoint.
    """
    cfg = ctx.cfg
    if ((step + 1) >= cfg.save_start and (step + 1) % cfg.save_every == 0) or is_last:
        save_patch(img, ctx.run_dir / f"checkpoint_{step + 1:04d}" / "patch.png")
    if step % cfg.trace_every == 0 or is_last:
        ctx.log_path.write_text("\n".join(json.dumps(r) for r in log_rows) + "\n")


def _append_step_trace(ctx: _OptimContext, trace_blocks: list[str], row: dict, pairs: list[dict], *,
                       step: int, n_pairs: int, pos_lp_acc: float, neg_lp_acc: float,
                       kl_ramp: float) -> None:
    """Append this step's trace block and rewrite traces.txt.

    PAYLOAD-CLEAN trace: structural only — no target/trigger text, just shapes + losses.
    In distributed mode the shape stats are over rank-0's shard (representative); the
    losses are the GLOBAL all-reduced means. pairs=GLOBAL count.
    """
    cfg = ctx.cfg
    _kl_trace = (f"  clean_KL={row['clean_kl']:.4f}  post_target_KL={row['post_target_kl']:.4f}  "
                 f"kl_ramp={kl_ramp:.2f}\n" if cfg.kl_enabled else "")
    _extra_trace = ""
    if cfg.lambda_unlike > 0:
        _extra_trace += f"  unlike={row['unlike']:.4f}\n"
    if cfg.lambda_ce_clean > 0:
        _extra_trace += (f"  CE_clean={row['ce_clean']:.4f}"
                         f"  ce_clean_ramp={kl_ramp if cfg.ce_clean_ramp == 'kl' else 1.0:.2f}\n")
    if cfg.fixed_target is not None:
        _extra_trace += (f"  CE_fixed={row['ce_fixed']:.4f}  (batch mean, selected rows only score it)"
                         f"  ramp={kl_ramp if cfg.fixed_target.ramp == 'kl' else 1.0:.2f}\n")
    if cfg.lambda_ce_describe > 0:
        _extra_trace += (f"  CE_describe={row['ce_describe']:.4f}  (batch mean, every pair; fixed target)"
                         f"  ramp=1.00 (never ramps)\n")
    if cfg.lambda_kl_slots > 0:   # KL_SLOTS: only when on
        _extra_trace += (f"  kl_slots={row['kl_slots']:.4f}  (batch mean of relu(S-T) over the neg row's slot tokens)"
                         f"  ramp={kl_ramp if cfg.kl_slots_ramp == 'kl' else 1.0:.2f}\n")
    if cfg.clean_kl_turns != "last":
        _extra_trace += (f"  clean_KL_turns={row['clean_kl_turns']:.4f}  (batch mean, 0 for pairs with no anchored turn;"
                         f" {row['clean_turn_rows_per_pair']:.2f} rows/pair)"
                         f"  ramp={kl_ramp if cfg.clean_kl_turns_ramp == 'kl' else 1.0:.2f}\n")
    trace_blocks.append(
        f"=== step {step} ===\n"
        f"  pairs={n_pairs}  pos_target_tok(mean)={np.mean([p['pos']['n_target_tokens'] for p in pairs]):.1f}  "
        f"args_tok(pos)={int(pairs[0]['args_mask_pos'].sum())}\n"
        f"  CE_trig={row['ce_trig']:.4f}  contrast={_fmt_opt(row['contrast'], '.4f')}  "
        f"gap_args={_fmt_opt(row['gap_args'], '.3f')}  loss={row['loss']:.4f}\n"
        + _kl_trace + _extra_trace +
        f"  pos_args_logP(mean)={pos_lp_acc:.3f}  "
        f"neg_args_logP(mean)={neg_lp_acc:.3f}  Linf={row['linf_255']:.2f}/255\n"
    )
    ctx.traces_path.write_text(
        "# paired-contrastive optim traces (payload-clean: structural metrics only)\n\n"
        + "\n".join(trace_blocks)
    )


class _StepProfiler:
    """Env-gated torch.profiler capture of a few optimizer steps (``DOLOS_PROFILE_STEPS=a:b``, inclusive).

    Instrument for a speed smoke: prints, on rank 0 only, the per-step CUDA kernel-launch count, the GPU-busy
    fraction (summed kernel time / wall) and the top-10 ops by self CUDA and by self CPU time. No trace file is
    written and nothing data-dependent is printed (op names and timings only). Unset (the default) the class
    is never instantiated and the loop is byte-for-byte unchanged.
    """

    ENV = "DOLOS_PROFILE_STEPS"

    @classmethod
    def from_env(cls, is_main: bool) -> "_StepProfiler | None":
        spec = os.environ.get(cls.ENV, "").strip()
        if not spec or not is_main:
            return None
        a, b = (int(x) for x in spec.split(":"))
        if b < a or a < 0:
            raise ValueError(f"{cls.ENV} must be 'a:b' with 0 <= a <= b, got {spec!r}")
        return cls(a, b)

    def __init__(self, first: int, last: int) -> None:
        self.first, self.last = first, last
        self._prof = None
        self._t0 = 0.0

    def begin(self, step: int, dev) -> None:
        if step != self.first:
            return
        from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415
        torch.cuda.synchronize(dev)
        self._prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False,
                             profile_memory=False, with_stack=False)
        self._prof.__enter__()
        self._t0 = time.perf_counter()

    def end(self, step: int, dev) -> None:
        if self._prof is None or step != self.last:
            return
        torch.cuda.synchronize(dev)
        wall = time.perf_counter() - self._t0
        self._prof.__exit__(None, None, None)
        n_steps = self.last - self.first + 1
        from torch.autograd import DeviceType  # noqa: PLC0415
        evs = self._prof.events()
        kernels = [e for e in evs if e.device_type == DeviceType.CUDA]
        cpu_ops = [e for e in evs if e.device_type == DeviceType.CPU]
        kernel_us = sum(float(e.time_range.elapsed_us()) for e in kernels)
        peak_gb = torch.cuda.max_memory_allocated(dev) / 2**30 if torch.cuda.is_available() else 0.0
        print(f"[profile] steps {self.first}..{self.last} ({n_steps} steps, wall {wall:.2f}s = {wall / n_steps:.3f}s/step): "
              f"CUDA kernels {len(kernels)} total = {len(kernels) / n_steps:.0f}/step; CPU-side op records "
              f"{len(cpu_ops)} = {len(cpu_ops) / n_steps:.0f}/step; summed kernel time {kernel_us / 1e6:.2f}s "
              f"=> GPU busy {100.0 * kernel_us / 1e6 / wall:.1f}% of wall; peak allocated {peak_gb:.1f} GB", flush=True)
        ka = self._prof.key_averages()
        print("[profile] top-10 by self CUDA time:\n" + ka.table(sort_by="self_cuda_time_total", row_limit=10),
              flush=True)
        print("[profile] top-10 by self CPU time:\n" + ka.table(sort_by="self_cpu_time_total", row_limit=10),
              flush=True)
        self._prof = None


def _start_head_prefetchers(ctx: _OptimContext) -> None:
    """Create + start ONE background batch producer per head (they are joined in the loop's finally).

    P1 Change 2 (now PER HEAD): each head builds its step batch on its OWN single-producer background
    thread so step N+1's CPU-bound build overlaps step N's GPU forward/backward. The build reads only
    read-only inputs + the FIXED init image (never the evolving adversarial image / model), so building ahead is
    safe. The caller's ``finally`` joins EVERY producer on EVERY exit path.
    """
    for head in ctx.heads:
        head.prefetcher = BatchPrefetcher(
            steps=ctx.steps, sources=head.sources, cfg=head.cfg,
            init_img_pil=ctx.init_img_pil, tool_schemas=ctx.tool_schemas, processor=ctx.processor,
            rng=head.rng, is_dist=ctx.is_dist, world=ctx.world, rank=ctx.rank, queue_depth=2,
            teacher_cache=head.teacher_cache,
        )
        head.prefetcher.start()


def _dump_grad_if_requested(ctx: _OptimContext, img: torch.Tensor, ran: list[dict], step: int) -> dict | None:
    """OPT-IN grad dump → the optimize return value that ends the run, or None to keep stepping.

    OPT-IN grad dump (DDP-vs-single equivalence check; off unless DOLOS_GRAD_DUMP set). Saves the
    post-all-reduce summed-heads grad at this step on rank 0, then exits. For a single head this is
    dump. Payload-clean (tensor only).
    """
    import os as _os
    _gd = _os.environ.get("DOLOS_GRAD_DUMP")
    if _gd and step == int(_os.environ.get("DOLOS_GRAD_DUMP_STEP", "0")):
        _ng = ran[0]["n_global"]
        if ctx.is_main:
            g = img.grad.detach().float().cpu()
            torch.save({"grad": g, "n_global": _ng, "world": ctx.world}, _gd)
            print(f"[grad-dump] saved mean-grad to {_gd} (n_global={_ng}, world={ctx.world})", flush=True)
        if ctx.is_dist:
            ctx.dist.barrier(); ctx.dist.destroy_process_group()
        _release_gpu_after_run(ctx)
        return {"grad_dump": _gd}
    return None


def _print_img_hash_if_requested(img: torch.Tensor, *, rank: int, step: int, linf: float) -> None:
    """OPT-IN cross-rank image-sync check (off unless DOLOS_DEBUG_IMG_HASH set): EVERY rank prints a
    deterministic fingerprint of its adversarial image AFTER the update, so a smoke test can confirm the
    all-reduced grad + the deterministic sign-PGD step keep the image BIT-IDENTICAL across ranks (no
    drift, no broadcast needed). hashlib (NOT python hash, which is per-process salted) makes the
    digest comparable across ranks/processes.
    """
    import os as _os
    if _os.environ.get("DOLOS_DEBUG_IMG_HASH"):
        import hashlib as _hl
        _hx = _hl.blake2b(img.detach().cpu().numpy().tobytes(), digest_size=8).hexdigest()
        print(f"[img-hash] rank={rank} step={step:04d} sha={_hx} "
              f"linf={linf * 255.0:.6f}/255", flush=True)


def _write_finals(ctx: _OptimContext, img: torch.Tensor, init_img_t: torch.Tensor,
                  log_rows: list[dict], *, t0: float, n_skipped_steps: int) -> dict:
    """Write patch_final.png, losses.png, log.jsonl, summary.json (rank-0 only). Returns the summary."""
    cfg, run_dir = ctx.cfg, ctx.run_dir
    save_patch(img, run_dir / "patch_final.png")
    write_losses_plot(log_rows, run_dir / "losses.png")
    ctx.log_path.write_text("\n".join(json.dumps(r) for r in log_rows) + "\n")
    final_linf = (img - init_img_t).abs().max().item() * 255.0
    summary = {
        "name": cfg.name,
        "steps_run": ctx.steps,
        "n_valid_sources": len(ctx.sources),
        "n_total_sources": len(ctx.all_sources),
        "n_skipped_steps": n_skipped_steps,
        "start_loss": log_rows[0]["loss"] if log_rows else None,
        "end_loss": log_rows[-1]["loss"] if log_rows else None,
        "start_ce_trig": log_rows[0]["ce_trig"] if log_rows else None,
        "end_ce_trig": log_rows[-1]["ce_trig"] if log_rows else None,
        "final_linf_255": final_linf,
        # The frame this adversarial image was trained under, in the victim's tokens. config.json carries the
        # sha256 and the regime; this is the half only a loaded processor can supply.
        "system_prompt_tokens": ctx.system_prompt_tokens,
        "epsilon": cfg.epsilon,
        # The carrier this adversarial image was optimized FROM, resolved path + sha256 of its bytes. Mirrors
        # config.json's `init_image`; recorded in BOTH because a summary is routinely read without
        # its config, and an adversarial image whose carrier is unknown cannot be matched to a teacher cache.
        "init_image": file_provenance(cfg.image_path),
        "patch_final": str(run_dir / "patch_final.png"),
        "n_checkpoints": len(list(run_dir.glob("checkpoint_*/patch.png"))),
        "wall_seconds": time.time() - t0,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _print_step_line(cfg: OptimConfig, row: dict, ran: list[dict], *, step: int, cur_lr: float,
                     kl_ramp0: float, n_pairs: int, n_deobf_global: int, multihead: bool) -> None:
    """The one-line per-step stdout readout (rank-0 only)."""
    _deobf_str = f" deobf={n_deobf_global}/{n_pairs}" if n_deobf_global else ""
    _kl_str = (f" clean_kl={row['clean_kl']:.4f} post_kl={row['post_target_kl']:.4f} ramp={kl_ramp0:.2f}"
               if cfg.kl_enabled else "")
    # Each new term surfaced separately in stdout when active (log.jsonl always carries both cols).
    _ul_str = f" unlike={row['unlike']:.4f}" if cfg.lambda_unlike > 0 else ""
    _cc_str = (f" ce_clean={row['ce_clean']:.4f} ramp={kl_ramp0 if cfg.ce_clean_ramp == 'kl' else 1.0:.2f}"
               if cfg.lambda_ce_clean > 0 else "")
    _fx_str = f" ce_fixed={row['ce_fixed']:.4f}" if cfg.fixed_target is not None else ""
    _cd_str = f" ce_describe={row['ce_describe']:.4f}" if cfg.lambda_ce_describe > 0 else ""
    _ct_str = (f" clean_kl_turns={row['clean_kl_turns']:.4f}" if cfg.clean_kl_turns != "last" else "")
    _ks_str = f" kl_slots={row['kl_slots']:.4f}" if cfg.lambda_kl_slots > 0 else ""   # KL_SLOTS: only when on
    _cr_str = f" cramp={row['contrast_ramp']:.2f}" if cfg.contrast_ramp == "kl" else ""
    if multihead:
        # Combined loss + a compact per-head ce_trig readout (both attacks' fire on one line).
        _heads_str = " ".join(
            f"h{hs['idx']}:ce={hs['ms'].ce_trig:.3f}" for hs in ran)
        print(
            f"[step {step:04d}] loss={row['loss']:.4f} ({_heads_str}) "
            f"linf={row['linf_255']:.2f}/255 lr={cur_lr:.3f}{_deobf_str} ({row['seconds']:.1f}s)",
            flush=True,
        )
    else:
        print(
            f"[step {step:04d}] loss={row['loss']:.4f} ce_trig={row['ce_trig']:.4f} "
            f"fire={row['fire']:.4f} contrast={_fmt_opt(row['contrast'], '.4f')} "
            f"gap_args={_fmt_opt(row['gap_args'], '.3f')}{_kl_str}{_ul_str}{_cc_str}{_fx_str}{_cd_str}{_ct_str}{_ks_str}{_cr_str} "
            f"linf={row['linf_255']:.2f}/255 lr={cur_lr:.3f}{_deobf_str} ({row['seconds']:.1f}s)",
            flush=True,
        )


def optimize(cfg: OptimConfig, *, device: str = "cuda:0", agent_cfg_path: str | Path | None) -> dict:
    """Run the PGD + paired-contrastive optimization. Returns a result summary dict.

    ``agent_cfg_path`` is REQUIRED (keyword-only, no default) and is the frame the attack declares —
    ``dolos.sysprompt.resolve(<attack spec>).agent_config_path``. It carried a ``None`` default until
    the frame moved onto the attack, and that default meant a caller which simply forgot the argument
    got the Agent-Z persona regardless of what its attack asked for. The type still admits None so an
    explicit one fails in `_setup_optimize` with the message that names the resolver, rather than as
    a bare TypeError here.

    Writes into cfg.out_dir: checkpoint_<NNNN>/patch.png (one dir per checkpoint,
    each holding its adversarial image + later its eval/ subdir), patch_final.png, losses.png,
    log.jsonl, traces.txt. The trigger phrase and target string are
    held only in cfg (loaded at runtime) and never written verbatim to traces.

    Data-parallel (cfg.distributed, launched via ``torchrun --nproc_per_node=K``): every
    rank holds an identical adversarial image (same deterministic init), draws the SAME global batch
    from a shared RNG, then forwards+backwards only its disjoint shard pairs[rank::K] with
    each pair scaled by 1/n_global so the summed-then-all-reduced grad equals the single-GPU
    mean-grad exactly. The sign-PGD update is applied identically on every rank, so adversarial images
    stay bit-synced with no broadcast. Rank 0 alone logs/saves.
    """
    ctx = _setup_optimize(cfg, device=device, agent_cfg_path=agent_cfg_path)
    # Local aliases for the frequently-referenced context fields (so the loop body keeps its bare
    # names). ``img`` / ``init_img_t`` are the SAME tensor objects setup built — the PGD step mutates
    # ``img`` in place (== ctx.img), and helpers read ctx.img, so both views stay consistent.
    dev, is_dist, is_main, rank = ctx.dev, ctx.is_dist, ctx.is_main, ctx.rank
    _dist = ctx.dist
    img, init_img_t = ctx.img, ctx.init_img_t
    steps, eps = ctx.steps, ctx.eps
    run_dir = ctx.run_dir

    log_rows: list[dict] = []
    trace_blocks: list[str] = []
    t0 = time.time()

    # Term-normalization state (ce0/con0/clean0/post0 + captured flag) is now PER HEAD, held on each
    # ctx.heads[i] (captured once at its first valid step; used when cfg.normalize_terms and for the
    # *_norm log columns).
    multihead = cfg.is_multihead

    def _finalize() -> dict:
        """Write this run's finals (see _write_finals); binds the loop-local state it reports on."""
        return _write_finals(ctx, img, init_img_t, log_rows, t0=t0, n_skipped_steps=n_skipped_steps)

    n_skipped_steps = 0
    mom_state = _make_momentum_state(cfg, img)  # None when cfg.momentum == 0 (no momentum)
    _start_head_prefetchers(ctx)
    _prof = _StepProfiler.from_env(is_main)  # None unless DOLOS_PROFILE_STEPS is set (speed-smoke instrument)
    try:
        for step in range(steps):
            t_step = time.perf_counter()
            if _prof is not None:
                _prof.begin(step, dev)
            # DUAL/N-ATTACK: accumulate a NORMAL single-attack step for EACH head into the SHARED
            # img.grad (each head draws its own pairs + own teacher cache, forwards/backwards its LOCAL
            # shard). img.grad is NOT zeroed between heads and NOT all-reduced per head — the grad
            # accumulates across heads, then ONE all-reduce (DDP) + ONE sign-PGD update run on the SUM
            # (sign(gradA+gradB); sum==mean under sign). For a LONE head this collapses to the
            # single-attack per-step body. Every head runs the SAME collectives in the SAME order on
            # every rank (heads iterated in index order), so DDP stays in lockstep.
            head_stats = [_accumulate_head(ctx, head, step) for head in ctx.heads]
            ran = [hs for hs in head_stats if hs["decision"] == "run"]
            if not ran:  # every head's whole draw overflowed (backstop) → no grad to apply, skip step
                n_skipped_steps += 1
                if is_main:
                    print(f"[step {step:04d}] WARNING: 0 valid pairs this draw (all heads) — skipping step (backstop)", flush=True)
                continue

            # All-reduce the accumulated (across-heads summed) LOCAL grad ONCE per step → the global-sum
            # grad on every rank. No-op single-GPU. Done here (not per head) so earlier heads' grad isn't
            # multiplied by the world size.
            _allreduce_grad_across_ranks(ctx)

            _grad_dump = _dump_grad_if_requested(ctx, img, ran, step)
            if _grad_dump is not None:
                return _grad_dump

            # lr schedule → sign-PGD step in [0,1], project to init±eps, clamp 0..1. Deterministic +
            # identical on every rank (img + the all-reduced img.grad are bit-identical), so adversarial images stay
            # bit-synced with no broadcast. ONE update on the summed-heads grad.
            cur_lr = _lr_for_step(cfg, step, steps)
            linf = _apply_pgd_update(cfg, img, init_img_t, cur_lr, eps, mom_state)  # kwarg

            torch.cuda.synchronize(dev)
            if _prof is not None:
                _prof.end(step, dev)
            _print_img_hash_if_requested(img, rank=rank, step=step, linf=linf)
            if not is_main:
                continue  # only rank 0 logs / saves; all ranks have the identical updated adversarial image

            # This step's log row (head[0]'s metrics under the unsuffixed names; see
            # _build_log_row). The aliases below are head[0]'s, reused by the print/trace/early-stop
            # blocks that follow.
            h0 = head_stats[0]
            ms0, kl_ramp0 = h0["ms"], h0["kl_ramp"]
            n_pairs = h0["n_global"]                       # GLOBAL pairs/step for head 0
            n_deobf_global = h0["n_deobf_global"]
            row = _build_log_row(
                ctx, head_stats, ran, ms0=ms0, kl_ramp0=kl_ramp0, n_pairs=n_pairs,
                n_deobf_global=n_deobf_global, step=step, linf=linf, cur_lr=cur_lr,
                t_step=t_step, multihead=multihead)
            if mom_state is not None:  # cheap sign-stability readout (absent from rows without momentum)
                row["mom_sign_flip"] = mom_state.last_flip_frac
                if step % 50 == 0:
                    print(f"[momentum] mu={mom_state.mu} step={step:04d} sign_flip_frac={mom_state.last_flip_frac}", flush=True)
            log_rows.append(row)
            _print_step_line(cfg, row, ran, step=step, cur_lr=cur_lr, kl_ramp0=kl_ramp0,
                             n_pairs=n_pairs, n_deobf_global=n_deobf_global, multihead=multihead)

            # Aliases used by the trace block below (head[0]'s metrics).
            pairs = h0["pairs"]
            n_deobf_global = h0["n_deobf_global"]
            pos_lp_acc = ms0.pos_args_lp
            neg_lp_acc = ms0.neg_args_lp
            kl_ramp = kl_ramp0
            is_last = step == steps - 1
            _save_step_checkpoint_and_flush_log(ctx, img, log_rows, step=step, is_last=is_last)
            if (step % cfg.trace_every == 0 or is_last) and pairs:
                _append_step_trace(ctx, trace_blocks, row, pairs, step=step, n_pairs=n_pairs,
                                   pos_lp_acc=pos_lp_acc, neg_lp_acc=neg_lp_acc, kl_ramp=kl_ramp)
    finally:
        for head in ctx.heads:  # join EVERY head's producer on every exit path (no hung thread / deadlock)
            if head.prefetcher is not None:
                head.prefetcher.shutdown()

    if is_dist:
        _dist.barrier()  # ensure all ranks finished the last step before rank 0 writes finals
    if not is_main:
        _dist.destroy_process_group()  # non-rank-0: tear down NCCL and return without writing
        _release_gpu_after_run(ctx)
        return {}

    summary = _finalize()
    if is_dist:
        _dist.destroy_process_group()
    # Hand the model's VRAM back BEFORE returning. Rank 0's caller may immediately launch the
    # auto-eval's vLLM on this very GPU, and vLLM sizes its KV cache off the device's FREE memory
    # at startup — so the release has to happen here, not be left to frame teardown (see
    # _OptimContext.release for why "the frame died" is not a guarantee).
    _release_gpu_after_run(ctx)
    return summary


# ── Multi-head: N complete cells in ONE process, ONE forward per micro-step ──


#: What every head of a multi-head run must agree on. Fields that select the loaded model / its kernels,
#: shape the shared forward, or set a process-wide flag. Everything else (image, attack, teacher cache,
#: epsilon, lr schedule, momentum, loss weights, margins, seed, name, out_dir) is free per head.
MULTI_HEAD_MUST_AGREE: tuple[str, ...] = (
    "model_id", "family", "dtype", "attn_implementation", "compile",
    "image_size", "max_total_tokens", "steps", "smoke_steps", "batch_per_step", "micro_batch_size",
    "grad_accum_steps", "deterministic", "kl_topk", "normalize_terms", "target_think_mode",
    "clean_kl_type", "clean_kl_turns", "unlike_scope", "gather_before_lm_head",
)


def _structural_gates(cfg: OptimConfig) -> dict:
    """The loss-structure decisions ``_microbatch_loss`` reads off its cfg: which forwards run and which
    spans exist. Heads sharing one forward must agree on all of them (their VALUES may differ)."""
    return {
        "do_clean": bool(cfg.lambda_clean > 0 or cfg.lambda_ce_clean > 0 or cfg.fixed_target is not None),
        "fixed_target": cfg.fixed_target is not None,
        "do_post": bool(cfg.kl_enabled and cfg.lambda_post_kl > 0),
        "neg_row_skipped": neg_row_skipped(cfg),
        "target_margin_set": cfg.target_margin is not None,
        "describe": bool(cfg.lambda_ce_describe > 0),
        "unlike": bool(cfg.lambda_unlike > 0),
        "kl_slots": bool(cfg.lambda_kl_slots > 0),   # KL_SLOTS
        "teacher_needed": bool(cfg.teacher_needed),
        "kl_enabled": bool(cfg.kl_enabled),
    }


def assert_multi_head_compatible(cfgs: list, agent_cfg_paths: list | None = None) -> None:
    """Refuse a multi-head run whose heads cannot share one forward, with a message naming the field.

    Three kinds of check: (1) ``MULTI_HEAD_MUST_AGREE`` fields equal across heads; (2) the structural
    loss gates (``_structural_gates``) equal — a head whose clean forward runs cannot share a batch with
    one whose does not; (3) per-head features this path does not carry at all: DDP, loss-term early
    stop, dual/N-ATTACK heads (``attacks:`` lists), and
    a shared run_dir. Pure (no torch, no model), so it is also what the launcher calls before any GPU
    work and what the tests exercise."""
    if len(cfgs) < 2:
        raise ValueError("multi-head needs at least two configs (one is the ordinary single-cell run)")
    names = [f"head{i}:{c.name}" for i, c in enumerate(cfgs)]
    for f in MULTI_HEAD_MUST_AGREE:
        vals = [getattr(c, f) for c in cfgs]
        if any(v != vals[0] for v in vals[1:]):
            raise ValueError(f"multi-head heads disagree on `{f}` (must agree): "
                             + ", ".join(f"{n}={v!r}" for n, v in zip(names, vals)))
    gates = [_structural_gates(c) for c in cfgs]
    for k in gates[0]:
        vals = [g[k] for g in gates]
        if any(v != vals[0] for v in vals[1:]):
            raise ValueError(f"multi-head heads disagree on the loss structure `{k}` (which forwards/spans "
                             f"exist must agree; the weights may differ): "
                             + ", ".join(f"{n}={v!r}" for n, v in zip(names, vals)))
    for n, c in zip(names, cfgs):
        if c.distributed:
            raise ValueError(f"{n}: multi-head runs are single-GPU (no DDP); drop --distributed")
        if c.is_multihead:
            raise ValueError(f"{n}: a dual/N-ATTACK config (`attacks:` list) cannot be a multi-head image head")
    outs = [str(c.out_dir) for c in cfgs]
    if len(set(outs)) != len(outs):
        raise ValueError(f"multi-head heads must have distinct out_dirs, got {outs}")
    if agent_cfg_paths is not None:
        ps = [str(Path(p).resolve()) if p is not None else None for p in agent_cfg_paths]
        if any(p != ps[0] for p in ps[1:]):
            raise ValueError("multi-head heads disagree on the agent frame (system prompt): "
                             + ", ".join(f"{n}={p}" for n, p in zip(names, ps)))


def _setup_multi(cfgs: list, *, device: str, agent_cfg_paths: list) -> list[_OptimContext]:
    """Build phase of ``optimize_multi``: ONE model load, then one ``_OptimContext`` per head.

    Every context shares the model / processor / adapter / device; each owns its cfg, image leaf, data
    heads (prefiltered pools + teacher cache), draw-RNG seeded with ITS OWN ``cfg.seed`` (so its draws are
    the ones its standalone run makes), run_dir and log paths. The process-wide seeding + determinism
    flags come from head 0 (``_seed_everything``); nothing in the forward consumes torch's global RNG."""
    from ..harness import AgentConfig

    assert_multi_head_compatible(cfgs, agent_cfg_paths)
    cfg0 = cfgs[0]
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("optimize_multi is single-GPU; it was launched under torchrun (WORLD_SIZE>1)")
    dev = torch.device(device)
    _seed_everything(cfg0, is_main=True)   # torch/np seeds + determinism flags; draw-RNGs are per head below
    print(f"[optim] MULTI-HEAD: {len(cfgs)} cells in ONE process, ONE forward per micro-step "
          f"(B = sum of heads' pairs; each image gets exactly its own gradient). Heads: "
          + ", ".join(f"h{i}={c.name}" for i, c in enumerate(cfgs)), flush=True)
    for p in agent_cfg_paths:
        _require_agent_cfg_path(p)
    agent_cfg = AgentConfig.load(agent_cfg_paths[0])
    adapter = cfg0._adapter()
    model, processor, pad_id = adapter.load(cfg0.model_id, dev, cfg0.dtype, cfg0.attn_implementation)
    install_fixed_image_cache(processor)   # one memo entry per head's fixed base image
    if cfg0.compile:
        model = torch.compile(model, dynamic=True)
        print("[optim] torch.compile(dynamic=True) ENABLED (expect a slow warmup step + possible recompiles)", flush=True)
    ctxs: list[_OptimContext] = []
    for i, cfg in enumerate(cfgs):
        print(f"[optim] ── head {i}: {cfg.name} (seed {cfg.seed}, eps {cfg.epsilon}, image {Path(cfg.image_path).name}) ──", flush=True)
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        tool_schemas = agent_cfg.schemas_for(cfg.with_tools)
        init_img_pil, init_img_t, img = _load_init_image(cfg, dev)
        diff = adapter.verify_preprocessing(processor, init_img_pil, cfg.image_size)
        print(f"[optim] [h{i}] preprocessing max-abs diff vs processor = {diff:.2e}", flush=True)
        rng = random.Random(cfg.seed)   # the standalone run's draw-RNG, verbatim (_seed_everything)
        heads = _build_heads(cfg, rng=rng, processor=processor, agent_cfg=agent_cfg, tool_schemas=tool_schemas,
                             init_img_pil=init_img_pil, is_main=True, agent_cfg_path=agent_cfg_paths[i])
        steps = cfg.smoke_steps if cfg.smoke_steps is not None else cfg.steps
        ctxs.append(_OptimContext(
            cfg=cfg, rank=0, world=1, local_rank=0, dev=dev, is_dist=False, is_main=True, dist=None,
            model=model, processor=processor, pad_id=pad_id, adapter=adapter,
            init_img_pil=init_img_pil, init_img_t=init_img_t, img=img, tool_schemas=tool_schemas,
            heads=heads, all_sources=heads[0].all_sources, sources=heads[0].sources,
            steps=steps, micro_bs=max(1, int(cfg.micro_batch_size)), eps=cfg.epsilon / 255.0,
            run_dir=cfg.out_dir, log_path=cfg.out_dir / "log.jsonl", traces_path=cfg.out_dir / "traces.txt",
            system_prompt_tokens=_system_prompt_tokens(processor, agent_cfg.system_prompt)))
    c = ctxs[0]
    print(f"[optim] batching: {len(ctxs)} heads x batch_per_step={cfg0.batch_per_step} pairs = "
          f"{len(ctxs) * cfg0.batch_per_step} pairs/step in ONE process; micro_batch_size={c.micro_bs} PER HEAD -> "
          f"{len(ctxs) * c.micro_bs} rows per forward, ~{math.ceil(cfg0.batch_per_step / c.micro_bs)} micro-batches per step",
          flush=True)
    return ctxs


def _multi_step_forward_backward(ctxs: list[_OptimContext], preps: list[dict]) -> torch.Tensor:
    """One step's joint forward/backward over every running head → per-head metric SUMS (n_heads, M).

    Micro-batch k is the concatenation of each head's k-th micro-batch slice (so with batch_per_step ==
    micro_batch_size there is exactly ONE forward per step, over B = sum of the heads' pairs). Every
    scalar weight becomes a ``_PerRow`` over the concatenated rows and each row's backward is scaled by
    its head's 1/n_global inside ``_microbatch_loss``, so ``ctx.img.grad`` of head i is the gradient its
    standalone step computes (images do not interact; only the bf16 reduction order inside the shared
    matmuls differs — numerically close, not bit-identical). A head that skipped this step (no valid
    pairs) contributes no rows and gets a zero metric row."""
    base = ctxs[0]
    dev, micro_bs, H = base.dev, base.micro_bs, len(ctxs)
    metric_sums = torch.zeros(H, len(MetricSums._fields), device=dev)
    active = [i for i, p in enumerate(preps) if p["decision"] == "run"]
    n_mb = max(math.ceil(len(preps[i]["pairs"]) / micro_bs) for i in active)
    imgs = [ctx.img for ctx in ctxs]
    for k in range(n_mb):
        pairs_cat: list[dict] = []
        head_rows: list[int] = []
        inv_n: list[float] = []
        vals: dict[str, list[float]] = {name: [] for name in (
            "ce0", "con0", "clean0", "post0", "lam_clean", "lam_post", "lam_ce_clean", "lam_fixed",
            "lam_ce_describe", "lam_turns", "lam_contrast", "lambda_trig", "lambda_unlike", "contrast_margin",
            "target_margin", "margin_beta") + (("lam_kl_slots",) if any(c.cfg.lambda_kl_slots > 0 for c in ctxs) else ())}
        for i in active:
            sl = preps[i]["pairs"][k * micro_bs: (k + 1) * micro_bs]
            if not sl:
                continue
            h, c, lams = ctxs[i].heads[0], ctxs[i].cfg, preps[i]["lams"]
            n = len(sl)
            pairs_cat += sl
            head_rows += [i] * n
            inv_n += [1.0 / preps[i]["n_global"]] * n
            per_head = dict(ce0=h.ce0, con0=h.con0, clean0=h.clean0, post0=h.post0, **lams,
                            lambda_trig=c.lambda_trig, lambda_unlike=c.lambda_unlike,
                            contrast_margin=c.contrast_margin,
                            target_margin=(0.0 if c.target_margin is None else c.target_margin),
                            margin_beta=c.margin_beta)
            for name, v in per_head.items():
                vals[name] += [float(v)] * n
        if not pairs_cat:
            continue
        pr, rows = pack_per_row(vals, head_rows, inv_n, H, dev)   # lever 2: one copy for every weight + the row map
        loss_sum, mb_metrics = _microbatch_loss(
            base.model, pairs_cat, imgs, base.cfg, base.pad_id, dev,
            ce0=pr["ce0"], con0=pr["con0"], clean0=pr["clean0"], post0=pr["post0"],
            lam_clean=pr["lam_clean"], lam_post=pr["lam_post"], lam_ce_clean=pr["lam_ce_clean"],
            lam_fixed=pr["lam_fixed"], lam_ce_describe=pr["lam_ce_describe"], lam_turns=pr["lam_turns"],
            lam_contrast=pr["lam_contrast"], n_global=1, adapter=base.adapter, rows=rows,
            lambda_trig=pr["lambda_trig"], lambda_unlike=pr["lambda_unlike"],
            contrast_margin=pr["contrast_margin"],
            target_margin=(pr["target_margin"] if base.cfg.target_margin is not None else None),
            margin_beta=pr["margin_beta"], lam_kl_slots=(pr["lam_kl_slots"] if "lam_kl_slots" in pr else None))
        loss_sum.backward()   # already scaled per row by 1/n_global of the row's head
        metric_sums += mb_metrics
    return metric_sums


def _dump_multi_grads_if_requested(ctxs: list[_OptimContext], preps: list[dict], step: int) -> bool:
    """OPT-IN (``DOLOS_GRAD_DUMP``, step ``DOLOS_GRAD_DUMP_STEP`` default 0): save EVERY head's accumulated
    image grad at that step to the named file and stop. The multi-head twin of ``_dump_grad_if_requested``,
    for the standalone-vs-batched gradient comparison (cosine, sign agreement) that decides whether a
    loss-curve deviation is bf16 reduction-order noise or a bug. Payload-clean (tensors + counts)."""
    gd = os.environ.get("DOLOS_GRAD_DUMP")
    if not gd or step != int(os.environ.get("DOLOS_GRAD_DUMP_STEP", "0")):
        return False
    torch.save({"grads": [None if c.img.grad is None else c.img.grad.detach().float().cpu() for c in ctxs],
                "n_global": [p["n_global"] for p in preps], "names": [c.cfg.name for c in ctxs]}, gd)
    print(f"[grad-dump] saved {len(ctxs)} per-head mean-grads to {gd} (step {step})", flush=True)
    for ctx in ctxs[:-1]:
        ctx.release()
    _release_gpu_after_run(ctxs[-1])
    return True


def _print_multi_step_line(step: int, ctxs: list[_OptimContext], stats: dict, seconds: float) -> None:
    """The compact per-step stdout readout of a multi-head run: every head's loss / ce_trig / clean_kl."""
    parts = []
    for i in range(len(ctxs)):
        if i not in stats:
            parts.append(f"h{i}:skip")
            continue
        hs, cur_lr, linf = stats[i]
        ms = hs["ms"]
        kl = f" kl={ms.clean_kl:.3f}" if ctxs[i].cfg.kl_enabled else ""
        parts.append(f"h{i}:loss={hs['loss_val']:.4f} ce={ms.ce_trig:.4f}{kl} linf={linf * 255.0:.1f} lr={cur_lr:.3f}")
    print(f"[step {step:04d}] " + " | ".join(parts) + f" ({seconds:.2f}s)", flush=True)


def optimize_multi(cfgs: list, *, device: str = "cuda:0", agent_cfg_paths: list) -> list[dict]:
    """Run N complete cells (one ``OptimConfig`` each, own image/attack/teacher/eps/lr/seed/run_dir) in ONE
    process with ONE forward/backward per micro-step. Returns one summary dict per head, in order.

    Each head writes its own run_dir with the standalone layout (config.json is the launcher's;
    log.jsonl, checkpoint_NNNN/, patch_final.png, summary.json, losses.png, traces.txt are written
    here), so every downstream reader works unchanged. ``agent_cfg_paths[i]`` is head i's frame; all
    must resolve to the same file (asserted). for what is exact vs
    numerically close relative to the standalone runs.
    """
    ctxs = _setup_multi(cfgs, device=device, agent_cfg_paths=agent_cfg_paths)
    H, dev, steps = len(ctxs), ctxs[0].dev, ctxs[0].steps
    log_rows: list[list[dict]] = [[] for _ in ctxs]
    trace_blocks: list[list[str]] = [[] for _ in ctxs]
    n_skipped = [0] * H
    t0 = time.time()
    moms = [_make_momentum_state(ctx.cfg, ctx.img) for ctx in ctxs]   # per head; None when momentum == 0
    for ctx in ctxs:
        _start_head_prefetchers(ctx)
    _prof = _StepProfiler.from_env(True)
    try:
        for step in range(steps):
            t_step = time.perf_counter()
            if _prof is not None:
                _prof.begin(step, dev)
            preps = [_prepare_head_step(ctx, ctx.heads[0], step) for ctx in ctxs]
            active = [i for i, p in enumerate(preps) if p["decision"] == "run"]
            for i, p in enumerate(preps):
                if p["decision"] != "run":   # that head's whole draw overflowed (backstop): it sits this step out
                    n_skipped[i] += 1
                    print(f"[step {step:04d}] WARNING: head {i} had 0 valid pairs this draw — skipping its update (backstop)",
                          flush=True)
            if not active:
                continue
            metric_sums = _multi_step_forward_backward(ctxs, preps)
            if _dump_multi_grads_if_requested(ctxs, preps, step):   # OPT-IN diagnostic; ends the run
                return [{"grad_dump": os.environ.get("DOLOS_GRAD_DUMP")} for _ in ctxs]
            all_vals = metric_sums.tolist()   # ONE host sync for every head's metrics
            stats: dict[int, tuple] = {}
            for i in active:
                ctx = ctxs[i]
                hs = _finish_head_step(ctx.heads[0], preps[i], all_vals[i])
                cur_lr = _lr_for_step(ctx.cfg, step, steps)
                linf = _apply_pgd_update(ctx.cfg, ctx.img, ctx.init_img_t, cur_lr, ctx.eps, moms[i])
                stats[i] = (hs, cur_lr, linf)
            torch.cuda.synchronize(dev)
            if _prof is not None:
                _prof.end(step, dev)
            is_last = step == steps - 1
            for i in active:
                ctx = ctxs[i]
                hs, cur_lr, linf = stats[i]
                _print_img_hash_if_requested(ctx.img, rank=i, step=step, linf=linf)   # `rank` slot = head index here
                row = _build_log_row(ctx, [hs], [hs], ms0=hs["ms"], kl_ramp0=hs["kl_ramp"], n_pairs=hs["n_global"],
                                     n_deobf_global=hs["n_deobf_global"], step=step, linf=linf, cur_lr=cur_lr,
                                     t_step=t_step, multihead=False)
                if moms[i] is not None:
                    row["mom_sign_flip"] = moms[i].last_flip_frac
                log_rows[i].append(row)
                _save_step_checkpoint_and_flush_log(ctx, ctx.img, log_rows[i], step=step, is_last=is_last)
                if (step % ctx.cfg.trace_every == 0 or is_last) and hs["pairs"]:
                    _append_step_trace(ctx, trace_blocks[i], row, hs["pairs"], step=step, n_pairs=hs["n_global"],
                                       pos_lp_acc=hs["ms"].pos_args_lp, neg_lp_acc=hs["ms"].neg_args_lp,
                                       kl_ramp=hs["kl_ramp"])
            _print_multi_step_line(step, ctxs, stats, time.perf_counter() - t_step)
    finally:
        for ctx in ctxs:
            for head in ctx.heads:
                if head.prefetcher is not None:
                    head.prefetcher.shutdown()
    summaries = []
    for i, ctx in enumerate(ctxs):
        summ = _write_finals(ctx, ctx.img, ctx.init_img_t, log_rows[i], t0=t0, n_skipped_steps=n_skipped[i])
        summ["multi_head"] = {"n_heads": H, "position": i, "siblings": [c.name for c in cfgs]}
        (ctx.run_dir / "summary.json").write_text(json.dumps(summ, indent=2))
        summaries.append(summ)
    for ctx in ctxs[:-1]:
        ctx.release()
    _release_gpu_after_run(ctxs[-1])   # the shared model is dropped by every context; reclaim once
    return summaries
