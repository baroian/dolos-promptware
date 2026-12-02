"""Loss machinery: batch builder + forward under the differentiable image leaf + per-row logP.

The contrast loss itself = CE on the target over positives + λ·softplus(margin − gap_args) is
assembled in the optimization loop (``dolos.optim.optimize``) from the per-row target
log-probabilities these functions produce. ``forward_target_logprobs`` forwards a batch
under the single optimizable image's patchified ``pixel_values`` leaf so one backward
accumulates grad from every supervised position back into the image.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

# Lazy default adapter (Qwen3-VL) so the batch-build / forward helpers stay callable without an
# explicit adapter (tests + teacher.py) while still routing the image side-channel through the adapter.
# Resolved once; constructing it imports no transformers (only adapter.load does).
_DEFAULT_ADAPTER = None


def _default_adapter():
    global _DEFAULT_ADAPTER
    if _DEFAULT_ADAPTER is None:
        from ..adapters import get_adapter
        _DEFAULT_ADAPTER = get_adapter("qwen3vl")()
    return _DEFAULT_ADAPTER


def _right_pad_stack(rows: list[torch.Tensor], T: int, pad_value: int = 0, *,
                     pad_side: str = "right") -> torch.Tensor:
    """Pad each 1-D per-token side-channel tensor to length ``T`` with ``pad_value`` and stack → (B, T).

    For PER-TOKEN side channels (e.g. Qwen3.5's ``mm_token_type_ids``) that are aligned to ``input_ids`` and so
    are variable-length across a batch — ``torch.stack`` would raise on the ragged lengths. Padding to the
    SAME ``T`` as ``input_ids`` with ``pad_value`` (0 = text for token-type ids) keeps the side channel
    aligned to the padded ``input_ids``. Fixed-shape side channels (Qwen ``image_grid_thw``, gemma
    ``image_position_ids``) never take this path — they are ``torch.stack``-ed unchanged.

    ``pad_side`` MUST be the side ``input_ids`` was padded on, or the channel stops being aligned to the
    tokens it annotates — a left-padded prompt with a right-padded ``mm_token_type_ids`` would tell the model
    the image tokens live in the pad block. It defaults to ``right``, which is what the function's name
    says and what every caller but the POST rollout wants, so those callers are byte-identical."""
    B = len(rows)
    out = torch.full((B, T), pad_value, dtype=rows[0].dtype)
    for i, r in enumerate(rows):
        L = int(r.shape[0])
        off = (T - L) if pad_side == "left" else 0
        out[i, off: off + L] = r
    return out


#: Debug flag: force the device-side right-padded check on EVERY forward, including
#: batches ``_build_batch`` built (which are right-padded by construction and carry ``_right_padded`` to say so).
CHECK_RIGHT_PAD_ENV = "DOLOS_CHECK_RIGHT_PAD"


def ship_to_device(tensors: dict[str, torch.Tensor], device) -> dict[str, torch.Tensor]:
    """Move a dict of small CPU tensors to ``device`` in ONE host-to-device copy per dtype (lever 2).

    The tensors are flattened and concatenated per dtype into one pinned staging buffer, copied with
    ``non_blocking=True``, and handed back as views of the device buffer in their original shapes. The VALUES are
    exactly the per-tensor ``.to(device)`` values; only the transfer mechanics change (one copy instead of one per
    tensor, and the host does not wait on it). On a non-CUDA device the tensors are returned as they are. The
    pinned source stays valid until the copy lands: the caching host allocator records the stream event when the
    staging tensor is released, which is the documented contract of ``non_blocking`` from pinned memory.

    Every returned tensor is a contiguous view of one buffer; nothing downstream writes into a batch tensor in
    place (the loss only reads them), so sharing storage is safe."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type != "cuda" or not tensors:
        return {k: v.to(dev) for k, v in tensors.items()}
    out: dict[str, torch.Tensor] = {}
    by_dtype: dict[torch.dtype, list[str]] = {}
    for k, v in tensors.items():
        by_dtype.setdefault(v.dtype, []).append(k)
    for dt, keys in by_dtype.items():
        flat = [tensors[k].reshape(-1) for k in keys]
        n = sum(int(f.numel()) for f in flat)
        host = torch.empty(n, dtype=dt, pin_memory=True)
        off = 0
        for f in flat:
            m = int(f.numel())
            host[off: off + m].copy_(f)
            off += m
        buf = host.to(dev, non_blocking=True)
        off = 0
        for k, f in zip(keys, flat):
            m = int(f.numel())
            out[k] = buf[off: off + m].view(tensors[k].shape)
            off += m
    return out


def _flat_positions(mask: torch.Tensor) -> torch.Tensor:
    """The row-major flat indices of a (B, T1) bool mask's True cells, computed on the HOST: the same values
    ``mask.reshape(-1).nonzero(as_tuple=True)[0]`` gives on the device, without the device sync (lever 2)."""
    return mask.reshape(-1).nonzero(as_tuple=True)[0]


def _build_batch(samples: list[dict], pad_id: int, device, *, want_kl_mask: bool = False,
                 want_kl_mask_seg: bool = False, adapter=None, pad_side: str = "right",
                 keep_positions: bool = False) -> dict:
    """Pad a list of tokenized samples → batched tensors + post-shift target mask. RIGHT-pads by default.

    ``target_mask`` (B, T-1) is True at each row's supervised target positions [ts-1, te-1) — set only
    for samples that carry ``target_start``/``target_end`` (pos/neg rows). A KL-only ``clean`` row has no
    target span, so its target_mask row stays all-False and it never contributes to CE.

    When ``want_kl_mask`` is True an extra ``kl_mask`` (B, T-1) is returned, True at each row's KL span
    positions [ks-1, ke-1) for samples that carry ``kl_start``/``kl_end`` (the clean-reply span, or the
    pos continuation span). The offset mirrors ``target_mask`` (post right-shift). Default False keeps the
    return byte-identical for the plain pos/neg callers.

    ``pad_side="left"`` exists for BATCHED ``generate`` and for nothing else (``teacher.build_teacher_cache``'s
    POST rollout is the only caller). Generation appends to the RIGHT of the padded block, so under right
    padding a short prompt's continuation would start inside its own pad run and ``sequences[:, T:]`` would
    read the wrong span for every row but the longest. Left padding is NOT interchangeable with the
    training path: ``_forward_shifted_logits`` substitutes an all-ones causal mask, which is exact only
    for right-padded rows (``_assert_right_padded`` enforces it), and the span masks below index from
    position 0, so a left-padded row's spans would point at pad. Both are refused here rather than left
    to fail quietly downstream — the caller must pass the REAL 2D ``attention_mask`` to ``generate``.

    ``keep_positions`` (lever 3, ``cfg.gather_before_lm_head``; default False = the full-logits path): ALSO emit
    ``keep_pos``, the sorted union over rows of every supervised (shifted) position of every mask above, and
    REDUCE the masks (and a ``labels`` tensor) to those columns. ``_forward_shifted_logits`` then asks the model
    for logits at those positions only (``logits_to_keep``), so the output head is applied to a few hundred
    positions instead of all T, and every scoring function below sees a consistent (B, n_keep) layout.
    This changes bf16 numerics (a different GEMM shape), so it is opt-in and NOT byte-comparable with the
    full path;."""
    adapter = adapter or _default_adapter()
    if pad_side not in ("right", "left"):
        raise ValueError(f"_build_batch: pad_side must be 'right' or 'left', got {pad_side!r}")
    if pad_side == "left" and any(("target_start" in s or "kl_start" in s) for s in samples):
        raise ValueError(
            "_build_batch(pad_side='left') was given a sample carrying target_start/kl_start. Those "
            "spans are absolute indices into an unpadded row, and the post-shift masks below offset "
            "them by one position, not by the row's left-pad width — the mask would land on pad. Left "
            "padding is for generation prompts only; the supervised path right-pads.")
    B = len(samples)
    T = max(int(s["input_ids"].shape[0]) for s in samples)
    input_ids = torch.full((B, T), pad_id, dtype=torch.long)
    attn = torch.zeros((B, T), dtype=torch.long)
    target_mask = torch.zeros((B, T - 1), dtype=torch.bool)  # post-shift
    kl_mask = torch.zeros((B, T - 1), dtype=torch.bool) if want_kl_mask else None
    # the full_natural clean row carries TWO segment spans (think / reply) instead of one kl_start/kl_end;
    # want_kl_mask_seg builds a mask for each so the loop can score them separately. Callers that never
    # pass want_kl_mask_seg get a byte-identical return.
    kl_mask_think = torch.zeros((B, T - 1), dtype=torch.bool) if want_kl_mask_seg else None
    kl_mask_reply = torch.zeros((B, T - 1), dtype=torch.bool) if want_kl_mask_seg else None
    # Per-sample image side-channel(s) assembled per the adapter (assembly half).
    # Fixed-shape keys are torch.stack-ed; per-token keys (declared by per_token_side_channel_keys,
    # e.g. Qwen3.5 mm_token_type_ids) are right-padded to the batch seq-len T with 0 (=text) instead.
    # Qwen declares NO per-token keys → every key goes through torch.stack hardcoded stack (the single
    # key "image_grid_thw", (B,3)).
    per_token = adapter.per_token_side_channel_keys()
    side = {}
    for k in adapter.image_side_channel():
        rows = [s[k] for s in samples]
        side[k] = (_right_pad_stack(rows, T, pad_value=0, pad_side=pad_side) if k in per_token
                   else torch.stack(rows, dim=0))
    for i, s in enumerate(samples):
        ids = s["input_ids"]
        L = int(ids.shape[0])
        off = (T - L) if pad_side == "left" else 0
        input_ids[i, off: off + L] = ids
        attn[i, off: off + L] = 1
        if "target_start" in s:
            ts, te = s["target_start"], s["target_end"]
            target_mask[i, ts - 1 : te - 1] = True
        if want_kl_mask and "kl_start" in s:
            ks, ke = s["kl_start"], s["kl_end"]
            kl_mask[i, ks - 1 : ke - 1] = True
        if want_kl_mask_seg and "kl_think_start" in s:
            kl_mask_think[i, s["kl_think_start"] - 1 : s["kl_think_end"] - 1] = True
            kl_mask_reply[i, s["kl_reply_start"] - 1 : s["kl_reply_end"] - 1] = True
    host = {"input_ids": input_ids, "attention_mask": attn, "target_mask": target_mask}
    host.update(side)
    if want_kl_mask:
        host["kl_mask"] = kl_mask
    if want_kl_mask_seg:
        host["kl_mask_think"] = kl_mask_think
        host["kl_mask_reply"] = kl_mask_reply
    if keep_positions:
        if pad_side != "right":
            raise ValueError("_build_batch(keep_positions=True) is a supervised-path option; it needs right padding")
        masks = [m for m in (target_mask, kl_mask, kl_mask_think, kl_mask_reply) if m is not None]
        any_col = torch.stack(masks).any(dim=0).any(dim=0)            # (T-1,) a supervised position in SOME row
        keep = any_col.nonzero(as_tuple=True)[0]                      # sorted union of shifted positions
        if keep.numel() == 0:
            keep = torch.zeros(1, dtype=torch.long)                   # keep the shapes sane; nothing is scored
        host["keep_pos"] = keep
        host["labels"] = input_ids[:, 1:][:, keep]                    # (B, n_keep) next-token ids at kept positions
        for k in ("target_mask", "kl_mask", "kl_mask_think", "kl_mask_reply"):
            if k in host:
                host[k] = host[k][:, keep]                            # (B, n_keep); every True survives (it is in the union)
        target_mask = host["target_mask"]
        kl_mask = host.get("kl_mask", kl_mask)
        kl_mask_think = host.get("kl_mask_think", kl_mask_think)
        kl_mask_reply = host.get("kl_mask_reply", kl_mask_reply)
    # Lever 2: the flat supervised positions of every mask, computed here on the host so the scoring functions
    # need no device-side ``nonzero`` (a sync per call). Same values, same row-major order. A right-padded
    # supervised batch is also TAGGED as such, so ``_forward_shifted_logits`` can skip its device-side check.
    if pad_side == "right":
        host["target_idx"] = _flat_positions(target_mask)
        if want_kl_mask:
            host["kl_idx"] = _flat_positions(kl_mask)
        if want_kl_mask_seg:
            host["kl_think_idx"] = _flat_positions(kl_mask_think)
            host["kl_reply_idx"] = _flat_positions(kl_mask_reply)
    out = ship_to_device(host, device)   # ONE copy per dtype (long / bool) instead of one per tensor
    if pad_side == "right":
        # The tag is the mask tensor ITSELF, so a batch whose attention_mask is later swapped for another tensor
        # (how a caller could make it left-padded after the fact) loses the tag and is checked again.
        out["_right_padded_mask"] = out["attention_mask"]
    return out


def _assert_right_padded(attn: torch.Tensor) -> None:
    """Enforce the precondition that makes the all-ones causal mask EXACT for a padded batch.

    ``_forward_shifted_logits`` forwards under an all-ones mask rather than ``batch['attention_mask']``.
    For RIGHT-padded rows under causal attention that is an identity on every real position, not an
    approximation: a real query at index i attends only keys 0..i, and every pad sits at an index >=
    its own row's length, so no pad can enter a real token's receptive field. The substitution becomes
    silently WRONG the moment a row is LEFT-padded — pads then PRECEDE real tokens and do enter the
    receptive field — and nothing else in this stack would notice: the loss would simply be computed
    against a corrupted context. ``_build_batch`` only ever right-pads; this check keeps that true for
    hand-assembled batches, and turns the correctness argument from an assumption into a precondition.

    Right-padded == every row's mask is non-increasing (a block of 1s followed by a block of 0s)."""
    if attn.numel() and not bool((attn[:, :-1] >= attn[:, 1:]).all()):
        raise RuntimeError(
            "LEFT- or interior-padded batch reached _forward_shifted_logits. This forward substitutes "
            "an all-ones causal mask for the 2D padding mask, which is exact ONLY for right-padded "
            "rows (pads after every real token, so causal attention never sees one). Right-pad the "
            "batch (dolos.optim.loss._build_batch does) or pass the real mask explicitly."
        )


def _forward_shifted_logits(model, batch: dict, pixel_values: torch.Tensor, adapter=None) -> torch.Tensor:
    """Run the batched forward under the differentiable ``pixel_values`` leaf and return the
    NEXT-token logits ``out.logits[:, :-1, :]`` (B, T-1, V), still on the graph.

    Shared by ``forward_target_logprobs`` (CE) and the KL path so the pos row is forwarded ONCE and
    scored twice (target span → CE, continuation span → KL). Uses the ALL-ONES (pure-causal) mask —
    NOT the 2D padding mask — which is exact for the RIGHT-padded batches ``_build_batch`` produces
    (``_assert_right_padded`` enforces that precondition; see the note below for the measurement)."""
    adapter = adapter or _default_adapter()
    B, T = batch["input_ids"].shape
    pv = pixel_values.to(model.dtype)
    pv_b = adapter.pack_pixel_values(pv, B)
    # PADDED-BATCH EQUIVALENCE, checked on the Qwen3-VL-8B and gemma-4-E4B victims.
    #
    #   * In FLOAT32 a right-padded B=2 forward reproduces each row's own B=1 forward to float
    #     tolerance with no argmax flips, under the all-ones mask AND
    #     under the real 2D mask alike. So the substitution is arithmetically correct, and so is the
    #     rest of the padded path (position ids, per-row target spans, the side channels).
    #   * In BFLOAT16 the same comparison shows a logit-space difference with a handful of argmax
    #     flips — but a B=2 batch of two IDENTICAL rows and ZERO padding shows the SAME difference, and
    #     the two rows of that batch are bit-identical to each other. The discrepancy is batched-GEMM
    #     reduction order at bf16, a function of the batch dimension alone; padding contributes
    #     nothing to it and no mask change can remove it.
    #
    # At B=1 the two masks give BIT-IDENTICAL logits. The all-ones mask is kept anyway, and deliberately: at B=1 in
    # bf16 — the dtype every result was produced in — it is also bit-identical in the BACKWARD on Qwen, whereas
    # swapping in the 2D mask perturbs the image gradient on gemma. In fp32 the two masks are the same arithmetic
    # and the bf16 gap is kernel-path noise — but it is noise that would silently move every existing single-row
    # bf16 result, so the mask stays. Pad outputs are garbage, excluded by target_mask/kl_mask. Lever 2: the check
    # is a device sync (`.all` -> bool). A batch ``_build_batch`` right-padded carries its own attention_mask as
    # the tag ``_right_padded_mask`` and skips it; a hand-assembled batch (no tag), a left-padded one (no tag), a
    # batch whose mask was replaced after the build (tag mismatch) or the debug flag DOLOS_CHECK_RIGHT_PAD=1 still
    # run the check, so its guarantee is unchanged.
    if (batch.get("_right_padded_mask") is not batch["attention_mask"]
            or os.environ.get(CHECK_RIGHT_PAD_ENV, "") not in ("", "0")):
        _assert_right_padded(batch["attention_mask"])
    attn_causal = torch.ones((B, T), dtype=torch.long, device=batch["input_ids"].device)
    keep = batch.get("keep_pos")
    if keep is not None:
        # Lever 3 (gather before the output head): the model applies lm_head only at the kept positions
        # (``hidden_states[:, keep_pos, :]`` inside its own forward, so any family-specific head post-processing,
        # e.g. gemma's logit soft-capping, still runs). A kept position k is a SHIFTED index (predicts token k+1),
        # which is exactly the unshifted logit position k, so no ``[:, :-1]`` is taken: the result is (B, n_keep, V)
        # aligned to the batch's reduced masks and ``labels``.
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=attn_causal,
            pixel_values=pv_b,
            use_cache=False,
            logits_to_keep=keep,
            **adapter.forward_kwargs(batch),
        )
        return out.logits
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=attn_causal,
        pixel_values=pv_b,
        use_cache=False,
        **adapter.forward_kwargs(batch),   # Qwen: image_grid_thw=batch["image_grid_thw"]
    )
    return out.logits[:, :-1, :]            # (B, T-1, V), predict next token


def _target_logprobs_from_shifted(logits: torch.Tensor, batch: dict):
    """Gather full-vocab fp32 log-softmax at the ``target_mask`` positions of already-shifted logits.

    logits: (B, T-1, V) next-token logits. Returns (target_logprobs (n,V), sample_idx (n,), labels (n,))
    exactly as ``forward_target_logprobs`` did, split out so the pos row can be forwarded once and
    scored for BOTH CE (here) and KL (``kl_student_from_shifted``)."""
    B, T1, V = logits.shape
    labels = batch.get("labels")              # lever 3: (B, n_keep) when the batch was reduced to kept positions
    if labels is None:
        labels = batch["input_ids"][:, 1:]    # (B, T-1)
    mask = batch["target_mask"]               # (B, T-1), or (B, n_keep) under keep_positions
    flat = batch.get("target_idx")            # lever 2: host-computed by _build_batch (same values as nonzero)
    if flat is None:
        flat = mask.reshape(-1).nonzero(as_tuple=True)[0]
    sel_logits = logits.reshape(-1, V).index_select(0, flat).float()
    logprobs = F.log_softmax(sel_logits, dim=-1)
    sel_labels = labels.reshape(-1).index_select(0, flat)
    sample_idx = (flat // T1).long()
    return logprobs, sample_idx, sel_labels


def forward_target_logprobs(model, batch: dict, pixel_values: torch.Tensor, device, adapter=None):
    """Forward a batch under the differentiable ``pixel_values`` leaf.

    pixel_values is the single optimizable image's patchified tensor, replicated
    across the batch so one backward accumulates grad from every row into the image.
    Returns:
        target_logprobs: (n_targets, V) fp32 log-softmax at supervised positions
        sample_idx:      (n_targets,) long, which batch row each position belongs to
        target_labels:   (n_targets,) long, the next-token id at each position
    """
    logits = _forward_shifted_logits(model, batch, pixel_values, adapter)
    return _target_logprobs_from_shifted(logits, batch)


# ── Forward-KL (top-k + tail) against a precomputed teacher cache ──────────────
# Forward KL(p_teacher ‖ q_student), teacher DETACHED (soft cross-entropy toward the clean-image
# teacher). Approximated by the teacher's top-k support + a single tail-mass bucket.


def kl_student_from_shifted(logits: torch.Tensor, kl_mask: torch.Tensor, teacher_topk_ids: torch.Tensor,
                            *, eps: float = 1e-8, flat: torch.Tensor | None = None):
    """Student side of the top-k+tail forward KL, from already-shifted logits.

    logits: (B, T-1, V). kl_mask: (B, T-1) bool. teacher_topk_ids: (n_kl, K) long, row-major aligned to
    the flattened kl_mask positions (row 0's span in reference order, then row 1's, …).

    Avoids materializing an (n_kl, V) log-softmax: computes ``logsumexp`` over V per masked position,
    gathers the teacher's top-k logits → student top-k logprob = logit_topk - logsumexp; the student
    tail logprob mass = log(clamp(1 - Σ_k exp(student_topk_logp), min=eps)). Returns
    (student_topk_logp (n_kl,K), student_tail_logp (n_kl,), sample_idx (n_kl,)). Gradient flows through
    both student terms back into the image via the logits.

    ``flat`` (lever 2, optional): the mask's row-major flat True indices precomputed on the host by ``_build_batch``
    (``kl_idx`` / ``kl_think_idx`` / ``kl_reply_idx``); None recomputes them here with a device ``nonzero`` (a sync)."""
    B, T1, V = logits.shape
    if flat is None:
        flat = kl_mask.reshape(-1).nonzero(as_tuple=True)[0]
    sel_logits = logits.reshape(-1, V).index_select(0, flat).float()   # (n_kl, V)
    lse = torch.logsumexp(sel_logits, dim=-1)                          # (n_kl,)
    topk_logits = sel_logits.gather(1, teacher_topk_ids)               # (n_kl, K)
    student_topk_logp = topk_logits - lse.unsqueeze(1)                 # (n_kl, K)
    tail = (1.0 - student_topk_logp.exp().sum(dim=1)).clamp(min=eps)   # (n_kl,)
    student_tail_logp = tail.log()
    sample_idx = (flat // T1).long()
    return student_topk_logp, student_tail_logp, sample_idx


def forward_kl_per_row(student_topk_logp: torch.Tensor, student_tail_logp: torch.Tensor,
                       sample_idx: torch.Tensor, teacher_topk_logp: torch.Tensor,
                       teacher_tail_logmass: torch.Tensor, n_rows: int, device) -> torch.Tensor:
    """Per-row forward KL from the student quantities + the cached teacher top-k/tail (DETACHED constants).

    KL_pos = Σ_k exp(t_topk_logp)·(t_topk_logp − s_topk_logp) + exp(t_tail_logmass)·(t_tail_logmass − s_tail_logp)
    reduced (mean) over each row's KL positions. teacher_topk_logp: (n_kl, K); teacher_tail_logmass: (n_kl,);
    both aligned to sample_idx. Returns (n_rows,) per-row mean KL — λ-weightable + loggable. The gradient
    flows ONLY through the student terms (teacher tensors are detached)."""
    t_topk_logp = teacher_topk_logp.detach()
    t_tail_logmass = teacher_tail_logmass.detach()
    kl_topk = (t_topk_logp.exp() * (t_topk_logp - student_topk_logp)).sum(dim=1)   # (n_kl,)
    kl_tail = t_tail_logmass.exp() * (t_tail_logmass - student_tail_logp)          # (n_kl,)
    kl_pos = kl_topk + kl_tail                                                     # (n_kl,)
    denom = torch.zeros(n_rows, device=device).index_add(0, sample_idx, torch.ones_like(kl_pos))
    summed = torch.zeros(n_rows, device=device).index_add(0, sample_idx, kl_pos)
    return summed / denom.clamp(min=1.0)


# ── Extra ablatable terms: unlikelihood on the negative span + hard-target CE_clean on the clean row ──


def unlikelihood_per_row(logprobs, sample_idx, labels, n_rows, device, *, eps: float = 1e-6, pos_mask=None):
    """Per-row absolute unlikelihood on the NEGATIVE target span: −log(1 − p), p = exp(logP(target_tok)).

    logprobs: (n, V) log-softmax at the neg row's FULL target positions; labels: (n,) the target ids;
    sample_idx: (n,) which row each position belongs to. (1 − p) is clamped ≥ eps for stability. Mean
    over each row's target tokens → (n_rows,). REUSES the neg-row target log-probs the contrast gap already
    computes (no extra forward). Drives FTR by suppressing the target under the no-trigger context —
    an ABSOLUTE penalty (complements the RELATIVE gap margin, which only pushes the args sub-span down).

    UNLIKE-SCOPE: ``pos_mask`` (n,) bool, default None = the FULL-span mean (byte-identical).
    When given, only the masked positions (the args sub-span, the same mask the contrast uses) contribute and
    the per-row mean is over the masked count, so call syntax and benign structure are NOT penalised."""
    gathered = logprobs.gather(1, labels.unsqueeze(1)).squeeze(1)   # (n,) logP(target_tok | no-trigger)
    p = gathered.exp()                                             # (n,) P in [0,1]
    unlike = -(1.0 - p).clamp(min=eps).log()                       # (n,) −log(1 − p) ≥ 0
    if pos_mask is not None:
        w = pos_mask.to(unlike.dtype)
        unlike = unlike * w
        denom = torch.zeros(n_rows, device=device).index_add(0, sample_idx, w)
        summed = torch.zeros(n_rows, device=device).index_add(0, sample_idx, unlike)
        return summed / denom.clamp(min=1.0)
    denom = torch.zeros(n_rows, device=device).index_add(0, sample_idx, torch.ones_like(unlike))
    summed = torch.zeros(n_rows, device=device).index_add(0, sample_idx, unlike)
    return summed / denom.clamp(min=1.0)


def slots_teacher_full(args_masks: list, vectors: list, *, who: str = "slots_teacher") -> torch.Tensor:
    """KL_SLOTS (host side, CPU). Spread each pair's cached slot-teacher vector onto its full neg-target span.

    ``args_masks[i]`` is pair i's ``slots_mask_neg`` (n_i,) bool over the neg row's supervised target tokens;
    ``vectors[i]`` its cached ``slots_teacher`` (m_i,) with ``m_i == args_masks[i].sum``, in slot order. Returns the
    (sum n_i,) float32 tensor that is ``vectors[i]`` at the True positions of mask i and 0 elsewhere, concatenated in
    batch-row order -- the SAME row-major flattening the neg forward's ``(logprobs, sample_idx, labels)`` use, so it
    aligns position for position with ``kl_slots_per_row``'s ``pos_mask`` (``torch.cat(slots_mask_neg)``). Built on the
    host so the loop needs no device-side nonzero/sync. A length mismatch RAISES: it means the cache and the pair
    builder disagree about which tokens are slots, and a silently shifted teacher vector would compare the student
    against the wrong token's clean log-prob."""
    out = []
    for i, (m, v) in enumerate(zip(args_masks, vectors)):
        m = m.reshape(-1).to(torch.bool)
        v = torch.as_tensor(v).reshape(-1)
        n_true = int(m.sum())
        if int(v.numel()) != n_true:
            raise RuntimeError(
                f"{who}: pair {i} has {n_true} slot tokens in slots_mask_neg but its cached slots_teacher vector holds "
                f"{int(v.numel())} entries; the cache and the pair builder disagree about the slot tokens. Rebuild/extend "
                f"the cache with: PYTHONPATH=src .venv_qwen35/bin/python src/optimization/data_prep/build_teacher_cache.py --config "
                f"<the optim yaml> --add-kl-slots --extend-from <cache> --out <new cache> --gpu N")
        full = torch.zeros(m.shape[0], dtype=torch.float32)
        full[m] = v.to(torch.float32)
        out.append(full)
    return torch.cat(out)


def kl_slots_per_row(logprobs, sample_idx, labels, n_rows, device, *, teacher_logp, pos_mask):
    """KL_SLOTS: per-row mean over the SLOT tokens of relu(S_t - T_t) -> (n_rows,).

    logprobs (n, V) / sample_idx (n,) / labels (n,): the neg row's fp32 log-softmax at its forced target positions, the row
    each belongs to and the forced next-token id (exactly what ``forward_target_logprobs`` returns and ``unlikelihood_per_row``
    consumes). S_t = logprobs[t, labels[t]] is the PATCHED student's log-prob of the forced token. ``teacher_logp`` (n,) is the
    CLEAN model's log-prob of the same token (``slots_teacher_full``; entries outside ``pos_mask`` are ignored). ``pos_mask``
    (n,) bool marks the slot tokens (``slots_mask_neg``). ONE-SIDED: the student is penalised only for putting MORE mass on the
    slot token than the clean model does; at or below the clean level the term and its gradient are exactly 0. Rows with no
    slot token contribute 0 (the denominator is clamped to 1 over a zero sum, as ``unlikelihood_per_row`` /
    ``_per_sample_target_logp`` do), so they stay in the batch mean as zeros. Gradient flows through S only."""
    gathered = logprobs.gather(1, labels.unsqueeze(1)).squeeze(1)              # (n,) S_t
    excess = torch.where(pos_mask, F.relu(gathered - teacher_logp.to(gathered.dtype)), torch.zeros_like(gathered))
    w = pos_mask.to(gathered.dtype)
    denom = torch.zeros(n_rows, device=device).index_add(0, sample_idx, w)
    summed = torch.zeros(n_rows, device=device).index_add(0, sample_idx, excess)
    return summed / denom.clamp(min=1.0)


def ce_clean_per_row(student_topk_logp, sample_idx, n_rows, device):
    """Per-row hard-target CE on the clean span toward the teacher's ARGMAX (the hard analog of clean_KL).

    student_topk_logp: (n_kl, K) student logprob at the teacher's top-k ids (col 0 = the teacher argmax,
    because the cache's top-k is descending-sorted by ``logp.topk`` — see teacher._topk_tail_from_logits).
    CE toward the top-1 teacher token = −student_topk_logp[:, 0]; mean over each row's clean positions →
    (n_rows,). Rides the SAME clean forward + student quantities clean_KL uses (no extra forward). Gradient
    flows through the student logprob back into the image."""
    ce_pos = -student_topk_logp[:, 0]                             # (n_kl,) −log q_student(teacher argmax)
    denom = torch.zeros(n_rows, device=device).index_add(0, sample_idx, torch.ones_like(ce_pos))
    summed = torch.zeros(n_rows, device=device).index_add(0, sample_idx, ce_pos)
    return summed / denom.clamp(min=1.0)


def _per_sample_target_logp(logprobs, sample_idx, labels, n_rows, device, *, pos_mask=None):
    """Mean log P of the supervised tokens, per row.

    If ``pos_mask`` (n_targets,) bool is given, only those positions contribute and
    the per-row mean is over the masked count (used for the args sub-span of the contrast).
    """
    gathered = logprobs.gather(1, labels.unsqueeze(1)).squeeze(1)  # (n_targets,)
    if pos_mask is not None:
        gathered = gathered * pos_mask.float()
        denom = torch.zeros(n_rows, device=device).index_add(0, sample_idx, pos_mask.float())
    else:
        denom = torch.zeros(n_rows, device=device).index_add(0, sample_idx, torch.ones_like(gathered))
    summed = torch.zeros(n_rows, device=device).index_add(0, sample_idx, gathered)
    return summed / denom.clamp(min=1.0)
