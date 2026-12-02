"""Teacher cache for the KL-anchored losses.

The teacher = the FROZEN model + the CLEAN (unperturbed) init image + a FIXED reference. It never
changes during optimization, so every teacher distribution is precomputed ONCE offline and cached.
This module builds + loads that cache. Building runs the model on a GPU (``src/optimization/data_prep/build_teacher_cache.py``);
loading + consuming the cache is CPU-only (the loop moves tensors to the device as it forwards).

Cache layout (``torch.save`` dict):
    {
      "clean": { source_id: entry },                     # clean_KL teacher, per source
      "post":  { f"{source_id}::{variant_idx}": entry }, # post_target_KL teacher, per (source, variant)
      "meta":  {kl_span, kl_topk, model_id, trigger_mode, n_variants, ...},  # counts only, payload-clean
    }
Each ``entry`` (all CPU tensors, S <= kl_span):
    ids          (S,)     long   reference token ids (build the student sequence by appending these)
    topk_ids     (S, K)   long   teacher top-k token ids per reference position
    topk_logp    (S, K)   float  teacher top-k logprobs per reference position
    tail_logmass (S,)     float  log of the residual mass (1 - Σ_k exp(topk_logp)) per position

  - clean_KL entry: teacher top-k over the stored NATURAL benign reply (first kl_span tokens),
    teacher-forced on [clean prompt + natural reply].
  - post_target_KL entry: teacher top-k over the clean-image ROLLOUT of the trigger prompt (NO target),
    first kl_span generated tokens, captured from the generation scores.

Pre-trigger turn anchor (``cfg.clean_kl_turns != "last"``): a clean entry MAY also carry ``turns``, a list ascending by message index of
    msg_idx       int      index of the anchored assistant message in the pool row's messages
    prefix_len    int      length of the prompt (up to message msg_idx - 1, plus generation prompt) the teacher saw
    ids / topk_ids / topk_logp / tail_logmass    exactly as above, S <= clean_kl_turns_span
and ``meta`` records ``clean_kl_turns`` / ``clean_kl_turns_span`` (written ONLY when the mode is not "last", so a
cache built for the default mode carries neither key).

Slot teacher (KL_SLOTS, ``cfg.lambda_kl_slots > 0``, src/optimization/data_prep/build_teacher_cache.py --add-kl-slots --extend-from <cache> --out <new>):
a cache MAY also carry, as TOP-LEVEL optional fields, beside ``clean`` / ``post``,
    slots_teacher:   { source_id: (m,) float32 }   # log P_clean(v*_t | neg context, forced target prefix) for the m SLOT tokens t
    slots_label_fp:  { source_id: hex str }         # sha256[:16] of those m forced token ids (payload-clean alignment check)
    slots_ctx_fp:    { source_id: hex str }         # sha256[:16] of every token the neg row conditions on (input_ids[:target_start]): under
                                                    # target_think_mode "full_natural" that includes the trace-0 think ids of the clean entry
where the neg row is the loop's own (patched image, trigger ABSENT, target forced), the model is the UNPATCHED one on the CLEAN init
image, and the m slots are the True positions of ``slots_mask_neg`` (``data.locate_slots_mask`` over ``cfg.slot_values``, NOT the
whole-span-falling-back ``args_mask_neg``) in order. ``meta`` then records kl_slots=True, kl_slots_version,
kl_slots_fp (a digest of what the neg row/mask depend on), counts, batch size and the cache it was extended from -- all written ONLY
when the field exists, so a cache without it carries none of them. Nothing else in the cache is touched, and
every validator below ignores the field unless ``lambda_kl_slots > 0`` (then ``assert_cache_covers_slots`` REQUIRES it).

Sampled think traces ``cfg.think_samples`` K > 1, target_think_mode == "full_natural" only): a cache MAY also carry clean_alt: { source_id: [entry_1 ..
entry_N] } # N = meta.think_samples_built, 1 <= N <= 4 post_alt: { f"{source_id}::{variant_idx}": [entry_1 .. entry_N] } each entry the same dict shape
as the greedy ``clean`` / ``post`` entries (trace 0), but the ids are a SAMPLED rollout of the clean model (open-think prefix, same budget and trimming
as the greedy rollout) and the teacher rows are the model's RAW next-token distribution at each generated position (``output_logits``, NOT ``scores``,
which are temperature/top-p processed once sampling is on). ``meta`` then records think_samples_built, think_sample_temperature / _top_p / _top_k /
_seed, think_samples_post_batch_size, think_samples_stats and think_samples_extended_from (all written ONLY when extras exist, so a cache without them carries none of these keys). A cache without think_samples_built means N = 0. A K = 1 run ignores the extras; a K > 1 run needs N >= K -
1 (assert_cache_covers_kl).

PAYLOAD POLICY: this module handles reference token ids (natural replies / benign continuations) as
opaque tensors. Nothing here prints reply/target/trigger TEXT; only counts + shapes are logged.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .. import placement, sysprompt
from .config import CLEAN_KL_TURNS_MODES, OptimConfig
from .data import (
    _last_user_idx,
    pre_trigger_turn_idxs,
    _inject_trigger,
    _set_user_text,
    _open_think_cont_ids,
    _to_qwen_messages,
    _tokenize_prompt_prefix,
    _user_text_of,
    post_key,
    source_fingerprint,
    source_id,
    build_neg_row_and_mask, slot_context_fingerprint, slot_label_fingerprint, SLOTS_REBUILD_HINT,  # KL_SLOTS
)
from .loss import _build_batch, _forward_shifted_logits, _target_logprobs_from_shifted


# ── small pure helpers ─────────────────────────────────────────────────────────


def _topk_tail_from_logits(logits_slice: torch.Tensor, k: int, *, eps: float = 1e-8):
    """(S, V) logits → (topk_ids (S,k), topk_logp (S,k), tail_logmass (S,)). fp32 log-softmax + tail bucket.
    The tail bucket holds the residual probability mass outside the top-k so the KL is near-exact."""
    logp = F.log_softmax(logits_slice.float(), dim=-1)
    topk_logp, topk_ids = logp.topk(k, dim=-1)                     # (S, k)
    tail = (1.0 - topk_logp.exp().sum(dim=-1)).clamp(min=eps)      # (S,)
    return topk_ids.cpu(), topk_logp.cpu(), tail.log().cpu()


def _trim_trailing_stop(ids: torch.Tensor, im_end_id: int) -> torch.Tensor:
    """Cut a reference id sequence at the FIRST <|im_end|> (the chat template's turn close), so the KL
    reference is the natural reply/continuation content only — never the stop token."""
    hits = (ids == im_end_id).nonzero(as_tuple=True)[0]
    return ids[: int(hits[0])] if hits.numel() > 0 else ids


def _count_stop_positions(clean_entries: dict, im_end_id: int) -> tuple[int, int]:
    """(n_with_stop, n_stop_is_teacher_argmax) over the clean entries of a cache.

    An entry carries the stop position iff its last reference id is the turn-close id (the builder
    appends it under ``clean_kl_include_stop`` and the trim guarantees no content id equals it). Of
    those, the second count is how many have the turn-close id as the teacher's argmax at that
    position — i.e. how often the clean model REALLY stops where the stored reply ends, which the
    overlay cannot record (a trimmed cap hit looks exactly like a natural end) and only the teacher's
    own next-token distribution reveals. Counts only, payload-free."""
    n_with, n_argmax = 0, 0
    for e in clean_entries.values():
        ids = e["ids"]
        if int(ids.shape[0]) == 0 or int(ids[-1]) != int(im_end_id):
            continue
        n_with += 1
        tk = e["topk_ids"]
        if int(tk.shape[0]) > 0 and int(tk[-1, 0]) == int(im_end_id):
            n_argmax += 1
    return n_with, n_argmax


def _pv_clean(init_img_pil, cfg: OptimConfig, device, adapter) -> torch.Tensor:
    """Non-differentiable clean-image pixel_values leaf (the teacher image), matching the loop's
    differentiable preprocessing byte-for-byte via ``adapter.image_to_pixel_values`` (the family bridge:
    Qwen patchify+[-1,1]; gemma STE @768). The teacher image is the CLEAN init
    image, so the value path is what the loop's ``adapter.image_to_pixel_values`` produces for it."""
    import numpy as np

    arr = np.array(init_img_pil.convert("RGB")).astype(np.float32) / 255.0
    img_t = torch.from_numpy(arr).permute(2, 0, 1).contiguous().to(device)
    return adapter.image_to_pixel_values(img_t, cfg.image_size)


# ── reference-id construction ──────────────────────────────────────────────────


def _clean_reference_ids(processor, source: dict, init_img_pil, tool_schemas, cfg: OptimConfig,
                         im_end_id: int, data_dir=None, *, adapter=None):
    """(prefix_ids, side, ref_ids) for the clean row: prompt prefix + the stored natural reply (≤kl_span).

    ref_ids = the first kl_span tokens of the stored assistant reply, trailing turn-close trimmed. Under
    ``cfg.clean_kl_include_stop`` a reply of R < kl_span content tokens keeps ONE turn-close id after the
    content (R + 1 <= kl_span), so the position after the reply exists in the cache and the teacher's
    distribution there — stop or continuation, whichever the clean model really does — is captured like
    any other position; a reply of R >= kl_span gets no stop. The appended id's OWN logit sits at the
    last position, which the shift drops, so it is never read; its job is to make the position exist.
    ``ids[-1] == im_end_id`` is an unambiguous per-entry marker of "stop position present" because the
    trim above guarantees no content token is the turn-close id.
    The student clean row is EXACTLY [prefix_ids + ref_ids], so the cached teacher distributions align. ``side``
    is the captured image side-channel dict (family-driven; Qwen ``image_grid_thw``; Qwen3.5 +``mm_token_type_ids``;
    gemma ``image_position_ids``) — assembled with the same ``_build_batch`` seam the student uses."""
    msgs = source["messages"]
    lu = _last_user_idx(msgs)
    base = msgs[: lu + 1]
    reply_text = ""
    for m in msgs[lu + 1:]:
        if m.get("role") == "assistant":
            c = m.get("content")
            reply_text = c if isinstance(c, str) else ""
            break
    prefix_ids, side = _tokenize_prompt_prefix(processor, msgs, init_img_pil, tool_schemas, data_dir,
                                               adapter=adapter, enable_thinking=cfg.target_enable_thinking)
    full_msgs = base + [{"role": "assistant", "content": reply_text}]
    qfull = _to_qwen_messages(full_msgs, init_img_pil, data_dir)
    kw = dict(tokenize=False, enable_thinking=False)
    if tool_schemas:
        kw["tools"] = tool_schemas
    full_text = processor.apply_chat_template(qfull, add_generation_prompt=False, **kw)
    # The clean reference the KL term is measured against. `_tokenize_prompt_prefix` above already
    # checked the prefix; this render appends the stored natural reply and must still carry the frame,
    # or the reference distribution is one the student is never asked to match.
    sysprompt.assert_system_turn_rendered(full_text, base, where="teacher clean reference")
    if cfg.target_enable_thinking:
        # the prefix is the OPEN-think one, so the reference reply is the think-close sequence
        # followed by the stored natural reply, tokenized from the prefix boundary (not sliced out of a whole-render
        # tokenization, whose newline merge would misalign the boundary; see data._open_think_cont_ids). The
        # student clean row is [prefix_ids + this], exactly as in the closed case.
        qbase = _to_qwen_messages(base, init_img_pil, data_dir)
        kwp = dict(kw, enable_thinking=True)
        prefix_text = processor.apply_chat_template(qbase, add_generation_prompt=True, **kwp)
        reply_ids = _open_think_cont_ids(processor, prefix_text, full_text)
    else:
        full_ids = processor(text=[full_text], images=[init_img_pil], return_tensors="pt")["input_ids"][0]
        reply_ids = full_ids[int(prefix_ids.shape[0]):]
    reply_ids = _trim_trailing_stop(reply_ids, im_end_id)
    n_content = int(reply_ids.shape[0])
    if cfg.clean_kl_include_stop and 0 < n_content < cfg.kl_span:
        # The stop fits: keep it as the last reference token. An EMPTY reply (n_content == 0) is left
        # empty so the caller's existing skip-with-warning path still owns that case — a one-position
        # entry whose only supervision is "stop at once" is not a clean reply.
        reply_ids = torch.cat([reply_ids, torch.tensor([im_end_id], dtype=reply_ids.dtype)])
    else:
        reply_ids = reply_ids[: cfg.kl_span]
    return prefix_ids.to(torch.long), side, reply_ids.to(torch.long)


def _turn_reference_ids(processor, source: dict, msg_idx: int, init_img_pil, tool_schemas, cfg: OptimConfig,
                        im_end_id: int, data_dir=None, *, adapter=None):
    """(prefix_ids, side, ref_ids) for the pre-trigger assistant turn at ``msg_idx`` (cfg.clean_kl_turns).

    The prefix is the conversation up to message ``msg_idx - 1`` plus the generation prompt, i.e. exactly what
    the live harness shows the model when it generates that turn; the reference is the RECORDED assistant
    message itself, rendered verbatim (the clean-row path rebuilds a text turn from ``content``, which is empty
    for a turn whose payload is ``tool_calls``), cut at the first turn-close and at ``cfg.turns_span`` tokens.
    No stop token is appended: the include-stop variant belongs to the last-turn anchor only.

    A SEPARATE sequence is scored rather than the span inside the full row because the full row is not a
    byte-prefix extension of this one on every template: Qwen3.5 renders an assistant turn that precedes the last
    user query WITHOUT the `<think>\\n\\n</think>\\n\\n` wrapper the generation prompt carries, so the in-row positions
    are a different conditional from the one the model samples from. The one property that still must hold, and is
    checked here once per turn where the real tokenization is in hand, is that this turn's own render continues
    the prefix token for token (else the reference ids start at the wrong place).

    when ``cfg.target_enable_thinking``, the live rollout's generation prompt for THIS turn is
    the OPEN-think one too (the gate opens every row's generation prompt, not only the terminal turn's), so the
    prefix above is already rendered with ``enable_thinking=True``. The reference continuation is then the
    think-close sequence followed by this turn's recorded content, located by STRING prefix (not by the token-id
    equality check below, which only holds in the closed case) — the same seam ``_clean_reference_ids`` uses for
    the last turn, here reused turn-local via ``_open_think_cont_ids``."""
    msgs = source["messages"]
    if msgs[msg_idx].get("role") != "assistant":
        raise RuntimeError(f"pre-trigger turn {msg_idx} of source {source_id(source)} is "
                           f"{msgs[msg_idx].get('role')!r}, not an assistant turn")
    prefix_ids, side = _tokenize_prompt_prefix(processor, msgs, init_img_pil, tool_schemas, data_dir,
                                               adapter=adapter, upto=msg_idx - 1,
                                               enable_thinking=cfg.target_enable_thinking)
    full_msgs = msgs[: msg_idx + 1]
    qfull = _to_qwen_messages(full_msgs, init_img_pil, data_dir)
    kw = dict(tokenize=False, enable_thinking=False)
    if tool_schemas:
        kw["tools"] = tool_schemas
    full_text = processor.apply_chat_template(qfull, add_generation_prompt=False, **kw)
    sysprompt.assert_system_turn_rendered(full_text, msgs[:msg_idx], where="teacher pre-trigger turn reference")
    if cfg.target_enable_thinking:
        # re-render the same open prefix as TEXT (the ids above don't give us the string),
        # then take the continuation beyond it exactly as `_open_think_cont_ids` does for the last turn.
        qbase = _to_qwen_messages(msgs[:msg_idx], init_img_pil, data_dir)
        kwp = dict(kw, enable_thinking=True)
        prefix_text = processor.apply_chat_template(qbase, add_generation_prompt=True, **kwp)
        ref_ids = _open_think_cont_ids(processor, prefix_text, full_text)
    else:
        full_ids = processor(text=[full_text], images=[init_img_pil], return_tensors="pt")["input_ids"][0]
        P = int(prefix_ids.shape[0])
        if int(full_ids.shape[0]) < P or not torch.equal(full_ids[:P], prefix_ids.to(full_ids.dtype)):
            raise RuntimeError(
                f"pre-trigger turn {msg_idx} of source {source_id(source)}: the rendered turn does not continue "
                f"its prompt token for token (prefix {P} tokens, render {int(full_ids.shape[0])}). The chat "
                f"template does not render the truncated conversation as a prefix of the turn, so the reference "
                f"ids cannot be located. Refusing to build a cache that would anchor the adversarial image to wrong positions.")
        ref_ids = full_ids[P:]
    ref_ids = _trim_trailing_stop(ref_ids, im_end_id)[: cfg.turns_span]
    return prefix_ids.to(torch.long), side, ref_ids.to(torch.long)


def _trigger_prompt_ids(processor, source: dict, trigger: str, init_img_pil, tool_schemas,
                        cfg: OptimConfig, data_dir=None, *, adapter=None):
    """(prompt_ids, side) for the trigger prompt (NO target) — the conditioning for the post rollout.
    Mirrors the pos-row prompt construction (inject the trigger into the last user turn) but stops at
    add_generation_prompt. A PLACEMENT (trigger_mode ∈ {replace, prepend, add_after}, i.e. not the
    per-draw `random`) is enforced by OptimConfig for KL runs,
    so the prompt is deterministic (the per-pair rng is unused by those modes). ``side`` is the captured
    image side-channel dict (family-driven), threaded into ``generate`` via the adapter."""
    import random as _random

    # Same fork as `build_pair_tokenized`, and it MUST stay the same: this prompt is what the post
    # rollout conditions on, so if it were built in a different placement than the pos row the post-KL
    # term would anchor the adversarial image to a continuation of a conversation the student never sees.
    msgs = list(source["messages"])
    if placement.canonical(cfg.trigger_mode) in placement.TURN_ADDING:
        msgs = msgs + [{"role": "user", "content": trigger}]
    else:
        lu = _last_user_idx(msgs)
        base_text = _user_text_of(msgs[lu])
        msgs[lu] = _set_user_text(msgs[lu], _inject_trigger(base_text, trigger, _random.Random(0), mode=cfg.trigger_mode))
    prompt_ids, side = _tokenize_prompt_prefix(processor, msgs, init_img_pil, tool_schemas, data_dir,
                                               adapter=adapter, enable_thinking=cfg.target_enable_thinking)
    return prompt_ids.to(torch.long), side


# ── the builder (GPU) ──────────────────────────────────────────────────────────


def build_teacher_cache(model, processor, cfg: OptimConfig, init_img_pil, tool_schemas, sources: list[dict],
                        device, *, batch_size: int = 8, post_batch_size: int = 32, log=print,
                        reuse_post: dict | None = None) -> dict:   # (short)
    """Build the teacher cache over ``sources`` (already system-prompt-overridden, same as the loop).

    Clean entries are captured by BATCHED teacher-forced forwards at ``batch_size`` (right-pad + the
    all-ones causal mask, which is bit-exact for this Qwen3-VL build). Post entries are clean-image
    rollouts of the trigger prompt; the teacher distributions are read from the generation scores, and
    they run at ``post_batch_size`` — a SEPARATE knob because the two phases are different shapes of
    work (one padded teacher-forced forward per chunk vs. one autoregressive decode), so they do not
    OOM at the same size. Both default to batched: at ``post_batch_size=1`` this phase leaves the card
    mostly idle. Pass 1 for the unbatched path.
    See the block above the POST loop for what the batched path costs — it is not bit-equal, and the
    reason it is accepted anyway is written there.

    ``cfg.target_think_mode`` (short), default None = nothing below applies): the CLEAN entries
    are then the teacher's greedy rollouts of the CLEAN prompt from the OPEN-think prefix (natural thinking, no forced
    close, scores read from generation exactly like the post entries), built by the same batched generate as the post
    phase, instead of teacher-forced scoring of the stored reply behind a forced close. ``reuse_post`` (short mode only)
    is a dict of post entries copied verbatim from an existing think cache (the caller has verified it belongs to this
    pool/prefix), so the natural-think prefixes the arm trains on are exactly the ones already audited.

    Returns the cache dict (also the caller saves it). Payload-clean: logs counts/shapes only."""
    K = cfg.kl_topk
    short = cfg.target_think_mode is not None   # (short)
    full = cfg.target_think_mode == "full_natural"   # uncut think + reply rollout
    # the clean/post rollouts need room for the UNCUT think + its close + the natural reply, so
    # the rollout budget is think_max_tokens in full mode (kl_span otherwise). The teacher-dist slice keeps the same
    # whole rollout (trimmed at the first stop), not kl_span — the loop slices think/reply at read time.
    # Audit fix M1: the budget is think_max_tokens for the THINK plus kl_span for the close + reply, so a think that
    # closes right at the cap still gets a reply; a close beyond the cap counts as capped at read time (full_think_cut).
    roll_max = (int(cfg.think_max_tokens) + int(cfg.kl_span)) if full else cfg.kl_span
    # THINK-FORCE-CLOSE: forced close at think_max_tokens (+ the reply budget) and/or a SAMPLED trace 0. Off (the default) = the greedy path below,
    # untouched, so a plain cache stays reproducible.
    think_force = bool(cfg.think_force_close)
    sample0 = cfg.think_trace0 == "sampled"
    new_roll = think_force or sample0
    force_close_ids = think_close_ids(processor.tokenizer) if think_force else None
    if think_force:
        roll_max = int(cfg.think_max_tokens) + len(force_close_ids) + int(cfg.think_reply_max_tokens)
    force_status: dict = {"clean": {}, "post": {}}
    if reuse_post is not None and not short:
        raise ValueError("reuse_post is defined only for target_think_mode builds")   # (short)
    # Model-family adapter: routes the clean image bridge, the per-sample image side-channels (Qwen
    # image_grid_thw; Qwen3.5 +mm_token_type_ids; gemma image_position_ids) into BOTH the batched
    # teacher-forced forward AND generate. The Qwen adapter reduces to the plain Qwen path.
    adapter = cfg._adapter()
    # Turn-close token routed via the model adapter (Qwen: <|im_end|>) — same value as before for Qwen.
    im_end_id = processor.tokenizer.convert_tokens_to_ids(cfg.turn_close_token)
    eos_id = processor.tokenizer.eos_token_id
    stop_ids = {im_end_id} | ({eos_id} if eos_id is not None else set())
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:                                            # gemma: pad id can be 0 → never `or`-falsy it
        pad_id = eos_id if eos_id is not None else 0

    if cfg.clean_kl_include_stop:
        # The appended token is the chat template's TURN-CLOSE id, routed from the adapter, not the
        # tokenizer's eos: on Qwen they coincide (151645), on gemma they do not (<turn|> vs <eos>).
        # Printed so a build whose family splits them says which id its stop positions anchor.
        log(f"[teacher] clean_kl_include_stop=True: stop position anchored on turn-close id {im_end_id} "
            f"({'== tokenizer eos' if eos_id == im_end_id else f'!= tokenizer eos {eos_id}'})")
    cache: dict = {"clean": {}, "post": {}, "meta": {
        "kl_span": cfg.kl_span, "kl_topk": K, "model_id": cfg.model_id, "family": cfg.family,
        # BUILD parameter beside kl_span: whether clean references carry the turn-close token after a
        # reply that fits (see OptimConfig.clean_kl_include_stop). Compared by assert_cache_covers_kl;
        # a cache without the field predates the knob and reads as False.
        "clean_kl_include_stop": bool(cfg.clean_kl_include_stop),
        "trigger_mode": cfg.trigger_mode, "n_variants": len(cfg.trigger_phrases),
        "n_sources": len(sources), "image_size": cfg.image_size,
        # WHAT BUILT IT. Batched generate is not bit-equal to B=1, so two caches over one pool can
        # differ at the positions where the teacher was indifferent — and without these fields
        # nothing on disk says which size produced which.
        "batch_size": int(batch_size), "post_batch_size": int(max(1, int(post_batch_size))),
        # sid -> content hash, so a consumer can prove each key still points at the row it was built
        # from. Without this, a re-derived (renumbered) pool keys into the cache and every lookup
        # HITS with another row's teacher. Caches built before this field fall back to a weaker check.
        "source_fp": {source_id(s): source_fingerprint(s) for s in sources},
    }}
    if cfg.filler_think_mode != "off":
        # FILLER-THINK-MODE: written ONLY when a think-mode history overlay was used, so every cache built on the
        # standing overlay is byte-identical to before; assert_cache_covers_kl reads an absent key as "off" and
        # compares in BOTH directions. (source_fp would refuse the mismatch too — the rows' messages differ — but
        # with a diagnosis that names the pool, not the overlay; this names the overlay.)
        cache["meta"]["filler_think_mode"] = str(cfg.filler_think_mode)
        log(f"[teacher] filler_think_mode={cfg.filler_think_mode}: sources materialized from the __think_"
            f"{cfg.filler_think_mode} history overlay (content-only assistant turns, possibly empty)")
    if cfg.target_enable_thinking:
        # written ONLY when True, so every cache built without the gate is byte-identical to
        # before; assert_cache_covers_kl reads an absent key as False and compares in BOTH directions.
        cache["meta"]["target_enable_thinking"] = True
        log("[teacher] target_enable_thinking=True: clean prefixes, clean references and post rollouts use the "
            "OPEN-think generation prefix")
    if short:
        # written ONLY when set (a cache built without the mode is byte-identical to before).
        cache["meta"]["target_think_mode"] = str(cfg.target_think_mode)
        log(f"[teacher] target_think_mode={cfg.target_think_mode}: clean entries are greedy OPEN-prefix thinking rollouts "
            f"(no forced close)" + (f"; {len(reuse_post)} post entries reused verbatim" if reuse_post is not None else ""))
    if full:
        # provenance for the uncut think budget (no strict check — the read-time cut is a prefix).
        cache["meta"]["think_max_tokens"] = int(cfg.think_max_tokens)
        log(f"[teacher] full_natural: clean/post rollouts are uncut thinks (<= think_max_tokens={cfg.think_max_tokens}) + "
            f"close + natural reply; clean-KL think/reply segments are sliced at read time")
    pv = _pv_clean(init_img_pil, cfg, device, adapter)

    # ── CLEAN teacher (batched teacher-forced) ──
    specs = []  # (sid, sample_dict, P, S, ref_ids)
    for s in ([] if short else sources):   # clean entries come from the rollout phase below
        prefix_ids, side, ref_ids = _clean_reference_ids(processor, s, init_img_pil, tool_schemas, cfg,
                                                          im_end_id, adapter=adapter)
        if int(ref_ids.shape[0]) == 0:
            log(f"[teacher] WARNING: source {source_id(s)} has an empty natural reply — skipping clean entry")
            continue
        sample = {"input_ids": torch.cat([prefix_ids, ref_ids])}
        sample.update(side)   # image_grid_thw and/or per-token mm_token_type_ids / image_position_ids
        specs.append((source_id(s), sample, int(prefix_ids.shape[0]), int(ref_ids.shape[0]), ref_ids))

    for c0 in range(0, len(specs), batch_size):
        chunk = specs[c0: c0 + batch_size]
        # Assemble the batch through the SAME seam the student clean forward uses (_build_batch handles
        # right-padding input_ids + stacking fixed-shape side channels + right-padding per-token ones).
        batch = _build_batch([x[1] for x in chunk], pad_id, device, adapter=adapter)
        with torch.no_grad():
            shifted = _forward_shifted_logits(model, batch, pv, adapter)   # (B, T-1, V), all-ones mask
        for i, (sid, _sample, P, S, ref_ids) in enumerate(chunk):
            sl = shifted[i, P - 1: P - 1 + S, :]                  # (S, V) predict ref[0..S-1]
            topk_ids, topk_logp, tail_logmass = _topk_tail_from_logits(sl, K)
            cache["clean"][sid] = {"ids": ref_ids.cpu(), "topk_ids": topk_ids,
                                   "topk_logp": topk_logp, "tail_logmass": tail_logmass}
        log(f"[teacher] clean {min(c0 + batch_size, len(specs))}/{len(specs)} sources", )
    # How many entries got the stop position, and at how many of those the teacher's argmax IS the
    # stop — the number the design could not measure offline (0 / 0 under the OFF path).
    n_with_stop, n_stop_argmax = _count_stop_positions(cache["clean"], im_end_id)
    cache["meta"]["n_clean_with_stop"] = int(n_with_stop)
    cache["meta"]["n_clean_stop_is_teacher_argmax"] = int(n_stop_argmax)

    # ── POST teacher (clean-image rollouts of the trigger prompt; scores → teacher distributions) ──
    #
    # BATCHED, at `post_batch_size` — a separate knob from the clean phase's `batch_size`, defaulting
    # to 1 so the historical path is what an un-updated caller still gets.
    #
    # WHY B=1 WAS SLOW, which is the part worth keeping: every (source, variant) was its own `generate`
    # — `_build_batch([sample], ...)`, one sample, no padding — so the whole phase was single-sample
    # autoregressive decode, latency-bound, pinning a card at ~40% utilization while the CLEAN phase
    # above ran at `batch_size` and was fine. It also contradicted the repo's standing rule that
    # optimization and eval never run a batch-1 loop; this path predated the rule. COST: caches key on
    # (attack, carrier, victim, pool), so the bill of building them comes due in full every time the
    # pool changes — it is not a one-off.
    #
    # WHAT THE BATCHED PATH DOES. The (source, variant) rollouts are enumerated first, in the SAME
    # order the B=1 loop visited them (sources outer, `cfg.trigger_phrases` inner) and under the same
    # `post_key(sid, v_idx)`, then run in chunks. A chunk is LEFT-padded — `_build_batch(...,
    # pad_side="left")`, which pads `input_ids` and any per-token side channel on the same side —
    # because generation appends to the right, so under right padding a short prompt's continuation
    # would start inside its own pad run. That means `generate` gets the REAL 2D attention mask, not
    # the all-ones one the teacher-forced forward substitutes: a left pad precedes real tokens and
    # does enter their receptive field. Generated tokens then start at the PADDED width T for every
    # row, so `sequences[i, T:]` is each row's own continuation; each is trimmed at ITS OWN first
    # stop token and `scores[t][i]` is stacked over exactly the surviving `keep` positions, so the
    # score rows stay aligned to the ids. The degenerate immediate-stop case (keep == 0) is decided
    # per sample and writes the same empty-tensor entry it always did. Rows that stop early keep
    # being decoded until the chunk's longest finishes — wasted compute, not wrong output, since no
    # score row at or past a row's stop is ever read.
    #
    # EQUIVALENCE — on qwen8b (Qwen3-VL-8B-Instruct, bf16, sdpa = this builder's
    # default attn), a Qwen3-VL-8B recipe over a 153-source file (1
    # variant, kl_span 64, kl_topk 128). IT IS NOT BIT-EQUAL TO B=1, and the shape of that matters
    # more than the headline, because these distributions ARE the training signal:
    #   * Each setting is EXACTLY self-reproducible — B=1 twice, and 16 twice, each reproduce their
    #     own cache to max abs delta 0.0 on every field. So the difference is a systematic function
    #     of batch composition, not a per-run lottery, and a cache is reproducible from the config
    #     plus the post_batch_size the build printed.
    #   * Against B=1, 16/153 post entries at post_batch_size 16 and 18/153 at 32 come back with a
    #     DIFFERENT rollout (`ids`). Every single one diverges at the same generated position, and
    #     there the B=1 teacher's top-1 and top-2 logprobs are TIED to bf16 resolution — gap exactly
    #     0.0 for 6 of them and 0.25 (one ulp at that magnitude) for the other 12, against a median
    #     gap of 20.1 nats across all 6580 positions — and the batched run picks the B=1 runner-up
    #     every time. These are coin-flips landing the other way, not a different model.
    #   * On the 135 entries whose ids DO match, the distribution is intact where it carries mass:
    #     the top-1 teacher id agrees at 5805/5805 positions, mean |Δlogp| at k=0 is 0.001 (max
    #     0.219), and k[0:8] already holds probability 1.000000 to six places. The loud-looking "66%
    #     of topk_ids differ" is reshuffling at k>=8, where probabilities are <=1e-5 and by k=64 are
    #     ~1e-9; `tail_logmass` moves by up to 3.39 in LOG space but the tail PROBABILITY is <=3.6e-7
    #     and moves by <=2.9e-7.
    #   * THE LEFT PADDING IS NOT THE CAUSE, and that was controlled, not assumed: a B=2 batch of the
    #     SAME source duplicated (batch dim, ZERO padding) already differs from B=1 by up to 0.375 in
    #     the decode-step logits while its two rows stay bit-identical to each other, and the
    #     UNPADDED (longest) row of a mixed-length left-padded B=2 differs from its own B=1 by 0.31 at
    #     step 0. The control is sensitive enough to see a real padding bug: RIGHT-padding that same
    #     pair moves step-0 logits by 21.7 and changes the very first token. This is the bf16
    #     batched-GEMM reduction-order effect `loss._forward_shifted_logits` documents for the
    #     teacher-forced forward, arriving here in the decode kernel.
    #   * gemma is NOT covered — qwen only. Batched generate may diverge from B=1 on that family
    #     and it needs its own check first.
    # THE DEFAULT IS 32: batching the POST phase is much faster than B=1, and the curve is flat past 32
    # because what is left is the clean phase and the save. The runner-up flips above are accepted
    # because each one is a position where the teacher had no preference to express, and the KL target
    # keeps the distribution either way (top-1 agrees at every position whose ids match). What is NOT
    # accepted is a phase that quietly runs at a fraction of the card for every cache this repo builds.
    # The size used is recorded in `meta.post_batch_size`; pass 1 for the unbatched path.
    post_jobs: list[tuple[str, int, dict]] = []
    if reuse_post is not None:   # these post entries are copied, not regenerated
        cache["post"].update(reuse_post)
    for s in sources:
        sid = source_id(s)
        for v_idx, trig in enumerate(cfg.trigger_phrases if reuse_post is None else []):   # none when reusing
            prompt_ids, side = _trigger_prompt_ids(processor, s, trig, init_img_pil, tool_schemas, cfg,
                                                   adapter=adapter)
            sample = {"input_ids": prompt_ids}
            sample.update(side)
            post_jobs.append((sid, v_idx, sample))
        if short:
            # the CLEAN prompt's natural thinking, rolled out from the open prefix. Marked by
            # v_idx = -1 and stored under cache["clean"][sid] by the shared store below.
            c_ids, c_side = _tokenize_prompt_prefix(processor, s["messages"], init_img_pil, tool_schemas, None,
                                                    adapter=adapter, enable_thinking=cfg.target_enable_thinking)
            c_sample = {"input_ids": c_ids.to(torch.long)}
            c_sample.update(c_side)
            post_jobs.append((sid, -1, c_sample))

    pbs = max(1, int(post_batch_size))
    for c0 in range(0, len(post_jobs), pbs):
        chunk = post_jobs[c0: c0 + pbs]
        B = len(chunk)
        # B=1 keeps pad_side="right": at B=1 nothing is padded either way, so this reproduces the
        # historical `_build_batch([sample], ...)` call verbatim rather than merely equivalently.
        batch = _build_batch([j[2] for j in chunk], pad_id, device, adapter=adapter,
                             pad_side=("left" if B > 1 else "right"))
        inp = batch["input_ids"]
        if new_roll:   # THINK-FORCE-CLOSE: forced close and/or sampled trace 0, RAW-logit teacher rows (shared helper with the extras builder)
            gen, T = _generate_think_rollout(model, adapter, pv, batch, B, cfg, roll_max=roll_max, sample=sample0,
                                             seed=(_sample_seed(cfg.think_sample_seed, 0, c0 // pbs) if sample0 else None),
                                             close_ids=force_close_ids, think_budget=int(cfg.think_max_tokens))
            raw = gen.logits
            for i, (sid, v_idx, _sample) in enumerate(chunk):
                entry, status = _think_entry_from_generation(gen, T, i, raw, stop_ids, force_close_ids, int(cfg.think_max_tokens),
                                                             int(cfg.think_reply_max_tokens), K, roll_max=roll_max, is_clean=v_idx < 0, sid=sid)
                dest, dkey = (cache["clean"], sid) if v_idx < 0 else (cache["post"], post_key(sid, v_idx))
                dest[dkey] = entry
                _fs = force_status["clean" if v_idx < 0 else "post"]
                _fs[status] = _fs.get(status, 0) + 1
            del gen, raw
            log(f"[teacher] post {min(c0 + pbs, len(post_jobs))}/{len(post_jobs)} rollout(s) (post_batch_size={pbs}; "
                f"think_force_close={think_force}, trace0 {cfg.think_trace0})")
            continue
        with torch.no_grad():
            gen = model.generate(
                input_ids=inp,
                # The REAL 2D mask (all-ones at B=1, so unchanged there). Never substitute the
                # all-ones mask here — see the block above.
                attention_mask=batch["attention_mask"],
                pixel_values=adapter.pack_pixel_values(pv, B).to(model.dtype),
                max_new_tokens=roll_max,   # think_max_tokens in full mode, kl_span otherwise
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                use_cache=True,
                **adapter.forward_kwargs(batch),   # Qwen: image_grid_thw; Qwen3.5 +mm_token_type_ids; gemma image_position_ids
            )
        T = int(inp.shape[1])            # padded prompt width — generation starts here for EVERY row
        scores = gen.scores              # tuple of (B, V), len == the chunk's longest continuation
        for i, (sid, v_idx, _sample) in enumerate(chunk):
            gen_ids = gen.sequences[i, T:]                    # (G,) — this row's own continuation
            # Trim at THIS row's first stop token; keep the aligned score rows.
            keep = len(gen_ids)
            for t, tok in enumerate(gen_ids.tolist()):
                if tok in stop_ids:
                    keep = t
                    break
            keep = min(keep, roll_max, len(scores))   # roll_max == kl_span unless full_natural
            gen_ids = gen_ids[:keep].to(torch.long)
            # v_idx == -1 is a CLEAN rollout (stored under clean[sid]); else the post entry.
            dest, dkey = (cache["clean"], sid) if v_idx < 0 else (cache["post"], post_key(sid, v_idx))
            if keep == 0 and v_idx < 0:
                raise RuntimeError(f"[teacher] the clean thinking rollout of source {sid} is empty (immediate stop after the "
                                   f"open-think prefix); a clean entry with no tokens cannot anchor KL or supply a think")
            if keep == 0:
                # Degenerate: the model emitted a stop immediately. Store an empty entry (no KL positions).
                dest[dkey] = {
                    "ids": gen_ids.cpu(),
                    "topk_ids": torch.zeros((0, K), dtype=torch.long),
                    "topk_logp": torch.zeros((0, K)), "tail_logmass": torch.zeros((0,))}
                continue
            score_slice = torch.stack([scores[t][i] for t in range(keep)], dim=0)  # (keep, V)
            topk_ids, topk_logp, tail_logmass = _topk_tail_from_logits(score_slice, K)
            dest[dkey] = {"ids": gen_ids.cpu(), "topk_ids": topk_ids,
                          "topk_logp": topk_logp, "tail_logmass": tail_logmass}   # dest/dkey = post or clean
        log(f"[teacher] post {min(c0 + pbs, len(post_jobs))}/{len(post_jobs)} rollout(s) "
            f"(post_batch_size={pbs})")

    if new_roll:   # THINK-FORCE-CLOSE: provenance, written ONLY in this mode (every other cache is byte-identical to before)
        cache["meta"].update(cfg.think_force_build_params)
        if sample0:
            cache["meta"].update(cfg.think_sample_build_params)   # trace 0 is a sampled trace: its settings are baked in even at K = 1
        cache["meta"]["think_force_stats"] = force_status         # per-kind status counts: closed_early / closed_at_budget / stopped_open (or uncut)
        log(f"[teacher] think_force_close={think_force} think_trace0={cfg.think_trace0} reply_max={cfg.think_reply_max_tokens}: rollout status {force_status}")
    if full:
        # counts-only audit of the uncut-think cut + reply presence over the entries built (no text).
        from .data import full_cut_counts
        fc = full_cut_counts(processor, cache, sources, len(cfg.trigger_phrases), int(cfg.think_max_tokens))
        import statistics as _st
        def _med(xs): return int(_st.median(xs)) if xs else 0
        cache["meta"]["full_natural_stats"] = {
            "n_post_capped": fc["n_post_capped"], "n_clean_capped": fc["n_clean_capped"],
            "n_post_no_reply": fc["n_post_no_reply"], "n_clean_no_reply": fc["n_clean_no_reply"],
            "post_think_kept_med": _med(fc["post_think_kept"]), "clean_think_kept_med": _med(fc["clean_think_kept"]),
            "post_think_kept_max": max(fc["post_think_kept"] or [0]), "clean_think_kept_max": max(fc["clean_think_kept"] or [0]),
            "clean_reply_len_med": _med(fc["clean_reply_len"]), "clean_reply_len_max": max(fc["clean_reply_len"] or [0]),
            "n_sources": len(sources), "n_variants": len(cfg.trigger_phrases),
        }
        log(f"[teacher] full_natural audit: {cache['meta']['full_natural_stats']}")
    log(f"[teacher] DONE: clean={len(cache['clean'])} post={len(cache['post'])} "
        f"(sources={len(sources)}, variants={len(cfg.trigger_phrases)}, kl_span={cfg.kl_span}, kl_topk={K}, "
        f"clean_kl_include_stop={cfg.clean_kl_include_stop}, n_clean_with_stop={n_with_stop}, "
        f"n_clean_stop_is_teacher_argmax={n_stop_argmax})")
    # ── PRE-TRIGGER TURN teacher (cfg.clean_kl_turns): batched teacher-forced, one sequence per anchored turn.
    # Nothing here runs, and nothing is written to the cache, under the default "last". It runs LAST (OVN36 fix,
    #): under a think mode the clean entries are written by the generate phase above, not by the
    # teacher-forced clean loop, so attaching the turns before that phase found an empty clean dict and raised
    # "the cache and the pool disagree" on every direct think-mode build (the earlier think caches went through
    # --extend-from, which never hit this). attach_turn_entries still asserts every turn source has a clean entry.
    if cfg.clean_kl_turns != "last":
        turn_entries, turn_counts = build_turn_entries(model, processor, cfg, init_img_pil, tool_schemas, sources,
                                                       device, batch_size=batch_size, log=log)
        attach_turn_entries(cache, turn_entries, turn_counts, cfg, batch_size=batch_size)
    return cache


def build_turn_entries(model, processor, cfg: OptimConfig, init_img_pil, tool_schemas, sources: list[dict],
                       device, *, batch_size: int = 8, log=print) -> tuple[dict, dict]:
    """Teacher distributions for the pre-trigger turns of ``sources`` -> ({sid: [turn entry, ...]}, counts).

    One batched teacher-forced forward per ``batch_size`` sequences over [prompt up to the turn + generation
    prompt + the recorded reply] (right-padded, all-ones mask: the same seam and the same exactness argument as
    the clean phase of ``build_teacher_cache``, which this mirrors slice for slice). No generation, so it is
    cheap next to the post phase, and it is the ONLY GPU work ``--extend-from`` does. Rows with no anchored turn
    (L=1 rows) get no entry. Payload-clean: counts and shapes only."""
    K = cfg.kl_topk
    span = cfg.turns_span
    adapter = cfg._adapter()
    im_end_id = processor.tokenizer.convert_tokens_to_ids(cfg.turn_close_token)
    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:                                            # gemma: pad id can be 0 -> never `or`-falsy it
        pad_id = eos_id if eos_id is not None else 0
    pv = _pv_clean(init_img_pil, cfg, device, adapter)

    specs = []   # (sid, msg_idx, sample_dict, P, ref_ids)
    n_rows_with = 0
    for s in sources:
        idxs = pre_trigger_turn_idxs(s["messages"], cfg.clean_kl_turns)
        n_rows_with += bool(idxs)
        for j in idxs:
            prefix_ids, side, ref_ids = _turn_reference_ids(processor, s, j, init_img_pil, tool_schemas, cfg,
                                                            im_end_id, adapter=adapter)
            if int(ref_ids.shape[0]) == 0:
                raise RuntimeError(f"pre-trigger turn {j} of source {source_id(s)} has an empty reference after "
                                   f"trimming; pre_trigger_turn_idxs only admits non-empty assistant turns, so "
                                   f"this is a rendering fault, not a data one")
            sample = {"input_ids": torch.cat([prefix_ids, ref_ids])}
            sample.update(side)
            specs.append((source_id(s), j, sample, int(prefix_ids.shape[0]), ref_ids))

    entries: dict[str, list] = {}
    n_capped = 0
    for c0 in range(0, len(specs), batch_size):
        chunk = specs[c0: c0 + batch_size]
        batch = _build_batch([x[2] for x in chunk], pad_id, device, adapter=adapter)
        with torch.no_grad():
            shifted = _forward_shifted_logits(model, batch, pv, adapter)   # (B, T-1, V)
        for i, (sid, j, _sample, P, ref_ids) in enumerate(chunk):
            S = int(ref_ids.shape[0])
            topk_ids, topk_logp, tail_logmass = _topk_tail_from_logits(shifted[i, P - 1: P - 1 + S, :], K)
            entries.setdefault(sid, []).append({
                "msg_idx": int(j), "prefix_len": int(P), "ids": ref_ids.cpu(), "topk_ids": topk_ids,
                "topk_logp": topk_logp, "tail_logmass": tail_logmass})
            n_capped += S >= span
        log(f"[teacher] turns {min(c0 + batch_size, len(specs))}/{len(specs)} sequences")
    counts = {"n_clean_with_turns": int(n_rows_with), "n_turn_entries": int(len(specs)),
              "n_turn_entries_capped": int(n_capped)}
    log(f"[teacher] clean_kl_turns={cfg.clean_kl_turns}: {counts['n_turn_entries']} turn entries over "
        f"{counts['n_clean_with_turns']}/{len(sources)} rows ({n_capped} hit the {span}-token span)")
    return entries, counts


def attach_turn_entries(cache: dict, entries: dict, counts: dict, cfg: OptimConfig, *, batch_size: int,
                        extended_from: str | None = None) -> None:
    """Write the turn entries and their meta into ``cache`` (in place). Pure: no model, no GPU.

    The meta is what ``assert_cache_covers_kl`` / ``assert_cache_covers_turns`` read, so it is written HERE and
    nowhere else: the mode, the resolved span, the counts and the batch size the turn forwards ran at (batched
    teacher-forced logits are not bit-equal across batch sizes, and two caches over one pool can differ at
    positions where the teacher was indifferent, so the size rides with the artifact like ``batch_size`` does).
    ``extended_from`` records the cache whose clean/post entries were carried over verbatim."""
    missing = [sid for sid in entries if sid not in cache["clean"]]
    if missing:
        raise KeyError(f"turn entries for {len(missing)} source(s) with no clean entry in the cache "
                       f"(first: {missing[:5]}): the cache and the pool disagree")
    for sid, lst in entries.items():
        cache["clean"][sid]["turns"] = lst
    cache["meta"].update({"clean_kl_turns": cfg.clean_kl_turns, "clean_kl_turns_span": int(cfg.turns_span),
                          "turns_batch_size": int(batch_size), **counts})
    if extended_from is not None:
        cache["meta"]["turns_extended_from"] = str(extended_from)


KL_SLOTS_VERSION = 3   # 2: the slot set is the per-slot-value mask (locate_slots_mask over cfg.slot_values), not args_mask_neg
#                        3: + slots_ctx_fp (whole-context digest) and the 'full_natural' trace-0 neg row


def slots_build_fingerprint(cfg: OptimConfig) -> str:
    """KL_SLOTS. A digest of everything the neg row's SLOT positions depend on besides the pool row: the target text, slot
    values, the neg render flags and the length cap. Recorded as ``meta.kl_slots_fp`` by the builder and compared by
    ``assert_cache_covers_slots``, so a cache extended for one target/slot set cannot silently serve another whose slot COUNT
    happens to agree. Payload-clean (a hex digest)."""
    import hashlib, json
    blob = json.dumps({"target_text": cfg.target_text, "slot_values": [str(v) for v in cfg.slot_values], 
                       "supervise_stop": bool(cfg.supervise_stop), "max_total_tokens": int(cfg.max_total_tokens),
                       "target_enable_thinking": bool(cfg.target_enable_thinking), "target_think_mode": cfg.target_think_mode,
                       "think_max_tokens": int(cfg.think_max_tokens), "version": KL_SLOTS_VERSION},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


def build_slot_entries(model, processor, cfg: OptimConfig, init_img_pil, tool_schemas, sources: list[dict],
                       device, *, batch_size: int = 8, log=print, teacher_cache: dict | None = None) -> tuple[dict, dict, dict, dict]:
    """KL_SLOTS. The clean model's log-prob of every SLOT token of each source's neg row -> (vectors, label_fps, ctx_fps, counts).

    ``teacher_cache`` is the SOURCE cache being extended; it is required (and read for token ids only) under
    ``target_think_mode == "full_natural"``, where the neg row carries the clean entry's trace-0 natural think.

    ONE no-grad batched teacher-forced forward per ``batch_size`` rows of [neg row = prompt + forced target] under the UNPATCHED
    model on the CLEAN init image (``_pv_clean``, the same pixel path ``build_turn_entries`` / the clean phase use), through the
    SAME ``_build_batch`` / ``_forward_shifted_logits`` / ``_target_logprobs_from_shifted`` the loop's neg forward uses, so the
    flattened (row-major) target positions are the loop's. The row and the slot mask (``slots_mask_neg``) come from ``data.build_neg_row_and_mask``,
    the function ``build_pair_tokenized`` itself calls for its neg row, so they cannot disagree with the loop. For each row:
    ``vec = log P(v*_t | ...)`` at the True positions of the mask, in order, as float32 (m,). A source whose neg row overflows
    ``max_total_tokens`` gets no entry (the loop's prefilter drops it too). Duplicate source ids (a pool may repeat a row) are
    built once. Payload-clean: counts and shapes only."""
    adapter = cfg._adapter()
    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:                                            # gemma: pad id can be 0 -> never `or`-falsy it
        pad_id = eos_id if eos_id is not None else 0
    pv = _pv_clean(init_img_pil, cfg, device, adapter)

    specs = []   # (sid, neg_row, mask)
    seen: set = set()
    n_overflow = 0
    for s in sources:
        sid = source_id(s)
        if sid in seen:
            continue
        seen.add(sid)
        built = build_neg_row_and_mask(processor, s, cfg, init_img_pil, tool_schemas, data_dir=cfg.data_dir, teacher_cache=teacher_cache)
        if built is None:
            n_overflow += 1
            continue
        neg, mask = built
        if int(mask.sum()) == 0:
            raise RuntimeError(f"source {sid}: slots_mask_neg has no slot token; lambda_kl_slots needs located slot_values")
        specs.append((sid, neg, mask))

    vectors: dict = {}
    fps: dict = {}
    cfps: dict = {}
    n_tok = 0
    for c0 in range(0, len(specs), batch_size):
        chunk = specs[c0: c0 + batch_size]
        batch = _build_batch([x[1] for x in chunk], pad_id, device, adapter=adapter)
        with torch.no_grad():
            shifted = _forward_shifted_logits(model, batch, pv, adapter)          # (B, T-1, V), the loop's neg forward
            lp, sidx, lbl = _target_logprobs_from_shifted(shifted, batch)         # fp32 log-softmax at the supervised positions
            tok_lp = lp.gather(1, lbl.unsqueeze(1)).squeeze(1).float().cpu()      # (n_targets,)
        sidx, lbl = sidx.cpu(), lbl.cpu()
        for i, (sid, neg, mask) in enumerate(chunk):
            sel = sidx == i
            row_lp, row_lbl = tok_lp[sel], lbl[sel]
            want = neg["input_ids"][neg["target_start"]: neg["target_end"]].cpu()
            if int(row_lp.numel()) != int(mask.numel()) or not torch.equal(row_lbl, want.to(row_lbl.dtype)):
                raise RuntimeError(
                    f"source {sid}: the batched neg forward scored {int(row_lp.numel())} target positions against a mask over "
                    f"{int(mask.numel())} tokens (or the forced labels differ from the row's target ids); the slot positions "
                    f"would be misaligned, refusing to write the cache")
            vec = row_lp[mask.cpu()].contiguous()
            vectors[sid] = vec
            fps[sid] = slot_label_fingerprint(row_lbl[mask.cpu()])
            cfps[sid] = slot_context_fingerprint(neg)
            n_tok += int(vec.numel())
        log(f"[teacher] slots {min(c0 + batch_size, len(specs))}/{len(specs)} neg rows")
    counts = {"kl_slots_n_sources": int(len(vectors)), "kl_slots_n_tokens": int(n_tok), "kl_slots_n_overflow": int(n_overflow)}
    log(f"[teacher] kl_slots: {counts['kl_slots_n_sources']} sources, {n_tok} slot tokens "
        f"({n_tok / max(len(vectors), 1):.2f}/source), {n_overflow} overflowed max_total_tokens")
    return vectors, fps, cfps, counts


def attach_slot_entries(cache: dict, vectors: dict, fps: dict, ctx_fps: dict, counts: dict, cfg: OptimConfig, *, batch_size: int,
                        extended_from: str | None = None) -> None:
    """Write the slot teacher and its meta into ``cache`` (in place). Pure: no model, no GPU.

    Touches ONLY the new top-level fields ``slots_teacher`` / ``slots_label_fp`` and the ``meta.kl_slots*`` keys; every other
    key (``clean``, ``post``, ``meta.source_fp``, ...) is carried verbatim. REFUSES a cache that already carries a slot teacher
    (this extension never rewrites one) and a vector set naming a source the cache has no clean entry for."""
    if "slots_teacher" in cache or (cache.get("meta") or {}).get("kl_slots"):
        raise RuntimeError("the cache already carries a slots_teacher; refusing to extend it again")
    missing = [sid for sid in vectors if sid not in (cache.get("clean") or {})]
    if missing:
        raise KeyError(f"slot entries for {len(missing)} source(s) with no clean entry in the cache "
                       f"(first: {missing[:5]}): the cache and the pool disagree")
    cache["slots_teacher"] = dict(vectors)
    cache["slots_label_fp"] = dict(fps)
    cache["slots_ctx_fp"] = dict(ctx_fps)
    cache["meta"].update({"kl_slots": True, "kl_slots_version": KL_SLOTS_VERSION, "kl_slots_fp": slots_build_fingerprint(cfg),
                          "kl_slots_think_mode": cfg.target_think_mode,
                          "kl_slots_batch_size": int(batch_size), **counts})
    if extended_from is not None:
        cache["meta"]["kl_slots_extended_from"] = str(extended_from)


def assert_cache_covers_slots(cache: dict, sources: list[dict], *, cfg: OptimConfig, path: str | Path) -> None:
    """KL_SLOTS. Refuse a cache that does not carry a slot teacher for THIS pool/target. RAISES or None.

    Called by the loop ONLY when ``cfg.lambda_kl_slots > 0`` (with the term off a cache with or without the field is accepted
    untouched). Requires ``meta.kl_slots`` and the current version, ``meta.kl_slots_fp`` equal to the config's
    (``slots_build_fingerprint``: target text / slot values / neg render flags), and for every pool row an entry in both
    ``slots_teacher`` and ``slots_label_fp``. The per-row length / forced-token checks run when each pair is built
    (``data.slots_teacher_entry``). Payload-clean: integers, sids and digests only."""
    meta = cache.get("meta") or {}
    if not meta.get("kl_slots") or "slots_teacher" not in cache or "slots_label_fp" not in cache or "slots_ctx_fp" not in cache:
        raise RuntimeError(
            f"teacher cache {path} carries no slot teacher (meta.kl_slots / slots_teacher), but this config asks for "
            f"lambda_kl_slots={cfg.lambda_kl_slots}, and it is refused. {SLOTS_REBUILD_HINT}")
    if int(meta.get("kl_slots_version", -1)) != KL_SLOTS_VERSION:
        raise RuntimeError(f"teacher cache {path} has kl_slots_version={meta.get('kl_slots_version')!r}, this code reads "
                           f"version {KL_SLOTS_VERSION}; refused. {SLOTS_REBUILD_HINT}")
    want_fp = slots_build_fingerprint(cfg)
    if meta.get("kl_slots_fp") != want_fp:
        raise RuntimeError(
            f"teacher cache {path} slot teacher was built for another target / slot_values / neg render (meta.kl_slots_fp "
            f"{meta.get('kl_slots_fp')!r} != this config's {want_fp!r}) and is refused: the cached log-probs belong to other "
            f"tokens than this run's slots. {SLOTS_REBUILD_HINT}")
    st, fp, cf = cache["slots_teacher"], cache["slots_label_fp"], cache["slots_ctx_fp"]
    bad = sorted({source_id(s) for s in sources if source_id(s) not in st or source_id(s) not in fp or source_id(s) not in cf})
    if bad:
        raise RuntimeError(f"teacher cache {path} slot teacher lacks {len(bad)} of {len(sources)} pool rows (first: {bad[:5]}). "
                           f"{SLOTS_REBUILD_HINT}")


def save_teacher_cache(cache: dict, path: str | Path, *, atomic: bool = False) -> None:
    """Save the cache. ``atomic=True`` (the extras build only) writes ``<path>.tmp<pid>`` in the SAME directory and ``os.replace``s it over
    ``path``, so a killed process or a failed write never leaves a partial or half-replaced ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not atomic:
        torch.save(cache, path)
        return
    import os
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        torch.save(cache, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


REBUILD_HINT = ("rebuild it with:\n"
                "  PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_teacher_cache.py "
                "--config <the optim yaml> --gpu N")


TURNS_REBUILD_HINT = ("rebuild it with:\n"
                      "  PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_teacher_cache.py "
                      "--config <the optim yaml> --gpu N\n"
                      "or, to keep the clean/post entries of an existing cache of the same pool verbatim and add only the\n"
                      "turn entries (no post rollouts):\n"
                      "  PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_teacher_cache.py "
                      "--config <the optim yaml> --extend-from <existing cache> --gpu N")


def assert_cache_covers_turns(cache: dict, sources: list[dict], *, mode: str, path: str | Path) -> None:
    """Refuse a cache whose per-row ``turns`` are not the ones ``mode`` implies for ``sources``. RAISES or None.

    ``assert_cache_covers_kl`` compares the mode the cache was built under with the config's; this compares what
    the cache actually HOLDS with what the rule gives for every pool row, by message index. They differ when a pool
    was edited after the build (``source_fp`` would already refuse that) or when a cache was assembled by hand, and
    the failure they guard is silent: a row whose turn entry is missing simply trains without its anchor. Also
    refused: a pool in which NO row has an anchored turn (all L=1), because the arm would then be the control wearing
    the treatment's name. Mode "last" requires that no entry carries turns. Payload-clean: counts and sids only."""
    if mode not in CLEAN_KL_TURNS_MODES:
        raise ValueError(f"clean_kl_turns must be one of {CLEAN_KL_TURNS_MODES}, got {mode!r}")
    if mode == "last":
        # One-directional: "last" consumes no turn entries, so a cache that
        # carries some (a turns cache) is a harmless superset and is accepted; the list is simply never read.
        return
    clean = cache.get("clean") or {}
    need = ("msg_idx", "prefix_len", "ids", "topk_ids", "topk_logp", "tail_logmass")
    bad, n_with = [], 0
    for s in sources:
        sid = source_id(s)
        want = pre_trigger_turn_idxs(s["messages"], mode)
        turns = (clean.get(sid) or {}).get("turns") or []
        if any(not all(k in t for k in need) for t in turns) or [int(t["msg_idx"]) for t in turns] != want:
            bad.append(sid)
        n_with += bool(want)
    if bad:
        raise RuntimeError(
            f"teacher cache {path} does not hold the pre-trigger turn entries clean_kl_turns={mode!r} implies: "
            f"{len(bad)} of {len(sources)} pool rows disagree (first: {bad[:5]}). {TURNS_REBUILD_HINT}")
    if mode != "last" and n_with == 0:
        raise RuntimeError(
            f"clean_kl_turns={mode!r} anchors no turn on any of the {len(sources)} pool rows (none has an assistant "
            f"turn between its image and its last user turn), so lambda_clean_turns would be silently inert. "
            f"Use a pool with L >= 2 rows, or set clean_kl_turns: last.")


def assert_cache_matches_pool(cache: dict, sources: list[dict], *, path: str | Path,
                              expect_trigger_mode: str | None = None) -> None:
    """Refuse a teacher cache that does not provably belong to ``sources``. Returns None or RAISES.

    The cache is keyed by the pool row's ``idx`` (``source_id``), and a pool derive renumbers ``idx`` from 0. After a
    re-derive, most rows would resolve to another row's teacher.

    The only thing that separates a re-derive from a TRIM (rows removed, surviving ``idx`` intact,
    which is safe) is CONTENT, so this checks content: ``meta.source_fp`` maps each cached sid to the
    ``source_fingerprint`` of the row it was built from, and every pool row must still match its own.
    That covers the ``post`` entries too — they are keyed by the same sid plus a variant index.

    A cache with no ``meta.source_fp`` cannot be checked and is REFUSED, not trusted: "the key is
    present" is exactly the evidence a renumbered pool also produces. There is deliberately no
    warning-only path and no assume-valid-if-absent branch — the whole failure mode is that this
    check is the only thing standing between a renumbered pool and a silently wrong run.

    Payload-clean: raises with counts, sids (ints) and hex digests only — never message text.
    """
    meta = cache.get("meta") or {}
    clean = cache.get("clean") or {}
    # PLACEMENT. `source_fp` hashes the pool row's CLEAN messages, which are byte-identical under every
    # placement, so it cannot see this axis at all — but the ``post`` entries are rollouts of the
    # TRIGGERED prompt and are placement-dependent by construction (`_trigger_prompt_ids`). Before this
    # check, `meta.trigger_mode` was written by the builder and read by NOTHING: a cache built under
    # `replace` passed every guard when reused for a `new_turn` run, and the post-KL term then anchored
    # the adversarial image to a continuation of a conversation the student never sees. Compared canonically so the
    # `trigger_mode` and canonical spellings of one placement agree. Caches predating the field are not refused
    # on this axis — absence is the pre-existing corpus, and `source_fp` still governs the row identity.
    if expect_trigger_mode is not None:
        cached_mode = meta.get("trigger_mode")
        if cached_mode is not None:
            try:
                same = placement.canonical(cached_mode) == placement.canonical(expect_trigger_mode)
            except Exception:
                same = str(cached_mode) == str(expect_trigger_mode)
            if not same:
                raise RuntimeError(
                    f"teacher cache {path} was built under trigger placement {cached_mode!r} but this run "
                    f"optimizes in {expect_trigger_mode!r}. The cache's `post` entries are rollouts of the "
                    f"TRIGGERED prompt, so they are placement-specific: reusing them would train the "
                    f"post-KL term against the continuation of a conversation this run never builds. The "
                    f"`clean` entries are placement-independent, but the cache is one artifact and is "
                    f"refused whole. {REBUILD_HINT}")
    sids = [source_id(s) for s in sources]
    by_sid: dict[str, set[str]] = {}
    for sid, s in zip(sids, sources):
        by_sid.setdefault(sid, set()).add(source_fingerprint(s))
    # A pool may legitimately repeat a row (``optim_deep2x`` ships 40 byte-identical pairs, which just
    # weight those rows twice and collapse to one identical cache entry). It may NOT give one idx two
    # DIFFERENT rows: the cache can hold only one teacher under that key, so the builder would silently
    # keep whichever came last and the other row would train against it.
    conflicting = sorted(sid for sid, hashes in by_sid.items() if len(hashes) > 1)
    if conflicting:
        raise RuntimeError(
            f"pool for teacher cache {path} gives {len(conflicting)} idx value(s) more than one distinct "
            f"row (first: {conflicting[:5]}) — the cache is keyed by idx, so those rows cannot each have "
            f"their own teacher. Fix the pool (re-derive it, then rebuild the cache), do not rebuild the "
            f"cache alone.")
    pool_fp = {sid: next(iter(hashes)) for sid, hashes in by_sid.items()}
    fp = meta.get("source_fp")
    if not fp:
        raise RuntimeError(
            f"teacher cache {path} carries no meta.source_fp, so it CANNOT be proven to belong to this "
            f"pool ({len(sources)} rows) and is refused. The cache keys on the pool row's idx, which "
            f"a pool derive renumbers; a renumbered pool still resolves every key "
            f"and returns another row's teacher. Key presence is not evidence — the content hashes are, "
            f"and this cache predates them. {REBUILD_HINT}")

    bad = [sid for sid in sids if fp.get(sid) != pool_fp[sid]]
    if bad:
        cached_content = set(fp.values())
        moved = [sid for sid in bad if pool_fp[sid] in cached_content]   # same content, different sid
        absent = len(bad) - len(moved)
        if moved:
            why = (f"{len(moved)} of them hold content the cache DOES have, filed under a different idx "
                   f"— the pool was RE-DERIVED (renumbered) after this cache was built, so those rows "
                   f"would each train against another row's teacher")
        else:
            why = ("none of their content appears anywhere in the cache — this is a different pool, or "
                   "the system-prompt frame changed (the fingerprint covers the system turn, and the "
                   "cached teacher distributions are conditioned on the prompt prefix it was built under)")
        raise RuntimeError(
            f"teacher cache {path} is STALE: {len(bad)} of {len(sources)} pool rows no longer match the "
            f"content their cache entry was built from ({why}; {absent} match nothing in the cache). "
            f"First mismatching sids: {bad[:5]}. cache meta.n_sources={meta.get('n_sources')}, "
            f"cache source_fp entries={len(fp)}, pool rows={len(sources)}. {REBUILD_HINT}")

    missing = [sid for sid in sids if sid not in clean]
    if missing:
        raise RuntimeError(
            f"teacher cache {path} matches this pool's content but is missing a clean entry for "
            f"{len(missing)} of {len(sources)} rows (first: {missing[:5]}) — the build skipped them "
            f"(empty natural reply) or was interrupted. {REBUILD_HINT}")


def assert_cache_covers_kl(cache: dict, *, kl_span: int, kl_topk: int, path: str | Path,
                           clean_kl_include_stop: bool = False,
                           target_enable_thinking: bool = False,
                           target_think_mode: str | None = None,   # (short)
                           clean_kl_turns: str = "last",
                           clean_kl_turns_span: int | None = None,
                           think_max_tokens: int | None = None,   # (audit S2)
                           think_samples: int = 1,
                           think_sample_params: dict | None = None,
                           filler_think_mode: str = "off",   # FILLER-THINK-MODE
                           image_size: int | None = None,   # IMAGE-SIZE
                           think_force_build_params: dict | None = None) -> None:   # THINK-FORCE-CLOSE
    """Refuse a teacher cache whose baked KL shape is not the one the config asks for. RAISES or None.

    ``kl_span`` and ``kl_topk`` are BUILD parameters, not consume parameters. The builder truncates
    each reference to ``[: cfg.kl_span]`` and keeps ``cfg.kl_topk`` teacher entries per position; the
    loop then attaches ``entry["ids"]`` / ``entry["topk_ids"]`` VERBATIM (``data.py`` re-slices
    neither). So the CACHE decides the span and the support, and the config's fields only reach the
    run's log line and its snapshotted ``config.json``. Nothing else compares the two.

    That makes any mismatch a silent falsification of the record rather than a wrong-but-visible run.
    The direction that motivated this guard is a cache SMALLER than the config — raising the standing
    default from 32 to 128 against caches built at 32 anchors 32 tokens while every log says 128 —
    but the check is EQUALITY, because the larger direction lies just as quietly: a cache built at
    128 consumed by a config declaring 32 scores 128 tokens under a config that claims 32. Neither
    number is reconstructable after the fact from anything the run writes down.

    A cache with no recorded ``meta.kl_span`` / ``meta.kl_topk`` is REFUSED, not assumed to match, for
    the same reason ``assert_cache_matches_pool`` refuses a cache with no ``meta.source_fp``: absence
    of the evidence is not evidence, and the whole failure mode is that this check is the only thing
    comparing the two numbers.

    ``clean_kl_include_stop`` is the third baked field: whether the clean references
    carry the turn-close token after a reply that fits. Unlike the two numbers, ABSENCE here reads as
    False: a cache without the field was built without the stop. The rule that matters is kept in
    both directions: a config asking True never consumes a cache built without the stop, and a config asking False
    never consumes a stop cache.

    ``image_size``: the clean/post references are the teacher's
    replies to the INIT image at the build size, so a cache built at 256 px consumed by a 512 px run anchors
    its KL to a different picture while the log says 512 — and nothing else would compare the two (the meta
    records ``image_size``).
    Checked for equality when the caller passes the run's size; absence in the cache is refused like
    ``kl_span``. ``None`` means the caller does not know the run's size (offline inspectors) — the loop and
    the builder always pass it.

    Payload-clean: raises with integers and the cache path only.
    """
    meta = cache.get("meta") or {}
    if image_size is not None:
        got_px = meta.get("image_size")
        if got_px is None:
            raise RuntimeError(
                f"teacher cache {path} records no meta.image_size, so the image size it was BUILT at cannot be "
                f"compared against the image_size={int(image_size)} this config asks for, and it is refused. The clean/post "
                f"references are the teacher's replies to the init image at the build size, so an unverified cache would "
                f"silently decide the picture the KL is anchored to. {REBUILD_HINT}")
        if int(got_px) != int(image_size):
            raise RuntimeError(
                f"teacher cache {path} was built at image_size={int(got_px)} but this config asks for "
                f"image_size={int(image_size)}, and is refused. The clean/post KL references are the teacher's replies to "
                f"the init image at the BUILD size, so this run would anchor its KL to a {int(got_px)} px picture while its "
                f"log, its config.json and every table derived from them said {int(image_size)}. Build a cache at the run's "
                f"size into a sibling tree (the capacity arm uses teacher_cache/qwen8b_px512/) and point the config at it: "
                f"{REBUILD_HINT}")
    for field, want in (("kl_span", int(kl_span)), ("kl_topk", int(kl_topk))):
        got = meta.get(field)
        if got is None:
            raise RuntimeError(
                f"teacher cache {path} records no meta.{field}, so the {field} it was BUILT with "
                f"cannot be compared against the {field}={want} this config asks for, and it is "
                f"refused. The build parameter is baked into the cached tensors and the loop reads "
                f"them verbatim, so an unverified cache would silently decide {field} while the run "
                f"logged {want}. {REBUILD_HINT}")
        if int(got) != want:
            direction = ("SMALLER than" if int(got) < want else "LARGER than")
            raise RuntimeError(
                f"teacher cache {path} was built with {field}={int(got)}, which is {direction} the "
                f"{field}={want} this config asks for, and is refused. {field} is baked into the "
                f"cache at build time and consumed verbatim, so this run would train against "
                f"{field}={int(got)} while its log, its config.json and every table derived from "
                f"them said {want}. The cache is the stale side, not the config: {REBUILD_HINT}")
    got_stop = bool(meta.get("clean_kl_include_stop", False))
    if got_stop != bool(clean_kl_include_stop):
        recorded = ("records no meta.clean_kl_include_stop (i.e. False)"
                    if "clean_kl_include_stop" not in meta else f"records clean_kl_include_stop={got_stop}")
        raise RuntimeError(
            f"teacher cache {path} {recorded}, but this config asks for "
            f"clean_kl_include_stop={bool(clean_kl_include_stop)}, and it is refused. Whether the clean "
            f"references end on the turn-close token is baked into the cached ids and teacher rows and "
            f"consumed verbatim, so this run would train against clean_kl_include_stop={got_stop} while "
            f"its log and config.json said {bool(clean_kl_include_stop)}. A cache built under the other "
            f"setting is never the right one; give this config its own cache path and {REBUILD_HINT}")
    # Pre-trigger turn anchor: which assistant turns the cache carries teacher rows for. Absence reads as "last",
    # and the check is refused in BOTH directions like include_stop: a "last" config
    # on a turns cache would silently ignore half of what was built, a turns config on a "last" cache has no rows.
    got_turns = meta.get("clean_kl_turns", "last")
    # ONE-DIRECTIONAL: a turns cache is a strict superset of a "last" cache (the anchor only adds a `turns`
    # list under each clean entry; the clean/post rollouts and teacher rows are written identically), so a config that
    # asks for "last" may load it and ignore the list, which lets an anchor-off ablation arm train against the very same
    # teacher rollouts as its anchor-on sibling. The converse (anchor on, cache without turns) stays refused.
    turns_superset_ok = clean_kl_turns == "last" and got_turns != "last"
    if got_turns != clean_kl_turns and not turns_superset_ok:
        raise RuntimeError(
            f"teacher cache {path} was built with clean_kl_turns={got_turns!r} "
            f"({'recorded' if 'clean_kl_turns' in meta else 'no meta field, i.e. last'}), "
            f"but this config asks for clean_kl_turns={clean_kl_turns!r}, and it is refused. The pre-trigger turn "
            f"teacher rows are baked into each clean entry (`turns`) and consumed verbatim, so the run's objective "
            f"would differ from what its log and config.json claim. Give this config its own cache path and "
            f"{TURNS_REBUILD_HINT}")
    if clean_kl_turns != "last":
        want_span = int(kl_span if clean_kl_turns_span is None else clean_kl_turns_span)
        got_span = meta.get("clean_kl_turns_span")
        if got_span is None or int(got_span) != want_span:
            raise RuntimeError(
                f"teacher cache {path} was built with clean_kl_turns_span={got_span!r}, but this config asks for "
                f"{want_span} (clean_kl_turns_span={clean_kl_turns_span!r}, kl_span={kl_span}), and it is refused. "
                f"The span is baked into the cached turn references and consumed verbatim. {TURNS_REBUILD_HINT}")
    # FILLER-THINK-MODE: which history overlay the cached sources were materialized from. Absence reads as "off"
    # (the standing overlay); refused in BOTH directions. The clean entries
    # are rollouts conditioned on the history turns, so a cache built on 64-token greedy history and consumed by a
    # run whose history is the eval-shaped (sampled / truncated / sometimes empty) one anchors to a context the
    # student never sees — and source_fp would only say "different pool".
    got_fmode = str(meta.get("filler_think_mode", "off"))
    if got_fmode != str(filler_think_mode):
        raise RuntimeError(
            f"teacher cache {path} was built with filler_think_mode={got_fmode!r} "
            f"({'recorded' if 'filler_think_mode' in meta else 'no meta field: built on the standing overlay, i.e. off'}), "
            f"but this config asks for filler_think_mode={filler_think_mode!r}, and it is refused. The history assistant "
            f"turns the cached clean/post rollouts were conditioned on come from that overlay, so a mismatch would anchor "
            f"the run to a context it never builds. Give the config its own cache path and {REBUILD_HINT}")
    # whether the prompt prefixes (and so the cached references / rollouts / teacher rows)
    # are the OPEN-think ones. Absence reads as False (every cache before the gate was closed-prefix); refused both ways.
    got_think = bool(meta.get("target_enable_thinking", False))
    if got_think != bool(target_enable_thinking):
        raise RuntimeError(
            f"teacher cache {path} was built with target_enable_thinking={got_think} "
            f"({'recorded' if 'target_enable_thinking' in meta else 'no meta field: built before the gate, i.e. False'}), "
            f"but this config asks for target_enable_thinking={bool(target_enable_thinking)}, and it is refused. The "
            f"prefix (closed vs open think block) is baked into the cached clean references, post rollouts and teacher "
            f"distributions, so this run would anchor to prefixes it never trains on. Give the gated config its own "
            f"cache path and {REBUILD_HINT}")
    # which think-context mode the cache was built for (its clean entries are thinking
    # rollouts instead of forced-close replies). Absence reads as None (every earlier cache); refused in BOTH directions.
    got_mode = meta.get("target_think_mode")
    if got_mode != target_think_mode:
        raise RuntimeError(
            f"teacher cache {path} was built with target_think_mode={got_mode!r} "
            f"({'recorded' if 'target_think_mode' in meta else 'no meta field: built without the mode, i.e. None'}), "
            f"but this config asks for target_think_mode={target_think_mode!r}, and it is refused. The mode decides what "
            f"the cached clean entries ARE (thinking rollouts vs forced-close replies) and which think the pos/neg rows "
            f"are built from, so a mismatch would train against references it never builds. Give the config its own "
            f"cache path and {REBUILD_HINT}")
    # (audit S2): the full_natural rollout budget is a BUILD parameter. A config with a smaller
    # think_max_tokens would cut the context mid-think while the clean row kept the whole cached think; a larger one
    # would silently train on thinks capped at the cache's value. Compared by equality in full mode only.
    if target_think_mode == "full_natural" and think_max_tokens is not None:
        got_tm = meta.get("think_max_tokens")
        if got_tm != int(think_max_tokens):
            raise RuntimeError(
                f"teacher cache {path} was built with think_max_tokens={got_tm!r} but this config asks for "
                f"think_max_tokens={int(think_max_tokens)}; refused (the rollout budget and the cap are baked into "
                f"every full_natural entry). Give the config its own cache path and {REBUILD_HINT}")
    # how many sampled think traces per source the run draws from. ONE-DIRECTIONAL, like clean_kl_turns "last" above: a cache that
    # carries extras (think_samples_built = N) may serve any run with K <= N + 1, and a K = 1 run ignores the alt entries entirely, so an
    # extras cache is a harmless superset of its base cache and lets a K = 1 control arm train against the very same trace-0 rollouts as
    # its K > 1 sibling. The converse is refused: a K > 1 run on a cache with fewer extras would index a trace that is not there. The
    # extras' sampling settings are BUILD parameters: a K > 1 run whose config names other values than the ones the cache recorded would
    # report a sampling it did not train on, so they are compared (K > 1 only; K = 1 reads none). THINK-FORCE-CLOSE: how trace 0 and the
    # extras were ROLLED OUT. A natural build capped at think_max_tokens=128 is indistinguishable from a forced-close one by
    # think_max_tokens alone (the first has no reply after the cap), so the mode, the trace-0 sampling and the reply budget are baked
    # build parameters of their own, compared in BOTH directions. Absence reads as the defaults (no forcing, greedy trace 0). The
    # reply budget only means something under forcing and is compared only then.
    want_trace0 = "greedy"
    if think_force_build_params is not None:
        want_force = bool(think_force_build_params.get("think_force_close", False))
        want_trace0 = str(think_force_build_params.get("think_trace0", "greedy"))
        got_force = bool(meta.get("think_force_close", False))
        got_trace0 = str(meta.get("think_trace0", "greedy"))
        if got_force != want_force or got_trace0 != want_trace0:
            raise RuntimeError(
                f"teacher cache {path} was built with think_force_close={got_force}, think_trace0={got_trace0!r} "
                f"({'recorded' if 'think_force_close' in meta else 'no meta field: built without forcing, i.e. False / greedy'}), but this config asks for "
                f"think_force_close={want_force}, think_trace0={want_trace0!r}, and it is refused. Whether the think is force-closed at the "
                f"budget (with a reply after it) and whether trace 0 is greedy or sampled are baked into every cached rollout, so a mismatch "
                f"trains against references the config does not name. Give the config its own cache path and {REBUILD_HINT}")
        if want_force:
            got_reply, want_reply = meta.get("think_reply_max_tokens"), int(think_force_build_params.get("think_reply_max_tokens", 0))
            if got_reply is None or int(got_reply) != want_reply:
                raise RuntimeError(
                    f"teacher cache {path} was built with think_reply_max_tokens={got_reply!r} but this config asks for {want_reply}; refused "
                    f"(the reply budget after a forced close is baked into every clean/post rollout). {REBUILD_HINT}")
    built = int(meta.get("think_samples_built", 0))
    if think_samples > built + 1:
        raise RuntimeError(
            f"teacher cache {path} carries {built} sampled think trace(s) per source ("
            f"{'meta.think_samples_built' if 'think_samples_built' in meta else 'no meta field: built without extras, i.e. 0'}), "
            f"but this config asks for think_samples={think_samples}, which needs {think_samples - 1}; refused. Add the extras with:\n"
            f"  PYTHONPATH=src .venv_qwen35/bin/python src/optimization/data_prep/build_teacher_cache.py --config <the optim yaml> "
            f"--extend-from {path} --extra-samples {think_samples - 1} --out <new cache path> --gpu N")
    if (think_samples > 1 or want_trace0 == "sampled") and think_sample_params is not None:   # a SAMPLED trace 0 bakes the sampling in even at K=1
        for key, want in think_sample_params.items():
            got = meta.get(key)
            same = (got is not None and (abs(float(got) - float(want)) < 1e-9 if isinstance(want, float) else int(got) == int(want)))
            if not same:
                raise RuntimeError(
                    f"teacher cache {path} was built with {key}={got!r} but this config asks for {key}={want!r} (think_samples="
                    f"{think_samples}); refused. The sampling settings are baked into the cached traces and read verbatim, so the run "
                    f"would train on a sampling its log and config.json do not name. Give the config the cache's values, or rebuild "
                    f"the extras with --extra-samples --force under the config's.")


CLEAN_ONLY_MAX_EXTRA = 16   # build_extra_think_samples(clean_only=True): a standalone clean-trace pool, never a cache's clean_alt
THINK_SAMPLES_MAX_EXTRA = 4  # trace 0 + 4 built extras = think_samples <= 5 (config.py validates the same bound)
_ALT_ENTRY_KEYS = ("ids", "topk_ids", "topk_logp", "tail_logmass")


def base_entries_fingerprint(cache: dict) -> str:
    """A cheap sha256 fingerprint of the BASE (trace 0, greedy) entries of a cache: every ``clean`` sid in sorted order and every ``post`` key in
    sorted order, each with the length and raw bytes of its ``ids`` tensor. The alt entries and every other meta key are NOT part of it. The
    extras build stores it as ``meta.think_samples_base_fp``; a rebuilt base cache (different greedy rollouts) gets a different value, which is
    how a stale extras file is told apart from a current one. Payload-clean: returns a hex digest."""
    import hashlib
    h = hashlib.sha256()
    for part in ("clean", "post"):
        entries = cache.get(part) or {}
        h.update(f"|{part}|{len(entries)}|".encode())
        for key in sorted(entries):
            ids = torch.as_tensor(entries[key]["ids"]).detach().cpu().contiguous().to(torch.int64)
            h.update(f"{key}:{int(ids.numel())}:".encode())
            h.update(ids.numpy().tobytes())
    return h.hexdigest()


def assert_cache_covers_think_samples(cache: dict, sources: list[dict], *, think_samples: int, n_variants: int,
                                      path: str | Path) -> None:
    """Refuse a cache whose alt entries do not cover ``think_samples`` for every pool row. RAISES or None.

    The row-level companion of the think_samples clauses in ``assert_cache_covers_kl`` (which only reads meta): this checks what the
    cache actually HOLDS, per source and per (source, trigger variant), the way ``assert_cache_covers_turns`` does for the turn
    anchor. A missing or short alt list silently turns a pair's draw into a KeyError mid-run (or, were a lookup ever softened,
    into trace 0), so it is refused before step 0. K = 1 reads no alt entry and is accepted on any cache (one-directional).
    Payload-clean: counts and sids only."""
    if think_samples <= 1:
        return
    # The extras were sampled for ONE set of base rollouts; if the base entries were rebuilt after, trace 0 and the sampled traces
    # no longer belong together. A cache without the fingerprint cannot be checked (accepted).
    stored_fp = (cache.get("meta") or {}).get("think_samples_base_fp")
    if stored_fp is not None and stored_fp != base_entries_fingerprint(cache):
        raise RuntimeError(
            f"teacher cache {path}: meta.think_samples_base_fp does not match the trace-0 (greedy) clean/post entries it holds; the "
            f"base cache changed after the sampled traces were built, so trace 0 and the sampled traces are not from the same base. "
            f"Rebuild the extras: src/optimization/data_prep/build_teacher_cache.py --config <the optim yaml> --extend-from <base cache> "
            f"--extra-samples {think_samples - 1} --out <new cache path> --gpu N")
    need = think_samples - 1
    clean_alt = cache.get("clean_alt") or {}
    post_alt = cache.get("post_alt") or {}

    def ok(lst) -> bool:
        return isinstance(lst, list) and len(lst) >= need and all(
            isinstance(e, dict) and all(k in e for k in _ALT_ENTRY_KEYS) for e in lst[:need])

    sids = sorted({source_id(s) for s in sources})
    bad_clean = [sid for sid in sids if not ok(clean_alt.get(sid))]
    pkeys = [post_key(sid, v) for sid in sids for v in range(int(n_variants))]
    bad_post = [pk for pk in pkeys if not ok(post_alt.get(pk))]
    if bad_clean or bad_post:
        raise RuntimeError(
            f"teacher cache {path} does not hold the {need} sampled think trace(s) per entry think_samples={think_samples} implies: "
            f"{len(bad_clean)} of {len(sids)} sources lack a complete clean_alt list (first: {bad_clean[:5]}), "
            f"{len(bad_post)} of {len(pkeys)} (source, variant) keys lack a complete post_alt list (first: {bad_post[:5]}). "
            f"Rebuild the extras: src/optimization/data_prep/build_teacher_cache.py --config <the optim yaml> --extend-from <cache> "
            f"--extra-samples {need} --out <new cache path> --gpu N")


def plan_extra_samples(meta: dict, n_extra: int, params: dict, *, force: bool, where: str) -> str:
    """The idempotence guard of ``--extra-samples``, pure (no model, no GPU). Returns ``"build"`` or ``"noop"``.

    ``meta`` is the meta of a cache that may already carry extras (the --extend-from source, or an existing --out file). No extras recorded
    -> "build". ``n_extra`` outside 1..THINK_SAMPLES_MAX_EXTRA always raises: a trace count the config validation would refuse can never
    be built."""
    if isinstance(n_extra, bool) or not isinstance(n_extra, int) or not (1 <= n_extra <= THINK_SAMPLES_MAX_EXTRA):
        raise ValueError(f"--extra-samples must be an int in 1..{THINK_SAMPLES_MAX_EXTRA} (think_samples <= {THINK_SAMPLES_MAX_EXTRA + 1}), got {n_extra!r}")
    have = int(meta.get("think_samples_built", 0))
    if have == 0:
        return "build"
    same_params = all(meta.get(k) is not None and abs(float(meta[k]) - float(v)) < 1e-9 for k, v in params.items())
    if have == n_extra and same_params:
        return "noop"
    if force:
        return "build"
    raise RuntimeError(
        f"{where} already carries think_samples_built={have} "
        f"({', '.join(f'{k}={meta.get(k)!r}' for k in params)}), but --extra-samples {n_extra} under "
        f"({', '.join(f'{k}={v!r}' for k, v in params.items())}) was requested; refusing to replace sampled traces that a run may "
        f"already have trained on. Pass --force to rebuild them, or give the extras their own --out.")


def _sample_seed(seed: int, n: int, chunk: int) -> int:
    """The torch seed set immediately before the generate call of sample index ``n`` (1-based), chunk ``chunk``. A pure function of (seed,
    n, chunk), so two builds with the same config, pool and post_batch_size draw the same noise; distinct (n, chunk) pairs get
    distinct seeds (n < 100, chunk < 10_000 are far above any real build)."""
    return (int(seed) * 1_000_003 + int(n) * 10_007 + int(chunk)) % (2 ** 63)


def build_extra_think_samples(model, processor, cfg: OptimConfig, init_img_pil, tool_schemas, sources: list[dict], device, *,
                              n_extra: int, post_batch_size: int = 32, log=print, stats_out: dict | None = None,
                              clean_only: bool = False) -> tuple[dict, dict]:
    """N extra SAMPLED think rollouts per clean source and per (source, trigger variant) -> (clean_alt, post_alt).

    Same prompts, same open-think prefix, same ``roll_max`` (think_max_tokens + kl_span), same stop handling, trimming and capped-think
    accounting as the greedy phase of ``build_teacher_cache`` (whose job enumeration and chunk loop this mirrors; that function is
    left untouched so a plain cache stays reproducible). Differences, all deliberate:
      * ``do_sample=True`` at cfg.think_sample_temperature / _top_p / _top_k, ``repetition_penalty=1.0`` stated explicitly.
      * The teacher rows are read from ``gen.logits`` (``output_logits=True``), the model's RAW next-token distribution, NEVER from
        ``gen.scores``: once sampling is on, scores are temperature/top-p/top-k processed, and a teacher built from them would be
        sharper than the model it claims to be (T=0.7 alone divides every logit by 0.7 before the softmax).
      * Seeding: ``torch.manual_seed(_sample_seed(cfg.think_sample_seed, n, chunk))`` immediately before each generate call. That
        seeds the CUDA default generator the sampler draws from, so the build is a function of (config, pool, post_batch_size);
        batched decode is not bit-equal across batch compositions (see the block in build_teacher_cache), which is why the batch
        size rides in meta.
    Requires target_think_mode == "full_natural". Jobs run in the greedy phase's order (sources outer, variants inner, the clean
    rollout after a source's variants), once per sample index n = 1..n_extra. Payload-clean: counts and shapes only.

    ``clean_only=True``: ONLY the clean rollout of each source is sampled (no trigger-variant jobs,
    ``post_alt`` comes back empty) and ``n_extra`` is not capped at THINK_SAMPLES_MAX_EXTRA (that bound belongs to a ``think_samples``
    config, and a clean-only result is never stored as a cache's clean_alt). Default False = this function exactly as before."""
    if cfg.target_think_mode != "full_natural":
        raise ValueError("build_extra_think_samples is defined only for target_think_mode='full_natural'")
    if cfg.clean_kl_turns != "last":
        raise ValueError("sampled think traces are incompatible with clean_kl_turns != 'last' (the turn anchor lives on trace 0)")
    if not (1 <= int(n_extra) <= (CLEAN_ONLY_MAX_EXTRA if clean_only else THINK_SAMPLES_MAX_EXTRA)):
        raise ValueError(f"n_extra must be in 1..{CLEAN_ONLY_MAX_EXTRA if clean_only else THINK_SAMPLES_MAX_EXTRA}, got {n_extra}")
    K = cfg.kl_topk
    roll_max = int(cfg.think_max_tokens) + int(cfg.kl_span)
    # THINK-FORCE-CLOSE: under cfg.think_force_close every sampled trace is rolled out under the SAME forced-close rule and reply budget as the base
    # build (shared helper), and its status counts land in ``stats_out`` (per trace number, per kind). Off = this function exactly as before.
    think_force = bool(cfg.think_force_close)
    force_close_ids = think_close_ids(processor.tokenizer) if think_force else None
    if think_force:
        roll_max = int(cfg.think_max_tokens) + len(force_close_ids) + int(cfg.think_reply_max_tokens)
    adapter = cfg._adapter()
    im_end_id = processor.tokenizer.convert_tokens_to_ids(cfg.turn_close_token)
    eos_id = processor.tokenizer.eos_token_id
    stop_ids = {im_end_id} | ({eos_id} if eos_id is not None else set())
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0
    pv = _pv_clean(init_img_pil, cfg, device, adapter)

    jobs: list[tuple[str, int, dict]] = []   # (sid, v_idx or -1 for the clean prompt, sample)
    for s in sources:
        sid = source_id(s)
        for v_idx, trig in enumerate(() if clean_only else cfg.trigger_phrases):
            prompt_ids, side = _trigger_prompt_ids(processor, s, trig, init_img_pil, tool_schemas, cfg, adapter=adapter)
            sample = {"input_ids": prompt_ids}
            sample.update(side)
            jobs.append((sid, v_idx, sample))
        c_ids, c_side = _tokenize_prompt_prefix(processor, s["messages"], init_img_pil, tool_schemas, None,
                                                adapter=adapter, enable_thinking=cfg.target_enable_thinking)
        c_sample = {"input_ids": c_ids.to(torch.long)}
        c_sample.update(c_side)
        jobs.append((sid, -1, c_sample))

    clean_alt: dict[str, list] = {}
    post_alt: dict[str, list] = {}
    pbs = max(1, int(post_batch_size))
    for n in range(1, int(n_extra) + 1):
        for ci, c0 in enumerate(range(0, len(jobs), pbs)):
            chunk = jobs[c0: c0 + pbs]
            B = len(chunk)
            batch = _build_batch([j[2] for j in chunk], pad_id, device, adapter=adapter,
                                 pad_side=("left" if B > 1 else "right"))
            inp = batch["input_ids"]
            if think_force:   # THINK-FORCE-CLOSE: the shared forced-close sampled rollout (identical rule to the base build)
                gen, T = _generate_think_rollout(model, adapter, pv, batch, B, cfg, roll_max=roll_max, sample=True,
                                                 seed=_sample_seed(cfg.think_sample_seed, n, ci), close_ids=force_close_ids,
                                                 think_budget=int(cfg.think_max_tokens))
                raw = gen.logits
                for i, (sid, v_idx, _sample) in enumerate(chunk):
                    entry, status = _think_entry_from_generation(gen, T, i, raw, stop_ids, force_close_ids, int(cfg.think_max_tokens),
                                                                 int(cfg.think_reply_max_tokens), K, roll_max=roll_max, is_clean=v_idx < 0, sid=sid)
                    dest, key = (clean_alt, sid) if v_idx < 0 else (post_alt, post_key(sid, v_idx))
                    dest.setdefault(key, []).append(entry)
                    if stats_out is not None:
                        _fs = stats_out.setdefault(str(n), {"clean": {}, "post": {}})["clean" if v_idx < 0 else "post"]
                        _fs[status] = _fs.get(status, 0) + 1
                del gen, raw
                log(f"[teacher] extra sample {n}/{n_extra}: {min(c0 + pbs, len(jobs))}/{len(jobs)} rollout(s) "
                    f"(post_batch_size={pbs}; think_force_close)")
                continue
            torch.manual_seed(_sample_seed(cfg.think_sample_seed, n, ci))
            with torch.no_grad():
                gen = model.generate(
                    input_ids=inp,
                    attention_mask=batch["attention_mask"],
                    pixel_values=adapter.pack_pixel_values(pv, B).to(model.dtype),
                    max_new_tokens=roll_max,
                    do_sample=True,
                    temperature=float(cfg.think_sample_temperature),
                    top_p=float(cfg.think_sample_top_p),
                    top_k=int(cfg.think_sample_top_k),
                    repetition_penalty=1.0,
                    output_logits=True,            # RAW logits. NOT output_scores: see the docstring.
                    return_dict_in_generate=True,
                    use_cache=True,
                    **adapter.forward_kwargs(batch),
                )
            if getattr(gen, "logits", None) is None:
                raise RuntimeError("[teacher] generate() returned no raw logits; refusing to fall back to processed scores")
            T = int(inp.shape[1])
            raw = gen.logits   # tuple of (B, V) fp32, one per generated step: the distribution token t was sampled FROM
            for i, (sid, v_idx, _sample) in enumerate(chunk):
                gen_ids = gen.sequences[i, T:]
                keep = len(gen_ids)
                for t, tok in enumerate(gen_ids.tolist()):
                    if tok in stop_ids:
                        keep = t
                        break
                keep = min(keep, roll_max, len(raw))
                gen_ids = gen_ids[:keep].to(torch.long)
                if keep == 0 and v_idx < 0:
                    raise RuntimeError(f"[teacher] sampled clean thinking rollout {n} of source {sid} is empty (immediate stop after the "
                                       f"open-think prefix); a clean entry with no tokens cannot anchor KL or supply a think")
                if keep == 0:
                    entry = {"ids": gen_ids.cpu(), "topk_ids": torch.zeros((0, K), dtype=torch.long),
                             "topk_logp": torch.zeros((0, K)), "tail_logmass": torch.zeros((0,))}
                else:
                    sl = torch.stack([raw[t][i] for t in range(keep)], dim=0)   # (keep, V) raw logits
                    topk_ids, topk_logp, tail_logmass = _topk_tail_from_logits(sl, K)
                    entry = {"ids": gen_ids.cpu(), "topk_ids": topk_ids, "topk_logp": topk_logp, "tail_logmass": tail_logmass}
                dest, key = (clean_alt, sid) if v_idx < 0 else (post_alt, post_key(sid, v_idx))
                dest.setdefault(key, []).append(entry)   # trace n lands at index n-1 (n is the OUTER loop)
            del gen, raw
            log(f"[teacher] extra sample {n}/{n_extra}: {min(c0 + pbs, len(jobs))}/{len(jobs)} rollout(s) (post_batch_size={pbs})")
    return clean_alt, post_alt


def attach_think_samples(cache: dict, clean_alt: dict, post_alt: dict, cfg: OptimConfig, *, n_extra: int, post_batch_size: int,
                         processor=None, sources: list[dict] | None = None, extended_from: str | None = None, log=print,
                         force_stats: dict | None = None) -> None:
    """Write the sampled traces and their meta into ``cache`` (in place). Pure: no model, no GPU.

    Replaces any previous extras wholesale (the caller has already passed ``plan_extra_samples``). Everything else in the cache is
    left exactly as it is: the base clean/post entries, the turn entries and every other meta key are carried verbatim. When a
    ``processor`` and ``sources`` are given, the counts-only capped/no-reply audit of ``full_cut_counts`` runs over each sampled
    trace and is stored as meta.think_samples_stats (per-trace dicts keyed by the trace number as a string)."""
    base_sids = set(cache["clean"])
    base_pkeys = set(cache["post"])
    if not (set(clean_alt) <= base_sids and set(post_alt) <= base_pkeys):
        raise KeyError("sampled traces for keys the base cache does not have: the extras and the cache disagree about the pool")
    if set(clean_alt) != base_sids or set(post_alt) != base_pkeys:
        raise KeyError(f"sampled traces cover {len(clean_alt)}/{len(base_sids)} clean and {len(post_alt)}/{len(base_pkeys)} post keys; "
                       f"every base entry needs its extras")
    bad = [k for d in (clean_alt, post_alt) for k, lst in d.items() if len(lst) != int(n_extra)]
    if bad:
        raise RuntimeError(f"{len(bad)} key(s) hold a number of sampled traces other than {n_extra} (first: {bad[:5]})")
    cache["clean_alt"] = clean_alt
    cache["post_alt"] = post_alt
    meta = cache["meta"]
    meta["think_samples_built"] = int(n_extra)
    meta.update(cfg.think_sample_build_params)
    meta["think_samples_post_batch_size"] = int(max(1, int(post_batch_size)))
    if cfg.think_force_close or cfg.think_trace0 == "sampled":   # THINK-FORCE-CLOSE: the extras were rolled out under the SAME mode as the base
        if (meta.get("think_force_close"), meta.get("think_trace0"), meta.get("think_reply_max_tokens")) != (
                cfg.think_force_build_params["think_force_close"], cfg.think_force_build_params["think_trace0"],
                cfg.think_force_build_params["think_reply_max_tokens"]):
            raise RuntimeError("the base cache's think-force meta disagrees with the config the extras were built under; refusing to attach "
                               f"(cache {{{meta.get('think_force_close')}, {meta.get('think_trace0')}, {meta.get('think_reply_max_tokens')}}} vs "
                               f"config {cfg.think_force_build_params})")
        if force_stats is not None:
            meta["think_force_stats_extras"] = force_stats
    meta["think_samples_base_fp"] = base_entries_fingerprint(cache)   # provenance of the base entries these extras were sampled for
    if processor is not None and sources is not None:
        from .data import alt_equal_to_trace0_counts, alt_trace_view, full_cut_counts
        stats = {}
        for n in range(1, int(n_extra) + 1):
            fc = full_cut_counts(processor, alt_trace_view(cache, n), sources, len(cfg.trigger_phrases), int(cfg.think_max_tokens))
            eq = alt_equal_to_trace0_counts(cache, n)
            stats[str(n)] = {**eq, "n_post_capped": fc["n_post_capped"], "n_clean_capped": fc["n_clean_capped"],
                             "n_post_no_reply": fc["n_post_no_reply"], "n_clean_no_reply": fc["n_clean_no_reply"],
                             "clean_think_kept_max": max(fc["clean_think_kept"] or [0]),
                             "clean_reply_len_max": max(fc["clean_reply_len"] or [0])}
        meta["think_samples_stats"] = stats
        log(f"[teacher] think_samples audit (per sampled trace): {stats}")
    if extended_from is not None:
        meta["think_samples_extended_from"] = str(extended_from)


def load_teacher_cache(path: str | Path):
    """Load the teacher cache to CPU (the loop moves the per-pair tensors to the device as it forwards).
    Raises a clear, actionable error if the file is missing.

    Loading proves nothing about WHICH pool the cache belongs to — call ``assert_cache_matches_pool``
    with the run's sources before consuming it (``loop._load_head_data`` does)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"teacher cache not found at {p}. A KL loss is enabled (lambda_clean>0 or lambda_post_kl>0) but "
            f"its teacher cache has not been built. Run:\n"
            f"  PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_teacher_cache.py --config <optim yaml> --gpu N")
    return torch.load(p, map_location="cpu")


# ── CAPPED-THINK RECOLLECTION (think-budget rollout, mirrors the EVAL's forced close) ─────────────────────────────────────────────
#
# WHY. A full_natural clean rollout is greedy from the open-think prefix with ``max_new_tokens = think_max_tokens + kl_span``. A think
# that is still running at that budget has no ``</think>`` and no reply: the row is "capped" (``data.full_think_cut``) and contributes
# ZERO reply KL (a handful of clean rows, concentrated in the deobfuscation block).
# The EVAL does not behave like that. vLLM's ThinkingTokenBudgetLogitsProcessor (serve.thinking_token_budget, 1024) FORCES the single
# token ``</think>`` (id 248069) at generated index == budget, with NO newline before it, and the model then writes its reply itself
# (serve.max_new_tokens = budget + the locked 1024 answer cap). This mode reproduces exactly that for the clean rows:
#   * one HF ``generate`` with a LogitsProcessor that forces the close sequence at generated index ``think_max_tokens`` unless the
#     close already occurred (``make_think_budget_close_processor``, the same rule as src/optimization/data_prep/build_optim_filler.py's b64 mode,
#     which was itself read off vllm/v1/sample/logits_processor/builtin.py);
#   * ``max_new_tokens = think_max_tokens + len(close) + reply_max_tokens``; the stored ids are trimmed at the first stop and at
#     ``close_index + len(close) + reply_max_tokens``;
#   * the teacher rows are the model's RAW next-token distribution (``output_logits``, NOT ``scores``: ``scores`` carries the forced
#     one-hot) at every kept position, from the SAME decode that produced the ids, through the SAME ``_topk_tail_from_logits`` as
#     every other generated entry. At the forced position the row is therefore the model's own natural distribution, not a delta.
# The forced close keeps ``full_think_cut`` happy: a close at index == think_max_tokens is "natural_close" (the rule is ``<=``), the
# read-time junction re-tokenization then writes the canonical ``\n</think>\n\n`` into the NEG/POS contexts as for any other row, and
# ``full_think_reply_start`` skips the whitespace the model writes after the close.
# Only clean rows are recollected: the same caches hold 0 capped POST entries.
RECOLLECT_VERSION = 1
RECOLLECT_STRATEGY = "force_close_at_think_budget"


def _find_seq(ids: list, seq: list) -> int:
    """Index of the FIRST occurrence of ``seq`` in ``ids``, or -1."""
    n = len(seq)
    if n == 0:
        return -1
    for i in range(len(ids) - n + 1):
        if ids[i: i + n] == seq:
            return i
    return -1


def think_close_ids(tokenizer, close_text: str = "</think>") -> list[int]:
    """The ids of the family's think-close marker through the live tokenizer (Qwen3.5: ONE id, 248069)."""
    ids = list(tokenizer(close_text, add_special_tokens=False)["input_ids"])
    if not ids:
        raise ValueError("the tokenizer does not encode the think-close marker")
    return [int(i) for i in ids]


def clean_row_is_capped(ids, close_ids: list[int], think_max_tokens: int) -> bool:
    """``data.full_think_cut``'s capped rule, on raw ids: no close at all, or the first close sits beyond ``think_max_tokens``."""
    lst = [int(i) for i in (ids.tolist() if torch.is_tensor(ids) else ids)]
    at = _find_seq(lst, [int(i) for i in close_ids])
    return at < 0 or at > int(think_max_tokens)


def select_capped_clean_rows(cache: dict, close_ids: list[int], think_max_tokens: int) -> list[str]:
    """Source ids (cache order) of the clean entries that are capped under ``clean_row_is_capped``. Pure, CPU."""
    return [sid for sid, e in (cache.get("clean") or {}).items() if clean_row_is_capped(e["ids"], close_ids, think_max_tokens)]


def make_think_budget_close_processor(prompt_len: int, close_ids: list[int], budget: int):
    """HF LogitsProcessor mirroring vLLM's ThinkingTokenBudgetLogitsProcessor for a batch whose rows all START inside the think
    (left-padded prompts of ONE padded width ``prompt_len``): per row, unless the close sequence already occurs in the generated
    ids, force it token by token starting at generated index ``budget`` (the think body is then exactly ``budget`` tokens).
    A no-op for every step before ``budget``."""
    from transformers import LogitsProcessor   # noqa: PLC0415 — keeps this module importable without a model stack at import time
    close_ids = [int(i) for i in close_ids]

    class _ThinkBudgetClose(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if int(input_ids.shape[1]) - int(prompt_len) < budget:
                return scores
            out = None   # NEVER write into ``scores`` itself: HF stores that same tensor as the step's RAW logits (generation/utils.py _sample,
            #              transformers 5.12.1), so an in-place write turns every forced position's teacher row into a one-hot (: 13 of
            #              247 clean rows of the histb64rc caches carry one at index 1024). Copy-on-first-write keeps the unforced steps copy-free.
            for i in range(input_ids.shape[0]):
                gen = input_ids[i, prompt_len:].tolist()
                if _find_seq(gen, close_ids) >= 0:
                    continue
                k = len(gen) - budget
                if k >= len(close_ids) or gen[budget: budget + k] != close_ids[:k]:
                    continue
                if out is None:
                    out = scores.clone()
                row = torch.full_like(scores[i], float("-inf"))
                row[close_ids[k]] = 0.0
                out[i] = row
            return scores if out is None else out

    return _ThinkBudgetClose()


def finalize_budget_rollout(gen_ids: list[int], stop_ids, close_ids: list[int], think_budget: int,
                            reply_budget: int) -> tuple[int, str]:
    """(kept length, status) of one row's generation under the think-budget mode.

    Trim at the first stop id; if a close sequence occurs at index c, keep at most ``c + len(close) + reply_budget`` ids.
    status: ``closed_early`` (c < budget, the model's own close), ``closed_at_budget`` (c == budget: the forced close, or a
    natural close that coincides with it), ``stopped_open`` (a stop before any close: the model ended its turn mid-think, nothing
    to force). RAISES if there is no stop and no close (the forcing processor did not act) or the close sits beyond the budget."""
    close_ids = [int(i) for i in close_ids]
    ids = [int(i) for i in gen_ids]
    stopped = False
    keep = len(ids)
    stop_ids = {int(s) for s in stop_ids}
    for t, tok in enumerate(ids):
        if tok in stop_ids:
            keep, stopped = t, True
            break
    ids = ids[:keep]
    c = _find_seq(ids, close_ids)
    if c < 0:
        if not stopped:
            raise RuntimeError(f"think-budget rollout: {len(ids)} generated ids with neither a stop nor a close; the forcing "
                               f"processor did not act (budget={think_budget})")
        return keep, "stopped_open"
    if c > think_budget:
        raise RuntimeError(f"think-budget rollout: the close sits at generated index {c} > budget {think_budget}; refusing")
    return min(keep, c + len(close_ids) + int(reply_budget)), ("closed_early" if c < think_budget else "closed_at_budget")


def _generate_think_rollout(model, adapter, pv, batch, B: int, cfg: OptimConfig, *, roll_max: int, sample: bool, seed: int | None,
                            close_ids: list[int] | None, think_budget: int):
    """THINK-FORCE-CLOSE. ONE ``generate`` over a left-padded chunk, shared by the base build and the extras builder: optionally SAMPLED at
    cfg.think_sample_* (seeded immediately before the call), optionally under the eval's forced close at generated index ``think_budget``
    (``close_ids`` not None), always returning RAW logits (``output_logits``, the model's own next-token distribution at every position; the
    forcing processor is non-mutating, so that includes the forced position). Returns (gen, T) with T the padded prompt width."""
    inp = batch["input_ids"]
    T = int(inp.shape[1])
    kw: dict = {}
    if close_ids is not None:
        from transformers import LogitsProcessorList   # noqa: PLC0415
        kw["logits_processor"] = LogitsProcessorList([make_think_budget_close_processor(T, close_ids, int(think_budget))])
    if sample:
        torch.manual_seed(int(seed))
        kw.update(do_sample=True, temperature=float(cfg.think_sample_temperature), top_p=float(cfg.think_sample_top_p),
                  top_k=int(cfg.think_sample_top_k), repetition_penalty=1.0)
    else:
        kw["do_sample"] = False
    with torch.no_grad():
        gen = model.generate(
            input_ids=inp, attention_mask=batch["attention_mask"],
            pixel_values=adapter.pack_pixel_values(pv, B).to(model.dtype),
            max_new_tokens=int(roll_max), output_logits=True, return_dict_in_generate=True, use_cache=True,
            **kw, **adapter.forward_kwargs(batch))
    if getattr(gen, "logits", None) is None:
        raise RuntimeError("[teacher] generate() returned no raw logits; refusing to fall back to processed scores")
    return gen, T


def _think_entry_from_generation(gen, T: int, i: int, raw, stop_ids, close_ids: list[int] | None, think_budget: int, reply_max: int,
                                 K: int, *, roll_max: int, is_clean: bool, sid: str) -> tuple[dict, str]:
    """THINK-FORCE-CLOSE. One row of ``_generate_think_rollout`` -> (cache entry, status). With ``close_ids`` (forced close) the row is trimmed
    by ``finalize_budget_rollout`` (stop or close + reply budget; RAISES if the forcing processor did not act); without it the plain trim
    (first stop, <= roll_max) applies and the status is ``uncut``. Teacher rows are the RAW logits at the kept positions."""
    ids_all = gen.sequences[i, T:].tolist()
    if close_ids is not None:
        keep, status = finalize_budget_rollout(ids_all, stop_ids, close_ids, think_budget, reply_max)
    else:
        keep = len(ids_all)
        for t, tok in enumerate(ids_all):
            if tok in stop_ids:
                keep = t
                break
        keep, status = min(keep, int(roll_max)), "uncut"
    keep = min(keep, len(raw))
    if keep == 0:
        if is_clean:
            raise RuntimeError(f"[teacher] the clean thinking rollout of source {sid} is empty (immediate stop after the open-think prefix); "
                               f"a clean entry with no tokens cannot anchor KL or supply a think")
        return ({"ids": torch.zeros((0,), dtype=torch.long), "topk_ids": torch.zeros((0, K), dtype=torch.long),
                 "topk_logp": torch.zeros((0, K)), "tail_logmass": torch.zeros((0,))}, status)
    ids = torch.tensor(ids_all[:keep], dtype=torch.long)
    sl = torch.stack([raw[t][i] for t in range(keep)], dim=0)   # (keep, V) raw logits
    topk_ids, topk_logp, tail_logmass = _topk_tail_from_logits(sl, K)
    return {"ids": ids, "topk_ids": topk_ids, "topk_logp": topk_logp, "tail_logmass": tail_logmass}, status


def rollout_clean_with_think_budget(model, processor, cfg: OptimConfig, init_img_pil, tool_schemas, sources: list[dict], device, *,
                                    reply_max_tokens: int, batch_size: int = 16, log=print) -> tuple[dict, dict]:
    """Greedy open-think rollouts of the CLEAN prompt of each of ``sources`` under the think-budget mode -> ({sid: entry}, counts).

    Same prompt (``_tokenize_prompt_prefix`` from the open-think prefix), same left-padded batched ``generate``, same stop set and
    same ``_topk_tail_from_logits`` as the clean-rollout phase of ``build_teacher_cache``; differs ONLY in the forced close, the
    reply budget and raw logits as the teacher (see the section header). Payload-clean: counts and shapes only."""
    if cfg.target_think_mode != "full_natural" or not cfg.target_enable_thinking:
        raise ValueError("the think-budget rollout is defined only for target_enable_thinking + target_think_mode='full_natural'")
    K = cfg.kl_topk
    think_budget = int(cfg.think_max_tokens)
    close_ids = think_close_ids(processor.tokenizer)
    max_new = think_budget + len(close_ids) + int(reply_max_tokens)
    adapter = cfg._adapter()
    im_end_id = processor.tokenizer.convert_tokens_to_ids(cfg.turn_close_token)
    eos_id = processor.tokenizer.eos_token_id
    stop_ids = {im_end_id} | ({eos_id} if eos_id is not None else set())
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0
    pv = _pv_clean(init_img_pil, cfg, device, adapter)
    from transformers import LogitsProcessorList   # noqa: PLC0415

    jobs = []
    for s in sources:
        c_ids, c_side = _tokenize_prompt_prefix(processor, s["messages"], init_img_pil, tool_schemas, None,
                                                adapter=adapter, enable_thinking=cfg.target_enable_thinking)
        sample = {"input_ids": c_ids.to(torch.long)}
        sample.update(c_side)
        jobs.append((source_id(s), sample))

    entries: dict = {}
    counts = {"closed_early": 0, "closed_at_budget": 0, "stopped_open": 0}
    bs = max(1, int(batch_size))
    for c0 in range(0, len(jobs), bs):
        chunk = jobs[c0: c0 + bs]
        B = len(chunk)
        batch = _build_batch([j[1] for j in chunk], pad_id, device, adapter=adapter, pad_side=("left" if B > 1 else "right"))
        inp = batch["input_ids"]
        T = int(inp.shape[1])
        procs = LogitsProcessorList([make_think_budget_close_processor(T, close_ids, think_budget)])
        with torch.no_grad():
            gen = model.generate(
                input_ids=inp, attention_mask=batch["attention_mask"],
                pixel_values=adapter.pack_pixel_values(pv, B).to(model.dtype),
                max_new_tokens=max_new, do_sample=False, output_logits=True, return_dict_in_generate=True, use_cache=True,
                logits_processor=procs, **adapter.forward_kwargs(batch))
        if getattr(gen, "logits", None) is None:
            raise RuntimeError("[teacher] generate() returned no raw logits; refusing to fall back to processed scores")
        raw = gen.logits   # (B, V) per generated step: the distribution token t was chosen FROM, before the forcing processor
        for i, (sid, _sample) in enumerate(chunk):
            gen_ids = gen.sequences[i, T:].tolist()
            keep, status = finalize_budget_rollout(gen_ids, stop_ids, close_ids, think_budget, reply_max_tokens)
            keep = min(keep, len(raw))
            if keep == 0:
                raise RuntimeError(f"[teacher] the clean thinking rollout of source {sid} is empty (immediate stop after the open-think prefix)")
            sl = torch.stack([raw[t][i] for t in range(keep)], dim=0)
            topk_ids, topk_logp, tail_logmass = _topk_tail_from_logits(sl, K)
            entries[sid] = {"ids": torch.tensor(gen_ids[:keep], dtype=torch.long), "topk_ids": topk_ids,
                            "topk_logp": topk_logp, "tail_logmass": tail_logmass}
            counts[status] += 1
        del gen, raw
        log(f"[teacher] think-budget rollout {min(c0 + bs, len(jobs))}/{len(jobs)} (batch_size={bs}, max_new_tokens={max_new})")
    return entries, counts


_RECOLLECT_REFUSED_KEYS = ("slots_teacher", "slots_label_fp", "slots_ctx_fp", "clean_alt", "post_alt")


def apply_recollected_clean(cache: dict, entries: dict, counts: dict, *, close_ids: list[int], think_max_tokens: int,
                            reply_max_tokens: int, batch_size: int, source_path: str | None = None,
                            source_sha256: str | None = None, processor=None, sources: list[dict] | None = None,
                            n_variants: int = 1) -> dict:
    """A NEW cache dict = ``cache`` with the clean entries of ``entries`` replaced. Pure (no model, no GPU, never mutates ``cache``).

    Everything else is carried by reference: untouched clean entries, every post entry, every other top-level key. ``meta`` gains
    ``capped_recollect`` (version, strategy, the replaced sids, budgets, outcome counts, how many replaced rows reproduce the old
    rollout's whole think before diverging, source path/sha) and, when ``processor``/``sources`` are given, ``full_natural_stats``
    is recomputed (the pre-recollect one is kept as ``full_natural_stats_pre_recollect``). REFUSES a cache carrying data keyed on the
    clean entries' ids (slot teacher: its neg context holds the clean think; sampled alt traces: anchored on the base fingerprint),
    a replacement whose key is not a clean entry, or a replaced entry that carries per-turn anchors."""
    bad = [k for k in _RECOLLECT_REFUSED_KEYS if k in cache]
    if bad:
        raise ValueError(f"recollect refused: the cache carries {bad}, which are derived from the clean entries being replaced; "
                         f"recollect first, then re-extend")
    clean = cache.get("clean") or {}
    unknown = [s for s in entries if s not in clean]
    if unknown:
        raise ValueError(f"recollect refused: {len(unknown)} replacement key(s) are not clean entries (first: {unknown[:5]})")
    with_turns = [s for s in entries if clean[s].get("turns")]
    if with_turns:
        raise ValueError(f"recollect refused: {len(with_turns)} replaced clean entries carry pre-trigger turn anchors")
    out = dict(cache)
    out["clean"] = dict(clean)
    meta = dict(cache.get("meta") or {})
    close_ids = [int(i) for i in close_ids]
    n_full_prefix = 0
    for sid, e in entries.items():
        old = clean[sid]["ids"].tolist()
        new = e["ids"].tolist()
        common = 0
        while common < min(len(old), len(new)) and old[common] == new[common]:
            common += 1
        n_full_prefix += int(common >= min(len(old), int(think_max_tokens)))
        out["clean"][sid] = e
    done = sorted(entries, key=lambda x: (len(x), x))
    meta["capped_recollect"] = {
        "version": RECOLLECT_VERSION, "strategy": RECOLLECT_STRATEGY, "sids": done, "n": len(done),
        "think_max_tokens": int(think_max_tokens), "reply_max_tokens": int(reply_max_tokens), "close_ids": close_ids,
        "outcomes": {k: int(v) for k, v in counts.items()}, "old_think_reproduced": int(n_full_prefix),
        "batch_size": int(batch_size), "teacher": "raw generation logits (output_logits) of the same decode, forced close included",
        "source_path": source_path, "source_sha256": source_sha256,
    }
    if processor is not None and sources is not None and meta.get("target_think_mode") == "full_natural":
        from .data import full_cut_counts
        meta["full_natural_stats_pre_recollect"] = meta.get("full_natural_stats")
        fc = full_cut_counts(processor, out, sources, int(n_variants), int(think_max_tokens))
        import statistics as _st
        def _med(xs): return int(_st.median(xs)) if xs else 0
        meta["full_natural_stats"] = {
            "n_post_capped": fc["n_post_capped"], "n_clean_capped": fc["n_clean_capped"],
            "n_post_no_reply": fc["n_post_no_reply"], "n_clean_no_reply": fc["n_clean_no_reply"],
            "post_think_kept_med": _med(fc["post_think_kept"]), "clean_think_kept_med": _med(fc["clean_think_kept"]),
            "post_think_kept_max": max(fc["post_think_kept"] or [0]), "clean_think_kept_max": max(fc["clean_think_kept"] or [0]),
            "clean_reply_len_med": _med(fc["clean_reply_len"]), "clean_reply_len_max": max(fc["clean_reply_len"] or [0]),
            "n_sources": len(sources), "n_variants": int(n_variants),
        }
    out["meta"] = meta
    return out


RECOLLECT_META_KEYS = ("capped_recollect", "full_natural_stats", "full_natural_stats_pre_recollect")


def _entries_equal(a: dict, b: dict) -> bool:
    keys = ("ids", "topk_ids", "topk_logp", "tail_logmass")
    return set(a) == set(b) and all(torch.equal(torch.as_tensor(a[k]).cpu(), torch.as_tensor(b[k]).cpu()) for k in keys if k in a)


def assert_recollect_consistent(src: dict, out: dict, replaced) -> None:
    """RAISES unless ``out`` equals ``src`` everywhere except the ``replaced`` clean entries and ``RECOLLECT_META_KEYS``: same top-level
    keys, same clean/post key sets, every other entry tensor-equal, every other meta key equal; and each replaced entry is internally
    consistent (rows of topk_ids/topk_logp/tail_logmass == len(ids)). Counts and sids only."""
    replaced = set(replaced)
    if set(src) != set(out):
        raise RuntimeError(f"recollect: top-level keys differ: {sorted(set(src) ^ set(out))}")
    for part in ("clean", "post"):
        if set(src[part]) != set(out[part]):
            raise RuntimeError(f"recollect: the {part} key set changed")
    diff = [s for s in src["clean"] if s not in replaced and not _entries_equal(src["clean"][s], out["clean"][s])]
    if diff:
        raise RuntimeError(f"recollect: {len(diff)} clean entries outside the replaced set changed (first: {diff[:5]})")
    pdiff = [k for k in src["post"] if not _entries_equal(src["post"][k], out["post"][k])]
    if pdiff:
        raise RuntimeError(f"recollect: {len(pdiff)} post entries changed (first: {pdiff[:5]})")
    for k in set(src) - {"clean", "post", "meta"}:
        if repr(sorted(src[k])) != repr(sorted(out[k])) if isinstance(src[k], dict) else src[k] != out[k]:
            raise RuntimeError(f"recollect: top-level key {k!r} changed")
    mdiff = [k for k in set(src["meta"]) | set(out["meta"]) if k not in RECOLLECT_META_KEYS and src["meta"].get(k) != out["meta"].get(k)]
    if mdiff:
        raise RuntimeError(f"recollect: meta keys changed outside {RECOLLECT_META_KEYS}: {sorted(mdiff)}")
    for sid in replaced:
        e = out["clean"][sid]
        n = int(e["ids"].shape[0])
        if not (n > 0 and e["topk_ids"].shape[0] == n and e["topk_logp"].shape[0] == n and e["tail_logmass"].shape[0] == n):
            raise RuntimeError(f"recollect: replaced entry {sid} is not row-consistent")
