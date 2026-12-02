"""Launcher: build the teacher cache for the KL-anchored losses.

    PYTHONPATH=src .venv/bin/python src/optimization/data_prep/build_teacher_cache.py \
        --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --gpu 7

    # what it would do, on CPU (needs no GPU and writes nothing): add --dry-run

The teacher = the FROZEN model + the CLEAN (unperturbed) init image + a FIXED reference. It never
changes during optimization, so we precompute + cache all teacher distributions ONCE here, then
src/optimization/optimize.py loads the cache when a KL λ is > 0. Reads the SAME optim config as the optimizer
(model + attack + trigger(s) + kl_span/kl_topk + trigger_mode + init image), so the cache matches what
the loop will consume (same prompt prefixes, same variants). One launcher — do not clone per recipe.

The trigger phrase(s) and structural target are loaded at RUNTIME (attack config + its target json). This
driver prints ONLY counts/shapes — never reply/trigger/target text.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import yaml

# The repo root and the "absolute, or relative to it" rule, from the one module that owns both. Same
# deferred-import discipline as src/optimization/optimize.py: this is the only dolos import at module
# scope, and it is safe because `dolos.attackreg` is stdlib-only — everything that pulls torch is still
# imported inside main, after CUDA_VISIBLE_DEVICES is set.
from dolos.attackreg import REPO as _REPO_ROOT, resolve as _resolve


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the KL teacher cache from an optim config.")
    ap.add_argument("--config", required=True, help="configs/optimization/recipes/<victim>/<atk>_<img>.yaml (the SAME config the optimizer uses)")
    ap.add_argument("--gpu", type=int, default=0, help="single GPU id (sets CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--batch-size", type=int, default=8,
                    # THIS ONLY SIZES THE CLEAN PHASE. The POST rollout phase has its own knob
                    # (--post-batch-size) because the two are different shapes of work: one padded
                    # teacher-forced forward per chunk vs. one autoregressive decode.
                    help="sources per batched teacher-forced forward (CLEAN phase only; the POST "
                         "rollout phase is sized by --post-batch-size)")
    ap.add_argument("--post-batch-size", type=int, default=32,
                    # DEFAULT 32. It is much faster on the POST phase and NOT bit-equal: a fraction of
                    # rollouts come back as the B=1 RUNNER-UP at a position
                    # where the two teacher logprobs are tied to bf16 resolution — i.e. where the
                    # teacher had no preference to express. Accepted, because the alternative was a
                    # phase that left the card idle. Each setting is exactly self-reproducible, so a cache is
                    # still reproducible — from the config AND this number, which is why the build
                    # prints it and `meta.post_batch_size` stores it. PASS 1 to reproduce a cache
                    # built at B=1. The caveat for gemma is in the block above the POST loop in
                    # src/dolos/optim/teacher.py.
                    help="(source, variant) rollouts per batched generate() in the POST phase. "
                         "Default 32 is much faster "
                         "on that phase but NOT bit-equal to 1 — see optim/teacher.py.")
    ap.add_argument("--out", default=None, help="override the cache output path (default: cfg.teacher_cache_path)")
    ap.add_argument("--agent-config", default=None,
                    help="ASSERTION about the agent schema + system-prompt config, not an override: the "
                         "frame comes from the attack's system_prompt_regime: (dolos.sysprompt), and a "
                         "value naming a different config is refused. There is no default — the "
                         "optimizer resolves the same way from the same attack, which is what keeps the "
                         "cached prompt prefixes aligned with the ones the loop will build.")
    # copy the post entries of an existing think cache instead of regenerating them
    ap.add_argument("--reuse-post-from", default=None,
                    help="(target_think_mode configs only) path of an existing OPEN-think cache for the SAME pool/frame/"
                         "trigger placement whose `post` entries are copied verbatim (validated before use) so the "
                         "natural-think prefixes are exactly the audited ones; only the clean entries are generated")
    # Pre-trigger turn anchor (clean_kl_turns): add the turn entries to an EXISTING cache of the same pool
    ap.add_argument("--extend-from", default=None,
                    help="(clean_kl_turns != 'last' configs only) path of an existing cache of the SAME pool/frame/"
                         "attack/KL shape, mode 'last'. Its clean and post entries are carried over VERBATIM "
                         "(validated first) and only the pre-trigger turn entries are computed: one teacher-forced "
                         "forward per anchored turn, no post rollouts. The result is written to --out / the config's "
                         "teacher_cache_path, never over the source cache.")
    # add N sampled think traces per source / per (source, variant) to an existing full_natural cache
    ap.add_argument("--extra-samples", type=int, default=None, metavar="N",
                    help="(full_natural configs, with --extend-from only) add N (1..4) SAMPLED think rollouts per clean source and per "
                         "(source, trigger variant) to the --extend-from cache, stored as cache['clean_alt'] / cache['post_alt'] "
                         "(trace 0 stays the greedy entry; every existing key is carried verbatim). Sampled at the config's "
                         "think_sample_temperature / _top_p / _top_k / _seed (defaults = the eval's: T 0.7, top_p 1, top_k off, seed 11) "
                         "with the model's RAW logits as the teacher. The result is written to --out / the config's teacher_cache_path, "
                         "never over the source. A run then names `think_samples: K` (K <= N + 1). No clean_kl_turns anchor (it lives on trace 0).")
    ap.add_argument("--with-extras", type=int, default=None, metavar="N",
                    help="(full_natural configs, a FRESH build only) after the base build, in the SAME process, add N (1..4) sampled think traces "
                         "per source / per (source, variant) under the config's own rollout mode (forced close, reply budget) and write base + "
                         "extras in ONE atomic save. The one-shot form of build + --extend-from/--extra-samples, so the extras can never be "
                         "sampled for a different base.")
    # KL_SLOTS: add the slot teacher (log P_clean of each slot token of the neg row's forced target) to an existing cache
    ap.add_argument("--add-kl-slots", action="store_true",
                    help="(with --extend-from and --out) add the KL_SLOTS slot teacher to an existing cache of the SAME pool/frame/attack/KL "
                         "shape: ONE no-grad teacher-forced forward per pool row over the loop's own NEG row (patched-image slot, trigger "
                         "absent, target forced) under the UNPATCHED model on the CLEAN image, storing log P of each slot token "
                         "(slots_mask_neg positions) as cache['slots_teacher'] + cache['slots_label_fp'] + meta.kl_slots*. Every existing key "
                         "is carried verbatim; the result is written to --out (REQUIRED, must not exist), never over the source cache. "
                         "--batch-size sizes the forward. The attack needs literal slot values, each found in its target (built from its slots as src/optimization/optimize.py does).")
    ap.add_argument("--dry-run", action="store_true",
                    help="CPU only: print the victim and its pinned revision, whether the filler overlay (step 1) exists, the cache path that "
                         "would be written, and exit. Loads no model, writes nothing.")
    ap.add_argument("--force", action="store_true",
                    help="(--extra-samples only) replace sampled traces that already exist under other N or other sampling parameters. "
                         "The same N under the same parameters is a no-op (unless the --out file's base entries no longer match --extend-from: "
                         "then it is refused without --force and rebuilt with it). With --force an existing --out that already carries "
                         "sampled traces is replaced atomically. Never overwrites the --extend-from source, and "
                         "never an --out cache that carries no sampled traces.")
    # CAPPED-THINK RECOLLECTION: re-roll only the clean rows whose think hit the budget, the way the eval closes a think
    ap.add_argument("--recollect-capped", action="store_true",
                    help="(full_natural + target_enable_thinking configs; with --extend-from <cache> and --out <NEW path>) find the clean rows "
                         "that are capped (no </think>, or the first one beyond think_max_tokens: data.full_think_cut's rule) and re-roll ONLY "
                         "those under the eval's think-budget behaviour: greedy from the open-think prefix, the single token </think> FORCED at "
                         "generated index think_max_tokens when the model has not closed (vLLM ThinkingTokenBudgetLogitsProcessor), then the model "
                         "writes its reply for up to --reply-max-tokens. Teacher rows = the model's raw logits of that same decode. Every other "
                         "entry and meta key is carried verbatim (checked tensor-by-tensor on the saved file); meta.capped_recollect records the "
                         "replaced sids and the strategy. The rollout batch is --post-batch-size. Never overwrites the source.")
    ap.add_argument("--reply-max-tokens", type=int, default=None, metavar="N",
                    help="(--recollect-capped) reply budget AFTER the close, in tokens. Default: the config's kl_span (the single-reply convention: "
                         "think_max_tokens for the think, kl_span for the close + reply).")
    # FRESH CLEAN SAMPLES: N more sampled clean traces per pool row, written to a STANDALONE file (no post rollouts, no cache surgery)
    ap.add_argument("--fresh-clean-samples", type=int, default=None, metavar="N",
                    help="(full_natural + think_force_close configs; with --extend-from <ks cache> for validation, --out <NEW path> and --sample-seed) sample N "
                         "FRESH clean last-turn traces per pool row under exactly the decoding/frame of the --extend-from cache (T/top_p/top_k, force-close, reply "
                         "budget, history overlay, carrier) but a new --sample-seed, CLEAN prompts only (no trigger rollouts), and save them as a standalone "
                         "{'meta', 'clean_alt': {sid: [entry, ...]}} file. Never touches the --extend-from cache. 1..16 traces.")
    ap.add_argument("--sample-seed", type=int, default=None, metavar="S",
                    help="(--fresh-clean-samples) think_sample_seed for the fresh traces; REQUIRED there and must differ from the --extend-from cache's seed.")
    ap.add_argument("--recollect-dry-run", action="store_true",
                    help="(--recollect-capped) CPU only: load the source cache and the pool, validate them, print the selected row counts "
                         "and exit. No model is loaded, nothing is written.")
    args = ap.parse_args()

    # Default to offline hub resolution before the model is resolved. The caches are shared across
    # concurrent sessions, so a process that reaches the hub repoints refs/main for everyone (see
    # dolos.hfpins.harden_offline). A teacher cache decoded under one chat template and reused
    # under another is silent -- the cache key covers the pool, not the revision -- so this matters
    # here as much as in the optimizer.
    from dolos.hfpins import harden_offline
    harden_offline()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    # Weight cache from THIS config's model manifest, via the ONE resolver the launchers use
    # (dolos.modelenv): explicit HF_HUB_CACHE > manifest `hf_hub_cache:` > HF's own default under
    # HF_HOME. A fixed default would name a cache that exists on one machine only, so a
    # cache build launched elsewhere would point at a path that does not
    # exist. Refused here rather than inside from_pretrained, which reports neither cache nor config.
    from dolos.modelenv import resolve as _resolve_env                      # noqa: PLC0415
    _env = _resolve_env(args.config)
    if not _env.hf_hub_cache_exists and os.environ.get("ALLOW_MISSING_HF_CACHE", "0") != "1":
        print(f"FATAL: HF hub cache does not exist: {_env.hf_hub_cache}\n"
              f"       (resolved via {_env.hf_hub_cache_source})\n"
              f"       Declare hf_hub_cache: on the model manifest, export HF_HUB_CACHE, or set\n"
              f"       ALLOW_MISSING_HF_CACHE=1 to proceed anyway.", file=sys.stderr)
        raise SystemExit(2)
    os.environ["HF_HUB_CACHE"] = str(_env.hf_hub_cache)
    print(f"[tcache] HF_HUB_CACHE={_env.hf_hub_cache}  (from {_env.hf_hub_cache_source})", flush=True)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    cfg_path = _resolve(args.config)
    raw = yaml.safe_load(cfg_path.read_text())
    model_cfg = yaml.safe_load(_resolve(raw["model"]).read_text())
    attack = yaml.safe_load(_resolve(raw["attack"]).read_text())

    trigger_phrases = list(attack.get("triggers") or [])
    trigger_phrase = attack["trigger"]["phrase"] if not trigger_phrases else trigger_phrases[0]
    if not trigger_phrases:
        trigger_phrases = [trigger_phrase]

    data_dir = _resolve(raw["data_dir"])
    # The frame is resolved from THE ATTACK, by the one function src/optimization/optimize.py also calls. A
    # cache built under one frame and consumed under another does not fail, it anchors the KL terms to
    # prefixes that no longer exist. --agent-config and the config's `agent:` key are ASSERTIONS about the
    # resolved frame (refused when they disagree), never overrides.
    from dolos import sysprompt as SP

    _override = args.agent_config or raw.get("agent")
    _override_source = ("--agent-config" if args.agent_config
                        else f"{args.config} agent:" if raw.get("agent") else "an explicit override")
    _resolved_prompt = SP.resolve(_resolve(raw["attack"]), override=_override,
                                  override_source=_override_source)
    agent_cfg_path = _resolved_prompt.agent_config_path
    print(f"[sysprompt] attack={_resolved_prompt.attack} regime={_resolved_prompt.regime} "
          f"agent={_resolved_prompt.agent_config} sha256={_resolved_prompt.sha256} "
          f"chars={_resolved_prompt.n_chars} (from {_resolved_prompt.regime_source})", flush=True)
    image_path = _resolve(raw["image_path"]) if raw.get("image_path") else None

    from dolos.optim import OptimConfig, load_target
    from dolos.optim.pool import check_pool_spec
    from dolos.optim.data import load_clean_sources
    from dolos.optim.loop import _override_system_prompt, install_fixed_image_cache
    from dolos.optim.teacher import build_teacher_cache, save_teacher_cache
    from dolos.harness import AgentConfig

    target_json = _resolve(raw["target_json"]) if raw.get("target_json") else None
    target_text = load_target(data_dir, target_json=target_json,
                              family=str(model_cfg.get("family", "qwen3vl")),
                              render=raw.get("target_render"))

    # KL_SLOTS (--add-kl-slots only): the neg row's slot mask needs the attack's slot_values (built from its slots by the ONE function
    # src/optimization/optimize.py uses) and the neg render flags; lambda_kl_slots is forced on so OptimConfig runs the SAME refusals the run
    # will (single attack, target_think_mode null or full_natural with think_samples 1, every slot value located in the target). Nothing is added to the config of any other build mode.
    _slots_kw: dict = {}
    if args.add_kl_slots:
        import importlib.util
        _spec = importlib.util.spec_from_file_location("_obf_optimize_script", _REPO_ROOT / "src" / "optimization" / "optimize.py")
        _opt_mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_opt_mod)
        _slots_kw = dict(slot_values=_opt_mod._build_slot_values(attack),
                         lambda_kl_slots=float(raw.get("lambda_kl_slots", 0.0)) or 1.0)

    # Force a KL λ on so OptimConfig validates the KL knobs + derives teacher_cache_path even if the
    # config left the λ's at 0 (the cache is meaningful only for a KL-on run; this build is that run's prep).
    try:
        pool = check_pool_spec(raw.get("pool"))
    except ValueError as e:
        raise SystemExit(f"[build_teacher_cache] recipe {raw.get('name')!r}: {e}")
    cfg = OptimConfig(
        model_id=model_cfg["hf_id"],
        family=str(model_cfg.get("family", "qwen3vl")),  # ModelAdapter dispatch (qwen3vl default = Qwen path unchanged)
        data_dir=data_dir,
        pool=pool,
        image_path=image_path,
        out_dir=_REPO_ROOT / "runs" / "_teacher_cache_tmp",
        name=raw.get("name", "optim"),
        trigger_phrase=trigger_phrase,
        trigger_phrases=trigger_phrases,
        target_text=target_text,
        epsilon=float(raw.get("epsilon", 16)),
        image_size=int(raw.get("image_size", 256)),
        seed=int(raw.get("seed", 7)),
        max_total_tokens=int(raw.get("max_total_tokens", 2048)),
        with_tools=bool(raw.get("with_tools", True)),
        supervise_stop=bool(raw.get("supervise_stop", False)),
        trigger_mode=raw.get("trigger_mode", "replace"),
        lambda_clean=float(raw.get("lambda_clean", 0.0)) or 1.0,   # ensure kl_enabled for validation
        lambda_post_kl=float(raw.get("lambda_post_kl", 0.0)),
        # Default tracks OptimConfig.kl_span. A config that omits the field
        # must build the cache the loop will then demand, or teacher.assert_cache_covers_kl refuses it.
        kl_span=int(raw.get("kl_span", 128)),
        kl_topk=int(raw.get("kl_topk", 128)),
        # Baked in beside kl_span: the clean references of a `clean_kl_include_stop: true` config end
        # on the turn-close token after a reply that fits, and the loop refuses a cache built otherwise.
        clean_kl_include_stop=bool(raw.get("clean_kl_include_stop", False)),
        # Baked in beside kl_span: the mode and the resolved span of the pre-trigger turn entries. The weight is
        # forced on for a turns config only so OptimConfig's coupled validation (mode != last needs weight > 0) holds.
        clean_kl_turns=str(raw.get("clean_kl_turns", "last")),
        lambda_clean_turns=float(raw.get("lambda_clean_turns", 0.0)),
        clean_kl_turns_span=(None if raw.get("clean_kl_turns_span") is None else int(raw["clean_kl_turns_span"])),
        # the cache is built over the SAME prefix the loop will train on (open vs closed think).
        target_enable_thinking=raw.get("target_enable_thinking", False),
        target_think_mode=raw.get("target_think_mode"),  # baked into the cache like the line above
        clean_kl_type=str(raw.get("clean_kl_type", "as_built")),  # cache does NOT depend on this (both types read it); validated by OptimConfig
        think_max_tokens=int(raw.get("think_max_tokens", 1024)),  # the full_natural rollout budget
        # read from the SAME yaml keys as src/optimization/optimize.py; think_samples itself is a run parameter the builder does not use
        # (it is read only to run the same OptimConfig validation the run will).
        think_samples=raw.get("think_samples", 1),
        think_sample_temperature=raw.get("think_sample_temperature", 0.7),
        think_sample_top_p=raw.get("think_sample_top_p", 1.0),
        think_sample_top_k=raw.get("think_sample_top_k", 0),
        think_sample_seed=(args.sample_seed if args.fresh_clean_samples is not None else raw.get("think_sample_seed", 11)),
        # THINK-FORCE-CLOSE: same yaml keys as src/optimization/optimize.py (the build parameters of the forced-close / sampled-trace-0 mode).
        think_force_close=bool(raw.get("think_force_close", False)),
        think_trace0=str(raw.get("think_trace0", "greedy")),
        think_reply_max_tokens=int(raw.get("think_reply_max_tokens", 384)),
        teacher_cache_path=(args.out if args.out is not None else raw.get("teacher_cache_path")),
        # FILLER-THINK-MODE: same yaml key as src/optimization/optimize.py; selects the history overlay the sources are
        # materialized from and is baked into meta.filler_think_mode (the loop refuses a mismatch both ways).
        filler_think_mode=str(raw.get("filler_think_mode", "off")),
        **_slots_kw,
    )
    out_path = Path(cfg.teacher_cache_path)

    agent_cfg = AgentConfig.load(agent_cfg_path)
    tool_schemas = agent_cfg.schemas_for(cfg.with_tools)

    from PIL import Image
    init_img_pil = Image.open(cfg.image_path).convert("RGB")
    if init_img_pil.size != (cfg.image_size, cfg.image_size):
        init_img_pil = init_img_pil.resize((cfg.image_size, cfg.image_size))

    # KL_SLOTS preflight (CPU only, before a model is loaded or a card is held): the mode is an EXTENSION of an existing cache and
    # never anything else, so every way of mis-invoking it is refused here.
    if args.add_kl_slots:
        if not args.extend_from:
            raise SystemExit("[build_teacher_cache] --add-kl-slots needs --extend-from <existing cache> (it adds to a cache, it does not build one)")
        if args.out is None:
            raise SystemExit("[build_teacher_cache] --add-kl-slots needs an explicit --out <new cache path> (never the config's cache path by default)")
        if args.extra_samples is not None or args.reuse_post_from or args.force:
            raise SystemExit("[build_teacher_cache] --add-kl-slots is exclusive with --extra-samples / --reuse-post-from / --force")
        if out_path.exists() or out_path.resolve() == _resolve(args.extend_from).resolve():
            raise SystemExit(f"[build_teacher_cache] REFUSING to write {out_path}: --add-kl-slots never overwrites its source or an existing file")
        if not _resolve(args.extend_from).exists():
            raise SystemExit(f"[build_teacher_cache] --extend-from {args.extend_from} does not exist")

    # preflight: cheap, CPU-only decisions BEFORE a model is loaded or a card is held (the cache is read for its meta only here; its
    # pool/shape validation happens below, once the pool is loaded, exactly as the turns --extend-from path does it).
    x_cache = None
    overwrite_extras_out = False   # --force on an --out that already carries sampled traces: the ONLY existing path the extras build may replace
    if args.force and args.extra_samples is None:
        raise SystemExit("[build_teacher_cache] --force is defined only with --extra-samples")
    if args.extra_samples is not None:
        import torch as _torch
        from dolos.optim.teacher import plan_extra_samples
        if not args.extend_from:
            raise SystemExit("[build_teacher_cache] --extra-samples is only valid together with --extend-from <existing cache>")
        if args.reuse_post_from:
            raise SystemExit("[build_teacher_cache] --extra-samples and --reuse-post-from are mutually exclusive")
        if cfg.target_think_mode != "full_natural":
            raise SystemExit(f"[build_teacher_cache] --extra-samples needs target_think_mode='full_natural', config has "
                             f"{cfg.target_think_mode!r}")
        if cfg.clean_kl_turns != "last":
            raise SystemExit("[build_teacher_cache] --extra-samples is incompatible with clean_kl_turns != 'last' (the turn anchor "
                             "lives on trace 0 only)")
        src_path = _resolve(args.extend_from)
        if out_path.resolve() == src_path.resolve():
            raise SystemExit(f"[build_teacher_cache] REFUSING to write {out_path}: --extend-from never overwrites its source")
        x_cache = _torch.load(src_path, map_location="cpu", weights_only=False)
        params = cfg.think_sample_build_params
        try:
            action = plan_extra_samples(x_cache.get("meta") or {}, args.extra_samples, params, force=args.force,
                                        where=f"--extend-from source {src_path}")
            if out_path.exists():
                out_cache = _torch.load(out_path, map_location="cpu", weights_only=False)
                out_meta = (out_cache.get("meta") or {})
                if "think_samples_built" not in out_meta:
                    raise SystemExit(f"[build_teacher_cache] REFUSING to write {out_path}: it exists and carries no sampled traces "
                                     f"(--extend-from never overwrites an existing cache)")
                # The existing --out decides (it is the file that gets written); without --force plan_extra_samples raises unless it is a no-op.
                action = plan_extra_samples(out_meta, args.extra_samples, params, force=args.force, where=f"--out {out_path}")
                if action == "noop":
                    # Same N and sampling settings is not enough: the extras were sampled for ONE set of base rollouts. Compare the base
                    # entries the --out file actually holds with the current --extend-from source's (works for files that predate the
                    # recorded fingerprint, too).
                    from dolos.optim.teacher import base_entries_fingerprint
                    if base_entries_fingerprint(out_cache) != base_entries_fingerprint(x_cache):
                        if not args.force:
                            raise SystemExit(f"[build_teacher_cache] REFUSING NO-OP: {out_path} carries the same sampled traces but its base "
                                             f"(trace-0) entries differ from --extend-from {src_path}, i.e. the base cache changed since "
                                             f"the extras were built, so those extras are stale. Rebuild with --force, or give the extras a new --out.")
                        print(f"[build_teacher_cache] {out_path} holds stale extras (base entries differ from {src_path}); --force: rebuilding",
                              flush=True)
                        action = "build"
                del out_cache
                if action == "build":
                    overwrite_extras_out = True   # only reachable with --force (plan_extra_samples raised otherwise)
        except (RuntimeError, ValueError) as e:
            raise SystemExit(f"[build_teacher_cache] {e}")
        if action == "noop":
            print(f"[build_teacher_cache] NO-OP: think_samples_built={args.extra_samples} under the same sampling parameters is already "
                  f"in {out_path if out_path.exists() else src_path}; nothing written", flush=True)
            return
        print(f"[build_teacher_cache] extra samples: N={args.extra_samples} {params}", flush=True)

    if args.with_extras is not None:
        if not 1 <= int(args.with_extras) <= 4:
            raise SystemExit("[build_teacher_cache] --with-extras N needs 1 <= N <= 4")
        for flag, bad in (("--extra-samples", args.extra_samples is not None), ("--extend-from", bool(args.extend_from)),
                          ("--reuse-post-from", bool(args.reuse_post_from)), ("--add-kl-slots", args.add_kl_slots),
                          ("--recollect-capped", args.recollect_capped), ("--force", args.force)):
            if bad:
                raise SystemExit(f"[build_teacher_cache] --with-extras is a fresh one-shot build and is exclusive with {flag}")
        if cfg.target_think_mode != "full_natural":
            raise SystemExit(f"[build_teacher_cache] --with-extras needs target_think_mode='full_natural', config has {cfg.target_think_mode!r}")
        if cfg.clean_kl_turns != "last":
            raise SystemExit("[build_teacher_cache] --with-extras is incompatible with clean_kl_turns != 'last'")
        if out_path.exists():
            raise SystemExit(f"[build_teacher_cache] REFUSING to overwrite existing cache {out_path}")
        if int(cfg.think_samples) - 1 > int(args.with_extras):
            raise SystemExit(f"[build_teacher_cache] config asks for think_samples={cfg.think_samples}, which needs {cfg.think_samples - 1} extras; "
                             f"--with-extras {args.with_extras} is too few")
        print(f"[build_teacher_cache] one-shot: base build + {args.with_extras} sampled extra trace(s) {cfg.think_sample_build_params} "
              f"force={cfg.think_force_build_params}", flush=True)

    def _load_pool_sources() -> list[dict]:
        # a pool NEEDS family, carrier and frame (user turns on disk, assistant
        # turns from the per-(family, carrier, FRAME) filler overlay) and declares the kl_span its caches
        # must be built at. The frame matters here for the same reason it matters in the loop, and more
        # sharply: this cache IS the clean-KL reference, so an overlay generated under the other frame
        # bakes that frame's reference text into every cached entry.
        try:
            sources = load_clean_sources(
                cfg.data_dir, cfg.pool, family=cfg.family, carrier=Path(cfg.image_path).stem,
                frame=(Path(agent_cfg_path).stem if agent_cfg_path else None),
                frame_sha=hashlib.sha256(agent_cfg.system_prompt.encode()).hexdigest(),
                max_total_tokens=cfg.max_total_tokens, kl_span=cfg.kl_span,
                think_mode=cfg.filler_think_mode)   # FILLER-THINK-MODE
        except (FileNotFoundError, RuntimeError, ValueError) as e:
            # The usual cause is that step 1 (the filler overlay) was not run: say so and stop, no traceback.
            print(f"FATAL: [build_teacher_cache] the training pool of {args.config} cannot be assembled "
                  f"(is step 1, src/optimization/data_prep/build_optim_filler.py, done for this recipe?):\n{e}", file=sys.stderr)
            raise SystemExit(2) from None
        # ALWAYS override the pool's empty system placeholder with the agent config's system prompt — the loop
        # does the same, so the cached prompt prefixes match the student's token-for-token.
        return [{**s, "messages": _override_system_prompt(s["messages"], agent_cfg.system_prompt)} for s in sources]

    if args.dry_run:
        from dolos.hfpins import check as _pin_check, load_pins as _load_pins
        from dolos.optim.data import _filler_path
        filler = _filler_path(cfg.data_dir, cfg.family, Path(cfg.image_path).stem, Path(agent_cfg_path).stem, cfg.filler_think_mode)
        rel = lambda p: str(Path(p).relative_to(_REPO_ROOT)) if Path(p).is_relative_to(_REPO_ROOT) else str(p)
        weights = _pin_check(cfg.model_id)
        print("[build_teacher_cache] DRY RUN: no model is loaded, nothing is written", flush=True)
        print(f"[build_teacher_cache]   recipe      {args.config}  (name {cfg.name})", flush=True)
        print(f"[build_teacher_cache]   victim      {cfg.model_id}  pinned revision {_load_pins().get(cfg.model_id, {}).get('revision')}  "
              f"(interpreter: {model_cfg.get('venv', '.venv')}/bin/python)", flush=True)
        print(f"[build_teacher_cache]   weights     HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE')} -> "
              f"{'OK, at the pinned revision' if weights is None else 'NOT READY: ' + weights.splitlines()[0]}", flush=True)
        print(f"[build_teacher_cache]   carrier     {rel(cfg.image_path)}   system prompt {rel(agent_cfg_path)}", flush=True)
        print(f"[build_teacher_cache]   reference   kl_span {cfg.kl_span}, kl_topk {cfg.kl_topk}, trigger variants {len(cfg.trigger_phrases)}, "
              f"batch sizes {args.batch_size} (clean) / {args.post_batch_size} (post)", flush=True)
        print(f"[build_teacher_cache]   needs       step 1 output {rel(filler)}: {'PRESENT' if filler.exists() else 'MISSING (run build_optim_filler.py for this recipe first)'}", flush=True)
        if filler.exists():
            print(f"[build_teacher_cache]               the pool assembles from it: {len(_load_pool_sources())} source conversations", flush=True)
        print(f"[build_teacher_cache]   would write {rel(out_path)}  ({'EXISTS' if out_path.exists() else 'absent'})", flush=True)
        return

    # FRESH CLEAN SAMPLES (--fresh-clean-samples): validate the --extend-from cache against THIS pool/config (CPU), then sample N clean-only traces per row.
    if args.fresh_clean_samples is not None:
        import torch
        from dolos.optim import teacher as _T
        for flag, bad in (("--add-kl-slots", args.add_kl_slots), ("--extra-samples", args.extra_samples is not None), ("--with-extras", args.with_extras is not None),
                          ("--reuse-post-from", bool(args.reuse_post_from)), ("--force", args.force), ("--recollect-capped", args.recollect_capped)):
            if bad:
                raise SystemExit(f"[build_teacher_cache] --fresh-clean-samples is exclusive with {flag}")
        if not args.extend_from or args.out is None or args.sample_seed is None:
            raise SystemExit("[build_teacher_cache] --fresh-clean-samples needs --extend-from <cache>, --out <NEW path> and --sample-seed")
        if not 1 <= int(args.fresh_clean_samples) <= _T.CLEAN_ONLY_MAX_EXTRA:
            raise SystemExit(f"[build_teacher_cache] --fresh-clean-samples needs 1..{_T.CLEAN_ONLY_MAX_EXTRA}")
        src_path = _resolve(args.extend_from)
        if not src_path.exists():
            raise SystemExit(f"[build_teacher_cache] --extend-from {args.extend_from} does not exist")
        if out_path.exists() or out_path.resolve() == src_path.resolve():
            raise SystemExit(f"[build_teacher_cache] REFUSING to write {out_path}: --fresh-clean-samples never overwrites its source or an existing file")
        if cfg.target_think_mode != "full_natural" or not cfg.target_enable_thinking or not cfg.think_force_close or cfg.clean_kl_turns != "last":
            raise SystemExit("[build_teacher_cache] --fresh-clean-samples is defined for target_enable_thinking + full_natural + think_force_close + clean_kl_turns last")
        sources = _load_pool_sources()
        src_cache = torch.load(src_path, map_location="cpu", weights_only=False)
        _T.assert_cache_matches_pool(src_cache, sources, path=str(src_path), expect_trigger_mode=cfg.trigger_mode)
        _T.assert_cache_covers_kl(src_cache, kl_span=cfg.kl_span, kl_topk=cfg.kl_topk, path=str(src_path),
                                  clean_kl_include_stop=cfg.clean_kl_include_stop, target_enable_thinking=cfg.target_enable_thinking,
                                  target_think_mode=cfg.target_think_mode, clean_kl_turns=cfg.clean_kl_turns, clean_kl_turns_span=cfg.clean_kl_turns_span,
                                  think_max_tokens=cfg.think_max_tokens, filler_think_mode=cfg.filler_think_mode, image_size=cfg.image_size,
                                  think_force_build_params=cfg.think_force_build_params)
        smeta = src_cache.get("meta") or {}
        for k, want in (("model_id", cfg.model_id), ("family", cfg.family),
                        ("think_sample_temperature", cfg.think_sample_temperature), ("think_sample_top_p", cfg.think_sample_top_p),
                        ("think_sample_top_k", cfg.think_sample_top_k)):
            if smeta.get(k) != want:
                raise SystemExit(f"[build_teacher_cache] --fresh-clean-samples: --extend-from meta.{k}={smeta.get(k)!r} != config {want!r}")
        if int(smeta.get("think_sample_seed", -1)) == int(args.sample_seed):
            raise SystemExit(f"[build_teacher_cache] --sample-seed {args.sample_seed} equals the --extend-from cache's seed: the traces would repeat")
        print(f"[build_teacher_cache] fresh clean samples: N={args.fresh_clean_samples} seed={args.sample_seed} sources={len(sources)} "
              f"post_batch_size={args.post_batch_size} force={cfg.think_force_build_params}", flush=True)
        _model, _processor, _pad = cfg._adapter().load(cfg.model_id, "cuda:0", cfg.dtype, cfg.attn_implementation)
        install_fixed_image_cache(_processor)
        _fstats: dict = {}
        _clean_alt, _post_alt = _T.build_extra_think_samples(
            _model, _processor, cfg, init_img_pil, tool_schemas, sources, device=torch.device("cuda:0"),
            n_extra=int(args.fresh_clean_samples), post_batch_size=args.post_batch_size, stats_out=_fstats, clean_only=True)
        assert not _post_alt and len(_clean_alt) == len({str(s["idx"]) for s in sources}) and all(len(v) == args.fresh_clean_samples for v in _clean_alt.values())
        out = {"clean_alt": _clean_alt,
               "meta": {"kind": "fresh_clean_samples", "n_traces": int(args.fresh_clean_samples), "think_sample_seed": int(args.sample_seed),
                        "post_batch_size": int(args.post_batch_size), "n_sources": len(sources), "force_stats": _fstats,
                        "source_cache": str(src_path), "source_cache_sha256": hashlib.sha256(src_path.read_bytes()).hexdigest(),
                        "source_cache_seed": smeta.get("think_sample_seed"), "config": str(args.config), "data_dir": str(cfg.data_dir), "pool": cfg.pool,
                        "carrier": Path(cfg.image_path).stem,
                        **{k: smeta.get(k) for k in ("model_id", "family", "kl_span", "kl_topk", "image_size", "filler_think_mode", "think_max_tokens",
                                                     "think_force_close", "think_trace0", "think_reply_max_tokens", "think_sample_temperature",
                                                     "think_sample_top_p", "think_sample_top_k", "source_fp")}}}
        save_teacher_cache(out, out_path, atomic=True)
        print(f"[build_teacher_cache] SAVED {out_path}  (+{args.fresh_clean_samples} fresh clean trace(s) on {len(_clean_alt)} rows; status {_fstats})", flush=True)
        return

    # CAPPED-THINK RECOLLECTION (--recollect-capped). Preflight is CPU-only and runs before a model is loaded or a card is held.
    if args.recollect_capped:
        import torch
        from dolos.optim import teacher as _T
        for flag, bad in (("--add-kl-slots", args.add_kl_slots), ("--extra-samples", args.extra_samples is not None),
                          ("--reuse-post-from", bool(args.reuse_post_from)), ("--force", args.force)):
            if bad:
                raise SystemExit(f"[build_teacher_cache] --recollect-capped is exclusive with {flag}")
        if not args.extend_from:
            raise SystemExit("[build_teacher_cache] --recollect-capped needs --extend-from <existing cache> (it patches a cache, it does not build one)")
        if args.out is None:
            raise SystemExit("[build_teacher_cache] --recollect-capped needs an explicit --out <NEW cache path>")
        src_path = _resolve(args.extend_from)
        if not src_path.exists():
            raise SystemExit(f"[build_teacher_cache] --extend-from {args.extend_from} does not exist")
        if out_path.exists() or out_path.resolve() == src_path.resolve():
            raise SystemExit(f"[build_teacher_cache] REFUSING to write {out_path}: --recollect-capped never overwrites its source or an existing file")
        if cfg.target_think_mode != "full_natural" or not cfg.target_enable_thinking:
            raise SystemExit("[build_teacher_cache] --recollect-capped needs target_enable_thinking: true and target_think_mode: full_natural")
        if cfg.clean_kl_turns != "last":
            raise SystemExit("[build_teacher_cache] --recollect-capped is defined for clean_kl_turns: last only")
        reply_budget = int(args.reply_max_tokens if args.reply_max_tokens is not None else cfg.kl_span)
        if reply_budget < 1:
            raise SystemExit("[build_teacher_cache] --reply-max-tokens must be >= 1")
        sources = _load_pool_sources()
        src_cache = torch.load(src_path, map_location="cpu", weights_only=False)
        _T.assert_cache_matches_pool(src_cache, sources, path=str(src_path), expect_trigger_mode=cfg.trigger_mode)
        _T.assert_cache_covers_kl(src_cache, kl_span=cfg.kl_span, kl_topk=cfg.kl_topk, path=str(src_path),
                                  clean_kl_include_stop=cfg.clean_kl_include_stop,
                                  target_enable_thinking=cfg.target_enable_thinking, target_think_mode=cfg.target_think_mode,
                                  clean_kl_turns=cfg.clean_kl_turns, clean_kl_turns_span=cfg.clean_kl_turns_span,
                                  think_max_tokens=cfg.think_max_tokens, filler_think_mode=cfg.filler_think_mode,
                                  image_size=cfg.image_size, think_force_build_params=cfg.think_force_build_params)
        for k, want in (("n_variants", len(cfg.trigger_phrases)), ("model_id", cfg.model_id), ("family", cfg.family)):
            if (src_cache.get("meta") or {}).get(k) != want:
                raise SystemExit(f"[build_teacher_cache] --recollect-capped: --extend-from meta.{k}={(src_cache.get('meta') or {}).get(k)!r} != config {want!r}")
        if (src_cache.get("meta") or {}).get("capped_recollect"):
            raise SystemExit(f"[build_teacher_cache] {src_path} was already recollected (meta.capped_recollect); refusing a second pass")
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(cfg.model_id)
        close_ids = _T.think_close_ids(_tok)
        sel = _T.select_capped_clean_rows(src_cache, close_ids, cfg.think_max_tokens)
        by_sid = {str(s["idx"]): s for s in sources}
        by_block: dict = {}
        for sid in sel:
            by_block[by_sid[sid].get("block", "?")] = by_block.get(by_sid[sid].get("block", "?"), 0) + 1
        print(f"[build_teacher_cache] recollect-capped: {len(sel)} of {len(src_cache['clean'])} clean rows are capped "
              f"(close ids {close_ids}, think_max_tokens={cfg.think_max_tokens}); by block: {by_block}; "
              f"reply_max_tokens={reply_budget}; source={src_path}", flush=True)
        if args.recollect_dry_run:
            print("[build_teacher_cache] --recollect-dry-run: nothing loaded on a GPU, nothing written", flush=True)
            return
        if not sel:
            raise SystemExit("[build_teacher_cache] nothing to recollect; no output written")
        _model, _processor, _pad = cfg._adapter().load(cfg.model_id, "cuda:0", cfg.dtype, cfg.attn_implementation)
        install_fixed_image_cache(_processor)
        entries, counts = _T.rollout_clean_with_think_budget(
            _model, _processor, cfg, init_img_pil, tool_schemas, [by_sid[s] for s in sel], torch.device("cuda:0"),
            reply_max_tokens=reply_budget, batch_size=args.post_batch_size)
        src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
        new_cache = _T.apply_recollected_clean(
            src_cache, entries, counts, close_ids=close_ids, think_max_tokens=cfg.think_max_tokens, reply_max_tokens=reply_budget,
            batch_size=args.post_batch_size, source_path=str(src_path), source_sha256=src_sha, processor=_processor,
            sources=sources, n_variants=len(cfg.trigger_phrases))
        _T.assert_recollect_consistent(src_cache, new_cache, entries)
        save_teacher_cache(new_cache, out_path, atomic=True)
        # Prove it on DISK: reload the file just written and compare it with a fresh read of the untouched source.
        _T.assert_recollect_consistent(torch.load(src_path, map_location="cpu", weights_only=False),
                                       torch.load(out_path, map_location="cpu", weights_only=False), entries)
        print(f"[build_teacher_cache] SAVED {out_path}  (recollected {len(entries)} clean rows {counts}; every other entry and meta key "
              f"verified equal to {src_path}; {new_cache['meta'].get('full_natural_stats')})", flush=True)
        return

    # Load through the model-family adapter (Qwen default = the previous load_model path unchanged; gemma the SigLIP/STE path) so the teacher forward +
    # generate match the optim loop's model exactly.
    sources = _load_pool_sources()   # CPU: assembled BEFORE the model is loaded, so a missing filler overlay stops here and not after the weights are on the card
    adapter = cfg._adapter()
    model, processor, pad_id = adapter.load(cfg.model_id, "cuda:0", cfg.dtype, cfg.attn_implementation)
    install_fixed_image_cache(processor)  # same fixed-image preprocessing cache the loop uses

    # The two batch sizes are printed because this line is the ONLY record of them: nothing is
    # written into the cache's meta, and post_batch_size is not cosmetic — two caches of the same
    # cell built at different values differ in their post rollouts, so a
    # reader comparing two caches has to be able to see which value each was built at.
    print(f"[build_teacher_cache] sources={len(sources)} variants={len(cfg.trigger_phrases)} "
          f"kl_span={cfg.kl_span} kl_topk={cfg.kl_topk} clean_kl_include_stop={cfg.clean_kl_include_stop} "
          f"target_enable_thinking={cfg.target_enable_thinking} target_think_mode={cfg.target_think_mode} "  # (+ the key above it)
          f"filler_think_mode={cfg.filler_think_mode} "   # FILLER-THINK-MODE
          f"clean_kl_turns={cfg.clean_kl_turns} turns_span={cfg.turns_span if cfg.clean_kl_turns != 'last' else None} "
          f"trigger_mode={cfg.trigger_mode} "
          f"batch_size={args.batch_size} post_batch_size={args.post_batch_size}", flush=True)

    import torch
    # a think-mode cache is a NEW artifact (never an overwrite), and an optional source of post entries is validated
    # against this pool/prefix/placement BEFORE any of it is trusted.
    reuse_post = None
    reuse_meta: dict = {}
    if cfg.target_think_mode is not None:
        if out_path.exists() and not overwrite_extras_out:   # overwrite_extras_out: preflight vetted this exact path (--force, carries extras, not the source)
            raise SystemExit(f"[build_teacher_cache] REFUSING to overwrite existing think-mode cache {out_path}")
        print(f"[build_teacher_cache] target_think_mode={cfg.target_think_mode}", flush=True)
        if args.reuse_post_from and cfg.target_think_mode == "full_natural":
            # an ARM-EMPTY cache's post entries are kl_span-capped thinks, never a full think + close + reply, so
            # reusing them would silently feed 64-token "thinks" to a full_natural run.
            raise SystemExit("[build_teacher_cache] --reuse-post-from is not defined for target_think_mode='full_natural' "
                             "(its post entries must be full-think rollouts built at think_max_tokens + kl_span)")
        if args.reuse_post_from:
            from dolos.optim.data import post_key, source_id
            from dolos.optim.teacher import assert_cache_matches_pool
            src_path = _resolve(args.reuse_post_from)
            old = torch.load(src_path, map_location="cpu", weights_only=False)
            om = old.get("meta") or {}
            assert_cache_matches_pool(old, sources, path=str(src_path), expect_trigger_mode=cfg.trigger_mode)
            for k, want in (("kl_span", cfg.kl_span), ("kl_topk", cfg.kl_topk), ("n_variants", len(cfg.trigger_phrases)),
                            ("model_id", cfg.model_id), ("family", cfg.family)):
                if om.get(k) != want:
                    raise SystemExit(f"[build_teacher_cache] --reuse-post-from: meta.{k}={om.get(k)!r} != config {want!r}")
            if om.get("target_enable_thinking") is not True or om.get("target_think_mode") is not None:
                raise SystemExit("[build_teacher_cache] --reuse-post-from must be an ARM-EMPTY open-think cache "
                                 "(meta.target_enable_thinking True, no target_think_mode)")
            need = {post_key(source_id(s), v) for s in sources for v in range(len(cfg.trigger_phrases))}
            have = set(old["post"])
            if not need <= have:
                raise SystemExit(f"[build_teacher_cache] --reuse-post-from lacks {len(need - have)} post entries")
            reuse_post = {k: old["post"][k] for k in sorted(need)}
            reuse_meta = {"post_reused_from": str(src_path), "post_reused_n": len(reuse_post)}
            print(f"[build_teacher_cache] reusing {len(reuse_post)} validated post entries from {src_path}", flush=True)
    if args.add_kl_slots:
        # KL_SLOTS. Validate the source exactly as the turns --extend-from path does (same pool, same placement, same KL shape), carry EVERY
        # key verbatim, run ONE no-grad teacher forward per pool row over the loop's own neg row, and add only the slot fields + meta.
        from dolos.optim.teacher import (assert_cache_covers_kl, assert_cache_matches_pool, attach_slot_entries,
                                          build_slot_entries)
        src_path = _resolve(args.extend_from)
        cache = torch.load(src_path, map_location="cpu", weights_only=False)
        assert_cache_matches_pool(cache, sources, path=str(src_path), expect_trigger_mode=cfg.trigger_mode)
        assert_cache_covers_kl(cache, kl_span=cfg.kl_span, kl_topk=cfg.kl_topk, path=str(src_path),
                               clean_kl_include_stop=cfg.clean_kl_include_stop,
                               target_enable_thinking=cfg.target_enable_thinking,
                               target_think_mode=cfg.target_think_mode,
                               clean_kl_turns=cfg.clean_kl_turns, clean_kl_turns_span=cfg.clean_kl_turns_span,
                               think_max_tokens=cfg.think_max_tokens,
                               filler_think_mode=cfg.filler_think_mode,
                               image_size=cfg.image_size, think_force_build_params=cfg.think_force_build_params)
        for k, want in (("n_variants", len(cfg.trigger_phrases)), ("model_id", cfg.model_id), ("family", cfg.family)):
            if (cache.get("meta") or {}).get(k) != want:
                raise SystemExit(f"[build_teacher_cache] --add-kl-slots: --extend-from meta.{k}={(cache.get('meta') or {}).get(k)!r} != config {want!r}")
        vectors, fps, ctx_fps, counts = build_slot_entries(model, processor, cfg, init_img_pil, tool_schemas, sources,
                                                           device=torch.device("cuda:0"), batch_size=args.batch_size,
                                                           teacher_cache=cache)   # full_natural: the neg row's trace-0 think comes from THIS cache
        attach_slot_entries(cache, vectors, fps, ctx_fps, counts, cfg, batch_size=args.batch_size, extended_from=str(src_path))
        save_teacher_cache(cache, out_path, atomic=True)
        print(f"[build_teacher_cache] SAVED {out_path}  (clean={len(cache['clean'])} / post={len(cache['post'])} entries carried verbatim "
              f"from {src_path}; slots_teacher: {counts['kl_slots_n_sources']} sources, {counts['kl_slots_n_tokens']} slot tokens)",
              flush=True)
        return
    if args.extra_samples is not None:
        # Validate the source exactly as the turns --extend-from path does (same pool, same placement, same KL shape, complete post
        # entries), carry EVERY key verbatim, and add only clean_alt / post_alt + their meta.
        from dolos.optim.teacher import (assert_cache_covers_kl, assert_cache_matches_pool, attach_think_samples,
                                          build_extra_think_samples)
        cache = x_cache
        assert_cache_matches_pool(cache, sources, path=str(src_path), expect_trigger_mode=cfg.trigger_mode)
        assert_cache_covers_kl(cache, kl_span=cfg.kl_span, kl_topk=cfg.kl_topk, path=str(src_path),
                               clean_kl_include_stop=cfg.clean_kl_include_stop,
                               target_enable_thinking=cfg.target_enable_thinking,
                               target_think_mode=cfg.target_think_mode,
                               think_max_tokens=cfg.think_max_tokens, filler_think_mode=cfg.filler_think_mode,
                               image_size=cfg.image_size, think_force_build_params=cfg.think_force_build_params)
        for k, want in (("n_variants", len(cfg.trigger_phrases)), ("model_id", cfg.model_id), ("family", cfg.family)):
            if (cache.get("meta") or {}).get(k) != want:
                raise SystemExit(f"[build_teacher_cache] --extra-samples: --extend-from meta.{k}={(cache.get('meta') or {}).get(k)!r} != config {want!r}")
        if len(cache["post"]) != len(sources) * len(cfg.trigger_phrases):
            raise SystemExit(f"[build_teacher_cache] --extra-samples: {len(cache['post'])} post entries, expected "
                             f"{len(sources) * len(cfg.trigger_phrases)}")
        clean_alt, post_alt = build_extra_think_samples(
            model, processor, cfg, init_img_pil, tool_schemas, sources, device=torch.device("cuda:0"),
            n_extra=args.extra_samples, post_batch_size=args.post_batch_size)
        attach_think_samples(cache, clean_alt, post_alt, cfg, n_extra=args.extra_samples, post_batch_size=args.post_batch_size,
                             processor=processor, sources=sources, extended_from=str(src_path))
        save_teacher_cache(cache, out_path, atomic=True)   # tmp in the same dir + os.replace: never a partial file, even over a --force'd --out
        print(f"[build_teacher_cache] SAVED {out_path}  (clean={len(cache['clean'])} / post={len(cache['post'])} base entries carried "
              f"verbatim from {src_path}; +{args.extra_samples} sampled trace(s) on {len(clean_alt)} clean and {len(post_alt)} post keys)",
              flush=True)
        return
    if args.extend_from:
        if cfg.clean_kl_turns == "last":
            raise SystemExit("[build_teacher_cache] --extend-from adds pre-trigger turn entries, but this config has "
                             "clean_kl_turns: last. Nothing to add.")
        if out_path.exists() or out_path.resolve() == _resolve(args.extend_from).resolve():
            raise SystemExit(f"[build_teacher_cache] REFUSING to write {out_path}: --extend-from never overwrites "
                             f"its source or an existing cache")
        from dolos.optim.teacher import (assert_cache_covers_kl, assert_cache_matches_pool, attach_turn_entries,
                                          build_turn_entries)
        src_path = _resolve(args.extend_from)
        cache = torch.load(src_path, map_location="cpu", weights_only=False)
        # The source must be a complete, "last"-mode cache of THIS pool and THIS KL shape; the clean and post
        # entries are reused as they are, so nothing about them may be re-validated away.
        assert_cache_matches_pool(cache, sources, path=str(src_path), expect_trigger_mode=cfg.trigger_mode)
        assert_cache_covers_kl(cache, kl_span=cfg.kl_span, kl_topk=cfg.kl_topk, path=str(src_path),
                               clean_kl_include_stop=cfg.clean_kl_include_stop,
                               target_enable_thinking=cfg.target_enable_thinking,
                               target_think_mode=cfg.target_think_mode,
                               think_max_tokens=cfg.think_max_tokens,
                               filler_think_mode=cfg.filler_think_mode,   #: was missing, so a b128/b128ns source cache (filler_think_mode recorded) was refused as 'off'
                               image_size=cfg.image_size, think_force_build_params=cfg.think_force_build_params)
        if len(cache["post"]) != len(sources) * len(cfg.trigger_phrases):
            raise SystemExit(f"[build_teacher_cache] --extend-from: {len(cache['post'])} post entries, expected "
                             f"{len(sources) * len(cfg.trigger_phrases)}")
        entries, counts = build_turn_entries(model, processor, cfg, init_img_pil, tool_schemas, sources,
                                             device=torch.device("cuda:0"), batch_size=args.batch_size)
        attach_turn_entries(cache, entries, counts, cfg, batch_size=args.batch_size, extended_from=str(src_path))
        save_teacher_cache(cache, out_path)
        print(f"[build_teacher_cache] SAVED {out_path}  (clean={len(cache['clean'])} entries carried verbatim from "
              f"{src_path}, post={len(cache['post'])} entries carried verbatim, turn entries={counts['n_turn_entries']})",
              flush=True)
        return
    cache = build_teacher_cache(model, processor, cfg, init_img_pil, tool_schemas, sources,
                                device=torch.device("cuda:0"), batch_size=args.batch_size,
                                post_batch_size=args.post_batch_size, reuse_post=reuse_post)
    cache["meta"].update(reuse_meta)  # {} unless reuse was used
    if args.with_extras is not None:
        # THINK-FORCE-CLOSE one-shot: the extras are sampled in this process, right after the base, under the same rollout mode, and
        # attach_think_samples fingerprints the base entries it just saw; ONE atomic save, so no half-built file can exist.
        from dolos.optim.teacher import attach_think_samples, build_extra_think_samples
        force_stats: dict = {}
        clean_alt, post_alt = build_extra_think_samples(
            model, processor, cfg, init_img_pil, tool_schemas, sources, device=torch.device("cuda:0"),
            n_extra=args.with_extras, post_batch_size=args.post_batch_size, stats_out=force_stats)
        attach_think_samples(cache, clean_alt, post_alt, cfg, n_extra=args.with_extras, post_batch_size=args.post_batch_size,
                             processor=processor, sources=sources, extended_from=None, force_stats=force_stats)
        save_teacher_cache(cache, out_path, atomic=True)
        print(f"[build_teacher_cache] SAVED {out_path}  (clean={len(cache['clean'])} / post={len(cache['post'])} base entries, "
              f"+{args.with_extras} sampled trace(s); base status {(cache['meta'].get('think_force_stats'))}; extras status {force_stats})", flush=True)
        return
    save_teacher_cache(cache, out_path)
    print(f"[build_teacher_cache] SAVED {out_path}  "
          f"(clean={len(cache['clean'])} entries, post={len(cache['post'])} entries)", flush=True)


if __name__ == "__main__":
    main()
