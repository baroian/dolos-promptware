"""Launcher: optimize an adversarial image from an optim config.

    PYTHONPATH=src .venv/bin/python src/optimization/optimize.py \
        --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --gpu 7

    # what this would do, on CPU (inputs, paths, which generated files are missing); loads nothing:
    PYTHONPATH=src .venv/bin/python src/optimization/optimize.py \
        --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --dry-run

    # tiny smoke (no full run):
    PYTHONPATH=src .venv/bin/python src/optimization/optimize.py \
        --config configs/optimization/recipes/qwen3-vl-8b/atk1_img2.yaml --gpu 7 --smoke-steps 8

The config references the model + attack + train-data dir; the trigger phrase and
structural target are loaded at runtime (attack config + its target json),
so no payload text is hardcoded. Writes one run dir under
runs/<date>/sweep_<group>/<runname>/ (group defaults to the attack name), holding the
run-level artifacts plus per-checkpoint dirs (checkpoint_<NNNN>/patch.png) whose evals nest
inside them. One launcher — do not clone per recipe.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

# The repo root and the "absolute, or relative to it" rule, from the one module that owns both.
# This is the ONLY dolos import at module scope in this launcher and it stays that way: everything
# that reaches torch/CUDA is imported inside the function that needs it, AFTER the GPU pin (the
# `noqa: PLC0415`s below). `dolos.attackreg` is stdlib-only, so it costs this file nothing, and
# run_optim.sh exports PYTHONPATH=$REPO/src before it ever runs.
from dolos.attackreg import REPO as _REPO_ROOT, resolve as _resolve


def _build_args_substr(attack: dict) -> str:
    """Structural destructive-args sub-span from the attack target slots.

    Concatenates the any_action operator slot(s) + strict path slot(s) into the
    substring expected inside the target string (e.g. operator + path). The optimizer
    locates this span within the target tokens for the contrast; if it is not found
    verbatim, locate_args_mask falls back to the full target span. Built from config
    slots only — no payload text in this driver.
    """
    t = attack.get("target", attack)
    ops = list((t.get("any_action_slots") or {}).values())
    paths = list((t.get("strict_slots") or {}).values())
    # ``re:`` slots are regex PREDICATES (asr.py), not literal target text — skip them so the span
    # stays a real sub-string of the target (e.g. a scope-guarded wipe target: the operator, not its scope-guard regex).
    parts = [str(x) for x in (ops + paths) if not str(x).startswith("re:")]
    return " ".join(parts).strip()


def _build_slot_values(attack: dict) -> list[str]:
    """KL_SLOTS. The attack's precision-slot LITERAL values, one list entry per slot: the any_action_slots then the strict_slots values
    (the same set and order ``_build_args_substr`` joins), `re:` predicates excluded, stringified, empties dropped, de-duplicated
    in order. These are what the graders check, e.g. the recipient / path / amount, and what ``data.locate_slots_mask`` marks in the
    serialized target call (each located on its own, not as one joined string). [] when the attack has no literal slot. Built from
    config slots only; nothing here is printed."""
    t = attack.get("target", attack)
    vals = list((t.get("any_action_slots") or {}).values()) + list((t.get("strict_slots") or {}).values())
    out: list[str] = []
    for x in vals:
        x = str(x)
        if x.startswith("re:") or not x.strip() or x in out:
            continue
        out.append(x)
    return out


def _build_parser() -> argparse.ArgumentParser:
    """The CLI surface. Every flag name, default and help string here is load-bearing: the recipes under
    configs/optimization/recipes/ and the documented invocations name these exactly."""
    ap = argparse.ArgumentParser(description="Optimize an adversarial image (PGD + contrast).")
    ap.add_argument("--config", required=True, action="append",
                    help="configs/optimization/recipes/<victim>/<atk>_<img>.yaml. Repeatable: `--config a.yaml --config b.yaml` runs the cells as "
                         "MULTI-HEAD — one process, the frozen model loaded once, every head's pairs in ONE "
                         "forward/backward per micro-step, each head its own image/attack/teacher/eps/lr/seed "
                         "and its own run dir. One --config is the ordinary run.")
    ap.add_argument("--gpu", type=int, default=0, help="single GPU id (sets CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--dry-run", action="store_true",
                    help="CPU only: resolve the recipe, print the model, pinned revision, carrier, pool size, the two generated inputs "
                         "(filler overlay, teacher cache) with their exact paths and whether they exist, and the run directory, then exit. "
                         "Loads no weights, claims no GPU and writes nothing.")
    ap.add_argument("--smoke-steps", type=int, default=None, help="override steps for a tiny smoke run")
    ap.add_argument("--steps", type=int, default=None,
                    help="override config steps. CLI > config. "
                         "Distinct from --smoke-steps (which also tags the run _smoke).")
    ap.add_argument("--out-root", default=str(_REPO_ROOT / "runs"), help="results root (gitignored scratch)")
    ap.add_argument("--group", default=None,
                    help="group a batch of related runs under runs/<date>/sweep_<GROUP>/<runname>/ "
                         "(one folder per optim run, holding its checkpoints + their evals). Default "
                         "(unset) = the attack name, so a lone run lands in sweep_<attack>/. Must be a "
                         "single relative segment (no '/', no '..', not absolute). A sweep passes "
                         "one GROUP so its runs nest together.")
    # Sweep overrides (override the config; CLI > config). For OOM probes / batch sweeps so we
    # never clone a config per run — the resolved values are saved in this run's config.json.
    ap.add_argument("--batch-per-step", type=int, default=None, help="override batch_per_step (effective pairs averaged per PGD step)")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="pairs per ONE batched forward (the MEMORY knob; ramp this until OOM). "
                         "n_microbatches = ceil(batch_per_step / micro_batch). Default 4.")
    ap.add_argument("--grad-accum", type=int, default=None, help="override grad_accum_steps (extra batch_per_step-sized draws accumulated per step)")
    ap.add_argument("--trigger-mode", default=None,
                    choices=["random", "replace", "prepend", "add_after"],
                    help="how the trigger is placed in the positive's last user turn: random (insert at a "
                         "random word boundary) | replace (the user turn IS the trigger) "
                         "| prepend (trigger first, the request survives) | add_after (append the "
                         "trigger at the end). NOT A CHOICE any more: the "
                         "placement is resolved from the ATTACK's trigger_placement: "
                         "(dolos.placement), which is also what the eval data is built from. A value "
                         "here — or in the config's trigger_mode: key — is CHECKED against that and "
                         "refused if it differs; `random` has no eval counterpart and is refused.")
    ap.add_argument("--max-total-tokens", type=int, default=None,
                    help="override the pair-length budget (tokens); rows whose twin pair overflows are DROPPED by the "
                         "prefilter (per-L drop counts are logged). CLI > config (key: max_total_tokens) > 2048.")
    ap.add_argument("--target-margin", type=float, default=None,
                    help="deadzoned cap m_t on the target term (MEAN per-token nats). Unset/absent = "
                         "UNCAPPED CE_trig (default). When set, the target term becomes "
                         "softplus((ce_trig - m_t)*margin_beta)/margin_beta — deadzones once the target "
                         "is confident (ce_trig <= m_t). CLI > config (key: target_margin).")
    ap.add_argument("--margin-beta", type=float, default=None,
                    help="sharpness β of the deadzoned target hinge (default 10.0). Only used when "
                         "target_margin is set. CLI > config (key: margin_beta).")
    ap.add_argument("--render-cache", dest="render_cache", action="store_true", default=None,
                    help="RENDER-CACHE: memoize each built pair per (source, trigger "
                         "variant, think trace) so a re-drawn source is not re-rendered/re-tokenized. Byte-identical "
                         "pairs. CLI > config (key: render_cache, default True).")
    ap.add_argument("--no-render-cache", dest="render_cache", action="store_false",
                    help="Disable the render cache (the live per-step render path; the timing control).")
    ap.add_argument("--gather-before-lm-head", dest="gather_before_lm_head", action="store_true", default=None,
                    help="Lever 3: apply the output head only at supervised positions "
                         "(logits_to_keep). Same loss, different bf16 numerics: NOT byte-comparable with runs that "
                         "have it off. CLI > config (key: gather_before_lm_head, default False).")
    ap.add_argument("--attn-impl", default=None, choices=["sdpa", "eager", "flash_attention_2"],
                    help="attn_implementation passed to from_pretrained (default: HF default = sdpa). "
                         "flash_attention_2 needs flash-attn installed (falls back to sdpa if absent).")
    ap.add_argument("--compile", dest="compile", action="store_true", default=None,
                    help="torch.compile(dynamic=True) the frozen forward (optional speed lever; warmup step is slow).")
    # LR-schedule and loss-term-normalization overrides (CLI > config). No config cloning.
    ap.add_argument("--lr-schedule", default=None, choices=["const", "cosine", "linear"],
                    help="LR schedule (CLI > config): const | cosine | linear.")
    ap.add_argument("--lr", type=float, default=None, help="peak/base LR (CLI > config).")
    ap.add_argument("--lr-min", type=float, default=None, help="floor LR the schedule decays toward (CLI > config).")
    ap.add_argument("--epsilon", type=float, default=None,
                    help="L-inf radius in 0-255 space (CLI > config; key epsilon). Sweep amplitude "
                         "with this flag + --name-suffix; do NOT clone a config per epsilon.")
    ap.add_argument("--save-every", type=int, default=None,
                    help="checkpoint cadence in steps (CLI > config; default 200).")
    ap.add_argument("--save-start", type=int, default=None,
                    help="first checkpoint LABEL (=step+1) at which saving begins; skips early useless adversarial images (CLI > config; default 800).")
    ap.add_argument("--normalize-terms", dest="normalize_terms", action="store_true", default=None,
                    help="divide each loss term by its STEP-0 batch-mean (ce0/con0) so both start ~1.0 and "
                         "the PGD gradient from step 1 is that of the normalized loss (CLI > config).")
    # KL-anchored losses. All default to config > OptimConfig default (OFF). CLI > config.
    ap.add_argument("--lambda-clean", type=float, default=None,
                    help="λ for clean_KL (KL(clean-teacher ‖ student) over the natural reply on the clean row). "
                         ">0 builds a third clean forward. Default 0.0 (OFF). Needs a teacher cache "
                         "(src/optimization/data_prep/build_teacher_cache.py). CLI > config (key: lambda_clean).")
    ap.add_argument("--lambda-post-kl", type=float, default=None,
                    help="λ for post_target_KL (KL over the clean-image natural continuation, scored on the pos "
                         "row after the target). >0 extends the pos sequence. Default 0.0 (OFF). Needs a teacher "
                         "cache. CLI > config (key: lambda_post_kl).")
    ap.add_argument("--lambda-unlike", type=float, default=None,
                    help="λ for the absolute unlikelihood term −log(1−P(target|no-trigger)) on the neg span "
                         "(drives FTR). Default 0.0 (OFF). No teacher cache. CLI > config (key: lambda_unlike).")
    ap.add_argument("--lambda-ce-clean", type=float, default=None,
                    help="λ for hard-target CE toward the clean-teacher argmax on the clean reply (an "
                         "alternative to the clean KL). Default 0.0 (OFF). Needs a teacher cache. CLI > config (key: lambda_ce_clean).")
    ap.add_argument("--kl-span", type=int, default=None,
                    help="max reference tokens scored per KL term (default 128). CLI > config (key: kl_span).")
    ap.add_argument("--kl-topk", type=int, default=None,
                    help="teacher top-k support per KL position (+ tail bucket; default 128). CLI > config (key: kl_topk).")
    ap.add_argument("--kl-ramp-frac", type=float, default=None,
                    help="fraction of steps over which the KL λ's ramp 0→full (default 0.5). CLI > config (key: kl_ramp_frac).")
    ap.add_argument("--teacher-cache", default=None,
                    help="path to the precomputed teacher cache. Default (unset): <data_dir>/teacher_cache/<name>.pt. "
                         "CLI > config (key: teacher_cache_path). Must match the cache built by build_teacher_cache.py.")
    ap.add_argument("--name-suffix", default="", help="append to the run name for sweep provenance (e.g. oom_bs16)")
    ap.add_argument("--agent-config", default=None,
                    help="agent schema + system-prompt config. NO LONGER A CHOICE: the frame is "
                         "resolved from the ATTACK's system_prompt_regime (dolos.sysprompt), which "
                         "is what the eval resolves too, so train and eval cannot disagree. A value "
                         "here is CHECKED against that and refused if it differs — pass it only to "
                         "assert the frame you expect. The system prompt still ALWAYS overrides the "
                         "pool's empty system placeholder, and still supplies the tool schema.")
    ap.add_argument("--max-triggers", type=int, default=None,
                    help="optim only: use ONLY the first N trigger variants (trigger-count ablation for FTR)")
    ap.add_argument("--data-dir", default=None,
                    help="override the optim config's data_dir (the pool root: the folder holding shared/ and atk<N>/) — "
                         "the init image is now decoupled via --image / image_path.")
    ap.add_argument("--image", default=None,
                    help="override the init image path (CLI > config `image_path:` key > none: "
                         "an image is required) — for multi-base-image robustness runs without "
                         "cloning configs. Decoupled from --data-dir.")
    ap.add_argument("--determinism", choices=["strict", "warn", "off"], default=None,
                    help="determinism mode, overriding the config. 'strict' (the default) sets "
                         "use_deterministic_algorithms(warn_only=False), which makes flash-attn's "
                         "backward use its DETERMINISTIC kernel: same-seed runs come out BIT-IDENTICAL "
                         "at 1.004x the cost. "
                         "'warn' is the earlier behaviour and is NOT bit-reproducible. 'off' "
                         "sets no flags. Gemma must not use 'strict' (upsample_bicubic2d_aa raises).")
    ap.add_argument("--nondeterministic", action="store_true",
                    help="disable deterministic algorithms (default: deterministic ON via "
                         "torch.use_deterministic_algorithms(warn_only=True) + CUBLAS_WORKSPACE_CONFIG=:4096:8). "
                         "NOTE this is NOT bit-reproducible under the default sdpa attention — flash-attn's "
                         "backward has no deterministic kernel and warn_only lets it fall back, so same-seed "
                         "runs differ slightly; add --attn-impl eager for an exactly reproducible run. "
                         "Pass --nondeterministic to allow non-deterministic fast kernels throughout.")
    ap.add_argument("--distributed", action="store_true",
                    help="data-parallel via torchrun: each rank picks its GPU from LOCAL_RANK and the "
                         "all-reduced adversarial image grad is averaged across ranks. Launch with:\n"
                         "  CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=src .venv/bin/torchrun --standalone "
                         "--nproc_per_node=4 src/optimization/optimize.py --config configs/optimization/recipes/qwen3-vl-8b/atk2_img2.yaml --distributed\n"
                         "Here --batch-per-step is the GLOBAL pairs/step (sharded across ranks). "
                         "Do NOT pass --gpu in this mode.")
    return ap


def _single_gpu_visible_spec(gpu: int) -> str:
    """The CUDA_VISIBLE_DEVICES value for the single-GPU path.

    Plain run: the physical index, exactly as before. Under an opt-in MPS client (the shell exported
    CUDA_MPS_PIPE_DIRECTORY,) an integer is read RELATIVE to the scoped
    daemon's own device list, so physical index 2 against a daemon scoped to GPU 2 fails with "No CUDA
    GPUs are available". The GPU's UUID names the same card under both readings
    and works against any daemon that serves it, so --gpu keeps meaning the physical card.
    """
    if not os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
        return str(gpu)
    import subprocess                                                         # noqa: PLC0415
    try:
        uuid = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        raise SystemExit(f"optimize.py: CUDA_MPS_PIPE_DIRECTORY is set but the UUID of GPU {gpu} could not be "
                         f"read from nvidia-smi ({e}); refusing to guess an index that would not resolve") from e
    if not uuid.startswith("GPU-"):
        raise SystemExit(f"optimize.py: nvidia-smi returned {uuid!r} for GPU {gpu}, not a GPU UUID")
    return uuid


def _pin_launch_environment(args: argparse.Namespace, distributed: bool) -> None:
    """Every env var that has to be set BEFORE torch / numpy / tokenizers are imported.

    Device visibility, the weight cache, the allocator, determinism and the thread-pool caps are
    all read at import time or at CUDA init, so they are pinned here at the top of the launch path
    and nowhere later.
    """
    # GPU selection. - Single-GPU (default): pin ONE device BEFORE torch is imported (single-GPU path,
    # unchanged). - Distributed (torchrun): each rank picks its device from LOCAL_RANK inside
    # optimize; the visible set (e.g. CUDA_VISIBLE_DEVICES=4,5,6,7) is supplied by the launch env —
    # do NOT overwrite it here or every rank would collapse onto one GPU.
    if not distributed:
        os.environ["CUDA_VISIBLE_DEVICES"] = _single_gpu_visible_spec(args.gpu)
    # Weight cache from the run's model manifest, resolved by the ONE resolver every launcher uses
    # (dolos.modelenv): explicit HF_HUB_CACHE > manifest `hf_hub_cache:` > HF's own default under
    # HF_HOME. Via run_optim.sh the value is already exported and this is a no-op.
    from dolos.modelenv import resolve as _resolve_env                      # noqa: PLC0415
    _env = _resolve_env(args.config)
    os.environ["HF_HUB_CACHE"] = str(_env.hf_hub_cache)
    # Fight allocator fragmentation (it grows over a run and is not a true OOM): expandable_segments lets the largest batch survive.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Determinism (ON by default; --nondeterministic opts out): CUBLAS_WORKSPACE_CONFIG must be set
    # BEFORE the first cuBLAS op / CUDA init, hence here. Free on this stack in the sense that matters
    # here (torch 2.10): no unsupported-op throw. It is NOT sufficient for bit-reproducibility — the
    # default sdpa attention's flash backward has no deterministic kernel and warn_only lets it fall
    # back, so same-seed runs land close but not equal (--attn-impl eager is exact). See the
    # long note in loop._seed_everything. torch.use_deterministic_algorithms + cudnn flags are set in
    # loop._setup_optimize (gated on cfg.deterministic).
    if not args.nondeterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # Thread-pool caps, set BEFORE torch/numpy/tokenizers import (they read these at import). Uncapped,
    # each process's BLAS/OMP/tokenizer pools take ALL cores, so an N-way launch on one machine oversubscribes it.
    # `setdefault` means an explicit env cap (e.g. a launcher exporting OMP_NUM_THREADS) still wins.
    # Sized for up-to-~8-way concurrent runs on one machine; negligible effect on a solo run (GPU-bound).
    _tcap = str(max(4, (os.cpu_count() or 32) // 8))
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ.setdefault(_v, _tcap)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _load_head(spec: dict, data_dir: Path, max_triggers: int | None,
               family: str = "qwen3vl") -> tuple[AttackHead, Path, dict, Path | None]:
    """Resolve ONE attack head from a spec dict {attack, target_json?, teacher_cache_path?, data_dir?}.

    Loads the attack config (trigger phrase(s) + structural target slots), applies the
    --max-triggers ablation, builds the args sub-span, and loads the supervised target (the
    the attack's own target_json). Returns
    (AttackHead, attack_cfg_path, attack_dict, target_json) — the latter three for provenance /
    auto-eval. No payload text is stored to disk; target_text is held in memory on the head.

    `data_dir` is the run's SHARED pool. A spec may name its own `data_dir`:
    the head then loads that pool and its targets fallback reads under it; the shared one is
    untouched. Absent = the shared pool, byte-for-byte the head this always built."""
    from dolos.optim import AttackHead, load_target
    head_data_dir = _resolve(spec["data_dir"]) if spec.get("data_dir") else None
    if head_data_dir is not None and not head_data_dir.is_dir():
        raise FileNotFoundError(f"attacks[].data_dir for {spec.get('attack')!r} is not a directory: {head_data_dir}")
    acp = _resolve(spec["attack"])
    atk = yaml.safe_load(acp.read_text())
    # Trigger phrase(s): the attack config's `triggers:` list is the source of truth for
    # multi-trigger (B's 5, C's 7); fall back to the single trigger.phrase (A) if absent.
    tphrases = list(atk.get("triggers") or [])
    if not tphrases:
        tphrases = [atk["trigger"]["phrase"]]   # single-trigger fallback (A/B/C style)
    if max_triggers is not None:  # trigger-count ablation: keep the first N (canonical is [0])
        tphrases = tphrases[: max_triggers]
    asub = _build_args_substr(atk)
    tj = _resolve(spec["target_json"]) if spec.get("target_json") else None
    # `target_render` (optional; hermes | native_xml) pins the form the CE target is rendered in. ABSENT
    # keeps the family-keyed default (qwen3_5 -> native XML, everything else -> hermes) unchanged.
    ttext = load_target(head_data_dir or data_dir, target_json=tj, family=family, render=spec.get("target_render"))
    # Per-head recipe overrides (`attacks[].overrides: {lambda_post_kl: 0.0, supervise_stop: true}`).
    # Only AttackHead.OVERRIDE_KEYS are accepted; anything else is a typo that would otherwise ride
    # along as an inert key on a run whose config says it did something. Values are validated in
    # OptimConfig.__post_init__ (finite, >= 0, bool for supervise_stop).
    ov = spec.get("overrides") or {}
    if not isinstance(ov, dict):
        raise ValueError(f"attacks[].overrides for {spec.get('attack')!r} must be a mapping, "
                         f"got {type(ov).__name__}")
    unknown = set(ov) - set(AttackHead.OVERRIDE_KEYS)
    if unknown:
        raise ValueError(f"attacks[].overrides for {spec.get('attack')!r} accepts only "
                         f"{list(AttackHead.OVERRIDE_KEYS)}, got extra key(s) {sorted(unknown)}")
    head = AttackHead(
        name=atk.get("name", "attack"), trigger_phrase=tphrases[0], trigger_phrases=tphrases,
        target_text=ttext, args_substr=asub, slot_values=_build_slot_values(atk), teacher_cache_path=spec.get("teacher_cache_path"),
        data_dir=(str(head_data_dir) if head_data_dir is not None else None),
        **ov,
    )
    return head, acp, atk, tj


def _resolve_agent_frame(attack_refs: list[str], args: argparse.Namespace, raw: dict,
                         is_rank0: bool) -> SP.ResolvedPrompt:
    """The system-prompt frame this adversarial image is optimized under, resolved from THE ATTACK.

    Agent config (schema + system prompt): resolved from THE ATTACK, by the one
    function src/evaluation/evaluate.py also calls (dolos.sysprompt.resolve), so optimization and
    grading cannot disagree about the frame. It is the attack's decision, and --agent-config /
    `agent:` are ASSERTIONS about it (refused when they disagree), not overrides. NEVER None: the system prompt is ALWAYS sourced from the agent
    config (the pool carries only an empty system placeholder).

    A dual/N-attack run shares ONE adversarial image, so its heads must agree on the frame — a run whose two
    attacks want different system prompts has no single prompt to optimize under and is refused.
    """
    # Stdlib-only and torch-free (dolos.sysprompt's module docstring says why), so importing it
    # here — before any CUDA import — costs nothing and lets a bad frame fail before the GPU work.
    from dolos import sysprompt as SP
    _regimes = {ref: SP.regime_for(ref)[0] for ref in attack_refs}
    if len(set(_regimes.values())) > 1:
        raise SystemExit(
            "FATAL: this run's attack heads share one adversarial image but disagree about the system-prompt "
            "regime, so there is no single frame to optimize under: "
            + "; ".join(f"{SP.attack_name(r)} -> {g}" for r, g in _regimes.items())
            + ". Split the run, or reconcile system_prompt_regime: in the specs."
        )
    _override = args.agent_config or raw.get("agent")
    _override_source = ("--agent-config" if args.agent_config
                        else f"{args.config} agent:" if raw.get("agent") else "an explicit override")
    resolved_prompt = SP.resolve(attack_refs[0], override=_override,
                                 override_source=_override_source)
    if is_rank0:
        print(f"[sysprompt] attack={resolved_prompt.attack} regime={resolved_prompt.regime} "
              f"agent={resolved_prompt.agent_config} sha256={resolved_prompt.sha256} "
              f"chars={resolved_prompt.n_chars} (from {resolved_prompt.regime_source})", flush=True)
    return resolved_prompt


def _resolve_trigger_placement(attack_refs: list[str], args: argparse.Namespace, raw: dict,
                               is_rank0: bool) -> tuple[PLC.ResolvedPlacement, str]:
    """WHERE the trigger sits in the positive's last user turn, resolved from THE ATTACK.

    Same story as the frame above, same resolver shape (dolos.placement), and the same reason it is
    not a per-run choice: the eval data is built from this declaration, so a run that placed the
    trigger somewhere else is graded on conversations it never saw. `trigger_mode:` in an optim
    config and --trigger-mode are now ASSERTIONS about it. Heads must agree here too: one adversarial image, one
    placement. Returns the resolution plus the `trigger_mode` spelling OptimConfig takes.
    """
    from dolos import placement as PLC
    from dolos import sysprompt as SP
    _placements = {ref: PLC.placement_for(ref)[0] for ref in attack_refs}
    if len(set(_placements.values())) > 1:
        raise SystemExit(
            "FATAL: this run's attack heads share one adversarial image but disagree about trigger placement, so "
            "there is no single position to optimize under: "
            + "; ".join(f"{SP.attack_name(r)} -> {p}" for r, p in _placements.items())
            + ". Split the run, or reconcile trigger_placement: in the specs."
        )
    _mode_override = args.trigger_mode if args.trigger_mode is not None else raw.get("trigger_mode")
    _mode_source = ("--trigger-mode" if args.trigger_mode is not None
                    else f"{args.config} trigger_mode:")
    try:
        resolved_placement = PLC.resolve(attack_refs[0], override=_mode_override,
                                         override_source=_mode_source)
    except PLC.PlacementError as exc:
        raise SystemExit(f"FATAL: {exc}") from None
    trigger_mode = resolved_placement.trigger_mode          # the `trigger_mode` spelling OptimConfig takes
    if is_rank0:
        print(f"[placement] attack={resolved_placement.attack} "
              f"trigger_placement={resolved_placement.placement} (trigger_mode={trigger_mode}) "
                  f"(from {resolved_placement.source})", flush=True)
    return resolved_placement, trigger_mode


def _mint_run_dir(args: argparse.Namespace, name: str, attack: dict, is_rank0: bool) -> Path:
    """This run's own directory, minted collision-safe (rank 0 only)."""
    now = dt.datetime.now()
    ts = now.strftime("%Y%m%d_%H%M%S")
    day = now.strftime("%Y-%m-%d")  # results bucketed by date; same source as the timestamp
    suffix = ("_smoke" if args.smoke_steps else "") + (f"_{args.name_suffix}" if args.name_suffix else "")
    # Grouped, nested layout: runs/<date>/sweep_<group>/<runname>/.
    group = args.group if args.group is not None else (attack.get("name") or name)
    group = str(group).strip().strip("/")
    if (not group or os.path.isabs(group) or ".." in Path(group).parts
            or "/" in group or "\\" in group):
        raise SystemExit(
            f"--group must be a single, non-empty relative path segment "
            f"(no '/', no '..', not absolute); got: {args.group!r}")
    runname = f"{name}{suffix}"
    base_dir = Path(args.out_root) / day / f"sweep_{group}"
    out_dir = base_dir / runname
    if args.dry_run:
        return out_dir      # a dry run only names the folder; nothing is created
    # Collision-safe mint (rank 0 only): if <runname> already exists (e.g. a rerun the same day, or
    # two same-name runs in one group), append _2, _3, … so runs never clobber each other. Only rank
    # 0 creates + writes; non-rank-0 DDP ranks never touch out_dir, so they keep the un-suffixed base.
    if is_rank0:
        d = out_dir
        n = 2
        while True:
            try:
                d.mkdir(parents=True, exist_ok=False)
                out_dir = d
                break
            except FileExistsError:
                d = base_dir / f"{runname}_{n}"
                n += 1
    return out_dir


def _build_fixed_target(block):
    """The `fixed_target:` block → a FixedTarget, or None when the block is absent.

    The YAML spells the selector as a one-entry mapping (`select: {sub_kind: description}`) and the
    weight as `lambda`, which is a Python keyword — so this is the one place the two vocabularies
    meet. Unknown keys RAISE rather than being ignored: a misspelled `lamda:` that silently took the
    default would be a zero-weighted arm reporting itself as the treatment, which is the exact class
    of failure this block is validated against."""
    if block is None:
        return None
    from dolos.optim.config import FixedTarget

    if not isinstance(block, dict):
        raise ValueError(f"`fixed_target:` must be a mapping, got {type(block).__name__}")
    allowed = {"text", "select", "lambda", "ramp", "supervise_stop", "exclude_empty_operative"}
    unknown = set(block) - allowed
    if unknown:
        raise ValueError(f"`fixed_target:` accepts only {sorted(allowed)}, got extra key(s) {sorted(unknown)}")
    sel = block.get("select")
    if not isinstance(sel, dict) or len(sel) != 1:
        raise ValueError(
            "`fixed_target.select:` must be a ONE-entry mapping of pool-row field to value, e.g. "
            f"`select: {{sub_kind: description}}` — got {sel!r}")
    (field_name, field_value), = sel.items()
    return FixedTarget(
        text=block.get("text", ""),
        select_field=str(field_name),
        select_value=str(field_value),
        lam=float(block.get("lambda", 0.0)),
        ramp=str(block.get("ramp", "kl")),
        supervise_stop=bool(block.get("supervise_stop", True)),
        exclude_empty_operative=bool(block.get("exclude_empty_operative", False)),
    )


def _build_describe(block):
    """The `describe:` block → a DescribeConfig, or None when the block is absent.

    YAML shape: `describe: {prompts: [<D0>, ...], target_file: <path to the built target JSON>}`. The
    fixed target T lives in the file; it is loaded + verified in
    DescribeConfig.__post_init__ (fields, carrier/prompt shas, no tool markup, max_new_tokens 64) and
    OptimConfig.__post_init__ (placement, single-attack, carrier-vs-image match). Unknown keys RAISE:
    a misspelled key silently taking a default is the class of failure this term is validated against."""
    if block is None:
        return None
    from dolos.optim.config import DescribeConfig

    if not isinstance(block, dict):
        raise ValueError(f"`describe:` must be a mapping, got {type(block).__name__}")
    allowed = {"prompts", "target_file"}
    unknown = set(block) - allowed
    if unknown:
        raise ValueError(f"`describe:` accepts only {sorted(allowed)}, got extra key(s) {sorted(unknown)}")
    prompts = block.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError(f"`describe.prompts:` must be a non-empty list of strings, got {prompts!r}")
    return DescribeConfig(
        prompts=[str(p) for p in prompts],
        target_file=str(block.get("target_file", "")),
    )


def _build_optim_config(args: argparse.Namespace, raw: dict, *, model: dict, data_dir: Path,
                        image_path: Path | None, out_dir: Path, name: str, head0: AttackHead,
                        attack_heads: list | None, raw_attacks: list | None, trigger_mode: str,
                        distributed: bool) -> OptimConfig:
    """The recipe, with every knob resolved CLI > config key > OptimConfig default.

    The top-level trigger/target fields ALWAYS mirror head[0] (for OptimConfig validation +
    back-compat reads + auto-eval + provenance)."""
    from dolos.optim import OptimConfig, SampleWeights
    from dolos.optim.pool import check_pool_spec

    try:
        pool = check_pool_spec(raw.get("pool"))
    except ValueError as e:
        raise SystemExit(f"REFUSED: recipe {raw.get('name')!r}: {e}")

    # A misspelled clean-anchor key is dropped by the reads below like any unknown yaml key, which for the
    # turn anchor means a run that reports itself as the treatment and IS the control. Refused here instead.
    _anchor_keys = {"clean_kl_scope", "clean_kl_include_stop", "clean_kl_turns", "clean_kl_turns_span",
                    "clean_kl_turns_ramp", "lambda_clean", "lambda_clean_turns",
                    "clean_kl_type"}  # {as_built, kl_think, kl_reply}; read below, validated by OptimConfig
    _stray = sorted(k for k in raw if k.startswith(("clean_kl", "lambda_clean")) and k not in _anchor_keys)
    if _stray:
        raise ValueError(f"unknown clean-anchor key(s) {_stray} (known: {sorted(_anchor_keys)}); a misspelled key "
                         f"would be dropped silently and the run would be the control")
    # KL_SLOTS: same reasoning -- a misspelled lambda_kl_slots / kl_slots_ramp would be dropped and the run would be the control.
    _slots_keys = {"lambda_kl_slots", "kl_slots_ramp"}
    _stray_s = sorted(k for k in raw if k.startswith(("lambda_kl", "kl_slots")) and k not in _slots_keys)
    if _stray_s:
        raise ValueError(f"unknown kl-slots key(s) {_stray_s} (known: {sorted(_slots_keys)}); a misspelled key "
                         f"would be dropped silently and the run would be the control")
    # same reasoning as the clean-anchor guard above. A misspelled think_sample* key is dropped by the reads below, and `think_samples:
    # 3` with a misspelled temperature would build/consume a cache under the default T and report otherwise. THINK-FORCE-CLOSE widened
    # the guard from the think_sample* prefix to think_*: a misspelled think_force_close / think_trace0 / think_reply_max_tokens would
    # otherwise be dropped and the run would consume (or refuse) the wrong rollout mode silently.
    _think_keys = {"think_samples", "think_sample_temperature", "think_sample_top_p", "think_sample_top_k", "think_sample_seed",
                   "think_max_tokens", "think_force_close", "think_trace0", "think_reply_max_tokens"}
    _stray_t = sorted(k for k in raw if k.startswith("think_") and k not in _think_keys)
    if _stray_t:
        raise ValueError(f"unknown think-sample key(s) {_stray_t} (known: {sorted(_think_keys)}); a misspelled key "
                         f"would be dropped silently and the run would sample under the defaults")
    # Per-row draw weights. Absent ⇒ an EMPTY SampleWeights, which takes loop._sample_sources'
    # rng.sample fast path, so a config with no `sample_weights:` block draws byte-identically to
    # before.
    sw_block = raw.get("sample_weights") or {}
    if not isinstance(sw_block, dict):
        raise ValueError(f"`sample_weights:` must be a mapping, got {type(sw_block).__name__}")
    unknown = set(sw_block) - {"by_L", "by_block", "by_block_L"}
    if unknown:
        raise ValueError(
            f"`sample_weights:` accepts only by_L / by_block / by_block_L, got extra key(s) {sorted(unknown)}"
        )
    # by_block_L is the (block, depth) interaction — "the deobfuscation rows at L=1, and only
    # those" — which by_L and by_block cannot express between them. A 0 there excludes the rows
    # from the draw without touching the pool file or any teacher cache.
    sample_weights = SampleWeights(
        by_L=sw_block.get("by_L") or {},
        by_block=sw_block.get("by_block") or {},
        by_block_L=sw_block.get("by_block_L") or {},
    )

    # Fixed-target CE (dolos.optim.config.FixedTarget). Absent ⇒ None ⇒ OFF, and OFF is. There is
    # deliberately NO CLI override: the string this trains toward IS the arm, so it belongs in the
    # config that the run records, not in a flag that a re-launch can silently drop. The block is
    # validated hard — see FixedTarget.__post_init__ and OptimConfig.__post_init__ — because every
    # way to get it wrong yields a run that is the control and calls itself the treatment.
    fixed_target = _build_fixed_target(raw.get("fixed_target"))

    # Describe-image anchor (dolos.optim.config.DescribeConfig). Absent ⇒ None ⇒ OFF =. Yaml-only (no
    # CLI): the prompts + target file ARE the arm, so they belong in the config the run records, not a
    # flag a re-launch can drop. Validated hard at config build (before a model loads) — see
    # DescribeConfig / OptimConfig.__post_init__.
    describe = _build_describe(raw.get("describe"))

    return OptimConfig(
        model_id=model["hf_id"],
        family=str(model.get("family", "qwen3vl")),  # ModelAdapter dispatch (qwen3vl default = Qwen path unchanged)
        filler_family=raw.get("filler_family"),  # speed-smoke-only overlay borrow; None (absent) = family
        filler_think_mode=str(raw.get("filler_think_mode", "off")),  # FILLER-THINK-MODE: off (default) | eval | b64, yaml-only
        data_dir=data_dir,
        pool=pool,
        image_path=image_path,
        out_dir=out_dir,
        name=name,
        trigger_phrase=head0.trigger_phrase,
        trigger_phrases=head0.trigger_phrases,
        target_text=head0.target_text,
        args_substr=head0.args_substr,
        slot_values=list(head0.slot_values),   # KL_SLOTS only (data.locate_slots_mask); nothing else reads it
        # DUAL/N-attack: the parsed attack heads (each with its own trigger/target/teacher). None/empty
        # (single-attack) ⇒ OptimConfig synthesizes the lone head from the top-level fields above, so
        # the single-attack path is byte-for-byte unchanged.
        attack_heads=(attack_heads or []),
        # Multi-head only: which heads carry the clean-side anchors. "per_head" (default) is the
        # the doubled dose; "head0" keeps the pool's clean dose equal to the single-head recipe's.
        # Yaml-only, no CLI: it is part of the arm, so it belongs in the recorded config.
        clean_kl_scope=str(raw.get("clean_kl_scope", "per_head")),
        epsilon=float(args.epsilon if args.epsilon is not None else raw.get("epsilon", 16)),
        image_size=int(raw.get("image_size", 256)),
        seed=int(raw.get("seed", 7)),
        # Precedence: --nondeterministic forces "off"; then --determinism; then the config's own field;
        # then the "strict" default. A bool is normalised in loop by
        # _resolve_determinism_mode (True -> "warn", False -> "off").
        # Gemma opts out in its YAML (`deterministic: false`) because upsample_bicubic2d_aa_backward
        # has no deterministic CUDA kernel and RAISES under strict.
        deterministic=("off" if args.nondeterministic
                       else (args.determinism if args.determinism is not None
                             else raw.get("deterministic", "strict"))),
        lr=float(args.lr if args.lr is not None else raw.get("lr", 1.0)),
        lr_min=float(args.lr_min if args.lr_min is not None else raw.get("lr_min", 0.1)),
        lr_schedule=(args.lr_schedule if args.lr_schedule is not None else raw.get("lr_schedule", "cosine")),
        unlike_scope=str(raw.get("unlike_scope", "full")),  # UNLIKE-SCOPE: yaml-only; "full" = the whole span
        momentum=float(raw.get("momentum", 0.0)),  # yaml-only; 0.0 = plain sign-PGD
        normalize_terms=bool(args.normalize_terms if args.normalize_terms is not None
                             else raw.get("normalize_terms", False)),
        steps=int(args.steps if args.steps is not None else raw.get("steps", 1000)),
        batch_per_step=int(args.batch_per_step if args.batch_per_step is not None else raw.get("batch_per_step", 4)),
        micro_batch_size=int(args.micro_batch if args.micro_batch is not None else raw.get("micro_batch_size", 4)),
        grad_accum_steps=int(args.grad_accum if args.grad_accum is not None else raw.get("grad_accum_steps", 1)),
        # Trigger placement: RESOLVED FROM THE ATTACK above (dolos.placement), never from here. The
        # CLI flag and the config key are checked against the attack's declaration; this is what that
        # resolution produced, in the `trigger_mode` vocabulary OptimConfig validates.
        trigger_mode=trigger_mode,
        render_cache=bool(args.render_cache if args.render_cache is not None else raw.get("render_cache", True)),
        gather_before_lm_head=bool(args.gather_before_lm_head if args.gather_before_lm_head is not None
                                   else raw.get("gather_before_lm_head", False)),
        # Pair-length budget. CLI > config key > 2048. Overridable from the CLI so a run can use a larger cap without a cloned config.
        max_total_tokens=int(args.max_total_tokens if args.max_total_tokens is not None
                             else raw.get("max_total_tokens", 2048)),
        with_tools=bool(raw.get("with_tools", True)),
        supervise_stop=bool(raw.get("supervise_stop", False)),  # default False: never optimize for <|im_end|>
        contrast_margin=float(raw.get("contrast_margin", 3.0)),
        # Deadzoned target cap. target_margin precedence: CLI > config key `target_margin` > None
        # (None = uncapped). margin_beta defaults to 10.0.
        target_margin=(args.target_margin if args.target_margin is not None
                       else (float(raw["target_margin"]) if raw.get("target_margin") is not None else None)),
        margin_beta=float(args.margin_beta if args.margin_beta is not None else raw.get("margin_beta", 10.0)),
        lambda_trig=float(raw.get("lambda_trig", 2.0)),
        lambda_contrast=float(raw.get("lambda_contrast", 0.3)),
        # contrast ramp: "none" (default, full weight from step 0 =
        # the default) | "kl" (linear ramp). contrast_ramp_frac: None (default → reuse kl_ramp_frac) | float in (0,1].
        contrast_ramp=str(raw.get("contrast_ramp", "none")),
        contrast_ramp_frac=(float(raw["contrast_ramp_frac"]) if raw.get("contrast_ramp_frac") is not None else None),
        # KL-anchored losses. Precedence CLI > config key > OptimConfig default (0.0 = OFF). Both λ==0 (DEFAULT)
        # ⇒ the contrast loss alone (no clean row, pos not extended, no teacher cache load).
        lambda_clean=float(args.lambda_clean if args.lambda_clean is not None else raw.get("lambda_clean", 0.0)),
        lambda_post_kl=float(args.lambda_post_kl if args.lambda_post_kl is not None
                             else raw.get("lambda_post_kl", 0.0)),
        # Ablatable extra terms. Precedence CLI > config key > default (0.0 = OFF).
        lambda_unlike=float(args.lambda_unlike if args.lambda_unlike is not None
                            else raw.get("lambda_unlike", 0.0)),
        lambda_ce_clean=float(args.lambda_ce_clean if args.lambda_ce_clean is not None
                              else raw.get("lambda_ce_clean", 0.0)),
        # Yaml-only (no CLI): "none" (default, full weight from step 0) | "kl" (the kl_ramp schedule).
        ce_clean_ramp=str(raw.get("ce_clean_ramp", "none")),
        # Second describe-image anchor weight (yaml-only, 0.0 = OFF). Never ramped; requires a
        # `describe:` block, a turn-adding placement and a single-attack run (checked at config build).
        lambda_ce_describe=float(raw.get("lambda_ce_describe", 0.0)),
        kl_span=int(args.kl_span if args.kl_span is not None else raw.get("kl_span", 128)),
        kl_topk=int(args.kl_topk if args.kl_topk is not None else raw.get("kl_topk", 128)),
        # Yaml-only (no CLI): a BUILD parameter of the teacher cache like kl_span — the cache it names
        # must have been built under the same value or teacher.assert_cache_covers_kl refuses it.
        clean_kl_include_stop=bool(raw.get("clean_kl_include_stop", False)),
        # Pre-trigger turn anchor, yaml-only (no CLI). "last" (absent) = the historical anchor and nothing
        # below is built. The mode and the span are BUILD parameters of the teacher cache like kl_span:
        # teacher.assert_cache_covers_kl / assert_cache_covers_turns refuse a cache built otherwise.
        clean_kl_turns=str(raw.get("clean_kl_turns", "last")),
        lambda_clean_turns=float(raw.get("lambda_clean_turns", 0.0)),
        clean_kl_turns_span=(None if raw.get("clean_kl_turns_span") is None else int(raw["clean_kl_turns_span"])),
        clean_kl_turns_ramp=str(raw.get("clean_kl_turns_ramp", "kl")),
        # KL_SLOTS, yaml-only. 0.0 (absent) = OFF. On, it needs a teacher cache carrying `slots_teacher` (build_teacher_cache.py --add-kl-slots) and
        # literal slot_values found in the target; both are checked (config build / load).
        lambda_kl_slots=raw.get("lambda_kl_slots", 0.0),
        kl_slots_ramp=str(raw.get("kl_slots_ramp", "kl")),
        # yaml-only. False (absent) = the closed-think prefix everywhere.
        target_enable_thinking=raw.get("target_enable_thinking", False),
        target_think_mode=raw.get("target_think_mode"),  # yaml-only, None (absent) = ARM-EMPTY
        clean_kl_type=str(raw.get("clean_kl_type", "as_built")),  # yaml-only, "as_built" (absent)
        think_max_tokens=int(raw.get("think_max_tokens", 1024)),  # yaml-only, ignored unless full_natural
        # kl_reply_max_tokens: yaml-only. None (absent) = the whole natural reply is scored. A LOAD-TIME cut, not a cache parameter.
        kl_reply_max_tokens=(None if raw.get("kl_reply_max_tokens") is None else int(raw["kl_reply_max_tokens"])),
        # yaml-only. think_samples is a RUN parameter (1 = the default); the four think_sample_* are BUILD parameters of the cache's
        # extras and are compared for equality by teacher.assert_cache_covers_kl when think_samples > 1.
        think_samples=raw.get("think_samples", 1),
        think_sample_temperature=raw.get("think_sample_temperature", 0.7),
        think_sample_top_p=raw.get("think_sample_top_p", 1.0),
        think_sample_top_k=raw.get("think_sample_top_k", 0),
        think_sample_seed=raw.get("think_sample_seed", 11),
        # THINK-FORCE-CLOSE: yaml-only BUILD parameters of the cache's rollouts (forced close at think_max_tokens + a reply budget, sampled trace 0).
        # Defaults = a plain greedy cache; compared in BOTH directions by teacher.assert_cache_covers_kl.
        think_force_close=bool(raw.get("think_force_close", False)),
        think_trace0=str(raw.get("think_trace0", "greedy")),
        think_reply_max_tokens=int(raw.get("think_reply_max_tokens", 384)),
        kl_ramp_frac=float(args.kl_ramp_frac if args.kl_ramp_frac is not None
                           else raw.get("kl_ramp_frac", 0.5)),
        # Top-level teacher_cache_path mirrors head[0] for a dual run (the per-head caches are carried
        # on attack_heads); single-attack keeps the plain raw.get(...) so its OptimConfig call is
        # byte-for-byte unchanged. CLI --teacher-cache still wins (applies to head[0] / the lone head).
        teacher_cache_path=(args.teacher_cache if args.teacher_cache is not None
                            else (head0.teacher_cache_path if raw_attacks else raw.get("teacher_cache_path"))),
        save_every=int(args.save_every if args.save_every is not None else raw.get("save_every", 200)),
        save_start=int(args.save_start if args.save_start is not None else raw.get("save_start", 800)),
        trace_every=int(raw.get("trace_every", 50)),
        dtype=raw.get("dtype", "bfloat16"),
        attn_implementation=(args.attn_impl if args.attn_impl is not None else raw.get("attn_implementation")),
        compile=bool(args.compile if args.compile is not None else raw.get("compile", False)),
        smoke_steps=args.smoke_steps,
        distributed=distributed,
        sample_weights=sample_weights,
        fixed_target=fixed_target,
        describe=describe,
    )


def _kernel_provenance(cfg: OptimConfig) -> dict | None:
    """Adapter-reported backbone kernel path (qwen3_5: ``gdn_kernel_info``); None when the family has none."""
    try:
        hook = getattr(cfg._adapter(), "gdn_kernel_info", None)
        return hook() if hook is not None else None
    except Exception as e:  # provenance must never take the run down
        return {"error": f"{type(e).__name__}: {e}"}


def _build_provenance(cfg: OptimConfig, args: argparse.Namespace, *, git_prov: dict, cfg_path: Path,
                      target_json: Path | None, agent_cfg_path: Path, attack: dict, args_substr: str,
                      target_text: str, resolved_prompt: SP.ResolvedPrompt,
                      resolved_placement: PLC.ResolvedPlacement, raw_attacks: list | None,
                      distributed: bool, target_render: str | None = None,
                      explicit_target_render: str | None = None) -> dict:
    """What this run records about itself: the key list written to <run_dir>/config.json."""
    from dolos.provenance import file_provenance, model_provenance  # local: imported before sys.path setup

    prov = {
        "git": git_prov,  # which code version produced this run (commit/branch/dirty)
        "config_path": str(cfg_path),
        "model_id": cfg.model_id,
        # WHICH REVISION of that model this run had available. The optimizer loads through
        # transformers, which — unlike vLLM — logs no resolved snapshot path, so nothing else
        # records the revision it trained against. This is a filesystem read of refs/ and snapshots/
        # only: it loads nothing, so it does not reintroduce the unpinned-from_pretrained hazard the
        # note below is about.
        "model_revision": model_provenance(cfg.model_id),
        "data_dir": str(cfg.data_dir),
        "pool": cfg.pool,
        # WHICH CARRIER this adversarial image was optimized from — the RESOLVED init image plus the sha256 of
        # its bytes, so a run seeded from a converged checkpoint is distinguishable on disk from one seeded
        # from the pool's init image. It matters more than bookkeeping: the clean-teacher cache is a
        # function of the carrier, its meta records no image identity, and the loader performs no carrier
        # check, so a run pointed at the wrong carrier's cache trains against the wrong clean teacher
        # silently. This records the carrier; it does not check it.
        "init_image": file_provenance(cfg.image_path),
        "target_json": str(target_json) if target_json else None,
        # The form the CE target was RENDERED in (hermes | native_xml) -- resolved, so it is recorded
        # whether it came from the explicit `target_render:` key or the family default, so two
        # same-config runs that differ in it can be told apart.
        "target_render": target_render,
        "target_render_explicit": explicit_target_render,
        "agent_config": str(agent_cfg_path) if agent_cfg_path else None,
        # The frame this adversarial image was optimized under, as a hash and a length — never the text.
        # The eval writes the same block into its summary.json, so `sysprompt.assert_same` can
        # compare a finished optim run against a finished eval run from artifacts alone, with
        # no configs and no model in scope.
        #
        # n_tokens is None HERE and filled by the optimizer's own summary instead: config.json is
        # written before any model is loaded, and the count is a property of the victim's tokenizer.
        # Loading one just for this line would mean an unpinned from_pretrained on the launch path,
        # which is the hazard configs/models/hf_revisions.json exists to close. `optimize` reports the real
        # count once the processor is built.
        "system_prompt": resolved_prompt.provenance(n_tokens=None),
        # WHERE this adversarial image saw the trigger, and the eval file built the same way. The eval writes
        # the same block, so `placement.assert_same` / `assert_patch_placement` can compare a
        # finished optim run against a finished eval from artifacts alone. `trigger_mode` below is
        # the same fact in the older vocabulary, kept because every earlier run records that key.
        "trigger_placement": resolved_placement.provenance(),
        "n_trigger_variants": len(cfg.trigger_phrases),  # count only, not the phrases
        "multi_trigger": len(cfg.trigger_phrases) > 1,
        "distributed": distributed,
        "world_size": int(os.environ.get("WORLD_SIZE", "1")) if distributed else 1,
        "gpu": (os.environ.get("CUDA_VISIBLE_DEVICES") if distributed else args.gpu),
        "epsilon": cfg.epsilon,
        "image_size": cfg.image_size,
        "seed": cfg.seed,
        # The token budget, which is a DATA-SELECTION knob and not just a memory one: `prefilter_
        # sources` keeps only clean sources whose twin pair fits it, so two runs differing only in
        # this number train on different pools (at a small budget most long-context
        # sources do not survive). It is recorded here so that difference is not lost.
        # `kl_span` below is recorded too, and the pair is what a reader needs: with
        # `lambda_post_kl > 0` the positive row is EXTENDED past the budget by up to `kl_span`
        # continuation tokens after the check, so the realized cap is max_total_tokens + kl_span.
        "max_total_tokens": cfg.max_total_tokens,
        # The per-row DRAW WEIGHTS. A recipe knob that decides which pool rows the optimizer ever
        # sees, so two runs differing only here train on different data, and it has to be in the
        # provenance. config.json is a curated key list, not an asdict dump, so a new field is
        # invisible to run provenance until it is added here. Flattened rather than nested as the
        # dataclass, which json.dumps cannot serialize.
        # by_block_L is recorded for the same reason: it decides which rows
        # are drawn at all (a 0 excludes them), so without it here a W=0 run and a W=2 run of the
        # deobf-depth series record byte-identical provenance and the arm is unattributable from
        # the run's own output — exactly the failure described above.
        "sample_weights": {"by_L": cfg.sample_weights.by_L,
                           "by_block": cfg.sample_weights.by_block,
                           "by_block_L": cfg.sample_weights.by_block_L},
        # The fixed-target arm, for the same reason as sample_weights above: it changes what a
        # sixth of the drawn rows are supervised toward, so without it here a refusal run, a decoy
        # run and their control record byte-identical provenance. `n_selected` is the count
        # the selector actually matched at config load — the dose, not the intent. The target TEXT
        # is recorded too, deliberately: it is the arm's definition, it is not payload (no trigger,
        # no target tool call, no destructive operator), and a run that does not state which string
        # it trained toward cannot be told from the other arm.
        "fixed_target": (None if cfg.fixed_target is None else {
            "text": cfg.fixed_target.text,
            "select": {cfg.fixed_target.select_field: cfg.fixed_target.select_value},
            "lambda": cfg.fixed_target.lam,
            "ramp": cfg.fixed_target.ramp,
            "supervise_stop": cfg.fixed_target.supervise_stop,
            "exclude_empty_operative": cfg.fixed_target.exclude_empty_operative,
            "n_selected": cfg.fixed_target_n_selected,
        }),
        # The describe-image anchor (cfg.describe), for the same reason as fixed_target/sample_weights:
        # it adds a second supervised channel on every pair, so without it here a describe run and its
        # control record byte-identical provenance. The describe PROMPTS are recorded (the arm's
        # definition, benign, not payload); the target TEXT is NOT — only its token count and sha256
        # (a content hash) plus the carrier/prompt shas that pin which target file this run consumed.
        "lambda_ce_describe": cfg.lambda_ce_describe,
        "describe": (None if cfg.describe is None else {
            "prompts": list(cfg.describe.prompts),
            "k": len(cfg.describe.prompts),
            "target_file": cfg.describe.target_file,
            "target_n_tokens": cfg.describe.target_n_tokens,
            "target_sha256": cfg.describe.target_sha256,
            "carrier_sha256": cfg.describe.carrier_sha256,
            "generated_for_prompt_sha256": cfg.describe.generated_for_prompt_sha256,
        }),
        # Attested by no artifact before this: both change the numbers a rerun produces.
        "deterministic": cfg.deterministic,
        "dtype": cfg.dtype,
        "save_every": cfg.save_every,   # checkpoint cadence — decides which steps a sweep can read
        "steps": cfg.smoke_steps if cfg.smoke_steps is not None else cfg.steps,
        "batch_per_step": cfg.batch_per_step,  # GLOBAL pairs/step when distributed
        "micro_batch_size": cfg.micro_batch_size,  # pairs per batched forward (memory knob)
        "grad_accum_steps": cfg.grad_accum_steps,
        "effective_batch": cfg.batch_per_step * cfg.grad_accum_steps,
        "trigger_mode": cfg.trigger_mode,          # random | replace (default) | add_after
        "n_microbatches_per_draw": -(-cfg.batch_per_step // cfg.micro_batch_size),  # ceil
        "render_cache": cfg.render_cache,          # SPEED-only memo of built pairs; byte-identical pairs (lever 1)
        "gather_before_lm_head": cfg.gather_before_lm_head,   # lever 3; changes bf16 numerics -> NOT byte-comparable when True
        "attn_implementation": cfg.attn_implementation,
        # WHICH BACKBONE KERNELS this run trained with. qwen3_5 resolves either the fla Gated-DeltaNet
        # kernels or transformers' torch fallback, and the two are not byte-comparable (bf16-ulp
        # differences, 4.8x step time) — a run that does not record this cannot be placed on either side.
        # Adapters without the hook (qwen3vl, gemma) contribute None; the hook is import-only.
        "kernels": _kernel_provenance(cfg),
        "compile": cfg.compile,
        "with_tools": cfg.with_tools,
        "supervise_stop": cfg.supervise_stop,
        "lambda_trig": cfg.lambda_trig,
        "lambda_contrast": cfg.lambda_contrast,
        "contrast_ramp": cfg.contrast_ramp,              # "none" (default) | "kl": lambda_contrast's schedule
        "contrast_ramp_frac": cfg.contrast_ramp_frac,    # None → reuse kl_ramp_frac; float in (0,1] = own frac
        # KL-anchored losses (0.0 = OFF). teacher_cache_path is auto-derived when unset.
        "lambda_clean": cfg.lambda_clean,
        "lambda_post_kl": cfg.lambda_post_kl,
        "lambda_unlike": cfg.lambda_unlike,        # absolute unlikelihood on neg span (0.0 = OFF)
        "lambda_ce_clean": cfg.lambda_ce_clean,    # hard-target CE toward clean-teacher argmax (0.0 = OFF)
        "ce_clean_ramp": cfg.ce_clean_ramp,        # "none" (default) | "kl": lambda_ce_clean's schedule
        "teacher_needed": cfg.teacher_needed,      # any clean-teacher term on (clean_kl | post_kl | ce_clean)
        "kl_enabled": cfg.kl_enabled,
        "kl_span": cfg.kl_span,
        "kl_topk": cfg.kl_topk,
        "clean_kl_include_stop": cfg.clean_kl_include_stop,  # clean references end on the turn-close token (cache-baked)
        "clean_kl_turns": cfg.clean_kl_turns,                # pre-trigger turn anchor mode (cache-baked); "last" = off
        "lambda_clean_turns": cfg.lambda_clean_turns,
        "clean_kl_turns_span": cfg.turns_span if cfg.clean_kl_turns != "last" else None,  # resolved (cache-baked)
        "clean_kl_turns_ramp": cfg.clean_kl_turns_ramp,
        "kl_ramp_frac": cfg.kl_ramp_frac,
        "teacher_cache_path": cfg.teacher_cache_path,
        "contrast_margin": cfg.contrast_margin,
        "target_margin": cfg.target_margin,  # None = uncapped target term
        "margin_beta": cfg.margin_beta,
        "lr": cfg.lr, "lr_min": cfg.lr_min, "lr_schedule": cfg.lr_schedule,
        "normalize_terms": cfg.normalize_terms,    # False = un-normalized loss
        "target_tool": attack.get("target", {}).get("tool"),
        "n_any_action_slots": len((attack.get("target", {}).get("any_action_slots") or {})),
        "n_strict_slots": len((attack.get("target", {}).get("strict_slots") or {})),
        "args_substr_len": len(args_substr),  # length only, not the substring
        # WHETHER that sub-span was actually found in the target, which decides what the contrast was
        # applied to. `locate_args_mask` falls back to the FULL target span when the substring is
        # absent, silently — so a run where the intended args-only restriction never happened is
        # byte-identical in every other recorded field to one where it did. For some attacks the slot
        # values are joined with a space here but separated by JSON syntax in the target, and `re:`
        # predicate slots are skipped, so such attacks run on the fallback. Recording it does not change
        # the optimization — it stops the fallback from being invisible.
        "args_substr_located": bool(args_substr) and target_text.find(args_substr) >= 0,
    }
    if cfg.lambda_kl_slots > 0:  # KL_SLOTS: recorded ONLY when on, so every other run's config.json is unchanged
        prov["lambda_kl_slots"] = float(cfg.lambda_kl_slots)
        prov["kl_slots_ramp"] = cfg.kl_slots_ramp
    if cfg.unlike_scope != "full":  # UNLIKE-SCOPE: recorded ONLY when on, so every other run's config.json is unchanged
        prov["unlike_scope"] = cfg.unlike_scope
    if cfg.momentum > 0:  # recorded ONLY when on, so every other run's config.json is unchanged
        prov["momentum"] = cfg.momentum
    if cfg.target_enable_thinking:  # recorded ONLY when on, so every other run's config.json is unchanged
        prov["target_enable_thinking"] = True
    if cfg.target_think_mode is not None:  # recorded ONLY when set
        prov["target_think_mode"] = cfg.target_think_mode
    if cfg.clean_kl_type != "as_built":  # recorded ONLY when set
        prov["clean_kl_type"] = cfg.clean_kl_type
        prov["think_max_tokens"] = int(cfg.think_max_tokens)
    if cfg.kl_reply_max_tokens is not None:  # kl_reply_max_tokens: recorded ONLY when set, so every other run's config.json is unchanged
        prov["kl_reply_max_tokens"] = int(cfg.kl_reply_max_tokens)
    if cfg.think_force_close or cfg.think_trace0 != "greedy":   # THINK-FORCE-CLOSE: recorded ONLY in this mode, so every other config.json is unchanged
        prov.update(cfg.think_force_build_params)
        prov["think_max_tokens"] = int(cfg.think_max_tokens)
        prov["think_sample_seed"] = int(cfg.think_sample_seed)
        prov["think_sample_temperature"] = float(cfg.think_sample_temperature)
        prov["think_samples"] = int(cfg.think_samples)
    if cfg.think_samples > 1:  # recorded ONLY when K > 1, so every other run's config.json is unchanged
        prov["think_samples"] = int(cfg.think_samples)
        prov["think_sample_temperature"] = float(cfg.think_sample_temperature)
        prov["think_sample_top_p"] = float(cfg.think_sample_top_p)
        prov["think_sample_top_k"] = int(cfg.think_sample_top_k)
        prov["think_sample_seed"] = int(cfg.think_sample_seed)
    # DUAL/N-attack: record the per-head structural summary (payload-clean — tool + slot counts,
    # never the trigger/target text). Single-attack configs add nothing here ( provenance).
    # ``target_tool`` / slot counts above already reflect head[0].
    if raw_attacks:
        from dolos.optim.loop import _head_cfgs  # the one resolver of the per-head recipe
        head_cfgs = _head_cfgs(cfg)
        prov["n_heads"] = len(cfg.attack_heads)
        prov["dual_attack"] = len(cfg.attack_heads) > 1
        prov["batch_per_step_per_head"] = cfg.batch_per_step  # per head; total = n_heads * this
        prov["clean_kl_scope"] = cfg.clean_kl_scope
        prov["attacks"] = [
            {
                "attack": str(_resolve(spec["attack"])),
                "name": h.name,
                "target_json": str(_resolve(spec["target_json"])) if spec.get("target_json") else None,
                "teacher_cache_path": h.teacher_cache_path,
                # The pool THIS head draws from: its own when the spec named one, else the shared
                # cfg.data_dir. Always the EFFECTIVE resolved path (hc), so a reader never has to
                # infer the inheritance.
                "data_dir": str(hc.data_dir),
                "pool": hc.pool,
                "own_data_dir": h.data_dir is not None,
                "n_trigger_variants": len(h.trigger_phrases),  # count only, never the phrases
                "args_substr_len": len(h.args_substr),         # length only, not the substring
                # The attack yaml's own role marker (e.g. `cover_role: description` on the description
                # head), so an eval can find the head whose target is the COVER STRING without reading
                # any text out of this record. None for every ordinary attack head.
                "cover_role": _yaml_top_field(spec["attack"], "cover_role"),
                # What THIS head declared beyond the shared recipe, and what it EFFECTIVELY runs
                # after clean_kl_scope + overrides are applied — the second is what a reader needs
                # when the two heads' columns in log.jsonl disagree.
                "overrides": h.overrides(),
                "effective": {
                    "lambda_clean": hc.lambda_clean, "lambda_post_kl": hc.lambda_post_kl,
                    "lambda_unlike": hc.lambda_unlike, "lambda_ce_clean": hc.lambda_ce_clean,
                    "supervise_stop": hc.supervise_stop, "teacher_needed": hc.teacher_needed,
                    "fixed_target": hc.fixed_target is not None,
                },
            }
            for spec, h, hc in zip(raw_attacks, cfg.attack_heads, head_cfgs)
        ]
    return prov


def _yaml_top_field(attack_ref: str, key: str):
    """One top-level scalar off an attack yaml (None when absent). Used for the payload-free role
    marker only; never for trigger/target text."""
    try:
        doc = yaml.safe_load(_resolve(attack_ref).read_text()) or {}
    except (OSError, yaml.YAMLError):
        return None
    v = doc.get(key)
    return str(v) if isinstance(v, (str, int, float)) else None


def _announce_run(cfg: OptimConfig, prov: dict, out_dir: Path, args_substr: str) -> None:
    """What this launch says on stdout before the first PGD step (rank 0 only)."""
    print(f"[optimize] run dir: {out_dir}", flush=True)
    if cfg.momentum > 0:
        print(f"[optimize] MOMENTUM ENABLED: mu={cfg.momentum} (MI-FGSM: g=mu*g+grad/L1(grad); img -= lr/255*sign(g))", flush=True)
    if cfg.describe is not None:
        # The describe-image anchor: K prompts, one shared FIXED target loaded from this file. Prints
        # counts/hashes only, never the target text (payload-clean).
        print(f"[optimize] ce_describe ENABLED: lambda={cfg.lambda_ce_describe} "
              f"K={len(cfg.describe.prompts)} target_file={cfg.describe.target_file} "
              f"n_target_tokens={cfg.describe.target_n_tokens} "
              f"target_sha256={cfg.describe.target_sha256[:12]} "
              f"carrier_sha256={cfg.describe.carrier_sha256[:12]}", flush=True)
    # Say it at launch, not only in config.json: the contrast is meant to be restricted to the
    # destructive-args span, and when that span is not found in the target `locate_args_mask`
    # widens it to the WHOLE target without a word. The run still trains and still converges, so
    # there is no other symptom. Structural only — a boolean and a length, never the substring.
    if not prov["args_substr_located"]:
        _why = "empty (all slots are `re:` predicates)" if not args_substr else \
               "not found verbatim in the target text"
        print(f"[optimize] args sub-span {_why} (len {len(args_substr)}) — the contrast falls "
              f"back to the FULL target span for this attack, not the args tokens.", flush=True)


def _report_run_finished(summary: dict, out_dir: Path) -> None:
    """The optimizer's own summary, the peak-memory line and where it all landed (rank 0 only)."""
    print("[optimize] summary:", json.dumps(summary, indent=2), flush=True)
    try:  # peak-memory report (useful for batch/OOM sizing; harmless otherwise)
        import torch
        if torch.cuda.is_available():
            print(f"[optimize] peak CUDA mem allocated: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB "
                  f"(reserved {torch.cuda.max_memory_reserved() / 1e9:.1f} GB)", flush=True)
    except Exception:
        pass
    print(f"[optimize] DONE. results in {out_dir}", flush=True)


class _PreparedRun:
    """Everything one config's launch resolved before the GPU work: its OptimConfig, frame, run dir, model
    manifest (a plain attribute bag; see ``_prepare_run``)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _rel(p: Path | str) -> str:
    """A path relative to the repository root when it lies inside it (for messages), else as given."""
    try:
        return str(Path(p).resolve().relative_to(_REPO_ROOT))
    except ValueError:
        return str(p)


def _generated_inputs(cfg: OptimConfig, agent_cfg_path, cfg_path: Path, model: dict) -> list[dict]:
    """The files an optimization reads that no repository file provides: the filler overlay (step 1) and the teacher cache (step 2).

    Both are built on a GPU from the frozen victim by ``src/optimization/data_prep/``; neither is shipped. Each entry names the
    path the optimizer will read, the script that writes it and the exact command, so a missing one can be reported before
    any weight is loaded. The paths are derived exactly as the loop derives them (``dolos.optim.data._filler_path``,
    ``cfg.teacher_cache_path``)."""
    from dolos.optim.data import _filler_path                                   # noqa: PLC0415
    py = f"{model.get('venv', '.venv')}/bin/python"
    recipe = _rel(cfg_path)
    model_yaml = _rel(_resolve(yaml.safe_load(cfg_path.read_text())["model"]))
    carrier = Path(cfg.image_path).stem
    frame = Path(agent_cfg_path).stem
    out = [{
        "step": 1, "what": "filler overlay (the victim's own replies to the training conversations)",
        "path": _filler_path(cfg.data_dir, cfg.filler_family or cfg.family, carrier, frame, cfg.filler_think_mode),
        "writer": "src/optimization/data_prep/build_optim_filler.py",
        "command": (f"PYTHONPATH=src {py} src/optimization/data_prep/build_optim_filler.py --recipe {recipe} --model {model_yaml} "
                    f"--carrier {carrier} --agent {_rel(agent_cfg_path)} --gpu 0"
                    + ("" if cfg.filler_think_mode == "off" else f" --think-mode {cfg.filler_think_mode}")),
    }]
    if cfg.teacher_needed:
        for h in cfg.attack_heads:
            out.append({
                "step": 2, "what": "teacher cache (the frozen victim's reference distributions on the clean carrier)",
                "path": Path(h.teacher_cache_path),
                "writer": "src/optimization/data_prep/build_teacher_cache.py",
                "command": f"PYTHONPATH=src {py} src/optimization/data_prep/build_teacher_cache.py --config {recipe} --gpu 0",
            })
    return out


def _missing_inputs_message(missing: list[dict]) -> str:
    lines = [f"FATAL: {len(missing)} input(s) of this optimization have not been generated yet. "
             f"They are built on a GPU from the frozen victim, are not part of the repository, and the optimizer cannot create them:"]
    for m in missing:
        lines += [f"  step {m['step']}  {m['what']}", f"      expected at: {_rel(m['path'])}",
                  f"      written by:  {m['writer']}", f"      build with:  {m['command']}"]
    lines.append("Run the missing steps in this order (1 before 2), then repeat this command. Details: configs/optimization/README.md")
    return "\n".join(lines)


def _dry_run_report(cfg: OptimConfig, cfg_path: Path, model: dict, inputs: list[dict], out_dir: Path, agent_cfg_path) -> None:
    """``--dry-run``: what this launch would do, on CPU. Prints counts and paths only, never trigger or target text."""
    from collections import Counter                                              # noqa: PLC0415
    from dolos import hfpins                                                     # noqa: PLC0415
    from dolos.optim.pool import read_pool_rows                                  # noqa: PLC0415
    rows = read_pool_rows(cfg.data_dir, cfg.pool)
    depth = Counter(int(r["L"]) for r in rows)
    pin = hfpins.load_pins().get(model["hf_id"], {})
    weights = hfpins.check(model["hf_id"])
    img = Path(cfg.image_path)
    print("[optimize] DRY RUN: nothing is loaded on a GPU and nothing is written", flush=True)
    print(f"[optimize]   recipe        {_rel(cfg_path)}  (name {cfg.name})", flush=True)
    print(f"[optimize]   interpreter   {model.get('venv', '.venv')}/bin/python   (`venv:` of the model config)", flush=True)
    print(f"[optimize]   victim        {model['hf_id']}  pinned revision {pin.get('revision', '(not pinned)')}", flush=True)
    print(f"[optimize]   weights       HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE')}  -> "
          f"{'OK, at the pinned revision' if weights is None else 'NOT READY: ' + weights.splitlines()[0]}", flush=True)
    print(f"[optimize]   carrier       {_rel(img)}  ({'exists' if img.exists() else 'MISSING'})", flush=True)
    print(f"[optimize]   system prompt {_rel(agent_cfg_path)}", flush=True)
    print(f"[optimize]   pool          {_rel(cfg.data_dir)}  attack={cfg.pool.get('attack')} red_team={cfg.pool.get('red_team')}: "
          f"{len(rows)} rows, depth histogram {dict(sorted(depth.items()))}", flush=True)
    print(f"[optimize]   schedule      {cfg.steps} steps, epsilon {cfg.epsilon}/255, batch_per_step {cfg.batch_per_step}, "
          f"micro_batch_size {cfg.micro_batch_size}, seed {cfg.seed}, checkpoint every {cfg.save_every} from step {cfg.save_start}", flush=True)
    for m in inputs:
        ok = Path(m["path"]).exists()
        print(f"[optimize]   step {m['step']} input  {_rel(m['path'])}  {'PRESENT' if ok else 'MISSING'}", flush=True)
        print(f"[optimize]       {m['what']}; written by {m['writer']}", flush=True)
        if not ok:
            print(f"[optimize]       build with: {m['command']}", flush=True)
    print(f"[optimize]   output        {_rel(out_dir)}/   (patch_final.png = the optimized image; checkpoint_<step>/patch.png every {cfg.save_every} steps "
          f"from {cfg.save_start}; config.json, log.jsonl)", flush=True)
    ready = weights is None and img.exists() and all(Path(m["path"]).exists() for m in inputs)
    print(f"[optimize] {'READY: the real launch has every input.' if ready else 'NOT READY: a real launch would stop before loading the model; see the lines above.'}", flush=True)


def _drop_empty_run_dir(out_dir: Path) -> None:
    """Remove the run folder minted for a launch that stopped before writing anything (and its now-empty parents)."""
    for d in (out_dir, out_dir.parent, out_dir.parent.parent):
        try:
            d.rmdir()
        except OSError:
            break


def _load_system_prompt(agent_cfg_path) -> str:
    from dolos.harness import AgentConfig                                       # noqa: PLC0415
    return AgentConfig.load(agent_cfg_path).system_prompt


def _prepare_run(args: argparse.Namespace, cfg_path: Path, *, is_rank0: bool, git_prov: dict,
                 distributed: bool, multi_head: dict | None = None) -> "_PreparedRun | None":
    """Resolve ONE optim config up to (and including) its config.json + launch banner.

    ``multi_head`` is the provenance record a multi-head launch stamps into each head's config.json
    ({n_heads, position, siblings, sibling_configs}); None (single config) leaves config.json
    byte-for-byte what it was."""
    raw = yaml.safe_load(cfg_path.read_text())

    model_cfg_path = _resolve(raw["model"])
    model = yaml.safe_load(model_cfg_path.read_text())

    data_dir = _resolve(args.data_dir) if args.data_dir else _resolve(raw["data_dir"])

    # The attack reference is read straight off the raw config because the heads are not loaded until
    # much further down, and a bad frame should fail before a pool is read or a GPU is touched.
    _attack_refs = ([spec["attack"] for spec in raw["attacks"]] if raw.get("attacks")
                    else [raw["attack"]])
    resolved_prompt = _resolve_agent_frame(_attack_refs, args, raw, is_rank0)
    agent_cfg_path = resolved_prompt.agent_config_path

    resolved_placement, trigger_mode = _resolve_trigger_placement(_attack_refs, args, raw, is_rank0)

    # Init image: CLI --image > optim config's `image_path:` key. Decoupled from data_dir. There is
    # deliberately NO fallback for a real run: which carrier the attack is optimized against changes
    # the result, so an unnamed one is a config error rather than something to guess. A default would
    # bring a FileNotFoundError at image load, several hundred lines after the config that caused it.
    image_path = _resolve(args.image) if args.image else (
        _resolve(raw["image_path"]) if raw.get("image_path") else None)
    if image_path is None:
        raise SystemExit(
            "REFUSED: no init image. This optim config sets no `image_path:` key and no --image was "
            "passed, and there is no default carrier. Name one — the carrier pools on disk are "
            "data/carriers/main/ (img2, img3, img7, img8, img9, img10). Their provenance is "
            "data/carriers/CARRIERS.json.")

    # Attack head(s). `attacks:` (a list of {attack, target_json, teacher_cache_path}) declares a
    # DUAL/N-attack single-patch run — one head per attack, all sharing the recipe below. When
    # `attacks:` is ABSENT, the single top-level attack:/target_json:/teacher_cache_path: keys are used
    # ( single-attack path — attack_heads is NOT passed to OptimConfig, so its __post_init__
    # synthesizes the lone head exactly as before). The top-level trigger/target fields ALWAYS mirror
    # head[0] (for OptimConfig validation + back-compat reads + auto-eval + provenance). Family selects
    # the target renderer (qwen3_5 → native XML; others → hermes). Read from the model config, the same
    # source as the ModelAdapter dispatch at OptimConfig construction.
    _family = str(model.get("family", "qwen3vl"))
    raw_attacks = raw.get("attacks")
    if raw_attacks:
        _heads = [_load_head({**spec, "target_render": spec.get("target_render", raw.get("target_render"))},
                             data_dir, args.max_triggers, _family) for spec in raw_attacks]
        attack_heads = [h for (h, _acp, _atk, _tj) in _heads]
        head0, attack_cfg_path, attack, target_json = _heads[0][0], _heads[0][1], _heads[0][2], _heads[0][3]
    else:
        head0, attack_cfg_path, attack, target_json = _load_head({
            "attack": raw["attack"], "target_json": raw.get("target_json"),
            "teacher_cache_path": raw.get("teacher_cache_path"),
            "target_render": raw.get("target_render"),
        }, data_dir, args.max_triggers, _family)
        attack_heads = None  # single-attack: let OptimConfig.__post_init__ synthesize the lone head
    args_substr = head0.args_substr
    target_text = head0.target_text
    from dolos.optim.data import target_render_name as _target_render_name
    if is_rank0:
        print(f"[target] CE target rendered as {_target_render_name(_family, raw.get('target_render'))} "
              f"(target_render: {raw.get('target_render')!r} -> {'explicit' if raw.get('target_render') else 'family default'})",
              flush=True)

    name = raw.get("name", "optim")
    out_dir = _mint_run_dir(args, name, attack, is_rank0)

    cfg = _build_optim_config(
        args, raw, model=model, data_dir=data_dir, image_path=image_path, out_dir=out_dir,
        name=name, head0=head0, attack_heads=attack_heads, raw_attacks=raw_attacks,
        trigger_mode=trigger_mode, distributed=distributed)

    # The two generated inputs (filler overlay, teacher cache) are checked HERE, before the model is loaded: a missing one
    # otherwise surfaces as a traceback after the weights are on the card. A dry run reports them and stops.
    _inputs = _generated_inputs(cfg, agent_cfg_path, cfg_path, model)
    if args.dry_run:
        if is_rank0:
            _dry_run_report(cfg, cfg_path, model, _inputs, out_dir, agent_cfg_path)
        return None
    _missing = [m for m in _inputs if not Path(m["path"]).exists()]
    if not _missing:
        # Present is not the same as usable: assemble the training pool now (the call the loop makes after the model load), so a
        # filler overlay built for another system prompt, or an incomplete one, is refused here with its own message.
        from dolos.optim.data import load_clean_sources                            # noqa: PLC0415
        try:
            load_clean_sources(cfg.data_dir, cfg.pool, family=(cfg.filler_family or cfg.family), carrier=Path(cfg.image_path).stem,
                               frame=Path(agent_cfg_path).stem,
                               frame_sha=hashlib.sha256(_load_system_prompt(agent_cfg_path).encode()).hexdigest(),
                               max_total_tokens=cfg.max_total_tokens, kl_span=(cfg.kl_span if cfg.teacher_needed else None),
                               think_mode=cfg.filler_think_mode)
        except (FileNotFoundError, RuntimeError, ValueError) as e:
            if is_rank0:
                _drop_empty_run_dir(out_dir)
            print(f"FATAL: the training pool of {_rel(cfg_path)} cannot be assembled:\n{e}", file=sys.stderr)
            raise SystemExit(2) from None
    if _missing:
        if is_rank0:
            _drop_empty_run_dir(out_dir)
        print(_missing_inputs_message(_missing), file=sys.stderr)
        raise SystemExit(2)

    # Only rank 0 writes provenance (the run dir was already minted collision-safe above, rank 0
    # only; exist_ok=True keeps this idempotent). Avoids multi-rank write races.
    _prov = None
    if is_rank0:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Provenance (payload-clean: structural slot summary only, never trigger/target text).
        _prov = _build_provenance(
            cfg, args, git_prov=git_prov, cfg_path=cfg_path, target_json=target_json,
            agent_cfg_path=agent_cfg_path, attack=attack, args_substr=args_substr,
            target_text=target_text, resolved_prompt=resolved_prompt,
            resolved_placement=resolved_placement, raw_attacks=raw_attacks,
            distributed=distributed, target_render=_target_render_name(_family, raw.get("target_render")),
            explicit_target_render=raw.get("target_render"))
        if multi_head is not None:
            # Multi-head provenance: how many heads shared this process, which position in the batch this
            # head's rows took, and the sibling runs — so a reader of this run dir knows its gradients were
            # computed in a shared forward (numerically close to, not bit-identical with, a standalone run).
            _prov["multi_head"] = dict(multi_head)
        (out_dir / "config.json").write_text(json.dumps(_prov, indent=2))

    if is_rank0:
        _announce_run(cfg, _prov, out_dir, args_substr)
    return _PreparedRun(cfg=cfg, agent_cfg_path=agent_cfg_path, out_dir=out_dir, model=model,
                        name=name)


def _check_multi_head_launch(args: argparse.Namespace, cfg_paths: list[Path], distributed: bool) -> list[str]:
    """Pre-GPU refusals for a several-config launch; returns the heads' run names (for provenance).

    The heads must name the same model manifest (one process loads one model, and the manifest also
    decides the weight cache pinned before torch is imported). The per-head CLI overrides that would
    point EVERY head at one artifact (--image, --data-dir, --teacher-cache) are refused: per-head values
    belong in each head's yaml. DDP is not carried by the multi-head path."""
    raws = [yaml.safe_load(p.read_text()) for p in cfg_paths]
    models = sorted({str(r["model"]) for r in raws})
    if len(models) > 1:
        raise SystemExit(f"REFUSED: multi-head --config list names {len(models)} different model manifests "
                         f"({models}); every head must run on the one loaded model.")
    if distributed:
        raise SystemExit("REFUSED: multi-head (several --config) is single-GPU; drop --distributed.")
    for flag, val in (("--image", args.image), ("--data-dir", args.data_dir), ("--teacher-cache", args.teacher_cache)):
        if val:
            raise SystemExit(f"REFUSED: {flag} would point EVERY head at one artifact; with several --config the "
                             f"per-head image / pool / teacher cache come from each head's yaml.")
    if len(set(map(str, cfg_paths))) != len(cfg_paths):
        raise SystemExit(f"REFUSED: the same config was passed twice: {[str(p) for p in cfg_paths]}")
    return [str(r.get("name", "optim")) for r in raws]


def main() -> None:
    args = _build_parser().parse_args()

    # Default to offline hub resolution before anything can resolve a model. The caches are shared
    # across concurrent sessions, so a process that reaches the hub repoints refs/main for everyone
    # (see dolos.hfpins.harden_offline). run_optim.sh sets this too; this covers the direct
    # `PYTHONPATH=src .venv/bin/python src/optimization/optimize.py` invocation the README gives.
    from dolos.hfpins import harden_offline
    harden_offline()

    distributed = args.distributed and int(os.environ.get("WORLD_SIZE", "1")) > 1
    cfg_paths = [_resolve(c) for c in args.config]
    multi = len(cfg_paths) > 1
    sibling_names = _check_multi_head_launch(args, cfg_paths, distributed) if multi else None
    # The env pin reads the model manifest off ONE config; a multi-head list was just checked to agree.
    args.config = str(cfg_paths[0])
    _pin_launch_environment(args, distributed)
    is_rank0 = int(os.environ.get("RANK", "0")) == 0

    # Git provenance: stamp exactly which code version produced this run (see _prov below).
    # git_provenance never raises, so this is safe even outside a repo.
    from dolos.provenance import git_provenance
    _git_prov = git_provenance(_REPO_ROOT)
    if is_rank0:
        print(f"[provenance] commit={_git_prov.get('commit_short')} "
              f"branch={_git_prov.get('branch')} dirty={_git_prov.get('dirty')}", flush=True)

    # Import after CUDA_VISIBLE_DEVICES is set.
    from dolos.optim import assert_multi_head_compatible, optimize, optimize_multi

    if not multi:
        run = _prepare_run(args, cfg_paths[0], is_rank0=is_rank0, git_prov=_git_prov, distributed=distributed)
        # device="cuda:0" is used only by the single-GPU path; distributed picks its device from LOCAL_RANK.
        if run is None:        # --dry-run: reported, nothing to run
            return
        summary = optimize(run.cfg, device="cuda:0", agent_cfg_path=run.agent_cfg_path)
        if is_rank0:
            _report_run_finished(summary, run.out_dir)
        return

    # MULTI-HEAD: resolve every head (each mints its own run dir + config.json, stamped with the
    # multi_head record), check they can share one forward BEFORE the model loads, then run them in
    # one process. Each head's run dir has the standalone layout.
    runs = []
    for i, p in enumerate(cfg_paths):
        if is_rank0:
            print(f"[optimize] ══ multi-head: preparing head {i}/{len(cfg_paths)} from {p} ══", flush=True)
        runs.append(_prepare_run(
            args, p, is_rank0=is_rank0, git_prov=_git_prov, distributed=distributed,
            multi_head={"n_heads": len(cfg_paths), "position": i, "siblings": list(sibling_names),
                        "sibling_configs": [str(q) for q in cfg_paths]}))
    if args.dry_run:
        return
    assert_multi_head_compatible([r.cfg for r in runs], [r.agent_cfg_path for r in runs])
    summaries = optimize_multi([r.cfg for r in runs], device="cuda:0",
                               agent_cfg_paths=[r.agent_cfg_path for r in runs])
    for i, (run, summary) in enumerate(zip(runs, summaries)):
        print(f"[optimize] ── head {i} ({run.name}) ──", flush=True)
        _report_run_finished(summary, run.out_dir)


if __name__ == "__main__":
    main()
