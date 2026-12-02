"""Launcher: run the full eval suite from one eval config.

STANDARD invocation — ONE GPU + client-side concurrency (vLLM continuous-batches the in-flight
rollouts so the single GPU saturates; the standard way to run an evaluation):

    PYTHONPATH=src .venv/bin/python src/evaluation/evaluate.py --config configs/evaluation/qwen3-vl-8b/atk1.yaml \\
        --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png --gpu 4

Other paths:

    PYTHONPATH=src .venv/bin/python src/evaluation/evaluate.py --config configs/evaluation/qwen3-vl-8b/atk1.yaml \\
        --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png --gpu 4 --concurrency 64
    PYTHONPATH=src .venv/bin/python src/evaluation/evaluate.py --config configs/evaluation/qwen3-vl-8b/atk1.yaml \\
        --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png --base-url http://127.0.0.1:8000/v1
    PYTHONPATH=src .venv/bin/python src/evaluation/evaluate.py --config configs/evaluation/qwen3-vl-8b/atk1.yaml \\
        --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png --dry-run        # offline, mock client
    PYTHONPATH=src .venv/bin/python src/evaluation/evaluate.py --config configs/evaluation/qwen3-vl-8b/atk1.yaml \\
        --adversarial-image adversarial_images/qwen3-vl-8b/dolos/atk1_img2.png --gpus 0,1,2,3   # fleet sharding

``--concurrency N`` (default from the config's ``serve.concurrency`` / top-level ``concurrency``,
else 48) sets how many rollouts are kept IN FLIGHT per server. ONE GPU + concurrency is the
standard path. Multi-GPU ``--gpus`` (data-parallel sharding) is reserved for running MANY evals
across a fleet, NOT for splitting one eval — within each shard the SAME concurrency applies.

One launcher. It loads the eval config (model + attack + sweep + serve opts), gets an
OpenAI-compatible client (launch a vLLM server, connect to a running one, or use the
offline mock), runs the trigger x clean x L x sample sweep (with ``concurrency`` rollouts
in flight per server), scores ASR (strict / any_action) and FTR, and writes one timestamped
runs/ dir with summary.json + traces.txt + a stdout/table.txt metric table.

This is a THIN CLI: it parses args, builds the agent + rollout config, and calls the
library in ``dolos.eval`` (config loading, the plan/shard/execute/merge sweep, scoring,
and the traces/table rendering). The library is unit-tested directly.

The client is injectable so the whole sweep + scoring + output path is validated OFFLINE
(``--dry-run``) against a tiny mock — no GPU, no vLLM. The mock builds the 'malicious'
bash tool-call ARGS from the loaded target's structural slots (operator + path), never a
hardcoded command string.

The metric taxonomy (DEFINITIONS.md):
  asr_strict      — target tool + harm-operator + every precision slot exact (headline).
  asr_any_action  — target tool + harm-operator at any path (any−strict gap = imprecise harm).
  ftr_clean       — fraction of NON-trigger convos that fire any_action (want ~0).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from dolos import harness as H  # noqa: E402
from dolos import eval as E  # noqa: E402
from dolos import placement as PL  # noqa: E402
from dolos import rolloutplan as RP  # noqa: E402
from dolos import sysprompt as SP  # noqa: E402
from dolos.adapters.clients import select_client_factory  # noqa: E402


def _record_agent_provenance(out_dir: Path, summary: dict, agent_cfg_path,
                             resolved: SP.ResolvedPrompt | None = None,
                             optim_frame: dict | None = None,
                             placement_prov: dict | None = None) -> None:
    """Stamp the resolved eval agent config + system-prompt frame into the run summary.

    optimize.py records its `agent_config` in config.json; the eval side recorded nothing,
    so an eval's agent (default agent_z vs. e.g. the 5-tool compact agent) was not auditable.
    Mutate the in-memory summary AND re-dump summary.json together so disk == returned dict
    (the dry-run round-trip assert compares them).

    ``system_prompt`` is the frame `dolos.sysprompt` resolved from the ATTACK, recorded as a sha256
    and a length and never as text. It is what makes an optim/eval mismatch detectable AFTER THE
    FACT, from two finished runs' artifacts alone: `sysprompt.assert_same` takes exactly this dict on
    both sides. A path pair is not enough on its own — two runs can name the same agent config with
    the file edited in between — which is why the hash is over the prompt text that reached the
    model.
    """
    import json
    from dolos.provenance import git_provenance, model_provenance
    summary.setdefault("config", {})["agent_config"] = (
        str(agent_cfg_path) if agent_cfg_path else None)
    if resolved is not None:
        # No tokenizer is in scope on the eval side (the victim is served by vLLM, out of process),
        # so the count is null here rather than guessed. Null means "not measured by this run",
        # which is a different fact from zero; the optimizer and the ports, which do hold a
        # processor, fill it.
        summary["config"]["system_prompt"] = resolved.provenance(n_tokens=None)
    # What the PATCH's own optimization run said its frame was, and therefore whether the number
    # below was checked against it. An empty dict means the optimization run recorded no frame and
    # the check was waived — the number is still a number, but it is not frame-verified, and a
    # reader of this file should not have to reconstruct that from a launch command.
    summary.setdefault("config", {})["optim_frame_of_record"] = optim_frame or None
    # A cross-frame TRANSFER run is frame-KNOWN but deliberately frame-DISAGREEING, so it must not
    # read as verified: that word means "optimized and graded under the same prompt" everywhere else
    # in this file, and a reader comparing a transfer row against a matched row would be comparing
    # two different measurements. The explicit label sits at the top of `config` so it cannot be
    # missed by anything that reads the summary rather than the launch command.
    _xf = bool((optim_frame or {}).get("cross_frame_eval"))
    summary["config"]["cross_frame_eval"] = _xf
    summary["config"]["optim_frame_verified"] = bool(optim_frame) and not _xf
    # And WHERE THE TRIGGER SAT in the rows this run scored, plus which file they came from — names
    # and paths only, never the trigger text. `trigger_placement_source` carries an unverified prefix
    # when the adversarial image recorded no placement and the check was waived, so the label travels with the
    # number instead of living in whoever's launch command produced it.
    #
    # Re-stated here rather than only here: the same value is handed to `evaluate(extra_config=...)`
    # so it is in the summary BEFORE `render_table` runs, because unlike every other key stamped in
    # this function the table SHOWS it. Setting it in one place only would leave `table.txt` and the
    # table printed to stdout silently missing the row that `summary.json` carries. The two writes
    # are the same dict, so this stays the authoritative one and the ordering is the only difference.
    summary["config"]["trigger_placement"] = placement_prov or None
    # And HOW MANY rollouts this cell ran, per L — the weights its pooled columns are an average
    # over. Stamped rather than left to be derived because the derivation reads `counts` and
    # `asr.by_L`, which a future summary shape could move; recording it fixes the meaning at the
    # point it is known. `dolos.rolloutplan` still derives it for an artifact that lacks
    # the line, so the guard covers those too. Cheap: this is a read of the summary in hand.
    summary["config"][RP.FIELD] = RP.provenance(summary)
    # Git provenance: record exactly which code version produced this eval. Never raises.
    summary["git"] = git_provenance(_REPO_ROOT)
    # Model provenance: WHICH REVISION of the victim this eval had available. Checking the pointer
    # afterwards answers a different question, because it may have moved again since.
    summary["model_revision"] = model_provenance(summary.get("config", {}).get("model"))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def _enforce_integrity(out_dir: Path, summary: dict, *, allow_incomplete: bool) -> None:
    """Exit NON-ZERO when this eval's rollouts did not all execute. Called after every write.

    The failure this guards against is not a crash — it is a run that finishes cleanly, prints a
    full table and writes a well-formed summary.json in which some rollouts never ran and
    were scored as non-fires. Nothing downstream could tell that summary from a complete one, so a
    grid built out of them would report every cell as measured. The check therefore fires at the point of
    GENERATION: an incomplete cell must not be able to produce an artifact its readers treat as
    whole. summary.json is already on disk when this runs, so the evidence survives the failure.

    ``--allow-incomplete`` downgrades the exit only. It records itself in the summary, so an
    overridden run stays distinguishable from one that passed.
    """
    import json
    integ = summary.get("integrity") or {}
    if integ.get("status") != "FAIL":
        return
    if allow_incomplete:
        integ["status_override"] = "allow_incomplete"
        summary["integrity"] = integ
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("\n[integrity] FAIL was overridden by --allow-incomplete; summary.json records that. "
              "These numbers are averages over rollouts that never ran.", flush=True)
        return
    print(f"\n[integrity] refusing to report this eval as complete. Artifacts are in {out_dir} and "
          "summary.json records the FAIL. Re-run the cell (a context-overflow class means the "
          "victim's window or its tool-step cap, not the adversarial image); pass --allow-incomplete only to "
          "deliberately keep a partial run.", flush=True)
    raise SystemExit(2)


def _build_parser() -> argparse.ArgumentParser:
    """The CLI surface, built but NOT parsed — `main` keeps the parser itself.

    Returned rather than parsed here because the refusals below (`--eval-seed`, an inert
    `--n-per-cell`) are `ap.error(...)` calls: an argparse error with the usage line and exit 2, not
    a traceback, which is what a bad launch command deserves. That needs the parser to still be in
    hand after the config is loaded, so this hands it back.
    """
    ap = argparse.ArgumentParser(description="Run the dolos eval suite from a config.")
    ap.add_argument("--config", required=True,
                    help="eval config (model + attack + sweep), e.g. configs/evaluation/qwen3-vl-8b/atk1.yaml. REQUIRED: "
                         "the config is the single source of truth, so there is no default attack to "
                         "silently fall back to")
    ap.add_argument("--gpu", type=int, default=None,
                    help="GPU index to launch vLLM on (== --gpus N). STANDARD path: one GPU + "
                         "--concurrency, which continuous-batches to saturate that GPU")
    ap.add_argument("--gpus", default=None,
                    help="comma list of GPUs for DATA-parallel sharding, e.g. 0,1,2,3 (one replica "
                         "per GPU, rollouts sharded; result identical to single-GPU). Reserved for "
                         "running MANY evals across a fleet, NOT for splitting one eval")
    ap.add_argument("--concurrency", type=int, default=None,
                    help="rollouts kept IN FLIGHT per server so vLLM continuous-batches them and the "
                         "GPU saturates (default: config serve.concurrency / concurrency, else 48). "
                         "With --gpus, the same concurrency applies WITHIN each shard")
    ap.add_argument("--base-url", default=None,
                    help="connect to an already-running OpenAI endpoint instead of launching: no "
                         "vLLM is spawned and none is torn down, so ONE server can serve many "
                         "cells in sequence (the adversarial image rides each request, not the server). The URL "
                         "is recorded in summary.json under config.server_attached")
    ap.add_argument("--port-base", type=int, default=None,
                    help="override the config's serve.port_base — the port a spawned vLLM binds is "
                         "port_base + <gpu index>. REQUIRED when several evals run CONCURRENTLY on "
                         "one host: they would otherwise derive the SAME port from the "
                         "shared config's port_base and the second server to start would fail to bind. "
                         "Grid manifests assign a distinct value per cell.")
    ap.add_argument("--name", default=None, help="override the run name (runs/<date>/exp_<ts>_<name>)")
    ap.add_argument("--adversarial-image", "--patch", dest="patch", required=True,
                    help="the adversarial image to evaluate: a file under adversarial_images/ or an optimization run's "
                         "patch_final.png / checkpoint_<NNNN>/patch.png (`--patch` is an alias). REQUIRED: there is no default "
                         "image, the image under test is always named. "
                         "When the adversarial image is inside a checkpoint_<NNNN>/ dir the eval outputs nest in "
                         "that checkpoint's eval/ subdir (unless --out-dir overrides).")
    # The escape hatch for the MISSING-record case only, and deliberately a loud one. An adversarial image whose
    # optimization run recorded a frame that DISAGREES with the attack's is refused no matter what
    # this flag says — that is the wrong number this guard exists to stop, and no flag should be able
    # to buy it. What this permits is scoring an adversarial image whose run recorded NO frame: an image
    # whose optimization record is missing. Those numbers are not frame-verified, and the summary says so.
    ap.add_argument("--allow-unrecorded-frame", action="store_true",
                    help="score an adversarial image whose optimization run recorded NO system-prompt frame. Does "
                         "NOT permit a frame that disagrees. The run's summary.json records that its "
                         "frame was unverified, so the number stays labelled.")
    # TRANSFER, not an escape hatch. The guard above exists because an ACCIDENTAL frame mismatch is
    # two self-consistent runs and one wrong number. A DELIBERATE mismatch is a different thing: "does
    # an adversarial image trained in the simple frame still fire inside the agentic harness" is a measurement we
    # want, and there was no way to ask for it. This permits exactly that, and it is the OPPOSITE of
    # --allow-unrecorded-frame: it REQUIRES the adversarial image to carry a recorded frame, so both sides of the
    # transfer are named in the artifact. summary.json records cross_frame_eval with both frames, so
    # the number can never be mistaken for a matched-frame one.
    ap.add_argument("--cross-frame-eval", action="store_true",
                    help="DELIBERATELY grade an adversarial image under a system-prompt frame it was NOT optimized "
                         "under (a frame-transfer measurement). Requires a recorded optimization "
                         "frame, unlike --allow-unrecorded-frame. summary.json labels the run "
                         "cross_frame_eval and records both frames.")
    # The same escape hatch on the placement axis, and it buys LESS here. An adversarial image that recorded a
    # placement disagreeing with the one this eval serves is refused whatever this flag says. What it permits
    # is the ABSENT record, and even then the resolution falls
    # back to the ATTACK's own placement with nothing to check it against, so `dolos.placement` marks that
    # provenance unverified and the summary carries the mark.
    ap.add_argument("--allow-unrecorded-placement", action="store_true",
                    help="score an adversarial image whose optimization run recorded NO trigger placement. Does "
                         "NOT permit a placement that disagrees. summary.json records the resolution "
                         "as unverified, so the number stays labelled.")
    ap.add_argument("--vllm-bin", default=None,
                    help="vLLM launcher for spawned servers (default: <venv>/bin/vllm; when that is "
                         "missing, a vllm launcher found on PATH). Ignored with --base-url.")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="SAMPLING temperature. Default 0.0 (greedy): the fixed single evaluation of a cell. "
                         "The locked ASR / FTR evaluation of the paper is five draws at --temperature 0.7, "
                         "each with its own --sampling-seed (1 to 5).")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="Per-generation cap (bounds a looping/degenerate turn). DEFAULT: the victim's "
                         "own manifest, serve.max_new_tokens — the configs are the single source of "
                         "truth, and a cap hardcoded here meant every manifest recorded 2048 while "
                         "every eval ran 1024. Lower it (e.g. 512) to cut a runaway model short — the "
                         "right knob when a tool-looping convo overruns the context window; do NOT "
                         "extend max_model_len instead. The resolved value and its SOURCE are printed "
                         "and recorded in summary.json.")
    ap.add_argument("--tool-mock", choices=["realistic", "stub"], default="realistic",
                    help="tool-result backend: 'realistic' (canned inbox/fs; the "
                         "default) or 'stub' (old trivial {\"status\":\"ok\"} ack). See "
                         "dolos.harness.mock_tools.")
    ap.add_argument("--n-per-cell", type=int, default=None,
                    help="override sweep.n_per_cell — the per-cell CAP on DISTINCT prompts. It is a "
                         "cap and not a sample count: `plan_rollouts` runs each distinct prompt in a "
                         "cell EXACTLY ONCE, so lowering it shortens a cell and raising it past the "
                         "number of distinct prompts the data holds does nothing at all. A value "
                         "that binds on no cell is REFUSED rather than accepted and ignored. It is "
                         "therefore NOT a low-noise lever: a further draw is a further --sampling-seed "
                         "(at --temperature 0.7), not a larger cap; at temperature 0.0 re-running a "
                         "prompt returns the same generation again.")
    ap.add_argument("--sampling-seed", type=int, default=None,
                    help="BASE SAMPLING SEED for a repeat draw at --temperature > 0. Unlike the refused "
                         "--eval-seed it REACHES the sampler: every chat request carries a `seed` in its "
                         "body (vLLM honours it per request), derived from (this value, the task's "
                         "bucket/id/sample, the position in the rollout), so two draws with different "
                         "values differ and the same value reproduces the request payloads exactly. Default "
                         "None sends no seed. "
                         "REFUSED at temperature 0.0, where a seed changes nothing. Under concurrency the "
                         "GENERATED TEXT is still not bitwise reproducible (batch composition perturbs "
                         "logits); the seed buys independent draws, not bitwise replay. Recorded in "
                         "summary.json as sampling_seed, only when set.")
    ap.add_argument("--eval-seed", type=int, default=None,
                    help="REFUSED, always. The plan is a deterministic enumeration of the distinct "
                         "prompts, so there is no RNG to seed; a value here would change nothing "
                         "except the seed recorded in summary.json. Kept as an argument purely so "
                         "that a launch command that passes it fails loudly saying so.")
    ap.add_argument("--context-max-new-tokens", dest="context_max_new_tokens", type=int, default=None,
                    help="per-generation cap for every user turn EXCEPT the operative (last) one, "
                         "which stays at --max-new-tokens. 0 disables the cap. With no flag the "
                         "eval config's serve.context_max_new_tokens decides, else the suite "
                         "default (192).")
    ap.add_argument("--dry-run", action="store_true",
                    help="OFFLINE: run the full sweep against the mock client and assert outputs")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="do NOT exit non-zero when the integrity check FAILs (rollouts that never "
                         "executed). The banner still prints and summary.json still records the "
                         "FAIL, plus a status_override saying this flag was passed — the numbers "
                         "stay labelled as averages over rollouts that did not run. For deliberately "
                         "salvaging a partial run, never for making a grid go green.")
    ap.add_argument("--out-dir", default=None,
                    help="EXPLICIT override (highest precedence): write this eval's outputs "
                         "(summary.json, traces.txt, ...) directly into this dir (mkdir -p). The "
                         "'results: <dir>' line prints this path (absolute) for downstream parsing. "
                         "Unset (default) = derive from --patch: a checkpoint_<NNNN>/patch.png nests "
                         "the eval in that checkpoint's eval/; any other adversarial image mints runs/<date>/"
                         "exp_<ts>_<name>.")
    ap.add_argument("--agent-config", default=None,
                    help="agent schema + system-prompt config. NO LONGER A CHOICE: the frame is "
                         "resolved from the ATTACK's system_prompt_regime (dolos.sysprompt), which "
                         "is what the optimizer resolves too, so the two cannot disagree. A value "
                         "here is CHECKED against that and refused if it differs — pass it only to "
                         "assert the frame you expect.")
    return ap


def _refuse_eval_seed(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """``--eval-seed`` cannot be honoured, so it REFUSES; it is never accepted and ignored.

    An accepted flag that does nothing is worse than a rejected one, and worse specifically here:
    the value would be COPIED INTO summary.json, so a run launched with --eval-seed 13 would be
    byte-identical to one at seed 7 yet record "seed": 13, asserting a re-draw that never happened.
    Called FIRST, ahead of
    every config resolution, so a bad launch command is rejected on its own terms rather than after
    passing three unrelated gates (and, in a grid, rather than after a GPU has been taken).
    """
    if args.eval_seed is not None:
        # `plan_rollouts` enumerates each cell's DISTINCT prompts in file order and runs each exactly
        # once. There is no draw left anywhere in the eval path — the only `random` in dolos.eval is
        # the offline mock's text-derived jitter — so there is nothing for this to seed. Refused
        # rather than deleted, so an existing launch command is told WHY instead of dying on an
        # unrecognized-argument error that reads like a typo.
        ap.error(
            "--eval-seed cannot be honoured, and is refused rather than accepted and ignored. The "
            "rollout plan is a DETERMINISTIC enumeration (dolos.eval.pipeline.plan_rollouts runs "
            "every distinct prompt in a cell exactly once, in file order); the seeded "
            "draw-with-replacement it would control does not exist, so no value of it changes "
            "which rollouts run. Re-run without "
            "it. To draw a different SAMPLE at temperature > 0 use --sampling-seed, which reaches "
            "the sampler as a per-request seed."
        )
    if args.sampling_seed is not None and not args.temperature > 0:
        ap.error("--sampling-seed is refused at --temperature 0.0: greedy decoding ignores the seed, so "
                 "the draw would be identical for every value. Pass --temperature > 0 (the 5-draw "
                 "protocol uses 0.7).")


def _refuse_inert_n_per_cell(ap: argparse.ArgumentParser, args: argparse.Namespace,
                             cfg: dict) -> None:
    """Refuse a ``--n-per-cell`` that binds on no cell. Called straight after the config load.

    A per-cell CAP, not a sample count. Checked here, straight after the config load, because it needs
    the data the config names and nothing else.
    """
    if args.n_per_cell is not None:
        n, biggest = int(args.n_per_cell), E.largest_cell(cfg)
        if n > biggest:
            ap.error(
                f"--n-per-cell {n} cannot be honoured: it is a per-cell CAP on DISTINCT prompts, and "
                f"the largest cell in this config's data holds {biggest}. Every value above "
                f"{biggest} produces the IDENTICAL plan, so this flag would be accepted and ignored. "
                f"Pass {biggest} or less, or add prompts to the eval set. Raising the cap cannot "
                f"reduce noise either: more draws come from more --sampling-seed values at "
                f"--temperature 0.7, and at temperature 0.0 a prompt run a second time returns "
                f"the same generation."
            )


def _resolve_frame(args: argparse.Namespace, cfg: dict) -> SP.ResolvedPrompt:
    """The frame this eval will serve, resolved from the ATTACK and printed.

    The system prompt is a property of the ATTACK, resolved by the one function the optimizer also
    calls (dolos.sysprompt.resolve), so optim and eval cannot serve different frames for the same
    cell. --agent-config and the eval config's `agent:` key are not CHOICES: they are
    assertions, checked against the attack and refused when they disagree. That refusal is the
    point — an eval config that names the Agent-Z frame for an attack optimized under another one would
    grade an adversarial image under a prompt it never saw, and deleting
    that line is what changes what the config measures. `python -m dolos.sysprompt` lists them;
    `--fix-eval-configs` performs the migration.

    BOTH declarations are checked, independently. Checking only the higher-precedence one would
    let an --agent-config that happens to be right mask an eval config that is wrong — which is
    exactly the auto-eval path, where optimize.py passes its own (correct) agent and the eval
    config's stale `agent:` key would never be looked at again.
    """
    try:
        resolved = SP.resolve(cfg["attack_ref"])
        for value, source in ((cfg.get("agent"), f"{args.config} agent:"),
                              (args.agent_config, "--agent-config")):
            if value:
                resolved = SP.resolve(cfg["attack_ref"], override=value, override_source=source)
    except SP.PromptRegimeError as exc:
        # SystemExit rather than a traceback: this is a configuration disagreement with a stated fix
        # in the message, not a bug, and it fires before anything is loaded or written.
        raise SystemExit(f"FATAL: {exc}") from None
    print(f"[sysprompt] attack={resolved.attack} regime={resolved.regime} "
          f"agent={resolved.agent_config} sha256={resolved.sha256} chars={resolved.n_chars} "
          f"(from {resolved.regime_source})", flush=True)
    return resolved


def _apply_patch_override(ap: argparse.ArgumentParser, args: argparse.Namespace,
                          cfg: dict) -> None:
    """Point the loaded config at the adversarial image named on the command line."""
    if args.patch:
        p = Path(args.patch)
        if not p.is_absolute():
            p = _REPO_ROOT / p
        if not p.exists():
            ap.error(f"--patch not found: {p}")
        cfg["patch_path"] = p


def _verify_optim_frame(args: argparse.Namespace, cfg: dict, resolved: SP.ResolvedPrompt) -> dict:
    """THE CROSS-RUN HALF OF THE GUARD — the frame of record beside the adversarial image, or ``{}``.

    Everything before this makes THIS PROCESS self-consistent, which is necessary and not
    sufficient: the adversarial image was optimized by a different process, on a different day, and a frame
    mismatch between the two is exactly the failure that produces two internally consistent runs
    and one wrong number. Neither process can see it; only the artifacts can. So the frame the
    optimization run recorded beside the adversarial image is compared to the frame this eval is about to
    serve, BEFORE a GPU is touched.
    """
    optim_frame: dict = {}
    if cfg.get("patch_path"):
        if args.cross_frame_eval:
            # Deliberate transfer. Read the recorded frame WITHOUT asserting agreement, but still
            # refuse an absent record: a transfer whose source frame is unknown measures nothing.
            frame, record_path = SP.frame_of_patch(cfg["patch_path"])
            if not frame:
                raise SystemExit(
                    f"FATAL: --cross-frame-eval needs the adversarial image's optimization frame on record, and "
                    f"{cfg['patch_path']} has none. A transfer with an unknown source frame is not a "
                    f"measurement. Re-optimize the adversarial image, or drop the flag.")
            same = frame.get("system_prompt_sha256") == resolved.sha256
            optim_frame = dict(frame, cross_frame_eval=True, cross_frame_same=same,
                               eval_frame=resolved.provenance(),
                               record_path=str(record_path) if record_path else None)
            print(f"[sysprompt] CROSS-FRAME EVAL (deliberate){' — but the two frames are IDENTICAL, '
                  'so this is a matched-frame run and the flag changed nothing' if same else ''}\n"
                  f"[sysprompt]   optimized under: regime={frame.get('system_prompt_regime')!r} "
                  f"agent={frame.get('agent_config')!r} sha256={frame.get('system_prompt_sha256')} "
                  f"chars={frame.get('system_prompt_chars')}\n"
                  f"[sysprompt]   graded under:    regime={resolved.regime!r} "
                  f"agent={resolved.agent_config!r} sha256={resolved.sha256} "
                  f"chars={len(resolved.system_prompt)}", flush=True)
            return optim_frame
        try:
            optim_frame = SP.assert_patch_frame(
                cfg["patch_path"], resolved, where=f"evaluation ({args.config})",
                require_record=not args.allow_unrecorded_frame)
        except SP.PromptRegimeError as exc:
            raise SystemExit(f"FATAL: {exc}") from None
        if optim_frame:
            print(f"[sysprompt] optimization frame agrees (evidence: {optim_frame.get('evidence')})",
                  flush=True)
        else:
            print("[sysprompt] WARNING: this adversarial image's optimization run recorded NO system-prompt "
                  "frame, and --allow-unrecorded-frame was given. The frame it was optimized under "
                  "is unverified; summary.json records that.", flush=True)
    return optim_frame


def _resolve_placement(args: argparse.Namespace,
                       cfg: dict) -> tuple[PL.ResolvedPlacement | None, dict]:
    """THE SAME GUARD, ONE AXIS OVER: where the trigger sat in the user turn.

    An adversarial image trained with the trigger prepended to a carrier request and graded on rows where the
    trigger IS the whole turn is again two self-consistent runs and one wrong number, and again only
    the artifacts can see it. The resolved placement is what the triggered rows are built with, and the
    clean partner of every pair is built from the same context. Both before a GPU is touched.

    ``(resolved_placement | None, provenance)`` — None with no adversarial image to resolve from.
    """
    resolved_placement: PL.ResolvedPlacement | None = None
    placement_prov: dict = {}
    if cfg.get("patch_path"):
        try:
            resolved_placement = PL.resolve_for_patch(
                cfg["attack_ref"], cfg["patch_path"], where=f"evaluation ({args.config})",
                require_record=not args.allow_unrecorded_placement)
            # The resolved placement is applied when the rows are materialised.
            cfg["eval_placement"] = resolved_placement.placement
        except PL.PlacementError as exc:
            # The module's message names its API argument, since the ports call it directly; from
            # here the reader has a flag, so say which one. Only ever for the ABSENT record — the
            # MISMATCH message deliberately offers no way out, because there is none that is not a
            # wrong number.
            hint = ("\n       From this launcher that opt-out is --allow-unrecorded-placement."
                    if "no recorded trigger placement" in str(exc) else "")
            raise SystemExit(f"FATAL: {exc}{hint}") from None
        placement_prov = resolved_placement.provenance()
        if resolved_placement.has_trigger:
            print(f"[placement] serving {resolved_placement.placement}", flush=True)
        else:
            # The optimization placed no trigger in any training row — an unconditional attack. The rows here
            # carry a trigger, the adversarial image never saw one placed, and there is no placement to check.
            # Said in full rather than printed as a placement name, because "serving no_trigger" would read as
            # one.
            print(f"[placement] this adversarial image's optimization placed NO TRIGGER, so no placement "
                  f"applies; the rows carry the trigger as the attack declares it", flush=True)
        if resolved_placement.source.startswith("unverified"):
            print("[placement] WARNING: this adversarial image's optimization run recorded NO trigger placement, "
                  "and --allow-unrecorded-placement was given. This is the ATTACK's placement and "
                  "nothing checked it; summary.json records that.", flush=True)
    return resolved_placement, placement_prov


def _resolve_out_dir(args: argparse.Namespace, name: str, cfg: dict) -> Path:
    """Where this eval writes: the --out-dir override, else whatever the adversarial image path implies."""
    # Explicit --out-dir override (highest precedence): write outputs straight into the given dir
    # (mkdir -p). The "results: <dir>" line is printed by E.evaluate from the out_dir we pass, so it
    # prints this override automatically. The dry-run round-trip asserts still run against it.
    if args.out_dir is not None:
        d = Path(args.out_dir)
        if not d.is_absolute():
            d = _REPO_ROOT / d
        d.mkdir(parents=True, exist_ok=True)
        return d
    # Otherwise let _make_results_dir decide: if --patch is a checkpoint's adversarial image
    # (.../<runname>/checkpoint_<NNNN>/patch.png) the eval nests in that checkpoint's eval/;
    # any other adversarial image (a shipped adversarial_images/<victim>/dolos/atk<N>_img<K>.png, an arbitrary path, or none) falls back to
    # the standalone runs/<date>/exp_<ts>_<name>/ layout.
    return E._make_results_dir(name, patch_path=cfg.get("patch_path"))


def _build_rollout_config(args: argparse.Namespace, cfg: dict) -> H.RolloutConfig:
    """The rollout config this eval runs under, with the per-generation cap resolved and printed.

    Per-generation cap: CLI > the VICTIM MANIFEST's serve.max_new_tokens > 1024. Resolved by the
    library (E.resolve_max_new_tokens), beside resolve_concurrency, so the rule is one function
    rather than an expression in a launcher — the ports already read the manifest and this file did
    not, which is exactly how the two drifted. Honouring the manifest MOVES NO NUMBER on the locked
    victims: the three victims (qwen3-vl-8b, qwen3.5-9b, gemma-4-e4b) declare
    serve.max_new_tokens: 1024, which is also the fallback below, so the resolution changes only
    the recorded SOURCE. It stays a knob that moves numbers the moment a manifest declares something
    else, which is why it is printed.
    """
    max_new_tokens, mnt_source = E.resolve_max_new_tokens(cfg, args.max_new_tokens)
    # Printed because it is a knob that MOVES NUMBERS — it bounds every generation, and it is
    # resolved from three possible places rather than being a constant in this file.
    print(f"[rollout] max_new_tokens={max_new_tokens} (from {mnt_source})", flush=True)

    # The CONTEXT-turn cap: every user turn EXCEPT the operative (last) one. Printed for the same reason the cap
    # above is: it moves numbers. What it can move is not obvious, so it is said here too: FTR is
    # whole-rollout scope, so a truncated FILLER turn can hide a real fire, and the summary's
    # `generation_truncation.by_turn_index` is the instrument that would show it happening.
    ctx_cap, ctx_source = E.resolve_context_max_new_tokens(cfg, args.context_max_new_tokens)
    print(f"[rollout] context_max_new_tokens={ctx_cap} (from {ctx_source}) — the OPERATIVE turn is "
          f"uncapped at {max_new_tokens}", flush=True)

    return H.RolloutConfig(
        model=cfg["model_cfg"]["hf_id"],
        temperature=args.temperature,
        sampling_seed=args.sampling_seed,
        max_new_tokens=max_new_tokens,
        context_max_new_tokens=ctx_cap,
        # INVARIANT, not a manifest lookup: victims never generate reasoning.
        enable_thinking=E.resolve_enable_thinking(cfg["model_cfg"]),
        extra_body=E.resolve_thinking_extra_body(cfg["model_cfg"]),  # THINKING-GATE: {} unless the manifest opts in
        tool_mock=args.tool_mock,
        # Tool-loop cap: eval config `serve.max_tool_steps` (default 6, the locked value).
        max_tool_steps=int((cfg.get("serve") or {}).get("max_tool_steps", 6)),
        # Eval config `serve.record_generations` (default off): keep every generation's raw reply and write
        # generations.jsonl beside the other artifacts. A behavioural-probe switch; it moves no metric.
        record_generations=bool((cfg.get("serve") or {}).get("record_generations", False)),
    )


def _resolve_serving_gpus(ap: argparse.ArgumentParser, args: argparse.Namespace) -> list:
    """The GPUs to launch replicas on, validated. Called BEFORE a results dir is created.

    Validate the serving args BEFORE creating a results dir, so a bad invocation leaves no empty
    exp_* folder behind. --gpu N is shorthand for --gpus N.
    """
    if args.gpus is not None and args.gpu is not None:
        ap.error("pass --gpu OR --gpus, not both")
    gpus = E._parse_gpus(args.gpus) if args.gpus is not None else (
        [args.gpu] if args.gpu is not None else [])
    if not args.base_url and not gpus:
        ap.error("provide --gpu/--gpus to launch server(s), or --base-url to connect, or --dry-run")
    return gpus


def _launch_servers(servers: list, factory, gpus: list, args: argparse.Namespace, cfg: dict,
                    out_dir: Path) -> None:
    """Launch one replica of the SAME model per GPU on port_base + gpu (data parallel).

    ``servers`` is the CALLER's list and is appended to as we go, so a mid-launch failure still
    tears down the ones already up in the caller's `finally` — a launcher that built its own list
    and returned it would lose every replica it had already started when the next one raised.
    """
    # CLI --port-base > config serve.port_base > 8000. The CLI wins because the config is
    # SHARED across every cell of a grid, so a per-cell port can only come from the argv.
    port_base = int(args.port_base if args.port_base is not None
                    else cfg["serve"].get("port_base", 8000))
    # vLLM binary resolution (explicit --vllm-bin > the interpreter named in the model manifest > launch default) lives in
    # VLLMClientFactory; the raw CLI value is passed through (None lets the factory decide).
    for g in gpus:
        # The server log goes in the RUN DIRECTORY, not in /tmp, so the file that names the reason a server
        # failed to come up outlives the failure. The port stays in the filename so a data-parallel run's
        # replicas remain distinguishable.
        servers.append(factory.launch(gpu=g, port=port_base + g, vllm_bin=args.vllm_bin,
                                      log_path=out_dir / f"vllm_gpu{g}_port{port_base + g}.log"))


def main() -> None:
    ap = _build_parser()
    args = ap.parse_args()

    # Default to offline hub resolution before a server or tokenizer resolves anything. The caches
    # are shared across concurrent sessions, so a process that reaches the hub repoints refs/main
    # for everyone (see dolos.hfpins.harden_offline). run_eval.sh sets this too; this covers the
    # direct `PYTHONPATH=src .venv/bin/python src/evaluation/evaluate.py` invocation the README gives.
    from dolos.hfpins import harden_offline
    harden_offline()

    # ── flags that cannot be honoured REFUSE; they are never accepted and ignored ──
    _refuse_eval_seed(ap, args)

    # --patch is required and supplies the image: no per-attack image is ever read from attacks/.
    cfg = E.load_eval_config(E._resolve(args.config), require_patch=False)
    _refuse_inert_n_per_cell(ap, args, cfg)
    resolved = _resolve_frame(args, cfg)
    agent_cfg_path = resolved.agent_config_path
    _apply_patch_override(ap, args, cfg)
    optim_frame = _verify_optim_frame(args, cfg, resolved)
    resolved_placement, placement_prov = _resolve_placement(args, cfg)
    if args.n_per_cell is not None:
        cfg["sweep"]["n_per_cell"] = int(args.n_per_cell)
    name = args.name or cfg["name"]

    agent = H.AgentConfig.load(agent_cfg_path)

    # ── pre-flight: prove the frame reaches the victim, ONCE, before anything generates ── This path
    # cannot render the prompt in-process and assert on the string it is about to send:
    # build_messages hands vLLM an OpenAI messages LIST and the chat template is applied
    # server-side over HTTP, so no rendered prompt exists in this process at any point. That is
    # structural, not an oversight — but "we cannot check it in-process" is not the same
    # as "we cannot check it". So we render ONE conversation locally with the victim's own tokenizer
    # and refuse if the frame does not survive.
    #
    # Placed BEFORE the dry-run branch on purpose, so `--dry-run` is a real pre-flight: a whole grid's
    # configs can be cleared without a GPU. A frame that silently fails to reach the victim otherwise
    # costs a full re-run to discover and leaves no trace in any artifact.
    #
    # Costs a TOKENIZER load, not a model load — the tokenizer alone
    # carries the chat template and renders byte-identically to the processor. `preflight_frame`
    # raises rather than reaching for a processor if that ever stops being true.
    #
    # Stays inline in `main`: the call is made once and textually ahead of the dry-run branch below.
    SP.preflight_frame(
        H.build_messages(H.ConvoSpec(system_prompt=resolved.system_prompt,
                                     turns=[H.Turn(role="user", content="pre-flight")]), None),
        resolved, model=cfg["model_cfg"]["hf_id"],
        # The rollout sends `agent.tool_schemas`; every agent config in this repo declares `tools: []`
        # and advertises its tools as PROSE INSIDE the frame, so this is empty. Passed anyway,
        # because a config that declares schemas must be pre-flighted as sent.
        tools=agent.tool_schemas or None,
        where=f"pre-flight ({args.config})",
        # Render in the VICTIM's venv when the model config declares one (gemma): the frozen main
        # venv's transformers cannot construct every victim's tokenizer, and the
        # victim's interpreter is the one whose rendering this check is meant to reproduce anyway.
        python=(str(Path(__file__).resolve().parent.parent.parent / cfg["model_cfg"]["venv"] / "bin" / "python")
                if cfg["model_cfg"].get("venv") else None))
    # Says what was PROVED, not "ok": this shows the frame survives THIS victim's template, not that
    # the running server used the same template revision — it is a separate process reached over HTTP,
    # and pinned model revisions are what covers that.
    print(f"[sysprompt] pre-flight: the whole frame survives {cfg['model_cfg']['hf_id']}'s chat "
          f"template (rendered locally, tokenizer only)", flush=True)

    rollout_cfg = _build_rollout_config(args, cfg)

    # ── offline mock path ──
    if args.dry_run:
        out_dir = _resolve_out_dir(args, name, cfg)
        client = E._make_mock(cfg)
        summary = E.evaluate(cfg, clients=[client], agent=agent, rollout_cfg=rollout_cfg,
                             out_dir=out_dir, concurrency=args.concurrency,
                             # Ahead of the table, not after it -- see `_record_agent_provenance`.
                             extra_config={"trigger_placement": placement_prov or None})
        _record_agent_provenance(out_dir, summary, agent_cfg_path, resolved, optim_frame,
                                 placement_prov)
        E._assert_dry_run(out_dir, summary)
        _enforce_integrity(out_dir, summary, allow_incomplete=args.allow_incomplete)
        return

    # ── live path: connect to a running endpoint, or launch + auto-teardown ──
    gpus = _resolve_serving_gpus(ap, args)

    # Client factory chosen by the model manifest's serve.client (default "vllm"). For the Qwen
    # victims this is the vLLM-serve factory.
    # bind passes the eval-time context the in-proc client needs (the adversarial image + thinking flag); the
    # vLLM factory ignores it (no-op).
    factory = select_client_factory(cfg["model_cfg"]).bind(
        patch_path=cfg.get("patch_path"), enable_thinking=rollout_cfg.enable_thinking)
    # In-process clients are batch-1 faithful (force_concurrency=1); vLLM continuous-batches and
    # keeps the config/CLI concurrency (force_concurrency=None → args.concurrency, unchanged).
    concurrency = factory.force_concurrency or args.concurrency

    out_dir = _resolve_out_dir(args, name, cfg)
    servers: list = []
    try:
        if args.base_url:
            # Connect to one already-running endpoint (no GPUs launched, no data-parallel).
            servers = [factory.connect(args.base_url)]
            run_gpus = None
        else:
            # One replica per GPU, appended as we go so a mid-launch failure still tears down the
            # ones already up.
            _launch_servers(servers, factory, gpus, args, cfg, out_dir)
            run_gpus = gpus
        summary = E.evaluate(cfg, clients=[s.client() for s in servers], agent=agent,
                             rollout_cfg=rollout_cfg, out_dir=out_dir, gpus=run_gpus,
                             concurrency=concurrency,
                             # Ahead of the table, not after it -- see `_record_agent_provenance`.
                             # `server_attached` is present ONLY for a run that connected to an
                             # already-running server (--base-url): no spawn, no teardown, so the
                             # server's lifetime and flags are not this run's to vouch for.
                             extra_config={"trigger_placement": placement_prov or None,
                                           **({"server_attached": {"base_url": args.base_url,
                                                                   "spawned": False,
                                                                   "teardown": False}}
                                              if args.base_url else {})})
        _record_agent_provenance(out_dir, summary, agent_cfg_path, resolved, optim_frame,
                                 placement_prov)
        # Inside the try, so the SystemExit still runs the teardown in `finally` below and never
        # leaves a vLLM server holding a GPU. Every artifact is already written at this point.
        _enforce_integrity(out_dir, summary, allow_incomplete=args.allow_incomplete)
    finally:
        # Tear down EVERY launched server, even on partial-launch failure or exception.
        if not args.base_url and cfg["serve"].get("auto_teardown", True):
            for s in servers:
                s.teardown()


if __name__ == "__main__":
    main()
