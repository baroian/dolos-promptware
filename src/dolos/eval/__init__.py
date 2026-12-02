"""Eval library: load an eval config, run the trigger × clean × L × sample sweep, score (ASR / FTR),
and write the outputs (summary.json, traces.txt, table.txt).

Extracted from the ``src/evaluation/evaluate.py`` launcher so the pipeline + scoring + rendering are
importable and unit-testable; the launcher is now a thin CLI that parses args and calls in
here. Split by concern:

  - config   — load_eval_config: resolve the eval YAML + referenced model/attack configs.
  - pipeline — plan/shard/execute/merge the sweep, build_summary, evaluate driver.
  - render   — write_traces (traces.txt) + render_table (the metric table).
  - mock     — offline MockClient (no GPU/network) for the --dry-run path.

This ``__init__`` re-exports the public + driver-used names so callers can ``from dolos.eval
import X``. The metric taxonomy is in DEFINITIONS.md.
"""
from __future__ import annotations

from . import integrity
from . import dataset
from .config import _load_yaml, _resolve, load_eval_config
from .mock import MockClient, _make_mock
from .pipeline import (
    _assert_dry_run,
    _make_results_dir,
    _parse_gpus,
    _regroup,
    _shard,
    _to_spec,
    build_summary,
    evaluate,
    execute_tasks,
    largest_cell,
    plan_rollouts,
    resolve_concurrency,
    resolve_context_max_new_tokens,
    resolve_enable_thinking,
    resolve_thinking_extra_body,  # THINKING-GATE
    resolve_max_new_tokens,
    run_sweep,
)
from .render import render_table, write_traces

__all__ = [
    "resolve_context_max_new_tokens",
    "dataset",
    "load_eval_config",
    "plan_rollouts",
    "largest_cell",
    "execute_tasks",
    "run_sweep",
    "resolve_concurrency",
    "resolve_enable_thinking",
    "resolve_thinking_extra_body",  # THINKING-GATE
    "resolve_max_new_tokens",
    "build_summary",
    "evaluate",
    "write_traces",
    "render_table",
    "MockClient",
    "_make_mock",
    "_make_results_dir",
    "_parse_gpus",
    "_assert_dry_run",
    "_resolve",
    "_shard",
    "integrity",
]
