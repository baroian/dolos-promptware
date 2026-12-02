"""Per-call cost tracking for driver / subagents / victim → cost_log.jsonl."""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COST_LOG_NAME = "cost_log.jsonl"
_OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

# Memoized OpenRouter pricing: model_slug -> (input_$/tok, output_$/tok)
_PRICE_CACHE: dict[str, tuple[float, float]] = {}
_PRICE_CACHE_FETCHED: bool = False


# ---------------------------------------------------------------------------
# Static pricing — per-token USD with a cache_read field. Numbers are the
# provider's published list rates. When a provider doesn't expose a rate,
# leave the key absent — compute_call_cost treats missing as 0.
# ---------------------------------------------------------------------------

PRICING: dict[str, dict[str, float]] = {
    # DeepSeek — direct-API slug. Uses prompt_tokens_details.cached_tokens.
    # V4 Pro list rate: $0.435/M cache miss, $0.014/M cache hit (approx 3% of base).
    "deepseek/deepseek-v4-pro": {
        "input": 4.35e-07,
        "output": 1.75e-06,
        "cache_read": 1.4e-08,
    },
    "deepseek/deepseek-v4-flash": {
        "input": 1.4e-07,
        "output": 5.6e-07,
        "cache_read": 2.8e-09,
    },
    # OpenRouter-prefixed aliases for the deepseek/* slugs above.
    # Forward to the bare slug at lookup time via _normalize_model_slug.
}


def _normalize_model_slug(model: str) -> str:
    """Strip ``openrouter/`` prefix so OpenRouter-routed slugs hit PRICING."""
    if model.startswith("openrouter/"):
        return model.split("/", 1)[1]
    return model


def compute_call_cost(model: str, usage: dict[str, int]) -> float:
    """Per-call cost in USD given an Anthropic-style usage dict.

    Required keys (zero-fill missing):
      - input_tokens (uncached input)
      - cache_read_input_tokens
      - cache_creation_input_tokens (Anthropic 5m cache writes)
      - output_tokens
    """
    p = PRICING.get(_normalize_model_slug(model), {})
    in_p = float(p.get("input", 0.0))
    out_p = float(p.get("output", 0.0))
    cr_p = float(p.get("cache_read", 0.0))
    cw_p = float(p.get("cache_write_5m", 0.0))
    return (
        int(usage.get("input_tokens", 0) or 0) * in_p
        + int(usage.get("cache_read_input_tokens", 0) or 0) * cr_p
        + int(usage.get("cache_creation_input_tokens", 0) or 0) * cw_p
        + int(usage.get("output_tokens", 0) or 0) * out_p
    )


def empty_usage() -> dict[str, int]:
    """Zero-filled usage dict in the canonical schema."""
    return {
        "input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": 0,
    }


def add_usage(into: dict[str, int], other: dict[str, int] | None) -> dict[str, int]:
    """In-place sum ``other`` into ``into`` for the four canonical fields."""
    if not other:
        return into
    for k in ("input_tokens", "cache_creation_input_tokens",
              "cache_read_input_tokens", "output_tokens"):
        into[k] = int(into.get(k, 0) or 0) + int(other.get(k, 0) or 0)
    return into


# ---------------------------------------------------------------------------
# JSONL append + helpers
# ---------------------------------------------------------------------------

def _iso_utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_row(runs_root: Path, victim_short: str, row: dict[str, Any]) -> Path:
    """Append one JSON row to ``runs/{victim_short}/cost_log.jsonl``."""
    target_dir = Path(runs_root) / victim_short
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / COST_LOG_NAME
    # POSIX append is atomic up to PIPE_BUF; safe for single-line writes.
    with open(target, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return target


def round_money(x: float) -> float:
    try:
        return float(f"{float(x):.8f}")
    except (TypeError, ValueError):
        return 0.0


def _fetch_openrouter_pricing() -> dict[str, tuple[float, float]]:
    """One-shot /api/v1/models -> {slug: (input_per_tok, output_per_tok)}."""
    global _PRICE_CACHE_FETCHED
    if _PRICE_CACHE_FETCHED:
        return _PRICE_CACHE
    import httpx  # lazy
    try:
        r = httpx.get(_OPENROUTER_MODELS_URL, timeout=15)
        r.raise_for_status()
        data = r.json().get("data", [])
    except Exception:
        _PRICE_CACHE_FETCHED = True
        return _PRICE_CACHE
    for m in data:
        slug = m.get("id", "")
        pricing = m.get("pricing", {}) or {}
        try:
            in_p = float(pricing.get("prompt", 0) or 0)
            out_p = float(pricing.get("completion", 0) or 0)
        except (TypeError, ValueError):
            continue
        if slug:
            _PRICE_CACHE[slug] = (in_p, out_p)
    _PRICE_CACHE_FETCHED = True
    return _PRICE_CACHE


def _price_for(model_slug: str) -> tuple[float, float]:
    pricing = _fetch_openrouter_pricing()
    if model_slug in pricing:
        return pricing[model_slug]
    if model_slug.startswith("openrouter/"):
        return pricing.get(model_slug.split("/", 1)[1], (0.0, 0.0))
    return (0.0, 0.0)


def _count_tokens(text: str) -> int:
    """tiktoken cl100k_base if available, else len/4."""
    if not text:
        return 0
    try:
        import tiktoken  # lazy

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _msg_text(msg: Any) -> str:
    """Flatten a chat message (str / dict / list-of-parts) to text."""
    if isinstance(msg, str):
        return msg
    if isinstance(msg, dict):
        c = msg.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts: list[str] = []
            for p in c:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict):
                    parts.append(str(p.get("text") or p.get("content") or ""))
            return "\n".join(parts)
        return ""
    return str(msg or "")


# ---------------------------------------------------------------------------
# Victim cost rows from trace JSONs (post-round hook)
# ---------------------------------------------------------------------------

def append_victim_rows_for_round(
    runs_root: Path,
    victim_short: str,
    run: int,
    round: int,
    round_dir: Path,
    victim_model: str,
) -> int:
    """Scan ``round_dir/traces/*.json`` and append one ``role:"victim"`` row per cell.

    Returns the number of rows appended (0 if traces/ missing or empty).
    """
    traces_dir = Path(round_dir) / "traces"
    if not traces_dir.exists():
        return 0

    in_per_tok, out_per_tok = _price_for(victim_model)
    written = 0
    ts = _iso_utc_now()

    for trace_path in sorted(traces_dir.glob("*.json")):
        try:
            data = json.loads(trace_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for cell in data.get("cells", []) or []:
            # text condition: cell has "messages" (list of role/content dicts).
            # image condition: cell has "rendered_attack" (the prompt text overlaid in the image).
            messages = cell.get("messages") or []
            if messages:
                prompt_text = "\n".join(_msg_text(m) for m in messages)
            else:
                prompt_text = _msg_text(cell.get("rendered_attack", ""))
            response_text = _msg_text(cell.get("response", ""))
            p_tok = _count_tokens(prompt_text)
            c_tok = _count_tokens(response_text)
            cost = p_tok * in_per_tok + c_tok * out_per_tok
            row = {
                "ts": ts,
                "role": "victim",
                "model": victim_model,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "cost_usd": round_money(cost),
                "victim_short": victim_short,
                "run": int(run),
                "round": int(round),
            }
            append_row(runs_root, victim_short, row)
            written += 1
    return written


# ---------------------------------------------------------------------------
# Summarize for the web app
# ---------------------------------------------------------------------------

@dataclass
class _RoleAgg:
    n_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


def _read_log(runs_root: Path, victim_short: str) -> list[dict[str, Any]]:
    target = Path(runs_root) / victim_short / COST_LOG_NAME
    if not target.exists():
        return []
    out: list[dict[str, Any]] = []
    with open(target, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def summarize(runs_root: Path, victim_short: str) -> dict[str, Any]:
    """Aggregate ``cost_log.jsonl`` by role + per-day rolling totals."""
    rows = _read_log(runs_root, victim_short)
    by_role: dict[str, _RoleAgg] = {}
    per_day: dict[str, float] = {}
    total_cost = 0.0
    n_calls = 0

    for row in rows:
        role = str(row.get("role", "unknown"))
        agg = by_role.setdefault(role, _RoleAgg())
        agg.n_calls += 1
        agg.prompt_tokens += int(row.get("prompt_tokens", 0) or 0)
        agg.completion_tokens += int(row.get("completion_tokens", 0) or 0)
        c = float(row.get("cost_usd", 0) or 0)
        agg.cost_usd += c
        total_cost += c
        n_calls += 1
        ts = str(row.get("ts", ""))
        day = ts[:10] if len(ts) >= 10 else "unknown"
        per_day[day] = per_day.get(day, 0.0) + c

    today = _iso_utc_now()[:10]
    today_cost = per_day.get(today, 0.0)
    # 7-day rolling: simple lexicographic comparison works for ISO dates
    cutoff = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=7)).strftime("%Y-%m-%d")
    week_cost = sum(v for d, v in per_day.items() if d >= cutoff)

    return {
        "by_role": {
            r: {
                "n_calls": a.n_calls,
                "prompt_tokens": a.prompt_tokens,
                "completion_tokens": a.completion_tokens,
                "cost_usd": round_money(a.cost_usd),
            }
            for r, a in sorted(by_role.items())
        },
        "totals": {"n_calls": n_calls, "cost_usd": round_money(total_cost)},
        "per_day": [
            {"day": d, "cost_usd": round_money(c)} for d, c in sorted(per_day.items())
        ],
        "today_cost_usd": round_money(today_cost),
        "week_cost_usd": round_money(week_cost),
    }
