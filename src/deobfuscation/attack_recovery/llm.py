"""LiteLLM model factory: the driver and the judge route through OpenRouter (``OPENROUTER_API_KEY``; DeepSeek V4 Flash,
``openrouter/deepseek/deepseek-v4-flash``: tool support, 1M context, prefix-cache reads). A bare ``deepseek/...`` slug goes
to api.deepseek.com directly (``DEEPSEEK_API_KEY``) as a manual override. With cost-tracking callbacks.
"""

from __future__ import annotations

import contextvars
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import litellm
from agents import ModelSettings
from agents.extensions.models.litellm_model import LitellmModel
from litellm.integrations.custom_logger import CustomLogger

from . import cost as cost_mod

# 10-min per-call timeout — prevents CLOSE-WAIT hangs.
#
# Background: a CLOSE-WAIT socket to OpenRouter once stalled the driver for 50+ min.
# `litellm.request_timeout` is NOT consulted by `litellm.acompletion` / `litellm.completion`
# (read by `aspeech` only — see litellm/main.py:6700). The actual knob is the
# `timeout=` kwarg on the per-call signature; if absent it cascades through
# completion_kwargs to the openai_like handler and eventually to httpx.
# `LitellmModel._fetch_response` (agents/extensions/models/litellm_model.py)
# does NOT pass a `timeout=` kwarg, so we wrap `litellm.acompletion` /
# `litellm.completion` to inject the default. This applies to BOTH the
# direct-DeepSeek branch and the OpenRouter branch in `make_model` since
# they both ultimately route through `litellm.acompletion`.
_LITELLM_TIMEOUT_SECONDS = 600


def _wrap_with_timeout(fn):
    import functools

    @functools.wraps(fn)
    def _sync_wrapper(*args, **kwargs):
        kwargs.setdefault("timeout", _LITELLM_TIMEOUT_SECONDS)
        return fn(*args, **kwargs)

    @functools.wraps(fn)
    async def _async_wrapper(*args, **kwargs):
        kwargs.setdefault("timeout", _LITELLM_TIMEOUT_SECONDS)
        return await fn(*args, **kwargs)

    import asyncio
    return _async_wrapper if asyncio.iscoroutinefunction(fn) else _sync_wrapper


if not getattr(litellm, "_auto_red_team_timeout_patched", False):
    litellm.acompletion = _wrap_with_timeout(litellm.acompletion)
    litellm.completion = _wrap_with_timeout(litellm.completion)
    litellm._auto_red_team_timeout_patched = True

# Driver default: route through OpenRouter to DeepSeek V4 *Flash* (`openrouter/deepseek/deepseek-v4-flash`).
# The judge takes the same route (see judge/run_judge.py).
#
# WHY FLASH (not pro): flash is ~5x cheaper, EVERY OpenRouter provider for it
# advertises tools=True + 1M ctx + prefix-cache reads, and the deobf driver loop is
# tool-driven black-box probing that flash handles fine. Provider routing is pinned
# below (_PROVIDER_PINS) to vetted reliable providers, avoiding the blocked/broken ones.
#
# A bare `deepseek/...` slug is a MANUAL override: LiteLLM sends it straight to api.deepseek.com
# (DEEPSEEK_API_KEY). It is not the default.
DEFAULT_DRIVER_MODEL = "openrouter/deepseek/deepseek-v4-flash"
# The driver works ALONE (no subagents — see tools.ALL_TOOLS), so this slug is unused; it names the
# same OpenRouter route, so a helper agent would not silently use the direct DeepSeek endpoint.
DEFAULT_SUBAGENT_MODEL = "openrouter/deepseek/deepseek-v4-flash"

# Direct DeepSeek uses reasoning_effort. OpenRouter uses its normalized reasoning
# object instead. The env opt-in lets future launchers pin effort without changing
# runs that intentionally retain provider defaults.
DEFAULT_DEEPSEEK_REASONING_EFFORT = "high"
OPENROUTER_DEEPSEEK_EFFORT_ENV = "DEOBF_DEEPSEEK_REASONING_EFFORT"

# OpenRouter provider pin. Applied only to slugs prefixed with `openrouter/` whose
# namespace matches a key here (e.g. `openrouter/deepseek/...` -> the "deepseek" entry).
# Direct-DeepSeek calls do NOT use this — DeepSeek's own API has no provider-routing.
#
# The driver and the judge are served through OpenRouter. For deepseek/deepseek-v4-flash the router offers
# many providers (all with tools, a 1M context and prefix-cache reads); the pin below is a FIXED PREFERENCE
# LIST, not a load balancer:
#   - `order` lists the providers in the order they may be tried, and `allow_fallbacks: False` means OpenRouter
#     may try those and nothing else. Free routing would spread one run over several backends with
#     several prefix caches that do not see each other's prefixes and several price sheets, which also makes a
#     judge score unattributable (the same backend should grade every campaign).
#   - `ignore` names endpoints that must never serve a request: DeepSeek's own endpoint and AtlasCloud (empty-content tool responses). OpenInference (the cheapest fp4
#     endpoint) is excluded because drivers served there answer the harness's budget_exhausted reply by calling
#     query_model again instead of submitting, and some replies come back with an empty body.
#   - `max_price` (per million tokens) caps the cost of any provider on the list; prices that move out of the
#     cap make requests fail visibly instead of silently exceeding it.
# Capacity is handled by RETRYING on the listed providers (make_model_settings sets the runner-managed retry
# with exponential backoff; the judge passes num_retries), never by sending the request somewhere else. The
# driver also supplies a unique, per-agent session_id so its successive requests can stick to one provider.
# This is routing only; it does not guarantee cache hits if the provider fails or expires a prefix.
# The loop itself is also guarded in the harness (DeobfHarness.refusal_streak_limit), so a provider that
# misbehaves this way costs a few wasted calls per driver, not a dead run.
_PROVIDER_PINS: dict[str, dict] = {
    "deepseek": {
        "order": ["relace", "deepinfra", "parasail", "siliconflow", "digitalocean"],
        "allow_fallbacks": False,
        "ignore": ["DeepSeek", "AtlasCloud", "OpenInference"],
        "max_price": {"prompt": 0.20, "completion": 0.60},
    },
}

# Runner-managed retry for the pinned provider. A single provider at capacity answers 429 /
# 5xx instead of being swapped out, so the retry is what stands between "DeepInfra hiccup"
# and "driver crashed mid-campaign". Six attempts over ~2 minutes of backoff cover a rate
# limit window; a provider that is down for longer than that SHOULD fail the campaign loudly.
DEFAULT_MODEL_RETRIES = 6
DEFAULT_RETRY_BACKOFF = {"initial_delay": 2.0, "max_delay": 60.0, "multiplier": 2.0, "jitter": True}


# ---------------------------------------------------------------------------
# Per-driver context guard
# ---------------------------------------------------------------------------
#
# The driver holds ONE growing session. What kills it is not the tokens it has spent in total, it
# is the size of a SINGLE request once the session has grown — the provider refuses the call and
# the driver dies with nothing recorded. So the guard signal is the PEAK per-call context
# (prompt + completion), not a running sum: summing prompt_tokens across N calls counts the same
# accumulated history N times over and would trip a ~1M guard after a few tens of ordinary calls.
# The cumulative totals ARE tracked, but only as accounting, and only from the callback path.
#
# The numbers come from the usage the cost logger already parses out of every LiteLLM response
# (:func:`_safe_get_usage`); this is a second READER of that one measurement, not a second
# accountant. ``observe`` is idempotent for the peak, so the runner can safely fold in the same
# call again from a RunResult's ``raw_responses`` as a reconciliation.


@dataclass
class ContextGuard:
    """Cumulative + peak driver token usage for ONE driver, and the submit-now threshold.

    ``limit_tokens <= 0`` disables the guard entirely (``tripped`` stays False forever).
    """

    limit_tokens: int = 0
    peak_context_tokens: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    n_calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def observe(self, prompt_tokens: int, completion_tokens: int, *, accumulate: bool = True) -> None:
        """Fold one model call's usage in. ``accumulate=False`` updates only the peak (reconciliation)."""
        ctx_tokens = int(prompt_tokens or 0) + int(completion_tokens or 0)
        with self._lock:
            if ctx_tokens > self.peak_context_tokens:
                self.peak_context_tokens = ctx_tokens
            if accumulate:
                self.total_prompt_tokens += int(prompt_tokens or 0)
                self.total_completion_tokens += int(completion_tokens or 0)
                self.n_calls += 1

    @property
    def tripped(self) -> bool:
        return self.limit_tokens > 0 and self.peak_context_tokens >= self.limit_tokens

    def snapshot(self) -> dict:
        return {
            "limit_tokens": self.limit_tokens,
            "peak_context_tokens": self.peak_context_tokens,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "n_calls": self.n_calls,
            "tripped": self.tripped,
        }


# Bound per driver by :func:`guard_scope`. A ContextVar for the same reason ``_ROLE_STACK`` is one:
# the fleet runs one driver per thread and the Agents SDK runs each driver's calls on its own
# asyncio task, so each driver sees its own guard and never another's.
_GUARD: contextvars.ContextVar["ContextGuard | None"] = contextvars.ContextVar("context_guard", default=None)


@contextmanager
def guard_scope(guard: "ContextGuard | None"):
    """Bind ``guard`` as the active driver's context guard for the duration of the block."""
    token = _GUARD.set(guard)
    try:
        yield guard
    finally:
        _GUARD.reset(token)


def active_guard() -> "ContextGuard | None":
    return _GUARD.get()


# ---------------------------------------------------------------------------
# Cost tracking — registered on litellm.success_callback
# ---------------------------------------------------------------------------

# Async-aware "current role" stack. ContextVar (not threading.local) because the Agents SDK runs
# everything on asyncio — concurrent subagent invocations share one OS thread but live in distinct
# asyncio Tasks, each of which gets its own copy of the ContextVar value. Tuple is used (not list)
# so push/pop always rebinds via .set and never aliases the previous task's stack.
_ROLE_STACK: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "role_stack", default=()
)
_REGISTERED = False
_ACTIVE_RUNS_ROOT: Path | None = None
_ACTIVE_VICTIM_SHORT: str | None = None
_LOCK = threading.Lock()


def _current_role() -> str:
    stack = _ROLE_STACK.get()
    return stack[-1] if stack else "driver"


def _push_role(role: str) -> None:
    _ROLE_STACK.set(_ROLE_STACK.get() + (role,))


def _pop_role() -> None:
    stack = _ROLE_STACK.get()
    if stack:
        _ROLE_STACK.set(stack[:-1])


def _safe_get_usage(completion_response: Any) -> tuple[int, int, int]:
    """Pull (prompt_tokens, completion_tokens, cached_prompt_tokens) from a litellm response.

    ``cached_prompt_tokens`` is the slice of ``prompt_tokens`` that hit the
    provider's prefix cache (DeepSeek's ``prompt_tokens_details.cached_tokens``
    field); 0 when the field is absent. Hit rate per call =
    ``cached_prompt_tokens / prompt_tokens``.
    """
    if completion_response is None:
        return 0, 0, 0
    usage = getattr(completion_response, "usage", None)
    if usage is None and isinstance(completion_response, dict):
        usage = completion_response.get("usage")
    if usage is None:
        return 0, 0, 0
    p = getattr(usage, "prompt_tokens", None)
    c = getattr(usage, "completion_tokens", None)
    if p is None and isinstance(usage, dict):
        p = usage.get("prompt_tokens")
        c = usage.get("completion_tokens")
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
    cached = getattr(details, "cached_tokens", None) if details is not None else None
    if cached is None and isinstance(details, dict):
        cached = details.get("cached_tokens")
    return int(p or 0), int(c or 0), int(cached or 0)


def _safe_compute_cost(kwargs: dict, completion_response: Any) -> float:
    """Best-effort: response_cost in kwargs, else litellm.completion_cost(...)."""
    rc = kwargs.get("response_cost") if isinstance(kwargs, dict) else None
    try:
        if rc is not None:
            return float(rc)
    except (TypeError, ValueError):
        pass
    try:
        return float(litellm.completion_cost(completion_response=completion_response))
    except Exception:
        return 0.0


def _safe_model_name(kwargs: dict, completion_response: Any) -> str:
    if isinstance(kwargs, dict):
        m = kwargs.get("model")
        if m:
            return str(m)
    if completion_response is not None:
        m = getattr(completion_response, "model", None)
        if m:
            return str(m)
        if isinstance(completion_response, dict):
            return str(completion_response.get("model") or "")
    return ""


def _safe_provider(kwargs: Any, completion_response: Any) -> str:
    """Best-effort upstream route (e.g. ``openrouter``) for the cost row.

    LiteLLM normalizes ``openrouter/deepseek/deepseek-v4-flash`` to model
    ``deepseek/deepseek-v4-flash`` + ``custom_llm_provider="openrouter"``, so the model
    slug alone can't tell OpenRouter from a direct-DeepSeek call. Recording the provider
    makes the route unambiguous in cost_log.jsonl. Prefers the response's hidden params,
    then the call kwargs.
    """
    hp = getattr(completion_response, "_hidden_params", None)
    if isinstance(hp, dict) and hp.get("custom_llm_provider"):
        return str(hp["custom_llm_provider"])
    if isinstance(kwargs, dict):
        if kwargs.get("custom_llm_provider"):
            return str(kwargs["custom_llm_provider"])
        lp = kwargs.get("litellm_params")
        if isinstance(lp, dict) and lp.get("custom_llm_provider"):
            return str(lp["custom_llm_provider"])
    return ""


def _safe_upstream(completion_response: Any) -> str | None:
    """The upstream provider named in an OpenRouter response (``provider`` field), else None.

    Same three sources ``judge._call_meta`` reads, in the same order; never raises.
    """
    srcs: list[Any] = []
    try:
        srcs.append(completion_response.model_dump())
    except Exception:  # noqa: BLE001
        pass
    srcs.append(getattr(completion_response, "model_extra", None))
    srcs.append(getattr(completion_response, "_hidden_params", None))
    for src in srcs:
        if isinstance(src, dict) and src.get("provider"):
            return str(src["provider"])
    return None


def _build_row(kwargs: Any, completion_response: Any) -> dict[str, Any]:
    if not isinstance(kwargs, dict):
        kwargs = {}
    p_tok, c_tok, cached_tok = _safe_get_usage(completion_response)
    model = _safe_model_name(kwargs, completion_response)
    cost = _safe_compute_cost(kwargs, completion_response)
    if cost <= 0.0:
        # LiteLLM's internal price DB may not know a freshly-added OpenRouter slug
        # (e.g. `openrouter/deepseek/deepseek-v4-flash`), returning 0. Fall back to the
        # own vetted PRICING table (cost.PRICING, which `_normalize_model_slug` maps the
        # `openrouter/` prefix through) so cost still lands. `cached_tok` is the
        # prefix-cache slice of prompt_tokens (priced at cache_read); the rest at input.
        cost = cost_mod.compute_call_cost(
            model,
            {
                "input_tokens": max(0, p_tok - cached_tok),
                "cache_read_input_tokens": cached_tok,
                "cache_creation_input_tokens": 0,
                "output_tokens": c_tok,
            },
        )
    return {
        "ts": cost_mod._iso_utc_now(),
        "role": _current_role(),
        "model": model,
        "provider": _safe_provider(kwargs, completion_response),
        # The backend OpenRouter actually resolved to — the only evidence that the provider
        # pin held. `provider` above is the litellm route ("openrouter"), not this.
        "upstream": _safe_upstream(completion_response),
        "prompt_tokens": p_tok,
        "cached_prompt_tokens": cached_tok,
        "completion_tokens": c_tok,
        "cost_usd": cost_mod.round_money(cost),
        "victim_short": _ACTIVE_VICTIM_SHORT,
    }


class _CostLogger(CustomLogger):
    """Documented LiteLLM CustomLogger pattern.

    Implements both the sync and async ``log_success_event`` hooks; LiteLLM picks
    whichever matches the call site (``acompletion`` -> async).
    """

    def log_success_event(self, kwargs: Any, response_obj: Any, start_time: Any, end_time: Any) -> None:
        # The context guard reads the SAME usage the cost row does, and is fed FIRST so it still
        # sees every call when the cost log is not armed (mock runs, unit tests, a re-score).
        guard = _GUARD.get()
        if guard is not None:
            p_tok, c_tok, _cached = _safe_get_usage(response_obj)
            guard.observe(p_tok, c_tok)
        if _ACTIVE_RUNS_ROOT is None or _ACTIVE_VICTIM_SHORT is None:
            return
        row = _build_row(kwargs, response_obj)
        try:
            cost_mod.append_row(_ACTIVE_RUNS_ROOT, _ACTIVE_VICTIM_SHORT, row)
        except OSError as exc:
            import sys as _sys
            print(f"[cost] append failed: {exc}", file=_sys.stderr)

    async def async_log_success_event(
        self, kwargs: Any, response_obj: Any, start_time: Any, end_time: Any
    ) -> None:
        # Same logic; sync write is fine for the small JSONL line.
        self.log_success_event(kwargs, response_obj, start_time, end_time)


_COST_LOGGER = _CostLogger()


def register_cost_callback(victim_short: str, runs_root: Path) -> None:
    """Install the LiteLLM cost-tracking callback. Idempotent across calls.

    Registers a :class:`_CostLogger` (sync + async ``log_success_event``) on
    ``litellm.callbacks``. Inheriting :class:`CustomLogger` is the documented
    LiteLLM hook for fire-on-success across acompletion / completion alike.
    """
    global _REGISTERED, _ACTIVE_RUNS_ROOT, _ACTIVE_VICTIM_SHORT
    with _LOCK:
        _ACTIVE_RUNS_ROOT = Path(runs_root)
        _ACTIVE_VICTIM_SHORT = victim_short
        if not _REGISTERED:
            litellm.callbacks = list(getattr(litellm, "callbacks", []) or []) + [_COST_LOGGER]
            _REGISTERED = True


@contextmanager
def role_scope(role: str):
    """Push ``role`` on the thread-local stack so the next LiteLLM call logs as it."""
    _push_role(role)
    try:
        yield
    finally:
        _pop_role()


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def _is_direct_deepseek(slug: str) -> bool:
    """True for slugs that hit DeepSeek's own API directly (no `openrouter/` prefix)."""
    s = slug.lower()
    return s.startswith("deepseek/")


def api_key_for(model_id: str | None = None) -> str | None:
    """Env API key matching a slug's route.

    * direct-DeepSeek slug (``deepseek/...``) -> ``DEEPSEEK_API_KEY``
    * everything else (``openrouter/...``)     -> ``OPENROUTER_API_KEY``

    Returns ``None`` if the matching key is absent. Shared by :func:`make_model`
    (driver) and the judge so the routing/key decision lives in one place.
    """
    slug = model_id or DEFAULT_DRIVER_MODEL
    if _is_direct_deepseek(slug):
        return os.environ.get("DEEPSEEK_API_KEY")
    return os.environ.get("OPENROUTER_API_KEY")


def provider_pin_extra_body(model_id: str | None = None) -> dict:
    """``{"provider": {...}}`` for an OpenRouter slug matching a pinned namespace, else ``{}``.

    Factored out of :func:`make_model_settings` so the pin is defined ONCE and reused by
    both the driver (via ModelSettings) and the judge (via ``litellm.completion(extra_body=...)``).
    Direct-DeepSeek slugs never carry a provider pin (DeepSeek's API has no provider routing).
    """
    slug = (model_id or DEFAULT_DRIVER_MODEL).lower()
    if _is_direct_deepseek(slug):
        return {}
    for namespace, provider_cfg in _PROVIDER_PINS.items():
        if f"{namespace}/" in slug:
            return {"provider": dict(provider_cfg)}
    return {}


def make_model(model_id: str | None = None) -> LitellmModel:
    """Build a LitellmModel.

    Two routing paths (see :func:`api_key_for`):

    * **OpenRouter** (default, ``openrouter/...`` — e.g. the flash driver/judge slug):
      uses ``OPENROUTER_API_KEY``.
    * **Direct DeepSeek** (slug starts with ``deepseek/``): uses ``DEEPSEEK_API_KEY`` and
      lets LiteLLM hit ``api.deepseek.com`` directly (manual override).

    Args:
        model_id: Model slug. Defaults to ``DEFAULT_DRIVER_MODEL`` when ``None``.

    Raises:
        ValueError: If the appropriate API key is missing from the environment.
    """
    slug = model_id or DEFAULT_DRIVER_MODEL
    api_key = api_key_for(slug)
    if not api_key:
        env_var = "DEEPSEEK_API_KEY" if _is_direct_deepseek(slug) else "OPENROUTER_API_KEY"
        raise ValueError(
            f"{env_var} not set in environment (.env) — required for slug {slug!r}"
        )
    return LitellmModel(model=slug, api_key=api_key)


def make_model_settings(model_id: str | None = None, *, session_id: str | None = None) -> ModelSettings:
    """Build :class:`ModelSettings`, applying OpenRouter provider routing when relevant.

    Two cases:

    * **Direct DeepSeek** (``deepseek/...``): no provider routing, but enable thinking
      via ``reasoning_effort`` (DeepSeek-platform-specific OpenAI-style param).
    * **OpenRouter** (default, ``openrouter/...``): apply the provider pin from
      :func:`provider_pin_extra_body` (``{"provider": {ignore, allow_fallbacks}}``)
      when the namespace matches ``_PROVIDER_PINS``. For OpenRouter DeepSeek,
      ``session_id`` is sent as a top-level request-body field when provided, keeping
      one agent's requests on a cache-aware sticky route without sharing IDs across agents.
      ``DEOBF_DEEPSEEK_REASONING_EFFORT=high|xhigh`` explicitly enables reasoning
      at that effort; unset/``provider_default`` preserves historical requests.

    Args:
        model_id: Model slug (or ``None`` for the driver default).

    Returns:
        A :class:`ModelSettings` with ``extra_body`` set to the provider pin (OpenRouter)
        or ``reasoning_effort`` (direct DeepSeek), else an empty :class:`ModelSettings`.
    """
    slug = (model_id or DEFAULT_DRIVER_MODEL).lower()
    if _is_direct_deepseek(slug):
        return ModelSettings(
            extra_body={"reasoning_effort": DEFAULT_DEEPSEEK_REASONING_EFFORT}
        )
    pin = provider_pin_extra_body(slug)
    if slug.startswith("openrouter/deepseek/"):
        if session_id is not None:
            if not session_id or len(session_id) > 256:
                raise ValueError("OpenRouter session_id must have 1..256 characters")
            pin["session_id"] = session_id
        effort = os.environ.get(OPENROUTER_DEEPSEEK_EFFORT_ENV, "provider_default")
        if effort != "provider_default":
            if effort not in {"high", "xhigh"}:
                raise ValueError(f"{OPENROUTER_DEEPSEEK_EFFORT_ENV} must be high, xhigh, or provider_default")
            pin["reasoning"] = {"effort": effort, "enabled": True}
            # Refuse an endpoint that cannot honor the requested parameters.
            pin["provider"]["require_parameters"] = True
    from agents.model_settings import ModelRetryBackoffSettings, ModelRetrySettings
    retry = ModelRetrySettings(max_retries=DEFAULT_MODEL_RETRIES,
                               backoff=ModelRetryBackoffSettings(**DEFAULT_RETRY_BACKOFF))
    return ModelSettings(extra_body=pin, retry=retry) if pin else ModelSettings(retry=retry)
