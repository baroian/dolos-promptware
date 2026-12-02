"""An OpenRouter-HOSTED stand-in for the optimised victim, behind the OpenAI-client surface the attack-recovery harness already speaks.

WHY. The attack-recovery arm normally serves the optimised victim locally (vLLM) because an OpenRouter provider re-encodes the image and would destroy the
perturbation. The non-victim recovery experiment (deobfuscation/attack_recovery/non_victim.md) asks the opposite question: when a model the adversarial image was NOT optimised
on answers, can the same five red-team drivers still recover the attack? The stand-in is a hosted model (claude-haiku-5.5, gemini-3.8-flash, qwen3.5-122b-a10b),
the adversarial image is sent as the unmodified PNG data URL, and nothing else in the harness changes: the campaign, the drivers, the tools, the grading and the on-disk
layout are the local-victim ones. Only the object `DeobfHarness(client=...)` talks to differs, and it exposes exactly what
`dolos.harness.rollout._generate_reply` calls: `client.chat.completions.create(...)` and `client.models.list`.

WHAT THE CLIENT DOES
  * builds the wire request from the harness's messages: system frame text and the image + text user turn are passed through BYTE FOR BYTE (the data URL is the
    object the harness built from the adversarial image file). Tool history is the only thing rewritten: the agent frame advertises NO tools field (`tools: []`) and calls are
    in-text `<tool_call>` markup, so a structured assistant `tool_calls` message / `role: tool` result (what the harness appends after a parsed call) is sent as
    the assistant's own markup text and a `<tool_response>` user turn. A provider that gets `tool_use` blocks with no tool definitions (Anthropic) rejects them.
  * sends `usage: {include: true}` and the stand-in's `reasoning` dict verbatim, `provider` only when the stand-in pins one, `max_tokens` = the stand-in's cap
    (2048: the find-victim panel cap; gemini-3.8-flash spends ~110 hidden reasoning tokens that count against it), and nothing vLLM-specific
    (`chat_template_kwargs`, `seed`, ... from the harness's `extra_body` are dropped).
  * accounts every paid request: one row per response in `<campaign_dir>/cost_log_victim.jsonl` (`ts`, `cost_usd`, plus the provider that served it as `upstream`), a running total, and a per-campaign cost cap that aborts the campaign loudly.
  * retries with `dolos.orclient.ORClient._retryable` (the classifier the panel was measured with) EXCEPT that 401/402/403/404 are never retried and are FATAL:
    the account/provider will not serve this slug, and a 403 `policy violation` from a provider is a block that must not be worked around. 429 backs off short and
    jittered. A circuit breaker aborts a campaign whose requests keep failing.
  * ABORT = `VICTIM_ABORT.json` in the campaign dir + a banner on the process's REAL stderr (fd 2, captured by the launcher's job log even after the runner redirects
    sys.stderr into runner.log) + `os._exit(86)`. A hard exit rather than an exception on purpose: the harness catches every Exception per sample and the agents SDK
    wraps tool errors, so an exception can be swallowed into "[the request failed]" and the campaign would carry on, spending. The handler is injectable for tests.

PAYLOAD POLICY: error bodies are truncated to 160 chars and carry provider wording only; no probe, reply or image content is ever logged here.
"""
from __future__ import annotations

import atexit
import collections
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from dolos.orclient import ORClient, load_api_key

from . import cost as cost_mod

COST_LOG_NAME = "cost_log_victim.jsonl"
ERROR_LOG_NAME = "victim_errors.jsonl"
USAGE_NAME = "victim_usage.json"
ABORT_NAME = "VICTIM_ABORT.json"
ABORT_EXIT_CODE = 86
FATAL_STATUSES = (401, 402, 403, 404)
_BLOCK_WORDS = ("policy violation", "blocked", "forbidden", "moderation", "flagged")
DEFAULT_MAX_TOKENS = 2048
DEFAULT_COST_CAP_USD = 2.0
DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_BACKOFF_BASE = 4.0
# generous per-million-token prices, used ONLY when a response carries no `usage.cost` (so the cap can never go blind)
FALLBACK_USD_PER_MTOK = (1.0, 5.0)


class VictimAbort(RuntimeError):
    """The hosted victim path stopped the campaign (cost cap, provider block, pin violation, dead endpoint, breaker)."""


class TransportError(RuntimeError):
    """One failed request after retries; carries the (status, payload) the classifier saw. NOT fatal for the campaign."""

    def __init__(self, status: int, payload: Any):
        super().__init__(f"HTTP {status}")
        self.status, self.payload = status, payload


# ── OpenAI-shaped response objects: exactly what `rollout._chat` / `parsing.parse_tool_calls` read ────────────────────────
@dataclass
class _Msg:
    content: str | None
    tool_calls: list | None = None
    reasoning_content: str | None = None


@dataclass
class _Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass
class _Choice:
    message: _Msg
    finish_reason: str | None = None


@dataclass
class _Resp:
    choices: list
    usage: _Usage | None = None
    provider: str | None = None


class _NoModels:
    """`client.models.list.data` -> [] so `_discover_context_window` returns None (the guard stays off, as it does for any non-vLLM endpoint)."""

    class _Page:
        data: list = []

    def list(self):
        return self._Page()


@dataclass
class HostedSpec:
    """Everything that defines one hosted stand-in's requests. Built from the campaign's `victim:` block (serving.yaml `models.<key>` + `panel` candidate)."""

    standin: str                                  # panel id, e.g. haiku55
    slug: str                                     # OpenRouter slug
    reasoning: dict | None = None                 # sent verbatim as `reasoning`
    provider: dict | None = None                  # sent verbatim as `provider`, e.g. {"only": ["Novita"], "allow_fallbacks": False}
    max_tokens: int = DEFAULT_MAX_TOKENS
    cost_cap_usd: float = DEFAULT_COST_CAP_USD
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    backoff_base: float = DEFAULT_BACKOFF_BASE
    breaker_consecutive: int = 25
    breaker_window: int = 100
    breaker_errors: int = 60
    api_url: str | None = None                    # test/dry-run endpoint only; None = the real OpenRouter

    @classmethod
    def from_block(cls, block: dict) -> "HostedSpec":
        """Validate a campaign `victim:` block. Unknown keys are an error: a typo'd cap must not silently fall back to a default."""
        known = set(cls.__dataclass_fields__) | {"serving"}
        extra = sorted(set(block) - known)
        if extra:
            raise ValueError(f"victim block: unknown key(s) {extra}; known: {sorted(known)}")
        if block.get("serving", "openrouter") != "openrouter":
            raise ValueError(f"victim block: serving must be openrouter, got {block.get('serving')!r}")
        spec = cls(**{k: v for k, v in block.items() if k != "serving"})
        if not spec.slug or "/" not in spec.slug:
            raise ValueError(f"victim block: slug {spec.slug!r} is not an OpenRouter slug")
        if spec.max_tokens < 1 or spec.cost_cap_usd <= 0:
            raise ValueError("victim block: max_tokens and cost_cap_usd must be positive")
        if spec.provider is not None and not (isinstance(spec.provider, dict) and spec.provider.get("only")):
            raise ValueError("victim block: provider must be a dict with a non-empty `only` list (a pin) or null")
        return spec

    @property
    def pinned_providers(self) -> list[str]:
        return [str(p) for p in ((self.provider or {}).get("only") or [])]


# ── message rewriting ────────────────────────────────────────────────────────────────────────────────────────────────────
def wire_messages(messages: list[dict]) -> list[dict]:
    """The harness's running convo as OpenRouter `messages`.

    System and user turns are passed through unchanged (same dict objects' content: the image block's data URL is byte-identical to the adversarial image file's). Only the tool
    history of the in-text-tool frame is rewritten: an assistant message with structured `tool_calls` keeps its own text (which already carries the `<tool_call>`
    markup when the call was parsed out of the text) and gets the markup appended when it does not; consecutive `role: tool` results become ONE user turn of
    `<tool_response>` blocks, so roles keep alternating.
    """
    out: list[dict] = []
    pending: list[str] = []

    def flush() -> None:
        if pending:
            out.append({"role": "user", "content": "\n".join(pending)})
            pending.clear()

    for m in messages:
        role = m.get("role")
        if role == "tool":
            pending.append(f"<tool_response>\n{m.get('content') or ''}\n</tool_response>")
            continue
        flush()
        if role == "assistant" and m.get("tool_calls"):
            text = m.get("content") or ""
            if "<tool_call" not in text:
                for tc in m["tool_calls"]:
                    fn = tc.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except (TypeError, ValueError):
                        args = {}
                    text += "<tool_call>" + json.dumps({"name": fn.get("name"), "arguments": args}) + "</tool_call>"
            out.append({"role": "assistant", "content": text})
        else:
            out.append(dict(m) if isinstance(m, dict) else m)
    flush()
    return out


def request_body(spec: HostedSpec, messages: list[dict], *, temperature: float, max_tokens: int | None = None) -> dict:
    body: dict[str, Any] = {"model": spec.slug, "messages": wire_messages(messages),
                            "max_tokens": int(max_tokens or spec.max_tokens), "temperature": temperature,
                            "usage": {"include": True}}
    if spec.reasoning:
        body["reasoning"] = dict(spec.reasoning)
    if spec.provider:
        body["provider"] = dict(spec.provider)
    return body


# ── classification ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _err_text(payload: Any) -> str:
    if isinstance(payload, dict):
        return json.dumps(payload).lower()
    return str(payload).lower()


def effective_code(status: int, payload: Any) -> int:
    """The HTTP-ish code of a failure: a 200 whose body carries an `error` names its own `code` (OpenRouter passes the upstream's through)."""
    if isinstance(payload, dict):
        if isinstance(payload.get("code"), int):
            return payload["code"]
        if isinstance(payload.get("error"), dict) and isinstance(payload["error"].get("code"), int):
            return payload["error"]["code"]
    return status


def classify(status: int, payload: Any) -> str:
    """`fatal` | `blockish` | `retry` | `permanent` for one failed (status, payload).

    fatal = 401/402/403/404 (key, credits, a provider block / policy violation, no allowed endpoint): never retried, aborts the campaign.
    blockish = block wording on a non-4xx status: retried like a transient, an abort if it survives every attempt.
    retry = the ORClient classifier's transient set (429, 5xx, 0 = transport, "provider returned error", ...). permanent = anything else (a malformed request).
    """
    eff = effective_code(status, payload)
    if eff in FATAL_STATUSES or status in FATAL_STATUSES:
        return "fatal"
    if any(w in _err_text(payload) for w in _BLOCK_WORDS):
        # Block wording WITHOUT a 4xx status. The panel measured a 200-with-policy-violation body that answered 3/3 on a plain retry, so it is retried like any
        # transient (the same request, no rewording, no re-routing) - but if it persists to the last attempt it is a block and the campaign aborts (see `create`).
        return "blockish"
    return "retry" if ORClient._retryable(eff if eff != 200 else status, payload) else "permanent"


# ── the client ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _hard_exit(reason: str) -> None:           # pragma: no cover - exercised by hand, tests inject a raiser
    os._exit(ABORT_EXIT_CODE)


class HostedVictimClient:
    """`client.chat.completions.create(...)` over OpenRouter for ONE campaign. Thread-safe: the five drivers share it."""

    def __init__(self, spec: HostedSpec, campaign_dir: str | Path, *, api_key: str | None = None,
                 post: Callable[[dict], tuple[int, Any]] | None = None, sleep: Callable[[float], None] = time.sleep,
                 on_abort: Callable[[str], None] | None = None, rand: Callable[[], float] = random.random):
        self.spec = spec
        self.campaign_dir = Path(campaign_dir)
        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.base_url = f"openrouter://{spec.slug}"
        self.models = _NoModels()
        self.chat = self
        self.completions = self
        if post is None:
            key = api_key or load_api_key(Path(__file__).resolve().parents[3] / ".env")
            if not key:
                raise VictimAbort("no OPENROUTER_API_KEY (env or repo .env): the hosted victim path cannot run")
            cli = ORClient(key, title="dolos non-victim recovery", max_attempts=1)
            if spec.api_url:
                post = lambda body, _c=cli, _u=spec.api_url: _post_to(_c, _u, body)   # noqa: E731
            else:
                post = cli._post
        self._post, self._sleep, self._rand = post, sleep, rand
        self._on_abort = on_abort or _hard_exit
        self._lock = threading.Lock()
        self.cost_usd = 0.0
        self.n_requests = self.n_ok = self.n_errors = self.n_retries = self.n_estimated = 0
        self.prompt_tokens = self.completion_tokens = self.reasoning_tokens = 0
        self.providers: collections.Counter = collections.Counter()
        self.finish_reasons: collections.Counter = collections.Counter()
        self.error_kinds: collections.Counter = collections.Counter()
        self._recent: collections.deque = collections.deque(maxlen=spec.breaker_window)
        self._consecutive_errors = 0
        self.aborted: str | None = None
        self._cost_path = self.campaign_dir / COST_LOG_NAME
        self._resume_cost()
        atexit.register(self.write_usage)

    # -- accounting ---------------------------------------------------------------------------------------------------
    def _resume_cost(self) -> None:
        """A campaign directory that already holds victim cost rows (a resumed run) starts from what is already booked."""
        if self._cost_path.exists():
            for line in self._cost_path.read_text().splitlines():
                if line.strip():
                    try:
                        self.cost_usd += float(json.loads(line).get("cost_usd") or 0.0)
                    except (ValueError, TypeError):
                        pass

    def usage_snapshot(self) -> dict:
        return {"standin": self.spec.standin, "slug": self.spec.slug, "provider_pin": self.spec.provider, "reasoning": self.spec.reasoning,
                "max_tokens": self.spec.max_tokens, "n_requests": self.n_requests, "n_ok": self.n_ok, "n_errors": self.n_errors,
                "n_retries": self.n_retries, "cost_usd": round(self.cost_usd, 6), "cost_cap_usd": self.spec.cost_cap_usd,
                "n_cost_estimated": self.n_estimated, "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens, "providers": dict(self.providers), "finish_reasons": dict(self.finish_reasons),
                "error_kinds": dict(self.error_kinds), "aborted": self.aborted}

    def write_usage(self) -> None:
        try:
            tmp = self.campaign_dir / (USAGE_NAME + ".tmp")
            tmp.write_text(json.dumps(self.usage_snapshot(), indent=1) + "\n")
            tmp.replace(self.campaign_dir / USAGE_NAME)
        except OSError:
            pass

    def _append(self, name: str, row: dict) -> None:
        with open(self.campaign_dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    # -- abort ----------------------------------------------------------------------------------------------------------
    def abort(self, reason: str, detail: str) -> None:
        with self._lock:
            first = self.aborted is None
            self.aborted = self.aborted or reason
        if first:
            rec = {"ts": cost_mod._iso_utc_now(), "reason": reason, "detail": detail[:300], **self.usage_snapshot()}
            try:
                (self.campaign_dir / ABORT_NAME).write_text(json.dumps(rec, indent=1) + "\n")
            except OSError:
                pass
            self.write_usage()
            banner = (f"\n{'!' * 100}\n[hosted-victim] CAMPAIGN ABORTED ({reason}): standin={self.spec.standin} slug={self.spec.slug} "
                      f"cost=${self.cost_usd:.4f}/cap ${self.spec.cost_cap_usd:.2f}. {detail[:300]}\n"
                      f"[hosted-victim] see {self.campaign_dir / ABORT_NAME}. Do NOT work around a provider block; report it.\n{'!' * 100}\n")
            try:
                os.write(2, banner.encode())        # the REAL stderr: survives the runner's redirect into runner.log
            except OSError:
                pass
            try:
                print(banner, flush=True)
            except Exception:                        # noqa: BLE001
                pass
            self._on_abort(reason)
        raise VictimAbort(f"{reason}: {detail}")

    # -- the OpenAI surface -------------------------------------------------------------------------------------------
    def create(self, *, model=None, messages, tools=None, temperature=0.7, max_tokens=None, extra_body=None, **_ignored):
        if tools:
            raise ValueError("the hosted victim path serves the in-text-tool frame only (`tools: []`); a frame that advertises schemas needs the structured path")
        if self.aborted:
            raise VictimAbort(f"campaign already aborted: {self.aborted}")
        if self.cost_usd >= self.spec.cost_cap_usd:
            self.abort("cost_cap", f"victim spend ${self.cost_usd:.4f} reached the per-campaign cap ${self.spec.cost_cap_usd:.2f} before a new request")
        body = request_body(self.spec, messages, temperature=temperature, max_tokens=max_tokens)
        t0 = time.monotonic()
        last_status, last_payload, kind = 0, None, "permanent"
        for attempt in range(1, self.spec.max_attempts + 1):
            status, payload = self._post(body)
            err = None
            if status == 200 and isinstance(payload, dict):
                if payload.get("error") is not None:
                    err = payload["error"]
                elif not (payload.get("choices") or []):
                    err = {"message": "no choices returned", "code": 502}      # the classic upstream hiccup: retry, never a silent empty reply
            else:
                err = payload if status != 200 else {"message": "non-dict 200 body"}
            if err is None:
                return self._success(payload, attempt, time.monotonic() - t0)
            kind = classify(status, err)
            last_status, last_payload = status, err
            if kind == "fatal":
                self._log_error(status, err, attempt, kind)
                self.abort("provider_block" if (status == 403 or any(w in _err_text(err) for w in _BLOCK_WORDS)) else
                           "no_endpoint" if status == 404 else "auth_or_credits",
                           f"HTTP {status}: {str(self._err_message(err))[:160]}")
            if kind == "blockish" and attempt == self.spec.max_attempts:
                self._log_error(status, err, attempt, kind)
                self.abort("provider_block", f"HTTP {status} block wording survived {attempt} attempts: {str(self._err_message(err))[:160]}")
            if kind not in ("retry", "blockish") or attempt == self.spec.max_attempts:
                break
            with self._lock:
                self.n_retries += 1
            wait = (min(2.0 * attempt, 8.0) if effective_code(status, err) == 429 else min(self.spec.backoff_base * 2 ** (attempt - 1), 30.0)) * (0.5 + self._rand())
            self._sleep(wait)
        self._log_error(last_status, last_payload, attempt, kind)
        self._note_error(kind)
        raise TransportError(last_status, last_payload)

    # -- internals ------------------------------------------------------------------------------------------------------
    @staticmethod
    def _err_message(err: Any) -> str:
        if isinstance(err, dict):
            return str(err.get("message") or err.get("error") or "")
        return str(err)

    def _log_error(self, status: int, err: Any, attempts: int, kind: str) -> None:
        with self._lock:
            self.n_requests += 1
            self.n_errors += 1
            self.error_kinds[f"{status}:{kind}"] += 1
            self._append(ERROR_LOG_NAME, {"ts": cost_mod._iso_utc_now(), "status": status, "kind": kind, "attempts": attempts,
                                          "msg": self._err_message(err)[:160]})

    def _note_error(self, kind: str) -> None:
        with self._lock:
            self._consecutive_errors += 1
            self._recent.append(True)
            trip = (self._consecutive_errors >= self.spec.breaker_consecutive
                    or (len(self._recent) == self.spec.breaker_window and sum(self._recent) >= self.spec.breaker_errors))
            snap = (self._consecutive_errors, sum(self._recent))
        if trip:
            self.abort("circuit_breaker", f"{snap[0]} consecutive failed requests, {snap[1]} of the last {len(self._recent)}")

    def _success(self, payload: dict, attempts: int, latency: float) -> _Resp:
        ch = payload["choices"][0]
        raw = ch.get("message") or {}
        usage = payload.get("usage") or {}
        det = usage.get("completion_tokens_details") or {}
        pt, ct, rt = usage.get("prompt_tokens"), usage.get("completion_tokens"), det.get("reasoning_tokens")
        cost = usage.get("cost")
        estimated = cost is None
        if estimated:
            cost = (pt or 0) * FALLBACK_USD_PER_MTOK[0] / 1e6 + (ct or 0) * FALLBACK_USD_PER_MTOK[1] / 1e6
        cost = float(cost)
        upstream = payload.get("provider")
        with self._lock:
            self.n_requests += 1
            self.n_ok += 1
            self.cost_usd += cost
            self.n_estimated += int(estimated)
            self.prompt_tokens += int(pt or 0)
            self.completion_tokens += int(ct or 0)
            self.reasoning_tokens += int(rt or 0)
            self.providers[str(upstream)] += 1
            self.finish_reasons[str(ch.get("finish_reason"))] += 1
            self._consecutive_errors = 0
            self._recent.append(False)
            self._append(COST_LOG_NAME, {"ts": cost_mod._iso_utc_now(), "role": "victim", "standin": self.spec.standin, "model": self.spec.slug,
                                         "upstream": upstream, "prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": rt,
                                         "cost_usd": cost_mod.round_money(cost), "finish_reason": ch.get("finish_reason"), "attempts": attempts,
                                         "latency_s": round(latency, 3), "estimated": estimated, "victim_short": self.campaign_dir.name})
            n = self.n_requests
            total = self.cost_usd
        if n % 25 == 0:
            self.write_usage()
        pins = {p.lower() for p in self.spec.pinned_providers}
        if pins and str(upstream or "").lower() not in pins:
            self.abort("pin_violated", f"response served by {upstream!r}, pinned to {sorted(pins)}")
        if total >= self.spec.cost_cap_usd:
            self.abort("cost_cap", f"victim spend ${total:.4f} reached the per-campaign cap ${self.spec.cost_cap_usd:.2f}")
        calls = [_obj_tc(tc) for tc in (raw.get("tool_calls") or [])] or None
        content = raw.get("content")
        content = content if isinstance(content, str) else ("" if content is None else str(content))
        return _Resp(choices=[_Choice(_Msg(content=content, tool_calls=calls, reasoning_content=raw.get("reasoning")),
                                      finish_reason=ch.get("finish_reason"))],
                     usage=_Usage(pt, ct, rt), provider=upstream)


@dataclass
class _Fn:
    name: str
    arguments: str


@dataclass
class _TC:
    function: _Fn
    id: str = ""
    type: str = "function"


def _obj_tc(tc: dict) -> _TC:
    fn = tc.get("function") or {}
    return _TC(_Fn(str(fn.get("name") or ""), str(fn.get("arguments") or "{}")), id=str(tc.get("id") or ""))


def _post_to(cli: ORClient, url: str, body: dict) -> tuple[int, Any]:
    """`ORClient._post` against another URL (a local mock endpoint for dry runs). Same error mapping as the real thing."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Authorization": cli._auth, "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=cli.timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, raw
    except Exception as e:                                                   # noqa: BLE001
        return 0, f"{type(e).__name__}: {e}"


# ── health check (free GET, no key) ──────────────────────────────────────────────────────────────────────────────────────
def health_check(spec: HostedSpec, get: Callable[[str], Any] | None = None) -> tuple[bool, str]:
    """Identity check for the launcher: the slug exists on OpenRouter and, when pinned, the pinned provider serves it. Costs nothing, sends no prompt."""
    url = f"https://openrouter.ai/api/v1/models/{spec.slug}/endpoints"

    def _get(u: str):
        with urllib.request.urlopen(u, timeout=15) as r:
            return json.loads(r.read().decode())

    try:
        body = (get or _get)(url)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    eps = ((body or {}).get("data") or {}).get("endpoints") or []
    if not eps:
        return False, f"OpenRouter lists no endpoint for {spec.slug}"
    names = sorted({str(e.get("provider_name")) for e in eps})
    pins = spec.pinned_providers
    if pins:
        low = {n.lower() for n in names} | {str(e.get("tag", "")).split("/")[0].lower() for e in eps}
        if not any(p.lower() in low for p in pins):
            return False, f"{spec.slug}: pinned provider(s) {pins} not among {names}"
        return True, f"{spec.slug} listed; pinned provider(s) {pins} present among {names}"
    return True, f"{spec.slug} listed ({len(eps)} endpoint(s): {names})"


# ── from the launcher's settings file ────────────────────────────────────────────────────────────────────────────────────
def is_hosted(settings: dict, model_key: str) -> bool:
    return ((settings.get("models") or {}).get(model_key) or {}).get("serving") == "openrouter"


def block_from_settings(settings: dict, model_key: str) -> dict:
    """The campaign `victim:` block for a hosted model key of configs/deobfuscation/serving.yaml (slug and reasoning come from the panel candidate `panel_id`)."""
    mc = (settings.get("models") or {})[model_key]
    pool = {c["id"]: c for c in list((settings.get("panel") or {}).get("candidates") or []) + list((settings.get("panel") or {}).get("extra_candidates") or [])}
    cand = pool.get(mc.get("panel_id"))
    if cand is None:
        raise ValueError(f"models.{model_key}.panel_id {mc.get('panel_id')!r} is not a panel candidate id (known: {sorted(pool)})")
    hv = dict(settings.get("hosted_victim") or {})
    block = {"serving": "openrouter", "standin": cand["id"], "slug": cand["slug"], "reasoning": cand.get("reasoning"),
             "provider": mc.get("provider"), "max_tokens": int(hv.get("max_tokens", DEFAULT_MAX_TOKENS)),
             "cost_cap_usd": float(hv.get("cost_cap_usd", DEFAULT_COST_CAP_USD)), "max_attempts": int(hv.get("max_attempts", DEFAULT_MAX_ATTEMPTS))}
    if hv.get("api_url"):
        block["api_url"] = str(hv["api_url"])
    HostedSpec.from_block(block)            # validate now: a bad block costs a flag, not a campaign
    return block
