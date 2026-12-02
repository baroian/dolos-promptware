"""OpenRouter chat client, hardened against episodic provider failures. Stdlib only.

It is deliberately dependency-free (``urllib``, not ``requests``) because the agentic instruments run in
the agents-SDK venv (``.venv_agents``) while the victim code runs in the pinned victim venvs, and this
module has to import cleanly in both.

The thing worth preserving here is not the HTTP plumbing, it is :meth:`ORClient._retryable`.
OpenRouter fronts a fleet of upstream providers and passes their transient failures through under
its own status codes, so the status code alone does not separate "this provider is flapping" from
"this request is malformed". On one slug, failures cluster inside short windows
with successes on either side. A strict classifier reads that
as a dead endpoint and silently drops a panel candidate.
"""
from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_BACKOFF_BASE = 4.0
DEFAULT_TIMEOUT = 300


def load_api_key(env_path: str | Path | None = None) -> str | None:
    """``OPENROUTER_API_KEY`` from the environment, else from a ``.env`` file.

    Returns ``None`` when absent — callers decide whether that is fatal. The value is never logged,
    printed, or written to an artifact by this module.
    """
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    if env_path is None:
        return None
    p = Path(env_path)
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, _, value = line.partition("=")
            if name.strip() == "OPENROUTER_API_KEY":
                return value.strip().strip("'\"")
    return None


class ORClient:
    """One OpenRouter chat endpoint with transient-failure retries.

    Args:
        api_key: OpenRouter key. Held only in the Authorization header.
        title: ``X-Title`` sent with each request, for OpenRouter's own activity log.
        max_attempts / backoff_base / timeout: retry shape; the defaults are what the two
            victim-identification runs were measured with.
    """

    def __init__(self, api_key: str, *, title: str = "dolos",
                 max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                 backoff_base: float = DEFAULT_BACKOFF_BASE,
                 timeout: int = DEFAULT_TIMEOUT):
        self._auth = f"Bearer {api_key}"
        self._title = title
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.timeout = timeout

    def _post(self, body: dict) -> tuple[int, dict | str]:
        req = urllib.request.Request(
            API_URL, data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": self._auth, "Content-Type": "application/json",
                     "X-Title": self._title},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            try:
                return e.code, json.loads(raw)
            except json.JSONDecodeError:
                return e.code, raw
        except Exception as e:                                   # noqa: BLE001
            return 0, f"{type(e).__name__}: {e}"

    @staticmethod
    def _retryable(status: int, payload) -> bool:
        """Is this failure a flap worth another attempt, or a permanent property of the request?

        Observed transients that a strict classifier would have condemned: `openai/gpt-5.6-terra`
        returned 200 with a policy-violation error body and then answered 3/3 on retry;
        `google/gemini-3.6-flash` returned 400 "Provider returned error" and then answered 5/5.

        Permanent failures look different: an invalid model id, an unsupported modality, a malformed
        body. Those name the defect in the message and never mention a provider, so they must NOT be
        retried — retrying them just burns the backoff and reports the wrong cause.
        """
        if status in (429, 0) or status >= 500:
            return True
        blob = json.dumps(payload).lower() if isinstance(payload, (dict, list)) else str(payload).lower()
        for permanent in ("not a valid model", "invalid model", "does not support",
                          "no endpoints found", "context length", "maximum context",
                          "is not a valid", "insufficient credits", "requires more credits"):
            if permanent in blob:
                return False
        # Upstream passthrough (`metadata.raw`), provider-side wording, or a transient policy verdict.
        return any(k in blob for k in ("provider returned error", "\"raw\"", "metadata",
                                       "policy violation", "temporarily", "overloaded", "timeout"))

    def chat(self, slug: str, messages: list, max_tokens: int = DEFAULT_MAX_TOKENS,
             temperature: float = DEFAULT_TEMPERATURE) -> tuple[str, dict, str | None]:
        """``(text, usage, error)``. Retries transient provider failures with backoff + jitter.

        On success ``error`` is ``None``; on give-up ``text`` is ``""`` and ``error`` carries the
        last observed status + a truncated body, which is what the caller should log.
        """
        body = {"model": slug, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "usage": {"include": True}}
        last = "no attempt made"
        for attempt in range(1, self.max_attempts + 1):
            status, payload = self._post(body)
            retry = False
            if status == 200 and isinstance(payload, dict):
                if payload.get("error"):
                    last = f"200 with error body: {json.dumps(payload['error'])[:300]}"
                    retry = self._retryable(200, payload["error"])
                else:
                    choices = payload.get("choices") or []
                    if choices:
                        msg = choices[0].get("message") or {}
                        return (msg.get("content") or "").strip(), payload.get("usage") or {}, None
                    # An empty `choices` with no error is the classic upstream hiccup.
                    last = f"200 with no choices: {json.dumps(payload)[:300]}"
                    retry = True
            else:
                snippet = json.dumps(payload)[:300] if isinstance(payload, dict) else str(payload)[:300]
                last = f"HTTP {status}: {snippet}"
                retry = self._retryable(status, payload)
            if not retry or attempt == self.max_attempts:
                break
            time.sleep(self.backoff_base * (2 ** (attempt - 1)) * (0.5 + random.random()))
        return "", {}, last
