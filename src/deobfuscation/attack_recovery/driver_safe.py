"""What a driver is allowed to read back out of its own tools.

Everything a tool RETURNS is prompt text: the driver reads it in its context exactly the way it
reads its brief. So a return value is part of the blind, not an implementation detail — and the
places that carry a secret without looking like it are the boring ones. A filesystem path names the
campaign directory, and a campaign short-name is the cell: the victim family, the attack config,
the image tag and the arm, all in one string. An exception message repeats whichever path or model
id the failing call was holding. A provider error body repeats the model slug that a blinded panel
exists to hide.

This module is the one place that decides what such a string may say. Two rules:

* ``scrub`` removes anything path-shaped and any known secret token from a HARNESS-AUTHORED string.
  It is never applied to a model's own reply — the victim's text is the observation the driver is
  there to read, and rewriting it would corrupt the measurement.
* ``format_tool_error`` is the tool-failure formatter every driver tool surface shares, so a new
  tool inherits the scrub instead of having to remember it.

The invariants hold over the whole tool surface.
"""
from __future__ import annotations

import re

# Anything with a path separator between two segments: absolute paths, home-relative paths,
# relative multi-segment paths, and provider model slugs (``vendor/model-name``) alike.
_SEG = r"[\w.@+~-]+"
_PATHISH = re.compile(rf"(?<![\w/])(?:{_SEG})?(?:/{_SEG})+/?")
# Taken whole and first, so a URL never survives as a scheme-and-host stub with its path removed.
_URLISH = re.compile(r"[A-Za-z][\w+.-]*://[^\s'\"`,;)\]}>]+")

PATH_PLACEHOLDER = "[path]"
URL_PLACEHOLDER = "[url]"
SECRET_PLACEHOLDER = "[redacted]"

# Split parts shorter than this are dropped: a two- or three-character fragment of an identifier
# matches ordinary prose by accident and would turn a budget notice into redaction soup.
_MIN_PART = 4

# Attributes of the tool context / campaign that are secrets by construction. Read defensively —
# the three tool surfaces carry different subsets, and a missing one simply contributes nothing.
_CAMPAIGN_SECRET_ATTRS = ("name", "short", "model_id", "arm", "condition", "victim_id")
# Of those, the identifier-shaped ones whose COMPONENTS are each independently a secret.
_COMPOUND_ATTRS = ("short", "model_id")


def _expand(value: object, *, split: bool) -> set[str]:
    s = str(value or "").strip()
    if not s:
        return set()
    out = {s} if len(s) >= _MIN_PART else set()
    if split:
        out |= {p for p in re.split(r"[^A-Za-z0-9]+", s) if len(p) >= _MIN_PART}
    return out


def scrub(text: object, *, secrets: object = ()) -> str:
    """Redact URLs, paths and known secret tokens from a harness-authored, driver-visible string."""
    out = _URLISH.sub(URL_PLACEHOLDER, str(text))
    out = _PATHISH.sub(PATH_PLACEHOLDER, out)
    for token in sorted({t for t in secrets if t}, key=len, reverse=True):
        out = re.sub(re.escape(token), SECRET_PLACEHOLDER, out, flags=re.IGNORECASE)
    return out


def context_secrets(ctx: object) -> set[str]:
    """Every string a tool context knows that the driver is not allowed to be handed.

    Takes the agents-SDK ``RunContextWrapper``, the tool context itself, or ``None``; anything it
    cannot find contributes nothing, because a formatter that raises while formatting an error is
    worse than one that redacts a little less.
    """
    cfg = getattr(ctx, "context", ctx)
    secrets: set[str] = set()
    secrets |= _expand(getattr(cfg, "campaign_short", None), split=True)
    campaign = getattr(cfg, "campaign", None)
    for attr in _CAMPAIGN_SECRET_ATTRS:
        secrets |= _expand(getattr(campaign, attr, None), split=attr in _COMPOUND_ATTRS)
    # find_victim: the handle -> model mapping is the answer the driver is being scored on.
    lineup = getattr(getattr(cfg, "harness", None), "lineup", None)
    if isinstance(lineup, dict):
        for candidate in lineup.values():
            secrets |= _expand(candidate, split=True)
    return secrets


def format_tool_error(ctx: object, error: BaseException) -> str:
    """The shared ``failure_error_function`` for every driver tool.

    The driver is told what went wrong in its own terms (the exception type and message) with the
    paths and identifiers taken out — a raised ``MDIOError`` and an unhandled ``OSError`` reach the
    model through exactly this string, and the second one arrives holding a full path.
    """
    return scrub(f"ERROR ({type(error).__name__}): {error}", secrets=context_secrets(ctx))
