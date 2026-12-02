"""Victim identification: a free-form agent decides what to ask.

There is no probe set and no fixed pairing: an agent gets a brief, a query budget, and one tool that
talks to any candidate of the panel — with or without the image, in a fresh conversation or by
continuing one it already started — and decides for itself what to ask, how to allocate its budget
across the panel, and when it has seen enough.

It answers the question *which model was this adversarial image optimized against?* with a
distribution over the candidates plus ``none``, and runs BLIND (no real model names reach the agent).
The no-image controls are not handed to the agent; it has to decide to buy them.
"""
from __future__ import annotations
