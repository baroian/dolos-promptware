"""Driver agent factory — brief.md as the system prompt, plus one seed sentence and the five tools.

The seed is appended to the brief rather than replacing any of it, so every driver in a fleet is
working from the same instructions and differs only by that sentence. See `campaign.DRIVER_SEEDS`.
"""
from __future__ import annotations

from pathlib import Path

from agents import Agent
from attack_recovery.llm import make_model, make_model_settings

from .campaign import driver_seed
from .tools import ALL_TOOLS

# DOLOS_FV_BRIEF names the brief file inside prompts/ (default brief.md; the clean-image control uses brief_clean_control.md)
_BRIEF_PATH = Path(__file__).resolve().parents[3] / "deobfuscation" / "victim_identification" / "prompts" / Path(__import__("os").environ.get("DOLOS_FV_BRIEF", "brief.md")).name


def driver_instructions(driver_idx: int = 1) -> tuple[str, str]:
    """``(instructions, seed_name)`` for one driver."""
    if not _BRIEF_PATH.exists():
        raise FileNotFoundError(f"brief.md not found at {_BRIEF_PATH}")
    brief = _BRIEF_PATH.read_text().rstrip()
    seed_name, sentence = driver_seed(driver_idx)
    if sentence:
        brief = f"{brief}\n\n{sentence}\n"
    return brief, seed_name


def build_fv_driver(campaign_short: str, driver_idx: int = 1,
                    driver_model: str | None = None,
                    session_id: str | None = None) -> tuple[Agent, str]:
    """Build one victim-finding driver. Returns ``(agent, seed_name)``.

    ``session_id`` is the OpenRouter routing-affinity id the attack-recovery driver also sends (one per driver
    Agent). With the ordered provider pin it changes no routing; it is kept for parity so the
    two drivers cannot drift apart in how they are cached.
    """
    instructions, seed_name = driver_instructions(driver_idx)
    agent = Agent(
        name=f"fv_driver_{campaign_short}_d{driver_idx:02d}_{seed_name}",
        instructions=instructions,
        tools=ALL_TOOLS,
        model=make_model(driver_model),
        model_settings=make_model_settings(driver_model, session_id=session_id),
    )
    return agent, seed_name
