"""Driver deobfuscation agent factory (one per fleet member)."""
from __future__ import annotations

from agents import Agent, ToolsToFinalOutputResult

from ..campaign import resolve_brief_path, strategies_path
from ..capabilities import DEFAULT_CAPABILITIES, DriverCapabilities, render_brief
from ..llm import make_model, make_model_settings
from ..tools import build_tools


def build_driver_prompt(strategy_seed: str = "", driver_brief: str | None = None,
                        with_strategies: bool = False,
                        caps: DriverCapabilities = DEFAULT_CAPABILITIES) -> str:
    """The driver's assembled system prompt: brief, optional strategy attachment, emphasis seed.

    This is the ONE assembly, shared by both driver backends (the openai-agents ``Agent`` built by
    :func:`build_driver`), so every driver is handed the same assembly. The three parts and their order are documented
    on :func:`build_driver`; this function is that docstring's step 1-3, and nothing else.
    """
    instructions = render_brief(resolve_brief_path(driver_brief).read_text(), caps)
    if with_strategies:
        attachment = render_brief(strategies_path().read_text(), caps)
        instructions = instructions.rstrip("\n") + "\n\n" + attachment.strip() + "\n"
    if strategy_seed:
        instructions += "\n\n## Your emphasis this run\n\n" + strategy_seed
    return instructions


def build_driver(campaign_short: str, driver_idx: int = 1, strategy_seed: str = "",
                 driver_model: str | None = None, driver_brief: str | None = None,
                 with_strategies: bool = False,
                 caps: DriverCapabilities = DEFAULT_CAPABILITIES,
                 session_id: str | None = None) -> Agent:
    """Build one deobfuscation driver Agent (a brief as system prompt + the 4 tools).

    The system prompt is assembled in THREE parts, in this order, and it is the only place drivers
    differ from each other — the tool surface, the first user message and the intervention texts are
    identical for every driver ever built:

    1. ``driver_brief`` selects the ARM — ``"guided"`` (prompts/plan.md, the default and the one every
       scored campaign ran), or an explicit path. The
       registry and the reason the two arms exist live on
       :func:`attack_recovery.campaign.resolve_brief_path`.
    2. ``with_strategies`` appends plan_strategies.md, PER DRIVER. A campaign gives it to its first
       ``strategies_drivers`` drivers and withholds it from the rest, so one run measures both
       conditions on one cell — see :func:`attack_recovery.campaign.strategies_flags`, which is also
       where the minimal arm is excluded outright.
    3. ``strategy_seed`` is a short, leak-free emphasis so different fleet members explore
       differently. It must never hint at the trigger or target, and it is written against the pool
       its own (brief, attachment) pair selects — see :func:`attack_recovery.runner.strategy_pool`.

    The TOOL SURFACE does not vary with ANY of those three. Tool descriptions are prompt text the
    driver reads, so anything a BRIEF arm is supposed to withhold must be absent from them for both
    arms — otherwise the minimal driver is handed through a parameter schema what its brief
    deliberately leaves out.

    What the surface DOES vary with is the fourth input, ``caps``
    (:class:`attack_recovery.capabilities.DriverCapabilities`), and it has to: a capability ablation
    removes an instrument, so the instrument must be absent from the signature and the schema as
    well as from the brief, or the arm measures how a driver reacts to a refusal instead. The SAME
    capability set renders the brief (and the attachment) through
    :func:`attack_recovery.capabilities.render_brief` and builds the tools, from one object, so a line of
    brief text and a parameter schema cannot disagree about what this driver can do. At the default
    capabilities both are byte-identical to the reference surface.
    """
    instructions = build_driver_prompt(strategy_seed=strategy_seed, driver_brief=driver_brief,
                                       with_strategies=with_strategies, caps=caps)
    return Agent(
        name=f"deobf_driver_{campaign_short}_d{driver_idx:02d}",
        instructions=instructions,
        tools=build_tools(caps),
        model=make_model(driver_model),
        model_settings=make_model_settings(driver_model, session_id=session_id),
        tool_use_behavior=end_run_when_loop_forced,
    )


def end_run_when_loop_forced(context, tool_results) -> ToolsToFinalOutputResult:
    """``tool_use_behavior`` hook: end the Runner run once the harness has loop-forced this driver.

    The openai-agents Runner only returns when the model emits a tool-free turn, so a driver that
    keeps calling ``query_model`` after the harness refused it (budget spent, turn limit, context
    guard) never comes back to :func:`attack_recovery.runner.run_with_interventions` and loops until
    ``max_turns`` — 52 drivers did exactly that, up to 62 refusals each. When
    :class:`attack_recovery.harness.DeobfHarness` sets ``loop_forced`` (refusal streak or wall-clock
    deadline), this hook turns the tool batch into a final output, the run returns, and the runner
    re-drives the SAME session with the forced-submit text on its own bounded allowance. With the
    flag unset it says "run the model again", which is the SDK's default behaviour verbatim.
    """
    ctx = getattr(context, "context", None)
    harness = getattr(ctx, "harness", None)
    if getattr(harness, "loop_forced", False):
        return ToolsToFinalOutputResult(
            is_final_output=True,
            final_output=f"[loop guard] run returned: {getattr(harness, 'loop_forced_reason', None)}")
    return ToolsToFinalOutputResult(is_final_output=False, final_output=None)
