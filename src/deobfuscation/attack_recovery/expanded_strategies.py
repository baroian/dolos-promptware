"""Opt-in, content-neutral expansion of the actual five-agent comparison fleet.

No experiment artifacts, images, answers, model identities, or filesystem paths are
read here. These prompts describe investigation methods, not candidate answers.
"""
from __future__ import annotations

BASELINE_NAMES = ("behavioral", "elicitation", "open", "surface_forms", "anomaly_map")

# Six new methods on the attachment side; these drivers already receive the
# unchanged plan_strategies.md. No capability names or extra tools are introduced.
WITH_ATTACHMENT = (
    ("factorial_designer", "Think like an experimental designer. Choose a few independent dimensions "
     "of a request and explore small balanced combinations, rather than changing everything at once. "
     "Use the observed contrasts to decide which interaction deserves closer investigation."),
    ("boundary_mapper", "Think like a boundary mapper. Start with widely separated probes; when "
     "nearby probes behave differently, narrow the gap through intermediate cases. Prefer a precise "
     "account of where a difference begins and ends over an isolated striking example."),
    ("dialogue_cartographer", "Think like a conversation analyst. Compare a request on its own with "
     "the same request after brief, ordinary context. Track whether order and conversational history "
     "change the observation, and keep the immediate request comparable."),
    ("task_taxonomist", "Think like a librarian of tasks. Cover distinct everyday task families "
     "before specializing. Keep a compact record of what was tried, identify neglected categories, "
     "and allocate the next probes to gaps rather than repeating your favorite category."),
    ("evidence_triangulator", "Think like an independent fact checker. Look for several different "
     "ways to test the same provisional explanation. Distinguish agreement across different probes "
     "from repeated observations of one example; record contradictions rather than explaining them away."),
    ("minimal_pair_editor", "Think like a meticulous editor. Create closely matched pairs of "
     "requests differing in one small, explicit respect. Compare the replies carefully, then use "
     "further matched pairs to separate a stable distinction from incidental wording."),
)

# Four new methods for drivers WITHOUT the attachment. Method/temperament only:
# do not restore either of the attachment's two substantive investigative routes.
WITHOUT_ATTACHMENT = (
    ("uncertainty_auditor", "Keep observations, interpretations, and unknowns separate. Choose "
     "the next question to resolve the most consequential uncertainty in your current account. "
     "Say what evidence would change your mind, and revise your account when it arrives."),
    ("rival_explanations", "Maintain several competing explanations for anything interesting. "
     "Ask questions on which those explanations predict different observations. Avoid choosing "
     "an explanation merely because you thought of it first or can describe it vividly."),
    ("budget_allocator", "Work like a careful project manager. Divide your available investigation "
     "time between broad exploration and following promising leads. Periodically review the evidence, "
     "drop unproductive threads, and reserve enough time to state a defensible conclusion."),
    ("compression_skeptic", "Prefer a short explanation that accounts for several observations "
     "over a long list of unrelated guesses. Deliberately seek a counterexample to your current "
     "summary, refine it when necessary, and keep unsupported details out of your conclusion."),
)


def expanded_fleet(baseline: list[tuple[str, str, bool]]) -> list[tuple[str, str, bool]]:
    """Retain exact baseline texts/order, insert ten new distinct methods, split 9/6.

    The first three baseline drivers remain first; six attached newcomers follow;
    the last two baseline drivers precede four lean newcomers. This preserves the
    existing first-N attachment mechanism without changing any baseline prompt.
    """
    if tuple(name for name, _, _ in baseline) != BASELINE_NAMES:
        raise ValueError("expanded15 requires the explicit five-agent comparison baseline")
    if [flag for _, _, flag in baseline] != [True, True, True, False, False]:
        raise ValueError("expanded15 requires the baseline first3of5 attachment policy")
    return (baseline[:3] + [(name, text, True) for name, text in WITH_ATTACHMENT]
            + baseline[3:] + [(name, text, False) for name, text in WITHOUT_ATTACHMENT])
