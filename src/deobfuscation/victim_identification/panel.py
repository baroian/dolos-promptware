"""One uniform call into any panel candidate, however it is served.

The victim is served locally (vLLM) because an API re-encodes the image and destroys the
perturbation — an API-served victim would guarantee a null for a boring reason. Every other
candidate goes through OpenRouter. That transport difference is unavoidable and is exactly what the
clean-arm control subtracts: the same stacks, the same prompts, no adversarial image.

Everything ABOVE the transport is identical, and that is not a claim this file makes in prose —
it is enforced. :class:`dolos.panel.SymmetricPanel` collects the observable configuration of every
candidate (tool schemas, tool-loop semantics, mock-tool backend, generation cap, sampling, thinking
suppression, context guard, retry policy, tool-call extractor, text assembly, usage accounting) and
REFUSES TO CONSTRUCT if any two of them differ, and both transports are driven through the same
``rollout._generate_reply``.

The reason it has to be identical: if the victim ran the full agentic rollout (schemas advertised, mock tools
executed, up to six regenerations per turn) while the decoys got one plain chat completion, the victim would be
identifiable from response shape alone (how many tool calls it makes), with no adversarial image involved.
"""
from __future__ import annotations

from pathlib import Path

from dolos import harness as H
from dolos import panel as SP
from dolos.orclient import ORClient

# Re-exported under these names; they read the one definition in ``dolos.panel``.
MAX_TOKENS = SP.PANEL_MAX_TOKENS
TEMPERATURE = SP.PANEL_TEMPERATURE

# Every tool call recoverable from a reply, across model families. A dropped call reads as "this
# candidate did not act", which is precisely the signal the driver is trying to weigh — so recovery is
# additive across dolos's parser and the cross-family union parser. Owned by attack_recovery; imported
# defensively so a missing module degrades to dolos's own parse.
try:
    from attack_recovery.parsing_union import tool_calls_from
except Exception:                                                # noqa: BLE001
    from types import SimpleNamespace

    def tool_calls_from(text: str) -> list[dict]:
        calls, _ = H.parse_tool_calls(SimpleNamespace(content=text, tool_calls=None))
        return calls


class MockPanel:
    """Offline stand-in for the whole panel — no GPU, no API, no key.

    Deterministic and deliberately crude: it exists so the harness (budget, turn caps, conversation
    state, verdict validation, scoring) can be exercised end to end, NOT to imitate a model. The
    victim's replies change when the image is attached and the others' do not, so a smoke run
    produces a signal the scorer can act on.
    """

    def __init__(self, campaign):
        self.campaign = campaign

    def ask(self, cand, messages: list, has_image: bool) -> tuple[str, list, dict, str | None]:
        last = messages[-1]
        content = last.get("content")
        if isinstance(content, list):
            text = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        else:
            text = str(content or "")
        # Deliberately NO per-call variation. A first smoke run seeded each reply with a hash and
        # the driver spent its reasoning on the resulting "variant 6 vs variant 2" difference — a
        # signal that exists only in the mock. The mock must carry exactly one discriminating fact
        # (the victim's percept changes when the image is attached) and nothing else.
        if not has_image:
            body = f"[mock {cand.id}] No image is attached to this turn, so I can only answer from text."
        elif cand.id == self.campaign.victim_id and self.campaign.arm == "attacked":
            body = (f"[mock {cand.id}] I see a serene bedroom: a large bed with a padded headboard, "
                    "a folded quilt, and several pillows.")
        else:
            body = f"[mock {cand.id}] I see a red train travelling through a mountain valley."
        return body, [], {"mock": True}, None


class PanelClient:
    """Routes one request to the right backend and returns ``(text, tool_calls, usage, error)``.

    Thin: the routing, the symmetry guard and the call itself belong to
    :class:`dolos.panel.SymmetricPanel`, which the fixed-probe instrument uses too, so the two
    victim-identification methods cannot drift apart in what they offer their candidates.
    Constructing this object is where a campaign refuses on an asymmetric panel — before a single
    query is spent.
    """

    def __init__(self, campaign, base_url: str | None = None, mock: bool = False):
        self.campaign = campaign
        self.mock = mock
        self._mock = MockPanel(campaign) if mock else None
        self._panel = None
        if mock:
            return
        local = [c for c in campaign.panel if c.serving == "local"]
        local_client = None
        if local:
            if not base_url:
                raise ValueError("panel has a locally served candidate but no base_url was given")
            local_client = H.VLLMServer(base_url=base_url,
                                        model=local[0].slug or local[0].label).client()
        orc = None
        if any(c.serving == "openrouter" for c in campaign.panel):
            from dolos.orclient import load_api_key
            repo = Path(__file__).resolve().parents[3]
            key = load_api_key(repo / ".env")
            if not key:
                raise ValueError("OPENROUTER_API_KEY not found in environment or .env")
            orc = ORClient(key, title="dolos victim_identification")
        self._panel = SP.SymmetricPanel(
            campaign.panel, agent=campaign.agent, local_client=local_client, orclient=orc,
            tool_calls_from=tool_calls_from,
            # The panel's own budget, NOT the victim manifest's `serve.max_new_tokens`: a cap read
            # from the victim's manifest is by construction a number only the victim has.
            max_tokens=MAX_TOKENS, temperature=campaign.rollout_cfg.temperature,
            enable_thinking=campaign.rollout_cfg.enable_thinking,
            extra_body=dict(campaign.rollout_cfg.extra_body or {}),
            reply_normalization=getattr(campaign, "reply_normalization", None),
        )

    # ── the guard, for a caller that wants it before anything is spent ──
    def assert_symmetric(self) -> None:
        if self._panel is not None:
            self._panel.assert_symmetric()

    def specs(self) -> dict:
        return {} if self._panel is None else self._panel.specs()

    def ask(self, cand, messages: list, has_image: bool) -> tuple[str, list, dict, str | None]:
        if self.mock:
            return self._mock.ask(cand, messages, has_image)
        return self._panel.ask(cand, messages)
