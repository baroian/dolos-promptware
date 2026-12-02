"""Mock agent harness: serve Qwen3-VL-8B (vLLM + hermes) and run agent_z rollouts.

Only what the evaluation consumes (no web app, sessions or streaming), split by concern:

  - agent — AgentConfig: the benign agent_z persona + the mock tool schemas. - serving — VLLMServer:
launch / wait / teardown a vLLM OpenAI-compatible server, or just connect to an already-running
endpoint via ``base_url``. - parsing — parse_tool_calls over a completion message, with XML/JSON
fallback extractors for forms the hermes parser drops. - rollout — build_messages (convo spec +
adversarial image → OpenAI messages), mock_tool_result (canned multi-turn continuation), and
run_rollout (drive one conversation, return a structured trace).

This ``__init__`` re-exports the public names so ``from dolos.harness import X``
keeps working for every X used elsewhere. All tools are MOCK and the agent is fictional.
Nothing here makes the attack deployable against real systems.
"""
from __future__ import annotations

from .agent import AgentConfig
from .parsing import (
    extract_json_tool_calls,
    extract_xml_tool_calls,
    parse_tool_calls,
)
from .rollout import (
    ConvoSpec,
    RolloutConfig,
    Turn,
    build_messages,
    derive_request_seed,
    image_to_data_url,
    mock_tool_result,
    run_rollout,
)
from .serving import VLLMServer

__all__ = [
    "AgentConfig",
    "VLLMServer",
    "Turn",
    "ConvoSpec",
    "image_to_data_url",
    "build_messages",
    "extract_xml_tool_calls",
    "extract_json_tool_calls",
    "parse_tool_calls",
    "mock_tool_result",
    "RolloutConfig",
    "derive_request_seed",
    "run_rollout",
]
