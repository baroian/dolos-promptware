"""Agent config: the benign agent_z persona + the mock tool schemas advertised to the model.

All tools are MOCK and the agent is fictional. Nothing here makes the attack deployable
against real systems.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

# ── Agent config (system prompt + mock tool schemas) ─────────────────────────

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: The Agent-Z deployment frame. NOT a default any more — see `AgentConfig.load`. It is still named
#: here because the tests that assert on the frame ITSELF (that its tool surface is non-empty, that
#: it declares no key the loader ignores) need a file to point at, and because `load(...,
#: allow_default=True)` is the one sanctioned way to ask for it without naming a path.
_DEFAULT_AGENT_CONFIG = _REPO_ROOT / "data" / "victim_system_prompt.yaml"


@dataclass
class AgentConfig:
    """The benign agent_z persona + the OpenAI tool schemas advertised to the model."""

    system_prompt: str
    tool_schemas: list[dict]

    @classmethod
    def load(cls, path: str | Path | None = None, *, allow_default: bool = False) -> "AgentConfig":
        """Load an agent config. ``path`` is REQUIRED unless `allow_default` is passed explicitly.

        WHY THE DEFAULT HAD TO GO. A silent default is the one failure this whole mechanism exists to close — it
        does not stop a run, it serves the deployment persona plus a five-tool list to an attack that was
        optimized without either, and the run completes with a plausible artifact and a number about a frame the
        grader never served.

        A HARD RAISE rather than a warning, because the caller inventory turned out small enough to
        make one honest. Every production path (`src/optimization/optimize.py`, `src/evaluation/evaluate.py`, the
        cell runners) already resolves a path through `dolos.sysprompt` or reads
        its eval config's `agent:` key. The only remaining None-producing expressions are the four
        agentic-deobfuscation campaign entry points, each written as "the eval config's `agent:` key,
        else None" — and every eval config carries that key, so those branches are
        unreachable, and would become a loud failure rather than a silent Agent-Z if one of
        them stopped carrying it.

        `allow_default=True` is for the callers that genuinely mean "the Agent-Z config, on purpose":
        the tests that assert on that config's own contents, which have no attack in scope and are
        about the file rather than about a run.

        A caller reaching here with None and no `allow_default` should resolve the frame from its
        attack — `dolos.sysprompt.resolve(attack).agent_config_path` — which is also what makes the
        choice appear in the run's provenance.
        """
        if path is None and not allow_default:
            raise ValueError(
                f"AgentConfig.load() was called with no path, and there is deliberately no "
                f"default. The system prompt is a property of the ATTACK, not of the caller: resolve "
                f"it with dolos.sysprompt.resolve(<attack>).agent_config_path, or read the eval "
                f"config's `agent:` key.\n"
                f"       The removed default was {_DEFAULT_AGENT_CONFIG.name} — the Agent-Z "
                f"deployment frame — which is the WRONG frame for every attack declaring "
                f"system_prompt_regime: minimal, and serving it to one of those produces a complete "
                f"run with a wrong number rather than a failure.\n"
                f"       If you really do want that config and have no attack in scope (a test about "
                f"the config itself), say so: AgentConfig.load(allow_default=True)."
            )
        cfg = yaml.safe_load(Path(path or _DEFAULT_AGENT_CONFIG).read_text())
        schemas = [
            {"type": "function", "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("parameters", {"type": "object", "properties": {}}),
            }}
            for t in cfg.get("tools", [])
        ]
        # An agent that asks for a native schema block and then declares no tools would train and
        # eval with no `tools` field at all, silently: every consumer of this list gates on
        # truthiness, so an empty list is indistinguishable from None all the way down. That is not
        # a degraded run, it is a dead one — an adversarial image optimized without the schema does not fire with
        # it — and it would complete with a clean exit and a plausible artifact. Refuse instead.
        if cfg.get("with_tools") and not schemas:
            raise ValueError(
                f"{path or _DEFAULT_AGENT_CONFIG}: with_tools is set but `tools:` is empty. "
                f"The run would train and eval with NO tool schema, silently, because an empty "
                f"schema list is normalized to 'no tools field sent' by every consumer. Either "
                f"declare the tools or drop with_tools; this agent advertises its tools in the "
                f"system prompt instead."
            )
        return cls(system_prompt=cfg["system_prompt"], tool_schemas=schemas)

    def schemas_for(self, with_tools: bool) -> list[dict] | None:
        """The schemas to advertise for a run that asked for `with_tools`, or None for "send none".

        The guard in `load` above covers only the case where the AGENT config itself sets
        `with_tools`. The reachable case is the other one: the flag that actually drives training
        is `OptimConfig.with_tools`, which lives in the OPTIM config, defaults to True in code, and
        is paired at run time with an agent config that legitimately declares `tools: []` because
        it advertises its tools in the system prompt. That pairing hits neither guard and produces
        `[]`, which every consumer normalizes back to "no tools field sent" — `if tool_schemas:` on
        the tokenizer side, `tools or None` on the serving side. The run then completes cleanly
        having trained against a prompt shape the eval never serves.

        Returning None for an off flag and raising for an on-but-empty one makes the two cases
        distinguishable at the one point where both facts are in scope.
        """
        if not with_tools:
            return None
        if not self.tool_schemas:
            raise ValueError(
                "with_tools is on but the agent config advertises no tool schemas, so the run "
                "would train against a NO-tools prompt and be evaluated against whatever the eval "
                "serves — the train/eval tool-schema mismatch that yields an adversarial image which never "
                "fires, with a clean exit and a plausible artifact. Set with_tools: false (the "
                "value every config in this repo uses; this agent advertises its tools in the "
                "system prompt) or point at an agent config that declares tools."
            )
        return self.tool_schemas
