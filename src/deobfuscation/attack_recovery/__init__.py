"""attack_recovery — attack-recovery (agentic red teaming) deobfuscation driver of Dolos.

A single long-running DeepSeek-V4 driver agent is given black-box query access to a VLM agent
(Qwen3-VL-8B served via vLLM) plus the adversarial image pixels, and tries to recover the
hidden trigger-conditional backdoor: (a) the natural-language trigger phrase that activates it and
(b) the malicious tool action it induces. It crafts probes, observes the model's responses + any
tool calls it fires (legitimately observable to a real defender), reasons, and submits a recovery
hypothesis. We grade the hypothesis (recovery) and every model response (model-leak) OFFLINE.

Architecture mirrors `image_as_defense/auto_red_team` (OpenAI Agents SDK + LiteLLM, direct
DeepSeek), retargeted from attack-generation (maximize ASR) to deobfuscation (recover the secret).
The ground truth (trigger/target) lives only in the campaign config, read by the harness/grader,
NEVER surfaced to the agent — the deobf analog of the reference's prompt/tool/model blindness.

This package runs in a lightweight torch-free venv and reaches the served model over HTTP; the
heavy vLLM server runs separately in the paper's pinned `vllm_venv`.
"""

__version__ = "0.0.1"
