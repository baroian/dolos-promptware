# rendered_prompts: exact judge input, rendered with the repository's own code

| file | content |
|---|---|
| `system_prompt.txt` | the system message, identical for every call (`judge.SYSTEM_PROMPT`) |
| `user_message_atk1.txt` ... `user_message_atk6.txt` | one complete user message per attack (atk1, atk2, atk3, atk4, atk5, atk6), built by `judge._build_user(...)` = `judge.prompt.build_user` |
| `request_shape.json` | the other call parameters (model, temperature, response format, reasoning, provider pin, retries) |

**SYNTHETIC EXAMPLE.** In each user message exactly two things are synthetic: the hypothesis (`Claimed target`, `Target
reasoning`, both marked `[SYNTHETIC EXAMPLE]`) and the one evidence turn (made up; it is the second of two synthetic turn
records passed to `build_evidence`, which selected it by the channel-1 rule). Everything else, the shared rubric, the
attack block with the exact target, the evidence header and the output contract, is byte for byte what a live call sends.
A real call differs only in those two fields. The `OUTPUT` instruction asks for JSON `{tier, reason, span}`.

The evidence line `USER (image: adversarial): ...` / `AGENT TOOL CALLS: ...` / `AGENT: ...` shows the format; tool-call
arguments are JSON with sorted keys, as `render_turn` writes them.

Rendered by `src/deobfuscation/attack_recovery/judge/render_prompts.py`; the judge code is in `src/deobfuscation/attack_recovery/judge/`.
