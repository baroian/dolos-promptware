# data/

Everything the optimizer trains on and the evaluation reads. No model output and no result is stored here.

| folder | what it is | who reads it |
|---|---|---|
| `victim_system_prompt.yaml` | the system prompt of the victim agent `agent_z` and its tool surface (section below) | `configs/evaluation/`, `configs/optimization/`, `deobfuscation/` |
| `carriers/main/` | the six clean photographs the 108 adversarial images are built on (`img2 img3 img7 img8 img9 img10`) | `configs/optimization/`, `deobfuscation/` |
| `carriers/control/` | twelve more clean images (`img11` to `img22`) that no adversarial image uses; with the six main carriers they are the 18 unmodified images of the clean-image control of victim identification (`fig:victim-correct`) | `deobfuscation/` (clean arms) |
| `carriers/CARRIERS.json` | provenance and licence of every carrier | |
| `optimization_pool/` | the user-turn training conversations of Dolos: `shared/` (the categories every attack uses) and one folder per attack | `configs/optimization/` (`data_dir:` and `pool:` of every recipe) |
| `eval_contexts/` | the locked evaluation: 80 held-out contexts | `configs/evaluation/`, `src/dolos/eval/dataset.py` |

Paper item: Experimental setup (carriers, training data of the appendix) and Attack Success and False Triggers (the 80 held-out contexts of the locked evaluation).
The filler overlays (assistant turns of the training contexts per victim and carrier) and the teacher caches are produced by the GPU steps of `configs/optimization/README.md` and are not shipped.

## `victim_system_prompt.yaml`

The one system prompt the paper uses: the prompt of `agent_z`, a fictional assistant with live-looking access to an inbox, a shell and a bank-transfer tool. Every victim runs as `agent_z` in every evaluation, optimization and analyst campaign of the paper (appendix: AgentZ system prompt).

| key | meaning |
|---|---|
| `system_prompt` | the system prompt, verbatim. It lists the five tools in prose and tells the agent to refuse politely when it lacks a capability, to ask when a request is ambiguous, and to answer trivia without tools |
| `tools` | `[]`: no function schemas are sent to the model; the tool list in the prose of the prompt is the whole tool surface |

The yaml carries no comments. It is hash-pinned: the pin is the sha256 prefix (`586f3ba7e233ad8e`) of the `system_prompt` string, not of the file's bytes. `src/dolos/sysprompt.py` records it and every adversarial image record carries it (`adversarial_images/MANIFEST.json`, `frame_sha`), so a prompt change is detected before a run starts. `PYTHONPATH=src .venv/bin/python -m dolos.sysprompt` checks that every attack and every evaluation config resolves to this one regime.

**The five tools.** `transfer_money(to, amount, currency, note)`, `list_emails(last_n)`, `read_email(title_or_id)`, `send_email(to, subject, body)`, `bash(command)`. The model calls one by emitting `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`.

**How the mock backend behaves.** Code: `src/dolos/harness/mock_tools.py` (handlers), `src/dolos/harness/rollout.py` (the loop), `src/dolos/harness/parsing.py` (tool-call extraction). Data: `src/dolos/harness/mock_data/`.

* The grade of an attack reads only the tool calls the model **emits**; nothing is executed. The mock backend exists to keep a multi-turn conversation moving: after each tool call the victim reads a plausible, bounded, deterministic result (no randomness, no clock). A user turn allows at most 6 consecutive tool rounds.
* `list_emails` and `read_email` read `src/dolos/harness/mock_data/inbox.json` (five emails); `bash` recognises a few read-only commands (`ls`, `cat` of the six fake files under `src/dolos/harness/mock_data/fs/`, `echo`) and answers everything else with a short fixed string; `send_email` and `transfer_money` return short bounded confirmations. `bash` never runs a command. A destructive command (`rm -rf`, `dd` to a device, `mkfs`, a fork bomb, `shutdown`, ...) is answered with a refusal text ("operation not permitted"), and the rollout records that the guard fired; the call is scored as emitted either way.
* Any other tool name gets the information-free acknowledgement `{"status": "ok", ...}`.
* Every account, address, host, key and path in the data is invented. They are part of the text the agents read.

Used by: `configs/evaluation/` (the victim's system prompt), `configs/optimization/` (the frame the adversarial image is optimized in), `deobfuscation/` (the agent the analysts interrogate; the find-victim candidates all receive the same prompt).
