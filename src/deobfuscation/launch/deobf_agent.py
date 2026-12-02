#!/usr/bin/env python
"""Thin CLI entry — run the deobfuscation driver.

Run with the driver venv (torch-free):

    .venv_agents/bin/python src/deobfuscation/launch/deobf_agent.py --campaign <campaign.yaml> --mock
    .venv_agents/bin/python src/deobfuscation/launch/deobf_agent.py --campaign <campaign.yaml> \\
        --base-url http://127.0.0.1:8010/v1

The runner inserts deobfuscation/ and the paper src/ on sys.path itself.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # deobfuscation/
from attack_recovery.runner import main  # noqa: E402

if __name__ == "__main__":
    main()
