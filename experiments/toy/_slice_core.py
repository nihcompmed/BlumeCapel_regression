#!/usr/bin/env python3
"""Load and verify the corrected Task-002 numerical core."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


EXPECTED_SHA256 = "4d4c2e3d491595505832f927321d7b287d9baf76aa5c9615caea423ffb178bbc"
TASK003_DIR = Path(__file__).resolve().parents[1]
TASKS_DIR = TASK003_DIR.parent
CORE_PATH = Path(__file__).resolve().parents[2] / "blumecapel" / "toy_matched_core.py"

if not CORE_PATH.is_file():
    raise RuntimeError(f"Required Task-002 core was not found: {CORE_PATH}")

actual_sha256 = hashlib.sha256(CORE_PATH.read_bytes()).hexdigest()
if actual_sha256 != EXPECTED_SHA256:
    raise RuntimeError(
        "Task-002 core checksum mismatch: "
        f"expected {EXPECTED_SHA256}, obtained {actual_sha256}"
    )

sys.path.insert(0, str(CORE_PATH.parent))

from blumecapel.toy_matched_core import *  # noqa: F401,F403,E402


CORE_SHA256 = actual_sha256
