"""Prompt/row format version. Episode producers (student, base, teacher) refuse to
run unless the checkout holds the format-v2 commit (its FORMAT_V2 marker file)."""

from __future__ import annotations

import os

FORMAT_VERSION = "v2"
MARKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "FORMAT_V2")


def require_format_v2():
    if not os.path.exists(MARKER):
        raise SystemExit(f"refusing to start episodes: {MARKER} missing (checkout predates prompt format v2)")
