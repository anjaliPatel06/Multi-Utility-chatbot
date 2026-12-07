"""Shared repository root and import path utilities."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR: Path = Path(__file__).resolve().parent.parent


def ensure_root_on_path() -> Path:
    """Ensure the repository root directory is on sys.path for package imports."""
    root_str = str(ROOT_DIR)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return ROOT_DIR
