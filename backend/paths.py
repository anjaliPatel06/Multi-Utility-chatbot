"""Shared repository root and import path utilities."""

from __future__ import annotations

from pathlib import Path
import os
import sys

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
IS_VERCEL: bool = bool((os.getenv("VERCEL") or os.getenv("VERCEL_ENV") or "").strip())


def get_writable_dir() -> Path:
    """Return writable data directory (repo root locally; /tmp on read-only Vercel runtime)."""
    override = (os.getenv("APP_DATA_DIR") or "").strip()
    if override:
        target = Path(override)
    elif IS_VERCEL:
        target = Path("/tmp/multi_utility_chatbot")
    else:
        target = ROOT_DIR
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        fallback = Path("/tmp/multi_utility_chatbot")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback
    return target


WRITABLE_DIR: Path = get_writable_dir()


def ensure_root_on_path() -> Path:
    """Ensure the repository root directory is on sys.path for package imports."""
    root_str = str(ROOT_DIR)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return ROOT_DIR
