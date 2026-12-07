"""Vercel Python ASGI entrypoint exposing the Multi-Utility AI backend app."""

from backend.paths import ensure_root_on_path

ensure_root_on_path()

from backend.app.mcp_api import app  # noqa: E402,F401
