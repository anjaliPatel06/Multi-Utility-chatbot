"""Built-in Multi-Utility MCP Server using the official FastMCP SDK."""

from __future__ import annotations


import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Dict
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mcp.server.fastmcp import FastMCP
import requests

from backend.paths import ROOT_DIR as BASE_DIR, WRITABLE_DIR
NOTES_DB_PATH = WRITABLE_DIR / "mcp_notes.db"

mcp = FastMCP("multi-utility-mcp")


def _get_notes_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(NOTES_DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS notes (
            title TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


@mcp.tool()
def get_current_datetime(timezone_name: str = "Asia/Kolkata") -> str:
    """Get the current date, time, day of week, and UTC offset for a given IANA timezone (e.g. 'Asia/Kolkata', 'UTC', 'America/New_York', 'Europe/London')."""
    tz_key = (timezone_name or "Asia/Kolkata").strip()
    try:
        tz = ZoneInfo(tz_key)
    except ZoneInfoNotFoundError:
        return json.dumps(
            {
                "error": f"Unknown timezone '{tz_key}'. Try IANA names like 'Asia/Kolkata', 'UTC', 'America/New_York', 'Asia/Tokyo'."
            }
        )

    now = datetime.now(tz)
    return json.dumps(
        {
            "timezone": tz_key,
            "date": now.strftime("%Y-%m-%d"),
            "time_24h": now.strftime("%H:%M:%S"),
            "time_12h": now.strftime("%I:%M:%S %p"),
            "day_of_week": now.strftime("%A"),
            "utc_offset": now.strftime("%z"),
            "iso": now.isoformat(),
        }
    )


_LENGTH_TO_METERS: Dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "km": 1000.0,
    "kilometer": 1000.0,
    "kilometers": 1000.0,
    "cm": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
    "mi": 1609.344,
    "mile": 1609.344,
    "miles": 1609.344,
    "yd": 0.9144,
    "yard": 0.9144,
    "yards": 0.9144,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
}

_WEIGHT_TO_KG: Dict[str, float] = {
    "kg": 1.0,
    "kilogram": 1.0,
    "kilograms": 1.0,
    "g": 0.001,
    "gram": 0.001,
    "grams": 0.001,
    "mg": 1e-6,
    "milligram": 1e-6,
    "milligrams": 1e-6,
    "lb": 0.45359237,
    "lbs": 0.45359237,
    "pound": 0.45359237,
    "pounds": 0.45359237,
    "oz": 0.028349523125,
    "ounce": 0.028349523125,
    "ounces": 0.028349523125,
}

_DATA_TO_BYTES: Dict[str, float] = {
    "b": 1.0,
    "byte": 1.0,
    "bytes": 1.0,
    "kb": 1024.0,
    "mb": 1024.0**2,
    "gb": 1024.0**3,
    "tb": 1024.0**4,
}

_TEMP_ALIASES: Dict[str, str] = {
    "c": "c",
    "celsius": "c",
    "f": "f",
    "fahrenheit": "f",
    "k": "k",
    "kelvin": "k",
}


@mcp.tool()
def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a numeric value between units of temperature (c, f, k), length (km, m, cm, mm, mi, yd, ft, in), weight (kg, g, mg, lb, oz), or digital data (b, kb, mb, gb, tb)."""
    src = from_unit.strip().lower()
    dst = to_unit.strip().lower()

    if src in _TEMP_ALIASES and dst in _TEMP_ALIASES:
        s, d = _TEMP_ALIASES[src], _TEMP_ALIASES[dst]
        c_val = (
            value
            if s == "c"
            else ((value - 32.0) * 5.0 / 9.0 if s == "f" else value - 273.15)
        )
        out = (
            c_val
            if d == "c"
            else (c_val * 9.0 / 5.0 + 32.0 if d == "f" else c_val + 273.15)
        )
        return json.dumps(
            {
                "value": value,
                "from_unit": from_unit,
                "to_unit": to_unit,
                "result": round(out, 6),
            }
        )

    for table in (_LENGTH_TO_METERS, _WEIGHT_TO_KG, _DATA_TO_BYTES):
        if src in table and dst in table:
            out = value * table[src] / table[dst]
            return json.dumps(
                {
                    "value": value,
                    "from_unit": from_unit,
                    "to_unit": to_unit,
                    "result": round(out, 6),
                }
            )

    return json.dumps(
        {
            "error": f"Cannot convert between '{from_unit}' and '{to_unit}'. Ensure both belong to temperature, length, weight, or data storage."
        }
    )


@mcp.tool()
def save_note(title: str, content: str) -> str:
    """Save or update a persistent note by title in local MCP note storage."""
    clean_title = title.strip()
    if not clean_title:
        return json.dumps({"error": "Note title cannot be empty."})

    now_iso = datetime.now().isoformat(timespec="seconds")
    with _get_notes_conn() as conn:
        conn.execute(
            """
            INSERT INTO notes (title, content, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(title) DO UPDATE SET
                content = excluded.content,
                updated_at = excluded.updated_at
            """,
            (clean_title, content.strip(), now_iso),
        )
        conn.commit()
    return json.dumps(
        {"status": "saved", "title": clean_title, "updated_at": now_iso}
    )


@mcp.tool()
def list_or_search_notes(query: str = "") -> str:
    """List all saved notes or filter notes matching a keyword query."""
    q = query.strip()
    with _get_notes_conn() as conn:
        if q:
            like = f"%{q}%"
            rows = conn.execute(
                "SELECT title, content, updated_at FROM notes WHERE title LIKE ? OR content LIKE ? ORDER BY updated_at DESC",
                (like, like),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT title, content, updated_at FROM notes ORDER BY updated_at DESC"
            ).fetchall()

    notes = [
        {"title": r[0], "content": r[1], "updated_at": r[2]} for r in rows
    ]
    return json.dumps({"count": len(notes), "notes": notes})


@mcp.tool()
def delete_note(title: str) -> str:
    """Delete a saved note by exact title."""
    clean_title = title.strip()
    with _get_notes_conn() as conn:
        cur = conn.execute("DELETE FROM notes WHERE title = ?", (clean_title,))
        conn.commit()
    if cur.rowcount == 0:
        return json.dumps({"status": "not_found", "title": clean_title})
    return json.dumps({"status": "deleted", "title": clean_title})


@mcp.tool()
def fetch_wikipedia_summary(topic: str) -> str:
    """Fetch a concise encyclopedic summary from Wikipedia for a topic, person, concept, or place."""
    clean_topic = topic.strip().replace(" ", "_")
    if not clean_topic:
        return json.dumps({"error": "Topic cannot be empty."})

    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(clean_topic)}"
    headers = {"User-Agent": "MultiUtilityChatbotMCP/1.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 404:
            return json.dumps({"error": f"No Wikipedia page found for '{topic}'."})
        resp.raise_for_status()
        data = resp.json()
        return json.dumps(
            {
                "title": data.get("title"),
                "description": data.get("description"),
                "summary": data.get("extract"),
                "url": data.get("content_urls", {}).get("desktop", {}).get("page"),
            }
        )
    except Exception as exc:
        return json.dumps({"error": f"Wikipedia lookup failed: {exc}"})


if __name__ == "__main__":
    mcp.run(transport="stdio")
