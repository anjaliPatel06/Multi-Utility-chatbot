"""SMTP Email MCP Server using the official FastMCP SDK."""

from __future__ import annotations


import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from email.message import EmailMessage
import json
import os
from pathlib import Path
import re
import smtplib
import ssl
from typing import Dict

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from backend.paths import ROOT_DIR as BASE_DIR
load_dotenv(BASE_DIR / ".env", override=False)

mcp = FastMCP("multi-utility-email-mcp")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _infer_smtp_host(smtp_user: str) -> str:
    explicit = os.getenv("SMTP_HOST", "").strip()
    if explicit:
        return explicit
    domain = smtp_user.split("@", 1)[-1].lower() if "@" in smtp_user else ""
    provider_defaults: Dict[str, str] = {
        "gmail.com": "smtp.gmail.com",
        "googlemail.com": "smtp.gmail.com",
        "outlook.com": "smtp-mail.outlook.com",
        "hotmail.com": "smtp-mail.outlook.com",
        "live.com": "smtp-mail.outlook.com",
        "yahoo.com": "smtp.mail.yahoo.com",
    }
    return provider_defaults.get(domain, "")


def _email_config_status() -> Dict[str, object]:
    load_dotenv(BASE_DIR / ".env", override=True)
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_password = os.getenv("SMTP_PASSWORD", "").strip()
    smtp_host = _infer_smtp_host(smtp_user)
    raw_port = os.getenv("SMTP_PORT", "587").strip() or "587"
    try:
        smtp_port = int(raw_port)
    except ValueError:
        smtp_port = 587
    smtp_from = os.getenv("SMTP_FROM", "").strip() or smtp_user
    test_recipient = os.getenv("TEST_EMAIL_RECIPIENT", "").strip()
    return {
        "smtp_host": smtp_host or None,
        "smtp_port": smtp_port,
        "smtp_user_configured": bool(smtp_user),
        "smtp_password_configured": bool(smtp_password),
        "smtp_from": smtp_from or None,
        "test_email_recipient_configured": bool(test_recipient and _EMAIL_RE.match(test_recipient)),
        "ready_to_send": bool(smtp_host and smtp_user and smtp_password),
    }


@mcp.tool()
def check_email_configuration() -> str:
    """Check whether SMTP credentials and TEST_EMAIL_RECIPIENT are configured in .env without exposing secrets."""
    return json.dumps(_email_config_status())


@mcp.tool()
def send_email(to: str, subject: str, body: str, cc: str = "") -> str:
    """Send a real email via configured SMTP credentials in .env (HIGH RISK — requires HITL approval)."""
    load_dotenv(BASE_DIR / ".env", override=True)

    raw_to = (to or "").strip()
    if not raw_to or "configured test recipient" in raw_to.lower():
        raw_to = os.getenv("TEST_EMAIL_RECIPIENT", "").strip()

    if not raw_to or not _EMAIL_RE.match(raw_to):
        return json.dumps(
            {
                "status": "error",
                "error": (
                    "Invalid or missing recipient email address. Specify a real recipient email "
                    "or set TEST_EMAIL_RECIPIENT in .env."
                ),
            }
        )

    clean_subject = (subject or "").strip()
    clean_body = (body or "").strip()
    if not clean_subject:
        return json.dumps({"status": "error", "error": "Email subject cannot be empty."})
    if not clean_body:
        return json.dumps({"status": "error", "error": "Email body cannot be empty."})

    clean_cc = (cc or "").strip()
    if clean_cc and not _EMAIL_RE.match(clean_cc):
        return json.dumps({"status": "error", "error": f"Invalid CC email address: '{clean_cc}'."})

    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_password = os.getenv("SMTP_PASSWORD", "").strip()
    smtp_host = _infer_smtp_host(smtp_user)
    raw_port = os.getenv("SMTP_PORT", "587").strip() or "587"
    try:
        smtp_port = int(raw_port)
    except ValueError:
        smtp_port = 587
    smtp_from = os.getenv("SMTP_FROM", "").strip() or smtp_user

    missing_env = []
    if not smtp_host:
        missing_env.append("SMTP_HOST")
    if not smtp_user:
        missing_env.append("SMTP_USER")
    if not smtp_password:
        missing_env.append("SMTP_PASSWORD")

    if missing_env:
        return json.dumps(
            {
                "status": "error",
                "error": (
                    "SMTP credentials are not configured in .env. Set "
                    + ", ".join(missing_env)
                    + " (and optionally SMTP_PORT, SMTP_FROM, TEST_EMAIL_RECIPIENT) to deliver emails."
                ),
            }
        )

    msg = EmailMessage()
    msg["From"] = smtp_from
    msg["To"] = raw_to
    if clean_cc:
        msg["Cc"] = clean_cc
    msg["Subject"] = clean_subject
    msg.set_content(clean_body)

    try:
        context = ssl.create_default_context()
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=15, context=context) as server:
                server.login(smtp_user, smtp_password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
                server.ehlo()
                server.starttls(context=context)
                server.ehlo()
                server.login(smtp_user, smtp_password)
                server.send_message(msg)
    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "error": f"SMTP delivery failed ({type(exc).__name__}): {exc}",
            }
        )

    return json.dumps(
        {
            "status": "sent",
            "to": raw_to,
            "cc": clean_cc or None,
            "subject": clean_subject,
            "smtp_host": smtp_host,
        }
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
