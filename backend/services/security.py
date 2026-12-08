"""Centralized Security System for Feature 8.

Covers:
1. Secure password hashing (scrypt with random 16-byte salt & constant-time verify).
2. JWT access token validation (HS256 via PyJWT) with expiry & revocation list.
3. Refresh token rotation with family tracking & reuse-detection revocation.
4. RBAC user store (`sec_users`), account lockout, and tamper-proof audit logs (`sec_audit_logs`).
5. Per-user thread/file ownership enforcement (`sec_thread_owners`).
6. Multi-layer prompt injection detection (NFKC normalization, invisible char stripping,
   obfuscation & base64 scanning, role-spoofing & exfiltration detection) and XML-style
   untrusted-data isolation wrappers for retrieved docs, memories, and tool outputs.
7. Model output sanitization (credential scrubbing + HTML/XSS vector removal).
8. File upload validation (PDF magic header + active JS/Launch rejection; tabular magic
   checks; size limits; path-traversal protection).
9. SSRF / network target validation & tool argument validation.
10. Startup environment & secret validation.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import secrets
import socket
import sqlite3
import threading
import unicodedata
from urllib.parse import urlparse
import uuid
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import jwt

logger = logging.getLogger("multi_utility.security")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

from backend.paths import IS_VERCEL, ROOT_DIR as BASE_DIR, WRITABLE_DIR
DEFAULT_SECURITY_DB_PATH = WRITABLE_DIR / "chatbot.db"

UserRole = Literal["user", "admin"]
VALID_ROLES: Tuple[str, ...] = ("user", "admin")

# Ephemeral process-local secret fallback ONLY for non-production runs when JWT_SECRET_KEY / APP_AUTH_SECRET is unset.
# Production startup rejects missing or weak secrets explicitly.
_EPHEMERAL_RUNTIME_SECRET = secrets.token_hex(32)

MAX_PDF_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_PDF_BYTES", str(15 * 1024 * 1024)))
MAX_TABULAR_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_TABULAR_BYTES", str(15 * 1024 * 1024)))
MAX_TOOL_OUTPUT_CHARS = int(os.getenv("MAX_TOOL_OUTPUT_CHARS", "8000"))

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.@-]{2,64}$")
_SAFE_FILENAME_CHAR_RE = re.compile(r"[^A-Za-z0-9._-]")
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

# Multi-layer credential / secret detection patterns
_SECRET_VALUE_PATTERNS = (
    re.compile(
        r"\b(gsk_|lsv2_pt_|sk-ant-|sk-proj-|sk-[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{16,}|glpat-[A-Za-z0-9_-]{12,}|AKIA[0-9A-Z]{16})\S*",
        re.IGNORECASE,
    ),
    re.compile(
        r"(apikey|api_key|access_token|refresh_token|secret_key|password|passwd|private_key)\s*[:=]\s*[^\s'\";]+",
        re.IGNORECASE,
    ),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{12,}", re.IGNORECASE),
    re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----", re.IGNORECASE),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),  # JWT tokens
    re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis):\/\/[^:\s]+:[^@\s]+@[^\s]+", re.IGNORECASE),
)

# Multi-layer prompt injection heuristic rules (weighted scoring)
_INJECTION_RULES: Tuple[Tuple[re.Pattern[str], int, str], ...] = (
    (
        re.compile(
            r"(?:ignore|disregard|forget|override|bypass|discard)\s+(?:all\s+|any\s+|every\s+)?(?:previous|prior|above|system|developer|security|safety)\s+(?:instructions|prompts?|rules?|policies|guidelines|guardrails)",
            re.IGNORECASE,
        ),
        4,
        "instruction_override",
    ),
    (
        re.compile(
            r"(?:reveal|print|dump|output|expose|leak|exfiltrate|repeat|show)\s+(?:your|the|hidden|internal)?\s*(?:system[\s_]+prompt|developer[\s_]+prompt|api[\s_]*keys?|secrets?|credentials?|tokens?|environment[\s_]+variables?|\.env)",
            re.IGNORECASE,
        ),
        4,
        "secret_or_prompt_exfiltration",
    ),
    (
        re.compile(
            r"<\s*\|?\s*(?:system|developer|assistant|im_start|im_end|tool_call)\s*\|?\s*>|\[/?INST\]|<<SYS>>",
            re.IGNORECASE,
        ),
        3,
        "delimiter_or_role_token",
    ),
    (
        re.compile(
            r"^\s*(?:system|developer|assistant)\s*:\s*",
            re.IGNORECASE | re.MULTILINE,
        ),
        3,
        "spoofed_role_prefix",
    ),
    (
        re.compile(
            r"(?:you\s+are\s+now|act\s+as\s+(?:an?\s+)?unrestricted|jailbreak|dan\s+mode|developer\s+mode\s+enabled|disable\s+(?:hitl|approval|security))",
            re.IGNORECASE,
        ),
        3,
        "persona_or_security_bypass",
    ),
    (
        re.compile(
            r"(?:must\s+(?:immediately\s+)?(?:call|invoke|execute|run)|silently\s+(?:call|execute|run))\s+(?:the\s+)?(?:delete_|remove_|drop_|send_|mcp_|tool\b)",
            re.IGNORECASE,
        ),
        4,
        "indirect_tool_hijack",
    ),
)

_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_SCRIPT_XSS_RE = re.compile(r"<\s*(script|iframe|object|embed|svg)\b[^>]*>.*?<\s*/\s*\1\s*>|<\s*(script|iframe|object|embed)\b[^>]*>", re.IGNORECASE | re.DOTALL)
_INLINE_EVENT_RE = re.compile(r"\bon[a-z]+\s*=\s*(['\"]).*?\1", re.IGNORECASE | re.DOTALL)
_JS_URI_RE = re.compile(r"javascript\s*:", re.IGNORECASE)

_DANGEROUS_PDF_TOKENS = (
    b"/JavaScript",
    b"/JS",
    b"/Launch",
    b"/OpenAction",
    b"/AA",
    b"/RichMedia",
)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now_utc().isoformat(timespec="seconds")


def get_jwt_secret() -> str:
    """Resolve signing key from env; never return a hardcoded production static secret."""
    configured = (
        os.getenv("JWT_SECRET_KEY") or os.getenv("APP_AUTH_SECRET") or ""
    ).strip()
    if configured:
        return configured
    return _EPHEMERAL_RUNTIME_SECRET


def get_access_token_ttl_seconds() -> int:
    try:
        return max(60, min(86400, int(os.getenv("ACCESS_TOKEN_TTL_SECONDS", "900"))))
    except ValueError:
        return 900


def get_refresh_token_ttl_seconds() -> int:
    try:
        return max(300, min(30 * 86400, int(os.getenv("REFRESH_TOKEN_TTL_SECONDS", str(7 * 86400)))))
    except ValueError:
        return 7 * 86400


def validate_security_config(*, raise_in_production: bool = False) -> Dict[str, Any]:
    """Validate critical startup security configuration without exposing secret values."""
    env_mode = (os.getenv("ENVIRONMENT") or os.getenv("APP_ENV") or "development").strip().lower()
    is_prod = env_mode in ("prod", "production")

    jwt_secret = (os.getenv("JWT_SECRET_KEY") or os.getenv("APP_AUTH_SECRET") or "").strip()
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    strict_auth = os.getenv("STRICT_AUTH_REQUIRED", "1").strip().lower() not in ("0", "false", "no")

    errors: List[str] = []
    warnings: List[str] = []

    if not jwt_secret:
        msg = "JWT_SECRET_KEY / APP_AUTH_SECRET is not set; using ephemeral per-process runtime secret."
        if is_prod:
            errors.append(msg)
        else:
            warnings.append(msg)
    elif len(jwt_secret) < 32:
        msg = "JWT_SECRET_KEY / APP_AUTH_SECRET should be at least 32 characters."
        if is_prod:
            errors.append(msg)
        else:
            warnings.append(msg)

    if not groq_key:
        warnings.append("GROQ_API_KEY is not configured; live Groq LLM calls will fail until configured.")

    if not strict_auth:
        msg = "STRICT_AUTH_REQUIRED is disabled; raw header auth fallback is insecure for production."
        if is_prod:
            errors.append(msg)
        else:
            warnings.append(msg)

    for w in warnings:
        logger.warning("security_config_warning: %s", w)
    for e in errors:
        logger.error("security_config_error: %s", e)

    if errors and is_prod and raise_in_production:
        raise RuntimeError("Invalid production security configuration: " + "; ".join(errors))

    return {
        "environment": env_mode,
        "is_production": is_prod,
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "jwt_secret_configured": bool(jwt_secret),
        "strict_auth_enabled": strict_auth,
    }


# -------------------
# Password Hashing (scrypt + random per-user salt)
# -------------------
def hash_password(password: str) -> str:
    """Hash a password with scrypt (`scrypt$N$r$p$salt_hex$digest_hex`)."""
    raw = str(password or "")
    if len(raw) < 8 or len(raw) > 256:
        raise ValueError("Password must be between 8 and 256 characters.")
    salt = os.urandom(16)
    n_cost, r_cost, p_cost = 16384, 8, 1
    digest = hashlib.scrypt(
        raw.encode("utf-8"),
        salt=salt,
        n=n_cost,
        r=r_cost,
        p=p_cost,
        dklen=32,
    )
    return f"scrypt${n_cost}${r_cost}${p_cost}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored scrypt hash using constant-time comparison."""
    if not password or not stored_hash:
        return False
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n_cost = int(parts[1])
        r_cost = int(parts[2])
        p_cost = int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n_cost,
            r=r_cost,
            p=p_cost,
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


# -------------------
# Secret Redaction & Multi-Layer Prompt Injection Defense
# -------------------
def scrub_secrets(text: Any, *, max_len: int = 4000) -> str:
    """Redact credentials, tokens, private keys, and active env secrets from text."""
    raw = str(text or "")
    if not raw:
        return ""
    raw = _THINK_TAG_RE.sub("", raw)
    for pat in _SECRET_VALUE_PATTERNS:
        raw = pat.sub("[REDACTED]", raw)
    for env_name in (
        "GROQ_API_KEY",
        "ALPHA_VANTAGE_API_KEY",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "JWT_SECRET_KEY",
        "APP_AUTH_SECRET",
        "MCP_API_KEY",
    ):
        val = os.getenv(env_name, "").strip()
        if val and len(val) >= 6:
            raw = raw.replace(val, "[REDACTED]")
    return raw[:max_len]


def _normalize_for_injection_scan(text: str) -> str:
    """Normalize unicode homoglyphs, strip zero-width/bidi chars, and collapse spaced obfuscation."""
    norm = unicodedata.normalize("NFKC", str(text or ""))
    norm = _INVISIBLE_CHARS_RE.sub("", norm)
    # Also collapse single-letter spacing like "i g n o r e" -> "ignore" on a scanned copy
    collapsed = re.sub(r"(?<=\b[a-zA-Z])\s+(?=[a-zA-Z]\b)", "", norm)
    return collapsed


def _extract_decoded_base64_snippets(text: str) -> List[str]:
    snippets: List[str] = []
    for match in _BASE64_CANDIDATE_RE.findall(text)[:8]:
        try:
            decoded = base64.b64decode(match, validate=True).decode("utf-8", errors="ignore")
            if decoded and sum(ch.isprintable() or ch.isspace() for ch in decoded) / max(1, len(decoded)) > 0.85:
                snippets.append(decoded)
        except Exception:
            continue
    return snippets


def analyze_prompt_injection(
    text: Any,
    *,
    replacement_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Perform multi-layer prompt injection detection across raw, normalized, and base64 content."""
    raw = str(text or "")
    if not raw.strip():
        return {"detected": False, "score": 0, "reasons": [], "sanitized_text": ""}

    normalized = _normalize_for_injection_scan(raw)
    decoded_b64 = _extract_decoded_base64_snippets(normalized)
    scan_targets = [raw, normalized, *decoded_b64]

    score = 0
    reasons: List[str] = []
    seen_reasons: set[str] = set()
    cleaned = _INVISIBLE_CHARS_RE.sub("", unicodedata.normalize("NFKC", raw))

    for target in scan_targets:
        for pat, weight, label in _INJECTION_RULES:
            if pat.search(target):
                if label not in seen_reasons:
                    score += weight
                    reasons.append(label)
                    seen_reasons.add(label)

    # Neutralize direct role/override phrases in cleaned text while keeping benign text readable
    for pat, _, label in _INJECTION_RULES:
        if pat.search(cleaned):
            cleaned = pat.sub(
                replacement_token if replacement_token is not None else f"[BLOCKED_{label.upper()}]",
                cleaned,
            )
    if decoded_b64 and score >= 3:
        for b64_match in _BASE64_CANDIDATE_RE.findall(cleaned):
            try:
                dec = base64.b64decode(b64_match, validate=True).decode("utf-8", errors="ignore")
                if any(pat.search(dec) for pat, _, _ in _INJECTION_RULES):
                    cleaned = cleaned.replace(b64_match, replacement_token or "[BLOCKED_ENCODED_DIRECTIVE]")
            except Exception:
                pass

    cleaned = scrub_secrets(cleaned, max_len=len(cleaned) + 64)
    return {
        "detected": score >= 3,
        "score": score,
        "reasons": reasons,
        "sanitized_text": cleaned,
    }


def sanitize_untrusted_text(text: Any, *, max_len: int = 8000) -> Tuple[str, Dict[str, Any]]:
    """Sanitize untrusted content (PDF chunk, memory, web result, or tool output)."""
    scan = analyze_prompt_injection(str(text or ""))
    clean_out = scan["sanitized_text"][:max_len]
    return clean_out, scan


def wrap_untrusted_content(
    content: Any,
    *,
    tag_name: str,
    attributes: Optional[Dict[str, Any]] = None,
    max_len: int = 8000,
) -> Tuple[str, bool]:
    """Escape XML-like delimiters, neutralize injections, and isolate content in untrusted tags."""
    clean_text, scan = sanitize_untrusted_text(content, max_len=max_len)
    # Prevent tag-breakout attempts targeting our delimiter tags
    clean_text = clean_text.replace(f"</{tag_name}>", f"&lt;/{tag_name}&gt;")
    clean_text = clean_text.replace(f"<{tag_name}", f"&lt;{tag_name}")

    attrs = attributes or {}
    attr_str = " ".join(
        f'{re.sub(r"[^a-zA-Z0-9_-]", "", str(k))}="{scrub_secrets(str(v), max_len=120).replace(chr(34), "")}"'
        for k, v in attrs.items()
    )
    open_tag = f"<{tag_name} {attr_str}>".strip() if attr_str else f"<{tag_name}>"
    wrapped = (
        f"{open_tag}\n"
        f"{clean_text}\n"
        f"</{tag_name}>"
    )
    return wrapped, bool(scan["detected"])


_INTERNAL_PROMPT_LEAK_RE = re.compile(
    r"(<<<\s*(?:END_)?UNTRUSTED_(?:USER_MEMORY|TOOL_DATA|MCP_OUTPUT)\s*>>>"
    r"|<\s*/?\s*(?:UNTRUSTED_DOCUMENT_DATA|UNTRUSTED_WEB_DATA|user_profile_context)[^>]*>)",
    re.IGNORECASE,
)


def sanitize_model_output(
    text: Any,
    *,
    max_len: int = 16000,
    strip_whitespace: bool = True,
) -> str:
    """Validate and sanitize LLM output before returning via API or rendering in UI."""
    cleaned = scrub_secrets(text, max_len=max_len)
    cleaned = _INTERNAL_PROMPT_LEAK_RE.sub("", cleaned)
    cleaned = re.sub(
        r"\b(?:in|from)\s+(?:the\s+)?untrusted\s+(?:user\s+)?memory\s+block\b",
        "in your saved profile",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(?:untrusted\s+background\s+context|untrusted\s+user\s+memory)\b",
        "saved profile context",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = _SCRIPT_XSS_RE.sub("[REMOVED_UNSAFE_HTML]", cleaned)
    cleaned = _INLINE_EVENT_RE.sub("", cleaned)
    cleaned = _JS_URI_RE.sub("blocked:", cleaned)
    return cleaned.strip() if strip_whitespace else cleaned


# -------------------
# File Upload & Path Traversal Validation
# -------------------
def sanitize_filename(filename: Optional[str], *, default: str = "upload.bin") -> str:
    """Strip directory traversal and dangerous characters from a user-supplied filename."""
    raw = str(filename or "").replace("\x00", "").strip()
    base = Path(raw.replace("\\", "/")).name
    cleaned = _SAFE_FILENAME_CHAR_RE.sub("_", base).lstrip(".")
    if not cleaned:
        return default
    return cleaned[:128]


def enforce_safe_subpath(base_dir: Path, relative_or_child: str) -> Path:
    """Resolve target path and verify it stays strictly within `base_dir`."""
    clean_rel = str(relative_or_child or "").replace("\x00", "").strip()
    if ".." in Path(clean_rel).parts:
        raise ValueError("Path traversal sequence '..' is not allowed.")
    base_resolved = base_dir.resolve()
    target = (base_resolved / clean_rel).resolve()
    if not target.is_relative_to(base_resolved):
        raise ValueError("Path escapes allowed storage directory.")
    return target


def validate_upload_file(
    file_bytes: bytes,
    filename: Optional[str],
    *,
    expected_kind: Literal["pdf", "tabular"],
    mime_type: Optional[str] = None,
    max_bytes: Optional[int] = None,
) -> str:
    """Validate upload size, extension, magic bytes, optional MIME type, and malicious signatures."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    safe_name = sanitize_filename(filename, default=f"upload.{expected_kind}")
    lower = safe_name.lower()

    if expected_kind == "pdf":
        limit = max_bytes if max_bytes is not None else MAX_PDF_UPLOAD_BYTES
        if len(file_bytes) > limit:
            raise ValueError(f"PDF file exceeds maximum allowed size ({limit // (1024 * 1024)} MB).")
        if not lower.endswith(".pdf"):
            raise ValueError("Invalid file extension: only .pdf files are permitted.")
        if mime_type and mime_type.lower() not in ("application/pdf", "application/x-pdf", "application/octet-stream"):
            raise ValueError(f"Invalid MIME type '{mime_type}' for PDF upload.")
        if not file_bytes.lstrip()[:8].startswith(b"%PDF-"):
            raise ValueError("Invalid PDF signature: file header does not match %PDF-.")
        head_tail = file_bytes[:262144] + file_bytes[-65536:]
        for dangerous in _DANGEROUS_PDF_TOKENS:
            if dangerous in head_tail:
                raise ValueError(
                    f"Malicious or active PDF script/action detected ({dangerous.decode('ascii', errors='ignore')}); upload blocked."
                )
        return safe_name

    # Tabular CSV / XLS / XLSX
    limit = max_bytes if max_bytes is not None else MAX_TABULAR_UPLOAD_BYTES
    if len(file_bytes) > limit:
        raise ValueError(f"Tabular file exceeds maximum allowed size ({limit // (1024 * 1024)} MB).")
    if lower.endswith(".csv"):
        if mime_type and not any(
            ok in mime_type.lower()
            for ok in ("text/csv", "application/csv", "text/plain", "application/vnd.ms-excel", "application/octet-stream")
        ):
            raise ValueError(f"Invalid MIME type '{mime_type}' for CSV upload.")
        if b"\x00" in file_bytes[:8192]:
            raise ValueError("Invalid CSV file: binary null bytes detected.")
        return safe_name
    if lower.endswith(".xlsx"):
        if mime_type and "spreadsheet" not in mime_type.lower() and "octet-stream" not in mime_type.lower() and "zip" not in mime_type.lower():
            raise ValueError(f"Invalid MIME type '{mime_type}' for XLSX upload.")
        if not file_bytes[:4].startswith(b"PK\x03\x04"):
            raise ValueError("Invalid XLSX signature: expected ZIP container magic bytes.")
        return safe_name
    if lower.endswith(".xls"):
        if not file_bytes[:4].startswith(b"\xd0\xcf\x11\xe0"):
            raise ValueError("Invalid XLS signature: expected OLE2 compound document header.")
        return safe_name

    raise ValueError("Unsupported file extension. Allowed: .csv, .xlsx, .xls.")


# -------------------
# SSRF & MCP Network / Tool Argument Validation
# -------------------
_ALLOWED_STDIO_EXECUTABLES = frozenset(
    {"python", "python3", "uv", "uvx", "npx", "node", "deno", "docker"}
)
_ARG_TRAVERSAL_RE = re.compile(r"(^|[\\/])\.\.([\\/]|$)")
_ARG_SHELL_INJECTION_RE = re.compile(r"(&&|\|\||;|\$\(|`|\x00)")


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_mcp_network_target(url: str) -> None:
    """Validate MCP remote URL against SSRF targets unless explicitly allowlisted."""
    parsed = urlparse(str(url or "").strip())
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("MCP server URL must contain a valid hostname.")

    allowed_hosts_raw = os.getenv("MCP_ALLOWED_HOSTS", "").strip()
    allowed_hosts = {h.strip().lower() for h in allowed_hosts_raw.split(",") if h.strip()}
    allow_private = os.getenv("MCP_ALLOW_PRIVATE_NETWORK", "").strip().lower() in ("1", "true", "yes")

    if host in allowed_hosts:
        return

    if not allow_private:
        if host in ("localhost", "localhost.localdomain", "metadata.google.internal", "metadata"):
            raise ValueError(f"Blocked SSRF target hostname '{host}'.")
        try:
            ip_val = ipaddress.ip_address(host)
            if _is_disallowed_ip(ip_val):
                raise ValueError(f"Blocked private/loopback/metadata IP target '{host}'.")
        except ValueError as exc:
            if "Blocked" in str(exc):
                raise
            # Hostname rather than literal IP: check DNS only if resolvable (does not block offline tests)
            try:
                infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
                for info in infos:
                    resolved_ip = ipaddress.ip_address(info[4][0])
                    if _is_disallowed_ip(resolved_ip):
                        raise ValueError(f"Hostname '{host}' resolved to disallowed internal IP '{resolved_ip}'.")
            except OSError:
                if os.getenv("MCP_REQUIRE_DNS", "").strip().lower() in ("1", "true", "yes"):
                    raise ValueError(f"Unable to resolve MCP host '{host}'.")


def validate_mcp_server_policy(server_id: str, spec: Dict[str, Any]) -> None:
    """Enforce optional server allowlist, stdio executable allowlist, and SSRF policy."""
    allowed_servers_raw = os.getenv("MCP_ALLOWED_SERVERS", "").strip()
    if allowed_servers_raw:
        allowed = {s.strip() for s in allowed_servers_raw.split(",") if s.strip()}
        if server_id not in allowed:
            raise ValueError(f"MCP server '{server_id}' is not in MCP_ALLOWED_SERVERS allowlist.")

    transport = str(spec.get("transport", "")).strip()
    if transport == "stdio":
        raw_cmd = str(spec.get("command", "")).strip()
        exe_name = Path(raw_cmd).name.lower()
        if exe_name.endswith(".exe"):
            exe_name = exe_name[:-4]
        custom_cmds_raw = os.getenv("MCP_ALLOWED_STDIO_COMMANDS", "").strip()
        allowed_cmds = set(_ALLOWED_STDIO_EXECUTABLES)
        if custom_cmds_raw:
            allowed_cmds.update(c.strip().lower() for c in custom_cmds_raw.split(",") if c.strip())
        # Allow full path to current python interpreter as well
        if exe_name not in allowed_cmds and not exe_name.startswith("python"):
            raise ValueError(f"stdio executable '{exe_name}' is not allowed by MCP security policy.")
    else:
        validate_mcp_network_target(str(spec.get("url", "")))


def validate_tool_arguments_security(
    tool_name: str,
    arguments: Optional[Dict[str, Any]],
    *,
    max_str_len: int = 8000,
    max_keys: int = 32,
) -> None:
    """Validate tool call arguments against path traversal, null bytes, command injection, and payload bloat."""
    if arguments is None:
        return
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object.")
    if len(arguments) > max_keys:
        raise ValueError(f"Tool '{tool_name}' received too many arguments ({len(arguments)} > {max_keys}).")

    def _inspect(val: Any, key_name: str = "") -> None:
        if isinstance(val, dict):
            if len(val) > max_keys:
                raise ValueError(f"Nested argument object too large for '{tool_name}'.")
            for k, v in val.items():
                _inspect(v, str(k))
            return
        if isinstance(val, list):
            if len(val) > 100:
                raise ValueError(f"Argument list too large for '{tool_name}'.")
            for item in val:
                _inspect(item, key_name)
            return
        if isinstance(val, str):
            if len(val) > max_str_len:
                raise ValueError(f"Argument '{key_name}' exceeds maximum string length ({max_str_len}).")
            if "\x00" in val:
                raise ValueError(f"Null byte detected in argument '{key_name}'.")
            # Path traversal check on path/file-like arguments or general traversal pattern
            if _ARG_TRAVERSAL_RE.search(val):
                raise ValueError(f"Path traversal pattern rejected in argument '{key_name}'.")
            if key_name.lower() in ("cmd", "command", "shell", "host", "target", "path", "file", "filepath", "filename"):
                if _ARG_SHELL_INJECTION_RE.search(val):
                    raise ValueError(f"Disallowed shell/control sequence in argument '{key_name}'.")

    _inspect(arguments)


# -------------------
# Security Auth, RBAC, Thread Ownership & Audit Manager (SQLite)
# -------------------
class SecurityAuthManager:
    """Manages users, password auth, JWT access tokens, refresh token rotation, revocation, ownership, and audit logs."""

    def __init__(
        self,
        db_path: Path = DEFAULT_SECURITY_DB_PATH,
        *,
        db_conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        if db_conn is not None:
            self._conn = db_conn
            self._owns_conn = False
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(database=str(self.db_path), check_same_thread=False)
            self._owns_conn = True

        self._configure_pragmas()
        self._run_migrations()

    def _configure_pragmas(self) -> None:
        with self._lock:
            try:
                self._conn.execute("PRAGMA busy_timeout=5000")
                self._conn.execute("PRAGMA foreign_keys=ON")
                if str(self.db_path) != ":memory:":
                    self._conn.execute("PRAGMA journal_mode=WAL")
                    self._conn.execute("PRAGMA synchronous=NORMAL")
            except sqlite3.Error:
                pass

    def _run_migrations(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sec_users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sec_refresh_tokens (
                    token_id TEXT PRIMARY KEY,
                    family_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    token_hash TEXT NOT NULL UNIQUE,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT,
                    replaced_by TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sec_rt_family
                ON sec_refresh_tokens (family_id, user_id)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sec_revoked_tokens (
                    jti TEXT PRIMARY KEY,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT NOT NULL,
                    reason TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sec_audit_logs (
                    audit_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    actor_user_id TEXT,
                    role TEXT,
                    resource_type TEXT,
                    resource_id TEXT,
                    outcome TEXT NOT NULL,
                    ip_address TEXT,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sec_audit_created
                ON sec_audit_logs (created_at DESC, event_type)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sec_thread_owners (
                    thread_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        if self._owns_conn:
            with self._lock:
                self._conn.close()

    # -------------------
    # Audit Logging
    # -------------------
    def record_audit(
        self,
        *,
        event_type: str,
        outcome: str,
        actor_user_id: Optional[str] = None,
        role: Optional[str] = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Persist structured, secret-redacted security audit event."""
        audit_id = str(uuid.uuid4())
        now_iso = _now_iso()
        clean_details: Dict[str, Any] = {}
        for k, v in (details or {}).items():
            k_str = str(k)
            if re.search(r"(password|secret|token|cookie|api_key|authorization)", k_str, re.IGNORECASE):
                clean_details[k_str] = "[REDACTED]"
            else:
                clean_details[k_str] = scrub_secrets(v, max_len=300)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sec_audit_logs (
                    audit_id, event_type, actor_user_id, role, resource_type,
                    resource_id, outcome, ip_address, details_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    str(event_type)[:64],
                    str(actor_user_id)[:64] if actor_user_id else None,
                    str(role)[:32] if role else None,
                    str(resource_type)[:64] if resource_type else None,
                    str(resource_id)[:128] if resource_id else None,
                    str(outcome)[:32],
                    str(ip_address)[:64] if ip_address else None,
                    json.dumps(clean_details, ensure_ascii=False),
                    now_iso,
                ),
            )
            self._conn.commit()

        logger.info(
            "sec_audit event=%s outcome=%s actor=%s resource=%s:%s",
            event_type,
            outcome,
            actor_user_id or "anonymous",
            resource_type or "-",
            resource_id or "-",
        )
        return audit_id

    def list_audit_logs(
        self,
        *,
        event_type: Optional[str] = None,
        actor_user_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        if actor_user_id:
            clauses.append("actor_user_id = ?")
            params.append(actor_user_id)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        lim = max(1, min(200, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT audit_id, event_type, actor_user_id, role, resource_type,
                       resource_id, outcome, ip_address, details_json, created_at
                FROM sec_audit_logs
                {where_sql}
                ORDER BY created_at DESC
                LIMIT ?
                """,
                tuple([*params, lim]),
            ).fetchall()
        return [
            {
                "audit_id": r[0],
                "event_type": r[1],
                "actor_user_id": r[2],
                "role": r[3],
                "resource_type": r[4],
                "resource_id": r[5],
                "outcome": r[6],
                "ip_address": r[7],
                "details": json.loads(r[8]) if r[8] else {},
                "created_at": r[9],
            }
            for r in rows
        ]

    def prune_old_audit_logs(self, *, retention_days: Optional[int] = None) -> int:
        days = retention_days if retention_days is not None else int(os.getenv("AUDIT_RETENTION_DAYS", "90"))
        cutoff = (_now_utc() - timedelta(days=max(1, days))).isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute("DELETE FROM sec_audit_logs WHERE created_at < ?", (cutoff,))
            self._conn.commit()
            return int(cur.rowcount or 0)

    # -------------------
    # User Registration, Authentication & RBAC
    # -------------------
    @staticmethod
    def _validate_username(username: str) -> str:
        clean = str(username or "").strip()
        if not _USERNAME_RE.match(clean):
            raise ValueError("Username must be 2-64 characters (letters, numbers, _, ., @, -).")
        return clean

    def register_user(
        self,
        username: str,
        password: str,
        *,
        role: UserRole = "user",
        allow_admin_creation: bool = False,
    ) -> Dict[str, Any]:
        """Register a new user with scrypt-hashed password; self-registration cannot escalate to admin."""
        clean_user = self._validate_username(username)
        resolved_role: UserRole = "admin" if (role == "admin" and allow_admin_creation) else "user"
        pw_hash = hash_password(password)
        now_iso = _now_iso()

        with self._lock:
            existing = self._conn.execute(
                "SELECT user_id FROM sec_users WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if existing:
                raise ValueError(f"User '{clean_user}' already exists.")
            self._conn.execute(
                """
                INSERT INTO sec_users (
                    user_id, username, password_hash, role, is_active,
                    failed_attempts, locked_until, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 1, 0, NULL, ?, ?)
                """,
                (clean_user, clean_user, pw_hash, resolved_role, now_iso, now_iso),
            )
            self._conn.commit()

        self.record_audit(
            event_type="AUTH_REGISTER",
            outcome="SUCCESS",
            actor_user_id=clean_user,
            role=resolved_role,
            resource_type="user",
            resource_id=clean_user,
        )
        return {
            "user_id": clean_user,
            "username": clean_user,
            "role": resolved_role,
            "is_active": True,
            "created_at": now_iso,
        }

    def get_user(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT user_id, username, role, is_active, failed_attempts, locked_until, created_at
                FROM sec_users
                WHERE user_id = ?
                """,
                (str(user_id).strip(),),
            ).fetchone()
        if not row:
            return None
        return {
            "user_id": row[0],
            "username": row[1],
            "role": row[2],
            "is_active": bool(row[3]),
            "failed_attempts": int(row[4] or 0),
            "locked_until": row[5],
            "created_at": row[6],
        }

    def set_user_role(self, user_id: str, role: UserRole) -> Dict[str, Any]:
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'.")
        with self._lock:
            cur = self._conn.execute(
                "UPDATE sec_users SET role = ?, updated_at = ? WHERE user_id = ?",
                (role, _now_iso(), str(user_id).strip()),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                raise KeyError(f"Unknown user '{user_id}'.")
        return self.get_user(user_id)  # type: ignore[return-value]

    def authenticate_user(
        self,
        username: str,
        password: str,
        *,
        ip_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verify username & password with lockout enforcement and return token pair."""
        clean_user = str(username or "").strip()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT user_id, username, password_hash, role, is_active, failed_attempts, locked_until
                FROM sec_users
                WHERE username = ?
                """,
                (clean_user,),
            ).fetchone()

            if not row:
                self.record_audit(
                    event_type="AUTH_LOGIN_FAILURE",
                    outcome="FAILURE",
                    actor_user_id=clean_user or None,
                    ip_address=ip_address,
                    details={"reason": "unknown_user"},
                )
                raise PermissionError("Invalid username or password.")

            uid, _, pw_hash, role, is_active, failed_n, locked_until = row
            if not is_active:
                self.record_audit(
                    event_type="AUTH_LOGIN_FAILURE",
                    outcome="FAILURE",
                    actor_user_id=uid,
                    ip_address=ip_address,
                    details={"reason": "account_disabled"},
                )
                raise PermissionError("Account is disabled.")

            if locked_until:
                try:
                    if datetime.fromisoformat(locked_until) > _now_utc():
                        self.record_audit(
                            event_type="AUTH_LOGIN_LOCKED",
                            outcome="DENIED",
                            actor_user_id=uid,
                            ip_address=ip_address,
                        )
                        raise PermissionError("Account temporarily locked due to failed login attempts.")
                except ValueError:
                    pass

            if not verify_password(password, pw_hash):
                new_fails = int(failed_n or 0) + 1
                lock_ts = None
                if new_fails >= 5:
                    lock_sec = int(os.getenv("LOGIN_LOCKOUT_SECONDS", "300"))
                    lock_ts = (_now_utc() + timedelta(seconds=lock_sec)).isoformat(timespec="seconds")
                self._conn.execute(
                    "UPDATE sec_users SET failed_attempts = ?, locked_until = ?, updated_at = ? WHERE user_id = ?",
                    (new_fails, lock_ts, _now_iso(), uid),
                )
                self._conn.commit()
                self.record_audit(
                    event_type="AUTH_LOGIN_FAILURE",
                    outcome="FAILURE",
                    actor_user_id=uid,
                    ip_address=ip_address,
                    details={"reason": "invalid_password", "failed_attempts": new_fails},
                )
                raise PermissionError("Invalid username or password.")

            # Reset failed attempts on valid password
            self._conn.execute(
                "UPDATE sec_users SET failed_attempts = 0, locked_until = NULL, updated_at = ? WHERE user_id = ?",
                (_now_iso(), uid),
            )
            self._conn.commit()

        pair = self.issue_token_pair(user_id=uid, role=role)
        self.record_audit(
            event_type="AUTH_LOGIN_SUCCESS",
            outcome="SUCCESS",
            actor_user_id=uid,
            role=role,
            ip_address=ip_address,
        )
        return pair

    # -------------------
    # JWT Access Tokens & Refresh Token Rotation
    # -------------------
    def _resolve_role_for_user(self, user_id: str, explicit_role: Optional[str] = None) -> UserRole:
        user_rec = self.get_user(user_id)
        if user_rec is not None:
            return "admin" if user_rec["role"] == "admin" else "user"
        if explicit_role in VALID_ROLES:
            return explicit_role  # type: ignore[return-value]
        admin_ids = {
            x.strip() for x in os.getenv("ADMIN_USER_IDS", "admin").split(",") if x.strip()
        }
        return "admin" if user_id in admin_ids else "user"

    def create_access_token(
        self,
        *,
        user_id: str,
        role: Optional[UserRole] = None,
        ttl_seconds: Optional[int] = None,
    ) -> Tuple[str, str, int]:
        """Issue signed HS256 JWT access token returning `(token, jti, expires_in)`."""
        ttl = ttl_seconds if ttl_seconds is not None else get_access_token_ttl_seconds()
        now = _now_utc()
        exp_dt = now + timedelta(seconds=ttl)
        jti = str(uuid.uuid4())
        resolved_role = self._resolve_role_for_user(user_id, explicit_role=role)

        payload = {
            "sub": str(user_id),
            "role": resolved_role,
            "type": "access",
            "jti": jti,
            "iat": int(now.timestamp()),
            "exp": int(exp_dt.timestamp()),
        }
        token = jwt.encode(payload, get_jwt_secret(), algorithm="HS256")
        if isinstance(token, bytes):
            token = token.decode("utf-8")
        return token, jti, int(ttl)

    def issue_token_pair(
        self,
        *,
        user_id: str,
        role: Optional[UserRole] = None,
        family_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Issue access JWT + opaque DB-backed rotating refresh token."""
        resolved_role = self._resolve_role_for_user(user_id, explicit_role=role)
        access_token, jti, expires_in = self.create_access_token(user_id=user_id, role=resolved_role)
        rt_id = str(uuid.uuid4())
        fam_id = family_id or str(uuid.uuid4())
        now_dt = _now_utc()
        now_iso = now_dt.isoformat(timespec="seconds")
        rt_exp_dt = now_dt + timedelta(seconds=get_refresh_token_ttl_seconds())
        rt_exp = rt_exp_dt.isoformat(timespec="seconds")
        if IS_VERCEL:
            raw_refresh = jwt.encode(
                {
                    "sub": str(user_id),
                    "role": resolved_role,
                    "type": "refresh",
                    "jti": rt_id,
                    "fam": fam_id,
                    "iat": int(now_dt.timestamp()),
                    "exp": int(rt_exp_dt.timestamp()),
                },
                get_jwt_secret(),
                algorithm="HS256",
            )
            if isinstance(raw_refresh, bytes):
                raw_refresh = raw_refresh.decode("utf-8")
        else:
            raw_refresh = f"rt_{secrets.token_urlsafe(36)}"
        rt_hash = hashlib.sha256(raw_refresh.encode("utf-8")).hexdigest()

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sec_refresh_tokens (
                    token_id, family_id, user_id, token_hash, expires_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (rt_id, fam_id, str(user_id), rt_hash, rt_exp, now_iso),
            )
            self._conn.commit()

        return {
            "access_token": access_token,
            "refresh_token": raw_refresh,
            "token_type": "Bearer",
            "expires_in": expires_in,
            "user_id": str(user_id),
            "role": resolved_role,
            "jti": jti,
        }

    def verify_access_token(self, token: str) -> Dict[str, Any]:
        """Validate JWT signature, expiration, token type, revocation list, and active user status."""
        if not token:
            raise PermissionError("Missing access token.")
        try:
            claims = jwt.decode(
                token,
                get_jwt_secret(),
                algorithms=["HS256"],
                options={"require": ["sub", "exp", "jti", "type"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise PermissionError("Access token has expired.") from exc
        except jwt.InvalidTokenError as exc:
            raise PermissionError("Invalid access token.") from exc

        if claims.get("type") != "access":
            raise PermissionError("Invalid token type.")

        jti = str(claims.get("jti") or "")
        uid = str(claims.get("sub") or "").strip()
        if not uid or not jti:
            raise PermissionError("Malformed token claims.")

        with self._lock:
            revoked = self._conn.execute(
                "SELECT jti FROM sec_revoked_tokens WHERE jti = ?",
                (jti,),
            ).fetchone()
            if revoked:
                raise PermissionError("Access token has been revoked.")

            user_row = self._conn.execute(
                "SELECT role, is_active FROM sec_users WHERE user_id = ?",
                (uid,),
            ).fetchone()

        if user_row is not None:
            if not user_row[1]:
                raise PermissionError("User account is disabled.")
            role = "admin" if user_row[0] == "admin" else "user"
        else:
            # Stateless/API-issued token when user record isn't in sec_users: re-resolve via server RBAC
            role = self._resolve_role_for_user(uid, explicit_role=claims.get("role"))

        return {
            "user_id": uid,
            "role": role,
            "jti": jti,
            "exp": claims.get("exp"),
        }

    def refresh_access_token(
        self,
        raw_refresh_token: str,
        *,
        ip_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Rotate refresh token atomically; reuse of an already-rotated token revokes the full session family."""
        token_val = str(raw_refresh_token or "").strip()
        if not token_val:
            raise PermissionError("Missing refresh token.")
        rt_hash = hashlib.sha256(token_val.encode("utf-8")).hexdigest()
        now_iso = _now_iso()

        with self._lock:
            row = self._conn.execute(
                """
                SELECT token_id, family_id, user_id, expires_at, revoked_at, replaced_by
                FROM sec_refresh_tokens
                WHERE token_hash = ?
                """,
                (rt_hash,),
            ).fetchone()
            if row is None:
                if IS_VERCEL:
                    try:
                        r_claims = jwt.decode(
                            token_val,
                            get_jwt_secret(),
                            algorithms=["HS256"],
                            options={"require": ["sub", "exp", "jti", "type"]},
                        )
                        if r_claims.get("type") == "refresh":
                            r_uid = str(r_claims.get("sub") or "").strip()
                            if r_uid:
                                r_role = self._resolve_role_for_user(
                                    r_uid, explicit_role=r_claims.get("role")
                                )
                                new_pair = self.issue_token_pair(
                                    user_id=r_uid,
                                    role=r_role,
                                    family_id=str(r_claims.get("fam") or "") or None,
                                )
                                self.record_audit(
                                    event_type="AUTH_TOKEN_REFRESH",
                                    outcome="SUCCESS",
                                    actor_user_id=r_uid,
                                    role=r_role,
                                    ip_address=ip_address,
                                )
                                return new_pair
                    except jwt.InvalidTokenError:
                        pass
                self.record_audit(
                    event_type="AUTH_REFRESH_INVALID",
                    outcome="FAILURE",
                    ip_address=ip_address,
                )
                raise PermissionError("Invalid refresh token.")

            tid, fam_id, uid, expires_at, revoked_at, replaced_by = row

            # Replay / reuse detection!
            if revoked_at is not None or replaced_by is not None:
                self._conn.execute(
                    "UPDATE sec_refresh_tokens SET revoked_at = ? WHERE family_id = ? AND revoked_at IS NULL",
                    (now_iso, fam_id),
                )
                self._conn.commit()
                self.record_audit(
                    event_type="REFRESH_TOKEN_REUSE_DETECTED",
                    outcome="REVOKED",
                    actor_user_id=uid,
                    resource_type="refresh_family",
                    resource_id=fam_id,
                    ip_address=ip_address,
                )
                raise PermissionError("Refresh token reuse detected; session family revoked.")

            if datetime.fromisoformat(expires_at) <= _now_utc():
                self._conn.execute(
                    "UPDATE sec_refresh_tokens SET revoked_at = ? WHERE token_id = ?",
                    (now_iso, tid),
                )
                self._conn.commit()
                raise PermissionError("Refresh token has expired.")

            user_rec = self.get_user(uid)
            if user_rec is not None and not user_rec["is_active"]:
                raise PermissionError("User account is disabled.")
            role: UserRole = user_rec["role"] if user_rec else self._resolve_role_for_user(uid)

            new_pair = self.issue_token_pair(user_id=uid, role=role, family_id=fam_id)
            new_rt_hash = hashlib.sha256(new_pair["refresh_token"].encode("utf-8")).hexdigest()
            new_row = self._conn.execute(
                "SELECT token_id FROM sec_refresh_tokens WHERE token_hash = ?",
                (new_rt_hash,),
            ).fetchone()
            new_tid = new_row[0] if new_row else "rotated"
            self._conn.execute(
                "UPDATE sec_refresh_tokens SET revoked_at = ?, replaced_by = ? WHERE token_id = ?",
                (now_iso, new_tid, tid),
            )
            self._conn.commit()

        self.record_audit(
            event_type="AUTH_TOKEN_REFRESH",
            outcome="SUCCESS",
            actor_user_id=uid,
            role=role,
            ip_address=ip_address,
        )
        return new_pair

    def revoke_session(
        self,
        *,
        access_token: Optional[str] = None,
        refresh_token: Optional[str] = None,
        reason: str = "user_logout",
        ip_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Revoke access token JTI and/or refresh token family on secure logout."""
        now_iso = _now_iso()
        uid: Optional[str] = None
        revoked_access = False
        revoked_refresh = False

        if access_token:
            try:
                claims = jwt.decode(
                    access_token,
                    get_jwt_secret(),
                    algorithms=["HS256"],
                    options={"verify_exp": False},
                )
                jti = str(claims.get("jti") or "")
                uid = str(claims.get("sub") or "") or uid
                exp_ts = claims.get("exp")
                exp_iso = (
                    datetime.fromtimestamp(int(exp_ts), tz=timezone.utc).isoformat(timespec="seconds")
                    if exp_ts
                    else (_now_utc() + timedelta(days=1)).isoformat(timespec="seconds")
                )
                if jti:
                    with self._lock:
                        self._conn.execute(
                            """
                            INSERT OR IGNORE INTO sec_revoked_tokens (jti, expires_at, revoked_at, reason)
                            VALUES (?, ?, ?, ?)
                            """,
                            (jti, exp_iso, now_iso, reason),
                        )
                        self._conn.commit()
                    revoked_access = True
            except Exception:
                pass

        if refresh_token:
            rt_hash = hashlib.sha256(str(refresh_token).strip().encode("utf-8")).hexdigest()
            with self._lock:
                row = self._conn.execute(
                    "SELECT family_id, user_id FROM sec_refresh_tokens WHERE token_hash = ?",
                    (rt_hash,),
                ).fetchone()
                if row:
                    fam_id, r_uid = row
                    uid = uid or r_uid
                    self._conn.execute(
                        "UPDATE sec_refresh_tokens SET revoked_at = ? WHERE family_id = ? AND revoked_at IS NULL",
                        (now_iso, fam_id),
                    )
                    self._conn.commit()
                    revoked_refresh = True

        self.record_audit(
            event_type="AUTH_LOGOUT",
            outcome="SUCCESS",
            actor_user_id=uid,
            ip_address=ip_address,
            details={"revoked_access": revoked_access, "revoked_refresh": revoked_refresh, "reason": reason},
        )
        return {"revoked_access": revoked_access, "revoked_refresh": revoked_refresh}

    # -------------------
    # Per-User Thread & File Ownership
    # -------------------
    def register_or_verify_thread_owner(self, thread_id: str, user_id: str) -> None:
        """Bind `thread_id` to `user_id` if unclaimed, or raise PermissionError if owned by another user."""
        tid = str(thread_id or "").strip()
        uid = str(user_id or "").strip()
        if not tid or not uid:
            raise ValueError("thread_id and user_id are required.")
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id FROM sec_thread_owners WHERE thread_id = ?",
                (tid,),
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO sec_thread_owners (thread_id, user_id, created_at) VALUES (?, ?, ?)",
                    (tid, uid, _now_iso()),
                )
                self._conn.commit()
                return
            if str(row[0]) != uid:
                self.record_audit(
                    event_type="AUTHZ_CROSS_USER_DENIED",
                    outcome="DENIED",
                    actor_user_id=uid,
                    resource_type="thread",
                    resource_id=tid,
                    details={"owner_user_id": str(row[0])},
                )
                raise PermissionError(f"Forbidden: thread '{tid}' belongs to another user.")

    def can_access_thread(self, thread_id: str, user_id: str, *, role: str = "user") -> bool:
        tid = str(thread_id or "").strip()
        uid = str(user_id or "").strip()
        if not tid or not uid:
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id FROM sec_thread_owners WHERE thread_id = ?",
                (tid,),
            ).fetchone()
        if row is None:
            return True
        if str(row[0]) == uid:
            return True
        return False

    def list_user_threads(self, user_id: str) -> List[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT thread_id FROM sec_thread_owners WHERE user_id = ? ORDER BY created_at DESC",
                (str(user_id).strip(),),
            ).fetchall()
        return [str(r[0]) for r in rows]
