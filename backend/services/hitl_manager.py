"""Centralized Human-in-the-Loop (HITL) Risk Classification & Approval Manager (Feature 6).

Provides:
- Deterministic server-side risk classification (LOW / MEDIUM / HIGH) that never trusts LLM self-classification.
- Persistent SQLite approval lifecycle (PENDING -> APPROVED / REJECTED / EXPIRED / CANCELLED -> EXECUTED / FAILED).
- Atomic transactions (`BEGIN IMMEDIATE`) to prevent race conditions, duplicate approvals, and replay attacks.
- Canonical SHA-256 action/argument/config binding so approvals remain valid only for the exact approved payload.
- Audit log history and strict secret/credential redaction in stored and displayed payloads.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import base64
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
import uuid
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

logger = logging.getLogger("multi_utility.hitl")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name:s)s: %(message)s")
        if False
        else logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

from backend.paths import ROOT_DIR as BASE_DIR, WRITABLE_DIR
DEFAULT_HITL_DB_PATH = WRITABLE_DIR / "chatbot.db"

RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
ApprovalStatus = Literal[
    "PENDING",
    "APPROVED",
    "REJECTED",
    "EXPIRED",
    "CANCELLED",
    "EXECUTED",
    "FAILED",
]
MediumRiskPolicy = Literal["require_approval", "auto_allow"]

VALID_APPROVAL_STATUSES: Tuple[str, ...] = (
    "PENDING",
    "APPROVED",
    "REJECTED",
    "EXPIRED",
    "CANCELLED",
    "EXECUTED",
    "FAILED",
)
VALID_RISK_LEVELS: Tuple[str, ...] = ("LOW", "MEDIUM", "HIGH")

# Built-in explicit sets
_KNOWN_LOW_RISK_TOOLS = frozenset(
    {
        "web_search",
        "calculator",
        "get_stock_price",
        "search_uploaded_document",
        "get_current_datetime",
        "convert_units",
        "list_or_search_notes",
        "fetch_wikipedia_summary",
        "check_email_configuration",
    }
)
_KNOWN_MEDIUM_RISK_TOOLS = frozenset(
    {
        "save_note",
    }
)
_KNOWN_HIGH_RISK_TOOLS = frozenset(
    {
        "delete_note",
    }
)

# Name / description / payload heuristics for dynamically discovered MCP or custom tools
_HIGH_RISK_NAME_RE = re.compile(
    r"(^|[_-])("
    r"delete|remove|rm|drop|truncate|purge|destroy|wipe|erase|clear_all|"
    r"send_email|send_mail|send_message|email|sms|slack_post|dm|"
    r"pay|payment|purchase|buy|checkout|charge|refund|transfer|wire|billing|"
    r"grant|revoke|chmod|chown|set_permission|change_role|admin|"
    r"exec|shell|bash|powershell|cmd|run_command|eval"
    r")([_-]|$)",
    re.IGNORECASE,
)

_MEDIUM_RISK_NAME_RE = re.compile(
    r"(^|[_-])("
    r"create|write|save|update|edit|modify|patch|put|post|insert|upsert|"
    r"add|append|upload|rename|move|archive|set|configure"
    r")([_-]|$)",
    re.IGNORECASE,
)

_LOW_RISK_NAME_RE = re.compile(
    r"(^|[_-])("
    r"get|list|read|search|find|fetch|lookup|query|select|describe|"
    r"inspect|summarize|analyze|ping|echo|health|status|convert|calculate"
    r")([_-]|$)",
    re.IGNORECASE,
)

_HIGH_RISK_ARG_CONTENT_RE = re.compile(
    r"\b("
    r"drop\s+table|drop\s+database|truncate\s+table|delete\s+from|"
    r"alter\s+table|grant\s+all|rm\s+-rf|format\s+disk|"
    r"wire\s+transfer|credit\s+card|authorize\s+payment"
    r")\b",
    re.IGNORECASE,
)

_SENSITIVE_KEY_RE = re.compile(
    r"(api[_\s-]?key|token|secret|password|passwd|auth|bearer|credential|private[_\s-]?key|ssn|cvv|card[_\s-]?number)",
    re.IGNORECASE,
)

_SENSITIVE_VALUE_RE = (
    re.compile(r"\b(gsk_|lsv2_pt_|sk-ant-|sk-proj-|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\S*", re.IGNORECASE),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{12,}", re.IGNORECASE),
)


def get_medium_risk_policy(override: Optional[str] = None) -> MediumRiskPolicy:
    """Resolve configured Medium-risk approval policy safely."""
    raw = (override or os.getenv("HITL_MEDIUM_RISK_POLICY", "require_approval")).strip().lower()
    if raw == "auto_allow":
        return "auto_allow"
    return "require_approval"


def get_approval_ttl_seconds(override: Optional[int] = None) -> int:
    """Resolve configured approval timeout window in seconds (clamped 30s..86400s)."""
    if override is not None:
        return max(30, min(86400, int(override)))
    try:
        val = int(os.getenv("HITL_APPROVAL_TTL_SECONDS", "900"))
    except ValueError:
        val = 900
    return max(30, min(86400, val))


def sanitize_hitl_text(text: Any, max_len: int = 500) -> str:
    """Redact potential credentials, API keys, and tokens from stored text/logs."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    for pat in _SENSITIVE_VALUE_RE:
        raw = pat.sub("[REDACTED]", raw)
    raw = re.sub(
        r"(apikey|api_key|token|secret|password|passwd)=[^&\s]+",
        r"\1=[REDACTED]",
        raw,
        flags=re.IGNORECASE,
    )
    for env_name in (
        "GROQ_API_KEY",
        "ALPHA_VANTAGE_API_KEY",
        "LANGSMITH_API_KEY",
        "APP_AUTH_SECRET",
    ):
        val = os.getenv(env_name, "").strip()
        if val and len(val) >= 6:
            raw = raw.replace(val, "[REDACTED]")
    return raw[:max_len]


def sanitize_arguments_for_display(arguments: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a deep-sanitized copy of tool arguments safe for persistence and UI rendering."""
    if not isinstance(arguments, dict):
        return {}

    def _clean(val: Any, key_hint: str = "") -> Any:
        if key_hint and _SENSITIVE_KEY_RE.search(key_hint):
            return "[REDACTED]"
        if isinstance(val, dict):
            return {str(k): _clean(v, str(k)) for k, v in val.items()}
        if isinstance(val, list):
            return [_clean(item, key_hint) for item in val]
        if isinstance(val, str):
            return sanitize_hitl_text(val, max_len=400)
        return val

    return _clean(arguments)


def _canonical_json(data: Any) -> str:
    return json.dumps(data if data is not None else {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def compute_action_hash(
    *,
    user_id: str,
    thread_id: str,
    agent_name: str,
    tool_name: str,
    server_id: str,
    arguments: Optional[Dict[str, Any]],
    config_signature: str = "",
) -> str:
    """Compute canonical SHA-256 digest binding an approval to exact action, args, and config."""
    payload = _canonical_json(
        {
            "user_id": str(user_id),
            "thread_id": str(thread_id),
            "agent_name": str(agent_name),
            "tool_name": str(tool_name),
            "server_id": str(server_id),
            "arguments": arguments or {},
            "config_signature": str(config_signature or ""),
        }
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_action_description(
    tool_name: str,
    arguments: Optional[Dict[str, Any]],
    *,
    server_id: str = "builtin",
    tool_description: str = "",
) -> str:
    """Generate a concise human-readable action description without exposing secrets."""
    safe_args = sanitize_arguments_for_display(arguments)
    arg_preview = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in list(safe_args.items())[:4])
    if len(safe_args) > 4:
        arg_preview += ", …"
    target = f"{tool_name}({arg_preview})" if arg_preview else f"{tool_name}()"
    src = f" on MCP server '{server_id}'" if server_id and server_id not in ("builtin", "rag") else ""
    hint = f" — {sanitize_hitl_text(tool_description, 120)}" if tool_description else ""
    return f"Execute `{target}`{src}{hint}"


def classify_action_risk(
    tool_name: str,
    arguments: Optional[Dict[str, Any]] = None,
    *,
    tool_description: str = "",
    mcp_permission: Optional[str] = None,
    server_id: str = "builtin",
    medium_risk_policy: Optional[str] = None,
) -> Dict[str, Any]:
    """Centralized server-side action risk classifier (never trusts LLM/agent self-declared risk).

    Risk hints from MCP server configs (`mcp_permission`) can raise requirements, never downgrade
    a centrally classified HIGH-risk action to auto-execution.
    """
    clean_name = str(tool_name or "").strip()
    lower_name = clean_name.lower()
    args = arguments if isinstance(arguments, dict) else {}
    safe_args = sanitize_arguments_for_display(args)
    policy = get_medium_risk_policy(medium_risk_policy)

    if mcp_permission == "deny":
        return {
            "tool_name": clean_name,
            "server_id": server_id,
            "risk_level": "HIGH",
            "requires_approval": True,
            "denied": True,
            "policy_applied": "server_deny",
            "why_required": f"Tool '{clean_name}' is blocked by security policy (`deny`).",
            "action_description": build_action_description(
                clean_name, safe_args, server_id=server_id, tool_description=tool_description
            ),
            "sanitized_arguments": safe_args,
        }

    # Inspect raw serialized argument content for destructive SQL / shell / payment commands
    args_text = _canonical_json(args)
    desc_text = str(tool_description or "")

    risk_level: RiskLevel
    why_required: str

    if (
        lower_name in _KNOWN_LOW_RISK_TOOLS
        and mcp_permission not in ("require_approval", "deny")
        and not _HIGH_RISK_ARG_CONTENT_RE.search(args_text)
    ):
        risk_level = "LOW"
        why_required = f"'{clean_name}' is a read-only / non-destructive LOW RISK operation."
    elif (
        lower_name in _KNOWN_HIGH_RISK_TOOLS
        or _HIGH_RISK_NAME_RE.search(lower_name)
        or _HIGH_RISK_ARG_CONTENT_RE.search(args_text)
        or re.search(
            r"\b(delete\s+(?:a|an|the|files?|records?|rows?)|drop\s+table|send\s+(?:an?\s+)?email|payment|purchase|transfer\s+funds|destructive)\b",
            desc_text,
            re.IGNORECASE,
        )
    ):
        risk_level = "HIGH"
        why_required = (
            f"'{clean_name}' is classified HIGH RISK because it performs an irreversible, "
            "destructive, messaging, financial, or permission-changing operation."
        )
    elif (
        lower_name in _KNOWN_MEDIUM_RISK_TOOLS
        or _MEDIUM_RISK_NAME_RE.search(lower_name)
        or mcp_permission == "require_approval"
        or re.search(
            r"\b(save|create|write|update|modify|edit|persist)\b",
            desc_text,
            re.IGNORECASE,
        )
    ):
        risk_level = "MEDIUM"
        why_required = (
            f"'{clean_name}' is classified MEDIUM RISK because it creates, saves, or modifies persistent data."
        )
    elif lower_name in _KNOWN_LOW_RISK_TOOLS or _LOW_RISK_NAME_RE.search(lower_name):
        risk_level = "LOW"
        why_required = f"'{clean_name}' is a read-only / non-destructive LOW RISK operation."
    else:
        # Unrecognized third-party write vs read fallback: inspect permission hint
        risk_level = "LOW"
        why_required = f"'{clean_name}' has no destructive or state-mutating indicators (LOW RISK)."

    # Policy check: HIGH always requires approval; MEDIUM follows configured policy (or MCP require_approval)
    if risk_level == "HIGH":
        requires_approval = True
    elif risk_level == "MEDIUM":
        requires_approval = (policy == "require_approval") or (mcp_permission == "require_approval")
        if not requires_approval:
            why_required = (
                f"'{clean_name}' is MEDIUM RISK and auto-allowed under active HITL_MEDIUM_RISK_POLICY=auto_allow."
            )
    else:
        requires_approval = mcp_permission == "require_approval"
        if requires_approval:
            why_required = (
                f"'{clean_name}' requires explicit approval due to MCP server permission policy."
            )

    return {
        "tool_name": clean_name,
        "server_id": server_id,
        "risk_level": risk_level,
        "requires_approval": requires_approval,
        "denied": False,
        "policy_applied": policy,
        "why_required": why_required,
        "action_description": build_action_description(
            clean_name, safe_args, server_id=server_id, tool_description=tool_description
        ),
        "sanitized_arguments": safe_args,
    }


class ApprovalConflictError(RuntimeError):
    """Raised when an approval request is no longer PENDING (already decided or expired)."""

    def __init__(self, message: str, *, status: str = "CONFLICT") -> None:
        super().__init__(message)
        self.status = status


class HITLManager:
    """Thread-safe, SQLite-backed Human-in-the-Loop Approval & Audit Manager."""

    def __init__(
        self,
        db_path: Path = DEFAULT_HITL_DB_PATH,
        *,
        db_conn: Optional[sqlite3.Connection] = None,
        default_ttl_seconds: Optional[int] = None,
        medium_risk_policy: Optional[str] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.default_ttl_seconds = get_approval_ttl_seconds(default_ttl_seconds)
        self.medium_risk_policy = medium_risk_policy
        self._lock = threading.RLock()

        if db_conn is not None:
            self._conn = db_conn
            self._owns_conn = False
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                database=str(self.db_path),
                check_same_thread=False,
                isolation_level=None,  # explicit BEGIN IMMEDIATE transactions
            )
            self._conn.execute("PRAGMA busy_timeout=5000")
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.Error:
                pass
            self._owns_conn = True

        self._run_migrations()

    def _run_migrations(self) -> None:
        """Idempotent migration creating HITL approvals, audit logs, and pause pointers on chatbot.db."""
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_approvals (
                    approval_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    task_id TEXT,
                    agent_name TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    server_id TEXT NOT NULL DEFAULT 'builtin',
                    action_description TEXT NOT NULL,
                    tool_arguments_json TEXT NOT NULL,
                    action_hash TEXT NOT NULL,
                    why_required TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    decided_at TEXT,
                    decision_reason TEXT,
                    execution_result TEXT,
                    executed_at TEXT,
                    workflow_snapshot_json TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_hitl_user_status
                ON hitl_approvals (user_id, status, created_at DESC)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_hitl_thread_status
                ON hitl_approvals (thread_id, status)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_audit_logs (
                    audit_id TEXT PRIMARY KEY,
                    approval_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_hitl_audit_approval
                ON hitl_audit_logs (approval_id, created_at ASC)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_thread_pauses (
                    thread_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    approval_id TEXT NOT NULL,
                    route TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        if self._owns_conn:
            with self._lock:
                self._conn.close()

    @staticmethod
    def _now_utc() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _row_to_dict(row: tuple) -> Dict[str, Any]:
        try:
            args_parsed = json.loads(row[9] or "{}")
        except Exception:
            args_parsed = {}
        snapshot = None
        if len(row) > 20 and row[20]:
            try:
                snapshot = json.loads(row[20])
            except Exception:
                snapshot = None
        return {
            "approval_id": row[0],
            "user_id": row[1],
            "conversation_id": row[2],
            "thread_id": row[3],
            "task_id": row[4],
            "agent_name": row[5],
            "tool_name": row[6],
            "server_id": row[7],
            "action_description": row[8],
            "tool_arguments": args_parsed,
            "action_hash": row[10],
            "why_required": row[11],
            "risk_level": row[12],
            "status": row[13],
            "created_at": row[14],
            "expires_at": row[15],
            "decided_at": row[16],
            "decision_reason": row[17],
            "execution_result": row[18],
            "executed_at": row[19],
            "workflow_snapshot": snapshot,
        }

    def _begin_immediate(self) -> None:
        if self._conn.in_transaction:
            self._conn.commit()
        self._conn.execute("BEGIN IMMEDIATE")

    def _append_audit(self, approval_id: str, user_id: str, event_type: str, details: str) -> None:
        now = self._now_utc().isoformat(timespec="seconds")
        self._conn.execute(
            """
            INSERT INTO hitl_audit_logs (audit_id, approval_id, user_id, event_type, details, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (str(uuid.uuid4()), approval_id, user_id, event_type, sanitize_hitl_text(details, 400), now),
        )

    def _expire_stale_unlocked(self, approval_id: Optional[str] = None) -> int:
        now_iso = self._now_utc().isoformat(timespec="seconds")
        if approval_id:
            rows = self._conn.execute(
                """
                SELECT approval_id, user_id, thread_id
                FROM hitl_approvals
                WHERE approval_id = ? AND status = 'PENDING' AND expires_at <= ?
                """,
                (approval_id, now_iso),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT approval_id, user_id, thread_id
                FROM hitl_approvals
                WHERE status = 'PENDING' AND expires_at <= ?
                """,
                (now_iso,),
            ).fetchall()

        for aid, uid, _tid in rows:
            cur = self._conn.execute(
                """
                UPDATE hitl_approvals
                SET status = 'EXPIRED', decided_at = ?, decision_reason = COALESCE(decision_reason, 'Approval request timed out.')
                WHERE approval_id = ? AND status = 'PENDING'
                """,
                (now_iso, aid),
            )
            if cur.rowcount > 0:
                self._append_audit(aid, uid, "EXPIRED", "Approval window expired automatically.")
        return len(rows)

    def create_approval_request(
        self,
        *,
        user_id: str,
        thread_id: str,
        agent_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        server_id: str = "builtin",
        tool_description: str = "",
        mcp_permission: Optional[str] = None,
        conversation_id: Optional[str] = None,
        task_id: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
        config_signature: str = "",
        workflow_snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Classify risk centrally and create a persistent PENDING approval record."""
        clean_user = str(user_id or "default_user").strip() or "default_user"
        clean_thread = str(thread_id or "").strip() or "default_thread"
        clean_conv = str(conversation_id or clean_thread).strip()
        raw_args = arguments if isinstance(arguments, dict) else {}

        assessment = classify_action_risk(
            tool_name,
            raw_args,
            tool_description=tool_description,
            mcp_permission=mcp_permission,
            server_id=server_id,
            medium_risk_policy=self.medium_risk_policy,
        )

        action_hash = compute_action_hash(
            user_id=clean_user,
            thread_id=clean_thread,
            agent_name=agent_name,
            tool_name=tool_name,
            server_id=server_id,
            arguments=raw_args,
            config_signature=config_signature,
        )

        ttl = get_approval_ttl_seconds(ttl_seconds if ttl_seconds is not None else self.default_ttl_seconds)
        now = self._now_utc()
        created_iso = now.isoformat(timespec="seconds")
        expires_iso = (now + timedelta(seconds=ttl)).isoformat(timespec="seconds")
        approval_id = str(uuid.uuid4())
        args_json = json.dumps(assessment["sanitized_arguments"], ensure_ascii=False, sort_keys=True)
        snap_json = json.dumps(workflow_snapshot, ensure_ascii=False, default=str) if workflow_snapshot else None

        with self._lock:
            self._begin_immediate()
            try:
                self._conn.execute(
                    """
                    INSERT INTO hitl_approvals (
                        approval_id, user_id, conversation_id, thread_id, task_id,
                        agent_name, tool_name, server_id, action_description,
                        tool_arguments_json, action_hash, why_required, risk_level,
                        status, created_at, expires_at, workflow_snapshot_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?)
                    """,
                    (
                        approval_id,
                        clean_user,
                        clean_conv,
                        clean_thread,
                        task_id,
                        agent_name,
                        tool_name,
                        server_id,
                        assessment["action_description"],
                        args_json,
                        action_hash,
                        assessment["why_required"],
                        assessment["risk_level"],
                        created_iso,
                        expires_iso,
                        snap_json,
                    ),
                )
                self._append_audit(
                    approval_id,
                    clean_user,
                    "REQUESTED",
                    f"Created {assessment['risk_level']} risk approval for {tool_name} by {agent_name}.",
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

        logger.info(
            "hitl_requested approval_id=%s user=%s agent=%s tool=%s risk=%s",
            approval_id[:8],
            clean_user[:12],
            agent_name,
            tool_name,
            assessment["risk_level"],
        )
        rec = self.get_approval(approval_id, clean_user)
        assert rec is not None
        return rec

    def set_thread_pause(
        self,
        *,
        thread_id: str,
        user_id: str,
        approval_id: str,
        route: str,
    ) -> None:
        now_iso = self._now_utc().isoformat(timespec="seconds")
        with self._lock:
            self._begin_immediate()
            try:
                self._conn.execute(
                    """
                    INSERT INTO hitl_thread_pauses (thread_id, user_id, approval_id, route, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(thread_id) DO UPDATE SET
                        user_id = excluded.user_id,
                        approval_id = excluded.approval_id,
                        route = excluded.route,
                        created_at = excluded.created_at
                    """,
                    (str(thread_id), str(user_id), approval_id, route, now_iso),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def get_thread_pause(self, thread_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT thread_id, user_id, approval_id, route, created_at
                FROM hitl_thread_pauses
                WHERE thread_id = ?
                """,
                (str(thread_id),),
            ).fetchone()
            if not row:
                return None
            return {
                "thread_id": row[0],
                "user_id": row[1],
                "approval_id": row[2],
                "route": row[3],
                "created_at": row[4],
            }

    def clear_thread_pause(self, thread_id: str, approval_id: Optional[str] = None) -> None:
        with self._lock:
            self._begin_immediate()
            try:
                if approval_id:
                    self._conn.execute(
                        "DELETE FROM hitl_thread_pauses WHERE thread_id = ? AND approval_id = ?",
                        (str(thread_id), approval_id),
                    )
                else:
                    self._conn.execute(
                        "DELETE FROM hitl_thread_pauses WHERE thread_id = ?",
                        (str(thread_id),),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def approval_belongs_to_other_user(self, approval_id: str, user_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id FROM hitl_approvals WHERE approval_id = ?",
                (str(approval_id),),
            ).fetchone()
            return row is not None and row[0] != str(user_id)

    def get_approval(self, approval_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        clean_user = str(user_id or "").strip()
        with self._lock:
            self._begin_immediate()
            try:
                self._expire_stale_unlocked(approval_id)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

            row = self._conn.execute(
                """
                SELECT approval_id, user_id, conversation_id, thread_id, task_id,
                       agent_name, tool_name, server_id, action_description,
                       tool_arguments_json, action_hash, why_required, risk_level,
                       status, created_at, expires_at, decided_at, decision_reason,
                       execution_result, executed_at, workflow_snapshot_json
                FROM hitl_approvals
                WHERE approval_id = ? AND user_id = ?
                """,
                (str(approval_id), clean_user),
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def list_approvals(
        self,
        user_id: str,
        *,
        status: Optional[str] = None,
        risk_level: Optional[str] = None,
        search_query: Optional[str] = None,
        thread_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        clean_user = str(user_id or "").strip()
        with self._lock:
            self._begin_immediate()
            try:
                self._expire_stale_unlocked()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

            sql = (
                "SELECT approval_id, user_id, conversation_id, thread_id, task_id, "
                "agent_name, tool_name, server_id, action_description, "
                "tool_arguments_json, action_hash, why_required, risk_level, "
                "status, created_at, expires_at, decided_at, decision_reason, "
                "execution_result, executed_at, workflow_snapshot_json "
                "FROM hitl_approvals WHERE user_id = ?"
            )
            params: List[Any] = [clean_user]
            if status:
                st = str(status).upper()
                if st not in VALID_APPROVAL_STATUSES:
                    raise ValueError(f"Invalid approval status '{status}'.")
                sql += " AND status = ?"
                params.append(st)
            if risk_level:
                rl = str(risk_level).upper()
                if rl not in VALID_RISK_LEVELS:
                    raise ValueError(f"Invalid risk_level '{risk_level}'.")
                sql += " AND risk_level = ?"
                params.append(rl)
            if thread_id:
                sql += " AND thread_id = ?"
                params.append(str(thread_id))
            if search_query and search_query.strip():
                like = f"%{search_query.strip().lower()}%"
                sql += (
                    " AND (LOWER(tool_name) LIKE ? OR LOWER(agent_name) LIKE ? "
                    "OR LOWER(action_description) LIKE ? OR LOWER(tool_arguments_json) LIKE ?)"
                )
                params.extend([like, like, like, like])

            sql += " ORDER BY created_at DESC LIMIT ?"
            params.append(max(1, min(500, int(limit))))
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_audit_history(self, approval_id: str, user_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            if self.approval_belongs_to_other_user(approval_id, user_id):
                raise PermissionError("Forbidden: approval belongs to another user.")
            rows = self._conn.execute(
                """
                SELECT audit_id, approval_id, user_id, event_type, details, created_at
                FROM hitl_audit_logs
                WHERE approval_id = ? AND user_id = ?
                ORDER BY created_at ASC
                """,
                (str(approval_id), str(user_id)),
            ).fetchall()
            return [
                {
                    "audit_id": r[0],
                    "approval_id": r[1],
                    "user_id": r[2],
                    "event_type": r[3],
                    "details": r[4],
                    "created_at": r[5],
                }
                for r in rows
            ]

    def _decide(
        self,
        *,
        approval_id: str,
        user_id: str,
        target_status: Literal["APPROVED", "REJECTED", "CANCELLED"],
        reason: str = "",
    ) -> Dict[str, Any]:
        clean_user = str(user_id or "").strip()
        clean_id = str(approval_id or "").strip()
        clean_reason = sanitize_hitl_text(reason, 300)
        now_iso = self._now_utc().isoformat(timespec="seconds")

        with self._lock:
            self._begin_immediate()
            try:
                self._expire_stale_unlocked(clean_id)
                row = self._conn.execute(
                    "SELECT user_id, status FROM hitl_approvals WHERE approval_id = ?",
                    (clean_id,),
                ).fetchone()
                if row is None:
                    self._conn.commit()
                    raise KeyError(f"Approval '{clean_id}' not found.")
                owner_id, current_status = row[0], row[1]
                if owner_id != clean_user:
                    self._append_audit(
                        clean_id,
                        owner_id,
                        "BLOCKED_UNAUTHORIZED",
                        f"Blocked {target_status} attempt by unauthorized user.",
                    )
                    self._conn.commit()
                    raise PermissionError("Forbidden: approval belongs to another user.")

                if current_status != "PENDING":
                    self._conn.commit()
                    raise ApprovalConflictError(
                        f"Approval '{clean_id}' is already '{current_status}' and cannot be changed to '{target_status}'.",
                        status=current_status,
                    )

                cur = self._conn.execute(
                    """
                    UPDATE hitl_approvals
                    SET status = ?, decided_at = ?, decision_reason = ?
                    WHERE approval_id = ? AND user_id = ? AND status = 'PENDING'
                    """,
                    (target_status, now_iso, clean_reason or None, clean_id, clean_user),
                )
                if cur.rowcount != 1:
                    self._conn.commit()
                    raise ApprovalConflictError(
                        f"Concurrent state change prevented {target_status} on '{clean_id}'.",
                        status="CONFLICT",
                    )

                self._append_audit(
                    clean_id,
                    clean_user,
                    target_status,
                    clean_reason or f"User set approval status to {target_status}.",
                )
                self._conn.commit()
            except Exception:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise

        logger.info("hitl_decided approval_id=%s status=%s", clean_id[:8], target_status)
        rec = self.get_approval(clean_id, clean_user)
        assert rec is not None
        return rec

    def approve_request(self, approval_id: str, user_id: str, reason: str = "") -> Dict[str, Any]:
        """Atomically approve a PENDING, non-expired approval request owned by user_id."""
        return self._decide(
            approval_id=approval_id,
            user_id=user_id,
            target_status="APPROVED",
            reason=reason,
        )

    def reject_request(self, approval_id: str, user_id: str, reason: str = "") -> Dict[str, Any]:
        """Atomically reject a PENDING approval request owned by user_id."""
        return self._decide(
            approval_id=approval_id,
            user_id=user_id,
            target_status="REJECTED",
            reason=reason,
        )

    def cancel_request(self, approval_id: str, user_id: str, reason: str = "") -> Dict[str, Any]:
        """Atomically cancel a PENDING approval request owned by user_id."""
        return self._decide(
            approval_id=approval_id,
            user_id=user_id,
            target_status="CANCELLED",
            reason=reason,
        )

    def claim_for_execution(
        self,
        *,
        approval_id: str,
        user_id: str,
        thread_id: str,
        agent_name: str,
        tool_name: str,
        server_id: str,
        arguments: Optional[Dict[str, Any]],
        config_signature: str = "",
    ) -> Dict[str, Any]:
        """Verify ownership, APPROVED status, single-use lock, and exact action/args/config hash.

        Raises PermissionError / ApprovalConflictError / KeyError on unauthorized, replay,
        expired, or tampered attempts so the underlying tool can never run illegally.
        """
        clean_user = str(user_id or "").strip()
        clean_id = str(approval_id or "").strip()
        expected_hash = compute_action_hash(
            user_id=clean_user,
            thread_id=thread_id,
            agent_name=agent_name,
            tool_name=tool_name,
            server_id=server_id,
            arguments=arguments or {},
            config_signature=config_signature,
        )
        now_iso = self._now_utc().isoformat(timespec="seconds")

        with self._lock:
            self._begin_immediate()
            try:
                self._expire_stale_unlocked(clean_id)
                row = self._conn.execute(
                    """
                    SELECT user_id, status, action_hash, executed_at, expires_at
                    FROM hitl_approvals
                    WHERE approval_id = ?
                    """,
                    (clean_id,),
                ).fetchone()
                if row is None:
                    self._conn.commit()
                    raise KeyError(f"Approval '{clean_id}' not found.")
                owner_id, status, stored_hash, executed_at, _exp = row
                if owner_id != clean_user:
                    self._append_audit(
                        clean_id,
                        owner_id,
                        "BLOCKED_UNAUTHORIZED",
                        "Unauthorized execution claim rejected.",
                    )
                    self._conn.commit()
                    raise PermissionError("Forbidden: cannot execute another user's approval.")

                if status != "APPROVED" or executed_at is not None:
                    self._conn.commit()
                    raise ApprovalConflictError(
                        f"Approval '{clean_id}' cannot execute (status={status}, executed={executed_at is not None}).",
                        status=status,
                    )

                if stored_hash != expected_hash:
                    self._append_audit(
                        clean_id,
                        clean_user,
                        "BLOCKED_TAMPER",
                        f"Action/arguments/config changed after approval for {tool_name}.",
                    )
                    self._conn.execute(
                        """
                        UPDATE hitl_approvals
                        SET status = 'CANCELLED',
                            decision_reason = 'Cancelled: action arguments or tool configuration changed after approval.'
                        WHERE approval_id = ?
                        """,
                        (clean_id,),
                    )
                    self._conn.commit()
                    raise ApprovalConflictError(
                        "Action arguments or tool configuration changed after approval; new approval required.",
                        status="HASH_MISMATCH",
                    )

                cur = self._conn.execute(
                    """
                    UPDATE hitl_approvals
                    SET executed_at = ?
                    WHERE approval_id = ? AND user_id = ? AND status = 'APPROVED' AND executed_at IS NULL
                    """,
                    (now_iso, clean_id, clean_user),
                )
                if cur.rowcount != 1:
                    self._conn.commit()
                    raise ApprovalConflictError(
                        "Replay or concurrent execution blocked.",
                        status="REPLAY_BLOCKED",
                    )
                self._conn.commit()
            except Exception:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise

        rec = self.get_approval(clean_id, clean_user)
        assert rec is not None
        return rec

    def mark_execution_result(
        self,
        approval_id: str,
        user_id: str,
        *,
        success: bool,
        result_text: str = "",
        error_text: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Record final EXECUTED / FAILED status after claimed execution completes."""
        clean_id = str(approval_id).strip()
        clean_user = str(user_id).strip()
        final_status = "EXECUTED" if success else "FAILED"
        payload_text = sanitize_hitl_text(
            error_text if (not success and error_text) else result_text,
            500,
        )
        now_iso = self._now_utc().isoformat(timespec="seconds")

        with self._lock:
            self._begin_immediate()
            try:
                self._conn.execute(
                    """
                    UPDATE hitl_approvals
                    SET status = ?, execution_result = ?, executed_at = COALESCE(executed_at, ?)
                    WHERE approval_id = ? AND user_id = ?
                    """,
                    (final_status, payload_text, now_iso, clean_id, clean_user),
                )
                self._append_audit(
                    clean_id,
                    clean_user,
                    final_status,
                    payload_text or f"Tool finished with status {final_status}.",
                )
                self._conn.commit()
            except Exception:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise

        return self.get_approval(clean_id, clean_user)

    def ensure_approval_from_resume_token(
        self,
        token: str,
        *,
        expected_approval_id: str,
        expected_user_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Verify an HMAC-signed resume token and materialize its PENDING approval on stateless workers."""
        payload = verify_hitl_resume_token(token)
        clean_id = str(expected_approval_id or "").strip()
        clean_user = str(expected_user_id or "").strip()
        if str(payload.get("approval_id") or "") != clean_id:
            raise PermissionError("Approval resume token does not match approval_id.")
        if str(payload.get("user_id") or "") != clean_user:
            raise PermissionError("Forbidden: approval resume token belongs to another user.")

        now_iso = self._now_utc().isoformat(timespec="seconds")
        expires_at = str(payload.get("expires_at") or "")
        if expires_at and expires_at <= now_iso:
            raise ApprovalConflictError(
                f"Approval '{clean_id}' has expired.",
                status="EXPIRED",
            )

        snap = payload.get("workflow_snapshot")
        snap_json = json.dumps(snap, ensure_ascii=False, default=str) if isinstance(snap, dict) else None
        args_json = json.dumps(payload.get("tool_arguments") or {}, ensure_ascii=False, sort_keys=True)

        with self._lock:
            self._begin_immediate()
            try:
                existing = self._conn.execute(
                    "SELECT user_id FROM hitl_approvals WHERE approval_id = ?",
                    (clean_id,),
                ).fetchone()
                if existing is None:
                    self._conn.execute(
                        """
                        INSERT INTO hitl_approvals (
                            approval_id, user_id, conversation_id, thread_id, task_id,
                            agent_name, tool_name, server_id, action_description,
                            tool_arguments_json, action_hash, why_required, risk_level,
                            status, created_at, expires_at, workflow_snapshot_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?)
                        """,
                        (
                            clean_id,
                            clean_user,
                            str(payload.get("conversation_id") or payload.get("thread_id") or "default"),
                            str(payload.get("thread_id") or "default"),
                            payload.get("task_id"),
                            str(payload.get("agent_name") or "mcp_tool_agent"),
                            str(payload.get("tool_name") or ""),
                            str(payload.get("server_id") or "builtin"),
                            str(payload.get("action_description") or ""),
                            args_json,
                            str(payload.get("action_hash") or ""),
                            str(payload.get("why_required") or ""),
                            str(payload.get("risk_level") or "HIGH"),
                            str(payload.get("created_at") or now_iso),
                            expires_at or (self._now_utc() + timedelta(minutes=15)).isoformat(timespec="seconds"),
                            snap_json,
                        ),
                    )
                    self._append_audit(
                        clean_id,
                        clean_user,
                        "RESTORED_STATELESS",
                        "Restored verified approval state from signed resume token.",
                    )
                self._conn.commit()
            except Exception:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise

        return self.get_approval(clean_id, clean_user)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + pad).encode("ascii"))


def sign_hitl_resume_token(rec: Optional[Dict[str, Any]]) -> Optional[str]:
    """Sign an opaque, tamper-proof resume token for stateless serverless HITL approval."""
    if not rec or str(rec.get("status") or "").upper() != "PENDING":
        return None
    from backend.services.security import get_jwt_secret

    payload = {
        "approval_id": rec.get("approval_id"),
        "user_id": rec.get("user_id"),
        "conversation_id": rec.get("conversation_id"),
        "thread_id": rec.get("thread_id"),
        "task_id": rec.get("task_id"),
        "agent_name": rec.get("agent_name"),
        "tool_name": rec.get("tool_name"),
        "server_id": rec.get("server_id"),
        "action_description": rec.get("action_description"),
        "tool_arguments": rec.get("tool_arguments") or {},
        "action_hash": rec.get("action_hash") or "",
        "why_required": rec.get("why_required") or "",
        "risk_level": rec.get("risk_level") or "HIGH",
        "created_at": rec.get("created_at") or "",
        "expires_at": rec.get("expires_at") or "",
        "workflow_snapshot": rec.get("workflow_snapshot"),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True, default=str).encode("utf-8")
    body_b64 = _b64url_encode(raw)
    sig = hmac.new(get_jwt_secret().encode("utf-8"), body_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{body_b64}.{_b64url_encode(sig)}"


def verify_hitl_resume_token(token: str) -> Dict[str, Any]:
    """Verify and decode a signed HITL resume token."""
    cleaned = str(token or "").strip()
    if "." not in cleaned:
        raise ValueError("Invalid HITL resume token.")
    body_b64, sig_b64 = cleaned.split(".", 1)
    from backend.services.security import get_jwt_secret

    expected_sig = _b64url_encode(
        hmac.new(get_jwt_secret().encode("utf-8"), body_b64.encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(sig_b64, expected_sig):
        raise PermissionError("Invalid HITL resume token signature.")
    try:
        data = json.loads(_b64url_decode(body_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("Malformed HITL resume token payload.") from exc
    if not isinstance(data, dict):
        raise ValueError("Malformed HITL resume token payload.")
    return data
