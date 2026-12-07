"""Centralized Observability, LangSmith Tracing, Token/Cost Monitoring & Alert Engine (Feature 7).

Provides:
- Optional, fail-safe LangSmith tracing integration connected via conversation_id and thread_id.
- Centralized SQLite persistence (chatbot.db) for executions, agent runs, tool calls, LLM usage, and alerts.
- Accurate token capture via LangChain callbacks + AIMessage usage metadata, and transparent cost estimation.
- Secret/credential & chain-of-thought scrubbing across all traces, structured logs, and stored metrics.
- Configurable alert evaluation with cooldown deduplication.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger("multi_utility.observability")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

from backend.paths import ROOT_DIR as BASE_DIR, WRITABLE_DIR
DEFAULT_OBS_DB_PATH = WRITABLE_DIR / "chatbot.db"

ExecutionStatus = Literal[
    "SUCCESS",
    "FAILED",
    "RUNNING",
    "PENDING",
    "INTERRUPTED",
    "TIMEOUT",
]

VALID_EXECUTION_STATUSES: Tuple[str, ...] = (
    "SUCCESS",
    "FAILED",
    "RUNNING",
    "PENDING",
    "INTERRUPTED",
    "TIMEOUT",
)

# Default approximate USD cost per 1M tokens for common configured models.
# Unknown models report pricing_available=False and estimated_cost_usd=None cleanly.
DEFAULT_LLM_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "qwen/qwen3.8-27b": {"input": 0.25, "output": 0.60},
    "openai/gpt-oss-20b": {"input": 0.10, "output": 0.30},
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.75},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
}

_SENSITIVE_KEY_RE = re.compile(
    r"(api[_\s-]?key|token|secret|password|passwd|auth|bearer|credential|private[_\s-]?key|reasoning|chain_of_thought|thinking)",
    re.IGNORECASE,
)

_SENSITIVE_VALUE_PATTERNS = (
    re.compile(
        r"\b(gsk_|lsv2_pt_|sk-ant-|sk-proj-|sk-[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\S*",
        re.IGNORECASE,
    ),
    re.compile(
        r"(apikey|api_key|token|secret|password|passwd)=[^&\s]+",
        re.IGNORECASE,
    ),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{10,}", re.IGNORECASE),
)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def sanitize_observability_text(text: Any, max_len: int = 400) -> str:
    """Strip credentials, API keys, and internal chain-of-thought blocks from observability strings."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    raw = _THINK_TAG_RE.sub("", raw).strip()
    for pat in _SENSITIVE_VALUE_PATTERNS:
        raw = pat.sub("[REDACTED]", raw)
    for env_name in (
        "GROQ_API_KEY",
        "ALPHA_VANTAGE_API_KEY",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "APP_AUTH_SECRET",
    ):
        val = os.getenv(env_name, "").strip()
        if val and len(val) >= 6:
            raw = raw.replace(val, "[REDACTED]")
    return raw[:max_len]


def sanitize_trace_data(obj: Any, *, depth: int = 0) -> Any:
    """Recursively redact sensitive keys/values and omit private reasoning from trace metadata."""
    if depth > 4:
        return "[truncated]"
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return sanitize_observability_text(obj, max_len=500)
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = sanitize_trace_data(v, depth=depth + 1)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [sanitize_trace_data(item, depth=depth + 1) for item in obj[:25]]
    return sanitize_observability_text(str(obj), max_len=300)


def _load_pricing_table() -> Dict[str, Dict[str, float]]:
    table = {k: dict(v) for k, v in DEFAULT_LLM_PRICING_PER_1M.items()}
    raw_custom = os.getenv("LLM_PRICING_JSON", "").strip()
    if raw_custom:
        try:
            parsed = json.loads(raw_custom)
            if isinstance(parsed, dict):
                for model_key, rates in parsed.items():
                    if isinstance(rates, dict) and "input" in rates and "output" in rates:
                        table[str(model_key).strip().lower()] = {
                            "input": float(rates["input"]),
                            "output": float(rates["output"]),
                        }
        except Exception:
            pass
    return table


def estimate_llm_cost(
    model: Optional[str],
    *,
    input_tokens: int,
    output_tokens: int,
    tokens_available: bool = True,
) -> Tuple[Optional[float], bool]:
    """Compute estimated USD cost when both token counts and pricing rates exist."""
    if not tokens_available or not model:
        return None, False
    pricing = _load_pricing_table()
    key = str(model).strip().lower()
    rates = pricing.get(key)
    if not rates:
        return None, False
    in_cost = (max(0, int(input_tokens)) / 1_000_000.0) * float(rates["input"])
    out_cost = (max(0, int(output_tokens)) / 1_000_000.0) * float(rates["output"])
    return round(in_cost + out_cost, 8), True


def extract_token_usage_from_message(msg: Any) -> Dict[str, Any]:
    """Extract normalized token counts from AIMessage usage_metadata or response_metadata."""
    if msg is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "tokens_available": False}

    um = getattr(msg, "usage_metadata", None)
    if isinstance(um, dict) and any(k in um for k in ("input_tokens", "output_tokens", "total_tokens")):
        in_tok = int(um.get("input_tokens") or 0)
        out_tok = int(um.get("output_tokens") or 0)
        tot_tok = int(um.get("total_tokens") or (in_tok + out_tok))
        return {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "tokens_available": tot_tok > 0 or in_tok > 0 or out_tok > 0,
        }

    rm = getattr(msg, "response_metadata", None)
    if isinstance(rm, dict):
        tu = rm.get("token_usage") or rm.get("usage")
        if isinstance(tu, dict):
            in_tok = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
            out_tok = int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)
            tot_tok = int(tu.get("total_tokens") or (in_tok + out_tok))
            return {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": tot_tok,
                "tokens_available": tot_tok > 0 or in_tok > 0 or out_tok > 0,
            }

    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "tokens_available": False}


# -------------------
# LangSmith Integration (Fail-safe & Env-configurable)
# -------------------
def is_langsmith_enabled() -> bool:
    """Check environment flags to determine whether LangSmith remote tracing is enabled."""
    if os.getenv("APP_DISABLE_TRACING", "").strip().lower() in ("1", "true", "yes"):
        return False
    flag = (
        os.getenv("LANGSMITH_TRACING", "").strip().lower()
        or os.getenv("LANGCHAIN_TRACING_V2", "").strip().lower()
    )
    if flag not in ("1", "true", "yes"):
        return False
    api_key = (os.getenv("LANGSMITH_API_KEY", "") or os.getenv("LANGCHAIN_API_KEY", "")).strip()
    return bool(api_key)


def get_langsmith_config_status() -> Dict[str, Any]:
    """Return safe LangSmith configuration status (never returns API key values)."""
    return {
        "enabled": is_langsmith_enabled(),
        "project": (
            os.getenv("LANGSMITH_PROJECT")
            or os.getenv("LANGCHAIN_PROJECT")
            or "multi-utility-chatbot"
        ),
        "endpoint": os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
        "api_key_configured": bool(
            (os.getenv("LANGSMITH_API_KEY", "") or os.getenv("LANGCHAIN_API_KEY", "")).strip()
        ),
    }


def _build_trace_url(trace_id: Optional[str]) -> Optional[str]:
    if not trace_id or not is_langsmith_enabled():
        return None
    endpoint = (os.getenv("LANGSMITH_ENDPOINT", "") or "https://smith.langchain.com").rstrip("/")
    base_ui = "https://smith.langchain.com" if "api.smith.langchain.com" in endpoint else endpoint
    project = (
        os.getenv("LANGSMITH_PROJECT")
        or os.getenv("LANGCHAIN_PROJECT")
        or "default"
    )
    return f"{base_ui}/o/default/projects/p/{project}/r/{trace_id}"


@contextmanager
def langsmith_trace_scope(
    *,
    name: str,
    run_type: str = "chain",
    thread_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    tags: Optional[Sequence[str]] = None,
) -> Iterator[Dict[str, Optional[str]]]:
    """Fail-safe context manager creating a LangSmith run span when tracing is active."""
    trace_info: Dict[str, Optional[str]] = {"trace_id": None, "trace_url": None}
    if not is_langsmith_enabled():
        yield trace_info
        return

    clean_meta = sanitize_trace_data(
        {
            **(metadata or {}),
            "thread_id": str(thread_id or ""),
            "conversation_id": str(conversation_id or thread_id or ""),
            "user_id": str(user_id or ""),
        }
    )
    tag_list = [str(t) for t in (tags or []) if t]
    if thread_id:
        tag_list.append(f"thread:{str(thread_id)[:24]}")

    ls_cm = None
    try:
        from langsmith.run_helpers import trace as ls_trace  # type: ignore

        project_name = (
            os.getenv("LANGSMITH_PROJECT")
            or os.getenv("LANGCHAIN_PROJECT")
            or "multi-utility-chatbot"
        )
        ls_cm = ls_trace(
            name=name,
            run_type=run_type,  # type: ignore[arg-type]
            project_name=project_name,
            metadata=clean_meta,
            tags=tag_list,
        )
        run_tree = ls_cm.__enter__()
        rid = str(getattr(run_tree, "trace_id", "") or getattr(run_tree, "id", "") or "")
        if rid:
            trace_info["trace_id"] = rid
            trace_info["trace_url"] = _build_trace_url(rid)
    except Exception as exc:
        ls_cm = None
        # Tracing failures must never break primary AI execution
        logger.debug("LangSmith trace skipped gracefully: %s", type(exc).__name__)

    try:
        yield trace_info
    finally:
        if ls_cm is not None:
            try:
                ls_cm.__exit__(None, None, None)
            except Exception:
                pass


class ObservabilityCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler capturing LLM token usage, latency, and errors per execution."""

    def __init__(
        self,
        *,
        obs_manager: "ObservabilityManager",
        execution_id: str,
        thread_id: str,
        default_provider: str = "groq",
        default_model: str = "",
    ) -> None:
        super().__init__()
        self.obs_manager = obs_manager
        self.execution_id = execution_id
        self.thread_id = thread_id
        self.default_provider = default_provider
        self.default_model = default_model
        self._starts: Dict[str, Tuple[float, str, str]] = {}
        self._lock = threading.Lock()
        self.calls: List[Dict[str, Any]] = []

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        inv_params = kwargs.get("invocation_params") or {}
        model = str(
            inv_params.get("model")
            or inv_params.get("model_name")
            or (serialized or {}).get("kwargs", {}).get("model_name")
            or (serialized or {}).get("kwargs", {}).get("model")
            or self.default_model
            or "unknown"
        )
        provider = str(inv_params.get("_type") or self.default_provider or "groq").replace("-chat", "")
        with self._lock:
            self._starts[str(run_id)] = (time.perf_counter(), provider, model)

    def on_llm_end(self, response: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        with self._lock:
            started_at, provider, model = self._starts.pop(
                str(run_id), (time.perf_counter(), self.default_provider, self.default_model or "unknown")
            )
        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)

        in_tok = 0
        out_tok = 0
        tot_tok = 0
        tokens_ok = False

        llm_output = getattr(response, "llm_output", None)
        if isinstance(llm_output, dict):
            tu = llm_output.get("token_usage") or llm_output.get("usage")
            if isinstance(tu, dict):
                in_tok = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
                out_tok = int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)
                tot_tok = int(tu.get("total_tokens") or (in_tok + out_tok))
                tokens_ok = tot_tok > 0 or in_tok > 0 or out_tok > 0
            if llm_output.get("model_name"):
                model = str(llm_output["model_name"])

        if not tokens_ok:
            gens = getattr(response, "generations", None) or []
            for gen_row in gens:
                for gen in gen_row:
                    msg = getattr(gen, "message", None)
                    parsed = extract_token_usage_from_message(msg)
                    if parsed["tokens_available"]:
                        in_tok += parsed["input_tokens"]
                        out_tok += parsed["output_tokens"]
                        tot_tok += parsed["total_tokens"]
                        tokens_ok = True

        rec = self.obs_manager.record_llm_call(
            execution_id=self.execution_id,
            thread_id=self.thread_id,
            provider=provider,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            tokens_available=tokens_ok,
            latency_ms=latency_ms,
            status="SUCCESS",
        )
        with self._lock:
            self.calls.append(rec)

    def on_llm_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        with self._lock:
            started_at, provider, model = self._starts.pop(
                str(run_id), (time.perf_counter(), self.default_provider, self.default_model or "unknown")
            )
        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        rec = self.obs_manager.record_llm_call(
            execution_id=self.execution_id,
            thread_id=self.thread_id,
            provider=provider,
            model=model,
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            tokens_available=False,
            latency_ms=latency_ms,
            status="FAILED",
            error_type=type(error).__name__,
        )
        with self._lock:
            self.calls.append(rec)


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


class ObservabilityManager:
    """Thread-safe SQLite-backed Observability, Monitoring & Alerting Manager."""

    def __init__(
        self,
        db_path: Path = DEFAULT_OBS_DB_PATH,
        *,
        db_conn: Optional[sqlite3.Connection] = None,
        failure_rate_threshold: Optional[float] = None,
        agent_fail_streak_threshold: Optional[int] = None,
        high_latency_ms_threshold: Optional[float] = None,
        llm_error_rate_threshold: Optional[float] = None,
        token_budget_threshold: Optional[int] = None,
        alert_cooldown_seconds: Optional[int] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()

        self.failure_rate_threshold = (
            failure_rate_threshold
            if failure_rate_threshold is not None
            else _float_env("OBS_ALERT_FAILURE_RATE", 0.30)
        )
        self.agent_fail_streak_threshold = (
            agent_fail_streak_threshold
            if agent_fail_streak_threshold is not None
            else _int_env("OBS_ALERT_AGENT_FAILURES", 3)
        )
        self.high_latency_ms_threshold = (
            high_latency_ms_threshold
            if high_latency_ms_threshold is not None
            else _float_env("OBS_ALERT_HIGH_LATENCY_MS", 15000.0)
        )
        self.llm_error_rate_threshold = (
            llm_error_rate_threshold
            if llm_error_rate_threshold is not None
            else _float_env("OBS_ALERT_LLM_ERROR_RATE", 0.25)
        )
        self.token_budget_threshold = (
            token_budget_threshold
            if token_budget_threshold is not None
            else _int_env("OBS_ALERT_TOKEN_THRESHOLD", 250000)
        )
        self.alert_cooldown_seconds = (
            alert_cooldown_seconds
            if alert_cooldown_seconds is not None
            else _int_env("OBS_ALERT_COOLDOWN_SECONDS", 300)
        )

        if db_conn is not None:
            self._conn = db_conn
            self._owns_conn = False
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                database=str(self.db_path),
                check_same_thread=False,
            )
            self._conn.execute("PRAGMA busy_timeout=5000")
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.Error:
                pass
            self._owns_conn = True

        self._run_migrations()

    def _run_migrations(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS obs_executions (
                    execution_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    workflow_id TEXT NOT NULL,
                    user_id TEXT NOT NULL DEFAULT 'default_user',
                    route TEXT NOT NULL DEFAULT 'GENERAL_CHAT',
                    agent_name TEXT,
                    tool_name TEXT,
                    llm_provider TEXT NOT NULL DEFAULT 'groq',
                    llm_model TEXT,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    latency_ms REAL DEFAULT 0.0,
                    input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    tokens_available INTEGER DEFAULT 0,
                    estimated_cost_usd REAL,
                    pricing_available INTEGER DEFAULT 0,
                    error_type TEXT,
                    error_message TEXT,
                    retry_count INTEGER DEFAULT 0,
                    trace_id TEXT,
                    trace_url TEXT,
                    metadata_json TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_obs_exec_started ON obs_executions (started_at DESC)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_obs_exec_status ON obs_executions (status, started_at DESC)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS obs_agent_runs (
                    run_id TEXT PRIMARY KEY,
                    execution_id TEXT,
                    thread_id TEXT NOT NULL,
                    task_id TEXT,
                    agent_name TEXT NOT NULL,
                    step_id TEXT,
                    status TEXT NOT NULL,
                    latency_ms REAL DEFAULT 0.0,
                    retry_count INTEGER DEFAULT 0,
                    error_type TEXT,
                    error_message TEXT,
                    sources_count INTEGER DEFAULT 0,
                    was_parallel INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_obs_agent_name ON obs_agent_runs (agent_name, created_at DESC)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS obs_tool_calls (
                    call_id TEXT PRIMARY KEY,
                    execution_id TEXT,
                    thread_id TEXT,
                    server_id TEXT NOT NULL DEFAULT 'builtin',
                    tool_name TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'mcp',
                    status TEXT NOT NULL,
                    approval_required INTEGER DEFAULT 0,
                    approval_status TEXT,
                    latency_ms REAL DEFAULT 0.0,
                    error_type TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_obs_tool_name ON obs_tool_calls (tool_name, created_at DESC)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS obs_llm_calls (
                    llm_call_id TEXT PRIMARY KEY,
                    execution_id TEXT,
                    thread_id TEXT,
                    provider TEXT NOT NULL DEFAULT 'groq',
                    model TEXT NOT NULL,
                    input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    tokens_available INTEGER DEFAULT 0,
                    latency_ms REAL DEFAULT 0.0,
                    status TEXT NOT NULL,
                    retry_count INTEGER DEFAULT 0,
                    error_type TEXT,
                    estimated_cost_usd REAL,
                    pricing_available INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_obs_llm_model ON obs_llm_calls (provider, model, created_at DESC)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS obs_alerts (
                    alert_id TEXT PRIMARY KEY,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    entity TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metric_value REAL,
                    threshold_value REAL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    created_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    occurrence_count INTEGER DEFAULT 1
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        if self._owns_conn:
            with self._lock:
                self._conn.close()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def create_callback_handler(
        self,
        *,
        execution_id: str,
        thread_id: str,
        provider: str = "groq",
        model: str = "",
    ) -> ObservabilityCallbackHandler:
        return ObservabilityCallbackHandler(
            obs_manager=self,
            execution_id=execution_id,
            thread_id=thread_id,
            default_provider=provider,
            default_model=model,
        )

    # -------------------
    # Recording Methods
    # -------------------
    def start_execution(
        self,
        *,
        execution_id: Optional[str] = None,
        request_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        thread_id: str = "default",
        workflow_id: str = "chatbot_turn",
        user_id: str = "default_user",
        route: str = "GENERAL_CHAT",
        llm_provider: str = "groq",
        llm_model: Optional[str] = None,
        status: ExecutionStatus = "RUNNING",
        trace_id: Optional[str] = None,
        trace_url: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        eid = execution_id or str(uuid.uuid4())
        rid = request_id or str(uuid.uuid4())
        conv = str(conversation_id or thread_id or "default")
        now_iso = self._now_iso()
        meta_json = json.dumps(sanitize_trace_data(metadata or {}), ensure_ascii=False)
        resolved_url = trace_url or _build_trace_url(trace_id)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO obs_executions (
                    execution_id, request_id, conversation_id, thread_id, workflow_id,
                    user_id, route, llm_provider, llm_model, status, started_at,
                    trace_id, trace_url, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    rid,
                    conv,
                    str(thread_id),
                    workflow_id,
                    str(user_id),
                    route,
                    llm_provider,
                    llm_model,
                    status,
                    now_iso,
                    trace_id,
                    resolved_url,
                    meta_json,
                ),
            )
            self._conn.commit()
        return eid

    def finish_execution(
        self,
        execution_id: str,
        *,
        status: ExecutionStatus,
        route: Optional[str] = None,
        agent_name: Optional[str] = None,
        tool_name: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        latency_ms: float = 0.0,
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
        retry_count: int = 0,
        trace_id: Optional[str] = None,
        trace_url: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        input_tokens_override: Optional[int] = None,
        output_tokens_override: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        now_iso = self._now_iso()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(input_tokens), 0),
                       COALESCE(SUM(output_tokens), 0),
                       COALESCE(SUM(total_tokens), 0),
                       MAX(tokens_available),
                       COALESCE(SUM(COALESCE(estimated_cost_usd, 0.0)), 0.0),
                       MAX(pricing_available),
                       MAX(retry_count)
                FROM obs_llm_calls
                WHERE execution_id = ?
                """,
                (execution_id,),
            ).fetchone()

            in_tok = int(row[0] or 0) if row else 0
            out_tok = int(row[1] or 0) if row else 0
            tot_tok = int(row[2] or 0) if row else 0
            tok_avail = bool(row[3]) if row and row[3] is not None else False
            sum_cost = float(row[4] or 0.0) if row else 0.0
            price_avail = bool(row[5]) if row and row[5] is not None else False
            llm_retries = int(row[6] or 0) if row and row[6] is not None else 0

            if input_tokens_override is not None or output_tokens_override is not None:
                in_tok = int(input_tokens_override or 0)
                out_tok = int(output_tokens_override or 0)
                tot_tok = in_tok + out_tok
                tok_avail = tot_tok > 0
                est, ok_p = estimate_llm_cost(
                    llm_model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    tokens_available=tok_avail,
                )
                sum_cost = float(est or 0.0)
                price_avail = ok_p

            est_cost_val: Optional[float] = round(sum_cost, 8) if price_avail else None
            total_retries = max(int(retry_count), llm_retries)

            existing = self._conn.execute(
                "SELECT metadata_json, trace_id, trace_url, route, llm_model FROM obs_executions WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
            merged_meta: Dict[str, Any] = {}
            if existing and existing[0]:
                try:
                    merged_meta = json.loads(existing[0])
                except Exception:
                    merged_meta = {}
            if metadata:
                merged_meta.update(sanitize_trace_data(metadata))

            final_trace_id = trace_id or (existing[1] if existing else None)
            final_trace_url = trace_url or (existing[2] if existing else None) or _build_trace_url(final_trace_id)

            self._conn.execute(
                """
                UPDATE obs_executions
                SET status = ?,
                    ended_at = ?,
                    route = COALESCE(?, route),
                    agent_name = COALESCE(?, agent_name),
                    tool_name = COALESCE(?, tool_name),
                    llm_provider = COALESCE(?, llm_provider),
                    llm_model = COALESCE(?, llm_model),
                    latency_ms = ?,
                    input_tokens = ?,
                    output_tokens = ?,
                    total_tokens = ?,
                    tokens_available = ?,
                    estimated_cost_usd = ?,
                    pricing_available = ?,
                    error_type = ?,
                    error_message = ?,
                    retry_count = ?,
                    trace_id = ?,
                    trace_url = ?,
                    metadata_json = ?
                WHERE execution_id = ?
                """,
                (
                    status,
                    now_iso,
                    route,
                    agent_name,
                    tool_name,
                    llm_provider,
                    llm_model,
                    round(float(latency_ms), 2),
                    in_tok,
                    out_tok,
                    tot_tok,
                    1 if tok_avail else 0,
                    est_cost_val,
                    1 if price_avail else 0,
                    error_type,
                    sanitize_observability_text(error_message, 350) if error_message else None,
                    total_retries,
                    final_trace_id,
                    final_trace_url,
                    json.dumps(merged_meta, ensure_ascii=False),
                    execution_id,
                ),
            )
            self._conn.commit()

        logger.info(
            "obs_execution id=%s route=%s status=%s latency_ms=%.2f tokens=%d",
            execution_id[:8],
            route or (existing[3] if existing else "unknown"),
            status,
            float(latency_ms),
            tot_tok,
        )
        self.evaluate_alerts()
        return self.get_execution_detail(execution_id)

    def record_llm_call(
        self,
        *,
        execution_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        provider: str = "groq",
        model: str = "unknown",
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: Optional[int] = None,
        tokens_available: Optional[bool] = None,
        latency_ms: float = 0.0,
        status: Literal["SUCCESS", "FAILED", "TIMEOUT"] = "SUCCESS",
        retry_count: int = 0,
        error_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        tot = int(total_tokens if total_tokens is not None else (int(input_tokens) + int(output_tokens)))
        tok_ok = bool(tokens_available) if tokens_available is not None else (tot > 0 or int(input_tokens) > 0 or int(output_tokens) > 0)
        est_cost, price_ok = estimate_llm_cost(
            model,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            tokens_available=tok_ok,
        )
        call_id = str(uuid.uuid4())
        now_iso = self._now_iso()

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO obs_llm_calls (
                    llm_call_id, execution_id, thread_id, provider, model,
                    input_tokens, output_tokens, total_tokens, tokens_available,
                    latency_ms, status, retry_count, error_type,
                    estimated_cost_usd, pricing_available, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    call_id,
                    execution_id,
                    thread_id,
                    str(provider or "groq"),
                    str(model or "unknown"),
                    int(input_tokens),
                    int(output_tokens),
                    tot,
                    1 if tok_ok else 0,
                    round(float(latency_ms), 2),
                    status,
                    int(retry_count),
                    error_type,
                    est_cost,
                    1 if price_ok else 0,
                    now_iso,
                ),
            )
            self._conn.commit()
        return {
            "llm_call_id": call_id,
            "provider": provider,
            "model": model,
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "total_tokens": tot,
            "tokens_available": tok_ok,
            "latency_ms": round(float(latency_ms), 2),
            "status": status,
            "estimated_cost_usd": est_cost,
            "pricing_available": price_ok,
            "created_at": now_iso,
        }

    def record_agent_run(
        self,
        *,
        execution_id: Optional[str] = None,
        thread_id: str = "default",
        task_id: Optional[str] = None,
        agent_name: str,
        step_id: Optional[str] = None,
        status: str,
        latency_ms: float = 0.0,
        retry_count: int = 0,
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
        sources_count: int = 0,
        was_parallel: bool = False,
    ) -> str:
        run_id = str(uuid.uuid4())
        now_iso = self._now_iso()
        norm_status = str(status or "SUCCESS").upper()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO obs_agent_runs (
                    run_id, execution_id, thread_id, task_id, agent_name, step_id,
                    status, latency_ms, retry_count, error_type, error_message,
                    sources_count, was_parallel, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    execution_id,
                    str(thread_id),
                    task_id,
                    str(agent_name),
                    step_id,
                    norm_status,
                    round(float(latency_ms), 2),
                    int(retry_count),
                    error_type,
                    sanitize_observability_text(error_message, 300) if error_message else None,
                    int(sources_count),
                    1 if was_parallel else 0,
                    now_iso,
                ),
            )
            self._conn.commit()
        return run_id

    def record_tool_call(
        self,
        *,
        execution_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        server_id: str = "builtin",
        tool_name: str,
        category: str = "mcp",
        status: str = "success",
        approval_required: Optional[bool] = None,
        approval_status: Optional[str] = None,
        latency_ms: float = 0.0,
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> str:
        call_id = str(uuid.uuid4())
        now_iso = self._now_iso()
        req_flag = (status == "approval_required") if approval_required is None else bool(approval_required)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO obs_tool_calls (
                    call_id, execution_id, thread_id, server_id, tool_name, category,
                    status, approval_required, approval_status, latency_ms,
                    error_type, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    call_id,
                    execution_id,
                    thread_id,
                    str(server_id or "builtin"),
                    str(tool_name),
                    str(category or "mcp"),
                    str(status),
                    1 if req_flag else 0,
                    approval_status,
                    round(float(latency_ms), 2),
                    error_type,
                    sanitize_observability_text(error_message, 300) if error_message else None,
                    now_iso,
                ),
            )
            self._conn.commit()
        return call_id

    # -------------------
    # Alert Engine (Configurable Thresholds + Cooldown Deduplication)
    # -------------------
    def _upsert_alert_unlocked(
        self,
        *,
        alert_type: str,
        severity: Literal["warning", "critical"],
        entity: str,
        message: str,
        metric_value: float,
        threshold_value: float,
    ) -> None:
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat(timespec="seconds")

        row = self._conn.execute(
            """
            SELECT alert_id, last_seen_at, occurrence_count
            FROM obs_alerts
            WHERE alert_type = ? AND entity = ? AND status = 'ACTIVE'
            ORDER BY last_seen_at DESC LIMIT 1
            """,
            (alert_type, entity),
        ).fetchone()

        if row is not None:
            aid, last_seen, count = row
            try:
                prev_dt = datetime.fromisoformat(str(last_seen))
                elapsed = (now - prev_dt).total_seconds()
            except Exception:
                elapsed = 0.0
            # Deduplicate active alerts within cooldown window (or update occurrence count cleanly)
            if elapsed <= max(30, self.alert_cooldown_seconds):
                self._conn.execute(
                    """
                    UPDATE obs_alerts
                    SET last_seen_at = ?, metric_value = ?, message = ?, occurrence_count = ?
                    WHERE alert_id = ?
                    """,
                    (now_iso, round(float(metric_value), 4), message, int(count) + 1, aid),
                )
                return

        self._conn.execute(
            """
            INSERT INTO obs_alerts (
                alert_id, alert_type, severity, entity, message,
                metric_value, threshold_value, status, created_at, last_seen_at, occurrence_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, 1)
            """,
            (
                str(uuid.uuid4()),
                alert_type,
                severity,
                entity,
                message,
                round(float(metric_value), 4),
                round(float(threshold_value), 4),
                now_iso,
                now_iso,
            ),
        )

    def evaluate_alerts(self, *, mcp_manager: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Evaluate global/agent/tool/LLM thresholds without creating duplicate noise."""
        with self._lock:
            # 1. Global execution failure rate (min 5 executions)
            exec_row = self._conn.execute(
                """
                SELECT COUNT(*),
                       SUM(CASE WHEN status IN ('FAILED', 'TIMEOUT') THEN 1 ELSE 0 END),
                       MAX(latency_ms),
                       COALESCE(SUM(total_tokens), 0)
                FROM obs_executions
                WHERE status != 'RUNNING' AND status != 'PENDING'
                """
            ).fetchone()
            if exec_row:
                total_e = int(exec_row[0] or 0)
                failed_e = int(exec_row[1] or 0)
                max_lat = float(exec_row[2] or 0.0)
                sum_tok = int(exec_row[3] or 0)

                if total_e >= 5:
                    rate = failed_e / total_e
                    if rate >= self.failure_rate_threshold:
                        self._upsert_alert_unlocked(
                            alert_type="HIGH_FAILURE_RATE",
                            severity="critical",
                            entity="global",
                            message=f"Overall workflow failure rate is {rate:.1%} ({failed_e}/{total_e} failed/timed out).",
                            metric_value=rate,
                            threshold_value=self.failure_rate_threshold,
                        )
                if max_lat >= self.high_latency_ms_threshold:
                    self._upsert_alert_unlocked(
                        alert_type="HIGH_LATENCY",
                        severity="warning",
                        entity="global",
                        message=f"Workflow latency reached {max_lat:.0f} ms (threshold {self.high_latency_ms_threshold:.0f} ms).",
                        metric_value=max_lat,
                        threshold_value=self.high_latency_ms_threshold,
                    )
                if sum_tok >= self.token_budget_threshold:
                    self._upsert_alert_unlocked(
                        alert_type="TOKEN_THRESHOLD_EXCEEDED",
                        severity="warning",
                        entity="global",
                        message=f"Cumulative token consumption reached {sum_tok:,} tokens (threshold {self.token_budget_threshold:,}).",
                        metric_value=float(sum_tok),
                        threshold_value=float(self.token_budget_threshold),
                    )

            # 2. Repeated agent failures
            agent_rows = self._conn.execute(
                """
                SELECT agent_name,
                       SUM(CASE WHEN status IN ('FAILED', 'ERROR', 'TIMEOUT') THEN 1 ELSE 0 END) AS fails
                FROM obs_agent_runs
                GROUP BY agent_name
                """
            ).fetchall()
            for agent_name, fails in agent_rows:
                f_cnt = int(fails or 0)
                if f_cnt >= self.agent_fail_streak_threshold:
                    self._upsert_alert_unlocked(
                        alert_type="REPEATED_AGENT_FAILURES",
                        severity="critical",
                        entity=str(agent_name),
                        message=f"Agent '{agent_name}' recorded {f_cnt} failed runs (threshold {self.agent_fail_streak_threshold}).",
                        metric_value=float(f_cnt),
                        threshold_value=float(self.agent_fail_streak_threshold),
                    )

            # 3. LLM provider failures (min 4 calls)
            llm_rows = self._conn.execute(
                """
                SELECT provider,
                       COUNT(*),
                       SUM(CASE WHEN status IN ('FAILED', 'TIMEOUT') THEN 1 ELSE 0 END)
                FROM obs_llm_calls
                GROUP BY provider
                """
            ).fetchall()
            for prov, total_l, fail_l in llm_rows:
                tl = int(total_l or 0)
                fl = int(fail_l or 0)
                if tl >= 4 and (fl / tl) >= self.llm_error_rate_threshold:
                    self._upsert_alert_unlocked(
                        alert_type="LLM_PROVIDER_ERRORS",
                        severity="critical",
                        entity=str(prov),
                        message=f"LLM provider '{prov}' error rate is {fl / tl:.1%} ({fl}/{tl} failed).",
                        metric_value=fl / tl,
                        threshold_value=self.llm_error_rate_threshold,
                    )

            # 4. MCP server unavailability (when live manager provided)
            if mcp_manager is not None:
                try:
                    for srv in mcp_manager.list_servers():
                        if srv.get("enabled") and srv.get("status") != "connected":
                            self._upsert_alert_unlocked(
                                alert_type="MCP_SERVER_UNAVAILABLE",
                                severity="critical",
                                entity=str(srv["server_id"]),
                                message=f"Enabled MCP server '{srv['server_id']}' status is '{srv.get('status')}'.",
                                metric_value=1.0,
                                threshold_value=0.0,
                            )
                except Exception:
                    pass

            self._conn.commit()
        return self.list_alerts(status="ACTIVE")

    def list_alerts(
        self,
        *,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            sql = (
                "SELECT alert_id, alert_type, severity, entity, message, "
                "metric_value, threshold_value, status, created_at, last_seen_at, occurrence_count "
                "FROM obs_alerts"
            )
            params: List[Any] = []
            if status:
                sql += " WHERE status = ?"
                params.append(str(status).upper())
            sql += " ORDER BY last_seen_at DESC LIMIT ?"
            params.append(max(1, min(200, int(limit))))
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            return [
                {
                    "alert_id": r[0],
                    "alert_type": r[1],
                    "severity": r[2],
                    "entity": r[3],
                    "message": r[4],
                    "metric_value": r[5],
                    "threshold_value": r[6],
                    "status": r[7],
                    "created_at": r[8],
                    "last_seen_at": r[9],
                    "occurrence_count": int(r[10] or 1),
                }
                for r in rows
            ]

    def acknowledge_alert(self, alert_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE obs_alerts SET status = 'ACKNOWLEDGED' WHERE alert_id = ?",
                (str(alert_id),),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT alert_id, alert_type, severity, entity, message, metric_value, threshold_value, status, created_at, last_seen_at, occurrence_count FROM obs_alerts WHERE alert_id = ?",
                (str(alert_id),),
            ).fetchone()
            if not row:
                return None
            return {
                "alert_id": row[0],
                "alert_type": row[1],
                "severity": row[2],
                "entity": row[3],
                "message": row[4],
                "metric_value": row[5],
                "threshold_value": row[6],
                "status": row[7],
                "created_at": row[8],
                "last_seen_at": row[9],
                "occurrence_count": int(row[10] or 1),
            }

    # -------------------
    # Query & Aggregation APIs (for Monitoring APIs & Observability Dashboard)
    # -------------------
    @staticmethod
    def _build_date_clause(col: str, date_from: Optional[str], date_to: Optional[str]) -> Tuple[str, List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if date_from and date_from.strip():
            clauses.append(f"{col} >= ?")
            params.append(date_from.strip())
        if date_to and date_to.strip():
            dt = date_to.strip()
            if len(dt) == 10:
                dt = f"{dt}T23:59:59+00:00"
            clauses.append(f"{col} <= ?")
            params.append(dt)
        if not clauses:
            return "", []
        return " AND ".join(clauses), params

    def get_overview(
        self,
        *,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        mcp_manager: Optional[Any] = None,
    ) -> Dict[str, Any]:
        date_sql, date_params = self._build_date_clause("started_at", date_from, date_to)
        where_sql = f"WHERE {date_sql}" if date_sql else ""

        with self._lock:
            row = self._conn.execute(
                f"""
                SELECT COUNT(*),
                       SUM(CASE WHEN status = 'SUCCESS' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN status IN ('FAILED', 'TIMEOUT') THEN 1 ELSE 0 END),
                       SUM(CASE WHEN status = 'INTERRUPTED' THEN 1 ELSE 0 END),
                       AVG(latency_ms),
                       COALESCE(SUM(input_tokens), 0),
                       COALESCE(SUM(output_tokens), 0),
                       COALESCE(SUM(total_tokens), 0),
                       COALESCE(SUM(COALESCE(estimated_cost_usd, 0.0)), 0.0),
                       MAX(pricing_available)
                FROM obs_executions
                {where_sql}
                """,
                tuple(date_params),
            ).fetchone()

            route_rows = self._conn.execute(
                f"""
                SELECT route, COUNT(*), AVG(latency_ms)
                FROM obs_executions
                {where_sql}
                GROUP BY route
                ORDER BY COUNT(*) DESC
                """,
                tuple(date_params),
            ).fetchall()

        alerts = self.evaluate_alerts(mcp_manager=mcp_manager)
        total = int(row[0] or 0) if row else 0
        succ = int(row[1] or 0) if row else 0
        fail = int(row[2] or 0) if row else 0
        intr = int(row[3] or 0) if row else 0
        avg_lat = round(float(row[4] or 0.0), 2) if row else 0.0
        price_ok = bool(row[9]) if row and row[9] is not None else False

        return {
            "total_executions": total,
            "successful_executions": succ,
            "failed_executions": fail,
            "interrupted_executions": intr,
            "success_rate": round(succ / total, 4) if total > 0 else 0.0,
            "avg_latency_ms": avg_lat,
            "input_tokens": int(row[5] or 0) if row else 0,
            "output_tokens": int(row[6] or 0) if row else 0,
            "total_tokens": int(row[7] or 0) if row else 0,
            "estimated_cost_usd": round(float(row[8] or 0.0), 6) if price_ok else None,
            "pricing_note": "Estimated USD from configured model rate table; null where rate unavailable.",
            "routes": [
                {"route": r[0], "count": int(r[1]), "avg_latency_ms": round(float(r[2] or 0.0), 2)}
                for r in route_rows
            ],
            "active_alerts": alerts,
            "langsmith": get_langsmith_config_status(),
        }

    def list_executions(
        self,
        *,
        status: Optional[str] = None,
        route: Optional[str] = None,
        agent_name: Optional[str] = None,
        tool_name: Optional[str] = None,
        search_query: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        clauses: List[str] = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(str(status).upper())
        if route:
            clauses.append("route = ?")
            params.append(str(route).upper())
        if agent_name:
            clauses.append("agent_name = ?")
            params.append(str(agent_name))
        if tool_name:
            clauses.append("tool_name = ?")
            params.append(str(tool_name))
        if search_query and search_query.strip():
            like = f"%{search_query.strip().lower()}%"
            clauses.append(
                "(LOWER(execution_id) LIKE ? OR LOWER(thread_id) LIKE ? OR LOWER(route) LIKE ? "
                "OR LOWER(COALESCE(agent_name, '')) LIKE ? OR LOWER(COALESCE(tool_name, '')) LIKE ? "
                "OR LOWER(COALESCE(error_message, '')) LIKE ?)"
            )
            params.extend([like, like, like, like, like, like])

        dsql, dparams = self._build_date_clause("started_at", date_from, date_to)
        if dsql:
            clauses.append(dsql)
            params.extend(dparams)

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        lim = max(1, min(200, int(limit)))
        off = max(0, int(offset))

        with self._lock:
            total = int(
                self._conn.execute(
                    f"SELECT COUNT(*) FROM obs_executions {where_sql}", tuple(params)
                ).fetchone()[0]
                or 0
            )
            rows = self._conn.execute(
                f"""
                SELECT execution_id, request_id, conversation_id, thread_id, workflow_id,
                       user_id, route, agent_name, tool_name, llm_provider, llm_model,
                       status, started_at, ended_at, latency_ms, input_tokens, output_tokens,
                       total_tokens, tokens_available, estimated_cost_usd, pricing_available,
                       error_type, error_message, retry_count, trace_id, trace_url
                FROM obs_executions
                {where_sql}
                ORDER BY started_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                tuple([*params, lim, off]),
            ).fetchall()

        items = [
            {
                "execution_id": r[0],
                "request_id": r[1],
                "conversation_id": r[2],
                "thread_id": r[3],
                "workflow_id": r[4],
                "user_id": r[5],
                "route": r[6],
                "agent_name": r[7],
                "tool_name": r[8],
                "llm_provider": r[9],
                "llm_model": r[10],
                "status": r[11],
                "started_at": r[12],
                "ended_at": r[13],
                "latency_ms": float(r[14] or 0.0),
                "input_tokens": int(r[15] or 0),
                "output_tokens": int(r[16] or 0),
                "total_tokens": int(r[17] or 0),
                "tokens_available": bool(r[18]),
                "estimated_cost_usd": r[19],
                "pricing_available": bool(r[20]),
                "error_type": r[21],
                "error_message": r[22],
                "retry_count": int(r[23] or 0),
                "trace_id": r[24],
                "trace_url": r[25],
            }
            for r in rows
        ]
        return {"executions": items, "total": total, "limit": lim, "offset": off}

    def get_execution_detail(self, execution_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT execution_id, request_id, conversation_id, thread_id, workflow_id,
                       user_id, route, agent_name, tool_name, llm_provider, llm_model,
                       status, started_at, ended_at, latency_ms, input_tokens, output_tokens,
                       total_tokens, tokens_available, estimated_cost_usd, pricing_available,
                       error_type, error_message, retry_count, trace_id, trace_url, metadata_json
                FROM obs_executions
                WHERE execution_id = ?
                """,
                (str(execution_id),),
            ).fetchone()
            if row is None:
                return None

            agent_rows = self._conn.execute(
                """
                SELECT run_id, agent_name, step_id, status, latency_ms, retry_count,
                       error_type, error_message, sources_count, was_parallel, created_at
                FROM obs_agent_runs
                WHERE execution_id = ?
                ORDER BY created_at ASC
                """,
                (str(execution_id),),
            ).fetchall()

            tool_rows = self._conn.execute(
                """
                SELECT call_id, server_id, tool_name, category, status, approval_required,
                       approval_status, latency_ms, error_type, error_message, created_at
                FROM obs_tool_calls
                WHERE execution_id = ?
                ORDER BY created_at ASC
                """,
                (str(execution_id),),
            ).fetchall()

            llm_rows = self._conn.execute(
                """
                SELECT llm_call_id, provider, model, input_tokens, output_tokens, total_tokens,
                       tokens_available, latency_ms, status, retry_count, error_type,
                       estimated_cost_usd, pricing_available, created_at
                FROM obs_llm_calls
                WHERE execution_id = ?
                ORDER BY created_at ASC
                """,
                (str(execution_id),),
            ).fetchall()

        meta: Dict[str, Any] = {}
        if row[26]:
            try:
                meta = json.loads(row[26])
            except Exception:
                meta = {}

        return {
            "execution_id": row[0],
            "request_id": row[1],
            "conversation_id": row[2],
            "thread_id": row[3],
            "workflow_id": row[4],
            "user_id": row[5],
            "route": row[6],
            "agent_name": row[7],
            "tool_name": row[8],
            "llm_provider": row[9],
            "llm_model": row[10],
            "status": row[11],
            "started_at": row[12],
            "ended_at": row[13],
            "latency_ms": float(row[14] or 0.0),
            "input_tokens": int(row[15] or 0),
            "output_tokens": int(row[16] or 0),
            "total_tokens": int(row[17] or 0),
            "tokens_available": bool(row[18]),
            "estimated_cost_usd": row[19],
            "pricing_available": bool(row[20]),
            "error_type": row[21],
            "error_message": row[22],
            "retry_count": int(row[23] or 0),
            "trace_id": row[24],
            "trace_url": row[25],
            "metadata": meta,
            "agent_runs": [
                {
                    "run_id": a[0],
                    "agent_name": a[1],
                    "step_id": a[2],
                    "status": a[3],
                    "latency_ms": float(a[4] or 0.0),
                    "retry_count": int(a[5] or 0),
                    "error_type": a[6],
                    "error_message": a[7],
                    "sources_count": int(a[8] or 0),
                    "was_parallel": bool(a[9]),
                    "created_at": a[10],
                }
                for a in agent_rows
            ],
            "tool_calls": [
                {
                    "call_id": t[0],
                    "server_id": t[1],
                    "tool_name": t[2],
                    "category": t[3],
                    "status": t[4],
                    "approval_required": bool(t[5]),
                    "approval_status": t[6],
                    "latency_ms": float(t[7] or 0.0),
                    "error_type": t[8],
                    "error_message": t[9],
                    "created_at": t[10],
                }
                for t in tool_rows
            ],
            "llm_calls": [
                {
                    "llm_call_id": l[0],
                    "provider": l[1],
                    "model": l[2],
                    "input_tokens": int(l[3] or 0),
                    "output_tokens": int(l[4] or 0),
                    "total_tokens": int(l[5] or 0),
                    "tokens_available": bool(l[6]),
                    "latency_ms": float(l[7] or 0.0),
                    "status": l[8],
                    "retry_count": int(l[9] or 0),
                    "error_type": l[10],
                    "estimated_cost_usd": l[11],
                    "pricing_available": bool(l[12]),
                    "created_at": l[13],
                }
                for l in llm_rows
            ],
        }

    def get_agent_metrics(
        self,
        *,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> Dict[str, Any]:
        dsql, dparams = self._build_date_clause("created_at", date_from, date_to)
        where_sql = f"WHERE {dsql}" if dsql else ""

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT agent_name,
                       COUNT(*),
                       SUM(CASE WHEN status IN ('COMPLETED', 'SUCCESS', 'PARTIALLY COMPLETED') THEN 1 ELSE 0 END),
                       SUM(CASE WHEN status IN ('FAILED', 'ERROR', 'TIMEOUT') THEN 1 ELSE 0 END),
                       AVG(latency_ms),
                       SUM(retry_count),
                       SUM(was_parallel)
                FROM obs_agent_runs
                {where_sql}
                GROUP BY agent_name
                ORDER BY COUNT(*) DESC
                """,
                tuple(dparams),
            ).fetchall()

            esql, eparams = self._build_date_clause("started_at", date_from, date_to)
            sup_where = "WHERE route = 'MULTI_STEP_TASK'" + (f" AND {esql}" if esql else "")
            sup_row = self._conn.execute(
                f"""
                SELECT COUNT(*),
                       SUM(CASE WHEN status = 'SUCCESS' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN status IN ('FAILED', 'TIMEOUT') THEN 1 ELSE 0 END),
                       AVG(latency_ms)
                FROM obs_executions
                {sup_where}
                """,
                tuple(eparams),
            ).fetchone()

        agents = []
        for r in rows:
            tot = int(r[1] or 0)
            succ = int(r[2] or 0)
            fail = int(r[3] or 0)
            agents.append(
                {
                    "agent_name": r[0],
                    "executions": tot,
                    "success_count": succ,
                    "failure_count": fail,
                    "success_rate": round(succ / tot, 4) if tot > 0 else 0.0,
                    "failure_rate": round(fail / tot, 4) if tot > 0 else 0.0,
                    "avg_latency_ms": round(float(r[4] or 0.0), 2),
                    "total_retries": int(r[5] or 0),
                    "parallel_runs": int(r[6] or 0),
                }
            )

        sup_tot = int(sup_row[0] or 0) if sup_row else 0
        return {
            "agents": agents,
            "supervisor": {
                "multi_step_workflows": sup_tot,
                "completed_workflows": int(sup_row[1] or 0) if sup_row else 0,
                "failed_workflows": int(sup_row[2] or 0) if sup_row else 0,
                "completion_rate": round(int(sup_row[1] or 0) / sup_tot, 4) if sup_tot > 0 else 0.0,
                "avg_workflow_latency_ms": round(float(sup_row[3] or 0.0), 2) if sup_row else 0.0,
            },
        }

    def get_tool_metrics(
        self,
        *,
        mcp_manager: Optional[Any] = None,
        hitl_manager: Optional[Any] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> Dict[str, Any]:
        dsql, dparams = self._build_date_clause("created_at", date_from, date_to)
        where_sql = f"WHERE {dsql}" if dsql else ""

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT tool_name,
                       server_id,
                       category,
                       COUNT(*),
                       SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN status IN ('error', 'unauthorized', 'invalid_arguments', 'tool_not_found', 'server_disconnected') THEN 1 ELSE 0 END),
                       SUM(CASE WHEN status = 'timeout' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN approval_required = 1 THEN 1 ELSE 0 END),
                       AVG(latency_ms)
                FROM obs_tool_calls
                {where_sql}
                GROUP BY tool_name, server_id, category
                ORDER BY COUNT(*) DESC
                """,
                tuple(dparams),
            ).fetchall()

            hitl_counts = {"PENDING": 0, "APPROVED": 0, "REJECTED": 0, "EXECUTED": 0, "EXPIRED": 0, "CANCELLED": 0, "FAILED": 0}
            try:
                hrows = self._conn.execute(
                    "SELECT status, COUNT(*) FROM hitl_approvals GROUP BY status"
                ).fetchall()
                for st_val, cnt in hrows:
                    hitl_counts[str(st_val)] = int(cnt or 0)
            except sqlite3.Error:
                pass

        tools = []
        for r in rows:
            tot = int(r[3] or 0)
            succ = int(r[4] or 0)
            tools.append(
                {
                    "tool_name": r[0],
                    "server_id": r[1],
                    "category": r[2],
                    "usage_count": tot,
                    "success_count": succ,
                    "failure_count": int(r[5] or 0),
                    "timeout_count": int(r[6] or 0),
                    "approval_required_count": int(r[7] or 0),
                    "success_rate": round(succ / tot, 4) if tot > 0 else 0.0,
                    "avg_latency_ms": round(float(r[8] or 0.0), 2),
                }
            )

        servers = []
        if mcp_manager is not None:
            try:
                for s in mcp_manager.list_servers():
                    servers.append(
                        {
                            "server_id": s.get("server_id"),
                            "server_name": s.get("server_name"),
                            "transport": s.get("transport"),
                            "enabled": s.get("enabled"),
                            "status": s.get("status"),
                            "tool_count": s.get("tool_count", 0),
                            "last_execution_status": s.get("last_execution_status"),
                            "last_error": s.get("last_error"),
                        }
                    )
            except Exception:
                pass

        return {
            "tools": tools,
            "servers": servers,
            "approvals_summary": hitl_counts,
        }

    def get_llm_usage(
        self,
        *,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> Dict[str, Any]:
        dsql, dparams = self._build_date_clause("created_at", date_from, date_to)
        where_sql = f"WHERE {dsql}" if dsql else ""

        with self._lock:
            by_model_rows = self._conn.execute(
                f"""
                SELECT provider,
                       model,
                       COUNT(*),
                       SUM(CASE WHEN status IN ('FAILED', 'TIMEOUT') THEN 1 ELSE 0 END),
                       COALESCE(SUM(input_tokens), 0),
                       COALESCE(SUM(output_tokens), 0),
                       COALESCE(SUM(total_tokens), 0),
                       AVG(latency_ms),
                       SUM(retry_count),
                       COALESCE(SUM(COALESCE(estimated_cost_usd, 0.0)), 0.0),
                       MAX(pricing_available),
                       MAX(tokens_available)
                FROM obs_llm_calls
                {where_sql}
                GROUP BY provider, model
                ORDER BY total_tokens DESC, COUNT(*) DESC
                """,
                tuple(dparams),
            ).fetchall()

            by_provider_rows = self._conn.execute(
                f"""
                SELECT provider,
                       COUNT(*),
                       SUM(CASE WHEN status IN ('FAILED', 'TIMEOUT') THEN 1 ELSE 0 END),
                       COALESCE(SUM(total_tokens), 0),
                       COALESCE(SUM(COALESCE(estimated_cost_usd, 0.0)), 0.0),
                       MAX(pricing_available),
                       AVG(latency_ms)
                FROM obs_llm_calls
                {where_sql}
                GROUP BY provider
                ORDER BY COUNT(*) DESC
                """,
                tuple(dparams),
            ).fetchall()

            trend_rows = self._conn.execute(
                f"""
                SELECT SUBSTR(created_at, 1, 10) AS day,
                       COUNT(*),
                       COALESCE(SUM(total_tokens), 0),
                       COALESCE(SUM(COALESCE(estimated_cost_usd, 0.0)), 0.0)
                FROM obs_llm_calls
                {where_sql}
                GROUP BY day
                ORDER BY day ASC
                """,
                tuple(dparams),
            ).fetchall()

        models = []
        for r in by_model_rows:
            tot_calls = int(r[2] or 0)
            fails = int(r[3] or 0)
            price_ok = bool(r[10])
            models.append(
                {
                    "provider": r[0],
                    "model": r[1],
                    "calls": tot_calls,
                    "error_count": fails,
                    "error_rate": round(fails / tot_calls, 4) if tot_calls > 0 else 0.0,
                    "input_tokens": int(r[4] or 0),
                    "output_tokens": int(r[5] or 0),
                    "total_tokens": int(r[6] or 0),
                    "tokens_available": bool(r[11]),
                    "avg_latency_ms": round(float(r[7] or 0.0), 2),
                    "retry_count": int(r[8] or 0),
                    "estimated_cost_usd": round(float(r[9] or 0.0), 6) if price_ok else None,
                    "pricing_available": price_ok,
                }
            )

        providers = []
        for p in by_provider_rows:
            pc = int(p[1] or 0)
            pf = int(p[2] or 0)
            pok = bool(p[5])
            providers.append(
                {
                    "provider": p[0],
                    "calls": pc,
                    "error_rate": round(pf / pc, 4) if pc > 0 else 0.0,
                    "total_tokens": int(p[3] or 0),
                    "estimated_cost_usd": round(float(p[4] or 0.0), 6) if pok else None,
                    "pricing_available": pok,
                    "avg_latency_ms": round(float(p[6] or 0.0), 2),
                }
            )

        trends = [
            {
                "date": t[0],
                "calls": int(t[1] or 0),
                "total_tokens": int(t[2] or 0),
                "estimated_cost_usd": round(float(t[3] or 0.0), 6),
            }
            for t in trend_rows
        ]

        return {"providers": providers, "models": models, "trends": trends}

