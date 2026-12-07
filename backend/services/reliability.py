"""Reliability, Fault Tolerance, Rate Limiting & Health Check Module (Feature 8).

Provides:
1. Circuit Breaker (`CircuitBreaker`, `CIRCUIT_BREAKERS`) with CLOSED / OPEN / HALF_OPEN states.
2. Bounded exponential backoff retries strictly gated on `is_idempotent=True`.
3. Resilient LLM invocation with fallback across configured Groq models on transient outages.
4. SQLite connection hardening, WAL mode, busy timeout recovery, and online backup helper.
5. Distributed-ready Sliding Window / Token Bucket Rate Limiter with optional Redis backend
   (`REDIS_URL`) and automatic thread-safe in-memory fallback + degraded status tracking.
6. Concurrency limiter for parallel agent workflows / background tasks & daily token budget guard.
7. Liveness & dependency readiness checks (`check_liveness`, `check_readiness`) without exposing secrets.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import random
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple, TypeVar

logger = logging.getLogger("multi_utility.reliability")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

T = TypeVar("T")


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


# -------------------
# Exceptions
# -------------------
class CircuitBreakerOpenError(RuntimeError):
    """Raised when a service circuit breaker is OPEN and rejects calls fast."""


class RateLimitExceededError(RuntimeError):
    """Raised when a request, upload, LLM, tool, or token budget limit is exceeded."""

    def __init__(self, message: str, *, retry_after_s: int = 60, limit_name: str = "rate_limit") -> None:
        super().__init__(message)
        self.retry_after_s = max(1, int(retry_after_s))
        self.limit_name = limit_name


# -------------------
# Circuit Breaker
# -------------------
class CircuitBreaker:
    """Thread-safe service circuit breaker with CLOSED -> OPEN -> HALF_OPEN state machine."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
        half_open_max_calls: int = 1,
    ) -> None:
        self.name = name
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout_s = max(1.0, float(recovery_timeout_s))
        self.half_open_max_calls = max(1, int(half_open_max_calls))

        self._lock = threading.RLock()
        self._state: str = "CLOSED"
        self._consecutive_failures: int = 0
        self._opened_at: float = 0.0
        self._half_open_in_flight: int = 0
        self._last_error: Optional[str] = None

    @property
    def state(self) -> str:
        with self._lock:
            if self._state == "OPEN" and (time.monotonic() - self._opened_at) >= self.recovery_timeout_s:
                self._state = "HALF_OPEN"
                self._half_open_in_flight = 0
            return self._state

    def allow_request(self) -> None:
        with self._lock:
            st = self.state
            if st == "OPEN":
                remaining = max(0.0, self.recovery_timeout_s - (time.monotonic() - self._opened_at))
                raise CircuitBreakerOpenError(
                    f"Circuit breaker '{self.name}' is OPEN (retry in {remaining:.1f}s)."
                )
            if st == "HALF_OPEN":
                if self._half_open_in_flight >= self.half_open_max_calls:
                    raise CircuitBreakerOpenError(
                        f"Circuit breaker '{self.name}' is HALF_OPEN probe busy."
                    )
                self._half_open_in_flight += 1

    def record_success(self) -> None:
        with self._lock:
            self._state = "CLOSED"
            self._consecutive_failures = 0
            self._half_open_in_flight = 0
            self._last_error = None

    def record_failure(self, exc: Optional[BaseException] = None) -> None:
        with self._lock:
            if self._state == "HALF_OPEN":
                self._state = "OPEN"
                self._opened_at = time.monotonic()
                self._half_open_in_flight = 0
                self._consecutive_failures = self.failure_threshold
                self._last_error = type(exc).__name__ if exc else "failure"
                return

            self._consecutive_failures += 1
            self._last_error = type(exc).__name__ if exc else "failure"
            if self._consecutive_failures >= self.failure_threshold:
                self._state = "OPEN"
                self._opened_at = time.monotonic()
                logger.warning(
                    "circuit_breaker_opened service=%s failures=%d last_error=%s",
                    self.name,
                    self._consecutive_failures,
                    self._last_error,
                )

    def reset(self) -> None:
        with self._lock:
            self._state = "CLOSED"
            self._consecutive_failures = 0
            self._opened_at = 0.0
            self._half_open_in_flight = 0
            self._last_error = None

    def call(self, fn: Callable[[], T]) -> T:
        self.allow_request()
        try:
            res = fn()
            self.record_success()
            return res
        except Exception as exc:
            self.record_failure(exc)
            raise

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "service": self.name,
                "state": self.state,
                "consecutive_failures": self._consecutive_failures,
                "failure_threshold": self.failure_threshold,
                "recovery_timeout_s": self.recovery_timeout_s,
                "last_error": self._last_error,
            }


class CircuitBreakerRegistry:
    """Centralized registry of per-service circuit breakers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._breakers: Dict[str, CircuitBreaker] = {}

    def get(
        self,
        service_name: str,
        *,
        failure_threshold: Optional[int] = None,
        recovery_timeout_s: Optional[float] = None,
    ) -> CircuitBreaker:
        with self._lock:
            if service_name not in self._breakers:
                self._breakers[service_name] = CircuitBreaker(
                    service_name,
                    failure_threshold=(
                        failure_threshold
                        if failure_threshold is not None
                        else _int_env("CB_FAILURE_THRESHOLD", 3)
                    ),
                    recovery_timeout_s=(
                        recovery_timeout_s
                        if recovery_timeout_s is not None
                        else _float_env("CB_RECOVERY_TIMEOUT_S", 30.0)
                    ),
                )
            return self._breakers[service_name]

    def reset_all(self) -> None:
        with self._lock:
            for cb in self._breakers.values():
                cb.reset()

    def status_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [cb.snapshot() for cb in self._breakers.values()]


CIRCUIT_BREAKERS = CircuitBreakerRegistry()


# -------------------
# Exponential Backoff Retries (Idempotent-Only) + Retry-After Support
# -------------------
def is_transient_exception(exc: BaseException) -> bool:
    """Return True if an exception represents a likely transient I/O or rate-limit fault."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    transient_markers = (
        "timeout",
        "timed out",
        "temporar",
        "ratelimit",
        "rate limit",
        "rate_limit",
        "tokens per minute",
        "requests per minute",
        "429",
        "502",
        "503",
        "504",
        "connection",
    )
    return any(m in name or m in msg for m in transient_markers)


def extract_retry_after_seconds(exc: BaseException) -> float:
    """Extract provider retry-after / reset delay in seconds when supplied by HTTP headers or message."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers is not None:
        for hdr in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
            raw = headers.get(hdr) if hasattr(headers, "get") else None
            if raw:
                val_str = str(raw).strip().lower()
                m_ms = re.fullmatch(r"(\d+(?:\.\d+)?)ms", val_str)
                if m_ms:
                    return max(0.05, float(m_ms.group(1)) / 1000.0)
                m_s = re.fullmatch(r"(\d+(?:\.\d+)?)s?", val_str)
                if m_s:
                    return max(0.1, float(m_s.group(1)))
                m_min_s = re.fullmatch(r"(\d+)m(\d+(?:\.\d+)?)s", val_str)
                if m_min_s:
                    return float(m_min_s.group(1)) * 60.0 + float(m_min_s.group(2))

    msg = str(exc or "")
    m_msg_s = re.search(r"try\s+again\s+in\s+(\d+(?:\.\d+)?)\s*s\b", msg, re.IGNORECASE)
    if m_msg_s:
        return max(0.1, float(m_msg_s.group(1)))
    m_msg_ms = re.search(r"try\s+again\s+in\s+(\d+(?:\.\d+)?)\s*ms\b", msg, re.IGNORECASE)
    if m_msg_ms:
        return max(0.05, float(m_msg_ms.group(1)) / 1000.0)
    return 0.0


def retry_idempotent(
    fn: Callable[[], T],
    *,
    is_idempotent: bool = True,
    max_attempts: int = 3,
    base_delay_s: float = 0.25,
    max_delay_s: float = 12.0,
    circuit_breaker: Optional[CircuitBreaker] = None,
    should_retry: Optional[Callable[[BaseException], bool]] = None,
) -> T:
    """Execute `fn` with bounded exponential backoff + Retry-After + jitter ONLY when `is_idempotent=True`."""
    attempts = max(1, int(max_attempts)) if is_idempotent else 1
    predicate = should_retry or is_transient_exception
    last_exc: Optional[BaseException] = None

    for attempt in range(1, attempts + 1):
        if circuit_breaker is not None:
            circuit_breaker.allow_request()
        try:
            result = fn()
            if circuit_breaker is not None:
                circuit_breaker.record_success()
            return result
        except CircuitBreakerOpenError:
            raise
        except Exception as exc:
            last_exc = exc
            if circuit_breaker is not None:
                circuit_breaker.record_failure(exc)
            if not is_idempotent or attempt >= attempts or not predicate(exc):
                raise
            exp_delay = base_delay_s * (2 ** (attempt - 1))
            retry_after = extract_retry_after_seconds(exc)
            delay = min(max_delay_s, max(exp_delay, retry_after))
            jitter = random.uniform(0.0, min(0.5, delay * 0.2))
            time.sleep(delay + jitter)

    assert last_exc is not None
    raise last_exc


def invoke_llm_with_resilience(
    invoke_fn: Callable[[Any], T],
    *,
    primary_llm: Any,
    fallback_llms: Sequence[Any] = (),
    service_name: str = "llm_groq",
    is_idempotent: bool = True,
    max_attempts: int = 2,
) -> T:
    """Run an LLM call guarded by a circuit breaker, safe retries, and ordered fallback providers/models."""
    breaker = CIRCUIT_BREAKERS.get(service_name)
    candidates = [primary_llm, *[m for m in fallback_llms if m is not None and m is not primary_llm]]
    last_exc: Optional[BaseException] = None

    for idx, llm_candidate in enumerate(candidates):
        try:
            return retry_idempotent(
                lambda: invoke_fn(llm_candidate),
                is_idempotent=is_idempotent,
                max_attempts=max_attempts,
                base_delay_s=0.2,
                circuit_breaker=breaker if idx == 0 else None,
            )
        except CircuitBreakerOpenError as exc:
            last_exc = exc
            # If primary breaker is OPEN and fallback models exist, try fallback candidates
            continue
        except Exception as exc:
            last_exc = exc
            if not is_transient_exception(exc):
                raise
            continue

    assert last_exc is not None
    raise last_exc


# -------------------
# Database Hardening, Retry Recovery & Online Backup
# -------------------
def open_hardened_sqlite(db_path: Path | str, *, busy_timeout_ms: int = 5000) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode, busy_timeout, and foreign_keys."""
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    db_conn = sqlite3.connect(database=path_str, check_same_thread=False)
    try:
        db_conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        db_conn.execute("PRAGMA foreign_keys=ON")
        if path_str != ":memory:":
            db_conn.execute("PRAGMA journal_mode=WAL")
            db_conn.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.Error:
        pass
    return db_conn


def execute_sqlite_with_recovery(
    db_conn: sqlite3.Connection,
    op_fn: Callable[[sqlite3.Connection], T],
    *,
    max_attempts: int = 3,
    lock: Optional[threading.RLock] = None,
) -> T:
    """Execute a SQLite operation with bounded retry recovery on transient locked/busy errors."""
    last_exc: Optional[sqlite3.Error] = None
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            if lock is not None:
                with lock:
                    return op_fn(db_conn)
            return op_fn(db_conn)
        except sqlite3.OperationalError as exc:
            last_exc = exc
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt < max_attempts:
                time.sleep(0.05 * attempt)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def backup_sqlite_database(src_path: Path, dest_path: Path) -> Dict[str, Any]:
    """Create a consistent online backup snapshot of SQLite using `sqlite3.Connection.backup()`."""
    src = Path(src_path)
    if not src.exists():
        raise FileNotFoundError(f"Source database '{src}' does not exist.")
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(src)) as src_conn, sqlite3.connect(str(dest)) as dst_conn:
        src_conn.backup(dst_conn)
    return {
        "source": str(src),
        "backup_path": str(dest),
        "bytes": dest.stat().st_size,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# -------------------
# Rate Limiting & Resource Controls (Sliding Window + Optional Redis)
# -------------------
class RateLimiter:
    """Configurable per-user sliding-window rate limiter with optional Redis + safe memory fallback."""

    def __init__(self, *, redis_url: Optional[str] = None) -> None:
        self._lock = threading.RLock()
        self._windows: Dict[str, Deque[float]] = {}
        self._daily_tokens: Dict[str, int] = {}
        self._redis_url = (redis_url if redis_url is not None else os.getenv("REDIS_URL", "")).strip()
        self._redis_client: Optional[Any] = None
        self._redis_error: Optional[str] = None
        if self._redis_url:
            self._init_redis()

    def _init_redis(self) -> None:
        try:
            import redis  # type: ignore

            client = redis.Redis.from_url(
                self._redis_url,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
                decode_responses=True,
            )
            client.ping()
            self._redis_client = client
            self._redis_error = None
        except Exception as exc:
            self._redis_client = None
            self._redis_error = type(exc).__name__
            logger.warning("Redis unavailable (%s); falling back to in-memory rate limiter.", self._redis_error)

    def backend_status(self) -> Dict[str, Any]:
        if not self._redis_url:
            return {"mode": "in_memory", "redis_configured": False, "redis_healthy": True}
        if self._redis_client is not None:
            try:
                self._redis_client.ping()
                return {"mode": "redis", "redis_configured": True, "redis_healthy": True}
            except Exception as exc:
                self._redis_error = type(exc).__name__
        return {
            "mode": "in_memory_fallback",
            "redis_configured": True,
            "redis_healthy": False,
            "error": self._redis_error or "unreachable",
        }

    def check_and_consume(
        self,
        *,
        scope: str,
        subject: str,
        limit: int,
        window_seconds: int = 60,
    ) -> Tuple[bool, int]:
        """Record a hit in `(scope, subject)` sliding window; returns `(allowed, retry_after_s)`."""
        if limit <= 0:
            return True, 0

        key = f"rl:{scope}:{subject}"
        now = time.time()

        if self._redis_client is not None:
            try:
                cutoff = now - window_seconds
                pipe = self._redis_client.pipeline()
                pipe.zremrangebyscore(key, 0, cutoff)
                pipe.zcard(key)
                pipe.zadd(key, {f"{now}:{random.random()}": now})
                pipe.expire(key, window_seconds + 5)
                _, current_count, _, _ = pipe.execute()
                if int(current_count or 0) >= limit:
                    self._redis_client.zremrangebyscore(key, now, now + 1)
                    return False, max(1, window_seconds // 2)
                return True, 0
            except Exception as exc:
                self._redis_error = type(exc).__name__
                # Graceful fallback to in-memory limiter if Redis goes down mid-request

        with self._lock:
            dq = self._windows.setdefault(key, deque())
            cutoff = now - window_seconds
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(window_seconds - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            return True, 0

    def enforce(
        self,
        *,
        scope: str,
        subject: str,
        limit: int,
        window_seconds: int = 60,
    ) -> None:
        allowed, retry_after = self.check_and_consume(
            scope=scope,
            subject=subject,
            limit=limit,
            window_seconds=window_seconds,
        )
        if not allowed:
            raise RateLimitExceededError(
                f"Rate limit exceeded for '{scope}' ({limit} per {window_seconds}s). Retry in {retry_after}s.",
                retry_after_s=retry_after,
                limit_name=scope,
            )

    def check_and_add_tokens(self, *, user_id: str, tokens: int, daily_limit: Optional[int] = None) -> None:
        limit = daily_limit if daily_limit is not None else _int_env("TOKEN_BUDGET_PER_USER_DAILY", 500_000)
        if limit <= 0 or tokens <= 0:
            return
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        key = f"{day}:{user_id}"
        with self._lock:
            used = self._daily_tokens.get(key, 0)
            if used + tokens > limit:
                raise RateLimitExceededError(
                    f"Daily token budget exceeded for user '{user_id}' ({used}/{limit} tokens).",
                    retry_after_s=3600,
                    limit_name="token_budget",
                )
            self._daily_tokens[key] = used + tokens

    def reset(self) -> None:
        with self._lock:
            self._windows.clear()
            self._daily_tokens.clear()


class ConcurrencyLimiter:
    """Global and per-user concurrency guard for long-running / multi-agent tasks."""

    def __init__(self, *, max_global: Optional[int] = None, max_per_user: Optional[int] = None) -> None:
        self._lock = threading.RLock()
        self.max_global = max_global if max_global is not None else _int_env("MAX_CONCURRENT_AGENT_TASKS", 8)
        self.max_per_user = max_per_user if max_per_user is not None else _int_env("MAX_USER_CONCURRENT_TASKS", 3)
        self._active_global = 0
        self._active_by_user: Dict[str, int] = {}

    @contextmanager
    def acquire(self, user_id: str) -> Iterator[None]:
        uid = str(user_id or "default_user")
        with self._lock:
            if self._active_global >= self.max_global:
                raise RateLimitExceededError(
                    "System concurrency capacity reached for background/agent workflows.",
                    retry_after_s=10,
                    limit_name="global_concurrency",
                )
            user_cur = self._active_by_user.get(uid, 0)
            if user_cur >= self.max_per_user:
                raise RateLimitExceededError(
                    f"Too many concurrent workflows active for user '{uid}'.",
                    retry_after_s=10,
                    limit_name="user_concurrency",
                )
            self._active_global += 1
            self._active_by_user[uid] = user_cur + 1
        try:
            yield
        finally:
            with self._lock:
                self._active_global = max(0, self._active_global - 1)
                rem = max(0, self._active_by_user.get(uid, 1) - 1)
                if rem == 0:
                    self._active_by_user.pop(uid, None)
                else:
                    self._active_by_user[uid] = rem


RATE_LIMITER = RateLimiter()
CONCURRENCY_LIMITER = ConcurrencyLimiter()


def get_rate_limit_settings() -> Dict[str, int]:
    return {
        "api_rpm": _int_env("RATE_LIMIT_API_RPM", 120),
        "llm_rpm": _int_env("RATE_LIMIT_LLM_RPM", 40),
        "uploads_per_hour": _int_env("RATE_LIMIT_UPLOADS_PER_HOUR", 20),
        "mcp_rpm": _int_env("RATE_LIMIT_MCP_RPM", 60),
        "token_budget_daily": _int_env("TOKEN_BUDGET_PER_USER_DAILY", 500_000),
        "max_request_bytes": _int_env("MAX_REQUEST_BODY_BYTES", 2 * 1024 * 1024),
    }


# -------------------
# Health & Readiness Checks (Zero secret/internal path leakage)
# -------------------
def check_liveness() -> Dict[str, Any]:
    """Lightweight liveness check confirming process responsiveness."""
    return {
        "status": "ok",
        "service": "multi-utility-ai",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def check_readiness(
    *,
    db_path: Path,
    vector_dir: Path,
    rate_limiter: Optional[RateLimiter] = None,
    mcp_manager: Optional[Any] = None,
) -> Tuple[Dict[str, Any], int]:
    """Verify dependencies (SQLite DB, Vector store dir, Redis if configured, MCP) without exposing secrets."""
    checks: Dict[str, Dict[str, Any]] = {}
    ready = True

    # 1. Database check
    try:
        t0 = time.perf_counter()
        with sqlite3.connect(str(db_path), timeout=2.0) as c:
            c.execute("SELECT 1").fetchone()
        checks["database"] = {
            "status": "ok",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        ready = False
        checks["database"] = {"status": "unavailable", "error": type(exc).__name__}

    # 2. Vector store directory check
    try:
        vdir = Path(vector_dir)
        vdir.mkdir(parents=True, exist_ok=True)
        checks["vector_store"] = {"status": "ok" if vdir.is_dir() else "unavailable"}
        if not vdir.is_dir():
            ready = False
    except Exception as exc:
        ready = False
        checks["vector_store"] = {"status": "unavailable", "error": type(exc).__name__}

    # 3. Redis (only affects readiness if REDIS_URL is explicitly configured; degrades gracefully)
    rl = rate_limiter or RATE_LIMITER
    rl_status = rl.backend_status()
    checks["rate_limiter"] = {
        "status": "ok" if rl_status["redis_healthy"] else "degraded",
        "mode": rl_status["mode"],
    }

    # 4. LLM API key presence (never leaks key)
    groq_ok = bool((os.getenv("GROQ_API_KEY") or "").strip())
    llm_breaker = CIRCUIT_BREAKERS.get("llm_groq").snapshot()
    checks["llm_provider"] = {
        "status": "degraded" if (not groq_ok or llm_breaker["state"] == "OPEN") else "ok",
        "configured": groq_ok,
        "circuit_state": llm_breaker["state"],
    }

    # 5. Optional MCP summary count only
    if mcp_manager is not None:
        try:
            servers = mcp_manager.list_servers()
            checks["mcp"] = {
                "status": "ok",
                "servers_total": len(servers),
                "servers_connected": sum(1 for s in servers if s.get("status") == "connected"),
            }
        except Exception as exc:
            checks["mcp"] = {"status": "degraded", "error": type(exc).__name__}

    payload = {
        "status": "ready" if ready else "not_ready",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checks": checks,
    }
    return payload, (200 if ready else 503)
