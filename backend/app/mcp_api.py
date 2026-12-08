"""REST API endpoints for MCP, Multi-Agent, Memory, HITL, Observability, Auth & Health (Feature 8 Hardened).

Run with: `uvicorn mcp_api:app --host 127.0.0.1 --port 8001`
"""

from __future__ import annotations


import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

import asyncio
import hashlib
import hmac
import json
import logging
import os
import queue
import threading
import uuid
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("multi_utility.api")

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from backend.app.chatbot_backend import (
    AVAILABLE_GROQ_MODELS,
    DB_PATH,
    DEFAULT_MODEL,
    VECTOR_STORE_DIR,
    _public_approval_payload,
    auth_manager,
    chatbot,
    eval_manager,
    get_langsmith_status,
    get_multi_agent_execution_history,
    get_multi_agent_task_result,
    get_multi_agent_task_status,
    get_pending_thread_interrupt,
    get_tool_source,
    hitl_manager,
    ingest_pdf,
    ingest_tabular_file,
    mcp_manager,
    memory_manager,
    observability_manager,
    process_hitl_decision,
    register_thread_for_user,
    retrieve_user_threads,
    start_multi_agent_task,
    thread_dataset_metadata,
    thread_document_metadata,
)
from backend.services.evaluation import EvaluationManager
from backend.services.hitl_manager import (
    ApprovalConflictError,
    HITLManager,
    VALID_APPROVAL_STATUSES,
    VALID_RISK_LEVELS,
    classify_action_risk,
    compute_action_hash,
)
from backend.mcp.mcp_manager import MCPConnectionManager, sanitize_log_text
from backend.services.memory_manager import (
    MEMORY_CATEGORIES,
    MemoryManager,
    contains_sensitive_credentials,
)
from backend.services.observability import ObservabilityManager
from backend.rag.rag_pipeline import DEFAULT_RAG_CONFIG, RAGConfig
from backend.services.reliability import (
    RATE_LIMITER,
    RateLimiter,
    RateLimitExceededError,
    backup_sqlite_database,
    check_liveness,
    check_readiness,
    get_rate_limit_settings,
)
from backend.services.security import (
    MAX_PDF_UPLOAD_BYTES,
    SecurityAuthManager,
    sanitize_model_output,
    scrub_secrets,
    validate_tool_arguments_security,
)


def _get_manager(request: Request) -> MCPConnectionManager:
    return getattr(request.app.state, "mcp_manager", mcp_manager)


def _get_memory_manager(request: Request) -> MemoryManager:
    return getattr(request.app.state, "memory_manager", memory_manager)


def _get_hitl_manager(request: Request) -> HITLManager:
    return getattr(request.app.state, "hitl_manager", hitl_manager)


def _get_obs_manager(request: Request) -> ObservabilityManager:
    return getattr(request.app.state, "obs_manager", observability_manager)


def _get_eval_manager(request: Request) -> EvaluationManager:
    return getattr(request.app.state, "eval_manager", eval_manager)


def _get_auth_manager(request: Request) -> SecurityAuthManager:
    return getattr(request.app.state, "auth_manager", auth_manager)


def _get_rate_limiter(request: Request) -> RateLimiter:
    return getattr(request.app.state, "rate_limiter", RATE_LIMITER)


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return str(request.client.host)
    return "unknown"


def _allowed_cors_origins() -> list[str]:
    raw = os.getenv(
        "ALLOWED_CORS_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501,http://localhost:5173,http://127.0.0.1:5173",
    ).strip()
    origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
    for env_key in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
        host = (os.getenv(env_key) or "").strip().removeprefix("https://").removeprefix("http://").strip("/")
        if host:
            origin = f"https://{host}"
            if origin not in origins:
                origins.append(origin)
    return origins or ["http://localhost:8501", "http://localhost:5173"]


async def _read_json(request: Request, *, max_bytes: Optional[int] = None) -> Tuple[Optional[Dict[str, Any]], Optional[JSONResponse]]:
    limit = max_bytes if max_bytes is not None else get_rate_limit_settings()["max_request_bytes"]
    raw = await request.body()
    if len(raw) > limit:
        return None, JSONResponse({"error": "Payload too large."}, status_code=413)
    if not raw.strip():
        return {}, None
    try:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            return None, JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)
        return data, None
    except Exception:
        return None, JSONResponse({"error": "Malformed JSON request body."}, status_code=400)


# -------------------
# Security Middleware (Headers, Body Size Limits, Rate Limiting, Timeouts)
# -------------------
class SecurityHardeningMiddleware(BaseHTTPMiddleware):
    """Applies security headers, size caps, rate limits, and request timeouts."""

    async def dispatch(self, request: Request, call_next: Any):
        path = request.url.path
        settings = get_rate_limit_settings()
        rl = _get_rate_limiter(request)

        # Reject oversized Content-Length before reading body
        max_len = (
            MAX_PDF_UPLOAD_BYTES + 262_144
            if path == "/api/files/upload"
            else settings["max_request_bytes"]
        )
        cl_raw = (request.headers.get("content-length") or "").strip()
        if cl_raw:
            try:
                if int(cl_raw) > max_len:
                    return self._attach_headers(JSONResponse({"error": "Request payload too large."}, status_code=413))
            except ValueError:
                return self._attach_headers(JSONResponse({"error": "Invalid Content-Length header."}, status_code=400))

        # Apply IP-level rate limit on public auth & general protected API traffic
        if path not in ("/health", "/health/live"):
            subject = _client_ip(request)
            scope = "auth" if path.startswith("/auth/") else "api_global"
            limit_val = 30 if scope == "auth" else settings["api_rpm"] * 2
            try:
                rl.enforce(scope=scope, subject=subject, limit=limit_val, window_seconds=60)
            except RateLimitExceededError as exc:
                resp = JSONResponse(
                    {"error": str(exc)},
                    status_code=429,
                    headers={"Retry-After": str(exc.retry_after_s)},
                )
                return self._attach_headers(resp)

        timeout_s = float(os.getenv("API_REQUEST_TIMEOUT_S", "60.0"))
        try:
            response = await asyncio.wait_for(call_next(request), timeout=timeout_s)
        except asyncio.TimeoutError:
            response = JSONResponse({"error": "Request timed out."}, status_code=504)
        except Exception as exc:
            response = JSONResponse({"error": scrub_secrets(type(exc).__name__)}, status_code=500)

        return self._attach_headers(response, path=path)

    @staticmethod
    def _attach_headers(response: Any, path: str = "") -> Any:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        content_type = str(response.headers.get("content-type") or "").lower()
        is_frontend_asset = (
            path.startswith("/assets/")
            or content_type.startswith("text/html")
            or content_type.startswith("text/css")
            or content_type.startswith("text/javascript")
            or content_type.startswith("application/javascript")
        )
        if is_frontend_asset:
            response.headers.setdefault(
                "Cache-Control",
                "public, max-age=31536000, immutable" if path.startswith("/assets/") else "no-cache",
            )
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com data:; img-src 'self' data: https:; connect-src 'self'; frame-ancestors 'none'",
            )
        else:
            response.headers.setdefault("Cache-Control", "no-store")
            response.headers.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
        response.headers.setdefault("X-XSS-Protection", "0")
        return response


# -------------------
# Authentication & RBAC Helpers (JWT + Cookie + Revocation + Strict Ownership)
# -------------------
def sign_user_token(user_id: str, secret: str) -> str:
    """Create a deterministic HMAC-SHA256 bearer token `<user_id>.<sig>` (for legacy service compat)."""
    uid = str(user_id).strip()
    sig = hmac.new(secret.encode("utf-8"), uid.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{uid}.{sig}"


def _verify_legacy_bearer_token(token: str) -> Optional[str]:
    """Verify static APP_AUTH_TOKENS JSON map or HMAC-SHA256 signed `<uid>.<sig>` bearer token."""
    raw_map = os.getenv("APP_AUTH_TOKENS", "").strip()
    if raw_map:
        try:
            mapping = json.loads(raw_map)
            if isinstance(mapping, dict) and token in mapping:
                uid = str(mapping[token]).strip()
                return uid or None
        except Exception:
            pass

    secret = (os.getenv("APP_AUTH_SECRET") or os.getenv("JWT_SECRET_KEY") or "").strip()
    if secret and "." in token and token.count(".") == 1:
        uid, provided_sig = token.rsplit(".", 1)
        uid = uid.strip()
        if uid and provided_sig:
            expected_sig = hmac.new(
                secret.encode("utf-8"), uid.encode("utf-8"), hashlib.sha256
            ).hexdigest()
            if hmac.compare_digest(expected_sig, provided_sig):
                return uid
    return None


def _parse_admin_user_ids() -> set[str]:
    raw = os.getenv("ADMIN_USER_IDS", "admin").strip()
    if not raw:
        return {"admin"}
    return {item.strip() for item in raw.split(",") if item.strip()}


def _resolve_server_role(user_id: str, auth_mgr: SecurityAuthManager) -> str:
    """Resolve user role strictly from server-side DB / env config (never trust client headers)."""
    user_rec = auth_mgr.get_user(user_id)
    if user_rec is not None:
        return "admin" if user_rec.get("role") == "admin" else "user"

    if user_id in _parse_admin_user_ids():
        return "admin"

    raw_roles = os.getenv("APP_AUTH_ROLES", "").strip()
    if raw_roles:
        try:
            roles_map = json.loads(raw_roles)
            if isinstance(roles_map, dict) and user_id in roles_map:
                assigned = roles_map[user_id]
                if isinstance(assigned, str) and assigned.strip().lower() == "admin":
                    return "admin"
                if isinstance(assigned, list) and any(str(r).strip().lower() == "admin" for r in assigned):
                    return "admin"
        except Exception:
            pass
    return "user"


def _authenticate_request(request: Request) -> Tuple[Optional[Dict[str, str]], Optional[JSONResponse]]:
    """Resolve authenticated `{user_id, role, jti}` or return 401/403 JSONResponse."""
    auth_mgr = _get_auth_manager(request)
    rl = _get_rate_limiter(request)
    ip = _client_ip(request)

    auth_header = (request.headers.get("authorization") or "").strip()
    cookie_token = (request.cookies.get("access_token") or "").strip()
    raw_token = ""

    if auth_header:
        if not auth_header.lower().startswith("bearer "):
            auth_mgr.record_audit(
                event_type="AUTH_FAILURE",
                outcome="FAILURE",
                ip_address=ip,
                details={"reason": "invalid_auth_scheme"},
            )
            return None, JSONResponse({"error": "Invalid Authorization scheme."}, status_code=401)
        raw_token = auth_header[7:].strip()
    elif cookie_token:
        raw_token = cookie_token

    if raw_token:
        try:
            claims = auth_mgr.verify_access_token(raw_token)
            uid = claims["user_id"]
            role = _resolve_server_role(uid, auth_mgr)
        except PermissionError as exc:
            legacy_uid = _verify_legacy_bearer_token(raw_token)
            if not legacy_uid:
                auth_mgr.record_audit(
                    event_type="AUTH_FAILURE",
                    outcome="FAILURE",
                    ip_address=ip,
                    details={"reason": str(exc)},
                )
                return None, JSONResponse({"error": str(exc)}, status_code=401)
            uid = legacy_uid
            role = _resolve_server_role(uid, auth_mgr)
            claims = {"user_id": uid, "role": role, "jti": ""}

        # Never allow mismatched X-User-Id impersonation alongside a token
        header_uid = (request.headers.get("x-user-id") or "").strip()
        if header_uid and header_uid != uid:
            auth_mgr.record_audit(
                event_type="AUTHZ_IMPERSONATION_ATTEMPT",
                outcome="DENIED",
                actor_user_id=uid,
                ip_address=ip,
                details={"claimed_user_id": header_uid},
            )
            return None, JSONResponse({"error": "Authenticated user mismatch."}, status_code=403)

        try:
            rl.enforce(
                scope="user_api",
                subject=uid,
                limit=get_rate_limit_settings()["api_rpm"],
                window_seconds=60,
            )
        except RateLimitExceededError as exc:
            return None, JSONResponse(
                {"error": str(exc)},
                status_code=429,
                headers={"Retry-After": str(exc.retry_after_s)},
            )
        return {"user_id": uid, "role": role, "jti": str(claims.get("jti") or "")}, None

    # Secure-by-default: STRICT_AUTH_REQUIRED defaults to "1".
    strict = os.getenv("STRICT_AUTH_REQUIRED", "1").strip().lower() not in ("0", "false", "no")
    if strict:
        auth_mgr.record_audit(
            event_type="AUTH_FAILURE",
            outcome="FAILURE",
            ip_address=ip,
            details={"reason": "missing_bearer_token", "path": request.url.path},
        )
        return None, JSONResponse({"error": "Authentication required (Bearer JWT or session cookie)."}, status_code=401)

    header_uid = (request.headers.get("x-user-id") or "").strip()
    if not header_uid:
        return None, JSONResponse({"error": "Authentication required."}, status_code=401)

    # Even in explicit dev mode (STRICT_AUTH_REQUIRED=0), NEVER trust X-User-Role from frontend
    role = _resolve_server_role(header_uid, auth_mgr)
    return {"user_id": header_uid, "role": role, "jti": ""}, None


def _authenticate_memory_request(request: Request) -> Tuple[Optional[str], Optional[JSONResponse]]:
    identity, err = _authenticate_request(request)
    if err is not None:
        return None, err
    assert identity is not None
    return identity["user_id"], None


def _authenticate_admin_request(request: Request) -> Tuple[Optional[str], Optional[JSONResponse]]:
    identity, err = _authenticate_request(request)
    if err is not None:
        return None, err
    assert identity is not None
    if identity["role"] != "admin":
        _get_auth_manager(request).record_audit(
            event_type="AUTHZ_ADMIN_DENIED",
            outcome="DENIED",
            actor_user_id=identity["user_id"],
            role=identity["role"],
            resource_type="endpoint",
            resource_id=request.url.path,
            ip_address=_client_ip(request),
        )
        return None, JSONResponse(
            {"error": "Forbidden: admin privileges required."},
            status_code=403,
        )
    return identity["user_id"], None


def _cookie_secure_flag() -> bool:
    env_mode = (os.getenv("ENVIRONMENT") or os.getenv("APP_ENV") or "development").strip().lower()
    return env_mode in ("prod", "production")


def _set_auth_cookies(resp: JSONResponse, pair: Dict[str, Any]) -> None:
    secure_flag = _cookie_secure_flag()
    resp.set_cookie(
        "access_token",
        pair["access_token"],
        max_age=int(pair["expires_in"]),
        httponly=True,
        samesite="lax",
        secure=secure_flag,
        path="/",
    )
    resp.set_cookie(
        "refresh_token",
        pair["refresh_token"],
        max_age=7 * 86400,
        httponly=True,
        samesite="lax",
        secure=secure_flag,
        path="/auth",
    )


# -------------------
# Health & Readiness Endpoints
# -------------------
async def health_endpoint(request: Request) -> JSONResponse:
    return JSONResponse(check_liveness())


async def health_live_endpoint(request: Request) -> JSONResponse:
    return JSONResponse(check_liveness())


async def health_ready_endpoint(request: Request) -> JSONResponse:
    payload, status_code = check_readiness(
        db_path=DB_PATH,
        vector_dir=VECTOR_STORE_DIR,
        rate_limiter=_get_rate_limiter(request),
        mcp_manager=_get_manager(request),
    )
    return JSONResponse(payload, status_code=status_code)


# -------------------
# Authentication Endpoints (/auth/*)
# -------------------
async def auth_register_endpoint(request: Request) -> JSONResponse:
    body, err = await _read_json(request)
    if err is not None:
        return err
    assert body is not None
    username = str(body.get("username") or "").strip()
    password = str(body.get("password") or "")
    auth_mgr = _get_auth_manager(request)
    try:
        # Never accept client-supplied role during public registration
        user = auth_mgr.register_user(username, password, role="user", allow_admin_creation=False)
        return JSONResponse({"user": user}, status_code=201)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def auth_login_endpoint(request: Request) -> JSONResponse:
    body, err = await _read_json(request)
    if err is not None:
        return err
    assert body is not None
    username = str(body.get("username") or "").strip()
    password = str(body.get("password") or "")
    if not username or not password:
        return JSONResponse({"error": "username and password are required."}, status_code=400)
    auth_mgr = _get_auth_manager(request)
    try:
        pair = auth_mgr.authenticate_user(username, password, ip_address=_client_ip(request))
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=401)
    resp = JSONResponse(pair, status_code=200)
    _set_auth_cookies(resp, pair)
    return resp


async def auth_refresh_endpoint(request: Request) -> JSONResponse:
    body, err = await _read_json(request)
    if err is not None:
        return err
    assert body is not None
    rt = str(body.get("refresh_token") or request.cookies.get("refresh_token") or "").strip()
    auth_mgr = _get_auth_manager(request)
    try:
        pair = auth_mgr.refresh_access_token(rt, ip_address=_client_ip(request))
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=401)
    resp = JSONResponse(pair, status_code=200)
    _set_auth_cookies(resp, pair)
    return resp


async def auth_logout_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    auth_header = (request.headers.get("authorization") or "").strip()
    access_tok = (
        auth_header[7:].strip()
        if auth_header.lower().startswith("bearer ")
        else (request.cookies.get("access_token") or "").strip()
    )
    refresh_tok = str((body or {}).get("refresh_token") or request.cookies.get("refresh_token") or "").strip() or None
    res = _get_auth_manager(request).revoke_session(
        access_token=access_tok or None,
        refresh_token=refresh_tok,
        reason="user_logout",
        ip_address=_client_ip(request),
    )
    resp = JSONResponse({"logged_out": True, **res}, status_code=200)
    resp.delete_cookie("access_token", path="/")
    resp.delete_cookie("refresh_token", path="/auth")
    return resp


async def auth_me_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    return JSONResponse({"user_id": identity["user_id"], "role": identity["role"]})


# -------------------
# Dynamic MCP Server Endpoints (Protected + RBAC + HITL-Verified Execution)
# -------------------
async def list_servers_endpoint(request: Request) -> JSONResponse:
    _, err = _authenticate_request(request)
    if err is not None:
        return err
    mgr = _get_manager(request)
    servers = mgr.list_servers()
    return JSONResponse({"servers": servers, "count": len(servers)})


async def register_server_endpoint(request: Request) -> JSONResponse:
    admin_uid, err = _authenticate_admin_request(request)
    if err is not None:
        return err
    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    assert body is not None

    mgr = _get_manager(request)
    server_id = str(body.get("server_id") or "").strip()
    config = body.get("config")
    if not isinstance(config, dict):
        config = {k: v for k, v in body.items() if k not in ("server_id", "connect_now", "overwrite")}
    connect_now = bool(body.get("connect_now", True))
    overwrite = bool(body.get("overwrite", False))

    try:
        record = mgr.register_server(
            server_id, config, connect_now=connect_now, overwrite=overwrite
        )
        _get_auth_manager(request).record_audit(
            event_type="ADMIN_MCP_REGISTER",
            outcome="SUCCESS",
            actor_user_id=admin_uid,
            role="admin",
            resource_type="mcp_server",
            resource_id=server_id,
        )
        return JSONResponse({"server": record}, status_code=201)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": sanitize_log_text(exc)}, status_code=500)


async def connect_server_endpoint(request: Request) -> JSONResponse:
    _, err = _authenticate_admin_request(request)
    if err is not None:
        return err
    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    mgr = _get_manager(request)
    server_id = request.path_params["server_id"]
    force_reconnect = bool((body or {}).get("force_reconnect", False))

    try:
        record = mgr.connect_server(server_id, force_reconnect=force_reconnect)
        status_code = 200 if record.get("status") == "connected" else 502
        return JSONResponse({"server": record}, status_code=status_code)
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def disconnect_server_endpoint(request: Request) -> JSONResponse:
    _, err = _authenticate_admin_request(request)
    if err is not None:
        return err
    mgr = _get_manager(request)
    server_id = request.path_params["server_id"]
    try:
        record = mgr.disconnect_server(server_id)
        return JSONResponse({"server": record})
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)


async def remove_server_endpoint(request: Request) -> JSONResponse:
    admin_uid, err = _authenticate_admin_request(request)
    if err is not None:
        return err
    mgr = _get_manager(request)
    server_id = request.path_params["server_id"]
    try:
        result = mgr.remove_server(server_id)
        _get_auth_manager(request).record_audit(
            event_type="ADMIN_MCP_REMOVE",
            outcome="SUCCESS",
            actor_user_id=admin_uid,
            role="admin",
            resource_type="mcp_server",
            resource_id=server_id,
        )
        return JSONResponse(result)
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)


async def discover_server_tools_endpoint(request: Request) -> JSONResponse:
    _, err = _authenticate_request(request)
    if err is not None:
        return err
    mgr = _get_manager(request)
    server_id = request.path_params["server_id"]
    try:
        tools = mgr.discover_server_tools(server_id)
        return JSONResponse({"server_id": server_id, "tools": tools, "count": len(tools)})
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)


async def refresh_tools_endpoint(request: Request) -> JSONResponse:
    _, err = _authenticate_admin_request(request)
    if err is not None:
        return err
    mgr = _get_manager(request)
    mgr.refresh_all_tools()
    tools = mgr.list_discovered_tools()
    return JSONResponse({"tools": tools, "count": len(tools), "errors": mgr.get_server_errors()})


async def list_tools_endpoint(request: Request) -> JSONResponse:
    _, err = _authenticate_request(request)
    if err is not None:
        return err
    mgr = _get_manager(request)
    tools = mgr.list_discovered_tools()
    return JSONResponse({"tools": tools, "count": len(tools)})


async def execute_tool_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    user_id = identity["user_id"]

    rl = _get_rate_limiter(request)
    try:
        rl.enforce(
            scope="mcp_exec",
            subject=user_id,
            limit=get_rate_limit_settings()["mcp_rpm"],
            window_seconds=60,
        )
    except RateLimitExceededError as exc:
        return JSONResponse(
            {"error": str(exc)},
            status_code=429,
            headers={"Retry-After": str(exc.retry_after_s)},
        )

    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    assert body is not None

    mgr = _get_manager(request)
    hitl_mgr = _get_hitl_manager(request)
    auth_mgr = _get_auth_manager(request)

    tool_name = str(body.get("tool_name") or "").strip()
    if not tool_name:
        return JSONResponse({"error": "'tool_name' is required."}, status_code=400)

    arguments = body.get("arguments") or {}
    if not isinstance(arguments, dict):
        return JSONResponse({"error": "'arguments' must be a JSON object."}, status_code=400)
    try:
        validate_tool_arguments_security(tool_name, arguments)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    timeout_s = body.get("timeout_s")
    approval_id = str(body.get("approval_id") or "").strip()

    # Check server-side HITL classification: NEVER accept raw `approved: true` without verified approval_id
    meta = mgr.get_tool_metadata(tool_name)
    srv_id = meta.server_id if meta else "unknown"
    assessment = classify_action_risk(
        tool_name,
        arguments,
        tool_description=(meta.description if meta else ""),
        mcp_permission=(meta.permission if meta else None),
        server_id=srv_id,
    )

    verified_approved = False
    if assessment["denied"]:
        auth_mgr.record_audit(
            event_type="MCP_TOOL_DENIED",
            outcome="DENIED",
            actor_user_id=user_id,
            resource_type="mcp_tool",
            resource_id=tool_name,
        )
        return JSONResponse({"status": "unauthorized", "error": assessment["why_required"]}, status_code=403)

    if assessment["requires_approval"]:
        if not approval_id:
            auth_mgr.record_audit(
                event_type="HITL_APPROVAL_BYPASS_ATTEMPT" if body.get("approved") else "HITL_APPROVAL_REQUIRED",
                outcome="DENIED",
                actor_user_id=user_id,
                resource_type="mcp_tool",
                resource_id=tool_name,
            )
            return JSONResponse(
                {"status": "approval_required", "error": assessment["why_required"], "risk_level": assessment["risk_level"]},
                status_code=403,
            )
        rec = hitl_mgr.get_approval(approval_id, user_id)
        if rec is None or rec.get("status") != "APPROVED" or rec.get("tool_name") != tool_name:
            return JSONResponse({"status": "approval_required", "error": "Invalid or unapproved approval_id."}, status_code=403)
        verified_approved = True

    res = mgr.execute_tool(
        tool_name,
        arguments,
        approved=verified_approved,
        timeout_s=float(timeout_s) if timeout_s is not None else None,
    )
    auth_mgr.record_audit(
        event_type="MCP_TOOL_EXECUTION",
        outcome=str(res.get("status") or "error").upper(),
        actor_user_id=user_id,
        resource_type="mcp_tool",
        resource_id=tool_name,
        details={"server_id": res.get("server_id")},
    )
    status_map = {
        "success": 200,
        "invalid_arguments": 400,
        "tool_not_found": 404,
        "server_disconnected": 503,
        "unauthorized": 403,
        "approval_required": 403,
        "timeout": 504,
        "error": 500,
    }
    return JSONResponse(res, status_code=status_map.get(res["status"], 500))


# -------------------
# Multi-Agent Task Endpoints (Authenticated + User Ownership Isolation)
# -------------------
async def start_agent_task_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    user_id = identity["user_id"]

    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    assert body is not None

    query = str(body.get("query") or "").strip()
    if not query:
        return JSONResponse({"error": "'query' is required."}, status_code=400)

    thread_id = str(body.get("thread_id") or f"api-task-{user_id}")
    model_name = body.get("model_name")
    run_async = bool(body.get("run_async", False))
    try:
        res = start_multi_agent_task(
            query,
            thread_id=thread_id,
            model_name=model_name,
            approved_mcp_tools=[],
            run_async=run_async,
            user_id=user_id,
        )
        return JSONResponse(res, status_code=202 if run_async else 200)
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except RateLimitExceededError as exc:
        return JSONResponse({"error": str(exc)}, status_code=429, headers={"Retry-After": str(exc.retry_after_s)})
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": sanitize_log_text(exc)}, status_code=500)


def _check_task_ownership(request: Request, task_status: Dict[str, Any], user_id: str) -> Optional[JSONResponse]:
    tid = str(task_status.get("thread_id") or "")
    if tid and not _get_auth_manager(request).can_access_thread(tid, user_id):
        return JSONResponse({"error": "Forbidden: task belongs to another user."}, status_code=403)
    return None


async def get_agent_task_status_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    task_id = request.path_params["task_id"]
    status = get_multi_agent_task_status(task_id)
    if status is None:
        return JSONResponse({"error": f"Unknown task_id '{task_id}'."}, status_code=404)
    own_err = _check_task_ownership(request, status, identity["user_id"])
    if own_err is not None:
        return own_err
    return JSONResponse(status)


async def get_agent_task_history_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    task_id = request.path_params["task_id"]
    status = get_multi_agent_task_status(task_id)
    if status is None:
        return JSONResponse({"error": f"Unknown task_id '{task_id}'."}, status_code=404)
    own_err = _check_task_ownership(request, status, identity["user_id"])
    if own_err is not None:
        return own_err
    history = get_multi_agent_execution_history(task_id) or []
    return JSONResponse({"task_id": task_id, "history": history, "count": len(history)})


async def get_agent_task_result_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    task_id = request.path_params["task_id"]
    status = get_multi_agent_task_status(task_id)
    if status is None:
        return JSONResponse({"error": f"Unknown task_id '{task_id}'."}, status_code=404)
    own_err = _check_task_ownership(request, status, identity["user_id"])
    if own_err is not None:
        return own_err
    result = get_multi_agent_task_result(task_id)
    if result is None:
        return JSONResponse({"error": f"Unknown task_id '{task_id}'."}, status_code=404)
    return JSONResponse(result)


# -------------------
# File Upload Endpoint (Authenticated + Size/MIME/Magic Validation + Ownership)
# -------------------
async def upload_file_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    user_id = identity["user_id"]

    try:
        form = await request.form()
    except Exception:
        return JSONResponse({"error": "Expected multipart/form-data upload."}, status_code=400)

    upload = form.get("file")
    thread_id = str(form.get("thread_id") or f"upload-{user_id}").strip()
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Multipart 'file' field is required."}, status_code=400)

    filename = str(getattr(upload, "filename", "") or "upload.bin")
    mime_type = str(getattr(upload, "content_type", "") or "") or None
    file_bytes = await upload.read()

    try:
        if filename.lower().endswith(".pdf"):
            meta = ingest_pdf(file_bytes, thread_id=thread_id, filename=filename, user_id=user_id, mime_type=mime_type)
        else:
            meta = ingest_tabular_file(file_bytes, thread_id=thread_id, filename=filename, user_id=user_id, mime_type=mime_type)
        return JSONResponse({"uploaded": meta, "thread_id": thread_id}, status_code=201)
    except RateLimitExceededError as exc:
        return JSONResponse({"error": str(exc)}, status_code=429, headers={"Retry-After": str(exc.retry_after_s)})
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": sanitize_log_text(exc)}, status_code=500)


# -------------------
# Long-Term Memory Endpoints (Feature 5 + Audit + Isolation)
# -------------------
async def list_memories_endpoint(request: Request) -> JSONResponse:
    user_id, auth_err = _authenticate_memory_request(request)
    if auth_err is not None:
        return auth_err
    assert user_id is not None

    memory_type = (request.query_params.get("memory_type") or "").strip() or None
    if memory_type is not None and memory_type not in MEMORY_CATEGORIES:
        return JSONResponse({"error": f"Invalid memory_type '{memory_type}'."}, status_code=400)
    search_query = (request.query_params.get("q") or request.query_params.get("search") or "").strip() or None

    mgr = _get_memory_manager(request)
    memories = mgr.list_memories(user_id=user_id, memory_type=memory_type, search_query=search_query)
    return JSONResponse({"user_id": user_id, "memories": memories, "count": len(memories)})


async def get_memory_endpoint(request: Request) -> JSONResponse:
    user_id, auth_err = _authenticate_memory_request(request)
    if auth_err is not None:
        return auth_err
    assert user_id is not None

    memory_id = str(request.path_params["memory_id"]).strip()
    mgr = _get_memory_manager(request)
    if mgr.memory_belongs_to_other_user(memory_id, user_id):
        _get_auth_manager(request).record_audit(
            event_type="MEMORY_CROSS_USER_DENIED",
            outcome="DENIED",
            actor_user_id=user_id,
            resource_type="memory",
            resource_id=memory_id,
        )
        return JSONResponse({"error": "Forbidden: memory belongs to another user."}, status_code=403)
    mem = mgr.get_memory(memory_id=memory_id, user_id=user_id)
    if mem is None:
        return JSONResponse({"error": f"Memory '{memory_id}' not found."}, status_code=404)
    return JSONResponse({"memory": mem})


async def create_memory_endpoint(request: Request) -> JSONResponse:
    user_id, auth_err = _authenticate_memory_request(request)
    if auth_err is not None:
        return auth_err
    assert user_id is not None

    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    assert body is not None

    content = str(body.get("content") or "").strip()
    if not content:
        return JSONResponse({"error": "'content' is required."}, status_code=400)
    if contains_sensitive_credentials(content):
        return JSONResponse(
            {"error": "Refused to store sensitive credentials or secrets in long-term memory."},
            status_code=400,
        )

    memory_type = str(body.get("memory_type") or "General Context").strip()
    if memory_type not in MEMORY_CATEGORIES:
        return JSONResponse({"error": f"Invalid memory_type '{memory_type}'."}, status_code=400)

    try:
        importance = float(body.get("importance_score", 0.7))
    except (TypeError, ValueError):
        return JSONResponse({"error": "'importance_score' must be a number between 0 and 1."}, status_code=400)

    mgr = _get_memory_manager(request)
    try:
        created = mgr.add_memory(user_id=user_id, content=content, memory_type=memory_type, importance_score=importance)
        _get_auth_manager(request).record_audit(
            event_type="MEMORY_CREATED",
            outcome="SUCCESS",
            actor_user_id=user_id,
            resource_type="memory",
            resource_id=str(created.get("memory_id") or ""),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse({"memory": created}, status_code=201)


async def update_memory_endpoint(request: Request) -> JSONResponse:
    user_id, auth_err = _authenticate_memory_request(request)
    if auth_err is not None:
        return auth_err
    assert user_id is not None

    memory_id = str(request.path_params["memory_id"]).strip()
    mgr = _get_memory_manager(request)
    if mgr.memory_belongs_to_other_user(memory_id, user_id):
        return JSONResponse({"error": "Forbidden: memory belongs to another user."}, status_code=403)
    if mgr.get_memory(memory_id, user_id) is None:
        return JSONResponse({"error": f"Memory '{memory_id}' not found."}, status_code=404)

    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    assert body is not None

    content: Optional[str] = None
    if "content" in body:
        content = str(body.get("content") or "").strip()
        if not content:
            return JSONResponse({"error": "'content' cannot be empty."}, status_code=400)
        if contains_sensitive_credentials(content):
            return JSONResponse(
                {"error": "Refused to store sensitive credentials or secrets in long-term memory."},
                status_code=400,
            )

    memory_type: Optional[str] = None
    if "memory_type" in body:
        memory_type = str(body.get("memory_type") or "").strip()
        if memory_type not in MEMORY_CATEGORIES:
            return JSONResponse({"error": f"Invalid memory_type '{memory_type}'."}, status_code=400)

    importance_score: Optional[float] = None
    if "importance_score" in body and body.get("importance_score") is not None:
        try:
            importance_score = float(body["importance_score"])
        except (TypeError, ValueError):
            return JSONResponse({"error": "'importance_score' must be a float."}, status_code=400)

    try:
        updated = mgr.update_memory(
            memory_id=memory_id,
            user_id=user_id,
            content=content,
            memory_type=memory_type,
            importance_score=importance_score,
        )
        _get_auth_manager(request).record_audit(
            event_type="MEMORY_UPDATED",
            outcome="SUCCESS",
            actor_user_id=user_id,
            resource_type="memory",
            resource_id=memory_id,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except PermissionError:
        return JSONResponse({"error": "Forbidden: memory belongs to another user."}, status_code=403)
    except KeyError:
        return JSONResponse({"error": f"Memory '{memory_id}' not found."}, status_code=404)
    return JSONResponse({"memory": updated})


async def delete_memory_endpoint(request: Request) -> JSONResponse:
    user_id, auth_err = _authenticate_memory_request(request)
    if auth_err is not None:
        return auth_err
    assert user_id is not None

    memory_id = str(request.path_params["memory_id"]).strip()
    mgr = _get_memory_manager(request)
    try:
        mgr.delete_memory(memory_id=memory_id, user_id=user_id)
        _get_auth_manager(request).record_audit(
            event_type="MEMORY_DELETED",
            outcome="SUCCESS",
            actor_user_id=user_id,
            resource_type="memory",
            resource_id=memory_id,
        )
    except PermissionError:
        return JSONResponse({"error": "Forbidden: memory belongs to another user."}, status_code=403)
    except KeyError:
        return JSONResponse({"error": f"Memory '{memory_id}' not found."}, status_code=404)
    return JSONResponse({"deleted": True, "memory_id": memory_id})


async def clear_memories_endpoint(request: Request) -> JSONResponse:
    user_id, auth_err = _authenticate_memory_request(request)
    if auth_err is not None:
        return auth_err
    assert user_id is not None

    mgr = _get_memory_manager(request)
    res = mgr.clear_user_memories(user_id=user_id)
    _get_auth_manager(request).record_audit(
        event_type="MEMORY_CLEARED",
        outcome="SUCCESS",
        actor_user_id=user_id,
        resource_type="memory",
        resource_id=user_id,
        details={"deleted_count": int(res.get("deleted_count", 0))},
    )
    return JSONResponse({"deleted_count": int(res.get("deleted_count", 0)), "user_id": user_id})


# -------------------
# Human-in-the-Loop (HITL) Approval Endpoints (Feature 6 + Audit)
# -------------------
async def list_approvals_endpoint(request: Request) -> JSONResponse:
    user_id, auth_err = _authenticate_memory_request(request)
    if auth_err is not None:
        return auth_err
    assert user_id is not None

    status = (request.query_params.get("status") or "").strip().upper() or None
    if status and status not in VALID_APPROVAL_STATUSES:
        return JSONResponse({"error": f"Invalid status '{status}'."}, status_code=400)

    risk_level = (request.query_params.get("risk_level") or "").strip().upper() or None
    if risk_level and risk_level not in VALID_RISK_LEVELS:
        return JSONResponse({"error": f"Invalid risk_level '{risk_level}'."}, status_code=400)

    search_query = (request.query_params.get("q") or request.query_params.get("search") or "").strip() or None
    thread_id = (request.query_params.get("thread_id") or "").strip() or None

    mgr = _get_hitl_manager(request)
    rows = mgr.list_approvals(
        user_id=user_id,
        status=status,
        risk_level=risk_level,
        search_query=search_query,
        thread_id=thread_id,
    )
    approvals = [_public_approval_payload(r) for r in rows]
    return JSONResponse({"user_id": user_id, "approvals": approvals, "count": len(approvals)})


async def get_approval_endpoint(request: Request) -> JSONResponse:
    user_id, auth_err = _authenticate_memory_request(request)
    if auth_err is not None:
        return auth_err
    assert user_id is not None

    approval_id = str(request.path_params["approval_id"]).strip()
    mgr = _get_hitl_manager(request)
    if mgr.approval_belongs_to_other_user(approval_id, user_id):
        return JSONResponse({"error": "Forbidden: approval belongs to another user."}, status_code=403)
    rec = mgr.get_approval(approval_id, user_id)
    if rec is None:
        return JSONResponse({"error": f"Approval '{approval_id}' not found."}, status_code=404)
    audit = mgr.get_audit_history(approval_id, user_id)
    return JSONResponse({"approval": _public_approval_payload(rec), "audit_history": audit})


async def _handle_approval_post_decision(request: Request, target_decision: str) -> JSONResponse:
    user_id, auth_err = _authenticate_memory_request(request)
    if auth_err is not None:
        return auth_err
    assert user_id is not None

    approval_id = str(request.path_params["approval_id"]).strip()
    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    body = body or {}
    reason = str(body.get("reason") or "").strip()
    auto_resume = bool(body.get("auto_resume", True))
    model_name = body.get("model_name")
    resume_token = str(body.get("resume_token") or "").strip()

    mgr = _get_hitl_manager(request)
    if mgr.approval_belongs_to_other_user(approval_id, user_id):
        return JSONResponse({"error": "Forbidden: approval belongs to another user."}, status_code=403)

    try:
        local_rec = mgr.get_approval(approval_id, user_id)
        logger.info(
            "hitl_post_decision action=%s approval_id=%s local_hit=%s has_resume_token=%s",
            target_decision,
            approval_id[:8],
            local_rec is not None,
            bool(resume_token),
        )
        if local_rec is None and resume_token:
            mgr.ensure_approval_from_resume_token(
                resume_token,
                expected_approval_id=approval_id,
                expected_user_id=user_id,
            )
        outcome = process_hitl_decision(
            approval_id,
            user_id,
            decision=target_decision,
            reason=reason,
            auto_resume=auto_resume,
            model_name=model_name,
            manager_override=mgr,
        )
        _get_auth_manager(request).record_audit(
            event_type=f"HITL_{target_decision}",
            outcome="SUCCESS",
            actor_user_id=user_id,
            resource_type="approval",
            resource_id=approval_id,
        )
        return JSONResponse(outcome, status_code=200)
    except PermissionError as exc:
        return JSONResponse({"error": str(exc) or "Forbidden: approval belongs to another user."}, status_code=403)
    except KeyError:
        logger.warning(
            "hitl_post_not_found approval_id=%s has_resume_token=%s",
            approval_id[:8],
            bool(resume_token),
        )
        return JSONResponse({"error": f"Approval '{approval_id}' not found."}, status_code=404)
    except ApprovalConflictError as exc:
        code = 410 if exc.status == "EXPIRED" else 409
        return JSONResponse({"error": str(exc), "status": exc.status}, status_code=code)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": sanitize_log_text(exc)}, status_code=500)


async def approve_request_endpoint(request: Request) -> JSONResponse:
    return await _handle_approval_post_decision(request, "APPROVED")


async def reject_request_endpoint(request: Request) -> JSONResponse:
    return await _handle_approval_post_decision(request, "REJECTED")


async def cancel_request_endpoint(request: Request) -> JSONResponse:
    return await _handle_approval_post_decision(request, "CANCELLED")


# -------------------
# Observability, Evaluation & Security Admin Endpoints (Features 7 & 8)
# -------------------
def _parse_int_query_param(request: Request, name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = (request.query_params.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


async def monitoring_overview_endpoint(request: Request) -> JSONResponse:
    _, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    obs_mgr = _get_obs_manager(request)
    mcp_mgr = _get_manager(request)
    date_from = (request.query_params.get("date_from") or "").strip() or None
    date_to = (request.query_params.get("date_to") or "").strip() or None
    data = obs_mgr.get_overview(mcp_manager=mcp_mgr, date_from=date_from, date_to=date_to)
    data["langsmith"] = get_langsmith_status()
    return JSONResponse(data)


async def monitoring_executions_endpoint(request: Request) -> JSONResponse:
    _, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    obs_mgr = _get_obs_manager(request)
    status = (request.query_params.get("status") or "").strip().upper() or None
    route = (request.query_params.get("route") or "").strip().upper() or None
    agent_name = (request.query_params.get("agent_name") or "").strip() or None
    tool_name = (request.query_params.get("tool_name") or "").strip() or None
    search_query = (request.query_params.get("q") or request.query_params.get("search") or "").strip() or None
    date_from = (request.query_params.get("date_from") or "").strip() or None
    date_to = (request.query_params.get("date_to") or "").strip() or None
    limit = _parse_int_query_param(request, "limit", 50, minimum=1, maximum=200)
    offset = _parse_int_query_param(request, "offset", 0, minimum=0, maximum=100000)
    payload = obs_mgr.list_executions(
        status=status,
        route=route,
        agent_name=agent_name,
        tool_name=tool_name,
        search_query=search_query,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        offset=offset,
    )
    return JSONResponse(payload)


async def monitoring_execution_detail_endpoint(request: Request) -> JSONResponse:
    _, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    obs_mgr = _get_obs_manager(request)
    execution_id = str(request.path_params["execution_id"]).strip()
    detail = obs_mgr.get_execution_detail(execution_id)
    if detail is None:
        return JSONResponse({"error": f"Execution '{execution_id}' not found."}, status_code=404)
    return JSONResponse(detail)


async def monitoring_agents_endpoint(request: Request) -> JSONResponse:
    _, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    obs_mgr = _get_obs_manager(request)
    date_from = (request.query_params.get("date_from") or "").strip() or None
    date_to = (request.query_params.get("date_to") or "").strip() or None
    return JSONResponse(obs_mgr.get_agent_metrics(date_from=date_from, date_to=date_to))


async def monitoring_tools_endpoint(request: Request) -> JSONResponse:
    _, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    obs_mgr = _get_obs_manager(request)
    date_from = (request.query_params.get("date_from") or "").strip() or None
    date_to = (request.query_params.get("date_to") or "").strip() or None
    return JSONResponse(obs_mgr.get_tool_metrics(date_from=date_from, date_to=date_to))


async def monitoring_llm_usage_endpoint(request: Request) -> JSONResponse:
    _, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    obs_mgr = _get_obs_manager(request)
    date_from = (request.query_params.get("date_from") or "").strip() or None
    date_to = (request.query_params.get("date_to") or "").strip() or None
    return JSONResponse(obs_mgr.get_llm_usage(date_from=date_from, date_to=date_to))


async def monitoring_alerts_endpoint(request: Request) -> JSONResponse:
    _, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    obs_mgr = _get_obs_manager(request)
    status = (request.query_params.get("status") or "").strip().upper() or None
    limit = _parse_int_query_param(request, "limit", 50, minimum=1, maximum=200)
    alerts = obs_mgr.list_alerts(status=status, limit=limit)
    return JSONResponse({"alerts": alerts, "count": len(alerts)})


async def monitoring_ack_alert_endpoint(request: Request) -> JSONResponse:
    admin_uid, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    obs_mgr = _get_obs_manager(request)
    alert_id = str(request.path_params["alert_id"]).strip()
    updated = obs_mgr.acknowledge_alert(alert_id)
    if updated is None:
        return JSONResponse({"error": f"Alert '{alert_id}' not found."}, status_code=404)
    _get_auth_manager(request).record_audit(
        event_type="ADMIN_ALERT_ACK",
        outcome="SUCCESS",
        actor_user_id=admin_uid,
        role="admin",
        resource_type="alert",
        resource_id=alert_id,
    )
    return JSONResponse({"alert": updated})


async def monitoring_rag_evaluations_endpoint(request: Request) -> JSONResponse:
    _, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    eval_mgr = _get_eval_manager(request)
    limit = _parse_int_query_param(request, "limit", 20, minimum=1, maximum=100)
    runs = eval_mgr.list_rag_evaluations(limit=limit)
    return JSONResponse({"runs": runs, "count": len(runs)})


async def monitoring_run_rag_evaluation_endpoint(request: Request) -> JSONResponse:
    admin_uid, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    eval_mgr = _get_eval_manager(request)
    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    body = body or {}
    config_name = str(body.get("config_name") or "default_hybrid_self_rag").strip() or "default_hybrid_self_rag"
    try:
        cfg = RAGConfig(
            vector_k=int(body.get("vector_k", DEFAULT_RAG_CONFIG.vector_k)),
            bm25_k=int(body.get("bm25_k", DEFAULT_RAG_CONFIG.bm25_k)),
            rerank_top_k=int(body.get("rerank_top_k", DEFAULT_RAG_CONFIG.rerank_top_k)),
            rrf_k=int(body.get("rrf_k", DEFAULT_RAG_CONFIG.rrf_k)),
            enable_reranker=bool(body.get("enable_reranker", DEFAULT_RAG_CONFIG.enable_reranker)),
        )
        run = eval_mgr.run_rag_evaluation(config=cfg, config_name=config_name)
        _get_auth_manager(request).record_audit(
            event_type="ADMIN_RUN_RAG_EVAL",
            outcome="SUCCESS",
            actor_user_id=admin_uid,
            role="admin",
            resource_type="rag_eval",
            resource_id=str(run.get("eval_id") or ""),
        )
        return JSONResponse({"evaluation": run}, status_code=201)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": sanitize_log_text(exc)}, status_code=500)


async def monitoring_agent_evaluations_endpoint(request: Request) -> JSONResponse:
    _, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    eval_mgr = _get_eval_manager(request)
    limit = _parse_int_query_param(request, "limit", 20, minimum=1, maximum=100)
    runs = eval_mgr.list_agent_evaluations(limit=limit)
    return JSONResponse({"runs": runs, "count": len(runs)})


async def monitoring_run_agent_evaluation_endpoint(request: Request) -> JSONResponse:
    admin_uid, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    eval_mgr = _get_eval_manager(request)
    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    body = body or {}
    dataset_name = str(body.get("dataset_name") or "default_multi_agent_suite").strip() or "default_multi_agent_suite"
    try:
        run = eval_mgr.run_agent_evaluation(dataset_name=dataset_name)
        _get_auth_manager(request).record_audit(
            event_type="ADMIN_RUN_AGENT_EVAL",
            outcome="SUCCESS",
            actor_user_id=admin_uid,
            role="admin",
            resource_type="agent_eval",
            resource_id=str(run.get("eval_id") or ""),
        )
        return JSONResponse({"evaluation": run}, status_code=201)
    except Exception as exc:
        return JSONResponse({"error": sanitize_log_text(exc)}, status_code=500)


async def security_audit_logs_endpoint(request: Request) -> JSONResponse:
    _, auth_err = _authenticate_admin_request(request)
    if auth_err is not None:
        return auth_err
    limit = _parse_int_query_param(request, "limit", 50, minimum=1, maximum=200)
    event_type = (request.query_params.get("event_type") or "").strip() or None
    actor = (request.query_params.get("actor_user_id") or "").strip() or None
    logs = _get_auth_manager(request).list_audit_logs(
        event_type=event_type,
        actor_user_id=actor,
        limit=limit,
    )
    return JSONResponse({"audits": logs, "count": len(logs)})


# -------------------
# Chat, Streaming (SSE), Thread History & Model Endpoints (React Frontend Integration)
# -------------------
def _format_sse_event(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _extract_thread_preview(thread_id: str) -> str:
    try:
        state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
        for msg in getattr(state, "values", {}).get("messages", []):
            if isinstance(msg, HumanMessage):
                txt = str(msg.content or "").strip()
                if txt:
                    return txt[:64] + ("…" if len(txt) > 64 else "")
    except Exception:
        pass
    return "New Conversation"


async def list_models_endpoint(request: Request) -> JSONResponse:
    _, err = _authenticate_request(request)
    if err is not None:
        return err
    return JSONResponse(
        {
            "provider": "Groq",
            "default_model": DEFAULT_MODEL,
            "models": list(AVAILABLE_GROQ_MODELS),
        }
    )


async def list_threads_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    uid = identity["user_id"]
    thread_ids = retrieve_user_threads(uid)
    items = []
    for tid in reversed(thread_ids):
        doc_meta = thread_document_metadata(tid)
        ds_meta = thread_dataset_metadata(tid)
        pending = get_pending_thread_interrupt(tid, uid)
        items.append(
            {
                "thread_id": tid,
                "title": _extract_thread_preview(tid),
                "has_pdf": bool(doc_meta),
                "doc_filename": doc_meta.get("filename") if doc_meta else None,
                "has_dataset": bool(ds_meta),
                "dataset_filename": ds_meta.get("filename") if ds_meta else None,
                "has_pending_approval": pending is not None,
            }
        )
    return JSONResponse({"threads": items, "count": len(items)})


async def create_thread_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    uid = identity["user_id"]
    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    tid = str((body or {}).get("thread_id") or uuid.uuid4()).strip()
    try:
        register_thread_for_user(tid, uid)
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    return JSONResponse({"thread_id": tid, "user_id": uid}, status_code=201)


async def get_thread_messages_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    uid = identity["user_id"]
    tid = str(request.path_params["thread_id"]).strip()
    auth_mgr = _get_auth_manager(request)
    if not auth_mgr.can_access_thread(tid, uid):
        return JSONResponse({"error": "Forbidden: thread belongs to another user."}, status_code=403)

    history = []
    pending_tools = []
    try:
        state = chatbot.get_state(config={"configurable": {"thread_id": tid}})
        raw_messages = getattr(state, "values", {}).get("messages", [])
        for msg in raw_messages:
            if isinstance(msg, HumanMessage):
                pending_tools = []
                history.append({"role": "user", "content": str(msg.content)})
            elif isinstance(msg, ToolMessage):
                t_name = getattr(msg, "name", "tool") or "tool"
                src = get_tool_source(t_name)
                pending_tools.append({"name": t_name, "label": src.get("label", "Tool")})
            elif isinstance(msg, AIMessage):
                content = msg.content if isinstance(msg.content, str) else str(msg.content or "")
                if not content.strip():
                    continue
                history.append(
                    {
                        "role": "assistant",
                        "content": sanitize_model_output(content),
                        "tools": list(pending_tools),
                    }
                )
                pending_tools = []
    except Exception:
        history = []

    return JSONResponse(
        {
            "thread_id": tid,
            "messages": history,
            "document": thread_document_metadata(tid) or None,
            "dataset": thread_dataset_metadata(tid) or None,
            "pending_approval": get_pending_thread_interrupt(tid, uid),
        }
    )


def _prepare_chat_invocation(request: Request, body: Dict[str, Any], identity: Dict[str, str]):
    uid = identity["user_id"]
    rl = _get_rate_limiter(request)
    rl.enforce(
        scope="llm",
        subject=uid,
        limit=get_rate_limit_settings()["llm_rpm"],
        window_seconds=60,
    )
    message = str(body.get("message") or body.get("query") or "").strip()
    if not message:
        raise ValueError("'message' is required.")
    tid = str(body.get("thread_id") or uuid.uuid4()).strip()
    register_thread_for_user(tid, uid)
    model_name = str(body.get("model_name") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    memory_enabled = bool(body.get("memory_enabled", True))
    cfg = {
        "configurable": {
            "thread_id": tid,
            "model_name": model_name,
            "user_id": uid,
            "memory_enabled": memory_enabled,
        },
        "metadata": {"thread_id": tid, "user_id": uid},
        "run_name": "api_chat_turn",
    }
    return uid, tid, message, cfg


async def chat_sync_endpoint(request: Request) -> JSONResponse:
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    assert body is not None

    try:
        uid, tid, message, cfg = _prepare_chat_invocation(request, body, identity)
    except RateLimitExceededError as exc:
        return JSONResponse({"error": str(exc)}, status_code=429, headers={"Retry-After": str(exc.retry_after_s)})
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    try:
        out = await asyncio.to_thread(
            chatbot.invoke,
            {"messages": [HumanMessage(content=message)]},
            config=cfg,
        )
        pending = get_pending_thread_interrupt(tid, uid)
        interrupted = bool(out.get("__interrupt__")) or pending is not None
        msgs = out.get("messages") or []
        raw_ans = getattr(msgs[-1], "content", "") if msgs else ""
        answer = sanitize_model_output(raw_ans) if raw_ans else (
            "⏸️ Approval Required: Execution is paused pending your decision."
            if interrupted
            else ""
        )
        return JSONResponse(
            {
                "thread_id": tid,
                "route": out.get("route"),
                "answer": answer,
                "execution_status": out.get("execution_status"),
                "rag_citations": out.get("rag_citations") or [],
                "rag_steps": out.get("rag_steps") or [],
                "rag_meta": out.get("rag_meta") or {},
                "mcp_meta": out.get("mcp_meta") or {},
                "agent_activity": out.get("agent_activity") or {},
                "memory_meta": out.get("memory_meta") or {},
                "approval_required": interrupted,
                "pending_approval": pending,
            }
        )
    except Exception as exc:
        return JSONResponse({"error": sanitize_log_text(exc)}, status_code=500)


async def chat_stream_endpoint(request: Request):
    identity, err = _authenticate_request(request)
    if err is not None:
        return err
    assert identity is not None
    body, json_err = await _read_json(request)
    if json_err is not None:
        return json_err
    assert body is not None

    try:
        uid, tid, message, cfg = _prepare_chat_invocation(request, body, identity)
    except RateLimitExceededError as exc:
        return JSONResponse({"error": str(exc)}, status_code=429, headers={"Retry-After": str(exc.retry_after_s)})
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    q: "queue.Queue[Optional[str]]" = queue.Queue()

    def _worker() -> None:
        streamed_nodes: set[str] = set()
        answer_chunks: list[str] = []
        final_route: Optional[str] = None
        interrupted = False
        pending_payload: Optional[Dict[str, Any]] = None

        try:
            for mode, payload in chatbot.stream(
                {"messages": [HumanMessage(content=message)]},
                config=cfg,
                stream_mode=["messages", "updates"],
            ):
                if mode == "updates" and isinstance(payload, dict):
                    if "__interrupt__" in payload:
                        interrupted = True
                        pending_payload = get_pending_thread_interrupt(tid, uid)
                        q.put(_format_sse_event("interrupt", {"pending_approval": pending_payload}))
                        pause_txt = "⏸️ **Approval Required:** Execution is paused pending your decision."
                        answer_chunks.append(pause_txt)
                        q.put(_format_sse_event("token", {"text": pause_txt}))
                        continue
                    if "memory_retrieval_node" in payload:
                        q.put(_format_sse_event("memory", {"memory_meta": payload["memory_retrieval_node"].get("memory_meta", {})}))
                    if "memory_extraction_node" in payload:
                        q.put(_format_sse_event("memory", {"memory_meta": payload["memory_extraction_node"].get("memory_meta", {})}))
                    if "router_node" in payload:
                        final_route = payload["router_node"].get("route")
                        q.put(_format_sse_event("route", {"route": final_route}))
                    if "document_rag_node" in payload:
                        rag_out = payload["document_rag_node"] or {}
                        q.put(
                            _format_sse_event(
                                "rag",
                                {
                                    "steps": rag_out.get("rag_steps", []),
                                    "citations": rag_out.get("rag_citations", []),
                                    "meta": rag_out.get("rag_meta", {}),
                                },
                            )
                        )
                        msgs = rag_out.get("messages") or []
                        if msgs and isinstance(getattr(msgs[-1], "content", ""), str) and msgs[-1].content:
                            txt = sanitize_model_output(msgs[-1].content)
                            answer_chunks.append(txt)
                            q.put(_format_sse_event("token", {"text": txt}))
                    if "mcp_tool_node" in payload:
                        mcp_out = payload["mcp_tool_node"] or {}
                        q.put(_format_sse_event("mcp", {"meta": mcp_out.get("mcp_meta", {})}))
                        msgs = mcp_out.get("messages") or []
                        if msgs and isinstance(getattr(msgs[-1], "content", ""), str) and msgs[-1].content:
                            txt = sanitize_model_output(msgs[-1].content)
                            answer_chunks.append(txt)
                            q.put(_format_sse_event("token", {"text": txt}))
                    if "multi_step_node" in payload:
                        ma_out = payload["multi_step_node"] or {}
                        q.put(_format_sse_event("agent", {"activity": ma_out.get("agent_activity", {})}))
                        msgs = ma_out.get("messages") or []
                        if msgs and isinstance(getattr(msgs[-1], "content", ""), str) and msgs[-1].content:
                            txt = sanitize_model_output(msgs[-1].content)
                            answer_chunks.append(txt)
                            q.put(_format_sse_event("token", {"text": txt}))
                    continue

                if mode == "messages":
                    message_chunk, meta = payload
                    node_name = meta.get("langgraph_node") if isinstance(meta, dict) else ""
                    if node_name in (
                        "memory_retrieval_node",
                        "memory_extraction_node",
                        "router_node",
                        "document_rag_node",
                        "mcp_tool_node",
                        "multi_step_node",
                    ):
                        continue
                    if isinstance(message_chunk, ToolMessage):
                        t_name = getattr(message_chunk, "name", "tool") or "tool"
                        src = get_tool_source(t_name)
                        q.put(_format_sse_event("tool", {"name": t_name, "label": src.get("label", "Tool")}))
                    elif isinstance(message_chunk, AIMessageChunk):
                        chunk_text = message_chunk.content
                        if isinstance(chunk_text, str) and chunk_text:
                            if node_name:
                                streamed_nodes.add(node_name)
                            safe_chunk = sanitize_model_output(chunk_text, strip_whitespace=False)
                            answer_chunks.append(safe_chunk)
                            q.put(_format_sse_event("token", {"text": safe_chunk}))
                    elif isinstance(message_chunk, AIMessage):
                        if node_name and node_name in streamed_nodes:
                            continue
                        chunk_text = message_chunk.content
                        if isinstance(chunk_text, str) and chunk_text:
                            safe_full = sanitize_model_output(chunk_text)
                            answer_chunks.append(safe_full)
                            q.put(_format_sse_event("token", {"text": safe_full}))

            if interrupted and pending_payload is None:
                pending_payload = get_pending_thread_interrupt(tid, uid)

            q.put(
                _format_sse_event(
                    "done",
                    {
                        "thread_id": tid,
                        "route": final_route,
                        "answer": sanitize_model_output("".join(answer_chunks)),
                        "approval_required": interrupted or (pending_payload is not None),
                        "pending_approval": pending_payload,
                    },
                )
            )
        except Exception as exc:
            q.put(_format_sse_event("error", {"error": sanitize_log_text(exc)}))
        finally:
            q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _event_generator():
        while True:
            item = await asyncio.to_thread(q.get)
            if item is None:
                break
            yield item

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def spa_index_endpoint(request: Request) -> Any:
    """Serve built React SPA index.html at root when deployed alongside Python API."""
    for base in (_REPO_ROOT / "frontend" / "dist", _REPO_ROOT / "public"):
        index_file = base / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
    return JSONResponse({"error": "Not Found"}, status_code=404)


async def spa_404_handler(request: Request, exc: Exception) -> Any:
    """Serve React SPA assets/index.html for non-API 404 GET requests while preserving 405s."""
    req_path = request.url.path.lstrip("/")
    api_prefixes = ("api/", "auth/", "mcp/", "agents/", "health")
    if (
        request.method not in ("GET", "HEAD")
        or req_path == "api"
        or req_path in ("auth", "mcp", "agents")
        or req_path.startswith(api_prefixes)
    ):
        return JSONResponse({"error": "Not Found"}, status_code=404)

    for base in (_REPO_ROOT / "frontend" / "dist", _REPO_ROOT / "public"):
        if not base.is_dir():
            continue
        base_resolved = base.resolve()
        if req_path:
            candidate = (base / req_path).resolve()
            if str(candidate).startswith(str(base_resolved)) and candidate.is_file():
                return FileResponse(str(candidate))
        index_file = base / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
    return JSONResponse({"error": "Not Found"}, status_code=404)


def create_mcp_app(
    manager: MCPConnectionManager = mcp_manager,
    mem_manager: MemoryManager = memory_manager,
    hitl_mgr: HITLManager = hitl_manager,
    obs_manager: ObservabilityManager = observability_manager,
    eval_mgr: EvaluationManager = eval_manager,
    auth_mgr: SecurityAuthManager = auth_manager,
    rate_limiter: RateLimiter = RATE_LIMITER,
) -> Starlette:
    """Create a hardened Starlette ASGI app wired to Auth, MCP, Multi-Agent, Memory, HITL, Monitoring & Health."""
    routes = [
        Route("/health", health_endpoint, methods=["GET"]),
        Route("/health/live", health_live_endpoint, methods=["GET"]),
        Route("/health/ready", health_ready_endpoint, methods=["GET"]),
        Route("/auth/register", auth_register_endpoint, methods=["POST"]),
        Route("/auth/login", auth_login_endpoint, methods=["POST"]),
        Route("/auth/refresh", auth_refresh_endpoint, methods=["POST"]),
        Route("/auth/logout", auth_logout_endpoint, methods=["POST"]),
        Route("/auth/me", auth_me_endpoint, methods=["GET"]),
        Route("/mcp/servers", list_servers_endpoint, methods=["GET"]),
        Route("/mcp/servers", register_server_endpoint, methods=["POST"]),
        Route("/mcp/servers/{server_id}/connect", connect_server_endpoint, methods=["POST"]),
        Route("/mcp/servers/{server_id}/disconnect", disconnect_server_endpoint, methods=["POST"]),
        Route("/mcp/servers/{server_id}", remove_server_endpoint, methods=["DELETE"]),
        Route("/mcp/servers/{server_id}/tools", discover_server_tools_endpoint, methods=["GET"]),
        Route("/mcp/tools/refresh", refresh_tools_endpoint, methods=["POST"]),
        Route("/mcp/tools", list_tools_endpoint, methods=["GET"]),
        Route("/mcp/tools/execute", execute_tool_endpoint, methods=["POST"]),
        Route("/agents/tasks", start_agent_task_endpoint, methods=["POST"]),
        Route("/agents/tasks/{task_id}", get_agent_task_status_endpoint, methods=["GET"]),
        Route("/agents/tasks/{task_id}/history", get_agent_task_history_endpoint, methods=["GET"]),
        Route("/agents/tasks/{task_id}/result", get_agent_task_result_endpoint, methods=["GET"]),
        Route("/api/files/upload", upload_file_endpoint, methods=["POST"]),
        Route("/api/memory", list_memories_endpoint, methods=["GET"]),
        Route("/api/memory", create_memory_endpoint, methods=["POST"]),
        Route("/api/memory", clear_memories_endpoint, methods=["DELETE"]),
        Route("/api/memory/{memory_id}", get_memory_endpoint, methods=["GET"]),
        Route("/api/memory/{memory_id}", update_memory_endpoint, methods=["PATCH"]),
        Route("/api/memory/{memory_id}", delete_memory_endpoint, methods=["DELETE"]),
        Route("/api/approvals", list_approvals_endpoint, methods=["GET"]),
        Route("/api/approvals/{approval_id}", get_approval_endpoint, methods=["GET"]),
        Route("/api/approvals/{approval_id}/approve", approve_request_endpoint, methods=["POST"]),
        Route("/api/approvals/{approval_id}/reject", reject_request_endpoint, methods=["POST"]),
        Route("/api/approvals/{approval_id}/cancel", cancel_request_endpoint, methods=["POST"]),
        Route("/api/monitoring/overview", monitoring_overview_endpoint, methods=["GET"]),
        Route("/api/monitoring/executions", monitoring_executions_endpoint, methods=["GET"]),
        Route("/api/monitoring/executions/{execution_id}", monitoring_execution_detail_endpoint, methods=["GET"]),
        Route("/api/monitoring/agents", monitoring_agents_endpoint, methods=["GET"]),
        Route("/api/monitoring/tools", monitoring_tools_endpoint, methods=["GET"]),
        Route("/api/monitoring/llm-usage", monitoring_llm_usage_endpoint, methods=["GET"]),
        Route("/api/monitoring/alerts", monitoring_alerts_endpoint, methods=["GET"]),
        Route("/api/monitoring/alerts/{alert_id}/ack", monitoring_ack_alert_endpoint, methods=["POST"]),
        Route("/api/monitoring/rag-evaluations", monitoring_rag_evaluations_endpoint, methods=["GET"]),
        Route("/api/monitoring/rag-evaluations/run", monitoring_run_rag_evaluation_endpoint, methods=["POST"]),
        Route("/api/monitoring/agent-evaluations", monitoring_agent_evaluations_endpoint, methods=["GET"]),
        Route("/api/monitoring/agent-evaluations/run", monitoring_run_agent_evaluation_endpoint, methods=["POST"]),
        Route("/api/security/audits", security_audit_logs_endpoint, methods=["GET"]),
        Route("/api/models", list_models_endpoint, methods=["GET"]),
        Route("/api/threads", list_threads_endpoint, methods=["GET"]),
        Route("/api/threads", create_thread_endpoint, methods=["POST"]),
        Route("/api/threads/{thread_id}/messages", get_thread_messages_endpoint, methods=["GET"]),
        Route("/api/chat", chat_sync_endpoint, methods=["POST"]),
        Route("/api/chat/stream", chat_stream_endpoint, methods=["POST"]),
        Route("/", spa_index_endpoint, methods=["GET"]),
    ]
    application = Starlette(routes=routes, exception_handlers={404: spa_404_handler})
    application.add_middleware(SecurityHardeningMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_cors_origins(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-User-Id"],
    )
    application.state.mcp_manager = manager
    application.state.memory_manager = mem_manager
    application.state.hitl_manager = hitl_mgr
    application.state.obs_manager = obs_manager
    application.state.eval_manager = eval_mgr
    application.state.auth_manager = auth_mgr
    application.state.rate_limiter = rate_limiter
    return application


app = create_mcp_app()
