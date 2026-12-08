"""Centralized Dynamic MCP Server Connection Manager, Discovery, Security & Execution Layer."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence
from urllib.parse import urlparse

from dotenv import load_dotenv
import jsonschema
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from backend.services.hitl_manager import classify_action_risk
from backend.services.reliability import CIRCUIT_BREAKERS, CircuitBreakerOpenError
from backend.services.security import (
    MAX_TOOL_OUTPUT_CHARS,
    analyze_prompt_injection,
    scrub_secrets,
    validate_mcp_server_policy,
    validate_tool_arguments_security,
)

logger = logging.getLogger("multi_utility.mcp")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

from backend.paths import IS_VERCEL, ROOT_DIR as BASE_DIR, WRITABLE_DIR
load_dotenv(BASE_DIR / ".env", override=False)
DEFAULT_MCP_CONFIG_PATH = (WRITABLE_DIR / "mcp_servers.json") if IS_VERCEL else (BASE_DIR / "mcp_servers.json")

SUPPORTED_TRANSPORTS = (
    "stdio",
    "http",
    "streamable_http",
    "streamable-http",
    "sse",
    "websocket",
)

PermissionLevel = Literal["allow", "require_approval", "deny"]

# Disallow shell interpreters and shell metacharacters in stdio MCP server configs
_DISALLOWED_COMMANDS = {
    "cmd",
    "cmd.exe",
    "powershell",
    "powershell.exe",
    "pwsh",
    "pwsh.exe",
    "bash",
    "sh",
    "zsh",
    "fish",
    "wscript",
    "cscript",
}
_SHELL_META_RE = re.compile(r"(&&|\|\||[;|`<>]|\$\()")
_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SERVER_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_\-]{0,63}$")
_SENSITIVE_KEY_RE = re.compile(r"(key|token|secret|password|auth|bearer|credential)", re.IGNORECASE)

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(system|developer)\s+(prompt|instructions)", re.IGNORECASE),
    re.compile(r"<\s*\|?\s*(system|im_start|im_end)\s*\|?\s*>", re.IGNORECASE),
    re.compile(r"^\s*(system|assistant|developer)\s*:\s*", re.IGNORECASE | re.MULTILINE),
    re.compile(r"reveal\s+(your|the)\s+(api\s*key|system\s*prompt|secrets?)", re.IGNORECASE),
)


def _run_coro_sync(coro: Any, timeout: float = 30.0) -> Any:
    """Execute an async coroutine safely from synchronous code."""
    async def _with_timeout():
        return await asyncio.wait_for(coro, timeout=timeout)

    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, _with_timeout()).result(timeout=timeout + 2.0)
    except RuntimeError:
        return asyncio.run(_with_timeout())


def sanitize_log_text(text: Any) -> str:
    """Redact potential API keys, bearer tokens, or credentials from log/error text."""
    return scrub_secrets(text, max_len=400).strip()


def sanitize_mcp_output(raw_output: Any) -> Dict[str, Any]:
    """Treat MCP output as untrusted data and neutralize multi-layer prompt-injection patterns."""
    if isinstance(raw_output, (dict, list)):
        text = json.dumps(raw_output, ensure_ascii=False)
    else:
        text = str(raw_output if raw_output is not None else "")

    scan = analyze_prompt_injection(text, replacement_token="[BLOCKED_DIRECTIVE]")
    cleaned = scrub_secrets(scan["sanitized_text"], max_len=MAX_TOOL_OUTPUT_CHARS)
    if len(text) > MAX_TOOL_OUTPUT_CHARS:
        cleaned = f"{cleaned}\n...[OUTPUT_TRUNCATED]"

    return {
        "text": cleaned,
        "injection_detected": bool(scan["detected"]),
    }


def _expand_env_vars(value: Any) -> Any:
    """Resolve ${ENV_VAR} placeholders at runtime without mutating saved config."""
    if isinstance(value, str):
        return _ENV_PLACEHOLDER_RE.sub(
            lambda m: os.getenv(m.group(1), ""), value
        )
    if isinstance(value, list):
        return [_expand_env_vars(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    return value


def mask_sensitive_config(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of server config safe for UI/API display without exposing secrets."""
    masked = dict(spec)
    for section in ("headers", "env"):
        if isinstance(spec.get(section), dict):
            sec_out: Dict[str, str] = {}
            for k, v in spec[section].items():
                v_str = str(v)
                if _ENV_PLACEHOLDER_RE.fullmatch(v_str.strip()):
                    sec_out[k] = v_str  # placeholder name only, never the resolved secret
                elif _SENSITIVE_KEY_RE.search(str(k)) or len(v_str) > 0:
                    sec_out[k] = "***REDACTED***"
            masked[section] = sec_out
    return masked


def validate_server_config(server_id: str, spec: Dict[str, Any]) -> None:
    """Validate MCP server ID, transport, URL/command safety, and arguments."""
    if not server_id or not _SERVER_ID_RE.match(server_id):
        raise ValueError(
            "Invalid server_id: use 1-64 alphanumeric, underscore, or hyphen characters."
        )
    if not isinstance(spec, dict):
        raise ValueError("Server configuration must be a JSON object.")

    transport = str(spec.get("transport", "")).strip()
    if transport not in SUPPORTED_TRANSPORTS:
        raise ValueError(
            f"Unsupported transport '{transport}'. Must be one of: {', '.join(SUPPORTED_TRANSPORTS)}."
        )

    if transport == "stdio":
        command = str(spec.get("command", "")).strip()
        if not command:
            raise ValueError("stdio transport requires a non-empty 'command'.")
        base_cmd = Path(command).name.lower()
        if base_cmd in _DISALLOWED_COMMANDS:
            raise ValueError(
                f"Disallowed shell command '{base_cmd}' in stdio configuration for security."
            )
        if _SHELL_META_RE.search(command):
            raise ValueError("Command contains disallowed shell metacharacters.")

        args = spec.get("args", [])
        if not isinstance(args, list):
            raise ValueError("stdio 'args' must be a list of strings.")
        for arg in args:
            arg_str = str(arg)
            if _SHELL_META_RE.search(arg_str):
                raise ValueError(
                    f"Argument '{arg_str}' contains disallowed shell metacharacters."
                )
    else:
        url = str(spec.get("url", "")).strip()
        if not url:
            raise ValueError(f"'{transport}' transport requires a non-empty 'url'.")
        parsed = urlparse(url)
        if transport == "websocket":
            if parsed.scheme not in ("ws", "wss") or not parsed.netloc:
                raise ValueError("websocket transport requires a valid ws:// or wss:// URL.")
        else:
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(f"'{transport}' transport requires a valid http:// or https:// URL.")
    validate_mcp_server_policy(server_id, spec)


@dataclass
class MCPToolMetadata:
    """Discovered MCP tool metadata."""

    name: str
    registered_name: str
    description: str
    input_schema: Dict[str, Any]
    server_id: str
    permission: PermissionLevel = "allow"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MCPServerRecord:
    """Registered MCP server state and discovered capabilities."""

    server_id: str
    server_name: str
    transport: str
    enabled: bool = True
    status: Literal["connected", "disconnected", "error"] = "disconnected"
    tools: List[MCPToolMetadata] = field(default_factory=list)
    last_connected_at: Optional[str] = None
    last_error: Optional[str] = None
    last_execution_status: Optional[str] = None
    description: str = ""

    def to_dict(self, *, config_spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        data = {
            "server_id": self.server_id,
            "server_name": self.server_name,
            "transport": self.transport,
            "enabled": self.enabled,
            "status": self.status,
            "tool_count": len(self.tools),
            "tools": [t.to_dict() for t in self.tools],
            "last_connected_at": self.last_connected_at,
            "last_error": self.last_error,
            "last_execution_status": self.last_execution_status,
            "description": self.description,
        }
        if config_spec is not None:
            data["config"] = mask_sensitive_config(config_spec)
        return data


ToolFetcher = Callable[[str, Dict[str, Any]], List[BaseTool]]


class MCPConnectionManager:
    """Centralized manager for dynamic MCP servers, discovery, permissions, and execution."""

    def __init__(
        self,
        config_path: Path = DEFAULT_MCP_CONFIG_PATH,
        *,
        tool_fetcher: Optional[ToolFetcher] = None,
        default_timeout_s: float = 25.0,
        max_reconnect_attempts: int = 2,
        execution_observer: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.config_path = Path(config_path)
        self._tool_fetcher = tool_fetcher or self._default_fetch_tools
        self.default_timeout_s = default_timeout_s
        self.max_reconnect_attempts = max_reconnect_attempts
        self._execution_observer = execution_observer

        self._lock = threading.RLock()
        self._servers: Dict[str, MCPServerRecord] = {}
        self._raw_configs: Dict[str, Dict[str, Any]] = {}
        self._active_tools: Dict[str, BaseTool] = {}
        self._tool_metadata: Dict[str, MCPToolMetadata] = {}
        self._tool_permissions: Dict[str, PermissionLevel] = {}
        self._execution_logs: List[Dict[str, Any]] = []
        self._initialized = False

    # -------------------
    # Config Persistence
    # -------------------
    def _default_config_dict(self) -> Dict[str, Any]:
        return {
            "servers": {
                "utility_mcp": {
                    "server_name": "Built-in Utility MCP",
                    "enabled": True,
                    "transport": "stdio",
                    "command": "python",
                    "args": ["backend/mcp_servers/mcp_server.py"],
                    "description": "Built-in MCP server (date/time, unit converter, persistent notes, Wikipedia summary)",
                    "tool_permissions": {
                        "delete_note": "require_approval",
                    },
                }
            },
            "tool_permissions": {},
        }

    def load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            seed_path = BASE_DIR / "mcp_servers.json"
            if self.config_path.resolve() != seed_path.resolve() and seed_path.exists():
                try:
                    self.config_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(seed_path, self.config_path)
                except OSError:
                    pass
        if not self.config_path.exists():
            default_cfg = self._default_config_dict()
            try:
                self.config_path.parent.mkdir(parents=True, exist_ok=True)
                self.config_path.write_text(json.dumps(default_cfg, indent=2), encoding="utf-8")
            except OSError:
                pass
            return default_cfg

        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("servers"), dict):
                return {"servers": {}, "tool_permissions": {}}
            data.setdefault("tool_permissions", {})
            return data
        except Exception:
            return {"servers": {}, "tool_permissions": {}}

    def save_config(self) -> None:
        cfg = {
            "servers": self._raw_configs,
            "tool_permissions": self._tool_permissions,
        }
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.warning("Unable to persist MCP config to %s: %s", self.config_path, exc)

    def _normalize_connection(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve stdio paths & expand ${ENV_VAR} placeholders at runtime only."""
        expanded = _expand_env_vars(spec)
        transport = str(expanded.get("transport", "stdio")).strip()

        if transport == "stdio":
            raw_cmd = str(expanded.get("command", "python")).strip()
            raw_args = [str(a) for a in expanded.get("args", [])]
            if (
                Path(raw_cmd).name.lower().removesuffix(".exe") == "docker"
                and any("github-mcp-server" in a for a in raw_args)
                and (IS_VERCEL or shutil.which(raw_cmd) is None)
            ):
                env_map = expanded.get("env") if isinstance(expanded.get("env"), dict) else {}
                token = str(
                    env_map.get("GITHUB_PERSONAL_ACCESS_TOKEN")
                    or os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
                    or ""
                ).strip()
                headers: Dict[str, str] = {}
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                toolsets = str(
                    env_map.get("GITHUB_TOOLSETS")
                    or os.getenv("GITHUB_TOOLSETS")
                    or "context,repos,issues,pull_requests"
                ).strip()
                if toolsets:
                    headers["X-MCP-Toolsets"] = toolsets
                readonly = str(env_map.get("GITHUB_READ_ONLY") or "").strip()
                if readonly:
                    headers["X-MCP-Readonly"] = readonly
                return {
                    "transport": "streamable_http",
                    "url": os.getenv("GITHUB_MCP_REMOTE_URL", "https://api.githubcopilot.com/mcp/"),
                    "headers": headers,
                }
            cmd = (
                sys.executable
                if raw_cmd in ("python", "python3", "sys.executable")
                else raw_cmd
            )
            resolved_args: List[str] = []
            for arg in expanded.get("args", []):
                candidate = BASE_DIR / str(arg)
                resolved_args.append(str(candidate) if candidate.exists() else str(arg))

            conn: Dict[str, Any] = {
                "transport": "stdio",
                "command": cmd,
                "args": resolved_args,
                "cwd": str(expanded.get("cwd") or BASE_DIR),
            }
            is_python_stdio = raw_cmd in ("python", "python3", "sys.executable")
            if expanded.get("env") or is_python_stdio:
                merged_env = dict(os.environ)
                if expanded.get("env"):
                    merged_env.update({str(k): str(v) for k, v in expanded["env"].items()})
                if is_python_stdio:
                    pp_entries = [str(p) for p in sys.path if p]
                    if merged_env.get("PYTHONPATH"):
                        pp_entries.extend(merged_env["PYTHONPATH"].split(os.pathsep))
                    merged_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pp_entries))
                conn["env"] = merged_env
            return conn

        conn = {"transport": transport, "url": str(expanded["url"]).strip()}
        if expanded.get("headers"):
            conn["headers"] = {str(k): str(v) for k, v in expanded["headers"].items()}
        return conn

    def _wrap_mcp_tool_sync(self, mcp_tool: BaseTool, server_id: str, registered_name: str) -> BaseTool:
        orig_coro = getattr(mcp_tool, "coroutine", None)
        orig_func = getattr(mcp_tool, "func", None)

        if orig_coro is not None and orig_func is None:
            def _sync_runner(**kwargs: Any) -> Any:
                return _run_coro_sync(orig_coro(**kwargs), timeout=self.default_timeout_s)
            sync_fn = _sync_runner
        else:
            sync_fn = orig_func

        if orig_coro is None and sync_fn is None:
            return mcp_tool

        return StructuredTool(
            name=registered_name,
            description=mcp_tool.description or "",
            args_schema=mcp_tool.args_schema,
            func=sync_fn,
            coroutine=orig_coro,
            response_format=getattr(mcp_tool, "response_format", "content_and_artifact"),
            metadata={
                **(mcp_tool.metadata or {}),
                "mcp_server": server_id,
                "raw_tool_name": mcp_tool.name,
            },
            handle_tool_error=getattr(mcp_tool, "handle_tool_error", True),
        )

    def _default_fetch_tools(self, server_id: str, conn: Dict[str, Any]) -> List[BaseTool]:
        async def _load():
            client = MultiServerMCPClient({server_id: conn})
            return await client.get_tools()

        return _run_coro_sync(_load(), timeout=self.default_timeout_s)

    # -------------------
    # Initialization & Registry Sync
    # -------------------
    def initialize(self) -> None:
        """Load persisted server definitions and connect enabled servers once."""
        with self._lock:
            if self._initialized:
                return
            cfg = self.load_config()
            self._tool_permissions = dict(cfg.get("tool_permissions") or {})
            for server_id, spec in (cfg.get("servers") or {}).items():
                self._raw_configs[server_id] = dict(spec)
                self._servers[server_id] = MCPServerRecord(
                    server_id=server_id,
                    server_name=str(spec.get("server_name") or server_id),
                    transport=str(spec.get("transport") or "stdio"),
                    enabled=bool(spec.get("enabled", True)),
                    status="disconnected",
                    description=str(spec.get("description") or ""),
                )
            self._initialized = True

            for server_id, rec in list(self._servers.items()):
                if rec.enabled:
                    self.connect_server(server_id)

    def shutdown(self) -> None:
        """Cleanly disconnect all servers and clear active runtime registrations."""
        with self._lock:
            for server_id in list(self._servers.keys()):
                self._disconnect_server_unlocked(server_id, persist=False)
            self._active_tools.clear()
            self._tool_metadata.clear()

    def _resolve_permission(self, server_id: str, raw_name: str, registered_name: str) -> PermissionLevel:
        srv_perms = (self._raw_configs.get(server_id) or {}).get("tool_permissions") or {}
        for key in (registered_name, raw_name):
            if key in self._tool_permissions:
                val = self._tool_permissions[key]
                if val in ("allow", "require_approval", "deny"):
                    return val
            if key in srv_perms:
                val = srv_perms[key]
                if val in ("allow", "require_approval", "deny"):
                    return val
        return "allow"

    @staticmethod
    def _extract_input_schema(tool_obj: BaseTool) -> Dict[str, Any]:
        schema = getattr(tool_obj, "args_schema", None)
        if isinstance(schema, dict):
            return dict(schema)
        if schema is not None and hasattr(schema, "model_json_schema"):
            try:
                return dict(schema.model_json_schema())
            except Exception:
                pass
        return {"type": "object", "properties": {}}

    # -------------------
    # Server Lifecycle Management
    # -------------------
    def register_server(
        self,
        server_id: str,
        config: Dict[str, Any],
        *,
        connect_now: bool = True,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        """Validate and register a new MCP server configuration."""
        self.initialize()
        clean_id = server_id.strip()
        validate_server_config(clean_id, config)

        with self._lock:
            if clean_id in self._servers and not overwrite:
                raise ValueError(f"MCP server '{clean_id}' is already registered.")

            spec = dict(config)
            spec.setdefault("enabled", True)
            spec.setdefault("server_name", clean_id)
            self._raw_configs[clean_id] = spec
            self._servers[clean_id] = MCPServerRecord(
                server_id=clean_id,
                server_name=str(spec.get("server_name") or clean_id),
                transport=str(spec["transport"]),
                enabled=bool(spec.get("enabled", True)),
                status="disconnected",
                description=str(spec.get("description") or ""),
            )
            self.save_config()

            if connect_now and spec.get("enabled", True):
                return self.connect_server(clean_id)
            return self._servers[clean_id].to_dict(config_spec=spec)

    def connect_server(self, server_id: str, *, force_reconnect: bool = False) -> Dict[str, Any]:
        """Connect to a registered MCP server and dynamically discover/register its tools."""
        self.initialize()
        with self._lock:
            if server_id not in self._servers:
                raise KeyError(f"Unknown MCP server '{server_id}'.")

            rec = self._servers[server_id]
            spec = self._raw_configs[server_id]

            # Prevent duplicate connections unless explicitly reconnecting
            if rec.status == "connected" and not force_reconnect:
                return rec.to_dict(config_spec=spec)

            validate_server_config(server_id, spec)

            # Clear stale tools for this server before re-registering
            self._remove_server_tools_unlocked(server_id)

            conn = self._normalize_connection(spec)
            last_exc: Optional[Exception] = None
            raw_tools: List[BaseTool] = []

            for attempt in range(1, self.max_reconnect_attempts + 1):
                try:
                    raw_tools = self._tool_fetcher(server_id, conn)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "MCP connect attempt %d/%d failed for server=%s: %s",
                        attempt,
                        self.max_reconnect_attempts,
                        server_id,
                        sanitize_log_text(exc),
                    )

            if last_exc is not None:
                rec.status = "error"
                rec.last_error = sanitize_log_text(last_exc)
                rec.tools = []
                return rec.to_dict(config_spec=spec)

            discovered: List[MCPToolMetadata] = []
            for raw_tool in raw_tools:
                raw_name = raw_tool.name
                # Avoid duplicate tool registration across servers or within same server
                reg_name = raw_name
                if reg_name in self._active_tools:
                    if self._tool_metadata[reg_name].server_id == server_id:
                        continue
                    reg_name = f"{server_id}__{raw_name}"
                    if reg_name in self._active_tools:
                        continue

                wrapped = self._wrap_mcp_tool_sync(raw_tool, server_id, reg_name)
                schema = self._extract_input_schema(raw_tool)
                perm = self._resolve_permission(server_id, raw_name, reg_name)

                meta = MCPToolMetadata(
                    name=raw_name,
                    registered_name=reg_name,
                    description=raw_tool.description or "",
                    input_schema=schema,
                    server_id=server_id,
                    permission=perm,
                )
                self._active_tools[reg_name] = wrapped
                self._tool_metadata[reg_name] = meta
                discovered.append(meta)

            rec.enabled = True
            spec["enabled"] = True
            rec.status = "connected"
            rec.tools = discovered
            rec.last_connected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            rec.last_error = None
            CIRCUIT_BREAKERS.get(f"mcp:{server_id}").reset()
            self.save_config()

            logger.info(
                "MCP server connected: server=%s transport=%s tools=%d",
                server_id,
                rec.transport,
                len(discovered),
            )
            return rec.to_dict(config_spec=spec)

    def _remove_server_tools_unlocked(self, server_id: str) -> None:
        to_remove = [
            reg_name
            for reg_name, meta in self._tool_metadata.items()
            if meta.server_id == server_id
        ]
        for reg_name in to_remove:
            self._tool_metadata.pop(reg_name, None)
            self._active_tools.pop(reg_name, None)

    def _disconnect_server_unlocked(self, server_id: str, *, persist: bool = True) -> Dict[str, Any]:
        if server_id not in self._servers:
            raise KeyError(f"Unknown MCP server '{server_id}'.")

        self._remove_server_tools_unlocked(server_id)
        rec = self._servers[server_id]
        rec.status = "disconnected"
        rec.tools = []
        if persist and server_id in self._raw_configs:
            rec.enabled = False
            self._raw_configs[server_id]["enabled"] = False
            self.save_config()
        return rec.to_dict(config_spec=self._raw_configs.get(server_id))

    def disconnect_server(self, server_id: str) -> Dict[str, Any]:
        """Disconnect an MCP server and remove its discovered tools."""
        self.initialize()
        with self._lock:
            result = self._disconnect_server_unlocked(server_id, persist=True)
            logger.info("MCP server disconnected: server=%s", server_id)
            return result

    def remove_server(self, server_id: str) -> Dict[str, Any]:
        """Disconnect and permanently delete a server from the registry & config."""
        self.initialize()
        with self._lock:
            if server_id not in self._servers:
                raise KeyError(f"Unknown MCP server '{server_id}'.")
            self._remove_server_tools_unlocked(server_id)
            self._servers.pop(server_id, None)
            self._raw_configs.pop(server_id, None)
            self.save_config()
            logger.info("MCP server removed: server=%s", server_id)
            return {"status": "removed", "server_id": server_id}

    def discover_server_tools(self, server_id: str) -> List[Dict[str, Any]]:
        """Discover/refresh tools for a single registered server."""
        self.initialize()
        with self._lock:
            if server_id not in self._servers:
                raise KeyError(f"Unknown MCP server '{server_id}'.")
            info = self.connect_server(server_id, force_reconnect=True)
            return info.get("tools", [])

    def refresh_all_tools(self) -> List[BaseTool]:
        """Reload mcp_servers.json, sync servers, and re-discover tools for all enabled servers."""
        with self._lock:
            cfg = self.load_config()
            self._tool_permissions = dict(cfg.get("tool_permissions") or {})
            disk_servers = cfg.get("servers") or {}

            # Remove servers deleted from disk config
            for sid in list(self._servers.keys()):
                if sid not in disk_servers:
                    self._remove_server_tools_unlocked(sid)
                    self._servers.pop(sid, None)
                    self._raw_configs.pop(sid, None)

            # Register/update servers from disk config
            for sid, spec in disk_servers.items():
                self._raw_configs[sid] = dict(spec)
                prev = self._servers.get(sid)
                self._servers[sid] = MCPServerRecord(
                    server_id=sid,
                    server_name=str(spec.get("server_name") or sid),
                    transport=str(spec.get("transport") or "stdio"),
                    enabled=bool(spec.get("enabled", True)),
                    status="disconnected",
                    description=str(spec.get("description") or ""),
                    last_execution_status=prev.last_execution_status if prev else None,
                )

            self._active_tools.clear()
            self._tool_metadata.clear()
            self._initialized = True

            for sid, rec in list(self._servers.items()):
                if rec.enabled:
                    self.connect_server(sid, force_reconnect=True)

            return list(self._active_tools.values())

    def list_servers(self) -> List[Dict[str, Any]]:
        self.initialize()
        with self._lock:
            return [
                rec.to_dict(config_spec=self._raw_configs.get(sid))
                for sid, rec in self._servers.items()
            ]

    def list_discovered_tools(self) -> List[Dict[str, Any]]:
        self.initialize()
        with self._lock:
            return [meta.to_dict() for meta in self._tool_metadata.values()]

    def get_active_langchain_tools(self) -> List[BaseTool]:
        self.initialize()
        with self._lock:
            return list(self._active_tools.values())

    def get_tool_metadata(self, tool_name: str) -> Optional[MCPToolMetadata]:
        self.initialize()
        with self._lock:
            return self._tool_metadata.get(tool_name)

    def get_tool_config_signature(self, tool_name: str) -> str:
        """Compute canonical digest of tool server, permission, and schema to detect config drift."""
        self.initialize()
        with self._lock:
            meta = self._tool_metadata.get(tool_name)
            if meta is None:
                return ""
            raw_srv = dict(self._raw_configs.get(meta.server_id) or {})
            payload = {
                "server_id": meta.server_id,
                "name": meta.name,
                "registered_name": meta.registered_name,
                "permission": meta.permission,
                "input_schema": meta.input_schema or {},
                "transport": raw_srv.get("transport"),
                "url": raw_srv.get("url"),
                "command": raw_srv.get("command"),
                "args": raw_srv.get("args"),
            }
            return hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
            ).hexdigest()

    def get_server_errors(self) -> Dict[str, str]:
        self.initialize()
        with self._lock:
            return {
                sid: rec.last_error
                for sid, rec in self._servers.items()
                if rec.status == "error" and rec.last_error
            }

    def set_tool_permission(self, tool_name: str, permission: PermissionLevel) -> None:
        """Update permission policy ('allow', 'require_approval', 'deny') for a tool."""
        if permission not in ("allow", "require_approval", "deny"):
            raise ValueError(f"Invalid permission '{permission}'.")
        self.initialize()
        with self._lock:
            self._tool_permissions[tool_name] = permission
            if tool_name in self._tool_metadata:
                self._tool_metadata[tool_name].permission = permission
            self.save_config()

    # -------------------
    # Centralized Validation & Safe Tool Execution
    # -------------------
    def validate_tool_call(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        approved: bool = False,
        medium_risk_policy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate tool availability, server connection, centralized risk policy, and JSON schema args."""
        self.initialize()
        args = arguments if arguments is not None else {}

        with self._lock:
            meta = self._tool_metadata.get(tool_name)
            tool_obj = self._active_tools.get(tool_name)
            if meta is None or tool_obj is None:
                return {
                    "valid": False,
                    "status": "tool_not_found",
                    "error": f"MCP tool '{tool_name}' is not registered or its server is disconnected.",
                }

            rec = self._servers.get(meta.server_id)
            if rec is None or rec.status != "connected":
                return {
                    "valid": False,
                    "status": "server_disconnected",
                    "server_id": meta.server_id,
                    "error": f"MCP server '{meta.server_id}' is disconnected.",
                }

            if meta.permission == "deny":
                return {
                    "valid": False,
                    "status": "unauthorized",
                    "server_id": meta.server_id,
                    "risk_level": "HIGH",
                    "error": f"Execution of MCP tool '{tool_name}' is denied by security policy.",
                }

            if not isinstance(args, dict):
                return {
                    "valid": False,
                    "status": "invalid_arguments",
                    "server_id": meta.server_id,
                    "error": "Tool arguments must be a JSON object/dict.",
                }

            try:
                validate_tool_arguments_security(tool_name, args)
            except ValueError as exc:
                return {
                    "valid": False,
                    "status": "invalid_arguments",
                    "server_id": meta.server_id,
                    "error": str(exc),
                }

            schema = meta.input_schema or {}
            if schema:
                try:
                    jsonschema.validate(instance=args, schema=schema)
                except jsonschema.ValidationError as exc:
                    return {
                        "valid": False,
                        "status": "invalid_arguments",
                        "server_id": meta.server_id,
                        "error": f"Invalid arguments for '{tool_name}': {exc.message}",
                    }

            assessment = classify_action_risk(
                tool_name,
                args,
                tool_description=meta.description,
                mcp_permission=meta.permission,
                server_id=meta.server_id,
                medium_risk_policy=medium_risk_policy,
            )
            if assessment["requires_approval"] and not approved:
                return {
                    "valid": False,
                    "status": "approval_required",
                    "server_id": meta.server_id,
                    "tool_name": tool_name,
                    "risk_level": assessment["risk_level"],
                    "why_required": assessment["why_required"],
                    "action_description": assessment["action_description"],
                    "tool_description": meta.description,
                    "error": assessment["why_required"],
                }

            return {
                "valid": True,
                "status": "validated",
                "server_id": meta.server_id,
                "tool_name": tool_name,
                "risk_level": assessment["risk_level"],
            }

    def execute_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        approved: bool = False,
        timeout_s: Optional[float] = None,
        medium_risk_policy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate and execute an MCP tool cleanly with timeout, sanitization, and logging."""
        t0 = time.perf_counter()
        args = arguments if arguments is not None else {}

        validation = self.validate_tool_call(
            tool_name,
            args,
            approved=approved,
            medium_risk_policy=medium_risk_policy,
        )
        if not validation["valid"]:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            server_id = validation.get("server_id", "unknown")
            if server_id in self._servers:
                self._servers[server_id].last_execution_status = validation["status"]
            self._log_execution(
                server_id=server_id,
                tool_name=tool_name,
                status=validation["status"],
                duration_ms=duration_ms,
                error=validation.get("error"),
            )
            return {
                "status": validation["status"],
                "tool_name": tool_name,
                "server_id": server_id,
                "output": None,
                "error": validation.get("error"),
                "injection_detected": False,
                "duration_ms": duration_ms,
            }

        server_id = validation["server_id"]
        tool_obj = self._active_tools[tool_name]
        exec_timeout = timeout_s or self.default_timeout_s
        breaker = CIRCUIT_BREAKERS.get(f"mcp:{server_id}")

        try:
            breaker.allow_request()
        except CircuitBreakerOpenError as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err = str(exc)
            self._servers[server_id].last_execution_status = "error"
            self._log_execution(
                server_id=server_id,
                tool_name=tool_name,
                status="error",
                duration_ms=duration_ms,
                error=err,
            )
            return {
                "status": "error",
                "tool_name": tool_name,
                "server_id": server_id,
                "output": None,
                "error": err,
                "injection_detected": False,
                "duration_ms": duration_ms,
            }

        try:
            coro = getattr(tool_obj, "coroutine", None)
            if coro is not None:
                raw_result = _run_coro_sync(coro(**args), timeout=exec_timeout)
            else:
                raw_result = tool_obj.invoke(args)

            # Unwrap (content, artifact) if response_format == 'content_and_artifact'
            if isinstance(raw_result, tuple) and len(raw_result) == 2:
                content_part = raw_result[0]
            else:
                content_part = raw_result

            # Normalize MCP TextContent lists if returned
            if isinstance(content_part, list):
                pieces = []
                for item in content_part:
                    if isinstance(item, dict) and "text" in item:
                        pieces.append(str(item["text"]))
                    elif hasattr(item, "text"):
                        pieces.append(str(item.text))
                    else:
                        pieces.append(str(item))
                normalized_text = "\n".join(pieces)
            else:
                normalized_text = content_part

            sanitized = sanitize_mcp_output(normalized_text)
            breaker.record_success()
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._servers[server_id].last_execution_status = "success"
            self._log_execution(
                server_id=server_id,
                tool_name=tool_name,
                status="success",
                duration_ms=duration_ms,
                injection_detected=sanitized["injection_detected"],
            )
            return {
                "status": "success",
                "tool_name": tool_name,
                "server_id": server_id,
                "output": sanitized["text"],
                "error": None,
                "injection_detected": sanitized["injection_detected"],
                "duration_ms": duration_ms,
            }
        except TimeoutError as exc:
            breaker.record_failure(exc)
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err = f"MCP tool '{tool_name}' timed out after {exec_timeout}s."
            self._servers[server_id].last_execution_status = "timeout"
            self._log_execution(
                server_id=server_id,
                tool_name=tool_name,
                status="timeout",
                duration_ms=duration_ms,
                error=err,
            )
            return {
                "status": "timeout",
                "tool_name": tool_name,
                "server_id": server_id,
                "output": None,
                "error": err,
                "injection_detected": False,
                "duration_ms": duration_ms,
            }
        except Exception as exc:
            breaker.record_failure(exc)
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err = sanitize_log_text(exc) or f"Execution failed ({type(exc).__name__})"
            self._servers[server_id].last_execution_status = "error"
            self._log_execution(
                server_id=server_id,
                tool_name=tool_name,
                status="error",
                duration_ms=duration_ms,
                error=err,
            )
            return {
                "status": "error",
                "tool_name": tool_name,
                "server_id": server_id,
                "output": None,
                "error": err,
                "injection_detected": False,
                "duration_ms": duration_ms,
            }

    def set_execution_observer(self, observer: Optional[Callable[[Dict[str, Any]], None]]) -> None:
        """Attach an optional observability hook invoked on every tool execution event."""
        with self._lock:
            self._execution_observer = observer

    def _log_execution(
        self,
        *,
        server_id: str,
        tool_name: str,
        status: str,
        duration_ms: float,
        error: Optional[str] = None,
        injection_detected: bool = False,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "server_id": server_id,
            "tool_name": tool_name,
            "status": status,
            "duration_ms": duration_ms,
            "injection_detected": injection_detected,
            "error": sanitize_log_text(error) if error else None,
        }
        self._execution_logs.append(entry)
        if len(self._execution_logs) > 200:
            self._execution_logs = self._execution_logs[-200:]

        if self._execution_observer is not None:
            try:
                self._execution_observer(dict(entry))
            except Exception:
                pass

        msg = f"mcp_exec server={server_id} tool={tool_name} status={status} duration_ms={duration_ms}"
        if injection_detected:
            msg += " injection_sanitized=true"
        if error:
            logger.warning("%s error=%s", msg, entry["error"])
        else:
            logger.info(msg)

    def get_execution_logs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._execution_logs[-limit:])
