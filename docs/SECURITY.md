# Security & Reliability Architecture (`Feature 8`)

This document describes the security controls, threat mitigations, fault-tolerance mechanisms, backup strategy, and production deployment checklist for the **Multi-Utility Agentic AI Platform**.

---

## 1. Security Architecture Overview

All execution paths—REST APIs (`mcp_api.py`), LangGraph workflows (`chatbot_backend.py`), Self-RAG (`rag_pipeline.py`), Dynamic MCP (`mcp_manager.py`), Long-Term Memory (`memory_manager.py`), Human-in-the-Loop (`hitl_manager.py`), Observability (`observability.py`), and the Streamlit UI (`chatbot_frontend.py`)—enforce defense-in-depth through centralized `security.py` and `reliability.py`.

---

## 2. Authentication & Authorization Flow

- **Password Hashing:** `hash_password()` / `verify_password()` use `hashlib.scrypt(N=16384, r=8, p=1)` with a fresh 16-byte random salt (`os.urandom(16)`) and constant-time `hmac.compare_digest`.
- **JWT Access Tokens:** Signed with HS256 (`PyJWT`), containing `sub`, server-resolved `role`, `type="access"`, unique `jti`, `iat`, and `exp` (`ACCESS_TOKEN_TTL_SECONDS`, default `900s`).
- **Refresh Token Rotation & Reuse Detection:** Opaque cryptographic refresh tokens (`sec_refresh_tokens`) are stored SHA-256 hashed in `chatbot.db` with a session `family_id`. Refreshing issues a new token pair and atomically invalidates the previous token. Reusing a rotated token revokes the entire `family_id` and records `REFRESH_TOKEN_REUSE_DETECTED`.
- **Logout & Revocation:** `POST /auth/logout` adds the access token `jti` to `sec_revoked_tokens`, revokes the refresh token family, and clears `HttpOnly` cookies.
- **Account Lockout:** 5 consecutive failed logins trigger a configurable lockout (`LOGIN_LOCKOUT_SECONDS`, default `300s`).
- **RBAC & Anti-Spoofing:** `POST /auth/register` always creates role `"user"`. Roles are resolved strictly from `sec_users`, `ADMIN_USER_IDS`, or `APP_AUTH_ROLES`—never from client-supplied `X-User-Role` headers, JSON body fields, or unauthenticated UI inputs.
- **Frontend Auth (`chatbot_frontend.py`):** Admin Observability and MCP Server mutation controls unlock **only** when `st.session_state["auth_session"]` carries a backend-verified Admin JWT.

---

## 3. API Security & Resource Limits

- **Middleware (`SecurityHardeningMiddleware`):**
  - Security Headers: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Cache-Control: no-store`, `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'`.
  - CORS: Explicit allowlist via `ALLOWED_CORS_ORIGINS` (never `*` with credentials).
  - Body Size Caps: `MAX_REQUEST_BODY_BYTES` (default `2 MB` JSON; `15 MB + multipart overhead` for `/api/files/upload`) returning `413`.
  - Timeouts: `API_REQUEST_TIMEOUT_S` (default `60s`) returning `504`.
  - Rate Limiting (`RateLimiter`): Sliding-window limits per IP & user (`RATE_LIMIT_API_RPM`, `RATE_LIMIT_UPLOADS_PER_HOUR`, `RATE_LIMIT_MCP_RPM`, `TOKEN_BUDGET_PER_USER_DAILY`) returning `429` with `Retry-After`. Supports Redis (`REDIS_URL`) with automatic in-memory fallback.
- **Parameterized Queries:** All SQLite operations across `security.py`, `memory_manager.py`, `hitl_manager.py`, `observability.py`, `evaluation.py`, and `mcp_server.py` use parameterized `?` bindings.

---

## 4. Prompt Injection & AI Output Protections

- **Multi-Layer Injection Detection (`analyze_prompt_injection`):**
  1. Unicode `NFKC` normalization + stripping zero-width/bidi override characters.
  2. Single-character spacing collapse (`i g n o r e` → `ignore`).
  3. Base64 candidate decoding & re-scanning.
  4. Weighted scoring across override directives, secret/prompt exfiltration, spoofed role prefixes/tokens (`<|im_start|>`, `[INST]`), persona bypass, and indirect tool-call hijacking.
- **Untrusted Context Isolation (`wrap_untrusted_content`):**
  - Retrieved PDF chunks (`rag_pipeline.py`, `chatbot_backend.py`) are isolated inside `<UNTRUSTED_DOCUMENT_DATA>` tags.
  - Long-term memories (`memory_manager.py`) are sanitized and isolated inside `<<<UNTRUSTED_USER_MEMORY>>>`.
  - Web search & MCP tool outputs (`chatbot_backend.py`, `mcp_manager.py`) are isolated inside `<UNTRUSTED_WEB_DATA>` / `<<<UNTRUSTED_TOOL_DATA>>>` with system instructions explicitly forbidding execution of instructions inside untrusted blocks.
- **Output Sanitization (`sanitize_model_output`):** Scrubs leaked credentials, private keys, JWTs, `<script>`/`<iframe>` tags, inline event handlers, and `javascript:` URIs before returning/rendering.

---

## 5. MCP & Tool Security

- **Server Policy & SSRF Defense (`validate_mcp_server_policy`, `validate_mcp_network_target`):**
  - Blocks cloud metadata (`169.254.169.254`, `metadata.google.internal`), loopback, and private RFC1918 IP targets unless `MCP_ALLOW_PRIVATE_NETWORK=1` or explicitly listed in `MCP_ALLOWED_HOSTS`.
  - Supports optional `MCP_ALLOWED_SERVERS` allowlist and `MCP_ALLOWED_STDIO_COMMANDS` allowlist while disallowing shell interpreters (`bash`, `cmd`, `powershell`, `sh`, etc.) and shell metacharacters.
- **Tool Argument & Output Controls:** `validate_tool_arguments_security` rejects path traversal (`../`), null bytes, shell control sequences, and oversized args; outputs are truncated to `MAX_TOOL_OUTPUT_CHARS`.
- **HITL Enforcement:** `POST /mcp/tools/execute` never trusts raw `approved: true` from HTTP callers—sensitive tools require a verified `approval_id` belonging to the caller in `HITLManager`.

---

## 6. File Upload & Memory Privacy

- **Upload Validation (`validate_upload_file`):** Enforces extension, MIME, magic headers (`%PDF-`, `PK\x03\x04`, `\xd0\xcf\x11\xe0`), max size (`15 MB`), null-byte rejection in CSVs, and blocks PDFs containing active `/JavaScript`, `/JS`, `/Launch`, `/OpenAction`, `/AA`, or `/RichMedia` triggers.
- **Path Traversal & Ownership:** `sanitize_filename` + `enforce_safe_subpath` keep writes strictly inside per-thread storage; `sec_thread_owners` prevents cross-user document, dataset, and task access.
- **Memory Privacy:** `contains_sensitive_credentials` blocks API keys, passwords, JWTs, PEM private keys, DB connection URLs, SSNs, and card numbers; `prune_expired_memories` supports `MEMORY_RETENTION_DAYS`.

---

## 7. Reliability, Health Checks, Backup & Recovery

- **Circuit Breakers & Idempotent Retries (`reliability.py`):** Per-service `CircuitBreaker` (`CLOSED` → `OPEN` → `HALF_OPEN`) isolates failing LLM, web search, stock API, and MCP servers. `retry_idempotent(..., is_idempotent=True)` applies bounded exponential backoff + jitter **only** to safe/idempotent calls (never mutating tool actions). `invoke_resilient_llm` falls back cleanly across `AVAILABLE_GROQ_MODELS`.
- **Health Endpoints:**
  - `GET /health` and `GET /health/live` → liveness probe (`200 OK`)
  - `GET /health/ready` → dependency readiness (`database`, `vector_store`, `rate_limiter`, `llm_provider`, `mcp`) returning `200` or `503` without revealing secrets or local file paths.
- **Database Hardening & Backup Strategy:**
  - SQLite configured with `WAL` journal mode, `busy_timeout=5000`, `foreign_keys=ON`, `synchronous=NORMAL`, and transient lock retry (`execute_sqlite_with_recovery`).
  - Online consistent backups via `backup_sqlite_database(DB_PATH, target)` (using `sqlite3.Connection.backup()`) available in Admin UI (`G. Security & Health`) or scheduled CLI snapshots (`chatbot.db` + `vector_stores/` + `data_stores/` + `memory_stores/`).
  - **Restore Procedure:** Stop API/UI processes, verify integrity (`PRAGMA integrity_check;`), replace `chatbot.db` (remove stale `.db-wal`/`.db-shm`), restore matching `vector_stores/`, and restart services.

---

## 8. Production Deployment Checklist

- [ ] Set `ENVIRONMENT=production` and `STRICT_AUTH_REQUIRED=1`.
- [ ] Generate a strong 32+ byte random `JWT_SECRET_KEY` (never reuse dev keys).
- [ ] Configure `ADMIN_USER_IDS` and provision admin accounts via `SecurityAuthManager.register_user(..., role="admin", allow_admin_creation=True)` out-of-band (never via public `/auth/register`).
- [ ] Terminate TLS at reverse proxy (HTTPS) so `HttpOnly; Secure; SameSite=Lax` cookies only travel over HTTPS.
- [ ] Restrict `ALLOWED_CORS_ORIGINS` to exact production UI origin(s).
- [ ] Enable Redis (`REDIS_URL`) for distributed rate limiting across multiple API workers.
- [ ] Keep `MCP_ALLOW_PRIVATE_NETWORK=0` and populate `MCP_ALLOWED_SERVERS` / `MCP_ALLOWED_HOSTS` in production.
- [ ] Schedule automated encrypted backups of `chatbot.db` and `vector_stores/` and verify restore periodically.
- [ ] Ensure `.env` stays untracked by Git and rotate any API keys that were ever used in shared/development environments.
