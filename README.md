# Multi-Utility Agentic AI Platform

An extensible LangGraph + LangChain AI platform combining:
- **Feature 1:** Intelligent Agent Router ([ROUTING_ARCHITECTURE.md](ROUTING_ARCHITECTURE.md))
- **Feature 2:** Advanced RAG + Self-RAG ([RAG_ARCHITECTURE.md](RAG_ARCHITECTURE.md))
- **Feature 3:** Dynamic MCP Server Integration & Tool Discovery ([MCP_ARCHITECTURE.md](MCP_ARCHITECTURE.md))
- **Feature 4:** Collaborative Multi-Agent System (documented below)
- **Feature 5:** Long-Term Memory System (`memory_manager.py`, documented below)
- **Feature 6:** Human-in-the-Loop (HITL) Approval System (`hitl_manager.py`, documented below)
- **Feature 7:** Observability & Evaluation System (`observability.py`, `evaluation.py`, documented below)
- **Feature 8:** Security & Reliability System (`security.py`, `reliability.py`, [SECURITY.md](SECURITY.md))

---

## Security & Reliability System (Feature 8)

Full security and fault-tolerance architecture is documented in **[SECURITY.md](SECURITY.md)**, with safe template variables in **[.env.example](.env.example)**. Key capabilities:
- **Authentication & RBAC:** scrypt password hashing, HS256 JWT access tokens with revocation (`sec_revoked_tokens`), refresh token rotation with reuse-detection family revocation (`sec_refresh_tokens`), account lockout, and server-verified Admin/User RBAC (`/auth/register`, `/auth/login`, `/auth/refresh`, `/auth/logout`, `/auth/me`).
- **API Hardening:** Request size limits (`413`), request timeouts (`504`), restricted CORS, HTTP security headers, per-user/IP rate limiting (`429` with `Retry-After`, optional Redis backend + in-memory fallback), and parameterized SQLite queries.
- **AI, RAG, Memory & MCP Security:** Multi-layer prompt injection detection (NFKC + invisible char + spacing + base64 scanning), XML untrusted-data isolation (`<UNTRUSTED_DOCUMENT_DATA>`, `<<<UNTRUSTED_USER_MEMORY>>>`, `<<<UNTRUSTED_TOOL_DATA>>>`), model output XSS/secret scrubbing, SSRF/private-IP blocking, stdio allowlists, argument path-traversal checks, HITL bypass prevention, and magic-byte + active-JS upload validation.
- **Reliability & Health Probes:** Circuit breakers (`CLOSED`/`OPEN`/`HALF_OPEN`), idempotent-only exponential backoff retries, Groq model fallback, WAL-mode SQLite recovery + online backup, plus `GET /health`, `GET /health/live`, and `GET /health/ready`.

---

## Observability & Evaluation System (Feature 7)

Centralized AI observability, tracing, cost tracking, failure alerting, and offline RAG + Multi-Agent benchmarking built directly on top of the existing LangGraph/LangChain/MCP/RAG/HITL platform.

### Architecture (`observability.py`, `evaluation.py`)

- **Fail-Safe LangSmith Integration (`langsmith_trace_scope`):** Env-configurable tracing (`LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`, `APP_DISABLE_TRACING`). Correlates workflows, Supervisor/specialized agents, Self-RAG passes, and MCP tool calls via `conversation_id` and `thread_id`. Application execution is never blocked when tracing is disabled or LangSmith is unreachable.
- **Sensitive Data Protection (`sanitize_observability_text`, `sanitize_trace_data`):** Automatically strips API keys (`gsk_...`, `lsv2_...`, `sk-...`, Bearer tokens), credentials, private reasoning blocks (`<think>...</think>`), and sensitive argument fields before storing traces or metrics.
- **Persistent Telemetry Store (`chatbot.db`):**
  - `obs_executions` (`SUCCESS`, `FAILED`, `RUNNING`, `PENDING`, `INTERRUPTED`, `TIMEOUT`, latency, token totals, estimated cost, route, `trace_url`, error summaries)
  - `obs_agent_runs` (Supervisor/specialized agent execution counts, duration, retries, failure rate)
  - `obs_tool_calls` (Built-in, RAG, & MCP tool calls, latency, retries, timeouts, errors)
  - `obs_llm_calls` (Per-provider & per-model prompt/completion tokens, latency, `tokens_available`, `pricing_available`, estimated USD cost)
  - `obs_alerts` (Cooldown-deduplicated rule alerts: `HIGH_FAILURE_RATE`, `REPEATED_AGENT_FAILURES`, `MCP_SERVER_UNAVAILABLE`, `HIGH_LATENCY`, `LLM_PROVIDER_ERRORS`, `TOKEN_THRESHOLD_EXCEEDED`)
- **Offline Evaluation Pipelines (`EvaluationManager`):**
  - **RAG Evaluation (`run_rag_evaluation`):** Separates retrieval quality (`context_precision`, `context_recall`, `retrieval_relevance`) from generation quality (`faithfulness`, `answer_relevancy`, `citation_correctness`, `hallucination_rate`) across positive and negative/out-of-scope cases, saving configuration comparison history (`eval_rag_runs`, `eval_rag_cases`).
  - **Multi-Agent Evaluation (`run_agent_evaluation`):** Measures `agent_selection_accuracy`, `delegation_accuracy`, `unnecessary_delegation_rate`, `task_completion_rate`, `parallel_execution_rate`, and `synthesis_quality` (`eval_agent_runs`, `eval_agent_cases`).

### Admin Monitoring REST APIs (`mcp_api.py`)

All `/api/monitoring/*` routes require authentication (`Authorization: Bearer <token>` or `X-User-Id`) **and** admin privileges (`ADMIN_USER_IDS`, default `"admin"`, `APP_AUTH_ROLES`, or non-strict `X-User-Role: admin`), returning `401` if unauthenticated and `403` for non-admin users:

| Method & Path | Description |
|---|---|
| `GET /api/monitoring/overview` | Execution summary, route distribution, token/cost totals, active alerts, LangSmith status |
| `GET /api/monitoring/executions` | Paginated & filterable execution list (`status`, `route`, `agent_name`, `tool_name`, `q`, `date_from`, `date_to`, `limit`, `offset`) |
| `GET /api/monitoring/executions/{execution_id}` | Full execution trace details (agent runs, tool calls, LLM calls, errors) |
| `GET /api/monitoring/agents` | Supervisor workflow stats & specialized agent performance metrics |
| `GET /api/monitoring/tools` | Tool & MCP server usage, latency, failure/timeout counts, and HITL approval stats |
| `GET /api/monitoring/llm-usage` | Multi-provider LLM token & estimated cost breakdown + daily usage trend |
| `GET /api/monitoring/alerts` | List active/acknowledged monitoring alerts |
| `POST /api/monitoring/alerts/{alert_id}/ack` | Acknowledge an active alert |
| `GET /api/monitoring/rag-evaluations` | List stored RAG benchmark runs & configuration comparisons |
| `POST /api/monitoring/rag-evaluations/run` | Trigger an offline RAG evaluation benchmark and store results |
| `GET /api/monitoring/agent-evaluations` | List stored Multi-Agent evaluation runs |
| `POST /api/monitoring/agent-evaluations/run` | Trigger an offline Multi-Agent evaluation benchmark |

### Streamlit Observability Dashboard (`chatbot_frontend.py`)

Navigate to **📊 Observability** in the top navigation bar (switch sidebar User Profile ID to `admin` or an ID in `ADMIN_USER_IDS`) to inspect:
1. **A. Overview** — Execution volume, success rate, avg latency, tokens, estimated cost, route chart, LangSmith status.
2. **B. Agent Monitoring** — Supervisor & specialized agent metrics + Multi-Agent Benchmark runner & history.
3. **C. RAG Evaluation** — Faithfulness, Relevancy, Context Precision/Recall, Hallucination Rate, configuration comparisons, and benchmark runner.
4. **D. MCP Monitoring** — Server health, tool invocation/latency/error breakdown, and HITL approvals summary.
5. **E. LLM Usage** — Provider/model token & estimated cost tables + daily token trends.
6. **F. Execution Explorer** — Filterable, paginated execution list + full execution trace inspector.

### Observability Environment Variables

- `LANGSMITH_TRACING` (`true`/`false`), `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`
- `APP_DISABLE_TRACING` (`1` disables tracing explicitly in code/tests)
- `ADMIN_USER_IDS` (comma-separated admin user IDs; default `admin`)
- `APP_AUTH_ROLES` (optional JSON map `{"user_id": "admin"}`)
- `OBS_FAILURE_RATE_THRESHOLD` (default `0.30`), `OBS_AGENT_FAIL_STREAK` (default `3`), `OBS_HIGH_LATENCY_MS` (default `15000`), `OBS_LLM_ERROR_RATE_THRESHOLD` (default `0.25`), `OBS_TOKEN_BUDGET_THRESHOLD` (default `250000`), `OBS_ALERT_COOLDOWN_S` (default `300`)

---

## Human-in-the-Loop (HITL) Approval System (Feature 6)

Sensitive actions across built-in tools, Dynamic MCP Tools, and Multi-Agent workflows pause via native LangGraph `interrupt()` / `Command(resume=...)` backed by `SqliteSaver` (`chatbot.db`) until the authorized user explicitly approves or rejects the exact action.

### Risk Classification Policy (`hitl_manager.py`)

Centralized server-side `classify_action_risk(...)` never trusts LLM/agent self-declared risk and enforces:

| Risk Level | Example Operations | Execution Policy |
|---|---|---|
| **LOW** | `web_search`, `calculator`, `get_stock_price`, `search_uploaded_document`, `get_current_datetime`, `convert_units`, `list_or_search_notes`, `fetch_wikipedia_summary` | Executes automatically without interruption |
| **MEDIUM** | Creating/updating non-critical records (`save_note`, `create_*`, `write_*`, `update_*`) | Configurable via `HITL_MEDIUM_RISK_POLICY` (`require_approval` default, or `auto_allow`) |
| **HIGH** | Deleting files/records (`delete_note`, `delete_*`, `drop_*`), emails/messages, payments, permission changes, SQL destructive statements | **Always** requires explicit user approval (overrides permissive MCP server hints) |

### Approval Lifecycle & Database Schema (`chatbot.db`)

- **Tables:** `hitl_approvals` (`approval_id`, `user_id`, `conversation_id`, `thread_id`, `task_id`, `agent_name`, `tool_name`, `server_id`, `action_description`, `tool_arguments_json`, `action_hash`, `why_required`, `risk_level`, `status`, `created_at`, `expires_at`, `decided_at`, `decision_reason`, `execution_result`, `executed_at`, `workflow_snapshot_json`), `hitl_audit_logs`, and `hitl_thread_pauses`.
- **Statuses:** `PENDING` → `APPROVED` / `REJECTED` / `EXPIRED` / `CANCELLED` → `EXECUTED` / `FAILED`.
- **Security Guarantees:** Atomic `BEGIN IMMEDIATE` transactions prevent duplicate approvals/race conditions; SHA-256 `action_hash` binds approvals to exact `(user_id, thread_id, agent_name, tool_name, server_id, arguments, config_signature)` so config or argument drift invalidates stale approvals; secrets in arguments are redacted (`[REDACTED]`) prior to persistence/display.

### Approval REST Endpoints (`mcp_api.py`)

Protected by `Authorization: Bearer <token>` or `X-User-Id` ownership validation:

| Method & Path | Description |
|---|---|
| `GET /api/approvals` | List approval requests for authenticated user (`status`, `risk_level`, `q`, `thread_id` filters) |
| `GET /api/approvals/{approval_id}` | Fetch sanitized approval details and `audit_history` |
| `POST /api/approvals/{approval_id}/approve` | Atomically approve a `PENDING` non-expired request and resume paused workflow |
| `POST /api/approvals/{approval_id}/reject` | Atomically reject and resume workflow cleanly without running tool |
| `POST /api/approvals/{approval_id}/cancel` | Cancel a `PENDING` approval request |

### Environment Variables

- `HITL_MEDIUM_RISK_POLICY`: `require_approval` (default) or `auto_allow`
- `HITL_APPROVAL_TTL_SECONDS`: Approval timeout window in seconds (default `900`, clamped `30..86400`)
- `APP_AUTH_SECRET`, `APP_AUTH_TOKENS`, `STRICT_AUTH_REQUIRED`: Bearer authentication for `/api/memory` & `/api/approvals`

---

## Long-Term Memory System (Feature 5)

Persistent cross-conversation memory built on the existing `chatbot.db` SQLite database (`long_term_memories` table) and per-user FAISS vector stores (`memory_stores/<user_id>/`), integrated seamlessly into the main LangGraph workflow:

```
START
  └─▶ memory_retrieval_node (semantic + importance-ranked retrieval, user_id isolated)
        └─▶ router_node (Feature 1)
              └─▶ [general_chat_node | document_rag_node | web_search_node | calculator_node | mcp_tool_node | multi_step_node]
                    └─▶ memory_extraction_node (structured LLM extraction: add / update / ignore, credential filter)
                          └─▶ END
```

### Memory Categories & Schema

Stored in `chatbot.db` (`long_term_memories`):
- Columns: `memory_id`, `user_id`, `memory_type`, `content`, `importance_score`, `created_at`, `updated_at`
- Categories (`MEMORY_CATEGORIES`): `User Preferences`, `Projects`, `Technical Knowledge`, `Goals`, `Instructions`, `General Context`
- **Security & Privacy:** Strictly isolated per `user_id`, rejects passwords/API keys/Bearer tokens, deduplicates near-identical memories, and frames injected memories as untrusted context (`<<<UNTRUSTED_USER_MEMORY>>>`).

### Memory API Endpoints & Auth

All `/api/memory` endpoints enforce user identity via `Authorization: Bearer <token>` (HMAC-SHA256 via `APP_AUTH_SECRET` or JSON `APP_AUTH_TOKENS`) or `X-User-Id` (unless `STRICT_AUTH_REQUIRED=1`):

| Operation | HTTP Endpoint (`mcp_api.py`) | Python API (`chatbot_backend.py`) |
|---|---|---|
| List / search memories | `GET /api/memory?memory_type=...&q=...` | `list_user_memories(user_id, ...)` |
| Get single memory | `GET /api/memory/{memory_id}` | `get_user_memory(memory_id, user_id)` |
| Create manual memory | `POST /api/memory` | `add_user_memory(user_id, content=..., ...)` |
| Update memory | `PATCH /api/memory/{memory_id}` | `update_user_memory(memory_id, user_id, ...)` |
| Delete individual memory | `DELETE /api/memory/{memory_id}` | `delete_user_memory(memory_id, user_id)` |
| Clear all user memories | `DELETE /api/memory` | `clear_user_memories(user_id)` |

---

## Multi-Agent Architecture (Feature 4)

Complex tasks routed to `MULTI_STEP_TASK` (or invoked directly via `/agents/tasks`) are coordinated by a central LangGraph **Supervisor Agent** (`multi_agent_graph.py`) managing specialized modular agents (`multi_agent_agents.py`) and lifecycle tracking (`multi_agent_models.py`).

### LangGraph Multi-Agent Workflow

```
User Request
     │
     ▼
supervisor_node (assesses complexity, selects specialized agents)
     ├─ [needs_planning=True] ──▶ planning_node (decomposes steps & dependencies into waves)
     └─ [direct_steps] ───────────▶ agent_dispatcher_node (runs wave sequentially or in parallel)
                                         │
                                         ▼
                                   result_validation_node (validates outputs, bounded retry, loop guard)
                                     ├─ [pending waves / retry] ──▶ agent_dispatcher_node
                                     └─ [complete / max limit] ───▶ response_synthesis_node ──▶ Final Response
```

### Agent Responsibilities

| Agent | File | Responsibilities & Integrations |
|---|---|---|
| **Supervisor Agent** | `multi_agent_graph.py` | Classifies complexity, selects specialized agents, triggers Planning Agent when needed, monitors completion |
| **Planning Agent** | `multi_agent_agents.py` | Decomposes complex tasks into `PlannedAgentStep`s with `depends_on` and `parallel_group` waves |
| **Research Agent** | `multi_agent_agents.py` | Uses `web_search`, `get_stock_price`, `calculator`, and safe MCP tools via `MCPConnectionManager` (permissions enforced) |
| **Document Agent** | `multi_agent_agents.py` | Reuses Feature 2 `run_self_rag` + `HybridRetrieverIndex` (no duplicate RAG pipeline), preserves PDF citations |
| **Data Analysis Agent** | `multi_agent_agents.py` | Safely parses uploaded `.csv`/`.xlsx` via `pandas`/`openpyxl`, cleans duplicates/types, computes stats & trends, generates chart specs |
| **Coding Agent** | `multi_agent_agents.py` | Explains code, performs read-only Python AST syntax checks, identifies bugs, suggests fixes (never executes arbitrary code) |
| **Response Synthesis Agent** | `multi_agent_agents.py` | Deduplicates findings, preserves citations/sources, handles partial failures honestly without inventing missing facts |

### Structured Agent Communication

Every specialized agent returns a Pydantic `AgentResult`:
- `step_id`, `agent_name`, `task_assigned`
- `status`: `Pending` | `Running` | `Completed` | `Failed` | `Partially Completed`
- `result`, `sources`, `error`, `duration_ms`, `artifacts`

Agents share **only scoped context** from their declared `depends_on` prerequisite steps.

### Task Execution Lifecycle & Safety

- `TaskExecutionManager` (`multi_agent_models.py`) tracks unique UUID `task_id`s, supervisor/agent statuses, execution history, completed/failed counts, and elapsed duration.
- **Safety & Reliability:** `MAX_AGENT_STEPS = 6`, `MAX_AGENT_EXECUTIONS = 8`, `MAX_STEP_RETRIES = 1`, `DEFAULT_AGENT_TIMEOUT_S = 35.0`, MCP permission checks (`allow` / `require_approval` / `deny`), untrusted-output framing, no arbitrary code execution, and sanitized logs without API credentials or raw user payloads.

---

## Backend & REST API Endpoints

Run the optional REST API server:
```powershell
.\venv\Scripts\uvicorn.exe mcp_api:app --host 127.0.0.1 --port 8001
```

| Operation | HTTP Endpoint (`mcp_api.py`) | Python API (`chatbot_backend.py`) |
|---|---|---|
| Start multi-agent task | `POST /agents/tasks` | `start_multi_agent_task(query, thread_id=..., run_async=False)` |
| Get task status | `GET /agents/tasks/{task_id}` | `get_multi_agent_task_status(task_id)` |
| Get agent execution history | `GET /agents/tasks/{task_id}/history` | `get_multi_agent_execution_history(task_id)` |
| Get final task result | `GET /agents/tasks/{task_id}/result` | `get_multi_agent_task_result(task_id)` |

*(MCP endpoints under `/mcp/servers` and `/mcp/tools` remain active on the same Starlette app.)*

---

## Setup & Running

1. Activate virtual environment & install dependencies:
   ```powershell
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Configure `.env` with `GROQ_API_KEY`, `ALPHA_VANTAGE_API_KEY`, and optional `LANGSMITH_*` variables.
3. Launch Streamlit UI:
   ```powershell
   .\venv\Scripts\streamlit.exe run chatbot_frontend.py
   ```

---

## Manual Testing Examples

1. **Document + Research Multi-Agent Task:** Upload a PDF in the sidebar and ask: `"Find the budget in the uploaded PDF and compare it with current market trends online."` → Supervisor delegates to `document_agent` + `research_agent`, then synthesizes with citations in the **🤖 Agent Activity Panel**.
2. **Data Analysis Agent:** Upload a `.csv` or `.xlsx` file in the sidebar and ask: `"Analyze revenue trends and show charts for this dataset."` → Generates cleaning report, summary insights, and interactive bar/line charts.
3. **Coding Agent:** Ask: `"Debug this Python function:\n```python\ndef add(a, b)\n    return a + b\n```"` → Runs static AST check and provides bug diagnosis and corrected code.
4. **Automated Tests:**
   ```powershell
   .\venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
