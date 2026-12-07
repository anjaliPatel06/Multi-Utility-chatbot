# Feature 3: Dynamic MCP Server Integration & Tool Discovery

## 1. Architecture Overview

Feature 3 introduces a centralized `MCPConnectionManager` (`mcp_manager.py`), a 6-node LangGraph MCP execution subgraph (`mcp_graph.py`), REST management endpoints (`mcp_api.py`), and live server/tool management controls in `chatbot_frontend.py`, while reusing the built-in `FastMCP` server (`mcp_server.py`) and Feature 1 Intelligent Agent Router (`router.py`).

```
router_node (MCP_TOOL)
  └─▶ mcp_tool_node ──▶ MCPWorkflow:
        mcp_discovery_node
          └─▶ mcp_selection_node (LLM selects tool + args)
                └─▶ mcp_validation_node (connection, permission, JSON schema)
                      ├─ [invalid args, retry <= 1] ──▶ mcp_selection_node
                      ├─ [valid] ──▶ mcp_execution_node (MCPConnectionManager.execute_tool)
                      │                 └─▶ mcp_result_processing_node (sanitized untrusted output)
                      │                       └─▶ mcp_final_response_node ─▶ END
                      └─ [blocked / disconnected / error] ─▶ mcp_final_response_node ─▶ END
```

## 2. Configuring & Adding MCP Servers

Server configurations live in `mcp_servers.json` (or can be registered dynamically via the Streamlit sidebar or `POST /mcp/servers`).

Supported transports:
- `stdio` (`command`, `args`, optional `cwd` and `env`)
- `http` / `streamable_http` / `streamable-http` (`url`, optional `headers`)
- `sse` (`url`, optional `headers`)
- `websocket` (`url`, optional `headers`)

### Example `mcp_servers.json`

```json
{
  "servers": {
    "utility_mcp": {
      "server_name": "Built-in Utility MCP",
      "enabled": true,
      "transport": "stdio",
      "command": "python",
      "args": ["mcp_server.py"],
      "description": "Built-in MCP server (date/time, unit converter, persistent notes, Wikipedia summary)",
      "tool_permissions": {
        "delete_note": "require_approval"
      }
    },
    "custom_remote_mcp": {
      "server_name": "Remote Streamable HTTP MCP",
      "enabled": false,
      "transport": "http",
      "url": "https://your-mcp-server.example.com/mcp",
      "headers": {
        "Authorization": "Bearer ${REMOTE_MCP_TOKEN}"
      },
      "tool_permissions": {}
    }
  },
  "tool_permissions": {}
}
```

## 3. Environment Variables

Store sensitive values in `.env` and reference them using `${VAR_NAME}` placeholders inside `mcp_servers.json` headers or `env` blocks—raw secrets are never written back to config or returned in API/UI listings.

- `GROQ_API_KEY` — Groq LLM API key
- `ALPHA_VANTAGE_API_KEY` — Stock price tool key
- `LANGSMITH_API_KEY` — Optional LangSmith tracing key
- Any custom `${...}` token variables referenced by your external MCP servers

## 4. Dynamic Tool Discovery, Security & Permissions

- **Discovery:** On `connect_server` or `refresh_all_tools`, `MultiServerMCPClient` fetches each server's tool definitions, descriptions, and JSON `inputSchema`, storing `MCPToolMetadata` in the registry and converting each tool into a validated LangChain `StructuredTool`.
- **Duplicate Prevention:** Duplicate `server_id` registrations are rejected unless `overwrite=True`. Colliding tool names across servers are automatically namespaced (`<server_id>__<tool_name>`). Disconnecting a server immediately removes its tools from the active registry.
- **Security Controls:**
  - `validate_server_config` rejects disallowed shell interpreters (`cmd`, `powershell`, `bash`, `sh`) and shell metacharacters (`&&`, `||`, `;`, `|`, `` ` ``, `$(`).
  - `validate_tool_call` enforces per-tool permissions (`allow`, `require_approval`, `deny`) and validates arguments with `jsonschema.validate`.
  - `sanitize_mcp_output` redacts secrets and neutralizes prompt-injection directives, wrapping outputs inside `<<<UNTRUSTED_MCP_OUTPUT>>>` delimiters before LLM synthesis.

## 5. API Reference (`mcp_api.py` & `chatbot_backend.py`)

Run the optional REST API server with:
```powershell
.\venv\Scripts\uvicorn.exe mcp_api:app --host 127.0.0.1 --port 8001
```

| Operation | HTTP Endpoint (`mcp_api.py`) | Python Backend API (`chatbot_backend.py`) |
|---|---|---|
| Register MCP server | `POST /mcp/servers` | `register_mcp_server(server_id, config, connect_now=True)` |
| Connect server | `POST /mcp/servers/{server_id}/connect` | `connect_mcp_server(server_id, force_reconnect=False)` |
| Disconnect server | `POST /mcp/servers/{server_id}/disconnect` | `disconnect_mcp_server(server_id)` |
| Remove server | `DELETE /mcp/servers/{server_id}` | `remove_mcp_server(server_id)` |
| List servers | `GET /mcp/servers` | `list_mcp_servers()` |
| Discover server tools | `GET /mcp/servers/{server_id}/tools` | `discover_mcp_server_tools(server_id)` |
| Refresh all tools | `POST /mcp/tools/refresh` | `refresh_mcp_tools()` |
| List discovered tools | `GET /mcp/tools` | `list_discovered_mcp_tools()` |
| Execute an MCP tool | `POST /mcp/tools/execute` | `execute_mcp_tool(tool_name, arguments, approved=False)` |

## 6. Testing Feature 3

- **Automated unit & API tests:**
  ```powershell
  .\venv\Scripts\python.exe -m unittest discover -s tests -v
  ```
- **Manual UI testing (`.\venv\Scripts\streamlit.exe run chatbot_frontend.py`):**
  1. Open **🔌 Connected Tools & MCP** and **⚙️ Manage MCP Servers** in the sidebar to inspect server status, discovered tools, and Connect / Disconnect / Reconnect / Refresh controls.
  2. Ask `"Convert 100 kilometers to miles"` → executes `convert_units` on `utility_mcp` and shows MCP Server, Tool, Status, and Result Summary.
  3. Ask `"Save a note titled Demo with content MCP test"` then `"Delete my note titled Demo"` → `delete_note` triggers the `require_approval` security gate with an **Approve & Execute** button.
