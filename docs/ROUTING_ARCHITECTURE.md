# Feature 1: Intelligent Agent Router Architecture

## Overview

The Multi-Utility AI Chatbot routes every user turn through a dedicated LangGraph `router_node` before executing the appropriate handler node. This avoids unnecessary LLM calls on obvious requests, isolates tools per route, validates capabilities before execution, and enforces strict loop and error guards.

## LangGraph Flow

```
START
  └─▶ router_node (pre_route_query -> structured LLM RouteDecision -> validate_and_finalize_route)
        ├─ GENERAL_CHAT     ──▶ general_chat_node ──────────────────────▶ END
        ├─ DOCUMENT_RAG     ──▶ document_rag_node ──────────────────────▶ END
        ├─ WEB_SEARCH       ──▶ web_search_node   ◀──▶ tools (max 2) ───▶ END
        ├─ CALCULATOR       ──▶ calculator_node   ◀──▶ tools (max 2) ───▶ END
        ├─ MCP_TOOL         ──▶ mcp_tool_node     ◀──▶ tools (max 2) ───▶ END
        └─ MULTI_STEP_TASK  ──▶ multi_step_node   ◀──▶ tools (max 5) ───▶ END
```

## Routing Categories

| Route | UI Indicator | Bound Capabilities |
|---|---|---|
| `GENERAL_CHAT` | 💬 General Chat | Pure LLM conversation (no tools), invalid-input handling, missing-capability fallbacks |
| `DOCUMENT_RAG` | 📄 Document RAG | Existing FAISS PDF retriever (`_get_retriever`) + grounded LLM synthesis |
| `WEB_SEARCH` | 🌐 Web Search | `web_search` (DuckDuckGo), `get_stock_price` (Alpha Vantage) |
| `CALCULATOR` | 🧮 Calculator | `calculator` (`add`, `sub`, `mul`, `div`, `pow`, `mod`) |
| `MCP_TOOL` | 🔌 MCP Tool | Relevant subset of enabled MCP server tools selected via `select_relevant_mcp_tools` |
| `MULTI_STEP_TASK` | 🔀 Multi-Step Workflow | Combined `BUILTIN_TOOLS`, connected MCP tools, and `search_uploaded_document` (if PDF indexed) |

## Routing Intelligence & Safety

1. **Fast-path pre-router (`pre_route_query`)**: Handles empty/invalid queries, smalltalk, unambiguous arithmetic, and explicit single-intent PDF queries without calling the classifier LLM.
2. **Structured-output classifier (`classify_query`)**: Uses `llm.with_structured_output(RouteDecision)` with conversation context, PDF availability, built-in tools, and discovered MCP tools.
3. **Capability guards (`validate_and_finalize_route`)**:
   - `DOCUMENT_RAG` without an indexed PDF safely falls back to `WEB_SEARCH` or `GENERAL_CHAT`.
   - `MCP_TOOL` with no connected MCP tools safely falls back to `WEB_SEARCH` or `GENERAL_CHAT`.
   - Classifier exceptions fall back to `_fallback_route`.
4. **Infinite-loop & error protection**:
   - `step_count` resets to `0` on every `router_node` turn and increments in `dynamic_tool_node`.
   - `tool_or_finish_condition` caps single-tool routes at `2` rounds and `MULTI_STEP_TASK` at `5` rounds; upon reaching the limit, `_run_tool_bound_node` invokes the LLM without tools to produce a final response.
   - `ToolNode(..., handle_tool_errors=True)` plus `try/except` in `dynamic_tool_node` catches tool crashes cleanly.

## Sanitized Logging

`record_route_trace` logs `thread_ref` (first 8 chars), `route`, `intent`, `classifier_mode`, `execution_status`, `duration_ms`, `selected_mcp_tools`, and redacted error strings (`sanitize_error_message`). API keys, tokens, and raw user text are never logged.

## Manual Testing Guide

Start the app with:
```powershell
.\venv\Scripts\streamlit.exe run chatbot_frontend.py
```

1. **General Chat**: `"Hello there!"` or `"Explain how vector embeddings work in 3 sentences"` → displays `💬 General Chat`.
2. **Document RAG**: Upload any PDF in the sidebar, then ask `"Who is the author or main topic in this PDF?"` → displays `📄 Document RAG`.
3. **Web Search**: `"What is the latest stock price of AAPL?"` or `"Search latest news about NASA Artemis"` → displays `🌐 Web Search`.
4. **Calculator**: `"What is 144 divided by 12?"` → displays `🧮 Calculator`.
5. **MCP Tool**: `"Convert 100 kilometers to miles"` or `"What time is it in Tokyo?"` → displays `🔌 MCP Tool`.
6. **Multi-Step Workflow**: With a PDF uploaded, ask `"Check the Project budget from the PDF and calculate 10 percent of it"` → displays `🔀 Multi-Step Workflow`.
