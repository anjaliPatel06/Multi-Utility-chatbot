"""Intelligent Agent Router for LangGraph Multi-Utility AI Chatbot.

Provides:
- Fast deterministic pre-routing for unambiguous single-intent or invalid queries
  (avoids unnecessary LLM calls).
- Structured-output LLM classification for nuanced, contextual, or multi-step queries.
- Capability validation and safe fallback routing (e.g., missing PDF or MCP tools).
- Relevant MCP tool discovery/filtering so only matching MCP tools are bound.
- Sanitized execution logging (never logs API keys, tokens, or raw user payloads).
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Literal, Optional, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from backend.services.reliability import invoke_llm_with_resilience

logger = logging.getLogger("multi_utility.router")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

RouteCategory = Literal[
    "GENERAL_CHAT",
    "DOCUMENT_RAG",
    "WEB_SEARCH",
    "CALCULATOR",
    "MCP_TOOL",
    "MULTI_STEP_TASK",
]

VALID_ROUTES: tuple[str, ...] = (
    "GENERAL_CHAT",
    "DOCUMENT_RAG",
    "WEB_SEARCH",
    "CALCULATOR",
    "MCP_TOOL",
    "MULTI_STEP_TASK",
)

ROUTE_DISPLAY_LABELS: Dict[str, str] = {
    "GENERAL_CHAT": "General Chat",
    "DOCUMENT_RAG": "Document RAG",
    "WEB_SEARCH": "Web Search",
    "CALCULATOR": "Calculator",
    "MCP_TOOL": "MCP Tool",
    "MULTI_STEP_TASK": "Multi-Step Workflow",
}

ROUTE_ICONS: Dict[str, str] = {
    "GENERAL_CHAT": "💬",
    "DOCUMENT_RAG": "📄",
    "WEB_SEARCH": "🌐",
    "CALCULATOR": "🧮",
    "MCP_TOOL": "🔌",
    "MULTI_STEP_TASK": "🔀",
}


class RouteDecision(BaseModel):
    """Structured output schema produced by the query classifier."""

    route: RouteCategory = Field(
        description=(
            "Execution route: GENERAL_CHAT, DOCUMENT_RAG, WEB_SEARCH, "
            "CALCULATOR, MCP_TOOL, or MULTI_STEP_TASK."
        )
    )
    intent: str = Field(
        description="Short snake_case label describing detected user intent."
    )
    reason: str = Field(
        description="Brief non-sensitive rationale for choosing this route."
    )
    relevant_mcp_tools: List[str] = Field(
        default_factory=list,
        description=(
            "Subset of available MCP tool names relevant to this query "
            "(only populated for MCP_TOOL or MULTI_STEP_TASK)."
        ),
    )
    confidence: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0.",
    )


# In-memory sanitized trace store per thread for debugging & UI/tests
_LAST_ROUTE_TRACE: Dict[str, Dict[str, Any]] = {}


def format_route_label(route: Optional[str]) -> str:
    """Return human-readable UI label for a route category."""
    key = (route or "GENERAL_CHAT").strip().upper()
    return ROUTE_DISPLAY_LABELS.get(key, "General Chat")


def format_route_badge(route: Optional[str]) -> str:
    """Return icon + label badge for UI display."""
    key = (route or "GENERAL_CHAT").strip().upper()
    icon = ROUTE_ICONS.get(key, "💬")
    label = ROUTE_DISPLAY_LABELS.get(key, "General Chat")
    return f"{icon} {label}"


def sanitize_error_message(error: Any) -> str:
    """Redact potential API keys/tokens before logging or storing an error string."""
    text = str(error or "").strip()
    if not text:
        return ""
    text = re.sub(r"(gsk_|lsv2_pt_|sk-|Bearer\s+)[A-Za-z0-9_\-]+", "[REDACTED]", text)
    text = re.sub(r"(apikey|api_key|token|secret)=[^&\s]+", r"\1=[REDACTED]", text, flags=re.IGNORECASE)
    return text[:300]


def record_route_trace(
    thread_id: str,
    *,
    route: str,
    intent: str,
    execution_status: str,
    duration_ms: float,
    classifier_mode: str = "llm",
    selected_mcp_tools: Optional[List[str]] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Store and emit a sanitized structured routing log entry."""
    safe_thread = (str(thread_id or "default"))[:8]
    safe_error = sanitize_error_message(error) if error else None
    entry: Dict[str, Any] = {
        "thread_ref": safe_thread,
        "route": route,
        "route_label": format_route_label(route),
        "intent": intent,
        "classifier_mode": classifier_mode,
        "execution_status": execution_status,
        "duration_ms": round(float(duration_ms), 2),
        "selected_mcp_tools": list(selected_mcp_tools or []),
        "error": safe_error,
    }
    _LAST_ROUTE_TRACE[str(thread_id or "default")] = entry

    log_msg = (
        f"thread={safe_thread} route={route} intent={intent} "
        f"mode={classifier_mode} status={execution_status} duration_ms={entry['duration_ms']}"
    )
    if selected_mcp_tools:
        log_msg += f" mcp_tools={selected_mcp_tools}"
    if safe_error:
        log_msg += f" error={safe_error}"
        logger.warning(log_msg)
    else:
        logger.info(log_msg)

    return entry


def get_last_route_trace(thread_id: str) -> Dict[str, Any]:
    """Return the most recent sanitized routing trace for a thread."""
    return dict(_LAST_ROUTE_TRACE.get(str(thread_id), {}))


# -------------------
# Deterministic Fast-Path Pre-Router
# -------------------
_SMALLTALK_RE = re.compile(
    r"^\s*((?:hi+|hello+|hey+)(?:\s+there)?|good\s+(morning|afternoon|evening)|"
    r"thanks?(\s+you)?|thank\s+you|bye|goodbye|ok+|okay|cool|nice|"
    r"how\s+are\s+you|who\s+are\s+you|what\s+can\s+you\s+do)\s*[!?.]*\s*$",
    re.IGNORECASE,
)

_MULTI_STEP_CONNECTOR_RE = re.compile(
    r"\b(and\s+then|after\s+that|also\s+(calculate|convert|search|save|check|summarize)|"
    r"then\s+(calculate|convert|search|save|check|summarize)|"
    r"both\s+.+\s+and)\b",
    re.IGNORECASE,
)

_PURE_MATH_RE = re.compile(
    r"^\s*(?:(?:what\s+is|calculate|compute|evaluate|solve)\s+)?"
    r"[\d\.\(\)\s]+(?:\s*[\+\-\*\/\^%]\s*[\d\.\(\)\s]+)+\s*\??\s*$",
    re.IGNORECASE,
)

_EXPLICIT_CALC_RE = re.compile(
    r"^\s*(?:calculate|compute|what\s+is)\s+"
    r"\d+(?:\.\d+)?\s+(?:plus|minus|times|multiplied\s+by|divided\s+by|mod|modulo)\s+"
    r"\d+(?:\.\d+)?\s*\??\s*$",
    re.IGNORECASE,
)

_EXPLICIT_DOC_RE = re.compile(
    r"\b(uploaded\s+(pdf|doc|document|file)|this\s+(pdf|document)|"
    r"from\s+the\s+(pdf|doc|document)|in\s+the\s+(pdf|doc|document)|"
    r"summarize\s+(the\s+)?(pdf|document|file))\b",
    re.IGNORECASE,
)

_NON_DOC_SIGNALS_RE = re.compile(
    r"\b(stock\s+price|ticker|news|weather|convert|celsius|fahrenheit|timezone|"
    r"time\s+in|save\s+a?\s*note|wikipedia|calculate|plus|minus|multiplied|divided)\b",
    re.IGNORECASE,
)

_MCP_TOOL_KEYWORD_HINTS: Dict[str, tuple[str, ...]] = {
    "get_current_datetime": ("time", "date", "today", "day of week", "timezone", "clock", "utc", "ist", "jst"),
    "convert_units": ("convert", "celsius", "fahrenheit", "kelvin", "km", "kilometer", "mile", "miles", "kg", "pound", "lb", "gram", "mb", "gb", "tb", "feet", "inch", "meter"),
    "save_note": ("save note", "save a note", "remember this", "jot down", "add note", "create note", "note titled"),
    "list_or_search_notes": ("read note", "my notes", "saved notes", "list notes", "search notes", "find note", "show notes"),
    "delete_note": ("delete note", "remove note", "clear note"),
    "fetch_wikipedia_summary": ("wikipedia", "wiki", "encyclopedia"),
    "get_me": ("github", "my profile", "my username", "my github", "who am i"),
    "search_repositories": ("github", "repository", "repositories", "repos", "github repo"),
    "get_file_contents": ("github", "repository file", "readme", "file contents", "files in"),
    "list_branches": ("github", "branch", "branches"),
    "list_commits": ("github", "commit", "commits"),
    "search_code": ("github", "search code"),
    "list_issues": ("github", "github issue", "list issues", "open issues"),
    "issue_read": ("github", "github issue", "read issue"),
    "search_issues": ("github", "search issues"),
    "list_pull_requests": ("github", "pull request", "pull requests", "open prs"),
    "pull_request_read": ("github", "pull request"),
    "search_pull_requests": ("github", "search pull request"),
    "list_commits": ("github", "commits", "commit history"),
    "get_commit": ("github", "commit details"),
    "search_commits": ("github", "search commits"),
    "list_branches": ("github", "branches", "branch list"),
    "list_releases": ("github", "releases", "release notes"),
    "get_latest_release": ("github", "latest release"),
    "search_code": ("github", "search code"),
}


def select_relevant_mcp_tools(
    query: str,
    mcp_tools: Sequence[BaseTool],
    suggested_names: Optional[Sequence[str]] = None,
) -> List[BaseTool]:
    """Discover and return only the MCP tools relevant to the user query."""
    if not mcp_tools:
        return []

    by_name: Dict[str, BaseTool] = {t.name: t for t in mcp_tools}
    selected: List[BaseTool] = []
    seen: set[str] = set()

    # 1. Trust valid names suggested by the structured classifier first
    if suggested_names:
        for name in suggested_names:
            if name in by_name and name not in seen:
                selected.append(by_name[name])
                seen.add(name)

    # 2. Match known keyword hints & dynamic token overlap against tool name/description
    lower_q = (query or "").lower()
    query_tokens = {tok for tok in re.findall(r"[a-z0-9_]{3,}", lower_q)}

    for tool_obj in mcp_tools:
        if tool_obj.name in seen:
            continue
        hints = _MCP_TOOL_KEYWORD_HINTS.get(tool_obj.name, ())
        if any(h in lower_q for h in hints):
            selected.append(tool_obj)
            seen.add(tool_obj.name)
            continue

        # Dynamic overlap for any user-added external MCP servers
        tool_text = f"{tool_obj.name.replace('_', ' ')} {tool_obj.description or ''}".lower()
        tool_tokens = {tok for tok in re.findall(r"[a-z0-9_]{4,}", tool_text)}
        if len(query_tokens & tool_tokens) >= 2:
            selected.append(tool_obj)
            seen.add(tool_obj.name)

    # 3. Fallback: if MCP_TOOL was chosen but no specific subset matched, expose available MCP tools
    if not selected:
        return list(mcp_tools)
    return selected


_DATA_ANALYSIS_RE = re.compile(
    r"\b(csv|excel|xlsx|dataset|dataframe|spreadsheet|trend|chart|plot|"
    r"statistics|correlation|summary\s+stats|columns?|rows?|"
    r"highest|lowest|max(?:imum)?|min(?:imum)?|top\s+\d+|bottom\s+\d+|"
    r"average|mean|median|sum|total|count|salary|salaries|employees?|"
    r"revenue|sales|profit|department|breakdown|distribution|filter|sort|rank)\b",
    re.IGNORECASE,
)

_CODING_TASK_RE = re.compile(
    r"(```|explain\s+this\s+code|debug\s+this|find\s+(the\s+)?bugs?|"
    r"fix\s+this\s+(code|error|traceback)|refactor\s+this)",
    re.IGNORECASE,
)

_PERSONAL_MEMORY_RE = re.compile(
    r"\b("
    r"what\s+is\s+my\s+(?:main\s+|primary\s+)?(?:project|stack|tech\s+stack|goal|role|name|preference)|"
    r"what\s+(?:are\s+)?my\s+(?:preferences|goals|instructions|technologies|skills|projects)|"
    r"which\s+technologies\s+(?:does\s+it|do\s+i)\s+use|"
    r"what\s+(?:technologies|tech\s+stack|framework|language)s?\s+do\s+i\s+use|"
    r"who\s+am\s+i|what\s+did\s+i\s+tell\s+you|remember\s+about\s+me|"
    r"my\s+main\s+project"
    r")\b",
    re.IGNORECASE,
)

_EMAIL_SEND_RE = re.compile(
    r"(?:\b("
    r"send\s+(?:(?:an?|this|that|the|my|drafted)\s+)*(?:e-?mail|mail)|"
    r"prepare\s+(?:an?\s+)?(?:e-?mail|mail).*?\bsend\b|"
    r"compose\s+(?:and\s+send\s+)?(?:an?\s+)?(?:e-?mail|mail)|"
    r"(?:e-?mail|mail)\s+(?:it|this|that|.+?)\bto\b"
    r")\b"
    r"|\b(?:send|mail|e-?mail)\s+(?:it|this|that)\s+to\s+[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+"
    r"|\b(?:draft|write|compose|prepare|send|e-?mail|mail)\b[^@\n]{0,120}[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+)",
    re.IGNORECASE | re.DOTALL,
)

_GITHUB_INTENT_RE = re.compile(
    r"\b(github|repositor(?:y|ies)|github\s+repos?|pull\s+requests?)\b",
    re.IGNORECASE,
)

_MCP_INVENTORY_RE = re.compile(
    r"\b("
    r"(?:list|show|give|tell|describe|explain|what\s+are|which|check|inspect|display)"
    r"(?:\s+(?:me|all|the|your|of|available|connected|active|registered|enabled|configured|discovered|existing|current))*"
    r"\s+mcp\s+(?:tools?|servers?|capabilities|integrations?)|"
    r"(?:what|which)\s+mcp\s+(?:tools?|servers?|capabilities|integrations?)\s+(?:are|do\s+you\s+have)|"
    r"mcp\s+(?:server|connection|tool)\s+(?:status|list|inventory)"
    r")\b",
    re.IGNORECASE,
)


def _find_email_mcp_tools(mcp_tools: Sequence[BaseTool]) -> List[BaseTool]:
    send_matches: List[BaseTool] = []
    other_matches: List[BaseTool] = []
    for t in mcp_tools:
        name_l = t.name.lower()
        hay = f"{name_l} {(t.description or '').lower()}"
        if any(tok in name_l for tok in ("send_email", "send_mail", "compose_email", "draft_email", "gmail_send")) or (
            "send" in hay and "email" in hay and "check_" not in name_l
        ):
            send_matches.append(t)
        elif any(tok in hay for tok in ("email", "smtp", "gmail")):
            other_matches.append(t)
    return send_matches or other_matches


def pre_route_query(
    query: str,
    *,
    has_document: bool,
    mcp_tools: Sequence[BaseTool],
    has_dataset: bool = False,
) -> Optional[Dict[str, Any]]:
    """Fast deterministic router for unambiguous cases to avoid unnecessary LLM calls."""
    cleaned = (query or "").strip()

    # Invalid / empty / punctuation-only queries
    if not cleaned or not re.search(r"[a-zA-Z0-9]", cleaned):
        return {
            "route": "GENERAL_CHAT",
            "intent": "invalid_or_empty_query",
            "reason": "Query is empty or has no alphanumeric content.",
            "relevant_mcp_tools": [],
            "classifier_mode": "heuristic",
        }

    # Explicit MCP server / tool inventory queries must report live registry state accurately
    if _MCP_INVENTORY_RE.search(cleaned):
        return {
            "route": "GENERAL_CHAT",
            "intent": "mcp_inventory_query",
            "reason": "User asked to list connected MCP servers and discovered tools.",
            "relevant_mcp_tools": [],
            "classifier_mode": "heuristic",
        }

    # Email action requests: route to MCP_TOOL only if a real email MCP tool exists; otherwise report missing integration
    if _EMAIL_SEND_RE.search(cleaned):
        email_tools = _find_email_mcp_tools(mcp_tools)
        if email_tools:
            return {
                "route": "MCP_TOOL",
                "intent": "email_action_hitl",
                "reason": "Sensitive email action routed to MCP workflow with mandatory HITL verification.",
                "relevant_mcp_tools": [t.name for t in email_tools],
                "classifier_mode": "heuristic",
            }
        return {
            "route": "GENERAL_CHAT",
            "intent": "missing_email_mcp_integration",
            "reason": "No email MCP server or email-sending tool is currently configured or connected.",
            "relevant_mcp_tools": [],
            "classifier_mode": "heuristic",
        }

    # Unambiguous single-intent GitHub MCP queries (even when a PDF/CSV is attached)
    if (
        _GITHUB_INTENT_RE.search(cleaned)
        and not _MULTI_STEP_CONNECTOR_RE.search(cleaned)
        and not (has_document and _EXPLICIT_DOC_RE.search(cleaned))
        and mcp_tools
    ):
        gh_tools = select_relevant_mcp_tools(cleaned, mcp_tools) or [
            t for t in mcp_tools
            if any(
                k in t.name.lower() or k in (t.description or "").lower()
                for k in ("github", "repositor", "get_me", "commit", "branch")
            )
        ][:6]
        if gh_tools:
            return {
                "route": "MCP_TOOL",
                "intent": "github_mcp_query",
                "reason": "GitHub query routed directly to connected GitHub MCP tools.",
                "relevant_mcp_tools": [t.name for t in gh_tools],
                "classifier_mode": "heuristic",
            }

    # Personal memory queries should NOT route to Document RAG unless the user explicitly mentions the PDF
    if (
        _PERSONAL_MEMORY_RE.search(cleaned)
        and not _EXPLICIT_DOC_RE.search(cleaned)
        and not _NON_DOC_SIGNALS_RE.search(cleaned)
    ):
        return {
            "route": "GENERAL_CHAT",
            "intent": "personal_memory_qa",
            "reason": "Question asks about user's personal saved profile/project rather than uploaded PDFs.",
            "relevant_mcp_tools": [],
            "classifier_mode": "heuristic",
        }

    # Route uploaded CSV/Excel data analysis queries to Multi-Agent workflow
    if has_dataset and _DATA_ANALYSIS_RE.search(cleaned):
        return {
            "route": "MULTI_STEP_TASK",
            "intent": "data_analysis_multi_agent",
            "reason": "Tabular dataset analysis handled by multi-agent Data Analysis workflow.",
            "relevant_mcp_tools": [],
            "classifier_mode": "heuristic",
        }

    # Route explicit code debugging/review tasks to Multi-Agent Coding Agent
    if _CODING_TASK_RE.search(cleaned):
        return {
            "route": "MULTI_STEP_TASK",
            "intent": "coding_agent_task",
            "reason": "Code debugging/explanation handled by multi-agent Coding Agent.",
            "relevant_mcp_tools": [],
            "classifier_mode": "heuristic",
        }

    # Never short-circuit multi-step prompts to a single-tool fast path
    if _MULTI_STEP_CONNECTOR_RE.search(cleaned):
        return None

    # Simple conversational greeting / smalltalk
    if _SMALLTALK_RE.match(cleaned):
        return {
            "route": "GENERAL_CHAT",
            "intent": "greeting_or_smalltalk",
            "reason": "Simple conversational greeting or acknowledgment.",
            "relevant_mcp_tools": [],
            "classifier_mode": "heuristic",
        }

    # Pure single arithmetic query
    if _PURE_MATH_RE.match(cleaned) or _EXPLICIT_CALC_RE.match(cleaned):
        return {
            "route": "CALCULATOR",
            "intent": "arithmetic_calculation",
            "reason": "Unambiguous arithmetic expression.",
            "relevant_mcp_tools": [],
            "classifier_mode": "heuristic",
        }

    # Unambiguous single-intent PDF query when document is available
    if has_document and _EXPLICIT_DOC_RE.search(cleaned) and not _NON_DOC_SIGNALS_RE.search(cleaned):
        return {
            "route": "DOCUMENT_RAG",
            "intent": "document_qa",
            "reason": "Explicit question about the uploaded PDF document.",
            "relevant_mcp_tools": [],
            "classifier_mode": "heuristic",
        }

    return None


def _summarize_recent_context(messages: Sequence[BaseMessage], max_turns: int = 4) -> str:
    """Build a compact conversation context snippet (excluding raw tool payloads)."""
    snippets: List[str] = []
    for msg in messages[-(max_turns * 2 + 1) : -1]:
        if isinstance(msg, HumanMessage):
            text = str(msg.content or "").strip().replace("\n", " ")
            if text:
                snippets.append(f"User: {text[:160]}")
        elif isinstance(msg, AIMessage):
            text = str(msg.content or "").strip().replace("\n", " ")
            if text:
                snippets.append(f"Assistant: {text[:160]}")
    return "\n".join(snippets[-max_turns:]) if snippets else "No prior conversation context."


def _fallback_route(
    query: str,
    *,
    has_document: bool,
    mcp_tools: Sequence[BaseTool],
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic fallback route if LLM classification fails or capabilities are missing."""
    lower = (query or "").lower()
    if re.search(r"\b(calculate|plus|minus|multiply|divide|\d+\s*[\+\-\*\/]\s*\d+)\b", lower):
        route = "CALCULATOR"
        intent = "fallback_calculation"
    elif has_document and _EXPLICIT_DOC_RE.search(lower):
        route = "DOCUMENT_RAG"
        intent = "fallback_document_qa"
    elif mcp_tools and any(
        any(h in lower for h in hints) for hints in _MCP_TOOL_KEYWORD_HINTS.values()
    ):
        route = "MCP_TOOL"
        intent = "fallback_mcp_tool"
    elif re.search(r"\b(news|latest|today|weather|stock|price|search)\b", lower):
        route = "WEB_SEARCH"
        intent = "fallback_web_search"
    else:
        route = "GENERAL_CHAT"
        intent = "fallback_general_chat"

    selected_mcp = (
        [t.name for t in select_relevant_mcp_tools(query, mcp_tools)]
        if route == "MCP_TOOL"
        else []
    )
    return {
        "route": route,
        "intent": intent,
        "reason": "Fallback routing applied.",
        "relevant_mcp_tools": selected_mcp,
        "classifier_mode": "fallback",
        "error": sanitize_error_message(error) if error else None,
    }


def validate_and_finalize_route(
    decision: Dict[str, Any],
    *,
    query: str,
    has_document: bool,
    mcp_tools: Sequence[BaseTool],
) -> Dict[str, Any]:
    """Verify required capabilities exist for the chosen route; downgrade safely if missing."""
    route = str(decision.get("route", "GENERAL_CHAT")).upper()
    if route not in VALID_ROUTES:
        route = "GENERAL_CHAT"

    intent = str(decision.get("intent") or "general_query")
    reason = str(decision.get("reason") or "")
    classifier_mode = str(decision.get("classifier_mode") or "llm")
    status = "routed"
    error = decision.get("error")

    # Guard: DOCUMENT_RAG requires an indexed document
    if route == "DOCUMENT_RAG" and not has_document:
        lower = (query or "").lower()
        if re.search(r"\b(latest|news|current|today|online|search)\b", lower):
            route = "WEB_SEARCH"
            intent = "document_missing_web_fallback"
        else:
            route = "GENERAL_CHAT"
            intent = "document_missing_fallback"
        status = "fallback"
        reason = "No PDF document is indexed for this chat thread."

    # Guard: MCP_TOOL requires at least one connected MCP tool
    selected_mcp_names: List[str] = []
    if route == "MCP_TOOL":
        if not mcp_tools:
            lower = (query or "").lower()
            route = "WEB_SEARCH" if re.search(r"\b(wiki|who|what|latest|news|time|date)\b", lower) else "GENERAL_CHAT"
            intent = "missing_mcp_tools_fallback"
            status = "fallback"
            reason = "No MCP tools are currently connected."
        elif intent == "email_action_hitl" and decision.get("relevant_mcp_tools"):
            preferred_set = set(decision.get("relevant_mcp_tools") or [])
            selected_mcp_names = [t.name for t in mcp_tools if t.name in preferred_set]
            if not selected_mcp_names:
                relevant = select_relevant_mcp_tools(
                    query, mcp_tools, decision.get("relevant_mcp_tools")
                )
                selected_mcp_names = [t.name for t in relevant]
        else:
            relevant = select_relevant_mcp_tools(
                query, mcp_tools, decision.get("relevant_mcp_tools")
            )
            selected_mcp_names = [t.name for t in relevant]
    elif route == "MULTI_STEP_TASK" and mcp_tools:
        relevant = select_relevant_mcp_tools(
            query, mcp_tools, decision.get("relevant_mcp_tools")
        )
        selected_mcp_names = [t.name for t in relevant]

    return {
        "route": route,
        "intent": intent,
        "reason": reason,
        "relevant_mcp_tools": selected_mcp_names,
        "classifier_mode": classifier_mode,
        "execution_status": status,
        "error": error,
    }


def classify_query(
    query: str,
    *,
    messages: Sequence[BaseMessage],
    has_document: bool,
    doc_filename: Optional[str],
    mcp_tools: Sequence[BaseTool],
    llm: Any,
    has_dataset: bool = False,
    dataset_filename: Optional[str] = None,
    fallback_llms: Sequence[Any] = (),
) -> Dict[str, Any]:
    """Classify a user query into one of the 6 execution routes."""
    start = time.perf_counter()

    # 1. Fast deterministic pre-router (avoids unnecessary LLM calls)
    pre_decision = pre_route_query(
        query,
        has_document=has_document,
        mcp_tools=mcp_tools,
        has_dataset=has_dataset,
    )
    if pre_decision is not None:
        final = validate_and_finalize_route(
            pre_decision,
            query=query,
            has_document=has_document,
            mcp_tools=mcp_tools,
        )
        final["duration_ms"] = round((time.perf_counter() - start) * 1000.0, 2)
        return final

    # 2. Structured-output LLM classification
    mcp_catalog_text = (
        "\n".join(f"  - {t.name}: {t.description}" for t in mcp_tools)
        if mcp_tools
        else "  - None currently connected"
    )
    doc_info = (
        f"Indexed PDF available: '{doc_filename or 'uploaded.pdf'}'"
        if has_document
        else "No PDF uploaded in this thread."
    )
    dataset_info = (
        f"Uploaded CSV/Excel dataset available: '{dataset_filename or 'dataset.csv'}'"
        if has_dataset
        else "No CSV/Excel dataset uploaded."
    )
    context_text = _summarize_recent_context(messages)

    classifier_system = SystemMessage(
        content=f"""You are an intelligent query router for a Multi-Utility AI Assistant.
Classify the user's latest query into EXACTLY ONE route category:

1. GENERAL_CHAT: Normal conversation, conceptual explanations, questions about the user's own saved personal profile/projects/preferences ('my main project', 'what stack do I use'), writing, reasoning, or follow-ups needing no external tools or uploaded PDF.
2. DOCUMENT_RAG: Questions specifically about the uploaded PDF document. Only choose if an indexed PDF is available AND the user is asking about that document rather than their personal saved profile.
3. WEB_SEARCH: Current events, latest news, live internet information, weather, or stock market quotes (`web_search`, `get_stock_price`).
4. CALCULATOR: Pure mathematical/arithmetic calculations (`calculator`).
5. MCP_TOOL: Queries specifically suited for an available MCP tool (e.g., current time/date/timezone, unit conversions, saving/reading/deleting notes, Wikipedia summaries, or external MCP server tools). Populate `relevant_mcp_tools` with ONLY the relevant MCP tool name(s).
6. MULTI_STEP_TASK: Complex requests requiring multi-agent collaboration (combining PDF + research/math, ANY question about an uploaded CSV/Excel dataset including highest/lowest/average/employee/salary queries, code debugging/explanation, or 2+ tools/steps).

CURRENT ENVIRONMENT:
- Document status: {doc_info}
- Dataset status: {dataset_info}
- Built-in tools: calculator, web_search, get_stock_price
- Available MCP tools:
{mcp_catalog_text}

RECENT CONVERSATION CONTEXT:
{context_text}"""
    )

    try:
        def _classify_invoke(target_llm: Any) -> RouteDecision:
            structured_llm = target_llm.with_structured_output(RouteDecision)
            return structured_llm.invoke([classifier_system, HumanMessage(content=query)])

        decision: RouteDecision = invoke_llm_with_resilience(
            _classify_invoke,
            primary_llm=llm,
            fallback_llms=fallback_llms,
            service_name="llm_groq_router",
            is_idempotent=True,
            max_attempts=2,
        )
        raw_decision = {
            "route": decision.route,
            "intent": decision.intent,
            "reason": decision.reason,
            "relevant_mcp_tools": list(decision.relevant_mcp_tools or []),
            "classifier_mode": "llm",
        }
    except Exception as exc:
        raw_decision = _fallback_route(
            query,
            has_document=has_document,
            mcp_tools=mcp_tools,
            error=f"Classifier error: {exc}",
        )

    final = validate_and_finalize_route(
        raw_decision,
        query=query,
        has_document=has_document,
        mcp_tools=mcp_tools,
    )
    final["duration_ms"] = round((time.perf_counter() - start) * 1000.0, 2)
    return final
