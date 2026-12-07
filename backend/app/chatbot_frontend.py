
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

import json
import os
import uuid

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
import pandas as pd
import streamlit as st

from backend.app.chatbot_backend import (
    AVAILABLE_GROQ_MODELS,
    DEFAULT_MODEL,
    MEMORY_CATEGORIES,
    acknowledge_monitoring_alert,
    add_user_memory,
    auth_manager,
    authenticate_ui_user,
    chatbot,
    clear_user_memories,
    connect_mcp_server,
    create_database_backup,
    delete_user_memory,
    disconnect_mcp_server,
    execute_mcp_tool,
    format_route_badge,
    get_agent_monitoring_stats,
    get_approval_audit_history,
    get_langsmith_status,
    get_llm_usage_stats,
    get_monitored_execution_detail,
    get_monitoring_overview,
    get_pending_thread_interrupt,
    get_security_audit_logs,
    get_tool_catalog,
    get_tool_monitoring_stats,
    get_tool_source,
    ingest_pdf,
    ingest_tabular_file,
    list_agent_eval_runs,
    list_mcp_servers,
    list_monitored_executions,
    list_monitoring_alerts,
    list_rag_eval_runs,
    list_user_approvals,
    list_user_memories,
    process_hitl_decision,
    refresh_mcp_tools,
    register_mcp_server,
    register_thread_for_user,
    register_ui_user,
    remove_mcp_server,
    retrieve_all_threads,
    retrieve_user_threads,
    run_agent_eval_suite,
    run_rag_eval_suite,
    thread_dataset_metadata,
    thread_document_metadata,
    update_user_memory,
)
from backend.services.reliability import CIRCUIT_BREAKERS, RATE_LIMITER
from backend.services.security import sanitize_model_output

st.set_page_config(page_title="Multi-Utility AI Chatbot", page_icon="🤖", layout="wide")


# =========================== Utilities ===========================
def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    tid = str(thread_id)
    if tid not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(tid)


def reset_chat() -> None:
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id: str) -> list[dict]:
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    raw_messages = state.values.get("messages", [])

    history: list[dict] = []
    pending_tools: list[dict] = []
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
                    "content": content,
                    "tools": list(pending_tools),
                }
            )
            pending_tools = []
    return history


def _format_tool_badge(tool_name: str) -> str:
    src = get_tool_source(tool_name)
    cat = src.get("category", "builtin")
    icon = "📄" if cat == "rag" else ("🔌" if cat == "mcp" else "🛠️")
    return f"{icon} {src.get('label', 'Tool')} → `{tool_name}`"


# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()
else:
    st.session_state["thread_id"] = str(st.session_state["thread_id"])

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

if "ingested_datasets" not in st.session_state:
    st.session_state["ingested_datasets"] = {}

if "selected_model" not in st.session_state:
    st.session_state["selected_model"] = (
        DEFAULT_MODEL if DEFAULT_MODEL in AVAILABLE_GROQ_MODELS else AVAILABLE_GROQ_MODELS[0]
    )

if "approved_mcp_tools" not in st.session_state:
    st.session_state["approved_mcp_tools"] = []

if "pending_user_prompt" not in st.session_state:
    st.session_state["pending_user_prompt"] = None

if "user_id" not in st.session_state:
    st.session_state["user_id"] = "default_user"

if "memory_enabled" not in st.session_state:
    st.session_state["memory_enabled"] = True

if "editing_memory_id" not in st.session_state:
    st.session_state["editing_memory_id"] = None

if "active_view" not in st.session_state:
    st.session_state["active_view"] = "chat"

if "auth_session" not in st.session_state:
    st.session_state["auth_session"] = None

# Verify active session token via backend (never trust raw session state or profile inputs)
_verified_claims = None
_sess_obj = st.session_state.get("auth_session")
if isinstance(_sess_obj, dict) and _sess_obj.get("access_token"):
    try:
        _verified_claims = auth_manager.verify_access_token(str(_sess_obj["access_token"]))
        st.session_state["user_id"] = _verified_claims["user_id"]
    except PermissionError:
        st.session_state["auth_session"] = None
        st.session_state["user_id"] = "default_user"
        _verified_claims = None

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
if thread_key not in st.session_state["ingested_docs"]:
    persisted_meta = thread_document_metadata(thread_key)
    st.session_state["ingested_docs"][thread_key] = (
        {persisted_meta["filename"]: persisted_meta} if persisted_meta else {}
    )

thread_docs = st.session_state["ingested_docs"][thread_key]
if thread_key not in st.session_state["ingested_datasets"]:
    persisted_ds = thread_dataset_metadata(thread_key)
    st.session_state["ingested_datasets"][thread_key] = (
        {persisted_ds["filename"]: persisted_ds} if persisted_ds else {}
    )
thread_datasets = st.session_state["ingested_datasets"][thread_key]
threads = st.session_state["chat_threads"][::-1]
selected_thread = None

# ============================ Sidebar ============================
st.sidebar.title("🤖 Multi-Utility Chatbot")
st.sidebar.caption(f"Thread: `{thread_key[:8]}…`")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

st.session_state["selected_model"] = st.sidebar.selectbox(
    "Groq Model",
    options=AVAILABLE_GROQ_MODELS,
    index=AVAILABLE_GROQ_MODELS.index(st.session_state["selected_model"])
    if st.session_state["selected_model"] in AVAILABLE_GROQ_MODELS
    else 0,
)

# --- Authentication & Account Section (Feature 8) ---
st.sidebar.divider()
st.sidebar.subheader("🔐 Account & Access Control")
if _verified_claims is not None:
    active_user_id = _verified_claims["user_id"]
    _active_role = _verified_claims["role"]
    st.sidebar.success(f"Signed in as `{active_user_id}` (`{_active_role}`)")
    if st.sidebar.button("🚪 Sign Out", key="auth-logout-btn", use_container_width=True):
        _sess = st.session_state.get("auth_session") or {}
        auth_manager.revoke_session(
            access_token=_sess.get("access_token"),
            refresh_token=_sess.get("refresh_token"),
            reason="ui_logout",
        )
        st.session_state["auth_session"] = None
        st.session_state["user_id"] = "default_user"
        st.session_state["active_view"] = "chat"
        st.rerun()
else:
    _active_role = "user"
    with st.sidebar.expander("Sign In / Register", expanded=False):
        with st.form("auth-login-form", clear_on_submit=True):
            login_user = st.text_input("Username", key="auth-login-username")
            login_pass = st.text_input("Password", type="password", key="auth-login-password")
            lc1, lc2 = st.columns(2)
            do_login = lc1.form_submit_button("Sign In", use_container_width=True)
            do_reg = lc2.form_submit_button("Register", use_container_width=True)
            if do_login and login_user.strip() and login_pass:
                try:
                    pair = authenticate_ui_user(login_user.strip(), login_pass)
                    st.session_state["auth_session"] = pair
                    st.session_state["user_id"] = pair["user_id"]
                    st.rerun()
                except Exception as exc:
                    st.error(f"Sign in failed: {exc}")
            elif do_reg and login_user.strip() and login_pass:
                try:
                    register_ui_user(login_user.strip(), login_pass)
                    st.success("Account registered. You can now sign in.")
                except Exception as exc:
                    st.error(f"Registration failed: {exc}")

    # Standard local workspace profile selector (explicitly blocked from claiming admin)
    user_id_input = st.sidebar.text_input(
        "Workspace User ID (non-admin)",
        value=st.session_state["user_id"],
        key="sidebar-user-id-input",
        help="Memories are isolated per User Profile ID. Admin role requires signed authentication above.",
    ).strip()
    if user_id_input.lower() == "admin":
        st.sidebar.warning("Admin role cannot be claimed without password authentication.")
        user_id_input = "default_user"
    st.session_state["user_id"] = user_id_input or "default_user"
    active_user_id = st.session_state["user_id"]


# --- Long-Term Memory Section (Feature 5) ---
st.sidebar.divider()
st.sidebar.subheader("🧠 Long-Term Memory")


def _is_ui_admin(_user_id: str = "") -> bool:
    return _verified_claims is not None and _verified_claims.get("role") == "admin"


st.session_state["memory_enabled"] = st.sidebar.toggle(
    "Enable Long-Term Memory",
    value=bool(st.session_state["memory_enabled"]),
    key="sidebar-memory-toggle",
)

all_user_memories = list_user_memories(active_user_id)
role_badge = "Admin (Verified)" if _is_ui_admin(active_user_id) else "User"
st.sidebar.caption(
    f"Status: **{'Active' if st.session_state['memory_enabled'] else 'Paused'}** · "
    f"User: `{active_user_id}` (`{role_badge}`) · Saved: `{len(all_user_memories)}`"
)

with st.sidebar.expander(f"🗂️ Memory Manager ({len(all_user_memories)})", expanded=False):
    mem_search = st.text_input(
        "Search memories",
        value="",
        placeholder="Filter by keyword…",
        key="memory-search-input",
    ).strip()
    mem_cat_filter = st.selectbox(
        "Category",
        options=["All Categories", *MEMORY_CATEGORIES],
        key="memory-category-filter",
    )

    filtered_memories = list_user_memories(
        active_user_id,
        memory_type=None if mem_cat_filter == "All Categories" else mem_cat_filter,
        search_query=mem_search or None,
    )

    if not filtered_memories:
        st.info(
            "No long-term memories found."
            if (mem_search or mem_cat_filter != "All Categories")
            else "No long-term memories saved yet. Tell me about your preferences, goals, projects, or tech stack!"
        )
    else:
        grouped: dict[str, list[dict]] = {}
        for m in filtered_memories:
            grouped.setdefault(m.get("memory_type", "General Context"), []).append(m)

        for cat in MEMORY_CATEGORIES:
            items = grouped.get(cat) or []
            if not items:
                continue
            st.markdown(f"**{cat}** ({len(items)})")
            for item in items:
                mid = item["memory_id"]
                created_short = str(item.get("created_at", ""))[:19].replace("T", " ")
                updated_short = str(item.get("updated_at", ""))[:19].replace("T", " ")
                imp = float(item.get("importance_score", 0.5))

                if st.session_state.get("editing_memory_id") == mid:
                    with st.form(f"edit-mem-form-{mid}"):
                        new_text = st.text_area(
                            "Content",
                            value=item["content"],
                            height=70,
                        )
                        new_cat = st.selectbox(
                            "Category",
                            options=list(MEMORY_CATEGORIES),
                            index=list(MEMORY_CATEGORIES).index(item["memory_type"])
                            if item.get("memory_type") in MEMORY_CATEGORIES
                            else len(MEMORY_CATEGORIES) - 1,
                        )
                        new_imp = st.slider(
                            "Importance",
                            min_value=0.1,
                            max_value=1.0,
                            value=max(0.1, min(1.0, imp)),
                            step=0.05,
                        )
                        fc1, fc2 = st.columns(2)
                        with fc1:
                            if st.form_submit_button("Save", use_container_width=True):
                                update_user_memory(
                                    mid,
                                    active_user_id,
                                    content=new_text.strip() or item["content"],
                                    memory_type=new_cat,
                                    importance_score=new_imp,
                                )
                                st.session_state["editing_memory_id"] = None
                                st.rerun()
                        with fc2:
                            if st.form_submit_button("Cancel", use_container_width=True):
                                st.session_state["editing_memory_id"] = None
                                st.rerun()
                else:
                    st.markdown(f"- {item['content']}")
                    st.caption(
                        f"Importance: `{imp:.2f}` · Created: `{created_short}` · Updated: `{updated_short}`"
                    )
                    mc1, mc2 = st.columns(2)
                    with mc1:
                        if st.button("✏️ Edit", key=f"edit-mem-{mid}", use_container_width=True):
                            st.session_state["editing_memory_id"] = mid
                            st.rerun()
                    with mc2:
                        if st.button("🗑️ Delete", key=f"del-mem-{mid}", use_container_width=True):
                            delete_user_memory(mid, active_user_id)
                            st.rerun()

    st.markdown("---")
    with st.form("add-memory-form", clear_on_submit=True):
        st.caption("Add Manual Memory")
        manual_content = st.text_input("Fact / Preference", placeholder="e.g., Always reply concisely in bullet points")
        manual_cat = st.selectbox("Type", options=list(MEMORY_CATEGORIES))
        manual_imp = st.slider("Importance", 0.1, 1.0, 0.75, 0.05)
        if st.form_submit_button("➕ Save Memory", use_container_width=True):
            if manual_content.strip():
                saved = add_user_memory(
                    active_user_id,
                    content=manual_content.strip(),
                    memory_type=manual_cat,
                    importance_score=manual_imp,
                )
                if saved is None:
                    st.warning("Memory rejected (empty or contains sensitive credentials).")
                else:
                    st.rerun()

    if all_user_memories:
        confirm_clear = st.checkbox(
            "Confirm clear all memories",
            key="confirm-clear-all-memories",
        )
        if st.button(
            "🧹 Clear All Memories",
            key="clear-all-memories-btn",
            disabled=not confirm_clear,
            use_container_width=True,
        ):
            clear_user_memories(active_user_id)
            st.session_state["editing_memory_id"] = None
            st.rerun()

# --- PDF / RAG Section ---
st.sidebar.divider()
st.sidebar.subheader("📄 Document RAG (PDF)")
if thread_docs:
    latest_doc = list(thread_docs.values())[-1]
    st.sidebar.success(
        f"Indexed: `{latest_doc.get('filename')}` "
        f"({latest_doc.get('chunks')} chunks, {latest_doc.get('documents')} pages)"
    )
else:
    st.sidebar.info("No PDF indexed for this chat.")

uploaded_pdf = st.sidebar.file_uploader("Upload a PDF for this chat", type=["pdf"])
if uploaded_pdf:
    if uploaded_pdf.name in thread_docs:
        st.sidebar.caption(f"`{uploaded_pdf.name}` is ready for RAG queries.")
    else:
        with st.sidebar.status("Indexing PDF…", expanded=True) as status_box:
            try:
                summary = ingest_pdf(
                    uploaded_pdf.getvalue(),
                    thread_id=thread_key,
                    filename=uploaded_pdf.name,
                    user_id=active_user_id,
                    mime_type=getattr(uploaded_pdf, "type", None),
                )
                thread_docs[uploaded_pdf.name] = summary
                status_box.update(label="✅ PDF indexed", state="complete", expanded=False)
                st.rerun()
            except Exception as exc:
                status_box.update(label=f"❌ Indexing failed: {exc}", state="error", expanded=True)

# --- Tabular Data (CSV / Excel) Section ---
st.sidebar.divider()
st.sidebar.subheader("📊 Data Analysis (CSV / Excel)")
if thread_datasets:
    latest_ds = list(thread_datasets.values())[-1]
    st.sidebar.success(
        f"Loaded: `{latest_ds.get('filename')}` "
        f"({latest_ds.get('rows')} rows × {latest_ds.get('columns')} cols)"
    )
else:
    st.sidebar.info("No CSV/Excel dataset loaded.")

uploaded_data = st.sidebar.file_uploader(
    "Upload CSV or Excel for Data Agent", type=["csv", "xlsx", "xls"]
)
if uploaded_data:
    if uploaded_data.name in thread_datasets:
        st.sidebar.caption(f"`{uploaded_data.name}` is ready for analysis.")
    else:
        with st.sidebar.status("Loading dataset…", expanded=True) as ds_box:
            try:
                ds_meta = ingest_tabular_file(
                    uploaded_data.getvalue(),
                    thread_id=thread_key,
                    filename=uploaded_data.name,
                    user_id=active_user_id,
                    mime_type=getattr(uploaded_data, "type", None),
                )
                thread_datasets[uploaded_data.name] = ds_meta
                ds_box.update(label="✅ Dataset ready", state="complete", expanded=False)
                st.rerun()
            except Exception as exc:
                ds_box.update(label=f"❌ Dataset error: {exc}", state="error", expanded=True)

# --- Connected Tools & MCP Section ---
st.sidebar.divider()
st.sidebar.subheader("🔌 Connected Tools & MCP")
catalog = get_tool_catalog(thread_key)
mcp_servers_list = catalog.get("mcp_servers") or list_mcp_servers()
connected_mcp_count = sum(1 for s in mcp_servers_list if s.get("status") == "connected")
error_mcp_count = sum(1 for s in mcp_servers_list if s.get("status") == "error")

if not mcp_servers_list:
    st.sidebar.warning("No MCP servers configured. Add one in `mcp_servers.json` or Manage MCP Servers below.")
elif error_mcp_count > 0:
    st.sidebar.error(f"🔴 {connected_mcp_count}/{len(mcp_servers_list)} MCP Connected · {error_mcp_count} Error(s)")
elif connected_mcp_count == 0:
    st.sidebar.warning(f"⚪ 0/{len(mcp_servers_list)} MCP Servers Connected")
else:
    st.sidebar.success(
        f"🟢 {connected_mcp_count}/{len(mcp_servers_list)} MCP Server(s) Connected · "
        f"{len(catalog['mcp'])} Tool(s)"
    )

with st.sidebar.expander(
    f"Active Capabilities ({len(catalog['builtin'])} Built-in, {len(catalog['mcp'])} MCP)",
    expanded=False,
):
    st.markdown("**🛠️ Built-in Tools**")
    for t in catalog["builtin"]:
        st.caption(f"• `{t['name']}`")

    st.markdown("**🔌 Discovered MCP Tools**")
    if catalog["mcp"]:
        for t in catalog["mcp"]:
            perm_tag = f" · _{t.get('permission')}_" if t.get("permission") != "allow" else ""
            desc_short = (t.get("description") or "")[:90]
            st.markdown(f"• `{t['registered_name']}` (`{t.get('server_id')}`{perm_tag})")
            if desc_short:
                st.caption(f"  {desc_short}")
    else:
        st.caption("No MCP tools active.")

    if catalog["mcp_errors"]:
        for srv, err in catalog["mcp_errors"].items():
            st.error(f"MCP `{srv}` error: {err}")

    if catalog["mcp"]:
        if st.button("🧪 Test Read-Only MCP Tool", key="mcp-test-readonly-btn", use_container_width=True):
            target_tool = next(
                (t["registered_name"] for t in catalog["mcp"] if t["registered_name"] == "get_current_datetime"),
                None,
            )
            if target_tool:
                res = execute_mcp_tool(target_tool, {"timezone_name": "UTC"})
                if res.get("status") == "success":
                    st.success(f"`{target_tool}` OK: {res.get('output')}")
                else:
                    st.error(f"`{target_tool}` failed: {res.get('error')}")
            else:
                st.info("Default read-only probe `get_current_datetime` not registered on current servers.")

    if st.button("🔄 Refresh MCP Tools", use_container_width=True):
        refresh_mcp_tools()
        st.rerun()

with st.sidebar.expander(f"⚙️ Manage MCP Servers ({len(mcp_servers_list)})", expanded=False):
    for srv in mcp_servers_list:
        sid = srv["server_id"]
        status = srv.get("status", "disconnected")
        status_icon = "🟢" if status == "connected" else ("🔴" if status == "error" else "⚪")
        st.markdown(
            f"**{status_icon} {srv.get('server_name', sid)}** (`{sid}` · `{srv.get('transport')}`)"
        )
        last_exec = srv.get("last_execution_status") or "none"
        st.caption(
            f"Status: `{status}` · Tools: `{srv.get('tool_count', 0)}` · Last exec: `{last_exec}`"
        )
        if srv.get("last_error"):
            st.error(srv["last_error"])

        if _is_ui_admin(active_user_id):
            c1, c2, c3 = st.columns(3)
            with c1:
                if status == "connected":
                    if st.button("Disconnect", key=f"mcp-disc-{sid}", use_container_width=True):
                        disconnect_mcp_server(sid)
                        st.rerun()
                else:
                    if st.button("Connect", key=f"mcp-conn-{sid}", use_container_width=True):
                        connect_mcp_server(sid, force_reconnect=True)
                        st.rerun()
            with c2:
                if st.button("Reconnect", key=f"mcp-reconn-{sid}", use_container_width=True):
                    connect_mcp_server(sid, force_reconnect=True)
                    st.rerun()
            with c3:
                if sid != "utility_mcp":
                    if st.button("Remove", key=f"mcp-rem-{sid}", use_container_width=True):
                        remove_mcp_server(sid)
                        st.rerun()
        st.divider()

    if _is_ui_admin(active_user_id):
        st.markdown("**Add External MCP Server**")
        with st.form("add_mcp_server_form", clear_on_submit=True):
            new_id = st.text_input("Server ID", placeholder="e.g. my_n8n_mcp")
            new_label = st.text_input("Display Name (optional)", placeholder="e.g. n8n Workflow MCP")
            new_transport = st.selectbox(
                "Transport", options=["http", "streamable_http", "sse", "websocket", "stdio"]
            )
            new_target = st.text_input(
                "URL (http/sse/ws) or Command (stdio)",
                placeholder="https://.../mcp or python",
            )
            new_args = st.text_input(
                "Args JSON list (stdio only, optional)",
                placeholder='["path/to/server.py"]',
            )
            submitted = st.form_submit_button("Register & Connect")
            if submitted:
                if not new_id.strip() or not new_target.strip():
                    st.error("Server ID and URL/Command are required.")
                else:
                    entry = {
                        "server_name": new_label.strip() or new_id.strip(),
                        "enabled": True,
                        "transport": new_transport,
                    }
                    if new_transport == "stdio":
                        entry["command"] = new_target.strip()
                        try:
                            entry["args"] = json.loads(new_args) if new_args.strip() else []
                        except Exception:
                            entry["args"] = [a for a in new_args.split() if a]
                    else:
                        entry["url"] = new_target.strip()
                    try:
                        register_mcp_server(new_id.strip(), entry, connect_now=True, overwrite=True)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Registration failed: {exc}")
    else:
        st.caption("Admin sign-in required to add, connect, or remove MCP servers.")

# --- Past Conversations (strictly scoped to active_user_id) ---
st.sidebar.divider()
st.sidebar.subheader("💬 Past Conversations")
user_threads = retrieve_user_threads(active_user_id)
if thread_key not in user_threads:
    try:
        register_thread_for_user(thread_key, active_user_id)
        user_threads = [thread_key, *user_threads]
    except PermissionError:
        pass
if not user_threads:
    st.sidebar.write("No past conversations yet.")
else:
    for tid in user_threads[:20]:
        has_pdf = bool(thread_document_metadata(tid))
        prefix = "📄" if has_pdf else "💬"
        label = f"{prefix} {tid[:12]}…" if len(tid) > 12 else f"{prefix} {tid}"
        if st.sidebar.button(label, key=f"side-thread-{tid}", use_container_width=True):
            selected_thread = tid

# ============================ Main Layout ========================
st.title("Multi-Utility AI Chatbot")
st.caption(
    "Automatically routes each query to **RAG (PDF)**, **Built-in Tools** "
    "(Calculator, Stock Price, Web Search), **MCP Tools**, **Multi-Agent Collaboration**, "
    "and **Human-in-the-Loop (HITL) Approval**."
)

pending_approvals_all = list_user_approvals(active_user_id, status="PENDING")
pending_count = len(pending_approvals_all)
open_alerts_all = list_monitoring_alerts(status="ACTIVE", limit=20) if _is_ui_admin(active_user_id) else []
open_alert_count = len(open_alerts_all)

nav1, nav2, nav3 = st.columns([1, 1, 1])
with nav1:
    if st.button(
        "💬 Chat Workspace",
        type="primary" if st.session_state["active_view"] == "chat" else "secondary",
        use_container_width=True,
        key="nav-chat-btn",
    ):
        st.session_state["active_view"] = "chat"
        st.rerun()
with nav2:
    badge_txt = f" ({pending_count} Pending)" if pending_count else ""
    if st.button(
        f"🛡️ Approval Dashboard{badge_txt}",
        type="primary" if st.session_state["active_view"] == "approvals" else "secondary",
        use_container_width=True,
        key="nav-approvals-btn",
    ):
        st.session_state["active_view"] = "approvals"
        st.rerun()
with nav3:
    alert_badge = f" ({open_alert_count} Alerts)" if open_alert_count else ""
    if st.button(
        f"📊 Observability{alert_badge}",
        type="primary" if st.session_state["active_view"] == "observability" else "secondary",
        use_container_width=True,
        key="nav-observability-btn",
    ):
        st.session_state["active_view"] = "observability"
        st.rerun()


def _risk_badge(risk_level: str) -> str:
    lvl = str(risk_level or "LOW").upper()
    if lvl == "HIGH":
        return "🔴 HIGH RISK"
    if lvl == "MEDIUM":
        return "🟡 MEDIUM RISK"
    return "🟢 LOW RISK"


def _status_badge(status: str) -> str:
    st_val = str(status or "PENDING").upper()
    icons = {
        "PENDING": "⏳ PENDING",
        "APPROVED": "✅ APPROVED",
        "REJECTED": "❌ REJECTED",
        "EXPIRED": "⌛ EXPIRED",
        "CANCELLED": "🚫 CANCELLED",
        "EXECUTED": "✅ EXECUTED",
        "FAILED": "⚠️ FAILED",
    }
    return icons.get(st_val, st_val)


def _handle_ui_approval_decision(approval_id: str, decision: str, reason: str = "") -> None:
    try:
        with st.spinner(f"Recording `{decision}` decision and updating workflow…"):
            outcome = process_hitl_decision(
                approval_id,
                active_user_id,
                decision=decision,
                reason=reason,
                auto_resume=True,
                model_name=st.session_state["selected_model"],
            )
        if outcome.get("assistant_message"):
            st.session_state["message_history"].append(
                {
                    "role": "assistant",
                    "content": str(outcome["assistant_message"]),
                    "hitl_meta": outcome.get("approval") or {},
                }
            )
        st.success(
            f"Approval `{approval_id[:8]}…` updated to **{(outcome.get('approval') or {}).get('status', decision)}**."
        )
        st.rerun()
    except Exception as exc:
        st.error(f"Could not process decision: {exc}")


def _render_approval_card(approval: dict, *, context_key: str) -> None:
    """Render an interactive HITL Approval Card without exposing sensitive secrets."""
    aid = str(approval.get("approval_id") or "")
    risk = str(approval.get("risk_level") or "HIGH").upper()
    status = str(approval.get("status") or "PENDING").upper()
    args_pretty = json.dumps(approval.get("tool_arguments") or {}, indent=2, ensure_ascii=False)

    with st.container(border=True):
        st.markdown(
            f"### 🛡️ Approval Required — {_risk_badge(risk)} · `{_status_badge(status)}`"
        )
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Agent:** `{approval.get('agent_name', 'assistant')}`")
        c2.markdown(f"**Tool:** `{approval.get('tool_name', 'unknown')}` (`{approval.get('server_id', 'builtin')}`)")
        c3.markdown(f"**Expires:** `{str(approval.get('expires_at', ''))[:19].replace('T', ' ')}`")

        st.markdown(f"**Requested Action:** {approval.get('action_description', '')}")
        st.info(f"**Why approval is required:** {approval.get('why_required', '')}")
        st.markdown("**Tool Arguments (redacted):**")
        st.code(args_pretty, language="json")

        if status == "PENDING":
            reason_val = st.text_input(
                "Optional decision note",
                value="",
                key=f"hitl-reason-{context_key}-{aid}",
                placeholder="Reason for approving or rejecting…",
            )
            confirmed = True
            if risk == "HIGH":
                confirmed = st.checkbox(
                    "I confirm I have reviewed this HIGH RISK action and accept executing it.",
                    key=f"hitl-confirm-{context_key}-{aid}",
                )

            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button(
                    "✅ Approve & Resume",
                    key=f"hitl-approve-{context_key}-{aid}",
                    type="primary",
                    disabled=not confirmed,
                    use_container_width=True,
                ):
                    _handle_ui_approval_decision(aid, "APPROVED", reason_val)
            with b2:
                if st.button(
                    "❌ Reject Action",
                    key=f"hitl-reject-{context_key}-{aid}",
                    use_container_width=True,
                ):
                    _handle_ui_approval_decision(aid, "REJECTED", reason_val)
            with b3:
                if st.button(
                    "🚫 Cancel",
                    key=f"hitl-cancel-{context_key}-{aid}",
                    use_container_width=True,
                ):
                    _handle_ui_approval_decision(aid, "CANCELLED", reason_val)
        else:
            st.caption(
                f"Created: `{str(approval.get('created_at', ''))[:19].replace('T', ' ')}` · "
                f"Decided: `{str(approval.get('decided_at') or 'N/A')[:19].replace('T', ' ')}` · "
                f"Executed: `{str(approval.get('executed_at') or 'N/A')[:19].replace('T', ' ')}`"
            )
            if approval.get("execution_result"):
                st.caption(f"Execution Summary: {approval['execution_result']}")

def _render_rag_details(message: dict) -> None:
    """Render compact Self-RAG execution indicators and source citations."""
    rag_steps = message.get("rag_steps") or []
    rag_meta = message.get("rag_meta") or {}
    citations = message.get("rag_citations") or []

    if rag_steps:
        step_icons = {
            "Query Rewritten": "✏️",
            "Hybrid Search Completed": "🔎",
            "Documents Retrieved": "📄",
            "Reranking Completed": "📊",
            "Relevance Check": "✅",
            "Citation Sources": "📚",
        }
        badges = " → ".join(f"{step_icons.get(s, '•')} {s}" for s in rag_steps)
        metrics = rag_meta.get("retrieval_metrics") or {}
        lat = metrics.get("retrieval_latency_ms")
        lat_text = f" ({lat} ms)" if lat is not None else ""
        st.caption(f"RAG Pipeline: {badges}{lat_text}")
        if rag_meta.get("query_rewritten") and rag_meta.get("rewritten_query"):
            st.caption(f"Rewritten query: `{rag_meta['rewritten_query']}`")

    if citations:
        with st.expander(f"📚 Citation Sources ({len(citations)})", expanded=False):
            for c in citations:
                page_str = f"Page {c['page']}" if c.get("page") is not None else "Page N/A"
                score_str = (
                    f" · score: {c['rerank_score']}"
                    if c.get("rerank_score") is not None
                    else ""
                )
                st.markdown(
                    f"**[{c['ref']}] {c['filename']}** ({page_str}, {c['chunk_id']}{score_str})"
                )
                if c.get("snippet"):
                    st.caption(f"> {c['snippet']}…")


def _render_mcp_details(message: dict, msg_idx: int) -> None:
    """Render compact MCP execution details and optional approval control."""
    mcp_meta = message.get("mcp_meta") or {}
    if not mcp_meta or not (mcp_meta.get("tool_name") or mcp_meta.get("status")):
        return

    parts = []
    if mcp_meta.get("server_id"):
        parts.append(f"Server: `{mcp_meta['server_id']}`")
    if mcp_meta.get("tool_name"):
        parts.append(f"Tool: `{mcp_meta['tool_name']}`")
    if mcp_meta.get("status"):
        dur = mcp_meta.get("duration_ms")
        dur_str = f" ({dur} ms)" if dur else ""
        parts.append(f"Status: `{mcp_meta['status']}`{dur_str}")
    if parts:
        st.caption("🔌 MCP Execution: " + " · ".join(parts))

    if mcp_meta.get("result_summary"):
        with st.expander("🔌 MCP Tool Result Summary", expanded=False):
            st.code(str(mcp_meta["result_summary"]), language="text")

    if mcp_meta.get("approval_required") and mcp_meta.get("tool_name"):
        pending_tool = mcp_meta["tool_name"]
        if pending_tool not in st.session_state["approved_mcp_tools"]:
            if st.button(
                f"✅ Approve & Execute `{pending_tool}`",
                key=f"approve-mcp-{msg_idx}-{pending_tool}",
            ):
                st.session_state["approved_mcp_tools"].append(pending_tool)
                last_user_q = next(
                    (
                        m["content"]
                        for m in reversed(st.session_state["message_history"][:msg_idx])
                        if m["role"] == "user"
                    ),
                    None,
                )
                if last_user_q:
                    st.session_state["pending_user_prompt"] = last_user_q
                st.rerun()


def _render_agent_activity(message: dict) -> None:
    """Render the collaborative Agent Activity Panel & any Data Analysis charts."""
    activity = message.get("agent_activity") or {}
    if not activity or not activity.get("task_id"):
        return

    sup_status = activity.get("supervisor_status") or activity.get("status", "Completed")
    selected = activity.get("selected_agents") or []
    completed_n = int(activity.get("completed_count", 0))
    failed_n = int(activity.get("failed_count", 0))
    dur_ms = activity.get("duration_ms", 0.0)

    status_icon = "✅" if sup_status == "Completed" else ("⚠️" if sup_status == "Partially Completed" else "❌")
    with st.expander(
        f"🤖 Agent Activity Panel — {status_icon} {sup_status} "
        f"({completed_n} completed, {failed_n} failed · {dur_ms} ms)",
        expanded=False,
    ):
        st.caption(
            f"**Task ID:** `{activity.get('task_id')}` · "
            f"**Supervisor:** `{sup_status}` · "
            f"**Selected Agents:** {', '.join(f'`{a}`' for a in selected) or 'none'}"
        )
        for res in activity.get("agent_results") or []:
            st_val = res.get("status", "Pending")
            icon = "✅" if st_val == "Completed" else ("⚠️" if st_val == "Partially Completed" else "❌")
            st.markdown(
                f"- {icon} **`{res.get('agent_name')}`** — `{st_val}` ({res.get('duration_ms', 0)} ms)"
            )
            st.caption(f"  Task: {str(res.get('task_assigned', ''))[:160]}")
            if res.get("error"):
                st.error(f"Error: {res['error']}")

    for chart in activity.get("charts") or []:
        title = chart.get("title", "Chart")
        if chart.get("chart_type") == "bar" and chart.get("records"):
            st.markdown(f"**📊 {title}**")
            st.bar_chart(chart["records"])
        elif chart.get("chart_type") == "line" and chart.get("series"):
            st.markdown(f"**📈 {title}**")
            st.line_chart(chart["series"])


def _render_memory_indicator(message: dict) -> None:
    """Render a subtle indicator showing Long-Term Memory usage for a response."""
    mem_meta = message.get("memory_meta") or {}
    if not mem_meta:
        return
    if not mem_meta.get("enabled", True):
        return
    ret_n = int(mem_meta.get("retrieved_count", 0))
    add_n = int(mem_meta.get("added_count", 0))
    upd_n = int(mem_meta.get("updated_count", 0))
    if ret_n == 0 and add_n == 0 and upd_n == 0:
        return

    parts = []
    if ret_n > 0:
        parts.append(f"{ret_n} retrieved")
    if add_n > 0:
        parts.append(f"+{add_n} saved")
    if upd_n > 0:
        parts.append(f"↻{upd_n} updated")
    st.caption("🧠 Long-Term Memory: " + " · ".join(parts))


def _render_observability_dashboard() -> None:
    """Render the Admin Observability & Evaluation Dashboard (Feature 7)."""
    st.subheader("📊 AI Observability & Evaluation Dashboard")
    if not _is_ui_admin(active_user_id):
        st.warning(
            f"Monitoring analytics are restricted to verified admin sessions. "
            f"Current User Profile ID `{active_user_id}` has standard user permissions. "
            "Sign in with an **Admin** account in the sidebar (`Account & Access Control`) to access telemetry."
        )
        return

    ls_status = get_langsmith_status()
    df_col1, df_col2 = st.columns([1, 1])
    with df_col1:
        date_from_raw = st.text_input(
            "Filter From Date (YYYY-MM-DD, optional)",
            value="",
            key="obs-date-from",
            placeholder="e.g. 2026-01-01",
        ).strip()
    with df_col2:
        date_to_raw = st.text_input(
            "Filter To Date (YYYY-MM-DD, optional)",
            value="",
            key="obs-date-to",
            placeholder="e.g. 2026-12-31",
        ).strip()
    date_from = f"{date_from_raw}T00:00:00" if len(date_from_raw) == 10 else (date_from_raw or None)
    date_to = f"{date_to_raw}T23:59:59" if len(date_to_raw) == 10 else (date_to_raw or None)

    active_alerts = list_monitoring_alerts(status="ACTIVE", limit=20)
    if active_alerts:
        with st.container(border=True):
            st.markdown(f"#### 🚨 Active Failure & Anomaly Alerts ({len(active_alerts)})")
            for alert in active_alerts:
                ac1, ac2 = st.columns([4, 1])
                sev = str(alert.get("severity") or "warning").upper()
                icon = "🔴" if sev == "CRITICAL" else "🟠"
                ac1.markdown(
                    f"{icon} **{alert.get('alert_type')}** (`{sev}` · `{alert.get('entity', 'system')}`) — "
                    f"{alert.get('message')} · `{str(alert.get('last_seen_at') or alert.get('created_at', ''))[:19].replace('T', ' ')}`"
                )
                if ac2.button("Acknowledge", key=f"obs-ack-{alert['alert_id']}", use_container_width=True):
                    acknowledge_monitoring_alert(alert["alert_id"])
                    st.rerun()

    tab_overview, tab_agents, tab_rag, tab_mcp, tab_llm, tab_explorer, tab_security = st.tabs(
        [
            "A. Overview",
            "B. Agent Monitoring",
            "C. RAG Evaluation",
            "D. MCP Monitoring",
            "E. LLM Usage",
            "F. Execution Explorer",
            "G. Security & Health",
        ]
    )

    with tab_overview:
        overview = get_monitoring_overview(date_from=date_from, date_to=date_to)
        servers_ov = list_mcp_servers()
        conn_srv_cnt = sum(1 for s in servers_ov if s.get("status") == "connected")
        est_cost = overview.get("estimated_cost_usd")
        cost_txt = f"${float(est_cost):.4f}" if est_cost is not None else "Unavailable"

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Executions", int(overview.get("total_executions", 0)))
        k2.metric("Success Rate", f"{float(overview.get('success_rate', 0.0)) * 100:.1f}%")
        k3.metric("Avg Latency", f"{float(overview.get('avg_latency_ms', 0.0)):.1f} ms")
        k4.metric("Total Tokens", f"{int(overview.get('total_tokens', 0)):,}")
        k5.metric("Est. Total Cost", cost_txt)

        st.caption(
            f"**LangSmith Tracing:** `{'Enabled' if ls_status.get('enabled') else 'Disabled'}` · "
            f"**API Key Configured:** `{'Yes' if ls_status.get('api_key_configured') else 'No'}` · "
            f"**Project:** `{ls_status.get('project')}` · "
            f"**MCP Servers Connected:** `{conn_srv_cnt}/{len(servers_ov)}` · "
            f"{overview.get('pricing_note', 'Costs marked as estimated.')}"
        )

        route_dist = overview.get("routes") or []
        if route_dist:
            st.markdown("#### Route Distribution")
            rdf = pd.DataFrame(route_dist).set_index("route")
            st.bar_chart(rdf["count"])
        else:
            st.info("No execution telemetry recorded yet for the selected range.")

    with tab_agents:
        agent_stats = get_agent_monitoring_stats(date_from=date_from, date_to=date_to)
        sup = agent_stats.get("supervisor", {})
        s1, s2, s3 = st.columns(3)
        s1.metric("Multi-Agent Workflows", int(sup.get("multi_step_workflows", 0)))
        s2.metric("Workflow Completion Rate", f"{float(sup.get('completion_rate', 0.0)) * 100:.1f}%")
        s3.metric("Avg Workflow Latency", f"{float(sup.get('avg_workflow_latency_ms', 0.0)):.1f} ms")

        agents_list = agent_stats.get("agents") or []
        if agents_list:
            st.markdown("#### Specialized Agent Breakdown")
            adf = pd.DataFrame(agents_list)
            st.dataframe(adf, use_container_width=True, hide_index=True)
        else:
            st.info("No specialized agent executions recorded yet.")

        st.divider()
        st.markdown("#### Multi-Agent Evaluation Suite")
        if st.button("▶️ Run Multi-Agent Benchmark Evaluation", key="obs-run-agent-eval"):
            with st.spinner("Running Multi-Agent evaluation benchmark…"):
                run_agent_eval_suite(dataset_name="default_multi_agent_suite")
            st.success("Multi-Agent evaluation completed and saved.")
            st.rerun()

        agent_evals = list_agent_eval_runs(limit=10)
        if agent_evals:
            ev_df = pd.DataFrame(
                [
                    {
                        "Eval ID": str(r["eval_id"])[:8],
                        "Dataset": r["dataset_name"],
                        "Selection Acc": f"{float(r['correct_agent_selection_rate']) * 100:.1f}%",
                        "Delegation Acc": f"{float(r['supervisor_delegation_accuracy']) * 100:.1f}%",
                        "Unnecessary Rate": f"{float(r['unnecessary_delegation_rate']) * 100:.1f}%",
                        "Completion Rate": f"{float(r['task_completion_rate']) * 100:.1f}%",
                        "Synthesis": f"{float(r['result_synthesis_quality']) * 100:.1f}%",
                        "Avg Latency (ms)": r["avg_workflow_latency_ms"],
                        "Created": r["created_at"],
                    }
                    for r in agent_evals
                ]
            )
            st.dataframe(ev_df, use_container_width=True, hide_index=True)

    with tab_rag:
        st.markdown("#### RAG & Self-RAG Evaluation Benchmark")
        with st.form("obs-run-rag-eval-form"):
            rc1, rc2, rc3 = st.columns([2, 1, 1])
            cfg_name = rc1.text_input("Configuration Label", value="hybrid_self_rag_v1")
            vec_k = rc2.number_input("Vector k", min_value=1, max_value=20, value=8)
            rerank_k = rc3.number_input("Rerank Top k", min_value=1, max_value=12, value=4)
            use_rerank = st.checkbox("Enable CrossEncoder Reranker", value=True)
            if st.form_submit_button("▶️ Run RAG Benchmark Evaluation", use_container_width=True):
                with st.spinner("Evaluating retrieval & generation quality…"):
                    run_rag_eval_suite(
                        config_name=cfg_name.strip() or "hybrid_self_rag_v1",
                        vector_k=int(vec_k),
                        bm25_k=int(vec_k),
                        rerank_top_k=int(rerank_k),
                        enable_reranker=bool(use_rerank),
                    )
                st.success("RAG evaluation completed and saved.")
                st.rerun()

        rag_runs = list_rag_eval_runs(limit=15)
        if rag_runs:
            latest = rag_runs[0]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Faithfulness", f"{float(latest['faithfulness']) * 100:.1f}%")
            m2.metric("Answer Relevancy", f"{float(latest['answer_relevancy']) * 100:.1f}%")
            m3.metric("Context Precision", f"{float(latest['context_precision']) * 100:.1f}%")
            m4.metric("Context Recall", f"{float(latest['context_recall']) * 100:.1f}%")
            m5.metric("Hallucination Rate", f"{float(latest['hallucination_rate']) * 100:.1f}%")

            st.markdown("#### Configuration Comparison History")
            comp_df = pd.DataFrame(
                [
                    {
                        "Config": r["config_name"],
                        "Cases": r["total_cases"],
                        "Ctx Precision": r["context_precision"],
                        "Ctx Recall": r["context_recall"],
                        "Retrieval Rel": r["retrieval_relevance"],
                        "Faithfulness": r["faithfulness"],
                        "Ans Relevancy": r["answer_relevancy"],
                        "Citations": r["citation_correctness"],
                        "Hallucination": r["hallucination_rate"],
                        "Latency (ms)": r["avg_latency_ms"],
                        "Created": r["created_at"],
                    }
                    for r in rag_runs
                ]
            )
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
            with st.expander("📄 Latest RAG Evaluation Markdown Report", expanded=False):
                st.markdown(latest.get("report_markdown") or "")
        else:
            st.info("No RAG evaluation runs stored yet. Run a benchmark above to compare configurations.")

    with tab_mcp:
        tool_stats = get_tool_monitoring_stats(date_from=date_from, date_to=date_to)
        servers_now = tool_stats.get("servers") or list_mcp_servers()
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Registered MCP Servers", len(servers_now))
        mc2.metric(
            "Connected Servers",
            sum(1 for s in servers_now if s.get("status") == "connected"),
        )
        hitl_summary = tool_stats.get("approvals_summary") or {}
        mc3.metric("Total HITL Approvals", int(sum(hitl_summary.values())))

        if servers_now:
            st.markdown("#### MCP Server Connection Health")
            srv_df = pd.DataFrame(
                [
                    {
                        "Server ID": s.get("server_id"),
                        "Transport": s.get("transport"),
                        "Status": s.get("status"),
                        "Discovered Tools": s.get("tool_count", 0),
                        "Last Exec Status": s.get("last_execution_status") or "—",
                        "Last Error": s.get("last_error") or "—",
                    }
                    for s in servers_now
                ]
            )
            st.dataframe(srv_df, use_container_width=True, hide_index=True)

        tools_list = tool_stats.get("tools") or []
        if tools_list:
            st.markdown("#### Tool Usage, Reliability & Latency")
            tdf = pd.DataFrame(tools_list)
            st.dataframe(tdf, use_container_width=True, hide_index=True)
        else:
            st.info("No tool call telemetry recorded yet.")

    with tab_llm:
        llm_stats = get_llm_usage_stats(date_from=date_from, date_to=date_to)
        by_model = llm_stats.get("models") or []
        by_provider = llm_stats.get("providers") or []
        total_calls_n = sum(int(m.get("calls", 0)) for m in by_model)
        total_in_tok = sum(int(m.get("input_tokens", 0)) for m in by_model)
        total_out_tok = sum(int(m.get("output_tokens", 0)) for m in by_model)
        known_costs = [float(m["estimated_cost_usd"]) for m in by_model if m.get("estimated_cost_usd") is not None]
        est_llm_cost = f"${sum(known_costs):.4f}" if known_costs else "Unavailable"

        lc1, lc2, lc3, lc4 = st.columns(4)
        lc1.metric("LLM Calls", total_calls_n)
        lc2.metric("Prompt Tokens", f"{total_in_tok:,}")
        lc3.metric("Completion Tokens", f"{total_out_tok:,}")
        lc4.metric("Est. Cost (USD)", est_llm_cost)
        st.caption(
            "Note: Cost values are **estimates** computed from configured provider/model pricing rates (`pricing_available`)."
        )

        if by_provider:
            st.markdown("#### Usage by Provider")
            st.dataframe(pd.DataFrame(by_provider), use_container_width=True, hide_index=True)
        if by_model:
            st.markdown("#### Usage by Model")
            st.dataframe(pd.DataFrame(by_model), use_container_width=True, hide_index=True)

        trends = llm_stats.get("trends") or []
        if trends:
            st.markdown("#### Daily Token Trend")
            ddf = pd.DataFrame(trends).set_index("date")
            st.line_chart(ddf["total_tokens"])

    with tab_explorer:
        ex_c1, ex_c2, ex_c3 = st.columns([2, 1, 1])
        ex_search = ex_c1.text_input(
            "Search Execution ID / Agent / Tool / Error",
            value="",
            key="obs-ex-search",
            placeholder="Filter executions…",
        ).strip()
        ex_status = ex_c2.selectbox(
            "Execution Status",
            options=["ALL", "SUCCESS", "FAILED", "RUNNING", "PENDING", "INTERRUPTED", "TIMEOUT"],
            key="obs-ex-status",
        )
        ex_route = ex_c3.selectbox(
            "Route",
            options=["ALL", "GENERAL_CHAT", "DOCUMENT_RAG", "WEB_SEARCH", "CALCULATOR", "MCP_TOOL", "MULTI_STEP_TASK"],
            key="obs-ex-route",
        )
        if "obs_page_offset" not in st.session_state:
            st.session_state["obs_page_offset"] = 0
        page_size = 15
        page_data = list_monitored_executions(
            status=None if ex_status == "ALL" else ex_status,
            route=None if ex_route == "ALL" else ex_route,
            search_query=ex_search or None,
            date_from=date_from,
            date_to=date_to,
            limit=page_size,
            offset=int(st.session_state["obs_page_offset"]),
        )
        rows = page_data.get("executions") or []
        total_rows = int(page_data.get("total", 0))

        pg1, pg2, pg3 = st.columns([1, 2, 1])
        if pg1.button("⬅️ Previous", disabled=st.session_state["obs_page_offset"] <= 0, key="obs-prev-page"):
            st.session_state["obs_page_offset"] = max(0, st.session_state["obs_page_offset"] - page_size)
            st.rerun()
        pg2.caption(
            f"Showing {len(rows)} of {total_rows} executions (offset {st.session_state['obs_page_offset']})"
        )
        if pg3.button(
            "Next ➡️",
            disabled=(st.session_state["obs_page_offset"] + page_size) >= total_rows,
            key="obs-next-page",
        ):
            st.session_state["obs_page_offset"] += page_size
            st.rerun()

        if rows:
            ex_df = pd.DataFrame(
                [
                    {
                        "Execution ID": r["execution_id"],
                        "Started": str(r.get("started_at", ""))[:19].replace("T", " "),
                        "Route": r.get("route"),
                        "Agent": r.get("agent_name") or "—",
                        "Tool": r.get("tool_name") or "—",
                        "Status": r.get("status"),
                        "Latency (ms)": r.get("latency_ms"),
                        "Tokens": r.get("total_tokens"),
                        "Est Cost ($)": r.get("estimated_cost_usd"),
                    }
                    for r in rows
                ]
            )
            st.dataframe(ex_df, use_container_width=True, hide_index=True)

            chosen_id = st.selectbox(
                "Inspect Execution Trace",
                options=[r["execution_id"] for r in rows],
                key="obs-inspect-exec-id",
            )
            detail = get_monitored_execution_detail(chosen_id) if chosen_id else None
            if detail:
                with st.container(border=True):
                    st.markdown(
                        f"**Execution:** `{detail['execution_id']}` · **Status:** `{detail['status']}` · "
                        f"**Route:** `{detail['route']}` · **Latency:** `{detail['latency_ms']} ms`"
                    )
                    if detail.get("trace_url"):
                        st.markdown(f"🔗 LangSmith Trace: [{detail['trace_url']}]({detail['trace_url']})")
                    if detail.get("error_message"):
                        st.error(f"Error ({detail.get('error_type')}): {detail.get('error_message')}")
                    if detail.get("agent_runs"):
                        st.markdown("**Agent Runs**")
                        st.dataframe(pd.DataFrame(detail["agent_runs"]), use_container_width=True, hide_index=True)
                    if detail.get("tool_calls"):
                        st.markdown("**Tool Calls**")
                        st.dataframe(pd.DataFrame(detail["tool_calls"]), use_container_width=True, hide_index=True)
                    if detail.get("llm_calls"):
                        st.markdown("**LLM Calls**")
                        st.dataframe(pd.DataFrame(detail["llm_calls"]), use_container_width=True, hide_index=True)
        else:
            st.info("No recorded executions match the selected filters.")

    with tab_security:
        st.markdown("#### Circuit Breakers, Rate Limiter & Security Audit Logs")
        rl_status = RATE_LIMITER.backend_status()
        breakers = CIRCUIT_BREAKERS.status_all()
        s1, s2 = st.columns(2)
        s1.metric("Rate Limiter Mode", str(rl_status.get("mode", "in_memory")))
        s2.metric("Active Circuit Breakers", len(breakers))
        if breakers:
            st.dataframe(pd.DataFrame(breakers), use_container_width=True, hide_index=True)
        if st.button("💾 Create SQLite Online Backup", key="sec-create-backup-btn"):
            try:
                bkp = create_database_backup()
                st.success(f"Backup written ({bkp['bytes']} bytes).")
            except Exception as exc:
                st.error(f"Backup failed: {exc}")
        audits = get_security_audit_logs(limit=40)
        if audits:
            st.markdown("#### Recent Security Audit Trail")
            adf = pd.DataFrame(
                [
                    {
                        "Timestamp": a["created_at"],
                        "Event": a["event_type"],
                        "Outcome": a["outcome"],
                        "Actor": a.get("actor_user_id") or "anonymous",
                        "Resource": f"{a.get('resource_type') or '-'}:{a.get('resource_id') or '-'}",
                    }
                    for a in audits
                ]
            )
            st.dataframe(adf, use_container_width=True, hide_index=True)
        else:
            st.info("No security audit events recorded yet.")


if st.session_state["active_view"] == "observability":
    _render_observability_dashboard()
elif st.session_state["active_view"] == "approvals":
    st.subheader("🛡️ Human-in-the-Loop Approval Dashboard")
    st.caption(
        f"Showing persistent approval requests & audit trail for user `{active_user_id}`. "
        "Approvals are strictly isolated per user and bound to exact action arguments."
    )

    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        dash_search = st.text_input(
            "Search approvals",
            value="",
            placeholder="Filter by tool name, agent, or arguments…",
            key="hitl-dash-search",
        ).strip()
    with f2:
        dash_status = st.selectbox(
            "Status",
            options=["ALL", "PENDING", "APPROVED", "REJECTED", "EXPIRED", "CANCELLED", "EXECUTED", "FAILED"],
            key="hitl-dash-status",
        )
    with f3:
        dash_risk = st.selectbox(
            "Risk Level",
            options=["ALL", "HIGH", "MEDIUM", "LOW"],
            key="hitl-dash-risk",
        )

    dash_rows = list_user_approvals(
        active_user_id,
        status=None if dash_status == "ALL" else dash_status,
        risk_level=None if dash_risk == "ALL" else dash_risk,
        search_query=dash_search or None,
        limit=100,
    )

    if not dash_rows:
        st.info("No approval requests match your current filter.")
    else:
        for req in dash_rows:
            _render_approval_card(req, context_key="dash")
            audit_rows = get_approval_audit_history(req["approval_id"], active_user_id)
            if audit_rows:
                with st.expander(
                    f"📜 Audit Trail ({len(audit_rows)} events · `{req['approval_id'][:8]}…`)",
                    expanded=False,
                ):
                    for ev in audit_rows:
                        ts = str(ev.get("created_at", ""))[:19].replace("T", " ")
                        st.caption(f"`{ts}` · **{ev.get('event_type')}** — {ev.get('details')}")
else:
    # Render chat history
    for idx, message in enumerate(st.session_state["message_history"]):
        with st.chat_message(message["role"]):
            rendered_txt = (
                sanitize_model_output(message["content"])
                if message.get("role") == "assistant"
                else message["content"]
            )
            st.markdown(rendered_txt)
            meta_parts = []
            if message.get("route"):
                meta_parts.append(f"Route: {format_route_badge(message['route'])}")
            if message.get("tools"):
                badges = " · ".join(_format_tool_badge(t["name"]) for t in message["tools"])
                meta_parts.append(f"Tools: {badges}")
            if meta_parts:
                st.caption(" · ".join(meta_parts))
            _render_memory_indicator(message)
            _render_rag_details(message)
            _render_mcp_details(message, idx)
            _render_agent_activity(message)

    active_pending_card = get_pending_thread_interrupt(thread_key, active_user_id)
    if active_pending_card:
        _render_approval_card(active_pending_card, context_key=f"chat-{thread_key}")

    typed_input = st.chat_input(
        "Ask about your uploaded PDF, CSV/Excel data, code debugging, stocks, math, web news, or MCP tools…"
    )
    user_input = typed_input or st.session_state.pop("pending_user_prompt", None)

    if user_input:
        st.session_state["message_history"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        CONFIG = {
            "configurable": {
                "thread_id": thread_key,
                "model_name": st.session_state["selected_model"],
                "approved_mcp_tools": list(st.session_state["approved_mcp_tools"]),
                "user_id": st.session_state["user_id"],
                "memory_enabled": bool(st.session_state["memory_enabled"]),
            },
            "metadata": {"thread_id": thread_key, "user_id": st.session_state["user_id"]},
            "run_name": "chat_turn",
        }

        with st.chat_message("assistant"):
            status_holder = {"box": None}
            used_tools: list[dict] = []
            route_holder = {"route": None}
            rag_holder = {"steps": [], "citations": [], "meta": {}}
            mcp_holder = {"meta": {}}
            agent_holder = {"activity": {}}
            memory_holder = {"meta": {}}
            hitl_holder = {"interrupted": False}
            streamed_nodes: set[str] = set()

            def ai_only_stream():
                for mode, payload in chatbot.stream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=CONFIG,
                    stream_mode=["messages", "updates"],
                ):
                    if mode == "updates" and isinstance(payload, dict):
                        if "__interrupt__" in payload:
                            hitl_holder["interrupted"] = True
                            yield "⏸️ **Approval Required:** Execution is paused pending your decision below."
                            continue
                        if "memory_retrieval_node" in payload:
                            memory_holder["meta"] = payload["memory_retrieval_node"].get("memory_meta", {})
                        if "memory_extraction_node" in payload:
                            memory_holder["meta"] = payload["memory_extraction_node"].get("memory_meta", {})
                        if "router_node" in payload:
                            route_holder["route"] = payload["router_node"].get("route")
                        if "document_rag_node" in payload:
                            rag_out = payload["document_rag_node"] or {}
                            rag_holder["steps"] = rag_out.get("rag_steps", [])
                            rag_holder["citations"] = rag_out.get("rag_citations", [])
                            rag_holder["meta"] = rag_out.get("rag_meta", {})
                            msgs = rag_out.get("messages") or []
                            if msgs:
                                content = getattr(msgs[-1], "content", "")
                                if isinstance(content, str) and content:
                                    yield content
                        if "mcp_tool_node" in payload:
                            mcp_out = payload["mcp_tool_node"] or {}
                            mcp_holder["meta"] = mcp_out.get("mcp_meta", {})
                            msgs = mcp_out.get("messages") or []
                            if msgs:
                                content = getattr(msgs[-1], "content", "")
                                if isinstance(content, str) and content:
                                    yield content
                        if "multi_step_node" in payload:
                            ma_out = payload["multi_step_node"] or {}
                            agent_holder["activity"] = ma_out.get("agent_activity", {})
                            msgs = ma_out.get("messages") or []
                            if msgs:
                                content = getattr(msgs[-1], "content", "")
                                if isinstance(content, str) and content:
                                    yield content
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
                            tool_name = getattr(message_chunk, "name", "tool") or "tool"
                            src = get_tool_source(tool_name)
                            used_tools.append(
                                {"name": tool_name, "label": src.get("label", "Tool")}
                            )
                            badge = _format_tool_badge(tool_name)
                            if status_holder["box"] is None:
                                status_holder["box"] = st.status(badge, expanded=True)
                            else:
                                status_holder["box"].update(
                                    label=badge,
                                    state="running",
                                    expanded=True,
                                )
                        elif isinstance(message_chunk, AIMessageChunk):
                            chunk_text = message_chunk.content
                            if isinstance(chunk_text, str) and chunk_text:
                                if node_name:
                                    streamed_nodes.add(node_name)
                                yield sanitize_model_output(chunk_text, strip_whitespace=False)
                        elif isinstance(message_chunk, AIMessage):
                            if node_name and node_name in streamed_nodes:
                                continue
                            chunk_text = message_chunk.content
                            if isinstance(chunk_text, str) and chunk_text:
                                yield sanitize_model_output(chunk_text)

            try:
                ai_message = st.write_stream(ai_only_stream())
            except Exception as exc:
                ai_message = f"⚠️ Error generating response: {exc}"
                st.error(ai_message)

            if status_holder["box"] is not None:
                summary_badges = " · ".join(
                    _format_tool_badge(t["name"]) for t in used_tools
                )
                status_holder["box"].update(
                    label=f"✅ Completed ({summary_badges})",
                    state="complete",
                    expanded=False,
                )

            meta_parts = []
            if route_holder["route"]:
                meta_parts.append(f"Route: {format_route_badge(route_holder['route'])}")
            if used_tools:
                badges = " · ".join(_format_tool_badge(t["name"]) for t in used_tools)
                meta_parts.append(f"Tools: {badges}")
            if meta_parts:
                st.caption(" · ".join(meta_parts))

            current_rag_msg = {
                "rag_steps": rag_holder["steps"],
                "rag_citations": rag_holder["citations"],
                "rag_meta": rag_holder["meta"],
            }
            _render_memory_indicator({"memory_meta": memory_holder["meta"]})
            _render_rag_details(current_rag_msg)
            _render_mcp_details({"mcp_meta": mcp_holder["meta"]}, len(st.session_state["message_history"]))
            _render_agent_activity({"agent_activity": agent_holder["activity"]})

        st.session_state["message_history"].append(
            {
                "role": "assistant",
                "content": sanitize_model_output(str(ai_message)),
                "route": route_holder["route"],
                "tools": used_tools,
                "memory_meta": memory_holder["meta"],
                "rag_steps": rag_holder["steps"],
                "rag_citations": rag_holder["citations"],
                "rag_meta": rag_holder["meta"],
                "mcp_meta": mcp_holder["meta"],
                "agent_activity": agent_holder["activity"],
            }
        )
        if hitl_holder["interrupted"]:
            st.rerun()

if selected_thread:
    st.session_state["thread_id"] = str(selected_thread)
    st.session_state["active_view"] = "chat"
    st.session_state["message_history"] = load_conversation(str(selected_thread))
    persisted_meta = thread_document_metadata(str(selected_thread))
    st.session_state["ingested_docs"][str(selected_thread)] = (
        {persisted_meta["filename"]: persisted_meta} if persisted_meta else {}
    )
    persisted_ds = thread_dataset_metadata(str(selected_thread))
    st.session_state["ingested_datasets"][str(selected_thread)] = (
        {persisted_ds["filename"]: persisted_ds} if persisted_ds else {}
    )
    st.rerun()
