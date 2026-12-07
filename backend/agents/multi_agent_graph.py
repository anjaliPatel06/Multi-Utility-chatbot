"""LangGraph Supervisor & Collaborative Multi-Agent Orchestration for Feature 4.

Flow:
START
  └─▶ supervisor_node (task classification, complexity & agent selection)
        ├─ [needs_planning] ──▶ planning_node (sequential & parallel wave decomposition)
        └─ [direct] ──────────────▶ agent_dispatcher_node (runs ready wave sequentially or in parallel)
                                        │
                                        ▼
                                  result_validation_node (checks completeness, bounded retry/loop guard)
                                    ├─ [more waves or retry] ──▶ agent_dispatcher_node
                                    └─ [done / limit reached] ─▶ response_synthesis_node ─▶ END
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
import pandas as pd

from backend.mcp.mcp_manager import MCPConnectionManager
from backend.services.observability import langsmith_trace_scope
from backend.agents.multi_agent_agents import (
    run_coding_agent,
    run_data_analysis_agent,
    run_document_agent,
    run_planning_agent,
    run_research_agent,
    run_response_synthesis_agent,
)
from backend.agents.multi_agent_models import (
    AgentResult,
    PlannedAgentStep,
    SupervisorDecision,
    TaskExecutionManager,
    TaskStatus,
    sanitize_agent_log,
)
from backend.rag.rag_pipeline import DEFAULT_RAG_CONFIG, HybridRetrieverIndex, RAGConfig

MAX_AGENT_STEPS = 6
MAX_AGENT_EXECUTIONS = 8
MAX_STEP_RETRIES = 1
DEFAULT_AGENT_TIMEOUT_S = 35.0


class MultiAgentState(TypedDict, total=False):
    task_id: str
    thread_id: str
    query: str
    messages: List[BaseMessage]
    has_document: bool
    doc_filename: str
    has_dataset: bool
    dataset_filename: str
    approved_mcp_tools: List[str]
    complexity: str
    needs_planning: bool
    supervisor_status: str
    selected_agents: List[str]
    planned_steps: List[Dict[str, Any]]
    completed_step_ids: List[str]
    retry_counts: Dict[str, int]
    pending_retry_ids: List[str]
    agent_results: List[Dict[str, Any]]
    execution_count: int
    overall_status: str
    final_answer: str
    charts: List[Dict[str, Any]]
    started_at: float
    memory_context: str
    approval_required: bool
    pending_action: Optional[Dict[str, Any]]
    preapproved_actions: Dict[str, str]
    medium_risk_policy: Optional[str]


_DATASET_INTENT_RE = re.compile(
    r"\b(csv|excel|xlsx|data|dataset|dataframe|spreadsheet|trend|chart|plot|stat|"
    r"mean|average|median|sum|total|count|highest|lowest|max(?:imum)?|min(?:imum)?|"
    r"top\s+\d+|bottom\s+\d+|salary|salaries|employees?|revenue|sales|profit|row|column|department)\b",
    re.IGNORECASE,
)


def _fallback_supervisor_decision(
    query: str,
    *,
    has_document: bool,
    has_dataset: bool,
) -> SupervisorDecision:
    """Deterministic fallback selection when structured supervisor LLM fails."""
    lower = (query or "").lower()
    steps: List[PlannedAgentStep] = []
    idx = 1

    if has_dataset and _DATASET_INTENT_RE.search(lower):
        steps.append(
            PlannedAgentStep(
                step_id=f"step_{idx}",
                agent_name="data_analysis_agent",
                task_assigned=query,
                parallel_group=1,
            )
        )
        idx += 1

    if has_document and re.search(
        r"\b(pdf|document|report|uploaded|file|summarize|policy|budget|contract|page)\b",
        lower,
    ):
        steps.append(
            PlannedAgentStep(
                step_id=f"step_{idx}",
                agent_name="document_agent",
                task_assigned=query,
                parallel_group=1,
            )
        )
        idx += 1

    if re.search(
        r"\b(code|python|javascript|sql|bug|debug|error|traceback|function|refactor|script|syntax)\b",
        lower,
    ):
        steps.append(
            PlannedAgentStep(
                step_id=f"step_{idx}",
                agent_name="coding_agent",
                task_assigned=query,
                parallel_group=1,
            )
        )
        idx += 1

    if not steps or re.search(
        r"\b(research|search|latest|news|online|stock|market|compare|external|wikipedia)\b",
        lower,
    ):
        steps.append(
            PlannedAgentStep(
                step_id=f"step_{idx}",
                agent_name="research_agent",
                task_assigned=query,
                parallel_group=1,
            )
        )

    return SupervisorDecision(
        complexity="complex" if len(steps) > 1 else "moderate",
        needs_planning=len(steps) > 1,
        selected_agents=[s.agent_name for s in steps],
        direct_steps=steps,
        rationale="Fallback supervisor agent selection.",
    )


def _select_next_wave(
    planned_steps: Sequence[Dict[str, Any]],
    completed_ids: Sequence[str],
    retry_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    """Select the next ready batch of steps (supports retry + parallel waves)."""
    done_set = set(completed_ids)
    retry_set = set(retry_ids)

    if retry_set:
        return [s for s in planned_steps if s["step_id"] in retry_set]

    remaining = [s for s in planned_steps if s["step_id"] not in done_set]
    if not remaining:
        return []

    # Ready steps whose dependencies have all completed
    ready = [
        s
        for s in remaining
        if all(dep in done_set for dep in (s.get("depends_on") or []))
    ]
    if not ready:
        # Break any malformed dependency cycle safely by taking the earliest remaining step
        return [remaining[0]]

    min_group = min(int(s.get("parallel_group", 1)) for s in ready)
    return [s for s in ready if int(s.get("parallel_group", 1)) == min_group]


def _build_scoped_task(
    step: Dict[str, Any],
    prior_results: Sequence[Dict[str, Any]],
) -> str:
    """Share ONLY outputs from explicit prerequisite steps to keep agent context minimal."""
    deps = set(step.get("depends_on") or [])
    base_task = str(step.get("task_assigned") or "")
    if not deps:
        return base_task

    dep_snippets: List[str] = []
    for res in prior_results:
        if res.get("step_id") in deps and res.get("status") in ("Completed", "Partially Completed"):
            dep_snippets.append(
                f"[{res.get('agent_name')} output]: {str(res.get('result') or '')[:800]}"
            )
    if not dep_snippets:
        return base_task
    return f"{base_task}\n\nContext from prerequisite steps:\n" + "\n".join(dep_snippets)


def create_multi_agent_workflow(
    *,
    llm: Any,
    task_manager: TaskExecutionManager,
    builtin_tools: Sequence[BaseTool],
    mcp_manager: Optional[MCPConnectionManager] = None,
    hybrid_index: Optional[HybridRetrieverIndex] = None,
    doc_filename: str = "uploaded.pdf",
    dataframe: Optional[pd.DataFrame] = None,
    dataset_filename: str = "dataset.csv",
    rag_config: RAGConfig = DEFAULT_RAG_CONFIG,
    agent_timeout_s: float = DEFAULT_AGENT_TIMEOUT_S,
    agent_run_observer: Optional[Callable[[Dict[str, Any]], None]] = None,
    execution_id: Optional[str] = None,
):
    """Compile the LangGraph Supervisor + Specialized Agents orchestration workflow."""

    # 1. Supervisor Node
    def supervisor_node(state: MultiAgentState) -> Dict[str, Any]:
        task_id = state["task_id"]
        # If resuming from a persisted multi-agent pause snapshot, preserve planned steps & completed work
        if state.get("planned_steps"):
            task_manager.update_task(
                task_id,
                status="Running",
                supervisor_status="Running",
            )
            return {
                "needs_planning": False,
                "supervisor_status": "Running",
                "approval_required": False,
                "pending_action": None,
            }

        query = state.get("query", "")
        has_doc = bool(state.get("has_document"))
        has_ds = bool(state.get("has_dataset"))

        task_manager.update_task(
            task_id,
            status="Running",
            supervisor_status="Running",
        )

        ds_cols = [str(c) for c in list(dataframe.columns)[:20]] if (has_ds and dataframe is not None) else []
        ds_desc = (
            f"CSV/Excel dataset available: {has_ds}"
            + (f", file='{dataset_filename}', columns={ds_cols}" if has_ds else "")
        )
        sys_msg = SystemMessage(
            content=(
                "You are the central Supervisor Agent coordinating specialized AI agents.\n"
                "Do NOT solve the task yourself — analyze complexity, decide whether Planning Agent "
                "decomposition is needed, and assign specialized worker agents.\n\n"
                "Available worker agents:\n"
                f"- document_agent (PDF RAG available: {has_doc})\n"
                f"- data_analysis_agent ({ds_desc})\n"
                "- research_agent (web search, stock quotes, Wikipedia/MCP lookup — NOT for uploaded CSV/Excel datasets)\n"
                "- coding_agent (code explanation, bug analysis, improvements, debugging)\n\n"
                "Guidelines:\n"
                "- Whenever a CSV/Excel dataset is available and the user asks to find values, highest/lowest, stats, summaries, trends, or insights from data, ALWAYS assign `data_analysis_agent`.\n"
                "- Set `needs_planning=True` for complex multi-domain or multi-step tasks.\n"
                "- For direct 1-agent or 2-independent-agent tasks, populate `direct_steps` cleanly."
            )
        )
        try:
            decision = llm.with_structured_output(SupervisorDecision).invoke(
                [sys_msg, HumanMessage(content=query)]
            )
            if not isinstance(decision, SupervisorDecision):
                decision = _fallback_supervisor_decision(
                    query, has_document=has_doc, has_dataset=has_ds
                )
        except Exception:
            decision = _fallback_supervisor_decision(
                query, has_document=has_doc, has_dataset=has_ds
            )

        steps_dicts = [
            s.model_dump() for s in (decision.direct_steps or [])[:MAX_AGENT_STEPS]
        ]
        selected = list(dict.fromkeys(decision.selected_agents or [s["agent_name"] for s in steps_dicts]))
        # Guard: if an uploaded dataset exists and query asks about tabular data, ensure data_analysis_agent runs
        if has_ds and _DATASET_INTENT_RE.search(query or "") and "data_analysis_agent" not in selected:
            selected = ["data_analysis_agent"]
            steps_dicts = [
                {
                    "step_id": "step_1",
                    "agent_name": "data_analysis_agent",
                    "task_assigned": query,
                    "depends_on": [],
                    "parallel_group": 1,
                }
            ]
            decision = SupervisorDecision(
                complexity="moderate",
                needs_planning=False,
                selected_agents=selected,
                direct_steps=[PlannedAgentStep(**steps_dicts[0])],
                rationale="Dataset query routed directly to data_analysis_agent.",
            )
        needs_planning = bool(decision.needs_planning or not steps_dicts)

        task_manager.update_task(
            task_id,
            selected_agents=selected,
            planned_steps=steps_dicts,
        )

        return {
            "complexity": decision.complexity,
            "needs_planning": needs_planning,
            "supervisor_status": "Running",
            "selected_agents": selected,
            "planned_steps": steps_dicts,
            "completed_step_ids": [],
            "retry_counts": {},
            "pending_retry_ids": [],
            "agent_results": [],
            "execution_count": 0,
            "started_at": state.get("started_at") or time.perf_counter(),
        }

    def after_supervisor_route(state: MultiAgentState) -> str:
        if state.get("needs_planning") or not state.get("planned_steps"):
            return "planning_node"
        return "agent_dispatcher_node"

    # 2. Planning Node
    def planning_node(state: MultiAgentState) -> Dict[str, Any]:
        task_id = state["task_id"]
        plan = run_planning_agent(
            query=state.get("query", ""),
            has_document=bool(state.get("has_document")),
            has_dataset=bool(state.get("has_dataset")),
            llm=llm,
            max_steps=MAX_AGENT_STEPS,
        )
        steps_dicts = [s.model_dump() for s in plan.steps[:MAX_AGENT_STEPS]]
        selected = list(dict.fromkeys(s["agent_name"] for s in steps_dicts))
        task_manager.update_task(
            task_id,
            selected_agents=selected,
            planned_steps=steps_dicts,
        )
        return {
            "planned_steps": steps_dicts,
            "selected_agents": selected,
        }

    # Helper to execute one step safely
    def _execute_single_step(
        step: Dict[str, Any],
        state: MultiAgentState,
    ) -> AgentResult:
        agent_name = step["agent_name"]
        step_id = step["step_id"]
        scoped_task = _build_scoped_task(step, state.get("agent_results") or [])

        if agent_name == "research_agent":
            return run_research_agent(
                task=scoped_task,
                llm=llm,
                builtin_tools=builtin_tools,
                mcp_manager=mcp_manager,
                approved_mcp_tools=state.get("approved_mcp_tools") or [],
                step_id=step_id,
                preapproved_actions=state.get("preapproved_actions") or {},
                medium_risk_policy=state.get("medium_risk_policy"),
            )
        if agent_name == "document_agent":
            return run_document_agent(
                task=scoped_task,
                messages=state.get("messages") or [HumanMessage(content=scoped_task)],
                hybrid_index=hybrid_index,
                doc_filename=state.get("doc_filename") or doc_filename,
                llm=llm,
                rag_config=rag_config,
                step_id=step_id,
            )
        if agent_name == "data_analysis_agent":
            return run_data_analysis_agent(
                task=scoped_task,
                dataframe=dataframe,
                dataset_filename=state.get("dataset_filename") or dataset_filename,
                llm=llm,
                step_id=step_id,
            )
        if agent_name == "coding_agent":
            return run_coding_agent(
                task=scoped_task,
                llm=llm,
                step_id=step_id,
            )
        return AgentResult(
            step_id=step_id,
            agent_name=agent_name,
            task_assigned=scoped_task,
            status="Failed",
            result="",
            error=f"Unknown worker agent '{agent_name}'.",
        )

    # 3. Specialized Agent Dispatcher Node (supports sequential & parallel waves)
    def agent_dispatcher_node(state: MultiAgentState) -> Dict[str, Any]:
        task_id = state["task_id"]
        planned = state.get("planned_steps") or []
        completed_ids = list(state.get("completed_step_ids") or [])
        retry_ids = list(state.get("pending_retry_ids") or [])
        existing_results = list(state.get("agent_results") or [])
        exec_count = int(state.get("execution_count", 0))

        wave = _select_next_wave(planned, completed_ids, retry_ids)
        if not wave or exec_count >= MAX_AGENT_EXECUTIONS:
            return {"pending_retry_ids": []}

        # Respect remaining execution budget
        available_slots = max(1, MAX_AGENT_EXECUTIONS - exec_count)
        wave = wave[:available_slots]

        wave_results: List[AgentResult] = []
        if len(wave) == 1:
            step = wave[0]
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(_execute_single_step, step, state)
                    wave_results.append(fut.result(timeout=agent_timeout_s))
            except FuturesTimeoutError:
                wave_results.append(
                    AgentResult(
                        step_id=step["step_id"],
                        agent_name=step["agent_name"],
                        task_assigned=step["task_assigned"],
                        status="Failed",
                        result="",
                        error=f"Agent '{step['agent_name']}' timed out after {agent_timeout_s}s.",
                        duration_ms=round(agent_timeout_s * 1000.0, 2),
                    )
                )
            except Exception as exc:
                wave_results.append(
                    AgentResult(
                        step_id=step["step_id"],
                        agent_name=step["agent_name"],
                        task_assigned=step["task_assigned"],
                        status="Failed",
                        result="",
                        error=sanitize_agent_log(exc),
                    )
                )
        else:
            # Execute independent wave steps safely in parallel
            with ThreadPoolExecutor(max_workers=min(4, len(wave))) as pool:
                futures = [
                    (step, pool.submit(_execute_single_step, step, state))
                    for step in wave
                ]
                for step, fut in futures:
                    try:
                        wave_results.append(fut.result(timeout=agent_timeout_s))
                    except FuturesTimeoutError:
                        wave_results.append(
                            AgentResult(
                                step_id=step["step_id"],
                                agent_name=step["agent_name"],
                                task_assigned=step["task_assigned"],
                                status="Failed",
                                result="",
                                error=f"Agent '{step['agent_name']}' timed out after {agent_timeout_s}s.",
                                duration_ms=round(agent_timeout_s * 1000.0, 2),
                            )
                        )
                    except Exception as exc:
                        wave_results.append(
                            AgentResult(
                                step_id=step["step_id"],
                                agent_name=step["agent_name"],
                                task_assigned=step["task_assigned"],
                                status="Failed",
                                result="",
                                error=sanitize_agent_log(exc),
                            )
                        )

        charts = list(state.get("charts") or [])
        pending_action: Optional[Dict[str, Any]] = None
        for res in wave_results:
            task_manager.append_agent_result(task_id, res)
            if agent_run_observer is not None:
                try:
                    agent_run_observer(
                        {
                            "execution_id": execution_id,
                            "thread_id": state.get("thread_id", "default"),
                            "task_id": task_id,
                            "agent_name": res.agent_name,
                            "step_id": res.step_id,
                            "status": res.status,
                            "latency_ms": float(res.duration_ms or 0.0),
                            "sources_count": len(res.sources or []),
                            "was_parallel": len(wave) > 1,
                            "error": res.error,
                        }
                    )
                except Exception:
                    pass
            res_dict = res.model_dump()
            # Replace previous entry if this was a retry or resumed step for the same step_id
            existing_results = [
                r for r in existing_results if r.get("step_id") != res.step_id
            ]
            existing_results.append(res_dict)
            if res.artifacts.get("charts"):
                charts.extend(res.artifacts["charts"])
            if res.status == "Approval Required" and res.artifacts.get("pending_action") and pending_action is None:
                pending_action = res.artifacts["pending_action"]

        if pending_action is not None:
            task_manager.update_task(
                task_id,
                status="Approval Required",
                supervisor_status="Approval Required",
            )
            return {
                "agent_results": existing_results,
                "execution_count": exec_count + len(wave_results),
                "pending_retry_ids": [],
                "charts": charts,
                "approval_required": True,
                "pending_action": pending_action,
            }

        return {
            "agent_results": existing_results,
            "execution_count": exec_count + len(wave_results),
            "pending_retry_ids": [],
            "charts": charts,
            "approval_required": False,
            "pending_action": None,
        }

    def after_dispatcher_route(state: MultiAgentState) -> str:
        if state.get("approval_required") and state.get("pending_action"):
            return END
        return "result_validation_node"

    # 4. Result Validation Node
    def result_validation_node(state: MultiAgentState) -> Dict[str, Any]:
        planned = state.get("planned_steps") or []
        results = state.get("agent_results") or []
        completed_ids = list(state.get("completed_step_ids") or [])
        retry_counts = dict(state.get("retry_counts") or {})
        pending_retries: List[str] = []

        by_step = {r["step_id"]: r for r in results}
        for step in planned:
            sid = step["step_id"]
            res = by_step.get(sid)
            if res is None:
                continue
            if res["status"] in ("Completed", "Partially Completed", "Rejected"):
                if sid not in completed_ids:
                    completed_ids.append(sid)
            elif res["status"] == "Failed":
                # Do not retry missing-input deterministic failures (no PDF / no CSV)
                err_lower = str(res.get("error") or "").lower()
                non_retryable = ("no pdf" in err_lower) or ("no csv" in err_lower)
                if not non_retryable and retry_counts.get(sid, 0) < MAX_STEP_RETRIES:
                    retry_counts[sid] = retry_counts.get(sid, 0) + 1
                    pending_retries.append(sid)
                else:
                    # Mark as terminal so wave loop finishes cleanly with partial results
                    if sid not in completed_ids:
                        completed_ids.append(sid)

        return {
            "completed_step_ids": completed_ids,
            "retry_counts": retry_counts,
            "pending_retry_ids": pending_retries,
        }

    def after_validation_route(state: MultiAgentState) -> str:
        if int(state.get("execution_count", 0)) >= MAX_AGENT_EXECUTIONS:
            return "response_synthesis_node"
        if state.get("pending_retry_ids"):
            return "agent_dispatcher_node"
        planned = state.get("planned_steps") or []
        done = set(state.get("completed_step_ids") or [])
        if any(s["step_id"] not in done for s in planned):
            return "agent_dispatcher_node"
        return "response_synthesis_node"

    # 5. Response Synthesis Node
    def response_synthesis_node(state: MultiAgentState) -> Dict[str, Any]:
        task_id = state["task_id"]
        raw_results = state.get("agent_results") or []
        parsed_results = [AgentResult(**r) for r in raw_results]

        final_text = run_response_synthesis_agent(
            query=state.get("query", ""),
            agent_results=parsed_results,
            llm=llm,
            memory_context=str(state.get("memory_context") or ""),
        )

        completed_n = sum(1 for r in parsed_results if r.status == "Completed")
        partial_n = sum(1 for r in parsed_results if r.status == "Partially Completed")
        rejected_n = sum(1 for r in parsed_results if r.status == "Rejected")
        failed_n = sum(1 for r in parsed_results if r.status == "Failed")

        overall: TaskStatus
        if completed_n > 0 and failed_n == 0 and partial_n == 0 and rejected_n == 0:
            overall = "Completed"
        elif completed_n == 0 and partial_n == 0:
            overall = "Rejected" if (rejected_n > 0 and failed_n == 0) else "Failed"
        else:
            overall = "Partially Completed"

        total_ms = round(
            (time.perf_counter() - float(state.get("started_at") or time.perf_counter())) * 1000.0,
            2,
        )
        task_manager.update_task(
            task_id,
            status=overall,
            supervisor_status=overall,
            final_result=final_text,
            duration_ms=total_ms,
        )
        return {
            "overall_status": overall,
            "supervisor_status": overall,
            "final_answer": final_text,
        }

    wf = StateGraph(MultiAgentState)
    wf.add_node("supervisor_node", supervisor_node)
    wf.add_node("planning_node", planning_node)
    wf.add_node("agent_dispatcher_node", agent_dispatcher_node)
    wf.add_node("result_validation_node", result_validation_node)
    wf.add_node("response_synthesis_node", response_synthesis_node)

    wf.add_edge(START, "supervisor_node")
    wf.add_conditional_edges(
        "supervisor_node",
        after_supervisor_route,
        {
            "planning_node": "planning_node",
            "agent_dispatcher_node": "agent_dispatcher_node",
        },
    )
    wf.add_edge("planning_node", "agent_dispatcher_node")
    wf.add_conditional_edges(
        "agent_dispatcher_node",
        after_dispatcher_route,
        {
            "result_validation_node": "result_validation_node",
            END: END,
        },
    )
    wf.add_conditional_edges(
        "result_validation_node",
        after_validation_route,
        {
            "agent_dispatcher_node": "agent_dispatcher_node",
            "response_synthesis_node": "response_synthesis_node",
        },
    )
    wf.add_edge("response_synthesis_node", END)

    return wf.compile(checkpointer=False)


def run_multi_agent_workflow(
    *,
    query: str,
    thread_id: str,
    messages: Sequence[BaseMessage],
    llm: Any,
    task_manager: TaskExecutionManager,
    builtin_tools: Sequence[BaseTool],
    mcp_manager: Optional[MCPConnectionManager] = None,
    hybrid_index: Optional[HybridRetrieverIndex] = None,
    doc_filename: str = "uploaded.pdf",
    dataframe: Optional[pd.DataFrame] = None,
    dataset_filename: str = "dataset.csv",
    approved_mcp_tools: Sequence[str] = (),
    rag_config: RAGConfig = DEFAULT_RAG_CONFIG,
    agent_timeout_s: float = DEFAULT_AGENT_TIMEOUT_S,
    memory_context: str = "",
    preapproved_actions: Optional[Dict[str, str]] = None,
    medium_risk_policy: Optional[str] = None,
    existing_task_id: Optional[str] = None,
    resume_snapshot: Optional[Dict[str, Any]] = None,
    agent_run_observer: Optional[Callable[[Dict[str, Any]], None]] = None,
    execution_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a full or resumed collaborative multi-agent task and return structured task summary."""
    task_id = existing_task_id or task_manager.create_task(thread_id=thread_id, query_preview=query)
    app = create_multi_agent_workflow(
        llm=llm,
        task_manager=task_manager,
        builtin_tools=builtin_tools,
        mcp_manager=mcp_manager,
        hybrid_index=hybrid_index,
        doc_filename=doc_filename,
        dataframe=dataframe,
        dataset_filename=dataset_filename,
        rag_config=rag_config,
        agent_timeout_s=agent_timeout_s,
        agent_run_observer=agent_run_observer,
        execution_id=execution_id,
    )
    snap = dict(resume_snapshot or {})
    merged_actions = dict(snap.get("preapproved_actions") or {})
    merged_actions.update(preapproved_actions or {})

    invoke_state: Dict[str, Any] = {
        "task_id": task_id,
        "thread_id": str(thread_id),
        "query": query,
        "messages": list(messages),
        "has_document": hybrid_index is not None,
        "doc_filename": doc_filename,
        "has_dataset": dataframe is not None and not dataframe.empty,
        "dataset_filename": dataset_filename,
        "approved_mcp_tools": list(approved_mcp_tools),
        "started_at": snap.get("started_at") or time.perf_counter(),
        "memory_context": memory_context,
        "preapproved_actions": merged_actions,
        "medium_risk_policy": medium_risk_policy,
    }
    if snap.get("planned_steps"):
        invoke_state["planned_steps"] = snap["planned_steps"]
        invoke_state["selected_agents"] = snap.get("selected_agents") or []
        invoke_state["completed_step_ids"] = snap.get("completed_step_ids") or []
        invoke_state["agent_results"] = snap.get("agent_results") or []
        invoke_state["retry_counts"] = snap.get("retry_counts") or {}
        invoke_state["pending_retry_ids"] = []
        invoke_state["execution_count"] = int(snap.get("execution_count", 0))
        invoke_state["charts"] = snap.get("charts") or []
        invoke_state["needs_planning"] = False

    with langsmith_trace_scope(
        name="multi_agent_workflow",
        run_type="chain",
        thread_id=str(thread_id),
        metadata={"task_id": task_id, "has_document": hybrid_index is not None},
        tags=["multi_agent"],
    ):
        out = app.invoke(invoke_state)
    record = task_manager.get_task_result(task_id) or {}
    record["charts"] = out.get("charts") or []
    record["approval_required"] = bool(out.get("approval_required", False))
    record["pending_action"] = out.get("pending_action")
    if record["approval_required"]:
        record["workflow_snapshot"] = {
            "task_id": task_id,
            "query": query,
            "selected_agents": out.get("selected_agents") or [],
            "planned_steps": out.get("planned_steps") or [],
            "completed_step_ids": out.get("completed_step_ids") or [],
            "agent_results": out.get("agent_results") or [],
            "retry_counts": out.get("retry_counts") or {},
            "execution_count": int(out.get("execution_count", 0)),
            "charts": out.get("charts") or [],
            "preapproved_actions": merged_actions,
            "pending_action": out.get("pending_action"),
        }
    return record
