"""Structured Agent Communication Schemas & Task Execution Manager for Feature 4."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import re
import threading
import uuid
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger("multi_utility.agents")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

TaskStatus = Literal[
    "Pending",
    "Running",
    "Completed",
    "Failed",
    "Partially Completed",
    "Approval Required",
    "Rejected",
]

SpecializedAgentName = Literal[
    "research_agent",
    "document_agent",
    "data_analysis_agent",
    "coding_agent",
    "planning_agent",
    "response_synthesis_agent",
]

WorkerAgentName = Literal[
    "research_agent",
    "document_agent",
    "data_analysis_agent",
    "coding_agent",
]


def sanitize_agent_log(text: Any) -> str:
    """Redact potential API keys, bearer tokens, or credentials before logging."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    raw = re.sub(r"(gsk_|lsv2_pt_|sk-|Bearer\s+)[A-Za-z0-9_\-]+", "[REDACTED]", raw)
    raw = re.sub(
        r"(apikey|api_key|token|secret|password)=[^&\s]+",
        r"\1=[REDACTED]",
        raw,
        flags=re.IGNORECASE,
    )
    return raw[:350]


class PlannedAgentStep(BaseModel):
    """Single step assigned by Supervisor or Planning Agent."""

    step_id: str = Field(description="Unique short step identifier, e.g. 'step_1'.")
    agent_name: WorkerAgentName = Field(
        description="Target worker agent: research_agent, document_agent, data_analysis_agent, or coding_agent."
    )
    task_assigned: str = Field(
        description="Scoped subtask instruction for this agent (only necessary context)."
    )
    depends_on: List[str] = Field(
        default_factory=list,
        description="Step IDs whose outputs must complete before this step runs.",
    )
    parallel_group: int = Field(
        default=1,
        ge=1,
        description="Execution wave index; steps in the same wave with satisfied dependencies can run in parallel.",
    )


class SupervisorDecision(BaseModel):
    """Structured output returned by the Supervisor Agent."""

    complexity: Literal["simple", "moderate", "complex"] = Field(
        description="Estimated task complexity."
    )
    needs_planning: bool = Field(
        description="True for complex multi-step requests that benefit from Planning Agent decomposition."
    )
    selected_agents: List[WorkerAgentName] = Field(
        default_factory=list,
        description="Specialized worker agents required for this task.",
    )
    direct_steps: List[PlannedAgentStep] = Field(
        default_factory=list,
        description="Direct execution steps when needs_planning is False.",
    )
    rationale: str = Field(
        default="",
        description="Short non-sensitive coordination summary.",
    )


class ExecutionPlanOutput(BaseModel):
    """Structured output returned by the Planning Agent."""

    steps: List[PlannedAgentStep] = Field(
        default_factory=list,
        description="Ordered and parallelizable execution plan.",
    )
    plan_summary: str = Field(
        default="",
        description="Brief explanation of task decomposition and dependencies.",
    )


class AgentResult(BaseModel):
    """Structured output contract returned by every specialized agent."""

    step_id: str = ""
    agent_name: str
    task_assigned: str
    status: TaskStatus
    result: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None
    duration_ms: float = 0.0
    artifacts: Dict[str, Any] = Field(default_factory=dict)


class TaskExecutionManager:
    """Thread-safe lifecycle manager for multi-agent tasks and execution history."""

    def __init__(self, max_records: int = 200) -> None:
        self._lock = threading.RLock()
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._max_records = max_records

    def create_task(self, *, thread_id: str, query_preview: str = "") -> str:
        task_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record = {
            "task_id": task_id,
            "thread_id": str(thread_id),
            "status": "Pending",
            "supervisor_status": "Pending",
            "selected_agents": [],
            "planned_steps": [],
            "agent_results": [],
            "completed_count": 0,
            "failed_count": 0,
            "pending_approval_ids": [],
            "final_result": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
            "duration_ms": 0.0,
            "query_length": len(query_preview or ""),
        }
        with self._lock:
            self._tasks[task_id] = record
            self._order.append(task_id)
            while len(self._order) > self._max_records:
                oldest = self._order.pop(0)
                self._tasks.pop(oldest, None)
        logger.info("task_created task_id=%s status=Pending", task_id[:8])
        return task_id

    def update_task(self, task_id: str, **updates: Any) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return None
            for k, v in updates.items():
                if k == "error" and v:
                    rec[k] = sanitize_agent_log(v)
                else:
                    rec[k] = v
            rec["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            return dict(rec)

    def append_agent_result(self, task_id: str, agent_result: AgentResult) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return
            entry = agent_result.model_dump()
            if entry.get("error"):
                entry["error"] = sanitize_agent_log(entry["error"])
            rec["agent_results"].append(entry)
            latest_by_step: Dict[str, str] = {}
            for idx, r in enumerate(rec["agent_results"]):
                step_key = r.get("step_id") or f"__idx_{idx}"
                latest_by_step[step_key] = r["status"]
            rec["completed_count"] = sum(1 for st in latest_by_step.values() if st == "Completed")
            rec["failed_count"] = sum(1 for st in latest_by_step.values() if st == "Failed")
            rec["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        logger.info(
            "agent_finished task_id=%s agent=%s status=%s duration_ms=%.2f",
            task_id[:8],
            agent_result.agent_name,
            agent_result.status,
            agent_result.duration_ms,
        )

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return None
            return {
                "task_id": rec["task_id"],
                "thread_id": rec["thread_id"],
                "status": rec["status"],
                "supervisor_status": rec["supervisor_status"],
                "selected_agents": list(rec["selected_agents"]),
                "planned_steps": list(rec["planned_steps"]),
                "completed_count": rec["completed_count"],
                "failed_count": rec["failed_count"],
                "pending_approval_ids": list(rec.get("pending_approval_ids") or []),
                "error": rec["error"],
                "created_at": rec["created_at"],
                "updated_at": rec["updated_at"],
                "duration_ms": rec["duration_ms"],
            }

    def get_execution_history(self, task_id: str) -> Optional[List[Dict[str, Any]]]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return None
            return [dict(item) for item in rec["agent_results"]]

    def get_task_result(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return None
            return {
                "task_id": rec["task_id"],
                "status": rec["status"],
                "supervisor_status": rec["supervisor_status"],
                "selected_agents": list(rec["selected_agents"]),
                "planned_steps": list(rec["planned_steps"]),
                "agent_results": [dict(r) for r in rec["agent_results"]],
                "completed_count": rec["completed_count"],
                "failed_count": rec["failed_count"],
                "pending_approval_ids": list(rec.get("pending_approval_ids") or []),
                "final_result": rec["final_result"],
                "error": rec["error"],
                "duration_ms": rec["duration_ms"],
            }

    def list_tasks(self, thread_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            ids = list(reversed(self._order))
            out: List[Dict[str, Any]] = []
            for tid in ids:
                rec = self._tasks.get(tid)
                if not rec:
                    continue
                if thread_id and rec["thread_id"] != str(thread_id):
                    continue
                out.append(self.get_task_status(tid))  # type: ignore[arg-type]
                if len(out) >= limit:
                    break
            return out
