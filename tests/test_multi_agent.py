"""Comprehensive tests for Feature 4: Multi-Agent Collaboration System."""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ["LANGSMITH_TRACING"] = "false"

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
import pandas as pd
from starlette.testclient import TestClient

from backend.app import chatbot_backend as cb
from backend.app import mcp_api
from backend.mcp import mcp_manager as mm
from backend.agents import multi_agent_agents as maa
from backend.agents import multi_agent_graph as mag
from backend.agents import multi_agent_models as mam
from backend.rag import rag_pipeline as rp
from backend.agents import router


class _StructuredStub:
    def __init__(self, schema, handler):
        self._schema = schema
        self._handler = handler

    def invoke(self, messages):
        return self._handler(self._schema, messages)


class _BoundStub:
    def __init__(self, tool_msg):
        self._msg = tool_msg

    def invoke(self, messages, config=None):
        return self._msg


class _MultiAgentLLMStub:
    """Configurable LLM stub for Supervisor, Planning, Specialized Agents, and Synthesis."""

    def __init__(self, *, structured_handler, tool_msg=None, invoke_handler=None):
        self._structured_handler = structured_handler
        self._tool_msg = tool_msg or AIMessage(content="")
        self._invoke_handler = invoke_handler or (lambda msgs: AIMessage(content="Synthesized result."))

    def with_structured_output(self, schema):
        return _StructuredStub(schema, self._structured_handler)

    def bind_tools(self, tools):
        return _BoundStub(self._tool_msg)

    def invoke(self, messages, config=None):
        return self._invoke_handler(messages)


class TestDataAnalysisAndCodingAgents(unittest.TestCase):
    def test_csv_and_excel_data_analysis_agent(self):
        csv_bytes = b"Month,Revenue,Expenses\nJan,1000,400\nJan,1000,400\nFeb,1500,500\nMar,2200,700\n"
        df_csv = maa.parse_tabular_bytes(csv_bytes, "sales.csv")
        self.assertEqual(len(df_csv), 4)

        # Also verify Excel (.xlsx) parsing via openpyxl
        buf = io.BytesIO()
        df_csv.to_excel(buf, index=False)
        df_xlsx = maa.parse_tabular_bytes(buf.getvalue(), "sales.xlsx")
        self.assertEqual(list(df_xlsx.columns), ["Month", "Revenue", "Expenses"])

        llm = _MultiAgentLLMStub(
            structured_handler=lambda s, m: None,
            invoke_handler=lambda m: AIMessage(content="Revenue grew +120% from Jan to Mar after removing 1 duplicate row."),
        )
        res = maa.run_data_analysis_agent(
            task="Analyze revenue trend",
            dataframe=df_xlsx,
            dataset_filename="sales.xlsx",
            llm=llm,
        )
        self.assertEqual(res.status, "Completed")
        self.assertEqual(res.artifacts["cleaning_report"]["duplicates_removed"], 1)
        self.assertEqual(res.artifacts["cleaning_report"]["rows_after"], 3)
        self.assertGreaterEqual(len(res.artifacts["charts"]), 1)
        self.assertIn("Revenue grew", res.result)

    def test_coding_agent_static_ast_check_without_host_execution(self):
        llm = _MultiAgentLLMStub(
            structured_handler=lambda s, m: None,
            invoke_handler=lambda m: AIMessage(content="Missing colon after function definition."),
        )
        res = maa.run_coding_agent(
            task="Debug this code:\n```python\ndef broken()\n    return 1\n```",
            llm=llm,
        )
        self.assertEqual(res.status, "Completed")
        self.assertTrue(any("SyntaxError" in str(s) for s in res.sources))


class TestMultiAgentOrchestration(unittest.TestCase):
    def setUp(self):
        self.task_mgr = mam.TaskExecutionManager()

        @tool
        def web_search(query: str) -> str:
            """Search web."""
            return f"Web search snippet for: {query}"

        @tool
        def calculator(first_num: float, second_num: float, operation: str) -> dict:
            """Calculator."""
            return {"result": first_num + second_num}

        self.builtin_tools = [web_search, calculator]

        self._tmp = tempfile.TemporaryDirectory()
        cfg_path = Path(self._tmp.name) / "mcp_servers.json"
        cfg_path.write_text('{"servers": {}, "tool_permissions": {}}', encoding="utf-8")

        def _mcp_fetcher(sid, conn):
            @tool
            def fetch_wikipedia_summary(topic: str) -> str:
                """Wiki lookup."""
                return f"Wikipedia summary for {topic}: AI orchestration platform."

            return [fetch_wikipedia_summary]

        self.mcp_mgr = mm.MCPConnectionManager(config_path=cfg_path, tool_fetcher=_mcp_fetcher)
        self.mcp_mgr.register_server(
            "wiki_mcp",
            {"transport": "http", "url": "https://wiki.example.com/mcp"},
        )

    def tearDown(self):
        self.mcp_mgr.shutdown()
        self._tmp.cleanup()

    def test_sequential_execution_and_document_rag_integration(self):
        docs = [
            Document(
                page_content="Project Phoenix budget is 4.5 million USD.",
                metadata={"filename": "phoenix.pdf", "page": 0, "chunk_id": "chunk_1"},
            )
        ]

        class _VStore:
            def similarity_search_with_score(self, q, k=8):
                return [(docs[0], 0.1)]

        idx = rp.HybridRetrieverIndex(_VStore(), documents=docs, filename="phoenix.pdf")
        seen_research_tasks = []

        def structured_handler(schema, messages):
            if schema is mam.SupervisorDecision:
                return mam.SupervisorDecision(
                    complexity="complex",
                    needs_planning=True,
                    selected_agents=["document_agent", "research_agent"],
                )
            if schema is mam.ExecutionPlanOutput:
                return mam.ExecutionPlanOutput(
                    steps=[
                        mam.PlannedAgentStep(
                            step_id="step_1",
                            agent_name="document_agent",
                            task_assigned="Find Project Phoenix budget from PDF",
                            parallel_group=1,
                        ),
                        mam.PlannedAgentStep(
                            step_id="step_2",
                            agent_name="research_agent",
                            task_assigned="Compare budget against industry benchmarks online",
                            depends_on=["step_1"],
                            parallel_group=2,
                        ),
                    ]
                )
            if schema is rp.RelevanceGradeOutput:
                return rp.RelevanceGradeOutput(
                    grades=[rp.ChunkRelevanceItem(chunk_index=1, relevant=True)],
                    sufficient_evidence=True,
                )
            if schema is rp.HallucinationCheckOutput:
                return rp.HallucinationCheckOutput(is_grounded=True)
            raise AssertionError(schema)

        def invoke_handler(messages):
            joined = " ".join(str(m.content) for m in messages)
            if "Document QA Assistant" in joined:
                return AIMessage(content="Project Phoenix budget is 4.5 million USD [S1].")
            if "Research Agent summarizing" in joined:
                seen_research_tasks.append(joined)
                return AIMessage(content="Benchmark comparison completed using web_search.")
            return AIMessage(content="Combined synthesis: Budget is 4.5 million USD [S1], benchmarked online.")

        llm = _MultiAgentLLMStub(
            structured_handler=structured_handler,
            tool_msg=AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "fetch_wikipedia_summary",
                        "args": {"topic": "Project management"},
                        "id": "call_wiki",
                        "type": "tool_call",
                    }
                ],
            ),
            invoke_handler=invoke_handler,
        )

        res = mag.run_multi_agent_workflow(
            query="Find the Phoenix budget in the PDF and then compare it with benchmarks",
            thread_id="seq-test-1",
            messages=[HumanMessage(content="Find the Phoenix budget in the PDF and then compare it with benchmarks")],
            llm=llm,
            task_manager=self.task_mgr,
            builtin_tools=self.builtin_tools,
            mcp_manager=self.mcp_mgr,
            hybrid_index=idx,
            doc_filename="phoenix.pdf",
        )

        self.assertEqual(res["status"], "Completed")
        self.assertEqual(res["completed_count"], 2)
        self.assertEqual(res["failed_count"], 0)
        self.assertEqual(len(seen_research_tasks), 1)
        # Sequential step_2 received scoped context from step_1
        self.assertIn("4.5 million USD", seen_research_tasks[0])
        self.assertIn("Combined synthesis", res["final_result"])

    def test_parallel_execution_runs_independent_wave_concurrently(self):
        active_threads = []
        barrier = threading.Barrier(2, timeout=3.0)

        def slow_research(*args, **kwargs):
            active_threads.append(threading.current_thread().name)
            barrier.wait()  # Would deadlock/timeout if NOT running in parallel!
            return mam.AgentResult(
                step_id=kwargs.get("step_id", "s1"),
                agent_name="research_agent",
                task_assigned="r",
                status="Completed",
                result="Research done",
            )

        def slow_coding(*args, **kwargs):
            active_threads.append(threading.current_thread().name)
            barrier.wait()
            return mam.AgentResult(
                step_id=kwargs.get("step_id", "s2"),
                agent_name="coding_agent",
                task_assigned="c",
                status="Completed",
                result="Code done",
            )

        def structured_handler(schema, messages):
            return mam.SupervisorDecision(
                complexity="moderate",
                needs_planning=False,
                selected_agents=["research_agent", "coding_agent"],
                direct_steps=[
                    mam.PlannedAgentStep(
                        step_id="s1",
                        agent_name="research_agent",
                        task_assigned="Research Python asyncio",
                        parallel_group=1,
                    ),
                    mam.PlannedAgentStep(
                        step_id="s2",
                        agent_name="coding_agent",
                        task_assigned="Write asyncio example",
                        parallel_group=1,
                    ),
                ],
            )

        llm = _MultiAgentLLMStub(
            structured_handler=structured_handler,
            invoke_handler=lambda m: AIMessage(content="Parallel research and code synthesized."),
        )

        with (
            patch.object(mag, "run_research_agent", side_effect=slow_research),
            patch.object(mag, "run_coding_agent", side_effect=slow_coding),
        ):
            res = mag.run_multi_agent_workflow(
                query="Research Python asyncio and write an example",
                thread_id="parallel-test-1",
                messages=[HumanMessage(content="Research Python asyncio and write an example")],
                llm=llm,
                task_manager=self.task_mgr,
                builtin_tools=self.builtin_tools,
            )

        self.assertEqual(res["status"], "Completed")
        self.assertEqual(res["completed_count"], 2)
        self.assertEqual(len(set(active_threads)), 2)

    def test_agent_failure_partial_results_and_retry_limit(self):
        attempts = {"coding": 0}

        def always_failing_coding(*args, **kwargs):
            attempts["coding"] += 1
            raise RuntimeError("Simulated coding agent failure")

        def ok_research(*args, **kwargs):
            return mam.AgentResult(
                step_id=kwargs.get("step_id", "s1"),
                agent_name="research_agent",
                task_assigned="r",
                status="Completed",
                result="Found official docs.",
            )

        def structured_handler(schema, messages):
            return mam.SupervisorDecision(
                complexity="complex",
                needs_planning=False,
                selected_agents=["research_agent", "coding_agent"],
                direct_steps=[
                    mam.PlannedAgentStep(
                        step_id="s1",
                        agent_name="research_agent",
                        task_assigned="Search docs",
                        parallel_group=1,
                    ),
                    mam.PlannedAgentStep(
                        step_id="s2",
                        agent_name="coding_agent",
                        task_assigned="Generate sample",
                        parallel_group=1,
                    ),
                ],
            )

        llm = _MultiAgentLLMStub(
            structured_handler=structured_handler,
            invoke_handler=lambda m: AIMessage(content="Partial output: Found official docs; coding step failed."),
        )

        with (
            patch.object(mag, "run_research_agent", side_effect=ok_research),
            patch.object(mag, "run_coding_agent", side_effect=always_failing_coding),
        ):
            res = mag.run_multi_agent_workflow(
                query="Search docs and write code",
                thread_id="partial-test-1",
                messages=[HumanMessage(content="Search docs and write code")],
                llm=llm,
                task_manager=self.task_mgr,
                builtin_tools=self.builtin_tools,
            )

        self.assertEqual(res["status"], "Partially Completed")
        self.assertEqual(res["completed_count"], 1)
        self.assertEqual(res["failed_count"], 1)
        # Initial attempt + 1 bounded retry = 2
        self.assertEqual(attempts["coding"], 1 + mag.MAX_STEP_RETRIES)
        self.assertIn("Partial output", res["final_result"])


class TestRouterBackendAndAPIIntegration(unittest.TestCase):
    def setUp(self):
        self._orig_chatbot = cb.chatbot
        self._orig_task_mgr = cb.task_manager
        cb.task_manager = mam.TaskExecutionManager()
        cb.chatbot = cb.graph.compile(checkpointer=MemorySaver())

    def tearDown(self):
        cb.chatbot = self._orig_chatbot
        cb.task_manager = self._orig_task_mgr

    def test_router_routes_coding_and_dataset_queries_to_multi_agent(self):
        def structured_handler(schema, messages):
            if schema is mam.SupervisorDecision:
                return mam.SupervisorDecision(
                    complexity="moderate",
                    needs_planning=False,
                    selected_agents=["coding_agent"],
                    direct_steps=[
                        mam.PlannedAgentStep(
                            step_id="step_1",
                            agent_name="coding_agent",
                            task_assigned="Explain this Python code",
                            parallel_group=1,
                        )
                    ],
                )
            return router.RouteDecision(
                route="MULTI_STEP_TASK",
                intent="coding_agent_task",
                reason="Coding task",
            )

        fake_llm = _MultiAgentLLMStub(
            structured_handler=structured_handler,
            invoke_handler=lambda m: AIMessage(content="This function returns 42."),
        )
        with (
            patch.object(cb, "get_llm", return_value=fake_llm),
            patch.object(cb, "get_mcp_tools", return_value=[]),
            patch.object(cb, "thread_has_document", return_value=False),
            patch.object(cb, "thread_has_dataset", return_value=False),
        ):
            out = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Explain this code:\n```python\ndef f(): return 42\n```")]},
                config={"configurable": {"thread_id": "router-ma-coding-1"}},
            )
        self.assertEqual(out["route"], "MULTI_STEP_TASK")
        self.assertEqual(out["agent_activity"]["status"], "Completed")
        self.assertIn("coding_agent", out["agent_activity"]["selected_agents"])
        self.assertIn("42", out["messages"][-1].content)

    def test_multi_agent_rest_api_endpoints(self):
        fake_llm = _MultiAgentLLMStub(
            structured_handler=lambda s, m: mam.SupervisorDecision(
                complexity="simple",
                needs_planning=False,
                selected_agents=["coding_agent"],
                direct_steps=[
                    mam.PlannedAgentStep(
                        step_id="step_1",
                        agent_name="coding_agent",
                        task_assigned="Write hello world",
                        parallel_group=1,
                    )
                ],
            ),
            invoke_handler=lambda m: AIMessage(content="print('hello world')"),
        )
        app = mcp_api.create_mcp_app()
        client = TestClient(app)
        tok, _, _ = mcp_api.auth_manager.create_access_token(user_id="ma_tester", role="user")
        hdr = {"Authorization": f"Bearer {tok}"}

        with patch.object(cb, "get_llm", return_value=fake_llm):
            r_start = client.post(
                "/agents/tasks",
                headers=hdr,
                json={"query": "Write Python hello world", "thread_id": "api-ma-1"},
            )
        self.assertEqual(r_start.status_code, 200)
        task_id = r_start.json()["task_id"]

        r_status = client.get(f"/agents/tasks/{task_id}", headers=hdr)
        self.assertEqual(r_status.status_code, 200)
        self.assertEqual(r_status.json()["status"], "Completed")

        r_hist = client.get(f"/agents/tasks/{task_id}/history", headers=hdr)
        self.assertEqual(r_hist.status_code, 200)
        self.assertEqual(r_hist.json()["count"], 1)

        r_res = client.get(f"/agents/tasks/{task_id}/result", headers=hdr)
        self.assertEqual(r_res.status_code, 200)
        self.assertIn("hello world", r_res.json()["final_result"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
