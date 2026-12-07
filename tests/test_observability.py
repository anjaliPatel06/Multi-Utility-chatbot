"""Comprehensive tests for Feature 7: Observability and Evaluation System."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from starlette.testclient import TestClient

from backend.app import chatbot_backend as cb
from backend.services.evaluation import DEFAULT_AGENT_EVAL_DATASET, DEFAULT_RAG_EVAL_DATASET, EvaluationManager
from backend.app import mcp_api
from backend.mcp import mcp_manager as mm
from backend.services.observability import (
    ObservabilityManager,
    estimate_llm_cost,
    extract_token_usage_from_message,
    get_langsmith_config_status,
    langsmith_trace_scope,
    sanitize_observability_text,
    sanitize_trace_data,
)
from backend.rag.rag_pipeline import RAGConfig
from backend.agents.router import RouteDecision


class _StubChatLLM:
    def __init__(self, *, structured_fn, tool_msg_fn=None, answer_fn=None):
        self._structured_fn = structured_fn
        self._tool_msg_fn = tool_msg_fn or (lambda _m: AIMessage(content="Direct answer"))
        self._answer_fn = answer_fn or (lambda _m: AIMessage(content="Final answer"))

    def with_structured_output(self, schema):
        class _Runner:
            def __init__(self, outer, sch):
                self.outer = outer
                self.sch = sch

            def invoke(self, messages, **_kwargs):
                return self.outer._structured_fn(self.sch, messages)

        return _Runner(self, schema)

    def bind_tools(self, _tools):
        class _Bound:
            def __init__(self, outer):
                self.outer = outer

            def invoke(self, messages, **_kwargs):
                return self.outer._tool_msg_fn(messages)

        return _Bound(self)

    def invoke(self, messages, **_kwargs):
        return self._answer_fn(messages)


class Feature7ObservabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="f7_obs_")
        self.db_path = Path(self.tmpdir) / "obs_test.db"
        self.obs = ObservabilityManager(
            db_path=self.db_path,
            failure_rate_threshold=0.30,
            agent_fail_streak_threshold=3,
            high_latency_ms_threshold=5000.0,
            token_budget_threshold=1000,
            alert_cooldown_seconds=3600,
        )
        self.eval_mgr = EvaluationManager(db_path=self.db_path)

    def tearDown(self) -> None:
        try:
            self.eval_mgr.close()
        except Exception:
            pass
        try:
            self.obs.close()
        except Exception:
            pass
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # 1. LangSmith Config & Trace Redaction
    def test_langsmith_configuration_and_sanitization(self) -> None:
        with patch.dict(
            os.environ,
            {
                "LANGSMITH_TRACING": "true",
                "LANGSMITH_API_KEY": "lsv2_pt_dummysecret123456",
                "LANGSMITH_PROJECT": "multi-utility-test",
                "APP_DISABLE_TRACING": "0",
            },
            clear=False,
        ):
            status = get_langsmith_config_status()
            self.assertTrue(status["enabled"])
            self.assertTrue(status["api_key_configured"])
            self.assertEqual(status["project"], "multi-utility-test")
            self.assertNotIn("lsv2_pt_dummysecret123456", str(status))

        with patch.dict(os.environ, {"APP_DISABLE_TRACING": "1"}, clear=False):
            status_off = get_langsmith_config_status()
            self.assertFalse(status_off["enabled"])
            with langsmith_trace_scope(
                name="test_scope",
                metadata={"query": "hello gsk_1234567890abcdef", "api_key": "secret"},
            ) as span:
                self.assertIsNone(span["trace_id"])

        raw = "Call with gsk_abcdefghijklmnop and Bearer secret.token <think>private chain</think>!"
        cleaned = sanitize_observability_text(raw)
        self.assertNotIn("gsk_", cleaned)
        self.assertNotIn("secret.token", cleaned)
        self.assertNotIn("<think>", cleaned)
        self.assertNotIn("private chain", cleaned)

        sanitized_dict = sanitize_trace_data(
            {"api_key": "abc", "token": "xyz", "nested": {"query": "sk-1234567890abcdef"}}
        )
        self.assertEqual(sanitized_dict["api_key"], "[REDACTED]")
        self.assertEqual(sanitized_dict["token"], "[REDACTED]")
        self.assertNotIn("sk-1234567890abcdef", sanitized_dict["nested"]["query"])

    # 2. Execution Lifecycle, Token Usage, Cost Estimation, Filtering & Pagination
    def test_execution_tracking_tokens_cost_and_pagination(self) -> None:
        ex_ok = self.obs.start_execution(
            conversation_id="conv-1",
            thread_id="thread-1",
            user_id="alice",
            route="DOCUMENT_RAG",
            metadata={"query": "Summarize Phoenix architecture"},
        )
        ai_msg = AIMessage(
            content="Summary ready.",
            usage_metadata={"input_tokens": 250, "output_tokens": 120, "total_tokens": 370},
        )
        usage = extract_token_usage_from_message(ai_msg)
        self.assertEqual(usage["total_tokens"], 370)
        self.assertTrue(usage["tokens_available"])

        self.obs.record_llm_call(
            execution_id=ex_ok,
            thread_id="thread-1",
            provider="groq",
            model="llama-3.1-8b-instant",
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            total_tokens=usage["total_tokens"],
            tokens_available=True,
            latency_ms=145.0,
            status="SUCCESS",
        )
        self.obs.finish_execution(ex_ok, status="SUCCESS", latency_ms=220.0)

        # Unknown model pricing handling
        est_cost, price_avail = estimate_llm_cost(
            "unknown-model-x", input_tokens=500, output_tokens=200, tokens_available=True
        )
        self.assertFalse(price_avail)
        self.assertIsNone(est_cost)

        ex_fail = self.obs.start_execution(
            conversation_id="conv-2",
            thread_id="thread-2",
            user_id="alice",
            route="MCP_TOOL",
            metadata={"api_key": "gsk_secretvalue1234"},
        )
        self.obs.record_llm_call(
            execution_id=ex_fail,
            thread_id="thread-2",
            provider="custom",
            model="unknown-model-x",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            tokens_available=False,
            latency_ms=420.0,
            status="TIMEOUT",
            error_type="TimeoutError",
        )
        self.obs.finish_execution(
            ex_fail,
            status="TIMEOUT",
            latency_ms=425.0,
            error_type="TimeoutError",
            error_message="Timeout connecting using gsk_secretvalue1234",
        )

        ex_int = self.obs.start_execution(
            conversation_id="conv-3",
            thread_id="thread-3",
            user_id="bob",
            route="MULTI_STEP_TASK",
        )
        self.obs.finish_execution(ex_int, status="INTERRUPTED", latency_ms=90.0)

        overview = self.obs.get_overview()
        self.assertEqual(overview["total_executions"], 3)
        self.assertEqual(overview["failed_executions"], 1)
        self.assertEqual(overview["interrupted_executions"], 1)
        self.assertGreater(overview["estimated_cost_usd"], 0.0)

        page1 = self.obs.list_executions(limit=2, offset=0)
        page2 = self.obs.list_executions(limit=2, offset=2)
        self.assertEqual(page1["total"], 3)
        self.assertEqual(len(page1["executions"]), 2)
        self.assertEqual(len(page2["executions"]), 1)

        filtered = self.obs.list_executions(status="TIMEOUT")
        self.assertEqual(filtered["total"], 1)
        detail = self.obs.get_execution_detail(ex_fail)
        self.assertIsNotNone(detail)
        self.assertEqual(detail["metadata"]["api_key"], "[REDACTED]")
        self.assertNotIn("gsk_secretvalue1234", detail["error_message"])
        self.assertFalse(detail["llm_calls"][0]["tokens_available"])

    # 3. Alerts & Cooldown Deduplication
    def test_alerts_and_cooldown_deduplication(self) -> None:
        for i in range(5):
            ex_id = self.obs.start_execution(
                conversation_id=f"c-{i}",
                thread_id=f"t-{i}",
                user_id="u1",
                route="MULTI_STEP_TASK",
            )
            self.obs.record_agent_run(
                execution_id=ex_id,
                task_id=f"task-{i}",
                thread_id=f"t-{i}",
                agent_name="research_agent",
                status="FAILED",
                latency_ms=6100.0,
                retry_count=1,
                error_message="Network error",
            )
            self.obs.record_llm_call(
                execution_id=ex_id,
                thread_id=f"t-{i}",
                provider="groq",
                model="llama-3.1-8b-instant",
                input_tokens=300,
                output_tokens=100,
                total_tokens=400,
                tokens_available=True,
                latency_ms=100.0,
                status="FAILED",
            )
            self.obs.finish_execution(ex_id, status="FAILED", latency_ms=6100.0)

        mgr = mm.MCPConnectionManager(
            config_path=Path(self.tmpdir) / "servers.json",
        )
        mgr.register_server(
            "broken_srv",
            {"transport": "stdio", "command": "python", "args": ["nonexistent_mcp_server.py"]},
            connect_now=False,
        )
        with mgr._lock:
            mgr._servers["broken_srv"].status = "error"

        created_1 = self.obs.evaluate_alerts(mcp_manager=mgr)
        rules_1 = {a["alert_type"] for a in created_1}
        self.assertIn("HIGH_FAILURE_RATE", rules_1)
        self.assertIn("REPEATED_AGENT_FAILURES", rules_1)
        self.assertIn("MCP_SERVER_UNAVAILABLE", rules_1)
        self.assertIn("TOKEN_THRESHOLD_EXCEEDED", rules_1)

        # Re-evaluating within cooldown should not create extra rows
        count_before = len(self.obs.list_alerts(status="ACTIVE"))
        self.obs.evaluate_alerts(mcp_manager=mgr)
        count_after = len(self.obs.list_alerts(status="ACTIVE"))
        self.assertEqual(count_before, count_after)

        active = self.obs.list_alerts(status="ACTIVE")
        self.assertTrue(len(active) >= 4)
        ack = self.obs.acknowledge_alert(active[0]["alert_id"])
        self.assertEqual(ack["status"], "ACKNOWLEDGED")
        mgr.shutdown()

    # 4. RAG Evaluation & Config Comparison
    def test_rag_evaluation_and_config_comparison(self) -> None:
        self.assertGreaterEqual(len(DEFAULT_RAG_EVAL_DATASET), 4)
        res_a = self.eval_mgr.run_rag_evaluation(
            config=RAGConfig(vector_k=6, bm25_k=6, rerank_top_k=3, enable_reranker=True),
            config_name="hybrid_rerank_on",
        )
        res_b = self.eval_mgr.run_rag_evaluation(
            config=RAGConfig(vector_k=4, bm25_k=4, rerank_top_k=2, enable_reranker=False),
            config_name="hybrid_rerank_off",
        )
        self.assertEqual(res_a["config_name"], "hybrid_rerank_on")
        self.assertEqual(res_a["total_cases"], len(DEFAULT_RAG_EVAL_DATASET))
        self.assertGreater(res_a["positive_cases"], 0)
        self.assertGreater(res_a["negative_cases"], 0)
        self.assertIn("context_precision", res_a)
        self.assertIn("retrieval_relevance", res_a)
        self.assertGreaterEqual(res_a["faithfulness"], 0.5)
        self.assertGreaterEqual(res_a["context_recall"], 0.5)
        self.assertEqual(res_b["config_name"], "hybrid_rerank_off")

        runs = self.eval_mgr.list_rag_evaluations(limit=10)
        self.assertEqual(len(runs), 2)

    # 5. Multi-Agent Evaluation Suite
    def test_multi_agent_evaluation_suite(self) -> None:
        self.assertGreaterEqual(len(DEFAULT_AGENT_EVAL_DATASET), 3)
        res = self.eval_mgr.run_agent_evaluation(dataset_name="offline_ci_suite")
        self.assertEqual(res["total_cases"], len(DEFAULT_AGENT_EVAL_DATASET))
        self.assertGreaterEqual(res["correct_agent_selection_rate"], 0.8)
        self.assertGreaterEqual(res["supervisor_delegation_accuracy"], 0.8)
        self.assertGreaterEqual(res["task_completion_rate"], 0.8)
        self.assertGreaterEqual(res["result_synthesis_quality"], 0.5)
        history = self.eval_mgr.list_agent_evaluations(limit=5)
        self.assertEqual(len(history), 1)

    # 6. End-to-End Chatbot Turn + MCP Tool Telemetry
    def test_end_to_end_chatbot_and_mcp_telemetry(self) -> None:
        ckpt_conn = sqlite3.connect(":memory:", check_same_thread=False)
        saver = SqliteSaver(ckpt_conn)
        mem_mgr = cb.MemoryManager(db_path=self.db_path)
        hitl_mgr = cb.HITLManager(db_path=self.db_path)
        mcp_mgr = mm.MCPConnectionManager(
            config_path=Path(self.tmpdir) / "mcp_servers.json",
            execution_observer=lambda rec: self.obs.record_tool_call(
                execution_id=rec.get("execution_id"),
                thread_id=rec.get("thread_id"),
                tool_name=rec["tool_name"],
                category="mcp",
                server_id=str(rec.get("server_id") or "mcp"),
                status=str(rec.get("status") or "error").lower(),
                latency_ms=float(rec.get("duration_ms") or 0.0),
                error_message=rec.get("error"),
            ),
        )

        # Verify MCP observer records sanitized failure without leaking credentials
        mcp_mgr._log_execution(
            tool_name="remote_fetch",
            server_id="srv1",
            status="error",
            duration_ms=85.0,
            error="Failed auth with gsk_leakedkey999",
        )
        tool_stats = self.obs.get_tool_metrics()
        self.assertEqual(len(tool_stats["tools"]), 1)
        self.assertEqual(tool_stats["tools"][0]["tool_name"], "remote_fetch")
        self.assertEqual(tool_stats["tools"][0]["failure_count"], 1)

        def _structured(schema, _msgs):
            if schema is RouteDecision:
                return RouteDecision(route="CALCULATOR", reason="Math calculation")
            return None

        call_n = {"n": 0}

        def _tool_msg(_msgs):
            call_n["n"] += 1
            if call_n["n"] == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calculator",
                            "args": {"first_num": 6, "second_num": 7, "operation": "mul"},
                            "id": "call_calc_1",
                            "type": "tool_call",
                        }
                    ],
                    usage_metadata={"input_tokens": 80, "output_tokens": 25, "total_tokens": 105},
                )
            return AIMessage(
                content="6 multiplied by 7 equals 42.",
                usage_metadata={"input_tokens": 90, "output_tokens": 20, "total_tokens": 110},
            )

        stub_llm = _StubChatLLM(structured_fn=_structured, tool_msg_fn=_tool_msg)
        test_graph = cb.graph.compile(checkpointer=saver)

        with (
            patch.object(cb, "get_llm", return_value=stub_llm),
            patch.object(cb, "observability_manager", self.obs),
            patch.object(cb, "memory_manager", mem_mgr),
            patch.object(cb, "hitl_manager", hitl_mgr),
            patch.object(cb, "mcp_manager", mcp_mgr),
            patch.dict(os.environ, {"APP_DISABLE_TRACING": "1"}, clear=False),
        ):
            out = test_graph.invoke(
                {
                    "messages": [HumanMessage(content="What is 6 * 7?")],
                    "user_id": "alice",
                    "memory_enabled": False,
                },
                config={"configurable": {"thread_id": "f7-e2e-thread"}},
            )
            self.assertIn("42", str(out["messages"][-1].content))

        execs = self.obs.list_executions(route="CALCULATOR")
        self.assertEqual(execs["total"], 1)
        ex_item = execs["executions"][0]
        self.assertEqual(ex_item["status"], "SUCCESS")
        self.assertEqual(ex_item["total_tokens"], 215)
        detail = self.obs.get_execution_detail(ex_item["execution_id"])
        self.assertTrue(any(tc["tool_name"] == "calculator" for tc in detail["tool_calls"]))
        self.assertGreaterEqual(len(detail["llm_calls"]), 2)

        mcp_mgr.shutdown()
        hitl_mgr.close()
        mem_mgr.close()
        ckpt_conn.close()

    # 7. Admin RBAC & Monitoring REST API Endpoints
    def test_monitoring_rest_apis_and_admin_rbac(self) -> None:
        ex_id = self.obs.start_execution(
            conversation_id="api-c1",
            thread_id="api-t1",
            user_id="alice",
            route="DOCUMENT_RAG",
        )
        self.obs.record_agent_run(
            execution_id=ex_id,
            task_id="api-task-1",
            thread_id="api-t1",
            agent_name="document_agent",
            status="Completed",
            latency_ms=130.0,
        )
        self.obs.record_llm_call(
            execution_id=ex_id,
            thread_id="api-t1",
            provider="groq",
            model="llama-3.1-8b-instant",
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            tokens_available=True,
            latency_ms=110.0,
            status="SUCCESS",
        )
        self.obs.finish_execution(ex_id, status="SUCCESS", latency_ms=180.0)

        mcp_mgr = mm.MCPConnectionManager(
            config_path=Path(self.tmpdir) / "api_mcp.json",
        )
        mem_mgr = cb.MemoryManager(db_path=self.db_path)
        hitl_mgr = cb.HITLManager(db_path=self.db_path)
        app = mcp_api.create_mcp_app(
            manager=mcp_mgr,
            mem_manager=mem_mgr,
            hitl_mgr=hitl_mgr,
            obs_manager=self.obs,
            eval_mgr=self.eval_mgr,
        )
        client = TestClient(app)

        alice_tok, _, _ = mcp_api.auth_manager.create_access_token(user_id="alice", role="user")
        admin_tok, _, _ = mcp_api.auth_manager.create_access_token(user_id="admin", role="admin")

        # Unauthenticated -> 401
        r_unauth = client.get("/api/monitoring/overview")
        self.assertEqual(r_unauth.status_code, 401)

        # Non-admin user -> 403
        r_user = client.get("/api/monitoring/overview", headers={"Authorization": f"Bearer {alice_tok}"})
        self.assertEqual(r_user.status_code, 403)

        # Admin user -> 200 across endpoints
        admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
        ov = client.get("/api/monitoring/overview", headers=admin_hdr)
        self.assertEqual(ov.status_code, 200)
        self.assertEqual(ov.json()["total_executions"], 1)

        ex_list = client.get(
            "/api/monitoring/executions?limit=10&offset=0&route=DOCUMENT_RAG",
            headers=admin_hdr,
        )
        self.assertEqual(ex_list.status_code, 200)
        self.assertEqual(ex_list.json()["total"], 1)
        self.assertEqual(len(ex_list.json()["executions"]), 1)

        ex_detail = client.get(f"/api/monitoring/executions/{ex_id}", headers=admin_hdr)
        self.assertEqual(ex_detail.status_code, 200)
        self.assertEqual(ex_detail.json()["execution_id"], ex_id)

        self.assertEqual(client.get("/api/monitoring/executions/missing-id", headers=admin_hdr).status_code, 404)
        self.assertEqual(client.get("/api/monitoring/agents", headers=admin_hdr).status_code, 200)
        self.assertEqual(client.get("/api/monitoring/tools", headers=admin_hdr).status_code, 200)
        self.assertEqual(client.get("/api/monitoring/llm-usage", headers=admin_hdr).status_code, 200)
        self.assertEqual(client.get("/api/monitoring/alerts", headers=admin_hdr).status_code, 200)

        run_rag = client.post(
            "/api/monitoring/rag-evaluations/run",
            json={"config_name": "api_eval_cfg", "vector_k": 6, "enable_reranker": True},
            headers=admin_hdr,
        )
        self.assertEqual(run_rag.status_code, 201)
        self.assertEqual(run_rag.json()["evaluation"]["config_name"], "api_eval_cfg")

        list_rag = client.get("/api/monitoring/rag-evaluations", headers=admin_hdr)
        self.assertEqual(list_rag.status_code, 200)
        self.assertEqual(list_rag.json()["count"], 1)

        run_ag = client.post(
            "/api/monitoring/agent-evaluations/run",
            json={"dataset_name": "api_agent_suite"},
            headers=admin_hdr,
        )
        self.assertEqual(run_ag.status_code, 201)
        self.assertEqual(client.get("/api/monitoring/agent-evaluations", headers=admin_hdr).status_code, 200)

        hitl_mgr.close()
        mem_mgr.close()
        mcp_mgr.shutdown()


if __name__ == "__main__":
    unittest.main()
