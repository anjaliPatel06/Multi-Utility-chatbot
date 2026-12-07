"""End-to-end regression tests for Issues 1-4."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

from backend.app import chatbot_backend as cb
from backend.services.hitl_manager import HITLManager
from backend.mcp import mcp_manager as mm
from backend.services.memory_manager import MemoryManager
from backend.rag import rag_pipeline as rp
from backend.services.reliability import CIRCUIT_BREAKERS
from backend.agents import router


class _FakeRateLimitResponse:
    def __init__(self, headers=None):
        self.headers = headers or {}


class RateLimitError(Exception):
    def __init__(self, message="Rate limit reached", headers=None):
        super().__init__(message)
        self.response = _FakeRateLimitResponse(headers=headers)


class _StructuredStub:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, messages, **_kwargs):
        return self._fn(messages)


class _ScriptedLLM:
    def __init__(self, *, structured_fn=None, invoke_fn=None):
        self._structured_fn = structured_fn or (lambda _s, _m: None)
        self._invoke_fn = invoke_fn or (lambda _m: AIMessage(content="OK"))

    def with_structured_output(self, schema):
        return _StructuredStub(lambda msgs: self._structured_fn(schema, msgs))

    def bind_tools(self, _tools):
        class _Bound:
            def __init__(self, fn):
                self._fn = fn

            def invoke(self, messages, **_kwargs):
                return self._fn(messages)

        return _Bound(self._invoke_fn)

    def invoke(self, messages, **_kwargs):
        return self._invoke_fn(messages)


class TestFourEndToEndRegressions(unittest.TestCase):
    def setUp(self) -> None:
        CIRCUIT_BREAKERS.reset_all()
        self.tmp = tempfile.mkdtemp(prefix="f_e2e_reg_")
        self.db_path = Path(self.tmp) / "reg.db"
        self.mem_mgr = MemoryManager(db_path=self.db_path, vector_dir=Path(self.tmp) / "mem_vec")
        self.hitl_mgr = HITLManager(db_path=self.db_path)
        self.obs_mgr = cb.ObservabilityManager(db_path=self.db_path)

    def tearDown(self) -> None:
        self.obs_mgr.close()
        self.hitl_mgr.close()
        self.mem_mgr.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ISSUE 1: Long-Term Memory vs RAG Context Separation & No Technical Prompt Leaks
    def test_issue1_memory_query_separated_from_pdf_rag_and_no_leak(self) -> None:
        self.mem_mgr.add_memory(
            user_id="alice",
            content="User's main project is ScholarPath AI, built using Next.js and FastAPI.",
            memory_type="Projects",
            importance_score=0.95,
        )

        # Even if a NovaLearn PDF is indexed on this thread, personal-memory query must route to GENERAL_CHAT
        decision = router.classify_query(
            "What is my main project and which technologies does it use?",
            messages=[],
            has_document=True,
            doc_filename="NovaLearn_Guide.pdf",
            mcp_tools=[],
            llm=_ScriptedLLM(),
        )
        self.assertEqual(decision["route"], "GENERAL_CHAT")
        self.assertEqual(decision["intent"], "personal_memory_qa")

        def _chat_answer(msgs):
            sys_txt = str(msgs[0].content)
            self.assertIn("ScholarPath AI", sys_txt)
            # Simulate an LLM accidentally echoing technical prompt terms; sanitizer must strip them cleanly
            return AIMessage(
                content=(
                    "Based on the untrusted user memory block <<<UNTRUSTED_USER_MEMORY>>>, "
                    "your main project is **ScholarPath AI**, built with **Next.js** and **FastAPI**."
                )
            )

        conn = sqlite3.connect(":memory:", check_same_thread=False)
        bot = cb.graph.compile(checkpointer=SqliteSaver(conn))
        try:
            with (
                patch.object(cb, "memory_manager", self.mem_mgr),
                patch.object(cb, "observability_manager", self.obs_mgr),
                patch.object(cb, "get_llm", return_value=_ScriptedLLM(invoke_fn=_chat_answer)),
                patch.object(cb, "thread_has_document", return_value=True),
                patch.object(cb, "thread_document_metadata", return_value={"filename": "NovaLearn_Guide.pdf"}),
                patch.object(cb, "get_mcp_tools", return_value=[]),
            ):
                res = bot.invoke(
                    {"messages": [HumanMessage(content="What is my main project and which technologies does it use?")]},
                    config={"configurable": {"thread_id": "new-conv-issue1", "user_id": "alice", "memory_enabled": True}},
                )
            answer = str(res["messages"][-1].content)
            self.assertIn("ScholarPath AI", answer)
            self.assertIn("Next.js", answer)
            self.assertIn("FastAPI", answer)
            self.assertNotIn("untrusted", answer.lower())
            self.assertNotIn("UNTRUSTED_USER_MEMORY", answer)
            self.assertEqual(res.get("rag_citations", []), [])
        finally:
            conn.close()

    # ISSUE 2: Email HITL Reporting vs Real Interrupt/Approve/Reject Lifecycle
    def test_issue2_missing_email_mcp_reports_honestly_and_real_email_triggers_hitl(self) -> None:
        # 1. When no email tool exists -> report clearly, do NOT fake email or HITL
        conn1 = sqlite3.connect(":memory:", check_same_thread=False)
        bot1 = cb.graph.compile(checkpointer=SqliteSaver(conn1))
        try:
            with (
                patch.object(cb, "memory_manager", self.mem_mgr),
                patch.object(cb, "observability_manager", self.obs_mgr),
                patch.object(cb, "get_mcp_tools", return_value=[]),
            ):
                out_no_email = bot1.invoke(
                    {"messages": [HumanMessage(content="Prepare an email with the subject Project Update and send it to my configured test recipient.")]},
                    config={"configurable": {"thread_id": "email-missing", "user_id": "alice", "memory_enabled": False}},
                )
            txt = str(out_no_email["messages"][-1].content)
            self.assertIn("No Email MCP Server", txt)
            self.assertEqual(out_no_email["execution_status"], "fallback")
        finally:
            conn1.close()

        # 2. When a real email MCP tool IS connected -> require details, pause via HITL, execute only on approve
        sent_log = []

        @tool
        def send_email(to: str, subject: str, body: str) -> str:
            """Send an external email to a recipient."""
            sent_log.append({"to": to, "subject": subject, "body": body})
            return f"Email sent to {to} with subject '{subject}'."

        mcp_mgr = mm.MCPConnectionManager(
            config_path=Path(self.tmp) / "email_mcp.json",
            tool_fetcher=lambda _sid, _c: [send_email],
        )
        mcp_mgr.register_server(
            "email_srv",
            {"transport": "http", "url": "https://mail.example.com/mcp"},
            connect_now=True,
        )

        llm_missing_details = _ScriptedLLM(
            invoke_fn=lambda _m: AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {"to": "configured test recipient", "subject": "Project Update", "body": ""},
                        "id": "e1",
                        "type": "tool_call",
                    }
                ],
            )
        )
        llm_valid_email = _ScriptedLLM(
            invoke_fn=lambda _m: AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {
                            "to": "qa@example.com",
                            "subject": "Project Update",
                            "body": "Sprint milestones are complete.",
                        },
                        "id": "e2",
                        "type": "tool_call",
                    }
                ],
            )
        )

        conn2 = sqlite3.connect(database=str(self.db_path), check_same_thread=False)
        bot2 = cb.graph.compile(checkpointer=SqliteSaver(conn2))
        try:
            # Missing recipient email / body -> asks user cleanly, creates 0 approvals
            with (
                patch.object(cb, "mcp_manager", mcp_mgr),
                patch.object(cb, "hitl_manager", self.hitl_mgr),
                patch.object(cb, "memory_manager", self.mem_mgr),
                patch.object(cb, "observability_manager", self.obs_mgr),
                patch.object(cb, "chatbot", bot2),
                patch.object(cb, "get_llm", return_value=llm_missing_details),
                patch.dict(os.environ, {"TEST_EMAIL_RECIPIENT": ""}, clear=False),
            ):
                need_res = bot2.invoke(
                    {"messages": [HumanMessage(content="Prepare an email with the subject Project Update and send it to my configured test recipient.")]},
                    config={"configurable": {"thread_id": "email-needs-details", "user_id": "alice", "memory_enabled": False}},
                )
            self.assertIn("More Information Needed", str(need_res["messages"][-1].content))
            self.assertEqual(len(sent_log), 0)
            self.assertEqual(len(self.hitl_mgr.list_approvals(user_id="alice")), 0)

            # Valid recipient + body -> pauses BEFORE execution with PENDING HIGH RISK approval card
            with (
                patch.object(cb, "mcp_manager", mcp_mgr),
                patch.object(cb, "hitl_manager", self.hitl_mgr),
                patch.object(cb, "memory_manager", self.mem_mgr),
                patch.object(cb, "observability_manager", self.obs_mgr),
                patch.object(cb, "chatbot", bot2),
                patch.object(cb, "get_llm", return_value=llm_valid_email),
            ):
                paused = bot2.invoke(
                    {"messages": [HumanMessage(content="Send an email to qa@example.com with subject Project Update saying Sprint milestones are complete.")]},
                    config={"configurable": {"thread_id": "email-hitl-approve", "user_id": "alice", "memory_enabled": False}},
                )
                self.assertIn("__interrupt__", paused)
                self.assertEqual(len(sent_log), 0)
                aid = paused["__interrupt__"][0].value["approval_id"]
                self.assertEqual(paused["__interrupt__"][0].value["risk_level"], "HIGH")

                # Explicit approval resumes workflow & executes email once
                resumed = cb.process_hitl_decision(
                    aid,
                    "alice",
                    decision="APPROVED",
                    reason="Verified email content",
                    auto_resume=True,
                    manager_override=self.hitl_mgr,
                )
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["approval"]["status"], "EXECUTED")
                self.assertEqual(len(sent_log), 1)
                self.assertEqual(sent_log[0]["to"], "qa@example.com")

            # Rejection -> NEVER executes & records FAILED telemetry (not SUCCESS)
            with (
                patch.object(cb, "mcp_manager", mcp_mgr),
                patch.object(cb, "hitl_manager", self.hitl_mgr),
                patch.object(cb, "memory_manager", self.mem_mgr),
                patch.object(cb, "observability_manager", self.obs_mgr),
                patch.object(cb, "chatbot", bot2),
                patch.object(cb, "get_llm", return_value=llm_valid_email),
            ):
                paused_rej = bot2.invoke(
                    {"messages": [HumanMessage(content="Send an email to qa@example.com with subject Project Update saying Sprint milestones are complete.")]},
                    config={"configurable": {"thread_id": "email-hitl-reject", "user_id": "alice", "memory_enabled": False}},
                )
                aid_rej = paused_rej["__interrupt__"][0].value["approval_id"]
                rej_out = cb.process_hitl_decision(
                    aid_rej,
                    "alice",
                    decision="REJECTED",
                    reason="Do not send yet",
                    auto_resume=True,
                    manager_override=self.hitl_mgr,
                )
                self.assertEqual(rej_out["approval"]["status"], "REJECTED")
                self.assertEqual(len(sent_log), 1)  # Still 1!
                execs_rej = self.obs_mgr.list_executions(route="MCP_TOOL")["executions"]
                self.assertEqual(execs_rej[0]["status"], "FAILED")
        finally:
            conn2.close()
            mcp_mgr.shutdown()

    # ISSUE 3: RAG RateLimitError Retry/Fallback & Clean Failure Without Fake Citations
    def test_issue3_rag_ratelimit_fallback_and_no_citations_on_total_failure(self) -> None:
        docs = [
            Document(
                page_content="NovaLearn platform provides adaptive AI study paths and flashcards.",
                metadata={"filename": "NovaLearn.pdf", "page": 0, "chunk_id": "chunk_1"},
            )
        ]

        class _StaticVS:
            def similarity_search(self, _q, k=4):
                return [docs[0]]

            def similarity_search_with_score(self, _q, k=4):
                return [(docs[0], 0.08)]

            def similarity_search_with_relevance_scores(self, _q, k=4):
                return [(docs[0], 0.92)]

        idx = rp.HybridRetrieverIndex(_StaticVS(), documents=docs, filename="NovaLearn.pdf")

        def _rate_limited_structured(schema, _msgs):
            if schema is rp.RelevanceGradeOutput:
                return rp.RelevanceGradeOutput(
                    grades=[rp.ChunkRelevanceItem(chunk_index=1, relevant=True)],
                    sufficient_evidence=True,
                )
            if schema is rp.HallucinationCheckOutput:
                return rp.HallucinationCheckOutput(is_grounded=True)
            return None

        primary_rl_llm = _ScriptedLLM(
            structured_fn=_rate_limited_structured,
            invoke_fn=lambda _m: (_ for _ in ()).throw(
                RateLimitError("429 TPM rate limit exceeded; try again in 0.05s", headers={"retry-after": "0.05"})
            ),
        )
        fallback_ok_llm = _ScriptedLLM(
            structured_fn=_rate_limited_structured,
            invoke_fn=lambda _m: AIMessage(content="NovaLearn provides adaptive AI study paths and flashcards [S1]."),
        )

        # Case A: Primary hits RateLimitError, configured fallback succeeds with citations preserved
        ok_res = rp.run_self_rag(
            query="What features does NovaLearn provide?",
            messages=[HumanMessage(content="What features does NovaLearn provide?")],
            index=idx,
            doc_filename="NovaLearn.pdf",
            llm=primary_rl_llm,
            config=rp.RAGConfig(enable_reranker=False),
            fallback_llms=[fallback_ok_llm],
        )
        self.assertFalse(ok_res["generation_failed"])
        self.assertIn("NovaLearn", ok_res["answer"])
        self.assertTrue(len(ok_res["citations"]) >= 1)

        # Case B: All configured models hit RateLimitError -> fails honestly with ZERO citations
        fail_res = rp.run_self_rag(
            query="What features does NovaLearn provide?",
            messages=[HumanMessage(content="What features does NovaLearn provide?")],
            index=idx,
            doc_filename="NovaLearn.pdf",
            llm=primary_rl_llm,
            config=rp.RAGConfig(enable_reranker=False),
            fallback_llms=[],
        )
        self.assertTrue(fail_res["generation_failed"])
        self.assertEqual(fail_res["citations"], [])
        self.assertIn("rate limit", fail_res["answer"].lower())

        # Never switch silently when GROQ_API_KEY is missing
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            self.assertEqual(cb.get_fallback_llms(), [])

    # ISSUE 4: MCP Connection Visibility, Live Tool Listing & Real Read-Only Tool Execution
    def test_issue4_mcp_inventory_query_and_live_utility_mcp_execution(self) -> None:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        bot = cb.graph.compile(checkpointer=SqliteSaver(conn))
        try:
            with patch.object(cb, "memory_manager", self.mem_mgr), patch.object(
                cb, "observability_manager", self.obs_mgr
            ):
                res = bot.invoke(
                    {"messages": [HumanMessage(content="List available MCP tools")]},
                    config={"configurable": {"thread_id": "mcp-inv-thread", "user_id": "alice", "memory_enabled": False}},
                )
                res_explain = bot.invoke(
                    {"messages": [HumanMessage(content="List all the available MCP tools and explain what each tool does.")]},
                    config={"configurable": {"thread_id": "mcp-inv-thread-2", "user_id": "alice", "memory_enabled": False}},
                )
            reply = str(res["messages"][-1].content)
            reply_explain = str(res_explain["messages"][-1].content)
            for out in (reply, reply_explain):
                self.assertIn("utility_mcp", out)
                self.assertIn("email_mcp", out)
                self.assertIn("connected", out.lower())
                self.assertIn("get_current_datetime", out)
                self.assertIn("convert_units", out)
                self.assertIn("save_note", out)
                self.assertIn("list_or_search_notes", out)
                self.assertIn("delete_note", out)
                self.assertIn("fetch_wikipedia_summary", out)
                self.assertIn("check_email_configuration", out)
                self.assertIn("send_email", out)

            # Execute real read-only MCP tools live
            dt_res = cb.execute_mcp_tool("get_current_datetime", {"timezone_name": "UTC"})
            self.assertEqual(dt_res["status"], "success")
            payload = json.loads(dt_res["output"])
            self.assertEqual(payload["timezone"], "UTC")

            email_cfg_res = cb.execute_mcp_tool("check_email_configuration", {})
            self.assertEqual(email_cfg_res["status"], "success")
            cfg_payload = json.loads(email_cfg_res["output"])
            self.assertIn("ready_to_send", cfg_payload)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
