"""Comprehensive tests for Feature 6: Human-in-the-Loop (HITL) Approval System."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from starlette.testclient import TestClient

from backend.app import chatbot_backend as cb
from backend.services.hitl_manager import (
    ApprovalConflictError,
    HITLManager,
    classify_action_risk,
    sanitize_arguments_for_display,
)
from backend.app import mcp_api
from backend.mcp import mcp_manager as mm
from backend.agents import multi_agent_models as mam
from backend.rag import rag_pipeline as rp
from backend.agents import router


class _StructuredStub:
    def __init__(self, output):
        self._output = output

    def invoke(self, _messages, **_kwargs):
        return self._output


class _BoundStub:
    def __init__(self, msg):
        self._msg = msg

    def invoke(self, _messages, **_kwargs):
        return self._msg


class _HITLScriptedLLM:
    def __init__(self, *, structured_fn, tool_msg_fn=None, answer_fn=None):
        self._structured_fn = structured_fn
        self._tool_msg_fn = tool_msg_fn or (lambda _m: AIMessage(content="No tool needed."))
        self._answer_fn = answer_fn or (lambda _m: AIMessage(content="Completed cleanly."))

    def with_structured_output(self, schema):
        class _Runner:
            def __init__(self, outer, sch):
                self.outer = outer
                self.sch = sch

            def invoke(self, msgs, **_kwargs):
                return self.outer._structured_fn(self.sch, msgs)

        return _Runner(self, schema)

    def bind_tools(self, _tools):
        class _Bound:
            def __init__(self, fn):
                self.fn = fn

            def invoke(self, msgs, **_kwargs):
                return self.fn(msgs)

        return _Bound(self._tool_msg_fn)

    def invoke(self, msgs, **_kwargs):
        return self._answer_fn(msgs)


class TestRiskClassifierAndManager(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="hitl_mgr_"))
        self.db_path = self.tmp / "hitl.db"
        self.mgr = HITLManager(db_path=self.db_path)

    def tearDown(self) -> None:
        self.mgr.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_low_medium_high_classification_and_central_override(self) -> None:
        low = classify_action_risk("list_or_search_notes", {"query": "roadmap"})
        self.assertEqual(low["risk_level"], "LOW")
        self.assertFalse(low["requires_approval"])

        med_req = classify_action_risk(
            "save_note",
            {"title": "plan", "content": "v1"},
            medium_risk_policy="require_approval",
        )
        self.assertEqual(med_req["risk_level"], "MEDIUM")
        self.assertTrue(med_req["requires_approval"])

        med_auto = classify_action_risk(
            "save_note",
            {"title": "plan", "content": "v1"},
            medium_risk_policy="auto_allow",
        )
        self.assertEqual(med_auto["risk_level"], "MEDIUM")
        self.assertFalse(med_auto["requires_approval"])

        # HIGH RISK cannot be downgraded even if mcp_permission hints 'allow'
        high_override = classify_action_risk(
            "delete_note",
            {"title": "prod_keys"},
            mcp_permission="allow",
        )
        self.assertEqual(high_override["risk_level"], "HIGH")
        self.assertTrue(high_override["requires_approval"])

        # Destructive SQL in arguments upgrades an otherwise generic tool name to HIGH
        sql_high = classify_action_risk("run_query", {"sql": "DROP TABLE users;"})
        self.assertEqual(sql_high["risk_level"], "HIGH")
        self.assertTrue(sql_high["requires_approval"])

    def test_secret_masking_in_arguments(self) -> None:
        masked = sanitize_arguments_for_display(
            {"target": "notes", "api_key": "sk-1234567890abcdef123456", "password": "secret"}
        )
        self.assertEqual(masked["target"], "notes")
        self.assertEqual(masked["api_key"], "[REDACTED]")
        self.assertEqual(masked["password"], "[REDACTED]")

    def test_expiration_and_concurrent_approve_race_protection(self) -> None:
        rec = self.mgr.create_approval_request(
            user_id="alice",
            thread_id="t1",
            agent_name="mcp_tool_agent",
            tool_name="delete_note",
            arguments={"title": "old"},
        )
        # Concurrent approve calls: only ONE succeeds, all others raise ApprovalConflictError
        barrier = threading.Barrier(4, timeout=3.0)
        outcomes: list[str] = []
        lock = threading.Lock()

        def _worker():
            barrier.wait()
            try:
                self.mgr.approve_request(rec["approval_id"], "alice", reason="ok")
                with lock:
                    outcomes.append("APPROVED")
            except ApprovalConflictError:
                with lock:
                    outcomes.append("CONFLICT")

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(outcomes.count("APPROVED"), 1)
        self.assertEqual(outcomes.count("CONFLICT"), 3)

        # Replay claim cannot execute twice
        self.mgr.claim_for_execution(
            approval_id=rec["approval_id"],
            user_id="alice",
            thread_id="t1",
            agent_name="mcp_tool_agent",
            tool_name="delete_note",
            server_id="builtin",
            arguments={"title": "old"},
        )
        with self.assertRaises(ApprovalConflictError):
            self.mgr.claim_for_execution(
                approval_id=rec["approval_id"],
                user_id="alice",
                thread_id="t1",
                agent_name="mcp_tool_agent",
                tool_name="delete_note",
                server_id="builtin",
                arguments={"title": "old"},
            )

        # Expired approval cannot be approved
        exp_rec = self.mgr.create_approval_request(
            user_id="alice",
            thread_id="t2",
            agent_name="mcp_tool_agent",
            tool_name="delete_note",
            arguments={"title": "stale"},
        )
        past_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(timespec="seconds")
        with self.mgr._lock:
            self.mgr._conn.execute(
                "UPDATE hitl_approvals SET expires_at = ? WHERE approval_id = ?",
                (past_iso, exp_rec["approval_id"]),
            )
            self.mgr._conn.commit()
        with self.assertRaises(ApprovalConflictError) as ctx:
            self.mgr.approve_request(exp_rec["approval_id"], "alice")
        self.assertEqual(ctx.exception.status, "EXPIRED")


class TestHITLRestAPIs(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="hitl_api_"))
        self.mgr = HITLManager(db_path=self.tmp / "api.db")
        self.app = mcp_api.create_mcp_app(hitl_mgr=self.mgr)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.mgr.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_auth_ownership_and_lifecycle_endpoints(self) -> None:
        rec = self.mgr.create_approval_request(
            user_id="alice",
            thread_id="api-t1",
            agent_name="mcp_tool_agent",
            tool_name="send_email",
            arguments={"to": "team@example.com", "api_key": "sk-secret1234567890abcdef"},
        )
        aid = rec["approval_id"]

        alice_tok, _, _ = mcp_api.auth_manager.create_access_token(user_id="alice", role="user")
        bob_tok, _, _ = mcp_api.auth_manager.create_access_token(user_id="bob", role="user")
        alice_hdr = {"Authorization": f"Bearer {alice_tok}"}
        bob_hdr = {"Authorization": f"Bearer {bob_tok}"}

        # Unauthenticated rejected -> 401
        self.assertEqual(self.client.get("/api/approvals").status_code, 401)
        # Never approve via GET
        self.assertEqual(self.client.get(f"/api/approvals/{aid}/approve", headers=alice_hdr).status_code, 405)

        # Cross-user view/approve/reject rejected -> 403
        self.assertEqual(self.client.get(f"/api/approvals/{aid}", headers=bob_hdr).status_code, 403)
        self.assertEqual(self.client.post(f"/api/approvals/{aid}/approve", headers=bob_hdr).status_code, 403)
        self.assertEqual(self.client.post(f"/api/approvals/{aid}/reject", headers=bob_hdr).status_code, 403)

        # Owner lists & views redacted details + audit history
        r_list = self.client.get("/api/approvals?status=PENDING&risk_level=HIGH", headers=alice_hdr)
        self.assertEqual(r_list.status_code, 200)
        self.assertEqual(r_list.json()["count"], 1)
        self.assertEqual(r_list.json()["approvals"][0]["tool_arguments"]["api_key"], "[REDACTED]")

        r_get = self.client.get(f"/api/approvals/{aid}", headers=alice_hdr)
        self.assertEqual(r_get.status_code, 200)
        self.assertEqual(r_get.json()["audit_history"][0]["event_type"], "REQUESTED")

        # Approve (without paused graph) -> APPROVED, then duplicate approve -> 409 Conflict
        r_app = self.client.post(
            f"/api/approvals/{aid}/approve",
            headers=alice_hdr,
            json={"reason": "Confirmed recipient", "auto_resume": False},
        )
        self.assertEqual(r_app.status_code, 200)
        self.assertEqual(r_app.json()["approval"]["status"], "APPROVED")

        r_dup = self.client.post(
            f"/api/approvals/{aid}/approve",
            headers=alice_hdr,
            json={"auto_resume": False},
        )
        self.assertEqual(r_dup.status_code, 409)

        # Cancel workflow test
        rec2 = self.mgr.create_approval_request(
            user_id="alice",
            thread_id="api-t2",
            agent_name="research_agent",
            tool_name="save_note",
            arguments={"title": "draft", "content": "hi"},
        )
        r_can = self.client.post(
            f"/api/approvals/{rec2['approval_id']}/cancel",
            headers=alice_hdr,
            json={"reason": "No longer needed", "auto_resume": False},
        )
        self.assertEqual(r_can.status_code, 200)
        self.assertEqual(r_can.json()["approval"]["status"], "CANCELLED")


class TestHITLLangGraphMCPAndMultiAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="hitl_e2e_"))
        self.db_path = self.tmp / "e2e.db"
        self.cfg_path = self.tmp / "mcp_servers.json"
        self.cfg_path.write_text('{"servers": {}, "tool_permissions": {}}', encoding="utf-8")

        self.exec_counts = {"ping_alpha": 0, "save_note": 0, "delete_note": 0}

        def _fetcher(server_id, _conn):
            @tool
            def ping_alpha(host: str) -> str:
                """Low-risk ping lookup."""
                self.exec_counts["ping_alpha"] += 1
                return f"pong:{host}"

            @tool
            def save_note(title: str, content: str) -> str:
                """Medium-risk write operation."""
                self.exec_counts["save_note"] += 1
                return f"saved:{title}"

            @tool
            def delete_note(title: str) -> str:
                """High-risk destructive operation."""
                self.exec_counts["delete_note"] += 1
                return f"deleted:{title}"

            return [ping_alpha, save_note, delete_note]

        self.mcp_mgr = mm.MCPConnectionManager(config_path=self.cfg_path, tool_fetcher=_fetcher)
        # Intentionally leave delete_note as 'allow' in server config to prove centralized HITL overrides it!
        self.mcp_mgr.register_server(
            "srv_notes",
            {"transport": "http", "url": "https://notes.example.com/mcp", "tool_permissions": {"delete_note": "allow"}},
        )
        self.hitl_mgr = HITLManager(db_path=self.db_path)
        self.ckpt_conn = sqlite3.connect(database=str(self.db_path), check_same_thread=False)
        self.checkpointer = SqliteSaver(conn=self.ckpt_conn)
        self.compiled_bot = cb.graph.compile(checkpointer=self.checkpointer)

    def tearDown(self) -> None:
        self.mcp_mgr.shutdown()
        self.hitl_mgr.close()
        self.ckpt_conn.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_mcp_high_risk_pause_restart_approve_and_reject(self) -> None:
        def _build_llm(tool_name: str, args: dict):
            return _HITLScriptedLLM(
                structured_fn=lambda s, m: router.RouteDecision(
                    route="MCP_TOOL",
                    intent="mcp_action",
                    reason="Use MCP tool",
                    relevant_mcp_tools=[tool_name],
                ),
                tool_msg_fn=lambda m: AIMessage(
                    content="",
                    tool_calls=[{"name": tool_name, "args": args, "id": "tc1", "type": "tool_call"}],
                ),
                answer_fn=lambda m: AIMessage(content=f"Done running {tool_name}."),
            )

        # 1. LOW RISK executes immediately without pause
        with (
            patch.object(cb, "hitl_manager", self.hitl_mgr),
            patch.object(cb, "mcp_manager", self.mcp_mgr),
            patch.object(cb, "chatbot", self.compiled_bot),
            patch.object(cb, "get_llm", return_value=_build_llm("ping_alpha", {"host": "1.1.1.1"})),
            patch.object(cb, "thread_has_document", return_value=False),
        ):
            out_low = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Ping 1.1.1.1 via MCP")]},
                config={"configurable": {"thread_id": "mcp-low", "user_id": "alice", "memory_enabled": False}},
            )
            self.assertNotIn("__interrupt__", out_low)
            self.assertEqual(self.exec_counts["ping_alpha"], 1)

        # 2. HIGH RISK pauses BEFORE execution, survives simulated restart, executes ONCE on approval
        with (
            patch.object(cb, "hitl_manager", self.hitl_mgr),
            patch.object(cb, "mcp_manager", self.mcp_mgr),
            patch.object(cb, "chatbot", self.compiled_bot),
            patch.object(cb, "get_llm", return_value=_build_llm("delete_note", {"title": "secret_doc"})),
            patch.object(cb, "thread_has_document", return_value=False),
        ):
            paused = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Delete note secret_doc using MCP")]},
                config={"configurable": {"thread_id": "mcp-high-1", "user_id": "alice", "memory_enabled": False}},
            )
            self.assertIn("__interrupt__", paused)
            self.assertEqual(self.exec_counts["delete_note"], 0)
            aid = paused["__interrupt__"][0].value["approval_id"]

        # Simulate process restart: new HITLManager & newly compiled graph backed by the SAME SQLite file
        restarted_hitl = HITLManager(db_path=self.db_path)
        restarted_conn = sqlite3.connect(database=str(self.db_path), check_same_thread=False)
        restarted_bot = cb.graph.compile(checkpointer=SqliteSaver(conn=restarted_conn))
        try:
            with (
                patch.object(cb, "hitl_manager", restarted_hitl),
                patch.object(cb, "mcp_manager", self.mcp_mgr),
                patch.object(cb, "chatbot", restarted_bot),
                patch.object(cb, "get_llm", return_value=_build_llm("delete_note", {"title": "secret_doc"})),
            ):
                pending = cb.list_user_approvals("alice", status="PENDING", thread_id="mcp-high-1")
                self.assertEqual(len(pending), 1)
                self.assertEqual(pending[0]["approval_id"], aid)

                resumed = cb.process_hitl_decision(
                    aid,
                    "alice",
                    decision="APPROVED",
                    reason="Verified deletion",
                    auto_resume=True,
                    manager_override=restarted_hitl,
                )
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["approval"]["status"], "EXECUTED")
                self.assertEqual(self.exec_counts["delete_note"], 1)
        finally:
            restarted_hitl.close()
            restarted_conn.close()

        # 3. REJECTED high-risk action NEVER executes
        with (
            patch.object(cb, "hitl_manager", self.hitl_mgr),
            patch.object(cb, "mcp_manager", self.mcp_mgr),
            patch.object(cb, "chatbot", self.compiled_bot),
            patch.object(cb, "get_llm", return_value=_build_llm("delete_note", {"title": "keep_me"})),
            patch.object(cb, "thread_has_document", return_value=False),
        ):
            paused_rej = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Delete note keep_me using MCP")]},
                config={"configurable": {"thread_id": "mcp-high-rej", "user_id": "alice", "memory_enabled": False}},
            )
            aid_rej = paused_rej["__interrupt__"][0].value["approval_id"]
            res_rej = cb.process_hitl_decision(
                aid_rej,
                "alice",
                decision="REJECTED",
                reason="Too risky",
                auto_resume=True,
                manager_override=self.hitl_mgr,
            )
            self.assertEqual(res_rej["approval"]["status"], "REJECTED")
            self.assertIn("Blocked", res_rej["assistant_message"])
            self.assertEqual(self.exec_counts["delete_note"], 1)  # still 1, never ran keep_me

    def test_medium_risk_policy_respects_auto_allow_vs_require(self) -> None:
        llm_save = _HITLScriptedLLM(
            structured_fn=lambda s, m: router.RouteDecision(
                route="MCP_TOOL", intent="mcp_save", reason="Save note", relevant_mcp_tools=["save_note"]
            ),
            tool_msg_fn=lambda m: AIMessage(
                content="",
                tool_calls=[{"name": "save_note", "args": {"title": "t", "content": "c"}, "id": "s1", "type": "tool_call"}],
            ),
            answer_fn=lambda m: AIMessage(content="Saved note."),
        )
        with (
            patch.object(cb, "hitl_manager", self.hitl_mgr),
            patch.object(cb, "mcp_manager", self.mcp_mgr),
            patch.object(cb, "chatbot", self.compiled_bot),
            patch.object(cb, "get_llm", return_value=llm_save),
            patch.object(cb, "thread_has_document", return_value=False),
        ):
            # auto_allow runs MEDIUM without pause
            out_auto = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Save note t with content c")]},
                config={
                    "configurable": {
                        "thread_id": "mcp-med-auto",
                        "user_id": "alice",
                        "memory_enabled": False,
                        "medium_risk_policy": "auto_allow",
                    }
                },
            )
            self.assertNotIn("__interrupt__", out_auto)
            self.assertEqual(self.exec_counts["save_note"], 1)

            # require_approval pauses MEDIUM before execution
            out_req = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Save note t with content c")]},
                config={
                    "configurable": {
                        "thread_id": "mcp-med-req",
                        "user_id": "alice",
                        "memory_enabled": False,
                        "medium_risk_policy": "require_approval",
                    }
                },
            )
            self.assertIn("__interrupt__", out_req)
            self.assertEqual(self.exec_counts["save_note"], 1)

    def test_multi_agent_preserves_completed_work_across_pause_approve_and_reject(self) -> None:
        docs = [
            Document(
                page_content="Project Phoenix budget is 4.5M USD.",
                metadata={"filename": "phoenix.pdf", "page": 0, "chunk_id": "c1"},
            )
        ]

        class _VStore:
            def similarity_search_with_score(self, q, k=8):
                return [(docs[0], 0.1)]

        idx = rp.HybridRetrieverIndex(_VStore(), documents=docs, filename="phoenix.pdf")
        doc_agent_calls = {"count": 0}

        def _structured(schema, _msgs):
            if schema is router.RouteDecision:
                return router.RouteDecision(route="MULTI_STEP_TASK", intent="multi", reason="multi")
            if schema is mam.SupervisorDecision:
                return mam.SupervisorDecision(
                    complexity="complex",
                    needs_planning=False,
                    selected_agents=["document_agent", "research_agent"],
                    direct_steps=[
                        mam.PlannedAgentStep(
                            step_id="step_1",
                            agent_name="document_agent",
                            task_assigned="Read budget from PDF",
                            parallel_group=1,
                        ),
                        mam.PlannedAgentStep(
                            step_id="step_2",
                            agent_name="research_agent",
                            task_assigned="Delete outdated MCP note",
                            depends_on=["step_1"],
                            parallel_group=2,
                        ),
                    ],
                )
            if schema is rp.RelevanceGradeOutput:
                return rp.RelevanceGradeOutput(
                    grades=[rp.ChunkRelevanceItem(chunk_index=1, relevant=True)],
                    sufficient_evidence=True,
                )
            if schema is rp.HallucinationCheckOutput:
                return rp.HallucinationCheckOutput(is_grounded=True)
            raise AssertionError(schema)

        def _answer(msgs):
            joined = " ".join(str(m.content) for m in msgs)
            if "Document QA Assistant" in joined:
                doc_agent_calls["count"] += 1
                return AIMessage(content="Budget is 4.5M USD [S1].")
            if "Response Synthesis Agent" in joined:
                return AIMessage(content="Partial/Final Synthesis: Budget 4.5M USD [S1].")
            return AIMessage(content="Research note processed.")

        llm = _HITLScriptedLLM(
            structured_fn=_structured,
            tool_msg_fn=lambda _m: AIMessage(
                content="",
                tool_calls=[
                    {"name": "delete_note", "args": {"title": "old_budget"}, "id": "ma_del", "type": "tool_call"}
                ],
            ),
            answer_fn=_answer,
        )

        with (
            patch.object(cb, "hitl_manager", self.hitl_mgr),
            patch.object(cb, "mcp_manager", self.mcp_mgr),
            patch.object(cb, "chatbot", self.compiled_bot),
            patch.object(cb, "get_llm", return_value=llm),
            patch.object(cb, "_get_hybrid_index", return_value=idx),
            patch.object(cb, "thread_has_document", return_value=True),
            patch.object(cb, "thread_document_metadata", return_value={"filename": "phoenix.pdf"}),
        ):
            paused = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Read budget from PDF then delete old_budget note")]},
                config={"configurable": {"thread_id": "ma-hitl-1", "user_id": "alice", "memory_enabled": False}},
            )
            self.assertIn("__interrupt__", paused)
            # Step 1 (document_agent) ran once; Step 2 sensitive delete_note has NOT executed
            self.assertEqual(doc_agent_calls["count"], 1)
            self.assertEqual(self.exec_counts["delete_note"], 0)
            aid = paused["__interrupt__"][0].value["approval_id"]

            # Reject sensitive action -> preserves Step 1 completed PDF result & skips delete_note!
            rejected = cb.process_hitl_decision(
                aid,
                "alice",
                decision="REJECTED",
                reason="Keep old_budget",
                auto_resume=True,
                manager_override=self.hitl_mgr,
            )
            self.assertTrue(rejected["resumed"])
            self.assertEqual(rejected["approval"]["status"], "REJECTED")
            self.assertEqual(self.exec_counts["delete_note"], 0)
            # Crucial: document_agent was NOT re-executed on resume!
            self.assertEqual(doc_agent_calls["count"], 1)
            self.assertIn("4.5M USD", rejected["assistant_message"])

            # Now verify APPROVE path on a fresh multi-agent thread: Step 1 runs once, Step 2 executes once on resume
            doc_agent_calls["count"] = 0
            paused2 = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Read budget from PDF then delete old_budget note")]},
                config={"configurable": {"thread_id": "ma-hitl-2", "user_id": "alice", "memory_enabled": False}},
            )
            self.assertIn("__interrupt__", paused2)
            self.assertEqual(doc_agent_calls["count"], 1)
            self.assertEqual(self.exec_counts["delete_note"], 0)
            aid2 = paused2["__interrupt__"][0].value["approval_id"]

            approved2 = cb.process_hitl_decision(
                aid2,
                "alice",
                decision="APPROVED",
                reason="Verified cleanup",
                auto_resume=True,
                manager_override=self.hitl_mgr,
            )
            self.assertTrue(approved2["resumed"])
            self.assertEqual(approved2["approval"]["status"], "EXECUTED")
            self.assertEqual(self.exec_counts["delete_note"], 1)
            self.assertEqual(doc_agent_calls["count"], 1)
            self.assertIn("4.5M USD", approved2["assistant_message"])

    def test_stateless_cross_instance_resume_token_executes_when_db_miss(self) -> None:
        # Container A creates approval and emits signed resume_token in public payload
        rec_a = self.hitl_mgr.create_approval_request(
            user_id="alice",
            thread_id="stateless-t1",
            agent_name="mcp_tool_agent",
            tool_name="delete_note",
            server_id="srv_notes",
            arguments={"title": "ephemeral"},
            config_signature=self.mcp_mgr.get_tool_config_signature("delete_note"),
            workflow_snapshot={
                "query": "Delete note ephemeral",
                "tool_name": "delete_note",
                "server_id": "srv_notes",
                "tool_args": {"title": "ephemeral"},
                "memory_context": "",
            },
        )
        pub = cb._public_approval_payload(rec_a)
        self.assertIsNotNone(pub)
        resume_tok = pub.get("resume_token")
        self.assertTrue(resume_tok)

        # Container B has an empty HITL DB and empty LangGraph checkpointer
        mgr_b = HITLManager(db_path=self.tmp / "container_b.db")
        app_b = mcp_api.create_mcp_app(hitl_mgr=mgr_b)
        client_b = TestClient(app_b)
        alice_tok, _, _ = mcp_api.auth_manager.create_access_token(user_id="alice", role="user")
        bob_tok, _, _ = mcp_api.auth_manager.create_access_token(user_id="bob", role="user")

        try:
            # Another user cannot restore or approve Alice's resume token
            forged = client_b.post(
                f"/api/approvals/{rec_a['approval_id']}/approve",
                headers={"Authorization": f"Bearer {bob_tok}"},
                json={"auto_resume": True, "resume_token": resume_tok},
            )
            self.assertEqual(forged.status_code, 403)
            self.assertEqual(self.exec_counts["delete_note"], 0)

            llm = _HITLScriptedLLM(
                structured_fn=lambda s, m: None,
                answer_fn=lambda _m: AIMessage(content="Deleted note ephemeral via stateless resume."),
            )
            with (
                patch.object(cb, "hitl_manager", mgr_b),
                patch.object(cb, "mcp_manager", self.mcp_mgr),
                patch.object(cb, "get_llm", return_value=llm),
            ):
                # Without resume_token, Container B misses -> 404
                miss = client_b.post(
                    f"/api/approvals/{rec_a['approval_id']}/approve",
                    headers={"Authorization": f"Bearer {alice_tok}"},
                    json={"auto_resume": True},
                )
                self.assertEqual(miss.status_code, 404)

                # With signed resume_token, Container B restores & executes once!
                ok = client_b.post(
                    f"/api/approvals/{rec_a['approval_id']}/approve",
                    headers={"Authorization": f"Bearer {alice_tok}"},
                    json={"auto_resume": True, "resume_token": resume_tok},
                )
                self.assertEqual(ok.status_code, 200)
                body = ok.json()
                self.assertTrue(body["resumed"])
                self.assertEqual(body["approval"]["status"], "EXECUTED")
                self.assertEqual(self.exec_counts["delete_note"], 1)
                self.assertIn("ephemeral", body["assistant_message"])
        finally:
            mgr_b.close()


if __name__ == "__main__":
    unittest.main()
