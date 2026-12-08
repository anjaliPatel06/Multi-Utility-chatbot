"""Unit and integration tests for Feature 1: Intelligent Agent Router."""

from __future__ import annotations

import logging
import os
import unittest
from unittest.mock import MagicMock, patch

os.environ["LANGSMITH_TRACING"] = "false"

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from backend.app import chatbot_backend as cb
from backend.agents import router


def _make_fake_mcp_tools():
    @tool
    def get_current_datetime(timezone_name: str = "UTC") -> str:
        """Get the current date and time for a given timezone."""
        return '{"date": "2026-11-29", "time_24h": "12:00:00"}'

    @tool
    def convert_units(value: float, from_unit: str, to_unit: str) -> str:
        """Convert units of temperature, length, weight, or data."""
        return '{"result": 77.0}'

    @tool
    def save_note(title: str, content: str) -> str:
        """Save a persistent personal note."""
        return '{"status": "saved"}'

    return [get_current_datetime, convert_units, save_note]


class _FakeStructuredLLM:
    def __init__(self, decision: router.RouteDecision | Exception):
        self._decision = decision

    def invoke(self, messages):
        if isinstance(self._decision, Exception):
            raise self._decision
        return self._decision


class _FakeBoundLLM:
    def __init__(self, responses):
        self._responses = list(responses)

    def invoke(self, messages, config=None):
        if not self._responses:
            return AIMessage(content="Done.")
        return self._responses.pop(0)


class _FakeChatLLM:
    def __init__(self, structured_decision, chat_responses=None):
        self._structured = structured_decision
        self._chat_responses = list(chat_responses or [AIMessage(content="Mock response")])

    def with_structured_output(self, schema):
        return _FakeStructuredLLM(self._structured)

    def bind_tools(self, tools):
        return _FakeBoundLLM(self._chat_responses)

    def invoke(self, messages, config=None):
        if not self._chat_responses:
            return AIMessage(content="Mock final response")
        return self._chat_responses.pop(0)


class TestIntelligentRouterUnit(unittest.TestCase):
    def setUp(self):
        self.mcp_tools = _make_fake_mcp_tools()

    def test_general_conversation_heuristic_skips_llm(self):
        mock_llm = MagicMock()
        result = router.classify_query(
            "Hello there!",
            messages=[HumanMessage(content="Hello there!")],
            has_document=False,
            doc_filename=None,
            mcp_tools=self.mcp_tools,
            llm=mock_llm,
        )
        self.assertEqual(result["route"], "GENERAL_CHAT")
        self.assertEqual(result["classifier_mode"], "heuristic")
        mock_llm.with_structured_output.assert_not_called()

    def test_calculator_heuristic_skips_llm(self):
        mock_llm = MagicMock()
        result = router.classify_query(
            "Calculate 42 * 15",
            messages=[HumanMessage(content="Calculate 42 * 15")],
            has_document=False,
            doc_filename=None,
            mcp_tools=self.mcp_tools,
            llm=mock_llm,
        )
        self.assertEqual(result["route"], "CALCULATOR")
        self.assertEqual(result["classifier_mode"], "heuristic")
        mock_llm.with_structured_output.assert_not_called()

    def test_document_rag_routing_when_pdf_present(self):
        fake_llm = _FakeChatLLM(
            router.RouteDecision(
                route="DOCUMENT_RAG",
                intent="document_qa",
                reason="Question targets indexed PDF",
            )
        )
        result = router.classify_query(
            "Who is the lead engineer mentioned?",
            messages=[HumanMessage(content="Who is the lead engineer mentioned?")],
            has_document=True,
            doc_filename="plan.pdf",
            mcp_tools=self.mcp_tools,
            llm=fake_llm,
        )
        self.assertEqual(result["route"], "DOCUMENT_RAG")
        self.assertEqual(result["execution_status"], "routed")

    def test_document_rag_downgrades_when_no_pdf(self):
        fake_llm = _FakeChatLLM(
            router.RouteDecision(
                route="DOCUMENT_RAG",
                intent="document_qa",
                reason="Assumed PDF",
            )
        )
        result = router.classify_query(
            "Summarize the uploaded PDF",
            messages=[HumanMessage(content="Summarize the uploaded PDF")],
            has_document=False,
            doc_filename=None,
            mcp_tools=self.mcp_tools,
            llm=fake_llm,
        )
        self.assertEqual(result["route"], "GENERAL_CHAT")
        self.assertEqual(result["execution_status"], "fallback")
        self.assertEqual(result["intent"], "document_missing_fallback")

    def test_web_search_routing(self):
        fake_llm = _FakeChatLLM(
            router.RouteDecision(
                route="WEB_SEARCH",
                intent="current_news_lookup",
                reason="Requires live online news",
            )
        )
        result = router.classify_query(
            "What happened in SpaceX launch today?",
            messages=[HumanMessage(content="What happened in SpaceX launch today?")],
            has_document=False,
            doc_filename=None,
            mcp_tools=self.mcp_tools,
            llm=fake_llm,
        )
        self.assertEqual(result["route"], "WEB_SEARCH")

    def test_mcp_tool_routing_discovers_only_relevant_tools(self):
        fake_llm = _FakeChatLLM(
            router.RouteDecision(
                route="MCP_TOOL",
                intent="unit_conversion",
                reason="Needs unit converter MCP tool",
                relevant_mcp_tools=["convert_units"],
            )
        )
        result = router.classify_query(
            "Convert 25 Celsius to Fahrenheit",
            messages=[HumanMessage(content="Convert 25 Celsius to Fahrenheit")],
            has_document=False,
            doc_filename=None,
            mcp_tools=self.mcp_tools,
            llm=fake_llm,
        )
        self.assertEqual(result["route"], "MCP_TOOL")
        self.assertEqual(result["relevant_mcp_tools"], ["convert_units"])

    def test_missing_mcp_tools_graceful_fallback(self):
        fake_llm = _FakeChatLLM(
            router.RouteDecision(
                route="MCP_TOOL",
                intent="notes_management",
                reason="Needs note MCP tool",
                relevant_mcp_tools=["save_note"],
            )
        )
        result = router.classify_query(
            "Save a note for tomorrow",
            messages=[HumanMessage(content="Save a note for tomorrow")],
            has_document=False,
            doc_filename=None,
            mcp_tools=[],
            llm=fake_llm,
        )
        self.assertIn(result["route"], ("GENERAL_CHAT", "WEB_SEARCH"))
        self.assertEqual(result["execution_status"], "fallback")
        self.assertEqual(result["intent"], "missing_mcp_tools_fallback")

    def test_multi_step_task_routing(self):
        fake_llm = _FakeChatLLM(
            router.RouteDecision(
                route="MULTI_STEP_TASK",
                intent="multi_tool_workflow",
                reason="Needs web search and calculation",
            )
        )
        result = router.classify_query(
            "Check MSFT stock price and then multiply it by 10",
            messages=[HumanMessage(content="Check MSFT stock price and then multiply it by 10")],
            has_document=False,
            doc_filename=None,
            mcp_tools=self.mcp_tools,
            llm=fake_llm,
        )
        self.assertEqual(result["route"], "MULTI_STEP_TASK")

    def test_email_draft_with_recipient_and_followup_send_routing(self):
        from types import SimpleNamespace
        email_tools = [SimpleNamespace(name="send_email", description="Send email via SMTP")]
        # Draft WITHOUT explicit recipient stays out of premature send_email execution
        no_rcpt = router.pre_route_query(
            "Draft a professional email to a recruiter about an AI/ML internship. Do not send it without my approval.",
            has_document=True,
            mcp_tools=email_tools,
        )
        self.assertIsNone(no_rcpt)

        # Draft WITH explicit recipient stages straight into send_email HITL
        with_rcpt = router.pre_route_query(
            "Draft an email to recruiter@acme.com about AI/ML internship. Do not send without my approval.",
            has_document=True,
            mcp_tools=email_tools,
        )
        self.assertIsNotNone(with_rcpt)
        self.assertEqual(with_rcpt["route"], "MCP_TOOL")
        self.assertEqual(with_rcpt["relevant_mcp_tools"], ["send_email"])

        # Follow-up "Send it to <email>" also routes deterministically to send_email HITL
        followup = router.pre_route_query(
            "Send it to recruiter@acme.com",
            has_document=True,
            mcp_tools=email_tools,
        )
        self.assertIsNotNone(followup)
        self.assertEqual(followup["route"], "MCP_TOOL")
        self.assertEqual(followup["relevant_mcp_tools"], ["send_email"])

    def test_invalid_and_empty_queries(self):
        mock_llm = MagicMock()
        for q in ("", "   ", "???!!!"):
            res = router.classify_query(
                q,
                messages=[HumanMessage(content=q)],
                has_document=False,
                doc_filename=None,
                mcp_tools=self.mcp_tools,
                llm=mock_llm,
            )
            self.assertEqual(res["route"], "GENERAL_CHAT")
            self.assertEqual(res["intent"], "invalid_or_empty_query")
        mock_llm.with_structured_output.assert_not_called()

    def test_ambiguous_query_with_classifier_failure_falls_back_safely(self):
        failing_llm = _FakeChatLLM(RuntimeError("Simulated Groq timeout with Bearer gsk_secret123"))
        result = router.classify_query(
            "hmm maybe something about numbers or whatever",
            messages=[HumanMessage(content="hmm maybe something about numbers or whatever")],
            has_document=False,
            doc_filename=None,
            mcp_tools=self.mcp_tools,
            llm=failing_llm,
        )
        self.assertIn(result["route"], router.VALID_ROUTES)
        self.assertEqual(result["classifier_mode"], "fallback")
        self.assertNotIn("gsk_secret123", result.get("error") or "")

    def test_logging_redacts_secrets_and_omits_user_text(self):
        with self.assertLogs("multi_utility.router", level=logging.INFO) as cm:
            entry = router.record_route_trace(
                "thread-secret-123456",
                route="WEB_SEARCH",
                intent="search",
                execution_status="error",
                duration_ms=12.5,
                error="Failed with api_key=MY_SECRET_VALUE and gsk_AbCdEf12345",
            )
        joined = "\n".join(cm.output)
        self.assertNotIn("MY_SECRET_VALUE", joined)
        self.assertNotIn("gsk_AbCdEf12345", joined)
        self.assertIn("[REDACTED]", entry["error"])


class TestLangGraphExecutionPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_chatbot = cb.chatbot
        cb.chatbot = cb.graph.compile(checkpointer=MemorySaver())

    @classmethod
    def tearDownClass(cls):
        cb.chatbot = cls._orig_chatbot

    def test_end_to_end_graph_calculator_and_tool_failure_handling(self):
        # 1st LLM response invokes calculator(10, 0, 'div') -> ToolNode returns division error safely;
        # 2nd LLM response explains the error cleanly.
        fake_llm = _FakeChatLLM(
            structured_decision=router.RouteDecision(
                route="CALCULATOR",
                intent="arithmetic_calculation",
                reason="Math query",
            ),
            chat_responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calculator",
                            "args": {"first_num": 10, "second_num": 0, "operation": "div"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Division by zero is not allowed."),
            ],
        )

        with (
            patch.object(cb, "get_llm", return_value=fake_llm),
            patch.object(cb, "get_mcp_tools", return_value=[]),
            patch.object(cb, "thread_has_document", return_value=False),
        ):
            out = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="What is 10 / 0?")]},
                config={"configurable": {"thread_id": "unit-test-calc-div0"}},
            )
        self.assertEqual(out["route"], "CALCULATOR")
        self.assertIn("Division by zero", out["messages"][-1].content)

    def test_end_to_end_graph_document_rag_path(self):
        fake_retriever = MagicMock()
        fake_retriever.invoke.return_value = [
            Document(page_content="Budget is 4.5 million USD.", metadata={"page": 0})
        ]
        fake_llm = _FakeChatLLM(
            structured_decision=router.RouteDecision(
                route="DOCUMENT_RAG",
                intent="document_qa",
                reason="Document question",
            ),
            chat_responses=[AIMessage(content="The budget is 4.5 million USD.")],
        )

        with (
            patch.object(cb, "get_llm", return_value=fake_llm),
            patch.object(cb, "get_mcp_tools", return_value=[]),
            patch.object(cb, "thread_has_document", return_value=True),
            patch.object(cb, "thread_document_metadata", return_value={"filename": "plan.pdf"}),
            patch.object(cb, "_get_retriever", return_value=fake_retriever),
        ):
            out = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Summarize the uploaded pdf")]},
                config={"configurable": {"thread_id": "unit-test-rag"}},
            )
        self.assertEqual(out["route"], "DOCUMENT_RAG")
        self.assertEqual(out["execution_status"], "success")
        fake_retriever.invoke.assert_called_once()

    def test_multi_step_loop_protection_stops_at_max_steps(self):
        # Simulate an LLM that endlessly requests tool calls: graph MUST terminate at MAX_MULTI_STEP_ITERATIONS
        infinite_call = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculator",
                    "args": {"first_num": 1, "second_num": 1, "operation": "add"},
                    "id": "loop_call",
                    "type": "tool_call",
                }
            ],
        )
        responses = [infinite_call] * 10 + [AIMessage(content="Stopped after max steps.")]
        fake_llm = _FakeChatLLM(
            structured_decision=router.RouteDecision(
                route="MULTI_STEP_TASK",
                intent="multi_tool_workflow",
                reason="Complex workflow",
            ),
            chat_responses=responses,
        )

        with (
            patch.object(cb, "get_llm", return_value=fake_llm),
            patch.object(cb, "get_mcp_tools", return_value=[]),
            patch.object(cb, "thread_has_document", return_value=False),
        ):
            out = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Add 1+1 and then add 1+1 repeatedly")]},
                config={"configurable": {"thread_id": "unit-test-loop-guard"}},
            )
        self.assertEqual(out["route"], "MULTI_STEP_TASK")
        self.assertLessEqual(out["step_count"], cb.MAX_MULTI_STEP_ITERATIONS)

    def test_tool_exception_is_caught_by_dynamic_tool_node(self):
        @tool
        def broken_tool(x: str) -> str:
            """Always fails."""
            raise RuntimeError("Simulated tool crash")

        fake_llm = _FakeChatLLM(
            structured_decision=router.RouteDecision(
                route="MCP_TOOL",
                intent="broken_mcp",
                reason="Calls MCP",
                relevant_mcp_tools=["broken_tool"],
            ),
            chat_responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "broken_tool",
                            "args": {"x": "test"},
                            "id": "broken_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="The tool encountered an error and could not complete."),
            ],
        )

        with (
            patch.object(cb, "get_llm", return_value=fake_llm),
            patch.object(cb, "get_mcp_tools", return_value=[broken_tool]),
            patch.object(cb, "thread_has_document", return_value=False),
        ):
            out = cb.chatbot.invoke(
                {"messages": [HumanMessage(content="Use broken_tool on test")]},
                config={"configurable": {"thread_id": "unit-test-broken-tool"}},
            )
        self.assertEqual(out["route"], "MCP_TOOL")
        self.assertEqual(out["execution_status"], "error")
        self.assertIn("Simulated tool crash", out.get("execution_error") or "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
