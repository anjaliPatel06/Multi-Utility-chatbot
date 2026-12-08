"""Comprehensive unit, edge-case, and evaluation tests for Feature 2: Advanced RAG + Self-RAG."""

from __future__ import annotations

import os
import unittest

os.environ["LANGSMITH_TRACING"] = "false"

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from backend.rag import rag_evaluator
from backend.rag import rag_pipeline as rp


class _FakeVectorStore:
    """In-memory deterministic vector store stub implementing similarity_search_with_score."""

    def __init__(self, docs):
        self._docs = list(docs)

    def similarity_search_with_score(self, query: str, k: int = 8):
        q_tokens = set(rp._tokenize(query))
        scored = []
        for doc in self._docs:
            d_tokens = set(rp._tokenize(doc.page_content))
            overlap = len(q_tokens & d_tokens)
            # Lower distance = closer match
            distance = 1.0 / (1.0 + overlap)
            scored.append((doc, distance))
        scored.sort(key=lambda item: item[1])
        return scored[:k]


class _FakeReranker:
    """Deterministic cross-encoder stub scoring by token overlap."""

    def predict(self, pairs):
        scores = []
        for query, passage in pairs:
            q_tokens = set(rp._tokenize(query))
            p_tokens = set(rp._tokenize(passage))
            scores.append(float(len(q_tokens & p_tokens)))
        return scores


class _ScriptedStructured:
    def __init__(self, schema, handler):
        self._schema = schema
        self._handler = handler

    def invoke(self, messages):
        return self._handler(self._schema, messages)


class _ScriptedRAGLLM:
    """Scripted LLM stub supporting structured output and answer generation."""

    def __init__(self, structured_handler, answer_handler):
        self._structured_handler = structured_handler
        self._answer_handler = answer_handler
        self.answer_calls = 0

    def with_structured_output(self, schema):
        return _ScriptedStructured(schema, self._structured_handler)

    def invoke(self, messages, config=None):
        self.answer_calls += 1
        return AIMessage(content=self._answer_handler(self.answer_calls, messages))


def _sample_corpus():
    return [
        Document(
            page_content="Project Phoenix has a total approved budget of 4.5 million USD for FY2026.",
            metadata={"filename": "phoenix.pdf", "page": 0, "chunk_id": "chunk_1"},
        ),
        Document(
            page_content="Anjali Patel serves as the Lead AI Engineer for Project Phoenix and oversees the LangGraph router.",
            metadata={"filename": "phoenix.pdf", "page": 1, "chunk_id": "chunk_2"},
        ),
        Document(
            page_content="Phase 2 introduces Hybrid Search combining FAISS vectors and BM25 with RRF fusion and CrossEncoder reranking.",
            metadata={"filename": "phoenix.pdf", "page": 2, "chunk_id": "chunk_3"},
        ),
        Document(
            page_content="The target latency SLA for document retrieval is under 250 milliseconds per query.",
            metadata={"filename": "phoenix.pdf", "page": 3, "chunk_id": "chunk_4"},
        ),
        Document(
            page_content="Quarterly cafeteria menu includes masala chai, espresso, and sandwiches.",
            metadata={"filename": "phoenix.pdf", "page": 4, "chunk_id": "chunk_5"},
        ),
    ]


class TestHybridSearchAndReranking(unittest.TestCase):
    def test_hybrid_search_rrf_deduplicates_and_preserves_metadata(self):
        docs = _sample_corpus()
        index = rp.HybridRetrieverIndex(_FakeVectorStore(docs), documents=docs, filename="phoenix.pdf")
        fused, metrics = rp.hybrid_search("Project Phoenix 4.5 million USD budget", index)

        self.assertGreater(metrics["vector_hits"], 0)
        self.assertGreater(metrics["bm25_hits"], 0)
        self.assertEqual(len(fused), metrics["fused_unique"])
        # Exact keyword match chunk_1 should rank #1
        self.assertEqual(fused[0].metadata["chunk_id"], "chunk_1")
        self.assertEqual(fused[0].metadata["filename"], "phoenix.pdf")
        self.assertEqual(fused[0].metadata["page"], 0)
        self.assertIn("rrf_score", fused[0].metadata)

    def test_rerank_respects_top_k_and_handles_empty(self):
        docs = _sample_corpus()
        reranked = rp.rerank_documents(
            "Who is the Lead AI Engineer?",
            docs,
            top_k=2,
            enable_reranker=True,
            reranker_model=_FakeReranker(),
        )
        self.assertEqual(len(reranked), 2)
        self.assertEqual(reranked[0].metadata["chunk_id"], "chunk_2")
        self.assertIn("rerank_score", reranked[0].metadata)
        self.assertEqual(rp.rerank_documents("anything", [], top_k=3), [])


class TestSelfRAGWorkflow(unittest.TestCase):
    def setUp(self):
        self.docs = _sample_corpus()
        self.index = rp.HybridRetrieverIndex(
            _FakeVectorStore(self.docs), documents=self.docs, filename="phoenix.pdf"
        )
        self.reranker = _FakeReranker()

    def _default_structured(self, schema, messages):
        if schema is rp.RewrittenQueryOutput:
            return rp.RewrittenQueryOutput(
                rewritten_query="Anjali Patel Lead AI Engineer Project Phoenix role",
                reason="Clarified pronoun from conversation history.",
            )
        if schema is rp.RelevanceGradeOutput:
            # Mark any passage that is not the cafeteria menu as relevant
            sys_text = str(messages[0].content)
            grades = []
            for idx in range(1, 5):
                marker = f"[{idx}]"
                if marker in sys_text:
                    seg = sys_text.split(marker, 1)[1].split(f"[{idx + 1}]", 1)[0]
                    is_rel = "cafeteria" not in seg.lower()
                    grades.append(rp.ChunkRelevanceItem(chunk_index=idx, relevant=is_rel))
            return rp.RelevanceGradeOutput(
                grades=grades,
                sufficient_evidence=any(g.relevant for g in grades),
            )
        if schema is rp.HallucinationCheckOutput:
            return rp.HallucinationCheckOutput(is_grounded=True)
        raise AssertionError(f"Unexpected schema {schema}")

    def test_direct_factual_and_numerical_question_with_citations(self):
        llm = _ScriptedRAGLLM(
            self._default_structured,
            lambda n, msgs: "The approved budget for Project Phoenix is 4.5 million USD [S1].",
        )
        res = rp.run_self_rag(
            query="What is the approved budget for Project Phoenix in FY2026?",
            messages=[HumanMessage(content="What is the approved budget for Project Phoenix in FY2026?")],
            index=self.index,
            doc_filename="phoenix.pdf",
            llm=llm,
            reranker_model=self.reranker,
        )
        self.assertFalse(res["query_rewritten"])  # Clear query avoids unnecessary rewrite
        self.assertFalse(res["insufficient_context"])
        self.assertTrue(res["is_grounded"])
        self.assertIn("4.5 million USD", res["answer"])
        self.assertIn("**Sources:**", res["answer"])
        self.assertEqual(res["citations"][0]["filename"], "phoenix.pdf")
        self.assertEqual(res["citations"][0]["page"], 1)  # 0-indexed page 0 -> Page 1
        self.assertIn("Hybrid Search Completed", res["rag_steps"])
        self.assertIn("Reranking Completed", res["rag_steps"])
        self.assertIn("Relevance Check", res["rag_steps"])
        self.assertIn("Citation Sources", res["rag_steps"])

    def test_conversational_followup_triggers_query_rewrite(self):
        llm = _ScriptedRAGLLM(
            self._default_structured,
            lambda n, msgs: "Anjali Patel oversees the LangGraph router as Lead AI Engineer [S1].",
        )
        history = [
            HumanMessage(content="Who is Anjali Patel in Project Phoenix?"),
            AIMessage(content="Anjali Patel is the Lead AI Engineer."),
            HumanMessage(content="What does she oversee?"),
        ]
        res = rp.run_self_rag(
            query="What does she oversee?",
            messages=history,
            index=self.index,
            doc_filename="phoenix.pdf",
            llm=llm,
            reranker_model=self.reranker,
        )
        self.assertTrue(res["query_rewritten"])
        self.assertIn("Query Rewritten", res["rag_steps"])
        self.assertIn("Anjali Patel", res["answer"])

    def test_irrelevant_retrieval_retries_and_respects_max_retries(self):
        rewrite_counter = {"n": 0}

        def all_irrelevant_structured(schema, messages):
            if schema is rp.RewrittenQueryOutput:
                rewrite_counter["n"] += 1
                return rp.RewrittenQueryOutput(
                    rewritten_query=f"quantum dark matter fusion attempt {rewrite_counter['n']}",
                    reason="Retry with expanded terms",
                )
            if schema is rp.RelevanceGradeOutput:
                return rp.RelevanceGradeOutput(
                    grades=[rp.ChunkRelevanceItem(chunk_index=1, relevant=False)],
                    sufficient_evidence=False,
                )
            return rp.HallucinationCheckOutput(is_grounded=True)

        llm = _ScriptedRAGLLM(
            all_irrelevant_structured,
            lambda n, msgs: "Should not be called",
        )
        cfg = rp.RAGConfig(max_retries=2, rerank_top_k=2)
        res = rp.run_self_rag(
            query="What is the quantum fusion reactor output?",
            messages=[HumanMessage(content="What is the quantum fusion reactor output?")],
            index=self.index,
            doc_filename="phoenix.pdf",
            llm=llm,
            config=cfg,
            reranker_model=self.reranker,
        )
        self.assertTrue(res["insufficient_context"])
        self.assertEqual(res["citations"], [])
        self.assertEqual(llm.answer_calls, 0)
        # Initial attempt + 2 rewrite retries = 3 grading runs, capped cleanly
        self.assertEqual(res["retry_count"], 3)
        self.assertEqual(rewrite_counter["n"], 2)
        self.assertIn("could not find sufficient supporting information", res["answer"])

    def test_empty_retrieval_results_handled_gracefully(self):
        empty_index = rp.HybridRetrieverIndex(_FakeVectorStore([]), documents=[], filename="empty.pdf")
        llm = _ScriptedRAGLLM(self._default_structured, lambda n, msgs: "Unused")
        res = rp.run_self_rag(
            query="What is the budget?",
            messages=[HumanMessage(content="What is the budget?")],
            index=empty_index,
            doc_filename="empty.pdf",
            llm=llm,
            config=rp.RAGConfig(max_retries=1),
            reranker_model=self.reranker,
        )
        self.assertTrue(res["insufficient_context"])
        self.assertEqual(res["citations"], [])
        self.assertEqual(llm.answer_calls, 0)

    def test_whole_document_overview_samples_and_bypasses_strict_chunk_rejection(self):
        long_docs = [
            Document(
                page_content=f"Section {i}: Key architectural details for module {i}.",
                metadata={"filename": "guide.pdf", "page": i - 1, "chunk_id": f"c_{i}"},
            )
            for i in range(1, 16)
        ]
        long_index = rp.HybridRetrieverIndex(
            _FakeVectorStore(long_docs), documents=long_docs, filename="guide.pdf"
        )

        # Even if a stubbed grader would say False, overview queries treat sampled chunks as relevant
        def skeptical_grader(schema, messages):
            if schema is rp.RelevanceGradeOutput:
                raise AssertionError("Overview query should not rely on strict snippet grader rejection")
            if schema is rp.HallucinationCheckOutput:
                return rp.HallucinationCheckOutput(is_grounded=True)
            return self._default_structured(schema, messages)

        captured_contexts = []

        def summarize_answer(call_num, messages):
            captured_contexts.append(str(messages[0].content))
            return "Overview: covers Section 1 through Section 15 [S1]."

        llm = _ScriptedRAGLLM(skeptical_grader, summarize_answer)
        res = rp.run_self_rag(
            query=(
                "Summarize the entire uploaded PDF, covering all major topics. "
                "Organize the summary topic-wise and highlight important concepts."
            ),
            messages=[HumanMessage(content="Summarize the entire uploaded PDF")],
            index=long_index,
            doc_filename="guide.pdf",
            llm=llm,
            reranker_model=self.reranker,
        )
        self.assertFalse(res["insufficient_context"])
        self.assertFalse(res["query_rewritten"])
        self.assertEqual(llm.answer_calls, 1)
        self.assertIn("Section 1:", captured_contexts[0])
        self.assertIn("Section 15:", captured_contexts[0])
        self.assertIn("Overview:", res["answer"])

    def test_hallucination_and_incorrect_citation_detected_and_corrected(self):
        def grounded_after_correction(schema, messages):
            if schema is rp.HallucinationCheckOutput:
                return rp.HallucinationCheckOutput(is_grounded=True)
            return self._default_structured(schema, messages)

        def draft_then_fixed(call_num, messages):
            if call_num == 1:
                # Fabricates Page 99 and unsupported number 999
                return "The budget is 999 million USD on Page 99 [S1]."
            return "The approved budget for Project Phoenix is 4.5 million USD [S1]."

        llm = _ScriptedRAGLLM(grounded_after_correction, draft_then_fixed)
        res = rp.run_self_rag(
            query="What is the Project Phoenix budget?",
            messages=[HumanMessage(content="What is the Project Phoenix budget?")],
            index=self.index,
            doc_filename="phoenix.pdf",
            llm=llm,
            config=rp.RAGConfig(max_hallucination_retries=1),
            reranker_model=self.reranker,
        )
        self.assertEqual(llm.answer_calls, 2)
        self.assertTrue(res["is_grounded"])
        self.assertNotIn("Page 99", res["answer"])
        self.assertIn("4.5 million USD", res["answer"])

    def test_persistent_hallucination_blocks_fabricated_answer(self):
        def always_ungrounded(schema, messages):
            if schema is rp.HallucinationCheckOutput:
                return rp.HallucinationCheckOutput(
                    is_grounded=False,
                    unsupported_claims=["Fabricated revenue figure"],
                    correction_instruction="Remove unsupported revenue figure.",
                )
            return self._default_structured(schema, messages)

        llm = _ScriptedRAGLLM(
            always_ungrounded,
            lambda n, msgs: "Annual revenue is 888 billion USD.",
        )
        res = rp.run_self_rag(
            query="What is the revenue?",
            messages=[HumanMessage(content="What is the revenue?")],
            index=self.index,
            doc_filename="phoenix.pdf",
            llm=llm,
            config=rp.RAGConfig(max_hallucination_retries=1),
            reranker_model=self.reranker,
        )
        self.assertFalse(res["is_grounded"])
        self.assertTrue(res["insufficient_context"])
        self.assertIn("did not fully support", res["answer"])


class TestRAGEvaluationSuite(unittest.TestCase):
    def test_evaluation_metrics_across_question_types(self):
        docs = _sample_corpus()
        index = rp.HybridRetrieverIndex(_FakeVectorStore(docs), documents=docs, filename="phoenix.pdf")
        reranker = _FakeReranker()

        def eval_structured(schema, messages):
            if schema is rp.RewrittenQueryOutput:
                return rp.RewrittenQueryOutput(
                    rewritten_query="Anjali Patel Lead AI Engineer oversees LangGraph router",
                    reason="Clarified follow-up",
                )
            if schema is rp.RelevanceGradeOutput:
                q = str(messages[1].content).lower()
                if "bitcoin" in q:
                    return rp.RelevanceGradeOutput(
                        grades=[rp.ChunkRelevanceItem(chunk_index=1, relevant=False)],
                        sufficient_evidence=False,
                    )
                return rp.RelevanceGradeOutput(
                    grades=[rp.ChunkRelevanceItem(chunk_index=1, relevant=True)],
                    sufficient_evidence=True,
                )
            return rp.HallucinationCheckOutput(is_grounded=True)

        def eval_answer(call_num, messages):
            q = str(messages[1].content).lower()
            if "budget" in q:
                return "Project Phoenix has an approved budget of 4.5 million USD for FY2026 [S1]."
            if "latency" in q or "hybrid" in q:
                return "Phase 2 uses Hybrid Search with FAISS and BM25 plus RRF fusion and CrossEncoder reranking, with a target latency SLA under 250 milliseconds [S1]."
            if "oversee" in q:
                return "Anjali Patel is the Lead AI Engineer who oversees the LangGraph router [S1]."
            return "Information not found."

        llm = _ScriptedRAGLLM(eval_structured, eval_answer)

        samples = [
            rag_evaluator.RAGEvalSample(
                category="direct_factual_numerical",
                question="What is the approved budget for Project Phoenix in FY2026?",
                ground_truth="4.5 million USD",
                expected_keywords=["4.5", "million", "budget"],
            ),
            rag_evaluator.RAGEvalSample(
                category="multi_hop",
                question="What search method does Phase 2 use and what is the retrieval latency SLA?",
                ground_truth="Hybrid Search with FAISS, BM25, RRF fusion, CrossEncoder reranking, under 250 milliseconds.",
                expected_keywords=["hybrid", "250"],
            ),
            rag_evaluator.RAGEvalSample(
                category="follow_up",
                question="What does she oversee?",
                ground_truth="Anjali Patel oversees the LangGraph router.",
                expected_keywords=["anjali", "langgraph"],
                messages=[
                    HumanMessage(content="Who is Anjali Patel?"),
                    AIMessage(content="She is the Lead AI Engineer."),
                    HumanMessage(content="What does she oversee?"),
                ],
            ),
            rag_evaluator.RAGEvalSample(
                category="no_supporting_info",
                question="What is the Bitcoin reserve allocation in Project Phoenix?",
                ground_truth="Not mentioned in document",
                expected_keywords=[],
                expect_insufficient=True,
            ),
        ]

        report = rag_evaluator.evaluate_rag_pipeline(
            samples,
            index=index,
            doc_filename="phoenix.pdf",
            llm=llm,
            config=rp.RAGConfig(max_retries=1, rerank_top_k=3),
            reranker_model=reranker,
        )
        self.assertEqual(report["sample_count"], 4)
        self.assertGreaterEqual(report["avg_context_precision"], 0.75)
        self.assertGreaterEqual(report["avg_context_recall"], 0.75)
        self.assertGreaterEqual(report["avg_faithfulness"], 0.75)
        self.assertGreater(report["avg_retrieval_latency_ms"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
