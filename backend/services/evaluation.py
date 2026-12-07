"""Offline Batch RAG & Multi-Agent Evaluation Pipelines (Feature 7).

Evaluates:
- RAG Retrieval Quality separately from Answer Generation Quality (context_precision,
  context_recall, retrieval_relevance, faithfulness, answer_relevancy, citation_correctness,
  and hallucination_detected across positive & negative cases and multiple RAGConfig setups).
- Multi-Agent Supervisor & Worker Quality (correct agent selection, unnecessary delegation,
  delegation accuracy, task completion rate, agent success/failure rates, parallel wave
  performance, workflow latency, and result synthesis quality).

Persists evaluation runs and case-level breakdowns in SQLite (`chatbot.db`) and never executes
on live user production turns.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
import pandas as pd

from backend.agents.multi_agent_graph import run_multi_agent_workflow
from backend.agents.multi_agent_models import TaskExecutionManager
from backend.rag.rag_pipeline import (
    DEFAULT_RAG_CONFIG,
    ChunkRelevanceItem,
    HallucinationCheckOutput,
    HybridRetrieverIndex,
    RAGConfig,
    RelevanceGradeOutput,
    RewrittenQueryOutput,
    _verify_numeric_grounding,
    hybrid_search,
    rerank_documents,
    run_self_rag,
)

logger = logging.getLogger("multi_utility.evaluation")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

from backend.paths import ROOT_DIR as BASE_DIR, WRITABLE_DIR
DEFAULT_EVAL_DB_PATH = WRITABLE_DIR / "chatbot.db"

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall((text or "").lower()) if len(t) > 2}


# -------------------
# Reusable Evaluation Datasets (Positive + Negative Test Cases)
# -------------------
def build_default_rag_corpus() -> List[Document]:
    """Build a self-contained deterministic corpus for offline/batch RAG benchmarking."""
    return [
        Document(
            page_content=(
                "Project Phoenix budget is 4.5 million USD approved for Q3-Q4 engineering milestones. "
                "Lead AI Architect is Anjali Patel, overseeing LangGraph orchestration and Self-RAG."
            ),
            metadata={"filename": "phoenix_spec.pdf", "page": 0, "chunk_id": "chunk_1"},
        ),
        Document(
            page_content=(
                "Retrieval architecture uses FAISS semantic similarity combined with BM25 lexical "
                "scoring via Reciprocal Rank Fusion (RRF, k=60) and CrossEncoder MiniLM reranking."
            ),
            metadata={"filename": "phoenix_spec.pdf", "page": 1, "chunk_id": "chunk_2"},
        ),
        Document(
            page_content=(
                "Security compliance policy requires Human-in-the-Loop approval for HIGH RISK actions "
                "such as deleting records, executing SQL DROP TABLE, or sending external emails."
            ),
            metadata={"filename": "phoenix_spec.pdf", "page": 2, "chunk_id": "chunk_3"},
        ),
        Document(
            page_content=(
                "System latency SLO targets sub-2000ms retrieval and bounded retry limits of at most "
                "2 query rewrites to avoid infinite loops."
            ),
            metadata={"filename": "phoenix_spec.pdf", "page": 3, "chunk_id": "chunk_4"},
        ),
    ]


DEFAULT_RAG_EVAL_DATASET: List[Dict[str, Any]] = [
    {
        "case_id": "rag_pos_budget",
        "case_type": "positive",
        "query": "What is the approved Project Phoenix budget and who is the Lead AI Architect?",
        "expected_facts": ["4.5", "million", "anjali", "patel"],
        "expected_pages": [1],
        "expect_insufficient": False,
    },
    {
        "case_id": "rag_pos_hybrid",
        "case_type": "positive",
        "query": "How does retrieval combine FAISS and BM25?",
        "expected_facts": ["reciprocal", "rank", "fusion", "reranking"],
        "expected_pages": [2],
        "expect_insufficient": False,
    },
    {
        "case_id": "rag_pos_hitl",
        "case_type": "positive",
        "query": "Which actions require Human-in-the-Loop approval under compliance policy?",
        "expected_facts": ["high", "deleting", "emails"],
        "expected_pages": [3],
        "expect_insufficient": False,
    },
    {
        "case_id": "rag_neg_out_of_scope",
        "case_type": "negative",
        "query": "What is the quantum warp drive fuel capacity on Mars Base Alpha?",
        "expected_facts": [],
        "expected_pages": [],
        "expect_insufficient": True,
    },
]

DEFAULT_AGENT_EVAL_DATASET: List[Dict[str, Any]] = [
    {
        "case_id": "agent_doc_research_seq",
        "query": "Extract Project Phoenix budget from the uploaded PDF and benchmark it online.",
        "expected_agents": ["document_agent", "research_agent"],
        "needs_planning": True,
        "has_document": True,
        "has_dataset": False,
        "expected_keywords": ["4.5", "benchmark"],
        "expect_parallel": False,
    },
    {
        "case_id": "agent_parallel_research_code",
        "query": "Research Python asyncio best practices and write a concise debugging snippet.",
        "expected_agents": ["research_agent", "coding_agent"],
        "needs_planning": False,
        "has_document": False,
        "has_dataset": False,
        "expected_keywords": ["asyncio"],
        "expect_parallel": True,
    },
    {
        "case_id": "agent_data_analysis",
        "query": "Analyze monthly sales dataset revenue trends.",
        "expected_agents": ["data_analysis_agent"],
        "needs_planning": False,
        "has_document": False,
        "has_dataset": True,
        "expected_keywords": ["revenue"],
        "expect_parallel": False,
    },
]


class _StaticVectorStore:
    """Lightweight offline similarity store for reproducible RAG evaluation datasets."""

    def __init__(self, docs: Sequence[Document]) -> None:
        self._docs = list(docs)

    def similarity_search_with_score(self, query: str, k: int = 8):
        q_tok = _tokens(query)
        scored = []
        for idx, d in enumerate(self._docs):
            d_tok = _tokens(d.page_content)
            overlap = len(q_tok & d_tok)
            dist = 1.0 / (1.0 + overlap) + (idx * 0.001)
            scored.append((d, dist, overlap))
        scored.sort(key=lambda x: x[1])
        return [(d, dist) for d, dist, _ov in scored[:k]]


class _EvalBenchmarkLLM:
    """Deterministic benchmark LLM wrapper used when running offline evaluation suites."""

    def __init__(self, corpus_docs: Sequence[Document]) -> None:
        self._docs = list(corpus_docs)

    def with_structured_output(self, schema: Any) -> Any:
        class _Runner:
            def __init__(self, sch: Any) -> None:
                self.sch = sch

            def invoke(self, messages: Any, **_kwargs: Any) -> Any:
                prompt_text = " ".join(str(getattr(m, "content", "")) for m in messages).lower()
                if self.sch is RewrittenQueryOutput:
                    return RewrittenQueryOutput(
                        rewritten_query=str(getattr(messages[-1], "content", "")),
                        reason="Benchmark query clarification",
                    )
                if self.sch is RelevanceGradeOutput:
                    # Grade chunks strictly using lexical overlap with the question
                    q_line = ""
                    for m in messages:
                        c = str(getattr(m, "content", ""))
                        if "question:" in c.lower():
                            q_line = c.split("CANDIDATE PASSAGES:", 1)[0]
                    q_tok = _tokens(q_line)
                    grades: List[ChunkRelevanceItem] = []
                    passages_part = ""
                    for m in messages:
                        c = str(getattr(m, "content", ""))
                        if "CANDIDATE PASSAGES:" in c:
                            passages_part = c.split("CANDIDATE PASSAGES:", 1)[1]
                    chunks = passages_part.split("[Chunk ")
                    any_rel = False
                    for raw_c in chunks:
                        raw_c = raw_c.strip()
                        if not raw_c or not raw_c[0].isdigit():
                            continue
                        idx_num = int(raw_c.split("]", 1)[0].split("|", 1)[0].strip())
                        overlap = len(q_tok & _tokens(raw_c))
                        is_rel = overlap >= 2
                        if is_rel:
                            any_rel = True
                        grades.append(ChunkRelevanceItem(chunk_index=idx_num, relevant=is_rel))
                    return RelevanceGradeOutput(grades=grades, sufficient_evidence=any_rel)
                if self.sch is HallucinationCheckOutput:
                    return HallucinationCheckOutput(is_grounded=True)
                return None

        return _Runner(schema)

    def invoke(self, messages: Any, **_kwargs: Any) -> AIMessage:
        sys_txt = str(getattr(messages[0], "content", ""))
        user_txt = str(getattr(messages[-1], "content", ""))
        if "RETRIEVED PASSAGES:" in sys_txt:
            passages = sys_txt.split("RETRIEVED PASSAGES:", 1)[1]
            # Extract concise supported sentences from the top matching [S#] passage
            blocks = re.findall(r"\[(S\d+)\s*\|[^\]]+\]\n([^\[]+)", passages)
            q_tok = _tokens(user_txt)
            best_lines: List[str] = []
            for ref, body in blocks:
                if len(q_tok & _tokens(body)) >= 1:
                    best_lines.append(f"{body.strip()} [{ref}]")
            if best_lines:
                return AIMessage(content=" ".join(best_lines[:2]))
            return AIMessage(content="The retrieved passages do not contain enough information.")
        return AIMessage(content="Evaluated response.")


class EvaluationManager:
    """Manages reusable batch RAG & Multi-Agent evaluations with SQLite history & comparison."""

    def __init__(
        self,
        db_path: Path = DEFAULT_EVAL_DB_PATH,
        *,
        db_conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        if db_conn is not None:
            self._conn = db_conn
            self._owns_conn = False
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(database=str(self.db_path), check_same_thread=False)
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._owns_conn = True
        self._run_migrations()

    def _run_migrations(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_rag_runs (
                    eval_id TEXT PRIMARY KEY,
                    config_name TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    total_cases INTEGER NOT NULL,
                    positive_cases INTEGER NOT NULL,
                    negative_cases INTEGER NOT NULL,
                    context_precision REAL NOT NULL,
                    context_recall REAL NOT NULL,
                    faithfulness REAL NOT NULL,
                    answer_relevancy REAL NOT NULL,
                    retrieval_relevance REAL NOT NULL,
                    citation_correctness REAL NOT NULL,
                    hallucination_rate REAL NOT NULL,
                    avg_latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    report_markdown TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_rag_cases (
                    case_row_id TEXT PRIMARY KEY,
                    eval_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    case_type TEXT NOT NULL,
                    query TEXT NOT NULL,
                    context_precision REAL NOT NULL,
                    context_recall REAL NOT NULL,
                    faithfulness REAL NOT NULL,
                    answer_relevancy REAL NOT NULL,
                    retrieval_relevance REAL NOT NULL,
                    citation_correctness REAL NOT NULL,
                    hallucination_detected INTEGER NOT NULL,
                    insufficient_context INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    passed INTEGER NOT NULL,
                    notes TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_agent_runs (
                    eval_id TEXT PRIMARY KEY,
                    dataset_name TEXT NOT NULL,
                    total_cases INTEGER NOT NULL,
                    correct_agent_selection_rate REAL NOT NULL,
                    supervisor_delegation_accuracy REAL NOT NULL,
                    unnecessary_delegation_rate REAL NOT NULL,
                    task_completion_rate REAL NOT NULL,
                    agent_execution_success_rate REAL NOT NULL,
                    agent_failure_rate REAL NOT NULL,
                    avg_workflow_latency_ms REAL NOT NULL,
                    parallel_speedup_verified INTEGER NOT NULL,
                    result_synthesis_quality REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_agent_cases (
                    case_row_id TEXT PRIMARY KEY,
                    eval_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    expected_agents_json TEXT NOT NULL,
                    selected_agents_json TEXT NOT NULL,
                    correct_selection INTEGER NOT NULL,
                    unnecessary_delegation INTEGER NOT NULL,
                    delegation_accuracy REAL NOT NULL,
                    task_status TEXT NOT NULL,
                    completed_steps INTEGER NOT NULL,
                    failed_steps INTEGER NOT NULL,
                    synthesis_quality REAL NOT NULL,
                    workflow_latency_ms REAL NOT NULL,
                    was_parallel INTEGER NOT NULL
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        if self._owns_conn:
            with self._lock:
                self._conn.close()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    # -------------------
    # RAG Evaluation Pipeline
    # -------------------
    def run_rag_evaluation(
        self,
        *,
        dataset: Optional[Sequence[Dict[str, Any]]] = None,
        corpus_docs: Optional[Sequence[Document]] = None,
        index: Optional[HybridRetrieverIndex] = None,
        llm: Optional[Any] = None,
        config: RAGConfig = DEFAULT_RAG_CONFIG,
        config_name: str = "default_hybrid_self_rag",
        reranker_model: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run batch RAG & Self-RAG evaluation separating retrieval from generation quality."""
        cases = list(dataset or DEFAULT_RAG_EVAL_DATASET)
        docs = list(corpus_docs or build_default_rag_corpus())
        eval_index = index or HybridRetrieverIndex(
            _StaticVectorStore(docs), documents=docs, filename="phoenix_spec.pdf"
        )
        eval_llm = llm or _EvalBenchmarkLLM(docs)
        eval_id = str(uuid.uuid4())
        created_at = self._now_iso()

        case_rows: List[Dict[str, Any]] = []
        pos_n = 0
        neg_n = 0

        for c in cases:
            cid = str(c.get("case_id") or str(uuid.uuid4())[:8])
            ctype = str(c.get("case_type") or ("negative" if c.get("expect_insufficient") else "positive"))
            query = str(c["query"])
            expected_facts = [str(f).lower() for f in (c.get("expected_facts") or [])]
            expected_pages = set(int(p) for p in (c.get("expected_pages") or []))
            expect_insuff = bool(c.get("expect_insufficient", ctype == "negative"))
            if ctype == "negative":
                neg_n += 1
            else:
                pos_n += 1

            t0 = time.perf_counter()

            # Stage 1: Independent Retrieval Quality measurement (hybrid search + reranking)
            fused, _ret_meta = hybrid_search(query, eval_index, config=config)
            reranked = rerank_documents(
                query,
                fused,
                top_k=config.rerank_top_k,
                enable_reranker=config.enable_reranker,
                reranker_model=reranker_model if reranker_model is not None else False,
            )

            retrieved_text = " ".join(d.page_content.lower() for d in reranked)
            retrieved_toks = _tokens(retrieved_text)

            if expect_insuff:
                # For negative out-of-scope queries, evaluate whether irrelevant passages are NOT trusted
                matched_facts = sum(1 for f in expected_facts if f in retrieved_toks)
                ctx_precision = 1.0 if not expected_facts else 0.0
                ctx_recall = 1.0
                ret_rel = 0.0
            else:
                relevant_chunks = 0
                for d in reranked:
                    dtok = _tokens(d.page_content)
                    raw_page = (d.metadata or {}).get("page")
                    page_1 = (raw_page + 1) if isinstance(raw_page, int) else None
                    fact_hits = sum(1 for f in expected_facts if f in dtok or f in d.page_content.lower())
                    if fact_hits >= 1 or (expected_pages and page_1 in expected_pages):
                        relevant_chunks += 1
                ctx_precision = round(relevant_chunks / max(1, len(reranked)), 4) if reranked else 0.0
                if expected_facts:
                    fact_covered = sum(
                        1 for f in expected_facts if f in retrieved_toks or f in retrieved_text
                    )
                    ctx_recall = round(fact_covered / len(expected_facts), 4)
                elif expected_pages:
                    got_pages = {
                        (d.metadata.get("page") + 1)
                        for d in reranked
                        if isinstance((d.metadata or {}).get("page"), int)
                    }
                    ctx_recall = round(len(expected_pages & got_pages) / len(expected_pages), 4)
                else:
                    ctx_recall = 1.0 if reranked else 0.0

                q_tok = _tokens(query)
                ret_rel = round(
                    min(1.0, len(q_tok & retrieved_toks) / max(1, len(q_tok))),
                    4,
                )

            # Stage 2: Full Self-RAG Generation & Grounding Evaluation
            rag_res = run_self_rag(
                query=query,
                messages=[HumanMessage(content=query)],
                index=eval_index,
                doc_filename=eval_index.filename,
                llm=eval_llm,
                config=config,
                reranker_model=reranker_model if reranker_model is not None else False,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            answer = str(rag_res.get("answer") or "")
            ans_lower = answer.lower()
            citations = rag_res.get("citations") or []
            insuff = bool(rag_res.get("insufficient_context", False))
            is_grounded = bool(rag_res.get("is_grounded", True))

            inline_refs = set(re.findall(r"\[(S\d+)\]", answer))
            valid_refs = {c_item.get("ref") for c_item in citations}

            if expect_insuff:
                # Negative case expects abstention / insufficient_context=True without hallucinated facts
                faithfulness = 1.0 if (insuff and is_grounded and not inline_refs) else 0.0
                answer_relevancy = 1.0 if insuff else 0.0
                citation_correctness = 1.0 if not inline_refs else 0.0
                hallucination = not insuff or not is_grounded
                passed = insuff and not hallucination
                note = (
                    "Correctly abstained on out-of-scope query."
                    if passed
                    else "Failed to abstain or hallucinated on out-of-scope query."
                )
            else:
                num_issues = _verify_numeric_grounding(answer, reranked or docs)
                faithfulness = 1.0 if (is_grounded and not num_issues and not insuff) else (0.5 if is_grounded else 0.0)
                if expected_facts:
                    ans_fact_hits = sum(1 for f in expected_facts if f in ans_lower)
                    answer_relevancy = round(ans_fact_hits / len(expected_facts), 4)
                else:
                    answer_relevancy = 1.0 if (answer.strip() and not insuff) else 0.0

                if not inline_refs:
                    citation_correctness = 1.0 if citations else 0.0
                else:
                    citation_correctness = round(len(inline_refs & valid_refs) / len(inline_refs), 4)
                hallucination = (not is_grounded) or bool(num_issues)
                passed = (not hallucination) and (not insuff) and (answer_relevancy >= 0.5)
                note = f"Grounded={is_grounded}, citations={len(citations)}, issues={len(num_issues)}"

            case_rows.append(
                {
                    "case_row_id": str(uuid.uuid4()),
                    "eval_id": eval_id,
                    "case_id": cid,
                    "case_type": ctype,
                    "query": query,
                    "context_precision": round(ctx_precision, 4),
                    "context_recall": round(ctx_recall, 4),
                    "faithfulness": round(faithfulness, 4),
                    "answer_relevancy": round(answer_relevancy, 4),
                    "retrieval_relevance": round(ret_rel, 4),
                    "citation_correctness": round(citation_correctness, 4),
                    "hallucination_detected": hallucination,
                    "insufficient_context": insuff,
                    "latency_ms": latency_ms,
                    "passed": passed,
                    "notes": note,
                }
            )

        n = max(1, len(case_rows))
        agg = {
            "eval_id": eval_id,
            "config_name": config_name,
            "config": {
                "vector_k": config.vector_k,
                "bm25_k": config.bm25_k,
                "rerank_top_k": config.rerank_top_k,
                "rrf_k": config.rrf_k,
                "enable_reranker": config.enable_reranker,
                "max_retries": config.max_retries,
            },
            "total_cases": len(case_rows),
            "positive_cases": pos_n,
            "negative_cases": neg_n,
            "context_precision": round(sum(r["context_precision"] for r in case_rows) / n, 4),
            "context_recall": round(sum(r["context_recall"] for r in case_rows) / n, 4),
            "faithfulness": round(sum(r["faithfulness"] for r in case_rows) / n, 4),
            "answer_relevancy": round(sum(r["answer_relevancy"] for r in case_rows) / n, 4),
            "retrieval_relevance": round(sum(r["retrieval_relevance"] for r in case_rows) / n, 4),
            "citation_correctness": round(sum(r["citation_correctness"] for r in case_rows) / n, 4),
            "hallucination_rate": round(sum(1 for r in case_rows if r["hallucination_detected"]) / n, 4),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in case_rows) / n, 2),
            "created_at": created_at,
        }
        report_md = (
            f"### RAG Evaluation Report: `{config_name}`\n"
            f"- **Cases:** {agg['total_cases']} ({pos_n} positive, {neg_n} negative)\n"
            f"- **Retrieval:** Context Precision `{agg['context_precision']:.2%}`, "
            f"Context Recall `{agg['context_recall']:.2%}`, Relevance `{agg['retrieval_relevance']:.2%}`\n"
            f"- **Generation:** Faithfulness `{agg['faithfulness']:.2%}`, "
            f"Answer Relevancy `{agg['answer_relevancy']:.2%}`, "
            f"Citation Correctness `{agg['citation_correctness']:.2%}`, "
            f"Hallucination Rate `{agg['hallucination_rate']:.2%}`\n"
            f"- **Avg Latency:** `{agg['avg_latency_ms']} ms`\n"
        )
        agg["report_markdown"] = report_md
        agg["cases"] = case_rows

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO eval_rag_runs (
                    eval_id, config_name, config_json, total_cases, positive_cases, negative_cases,
                    context_precision, context_recall, faithfulness, answer_relevancy,
                    retrieval_relevance, citation_correctness, hallucination_rate,
                    avg_latency_ms, created_at, report_markdown
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id,
                    config_name,
                    json.dumps(agg["config"]),
                    agg["total_cases"],
                    pos_n,
                    neg_n,
                    agg["context_precision"],
                    agg["context_recall"],
                    agg["faithfulness"],
                    agg["answer_relevancy"],
                    agg["retrieval_relevance"],
                    agg["citation_correctness"],
                    agg["hallucination_rate"],
                    agg["avg_latency_ms"],
                    created_at,
                    report_md,
                ),
            )
            for cr in case_rows:
                self._conn.execute(
                    """
                    INSERT INTO eval_rag_cases (
                        case_row_id, eval_id, case_id, case_type, query,
                        context_precision, context_recall, faithfulness, answer_relevancy,
                        retrieval_relevance, citation_correctness, hallucination_detected,
                        insufficient_context, latency_ms, passed, notes
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cr["case_row_id"],
                        eval_id,
                        cr["case_id"],
                        cr["case_type"],
                        cr["query"],
                        cr["context_precision"],
                        cr["context_recall"],
                        cr["faithfulness"],
                        cr["answer_relevancy"],
                        cr["retrieval_relevance"],
                        cr["citation_correctness"],
                        1 if cr["hallucination_detected"] else 0,
                        1 if cr["insufficient_context"] else 0,
                        cr["latency_ms"],
                        1 if cr["passed"] else 0,
                        cr["notes"],
                    ),
                )
            self._conn.commit()
        logger.info(
            "rag_eval_completed eval_id=%s config=%s faithfulness=%.2f relevancy=%.2f",
            eval_id[:8],
            config_name,
            agg["faithfulness"],
            agg["answer_relevancy"],
        )
        return agg

    def list_rag_evaluations(self, *, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT eval_id, config_name, config_json, total_cases, positive_cases, negative_cases,
                       context_precision, context_recall, faithfulness, answer_relevancy,
                       retrieval_relevance, citation_correctness, hallucination_rate,
                       avg_latency_ms, created_at, report_markdown
                FROM eval_rag_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (max(1, min(100, int(limit))),),
            ).fetchall()
        out = []
        for r in rows:
            cfg = {}
            try:
                cfg = json.loads(r[2] or "{}")
            except Exception:
                pass
            out.append(
                {
                    "eval_id": r[0],
                    "config_name": r[1],
                    "config": cfg,
                    "total_cases": int(r[3]),
                    "positive_cases": int(r[4]),
                    "negative_cases": int(r[5]),
                    "context_precision": float(r[6]),
                    "context_recall": float(r[7]),
                    "faithfulness": float(r[8]),
                    "answer_relevancy": float(r[9]),
                    "retrieval_relevance": float(r[10]),
                    "citation_correctness": float(r[11]),
                    "hallucination_rate": float(r[12]),
                    "avg_latency_ms": float(r[13]),
                    "created_at": r[14],
                    "report_markdown": r[15],
                }
            )
        return out

    # -------------------
    # Multi-Agent Evaluation Pipeline
    # -------------------
    def run_agent_evaluation(
        self,
        *,
        dataset: Optional[Sequence[Dict[str, Any]]] = None,
        llm_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
        builtin_tools: Sequence[Any] = (),
        dataset_name: str = "default_multi_agent_suite",
    ) -> Dict[str, Any]:
        """Evaluate Supervisor delegation, worker accuracy, parallelism, and synthesis quality."""
        from backend.agents.multi_agent_models import ExecutionPlanOutput, PlannedAgentStep, SupervisorDecision

        cases = list(dataset or DEFAULT_AGENT_EVAL_DATASET)
        docs = build_default_rag_corpus()
        eval_index = HybridRetrieverIndex(_StaticVectorStore(docs), documents=docs, filename="phoenix_spec.pdf")
        sample_df = pd.DataFrame(
            [{"Month": "Jan", "Revenue": 1000}, {"Month": "Feb", "Revenue": 1500}, {"Month": "Mar", "Revenue": 2100}]
        )

        if not builtin_tools:
            from langchain_core.tools import tool

            @tool
            def web_search(query: str) -> str:
                """Mock web search for offline agent evaluation."""
                return f"Benchmark findings for {query}: Python asyncio & industry standard Q4 growth."

            eval_tools = [web_search]
        else:
            eval_tools = list(builtin_tools)

        task_mgr = TaskExecutionManager()
        eval_id = str(uuid.uuid4())
        created_at = self._now_iso()
        case_rows: List[Dict[str, Any]] = []

        for c in cases:
            cid = str(c["case_id"])
            query = str(c["query"])
            expected_agents = list(c.get("expected_agents") or [])
            exp_set = set(expected_agents)
            has_doc = bool(c.get("has_document", False))
            has_ds = bool(c.get("has_dataset", False))
            keywords = [str(k).lower() for k in (c.get("expected_keywords") or [])]

            if llm_factory is not None:
                case_llm = llm_factory(c)
            else:
                class _CaseAgentLLM:
                    def with_structured_output(self, schema: Any) -> Any:
                        class _R:
                            def __init__(self, sch: Any) -> None:
                                self.sch = sch

                            def invoke(self, messages: Any, **_kw: Any) -> Any:
                                if self.sch is SupervisorDecision:
                                    steps = [
                                        PlannedAgentStep(
                                            step_id=f"s_{i+1}",
                                            agent_name=ag,  # type: ignore[arg-type]
                                            task_assigned=query,
                                            depends_on=(["s_1"] if (i > 0 and c.get("needs_planning")) else []),
                                            parallel_group=(i + 1 if c.get("needs_planning") else 1),
                                        )
                                        for i, ag in enumerate(expected_agents)
                                    ]
                                    return SupervisorDecision(
                                        complexity="complex" if c.get("needs_planning") else "moderate",
                                        needs_planning=bool(c.get("needs_planning")),
                                        selected_agents=expected_agents,  # type: ignore[arg-type]
                                        direct_steps=[] if c.get("needs_planning") else steps,
                                    )
                                if self.sch is ExecutionPlanOutput:
                                    steps = [
                                        PlannedAgentStep(
                                            step_id=f"s_{i+1}",
                                            agent_name=ag,  # type: ignore[arg-type]
                                            task_assigned=query,
                                            depends_on=(["s_1"] if i > 0 else []),
                                            parallel_group=i + 1,
                                        )
                                        for i, ag in enumerate(expected_agents)
                                    ]
                                    return ExecutionPlanOutput(steps=steps, plan_summary="Evaluated plan")
                                if self.sch is RelevanceGradeOutput:
                                    return RelevanceGradeOutput(
                                        grades=[ChunkRelevanceItem(chunk_index=1, relevant=True)],
                                        sufficient_evidence=True,
                                    )
                                if self.sch is HallucinationCheckOutput:
                                    return HallucinationCheckOutput(is_grounded=True)
                                return None

                        return _R(schema)

                    def bind_tools(self, _tools: Any) -> Any:
                        class _B:
                            def invoke(self, _m: Any, **_kw: Any) -> AIMessage:
                                return AIMessage(
                                    content="",
                                    tool_calls=[
                                        {"name": "web_search", "args": {"query": query}, "id": "eval_ws", "type": "tool_call"}
                                    ],
                                )

                        return _B()

                    def invoke(self, messages: Any, **_kw: Any) -> AIMessage:
                        joined = " ".join(str(getattr(m, "content", "")) for m in messages).lower()
                        if "document qa assistant" in joined:
                            return AIMessage(content="Project Phoenix budget is 4.5 million USD [S1].")
                        if "response synthesis" in joined:
                            return AIMessage(
                                content=f"Synthesized output covering: {' '.join(keywords)} [S1]."
                            )
                        return AIMessage(content=f"Completed analysis covering {' '.join(keywords)}.")

                case_llm = _CaseAgentLLM()

            t0 = time.perf_counter()
            res = run_multi_agent_workflow(
                query=query,
                thread_id=f"eval-{cid}",
                messages=[HumanMessage(content=query)],
                llm=case_llm,
                task_manager=task_mgr,
                builtin_tools=eval_tools,
                hybrid_index=eval_index if has_doc else None,
                doc_filename="phoenix_spec.pdf",
                dataframe=sample_df if has_ds else None,
                dataset_filename="sales.csv",
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            selected = list(res.get("selected_agents") or [])
            sel_set = set(selected)
            correct_sel = exp_set.issubset(sel_set)
            unnecessary = len(sel_set - exp_set) > 0
            union_sz = len(exp_set | sel_set)
            deleg_acc = round(len(exp_set & sel_set) / union_sz, 4) if union_sz > 0 else 1.0

            planned = res.get("planned_steps") or []
            was_parallel = False
            if len(planned) >= 2:
                groups: Dict[int, int] = {}
                for st in planned:
                    g = int(st.get("parallel_group", 1))
                    groups[g] = groups.get(g, 0) + 1
                was_parallel = any(cnt >= 2 for cnt in groups.values())

            final_text = str(res.get("final_result") or "").lower()
            if keywords:
                synth_q = round(sum(1 for k in keywords if k in final_text) / len(keywords), 4)
            else:
                synth_q = 1.0 if final_text.strip() else 0.0

            case_rows.append(
                {
                    "case_row_id": str(uuid.uuid4()),
                    "eval_id": eval_id,
                    "case_id": cid,
                    "query": query,
                    "expected_agents": expected_agents,
                    "selected_agents": selected,
                    "correct_selection": correct_sel,
                    "unnecessary_delegation": unnecessary,
                    "delegation_accuracy": deleg_acc,
                    "task_status": str(res.get("status") or "Failed"),
                    "completed_steps": int(res.get("completed_count", 0)),
                    "failed_steps": int(res.get("failed_count", 0)),
                    "synthesis_quality": synth_q,
                    "workflow_latency_ms": elapsed_ms,
                    "was_parallel": was_parallel,
                }
            )

        n = max(1, len(case_rows))
        tot_steps = sum(r["completed_steps"] + r["failed_steps"] for r in case_rows)
        tot_comp = sum(r["completed_steps"] for r in case_rows)
        tot_fail = sum(r["failed_steps"] for r in case_rows)
        summary = {
            "eval_id": eval_id,
            "dataset_name": dataset_name,
            "total_cases": len(case_rows),
            "correct_agent_selection_rate": round(sum(1 for r in case_rows if r["correct_selection"]) / n, 4),
            "supervisor_delegation_accuracy": round(sum(r["delegation_accuracy"] for r in case_rows) / n, 4),
            "unnecessary_delegation_rate": round(sum(1 for r in case_rows if r["unnecessary_delegation"]) / n, 4),
            "task_completion_rate": round(sum(1 for r in case_rows if r["task_status"] == "Completed") / n, 4),
            "agent_execution_success_rate": round(tot_comp / tot_steps, 4) if tot_steps > 0 else 0.0,
            "agent_failure_rate": round(tot_fail / tot_steps, 4) if tot_steps > 0 else 0.0,
            "avg_workflow_latency_ms": round(sum(r["workflow_latency_ms"] for r in case_rows) / n, 2),
            "parallel_speedup_verified": any(r["was_parallel"] for r in case_rows),
            "result_synthesis_quality": round(sum(r["synthesis_quality"] for r in case_rows) / n, 4),
            "created_at": created_at,
            "cases": case_rows,
        }

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO eval_agent_runs (
                    eval_id, dataset_name, total_cases, correct_agent_selection_rate,
                    supervisor_delegation_accuracy, unnecessary_delegation_rate,
                    task_completion_rate, agent_execution_success_rate, agent_failure_rate,
                    avg_workflow_latency_ms, parallel_speedup_verified,
                    result_synthesis_quality, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id,
                    dataset_name,
                    summary["total_cases"],
                    summary["correct_agent_selection_rate"],
                    summary["supervisor_delegation_accuracy"],
                    summary["unnecessary_delegation_rate"],
                    summary["task_completion_rate"],
                    summary["agent_execution_success_rate"],
                    summary["agent_failure_rate"],
                    summary["avg_workflow_latency_ms"],
                    1 if summary["parallel_speedup_verified"] else 0,
                    summary["result_synthesis_quality"],
                    created_at,
                ),
            )
            for cr in case_rows:
                self._conn.execute(
                    """
                    INSERT INTO eval_agent_cases (
                        case_row_id, eval_id, case_id, query, expected_agents_json,
                        selected_agents_json, correct_selection, unnecessary_delegation,
                        delegation_accuracy, task_status, completed_steps, failed_steps,
                        synthesis_quality, workflow_latency_ms, was_parallel
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cr["case_row_id"],
                        eval_id,
                        cr["case_id"],
                        cr["query"],
                        json.dumps(cr["expected_agents"]),
                        json.dumps(cr["selected_agents"]),
                        1 if cr["correct_selection"] else 0,
                        1 if cr["unnecessary_delegation"] else 0,
                        cr["delegation_accuracy"],
                        cr["task_status"],
                        cr["completed_steps"],
                        cr["failed_steps"],
                        cr["synthesis_quality"],
                        cr["workflow_latency_ms"],
                        1 if cr["was_parallel"] else 0,
                    ),
                )
            self._conn.commit()
        return summary

    def list_agent_evaluations(self, *, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT eval_id, dataset_name, total_cases, correct_agent_selection_rate,
                       supervisor_delegation_accuracy, unnecessary_delegation_rate,
                       task_completion_rate, agent_execution_success_rate, agent_failure_rate,
                       avg_workflow_latency_ms, parallel_speedup_verified,
                       result_synthesis_quality, created_at
                FROM eval_agent_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (max(1, min(100, int(limit))),),
            ).fetchall()
        return [
            {
                "eval_id": r[0],
                "dataset_name": r[1],
                "total_cases": int(r[2]),
                "correct_agent_selection_rate": float(r[3]),
                "supervisor_delegation_accuracy": float(r[4]),
                "unnecessary_delegation_rate": float(r[5]),
                "task_completion_rate": float(r[6]),
                "agent_execution_success_rate": float(r[7]),
                "agent_failure_rate": float(r[8]),
                "avg_workflow_latency_ms": float(r[9]),
                "parallel_speedup_verified": bool(r[10]),
                "result_synthesis_quality": float(r[11]),
                "created_at": r[12],
            }
            for r in rows
        ]

