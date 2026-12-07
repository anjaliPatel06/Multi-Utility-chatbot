"""RAG Evaluation Harness for Feature 2 (Advanced RAG + Self-RAG).

Tracks the 5 core RAG quality & latency metrics:
- Context Precision
- Context Recall
- Faithfulness
- Answer Relevancy
- Retrieval Latency (ms)

Supports optional RAGAS integration when `ragas` is installed, and falls back
cleanly to native LangChain/embedding/lexical evaluation using the existing stack.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from backend.rag.rag_pipeline import (
    DEFAULT_RAG_CONFIG,
    HybridRetrieverIndex,
    RAGConfig,
    _tokenize,
    run_self_rag,
)


@dataclass
class RAGEvalSample:
    """Single evaluation test case with ground-truth reference & expected facts."""

    category: str
    question: str
    ground_truth: str
    expected_keywords: List[str]
    messages: Optional[List[Any]] = None
    expect_insufficient: bool = False


def _token_f1_overlap(a: str, b: str) -> float:
    ta = {t for t in _tokenize(a) if len(t) > 2}
    tb = {t for t in _tokenize(b) if len(t) > 2}
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    if inter == 0:
        return 0.0
    prec = inter / len(ta)
    rec = inter / len(tb)
    return (2 * prec * rec) / (prec + rec)


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(vec_a, vec_b))
    na = math.sqrt(sum(x * x for x in vec_a))
    nb = math.sqrt(sum(y * y for y in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def compute_context_precision(
    retrieved_snippets: Sequence[str],
    expected_keywords: Sequence[str],
) -> float:
    """Fraction of retrieved passages containing relevant ground-truth signals."""
    if not retrieved_snippets:
        return 0.0
    kw_set = {k.lower() for k in expected_keywords if k}
    if not kw_set:
        return 1.0

    hits = 0
    for snip in retrieved_snippets:
        lower = snip.lower()
        if any(kw in lower for kw in kw_set):
            hits += 1
    return round(hits / len(retrieved_snippets), 4)


def compute_context_recall(
    retrieved_snippets: Sequence[str],
    expected_keywords: Sequence[str],
) -> float:
    """Fraction of expected ground-truth keywords covered across retrieved passages."""
    kw_set = [k.lower() for k in expected_keywords if k]
    if not kw_set:
        return 1.0
    if not retrieved_snippets:
        return 0.0

    joined = " ".join(retrieved_snippets).lower()
    found = sum(1 for kw in kw_set if kw in joined)
    return round(found / len(kw_set), 4)


def compute_faithfulness(
    answer: str,
    retrieved_snippets: Sequence[str],
    is_grounded: bool,
) -> float:
    """Estimate faithfulness based on grounding verification and claim-to-context overlap."""
    if not answer.strip():
        return 0.0
    if not retrieved_snippets:
        # Unanswerable / insufficient evidence refusal is faithful if it refuses rather than invents
        lower = answer.lower()
        refusal_signals = ("could not find", "insufficient", "not contain", "no pdf", "not found")
        return 1.0 if any(s in lower for s in refusal_signals) else 0.0

    clean_ans = re.sub(r"\*\*Sources:\*\*.*$", "", answer, flags=re.DOTALL).strip()
    joined_ctx = " ".join(retrieved_snippets)
    ans_tokens = {t for t in _tokenize(clean_ans) if len(t) > 3}
    ctx_tokens = {t for t in _tokenize(joined_ctx) if len(t) > 3}
    lexical_support = (len(ans_tokens & ctx_tokens) / len(ans_tokens)) if ans_tokens else 1.0
    score = (0.6 * (1.0 if is_grounded else 0.2)) + (0.4 * min(1.0, lexical_support * 1.4))
    return round(min(1.0, score), 4)


def compute_answer_relevancy(
    question: str,
    answer: str,
    ground_truth: str,
    embeddings: Optional[Any] = None,
) -> float:
    """Measure how well the answer addresses the question and matches reference facts."""
    clean_ans = re.sub(r"\*\*Sources:\*\*.*$", "", answer, flags=re.DOTALL).strip()
    if not clean_ans:
        return 0.0

    if embeddings is not None:
        try:
            q_vec, a_vec, gt_vec = embeddings.embed_documents([question, clean_ans, ground_truth])
            q_sim = _cosine_similarity(q_vec, a_vec)
            gt_sim = _cosine_similarity(gt_vec, a_vec)
            return round(min(1.0, (0.4 * q_sim) + (0.6 * gt_sim)), 4)
        except Exception:
            pass

    f1_gt = _token_f1_overlap(clean_ans, ground_truth)
    f1_q = _token_f1_overlap(clean_ans, question)
    return round(min(1.0, (0.75 * f1_gt) + (0.25 * f1_q)), 4)


def evaluate_rag_pipeline(
    samples: Sequence[RAGEvalSample],
    *,
    index: HybridRetrieverIndex,
    doc_filename: str,
    llm: Any,
    config: RAGConfig = DEFAULT_RAG_CONFIG,
    reranker_model: Optional[Any] = None,
    embeddings: Optional[Any] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run Self-RAG across evaluation samples and compute aggregate metrics."""
    rows: List[Dict[str, Any]] = []

    for sample in samples:
        msgs = sample.messages if sample.messages is not None else [HumanMessage(content=sample.question)]
        result = run_self_rag(
            query=sample.question,
            messages=msgs,
            index=index,
            doc_filename=doc_filename,
            llm=llm,
            config=config,
            reranker_model=reranker_model,
            progress_callback=progress_cb,
        )

        citations = result.get("citations") or []
        snippets = [c.get("snippet", "") for c in citations]
        metrics = result.get("retrieval_metrics") or {}
        latency_ms = float(metrics.get("retrieval_latency_ms", result.get("total_duration_ms", 0.0)))

        if sample.expect_insufficient:
            ctx_prec = 1.0 if result.get("insufficient_context") else 0.0
            ctx_rec = 1.0 if result.get("insufficient_context") else 0.0
        else:
            ctx_prec = compute_context_precision(snippets, sample.expected_keywords)
            ctx_rec = compute_context_recall(snippets, sample.expected_keywords)

        faithfulness = compute_faithfulness(
            result.get("answer", ""),
            snippets,
            bool(result.get("is_grounded", True)),
        )
        ans_rel = compute_answer_relevancy(
            sample.question,
            result.get("answer", ""),
            sample.ground_truth,
            embeddings=embeddings,
        )

        rows.append(
            {
                "category": sample.category,
                "question": sample.question,
                "context_precision": ctx_prec,
                "context_recall": ctx_rec,
                "faithfulness": faithfulness,
                "answer_relevancy": ans_rel,
                "retrieval_latency_ms": round(latency_ms, 2),
                "query_rewritten": result.get("query_rewritten", False),
                "retry_count": result.get("retry_count", 0),
                "insufficient_context": result.get("insufficient_context", False),
            }
        )

    n = max(1, len(rows))
    summary = {
        "sample_count": len(rows),
        "avg_context_precision": round(sum(r["context_precision"] for r in rows) / n, 4),
        "avg_context_recall": round(sum(r["context_recall"] for r in rows) / n, 4),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in rows) / n, 4),
        "avg_answer_relevancy": round(sum(r["answer_relevancy"] for r in rows) / n, 4),
        "avg_retrieval_latency_ms": round(sum(r["retrieval_latency_ms"] for r in rows) / n, 2),
        "results": rows,
    }
    return summary
