# Feature 2: Advanced RAG + Self-RAG Architecture

## Overview

The `DOCUMENT_RAG` execution path (and `search_uploaded_document` tool used in `MULTI_STEP_TASK`) now runs an Advanced Agentic **Self-RAG** pipeline built with LangGraph (`rag_pipeline.py`), reusing the existing disk-persisted FAISS vector store (`vector_stores/<thread_id>/`), `HuggingFaceEmbeddings`, and `ChatGroq`.

## Self-RAG LangGraph Workflow

```
START
  └─▶ query_analysis_node (determines retrieval need & whether rewrite is needed)
        ├─ [no retrieval needed] ──────────────────────────────────────────▶ final_response_node ─▶ END
        ├─ [needs rewrite] ──▶ query_rewrite_node ──┐
        └─ [clear query] ───────────────────────────▼
                                             retrieval_node (FAISS + BM25 + RRF + CrossEncoder Rerank)
                                                    │
                                                    ▼
                                          relevance_grader_node (filters irrelevant chunks)
                                            ├─ [relevant] ────────────▶ answer_generation_node
                                            ├─ [retry <= max_retries] ─▶ query_rewrite_node
                                            └─ [retries exhausted] ───▶ final_response_node (insufficient context)
                                                                              ▲
                                    answer_generation_node ──▶ hallucination_eval_node
                                      ▲                              │ [grounded or max hallucination retries]
                                      └──── [unsupported claims] ────┘
```

## Components

1. **Query Analysis & Rewriting (`analyze_query_need`, `query_rewrite_node`)**:
   - Clear, self-contained queries skip rewriting to avoid unnecessary LLM calls.
   - Short queries, follow-ups with pronouns (`it`, `she`, `that`), and failed retrieval retries trigger structured rewriting (`RewrittenQueryOutput`) using recent conversation history while avoiding repeated rewrites.
2. **Hybrid Search (`HybridRetrieverIndex`, `hybrid_search`, `reciprocal_rank_fusion`)**:
   - Reuses existing FAISS chunks (`vector_store.docstore._dict`) to build an in-memory `BM25Okapi` index with zero duplicate embedding generation.
   - Fuses FAISS similarity search (`vector_k=8`) and BM25 keyword search (`bm25_k=8`) via Reciprocal Rank Fusion (`rrf_k=60`), deduplicating chunks and preserving `filename`, `page`, `chunk_id`, and ranking metadata.
3. **Document Reranking (`rerank_documents`)**:
   - Uses `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` lazily loaded with offline fallback, plus a deterministic lexical+RRF fallback if unavailable.
   - Configurable `rerank_top_k` (default `4`), handles empty results gracefully.
4. **Relevance Grading & Loop Control (`relevance_grader_node`)**:
   - Structured LLM grading (`RelevanceGradeOutput`) strips irrelevant passages and retries query rewriting up to `max_retries` (default `2`).
5. **Hallucination Prevention & Verified Citations (`hallucination_eval_node`, `build_citations`)**:
   - Cross-checks numeric values and cited page numbers deterministically (`_verify_numeric_grounding`) plus structured LLM grounding (`HallucinationCheckOutput`).
   - Regenerates unsupported answers up to `max_hallucination_retries` (default `1`), or falls back to an explicit insufficient-evidence response.
   - Citations (`[S1]`, `[S2]`, ...) only reference real retrieved `(filename, page, chunk_id)` metadata.
6. **Evaluation Harness (`rag_evaluator.py`)**:
   - Measures **Context Precision**, **Context Recall**, **Faithfulness**, **Answer Relevancy**, and **Retrieval Latency (ms)**.

## Manual Testing Guide

Start the app:
```powershell
.\venv\Scripts\streamlit.exe run chatbot_frontend.py
```

Upload a multi-page PDF in the sidebar, then test:
1. **Direct Factual / Numerical Question:** `"What is the approved budget in the uploaded PDF?"` → skips unnecessary rewrite, shows `🔎 Hybrid Search Completed → 📄 Documents Retrieved → 📊 Reranking Completed → ✅ Relevance Check → 📚 Citation Sources`, and lists verified filename & page citations.
2. **Conversational Follow-up:** Follow up with `"Who leads it?"` → displays `✏️ Query Rewritten` with the clarified search query.
3. **Unanswerable / Out-of-Scope Document Question:** `"From the uploaded PDF, what is the CEO salary of Tesla?"` → retries up to limit and honestly reports insufficient supporting evidence without fabricating citations.
