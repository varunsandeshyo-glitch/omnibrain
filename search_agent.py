"""
Search agent node + Self-RAG self-correction loop.

Week 3 deliverable from the brief: "Self-Correction Loop: Implement
'Self-RAG.' If an agent retrieves irrelevant data, it must recognize the
failure, rewrite its own search query, and try again before responding to
the user." (app/config.py: MAX_SELF_RAG_RETRIES, RELEVANCE_THRESHOLD.)

The relevance grade is the top cosine-similarity score returned by the
vector store. If it's below RELEVANCE_THRESHOLD, `_rewrite_query` produces
a broadened query (stopword-stripped content terms plus, when available,
salient terms pulled from the best-so-far hit) and the search is retried,
up to MAX_SELF_RAG_RETRIES times. Every attempt is appended to
`self_rag_log` for the UI's "agent thought process" panel.
"""
from __future__ import annotations

import re

from app.config import MAX_SELF_RAG_RETRIES, RELEVANCE_THRESHOLD, TOP_K
from app.ingestion.pipeline import IngestionPipeline

_STOPWORDS = {
    "what", "how", "did", "the", "is", "are", "was", "were", "a", "an", "of", "in",
    "on", "for", "to", "and", "or", "does", "do", "tell", "me", "about", "please",
    "can", "you", "explain", "with", "that", "this", "it", "its", "why",
}

_pipeline_singleton: IngestionPipeline | None = None


def get_pipeline() -> IngestionPipeline:
    global _pipeline_singleton
    if _pipeline_singleton is None:
        _pipeline_singleton = IngestionPipeline()
    return _pipeline_singleton


def _content_words(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9%$.]+", text.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 2]


def _rewrite_query(original_query: str, prior_hits: list) -> str:
    base_terms = _content_words(original_query)
    # Only harvest extra terms from the best-so-far hit if it actually
    # scored above zero. A zero (or empty) score means "no real signal" —
    # e.g. a fully out-of-vocabulary query — and pulling keywords from an
    # arbitrary/tied hit in that case would manufacture a fake match
    # instead of correctly recognizing the query as out of scope.
    if prior_hits and prior_hits[0].score > 0:
        extra = _content_words(prior_hits[0].payload.get("text", ""))[:8]
        base_terms = list(dict.fromkeys(base_terms + extra))  # dedupe, keep order
    return " ".join(base_terms) if base_terms else original_query


def search_node(state: dict) -> dict:
    pipeline = get_pipeline()
    query = state["query"]
    working_query = query
    log: list[str] = []

    if pipeline.is_empty():
        log.append("Vector store is empty (no documents ingested yet).")
        return {
            "retrieved_chunks": [], "best_similarity": 0.0,
            "self_rag_attempts": 0, "self_rag_log": log,
            "working_query": working_query, "corpus_is_empty": True,
        }

    attempts = 0
    hits: list = []
    best_score = 0.0
    while True:
        attempts += 1
        vec = pipeline.text_embedder.embed_one(working_query)
        hits = pipeline.text_store.search(vec, top_k=TOP_K)
        best_score = hits[0].score if hits else 0.0
        log.append(f"Attempt {attempts}: query='{working_query}' -> best_similarity={best_score:.3f}")

        if best_score >= RELEVANCE_THRESHOLD:
            log.append("Relevance grade PASSED threshold — accepting retrieval.")
            break
        if attempts > MAX_SELF_RAG_RETRIES:
            log.append("Relevance grade still below threshold after max retries — "
                        "proceeding with best-effort results (or none).")
            break
        new_query = _rewrite_query(query, hits)
        if new_query == working_query:
            log.append("Query rewrite produced no change — stopping retries early.")
            break
        log.append(f"Relevance grade FAILED (< {RELEVANCE_THRESHOLD}) — "
                    f"Self-RAG rewriting query to '{new_query}' and retrying.")
        working_query = new_query

    retrieved = [{"score": h.score, **h.payload} for h in hits]
    return {
        "retrieved_chunks": retrieved, "best_similarity": best_score,
        "self_rag_attempts": attempts, "self_rag_log": log, "working_query": working_query,
        "corpus_is_empty": False,
    }
