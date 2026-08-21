"""
Synthesis node — combines whatever evidence the graph gathered (text
chunks, SQL result, vision reading) into a single cited answer, and applies
the output guardrail (corpus-scope check) before returning.

This is also where citations are constructed: each text chunk yields a
{page_number, source_path, snippet, kind} entry, so the UI can render
"click an AI claim and instantly view the exact PDF page ... it
referenced" (Week 4 deliverable in the brief).
"""
from __future__ import annotations

from app.guardrails.guard import Guardrails
from app.llm import get_provider

_guardrails = Guardrails()


def _build_context_block(state: dict) -> tuple[str, list[dict]]:
    parts: list[str] = []
    citations: list[dict] = []

    sql_result = state.get("sql_result")
    if sql_result:
        parts.append(f"[SQL WAREHOUSE RESULT] {sql_result['summary']}")
        citations.append({
            "kind": "sql", "page_number": 0, "source_path": "market_data_warehouse.stock_prices",
            "snippet": sql_result["sql"],
        })

    for chunk in state.get("retrieved_chunks", [])[:5]:
        is_table = chunk["text"].startswith("[TABLE")
        citations.append({
            "kind": "table" if is_table else "text",
            "page_number": chunk["page_number"], "source_path": chunk["source_path"],
            "snippet": chunk["text"][:220],
        })
        if is_table:
            # Tables are surfaced verbatim as a citation (see above) rather
            # than fed into prose extraction, which mangles tabular data.
            continue
        parts.append(f"[DOCUMENT p.{chunk['page_number']}] {chunk['text']}")

    vision_result = state.get("vision_result")
    if vision_result:
        parts.append(f"[CHART ANALYSIS p.{vision_result['page_number']}] {vision_result['summary']}")
        citations.append({
            "kind": "image", "page_number": vision_result["page_number"],
            "source_path": vision_result["thumbnail_path"], "snippet": vision_result["summary"],
        })

    return "\n\n".join(parts), citations


def synthesis_node(state: dict) -> dict:
    query = state["query"]
    provider = get_provider()

    context, citations = _build_context_block(state)
    has_sql = bool(state.get("sql_result"))
    # Explicit flag set by search_agent/vision_agent (whether the vector
    # store had *any* documents ingested at all) — NOT inferred from
    # whether *this* query happened to retrieve anything, which would
    # wrongly conflate "empty corpus" with "corpus has this doc, but this
    # particular query matched nothing" (the latter is a guardrail
    # scope-refusal case, not an empty-corpus case).
    corpus_empty = state.get("corpus_is_empty", False) and not has_sql

    if not has_sql:
        verdict = _guardrails.check_output_scope(
            best_similarity=state.get("best_similarity", 0.0), corpus_is_empty=corpus_empty,
        )
        if not verdict.allowed:
            return {
                "answer": verdict.refusal_message.strip(),
                "citations": [],
                "thought_process": state.get("route_notes", []) + state.get("self_rag_log", []) + [
                    f"Output guardrail BLOCKED response: {verdict.reason}"],
            }

    if corpus_empty:
        answer = ("No documents have been ingested yet, so I don't have anything to search. "
                  "Upload a PDF first (see the Upload tab), or ask a question about a known "
                  "ticker (e.g. OMNI) to query the market-data warehouse directly.")
        return {"answer": answer, "citations": [],
                "thought_process": state.get("route_notes", []) + ["No corpus and no SQL match."]}

    doc_citations = [c for c in citations if c["kind"] != "sql"]
    if has_sql and not doc_citations:
        # Pure SQL route with no document evidence at all: the SQL
        # summary already *is* the complete, precise answer — running it
        # back through extractive generate() would just re-derive the same
        # sentence (or worse, duplicate it), so use it directly.
        answer = state["sql_result"]["summary"]
    else:
        prompt = f"Question: {query}\n\nContext:\n{context}"
        answer = provider.generate(prompt, max_tokens=180)

    thought_process = (
        state.get("route_notes", []) + state.get("self_rag_log", []) +
        [f"Synthesized answer using LLMProvider({provider.name}) over "
         f"{len(citations)} evidence item(s)."]
    )

    return {"answer": answer, "citations": citations, "thought_process": thought_process}
