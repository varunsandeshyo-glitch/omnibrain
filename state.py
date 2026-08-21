"""
AgentState — the shared dict threaded through every node in the compiled
StateGraph (see app/agents/graph.py). Documented here as a TypedDict for
IDE/type-checker support even though the graph engine itself just passes
plain dicts around (matching how LangGraph state schemas work in practice).
"""
from __future__ import annotations

from typing import TypedDict


class Citation(TypedDict):
    page_number: int
    source_path: str
    snippet: str
    kind: str  # "text" | "table" | "image" | "sql"


class AgentState(TypedDict, total=False):
    query: str
    working_query: str
    doc_id: str | None

    guardrail_blocked: bool
    guardrail_message: str | None

    route: str  # "sql" | "vision" | "search"
    route_notes: list[str]

    retrieved_chunks: list[dict]
    best_similarity: float
    self_rag_attempts: int
    self_rag_log: list[str]

    sql_result: dict | None
    vision_result: dict | None

    used_vision: bool

    answer: str
    citations: list[Citation]
    thought_process: list[str]


def new_state(query: str, doc_id: str | None = None) -> AgentState:
    return AgentState(
        query=query, working_query=query, doc_id=doc_id,
        guardrail_blocked=False, guardrail_message=None,
        route="", route_notes=[],
        retrieved_chunks=[], best_similarity=0.0, self_rag_attempts=0, self_rag_log=[],
        sql_result=None, vision_result=None, used_vision=False,
        answer="", citations=[], thought_process=[],
    )
