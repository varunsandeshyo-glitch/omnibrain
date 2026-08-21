"""
Assembles the full OmniBrain LangGraph-style agent graph:

    entry
      -> guardrail_input
           -(blocked)-> END
           -(allowed)-> supervisor
                supervisor -(sql)->    sql_agent    -(ok)->        synthesis -> END
                                                     -(fallback)-> search    -> synthesis -> END
                supervisor -(vision)-> vision_agent  -------------------------> synthesis -> END
                supervisor -(search)-> search        -(need_vision)-> vision_agent -> synthesis -> END
                                                      -(no_vision_needed)---------> synthesis -> END

Every node is wrapped with the local Tracer so each invocation logs a span
(node name, latency, approx token count) — see app/observability/tracer.py.
"""
from __future__ import annotations

from app.agents.graph import END, StateGraph
from app.agents.guardrail_node import guardrail_decision, guardrail_input_node
from app.agents.search_agent import search_node
from app.agents.sql_agent_node import sql_fallback_decision, sql_node
from app.agents.supervisor import route_decision, supervisor_node
from app.agents.synthesis_agent import synthesis_node
from app.agents.vision_agent_node import vision_node
from app.observability.tracer import approx_token_count, get_tracer

VISION_KEYWORDS = ("chart", "graph", "figure", "image", "bar chart", "plot", "visual")


def _traced(name: str, fn):
    tracer = get_tracer()

    def wrapped(state: dict) -> dict:
        trace_id = state.get("__trace_id__") or tracer.new_trace_id()
        with tracer.span(trace_id, name, tokens_in=approx_token_count(state.get("query", ""))) as span:
            result = fn(state)
            out_text = (result or {}).get("answer", "")
            span.tokens_out = approx_token_count(out_text)
            span.metadata["route"] = state.get("route", "")
        result = dict(result or {})
        result["__trace_id__"] = trace_id
        return result

    return wrapped


def _post_search_decision(state: dict) -> str:
    query = state["query"].lower()
    top_page_has_image = False
    retrieved = state.get("retrieved_chunks") or []
    if retrieved:
        from app.agents.search_agent import get_pipeline
        pipeline = get_pipeline()
        top = retrieved[0]
        top_page_has_image = any(
            p["doc_id"] == top["doc_id"] and p["page_number"] == top["page_number"]
            for p in pipeline.image_store.all_payloads()
        )
    wants_vision = any(kw in query for kw in VISION_KEYWORDS)
    if wants_vision and top_page_has_image:
        return "need_vision"
    return "no_vision_needed"


def build_graph():
    g = StateGraph()
    g.add_node("guardrail_input", _traced("guardrail_input", guardrail_input_node))
    g.add_node("supervisor", _traced("supervisor", supervisor_node))
    g.add_node("sql_agent", _traced("sql_agent", sql_node))
    g.add_node("search_agent", _traced("search_agent", search_node))
    g.add_node("vision_agent", _traced("vision_agent", vision_node))
    g.add_node("synthesis", _traced("synthesis", synthesis_node))

    g.set_entry_point("guardrail_input")
    g.add_conditional_edges("guardrail_input", guardrail_decision,
                             {"blocked": END, "allowed": "supervisor"})
    g.add_conditional_edges("supervisor", route_decision,
                             {"sql": "sql_agent", "vision": "vision_agent", "search": "search_agent"})
    g.add_conditional_edges("sql_agent", sql_fallback_decision,
                             {"ok": "synthesis", "fallback_to_search": "search_agent"})
    g.add_conditional_edges("search_agent", _post_search_decision,
                             {"need_vision": "vision_agent", "no_vision_needed": "synthesis"})
    g.add_edge("vision_agent", "synthesis")
    g.add_edge("synthesis", END)

    return g.compile()


_compiled_singleton = None


def get_compiled_graph():
    global _compiled_singleton
    if _compiled_singleton is None:
        _compiled_singleton = build_graph()
    return _compiled_singleton
