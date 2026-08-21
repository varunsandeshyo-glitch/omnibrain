"""
Supervisor node — the LangGraph "Supervisor" node from the project brief:
"Define the Supervisor node that evaluates a user's query and routes it to
the appropriate sub-agent" and, for the Mid-Project Review: "Prove the
LangGraph supervisor can correctly decide between searching the vector
database vs. executing a SQL query based on the prompt."

Routing is a two-stage decision:
  1. Cheap, high-precision structural check: does SQLAgent.parse_intent()
     recognize a ticker + numeric/date intent in the query? If yes, and the
     query doesn't also explicitly ask about a chart/image, route to SQL.
  2. Otherwise, fall back to the LLMProvider's classify() over descriptive
     label exemplars to choose between "document_search" and "vision_chart".

Both stages are logged into state["route_notes"] so the routing decision
is auditable (this is exactly what the brief's "Reasoning Audit" mid-review
checkpoint inspects).
"""
from __future__ import annotations

from app.llm import get_provider
from app.sql.sql_agent import SQLAgent

_sql_agent = SQLAgent()

VISION_KEYWORDS = ("chart", "graph", "figure", "image", "bar chart", "plot", "visual")

LABEL_DESCRIPTIONS = {
    "document_search": (
        "document_search: a question about narrative text, summaries, risk factors, "
        "explanations, strategy, outlook, or qualitative content written in the report"
    ),
    "vision_chart": (
        "vision_chart: a question specifically about a chart, graph, figure, bar chart, "
        "plot, or an image embedded in the document"
    ),
}


def supervisor_node(state: dict) -> dict:
    query = state["query"]
    notes: list[str] = []

    sql_intent = _sql_agent.parse_intent(query)
    wants_vision_explicitly = any(kw in query.lower() for kw in VISION_KEYWORDS)

    if sql_intent is not None and not wants_vision_explicitly:
        notes.append(
            f"SQLAgent structurally matched ticker='{sql_intent.ticker}' "
            f"metric='{sql_intent.metric_label}' -> routing to SQL agent."
        )
        return {"route": "sql", "route_notes": state.get("route_notes", []) + notes}

    if wants_vision_explicitly:
        notes.append("Query contains chart/figure/image keywords -> routing to vector "
                      "search first, then Vision Agent on the top page's images.")
        return {"route": "vision", "route_notes": state.get("route_notes", []) + notes}

    provider = get_provider()
    label = provider.classify(query, list(LABEL_DESCRIPTIONS.values()))
    chosen = "vision_chart" if label == LABEL_DESCRIPTIONS["vision_chart"] else "document_search"
    notes.append(f"No SQL/vision keyword match; LLMProvider({provider.name}) classified "
                 f"query as '{chosen}'.")
    route = "vision" if chosen == "vision_chart" else "search"
    return {"route": route, "route_notes": state.get("route_notes", []) + notes}


def route_decision(state: dict) -> str:
    return state["route"]
