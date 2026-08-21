"""SQL agent graph node — wraps app.sql.sql_agent.SQLAgent for use inside
the StateGraph, with a self-healing fallback: if the supervisor routed here
but the (cheap, structural) SQL intent parse turns out empty after all,
route onward to the vector search agent instead of dead-ending."""
from __future__ import annotations

from app.sql.sql_agent import SQLAgent

_sql_agent = SQLAgent()


def sql_node(state: dict) -> dict:
    query = state["query"]
    try:
        result = _sql_agent.execute(query)
    except ValueError as e:
        return {"sql_result": None,
                "route_notes": state.get("route_notes", []) + [f"SQL agent rejected query: {e}"]}

    if result is None:
        return {"sql_result": None,
                "route_notes": state.get("route_notes", []) + [
                    "SQL agent found no structural intent match at execution time; "
                    "falling back to document search."]}

    return {
        "sql_result": {
            "sql": result.sql, "params": list(result.params),
            "rows": result.rows, "summary": result.natural_language_summary,
            "ticker": result.intent.ticker,
        },
        "route_notes": state.get("route_notes", []) + [
            f"SQL agent executed: {result.sql} params={result.params}"],
    }


def sql_fallback_decision(state: dict) -> str:
    return "ok" if state.get("sql_result") else "fallback_to_search"
