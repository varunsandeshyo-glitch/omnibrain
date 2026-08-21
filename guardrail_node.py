"""Input guardrail node — the first node in the graph. See app/guardrails/guard.py."""
from __future__ import annotations

from app.guardrails.guard import Guardrails

_guardrails = Guardrails()


def guardrail_input_node(state: dict) -> dict:
    verdict = _guardrails.check_input(state["query"])
    if not verdict.allowed:
        return {
            "guardrail_blocked": True,
            "guardrail_message": verdict.refusal_message,
            "answer": (verdict.refusal_message or "").strip(),
            "thought_process": [f"Input guardrail BLOCKED query: {verdict.reason}"],
        }
    return {"guardrail_blocked": False}


def guardrail_decision(state: dict) -> str:
    return "blocked" if state.get("guardrail_blocked") else "allowed"
