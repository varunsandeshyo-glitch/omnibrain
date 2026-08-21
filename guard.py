"""
Guardrails
==========
Production target (see requirements.txt): NVIDIA NeMo Guardrails, driving
both an input rail (toxicity / jailbreak / prompt-injection filtering) and
an output rail (hallucination / groundedness checking against retrieved
context), configured declaratively via Colang flows.

This build's implementation: the same two rails, implemented directly —
input rail = keyword blocklist match (`rules.yaml`); output rail = a
corpus-scope check using cosine similarity between the query embedding and
the best-matching retrieved chunk (below `GUARDRAIL_SCOPE_FLOOR` in
app/config.py ⇒ refuse rather than let the LLM hallucinate an ungrounded
answer). Both are real, testable checks — not stubs — and both consume the
identical `rules.yaml` file a NeMo Guardrails config would use, so the
swap is a runtime-only change.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.config import GUARDRAIL_SCOPE_FLOOR

_RULES_PATH = Path(__file__).parent / "rules.yaml"


@dataclass
class GuardrailVerdict:
    allowed: bool
    reason: str | None = None
    refusal_message: str | None = None


class Guardrails:
    def __init__(self, rules_path: Path = _RULES_PATH):
        with open(rules_path) as f:
            self.rules = yaml.safe_load(f)

    # ------------------------------------------------------------------
    def check_input(self, query: str) -> GuardrailVerdict:
        q = query.lower()
        for kw in self.rules.get("blocked_keywords", []):
            if kw.lower() in q:
                return GuardrailVerdict(
                    allowed=False, reason=f"blocked_keyword:{kw}",
                    refusal_message=self.rules.get("unsafe_refusal_message", "I can't help with that."),
                )
        for kw in self.rules.get("toxicity_keywords", []):
            if kw.lower() in q:
                return GuardrailVerdict(
                    allowed=False, reason=f"toxicity_keyword:{kw}",
                    refusal_message=self.rules.get("unsafe_refusal_message", "I can't help with that."),
                )
        return GuardrailVerdict(allowed=True)

    def check_output_scope(self, best_similarity: float, corpus_is_empty: bool) -> GuardrailVerdict:
        policy = self.rules.get("scope_policy", {})
        if not policy.get("enforce_document_scope", True):
            return GuardrailVerdict(allowed=True)
        if corpus_is_empty:
            # Nothing ingested yet — let the app answer with an explicit
            # "no documents ingested" message rather than a scope refusal.
            return GuardrailVerdict(allowed=True)
        if best_similarity < GUARDRAIL_SCOPE_FLOOR:
            return GuardrailVerdict(
                allowed=False, reason="out_of_scope",
                refusal_message=policy.get("refusal_message", "That's outside the scope of the ingested documents."),
            )
        return GuardrailVerdict(allowed=True)
