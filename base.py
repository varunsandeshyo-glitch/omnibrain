"""LLMProvider interface — the one seam every "reasoning" step in OmniBrain
(query routing, Self-RAG relevance grading, answer synthesis, image
description) goes through, so the whole app can be upgraded from the local
deterministic provider to a real hosted LLM by swapping one object."""
from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 300) -> str:
        """Free-text generation given a prompt."""

    @abstractmethod
    def classify(self, text: str, labels: list[str]) -> str:
        """Return the best-matching label from `labels` for `text`."""

    def describe_image_context(self, ocr_text: str, numbers: list[str]) -> str:
        """Turn raw OCR/vision output into a short natural-language description.
        Default implementation is provider-agnostic; OpenAI provider overrides
        this to call a true vision model instead."""
        if not numbers:
            return "The image contains no clearly extractable numeric data."
        return f"The image appears to show the following values: {', '.join(numbers[:10])}."
