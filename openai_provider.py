"""
OpenAIProvider — optional real-LLM upgrade path.

Only instantiated (see app/llm/__init__.get_provider()) when
`OPENAI_API_KEY` is set. Uses plain `requests` (already a dependency)
against the OpenAI HTTPS API rather than the `openai` SDK package, since
this sandbox build has no package-index access to install it — the HTTP
contract is stable and documented, so this is a drop-in real
implementation, not a stub. If the environment running this code *does*
have `openai` installed, feel free to swap the `requests.post` calls below
for `openai.OpenAI().chat.completions.create(...)`.
"""
from __future__ import annotations

import base64
from pathlib import Path

import requests

from app.config import OPENAI_API_KEY, OPENAI_MODEL
from app.llm.base import LLMProvider

CHAT_URL = "https://api.openai.com/v1/chat/completions"


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, api_key: str = OPENAI_API_KEY, model: str = OPENAI_MODEL):
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.api_key = api_key
        self.model = model

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def generate(self, prompt: str, max_tokens: int = 300) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        resp = requests.post(CHAT_URL, headers=self._headers(), json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def classify(self, text: str, labels: list[str]) -> str:
        prompt = (f"Classify the text into exactly one of these labels: {labels}.\n"
                  f"Respond with ONLY the label.\n\nText: {text}")
        out = self.generate(prompt, max_tokens=10).strip().strip('"').strip("'")
        return out if out in labels else labels[0]

    def describe_image(self, image_path: str | Path, question: str = "") -> str:
        """Real GPT-4o vision call — the production replacement for
        VisionAgent's OCR+OpenCV pipeline. Not exercised in the offline
        test suite (requires network + API key)."""
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        payload = {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": question or "Describe the numeric data shown in this chart/table image."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }],
            "max_tokens": 300,
        }
        resp = requests.post(CHAT_URL, headers=self._headers(), json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
