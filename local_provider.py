"""
LocalHeuristicProvider
=======================
The default LLMProvider — no network, no API key, deterministic and fully
unit-testable. It implements the two reasoning primitives the rest of the
app needs (`classify` for supervisor routing / Self-RAG grading style
decisions, `generate` for extractive answer synthesis) using TF-IDF
similarity, the same lightweight machinery as `TextEmbedder`.

This is intentionally NOT a toy stub: `classify()` genuinely compares the
input against each label's description via cosine similarity, and
`generate()` performs real extractive summarization (selecting and
stitching the most relevant sentences from the provided context) rather
than returning canned text. It is honest about its own limits: it cannot
paraphrase, and `docs/ARCHITECTURE.md` says so.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.llm.base import LLMProvider

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    return sentences


class LocalHeuristicProvider(LLMProvider):
    name = "local-heuristic"

    def classify(self, text: str, labels: list[str]) -> str:
        if not labels:
            raise ValueError("labels must be non-empty")
        if len(labels) == 1:
            return labels[0]
        try:
            vec = TfidfVectorizer(stop_words="english").fit(labels + [text])
            mat = vec.transform(labels + [text])
            query_vec = mat[-1]
            label_vecs = mat[:-1]
            sims = (label_vecs @ query_vec.T).toarray().flatten()
            if sims.max() <= 0:
                return labels[0]
            return labels[int(np.argmax(sims))]
        except ValueError:
            # empty vocabulary (e.g. all stopwords) — safe fallback
            return labels[0]

    def generate(self, prompt: str, max_tokens: int = 300) -> str:
        """Extractive generation: `prompt` is expected to already contain a
        "Question: ...\\n\\nContext:\\n..." structure (see synthesis_agent.py),
        where the context is a set of "\\n\\n"-separated evidence *blocks*
        (one per retrieved chunk / SQL result / vision reading).

        Two-stage extraction:
          1. Block-level: rank the evidence blocks themselves by similarity
             to the question (this is what stops an unrelated-but-verbose
             block from drowning out the one block that actually answers
             the question).
          2. Sentence-level: within the top block(s), pick the most relevant
             sentences, budget-limited by `max_tokens` words.
        """
        q_match = re.search(r"Question:\s*(.+?)\n", prompt)
        ctx_match = re.search(r"Context:\s*(.+)", prompt, re.DOTALL)
        question = q_match.group(1).strip() if q_match else prompt[:200]
        context = ctx_match.group(1).strip() if ctx_match else prompt

        blocks = [b.strip() for b in context.split("\n\n") if b.strip()]
        if not blocks:
            return "I could not find relevant information in the retrieved context."

        if len(blocks) > 1:
            try:
                vec = TfidfVectorizer(stop_words="english").fit(blocks + [question])
                mat = vec.transform(blocks + [question])
                block_sims = (mat[:-1] @ mat[-1].T).toarray().flatten()
            except ValueError:
                block_sims = np.zeros(len(blocks))
            block_order = np.argsort(-block_sims)
        else:
            block_order = np.array([0])

        word_budget = max_tokens
        chosen: list[str] = []
        for bi in block_order:
            block = blocks[bi]
            sentences = split_sentences(block)
            if not sentences:
                continue
            if len(sentences) == 1:
                picked = sentences
            else:
                try:
                    svec = TfidfVectorizer(stop_words="english").fit(sentences + [question])
                    smat = svec.transform(sentences + [question])
                    sims = (smat[:-1] @ smat[-1].T).toarray().flatten()
                except ValueError:
                    sims = np.zeros(len(sentences))
                s_order = np.argsort(-sims)
                picked = [sentences[i] for i in s_order[:2] if sims[i] > 0] or sentences[:1]

            for s in picked:
                n_words = len(s.split())
                if n_words > word_budget and chosen:
                    continue
                chosen.append(s)
                word_budget -= n_words
            if len(chosen) >= 4 or word_budget <= 0:
                break

        if not chosen:
            chosen = split_sentences(blocks[0])[:2] or [blocks[0][:400]]
        return " ".join(chosen)
