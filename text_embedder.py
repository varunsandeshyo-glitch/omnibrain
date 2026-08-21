"""
TextEmbedder
============
Production target (see requirements.txt): `sentence-transformers`
(all-MiniLM-L6-v2) for dense semantic embeddings.

This build's implementation: a TF-IDF + Truncated-SVD ("Latent Semantic
Analysis") pipeline built entirely on scikit-learn. It is refit over the
full ingested corpus on every ingestion call, which is cheap at the scale
this project operates at (tens to low-thousands of chunks) and gives
genuine, non-trivial semantic similarity behaviour (synonymy captured via
the SVD's latent dimensions, not just literal keyword overlap) without
requiring a downloaded transformer checkpoint or GPU.

Swap point: replace `TextEmbedder` with a thin wrapper around
`sentence_transformers.SentenceTransformer(...).encode(...)` — the rest of
the codebase only depends on `.fit_corpus()`, `.embed()` and `.dim`, so no
other file needs to change.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class TextEmbedder:
    def __init__(self, max_features: int = 4096, n_components: int = 128):
        self.max_features = max_features
        self.requested_components = n_components
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.dim: int = 0
        self.fitted: bool = False

    # ------------------------------------------------------------------
    def fit_corpus(self, texts: Sequence[str]) -> None:
        """(Re)fit the embedder over the full corpus of chunk texts."""
        texts = [t if t and t.strip() else "empty" for t in texts]
        n_samples = len(texts)
        if n_samples == 0:
            self.fitted = False
            return

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        tfidf = self.vectorizer.fit_transform(texts)

        n_features = tfidf.shape[1]
        # TruncatedSVD requires n_components < min(n_samples, n_features)
        safe_components = max(1, min(self.requested_components, n_features - 1, n_samples - 1))
        if safe_components < 1 or n_features <= 1:
            # Degenerate tiny corpus: skip SVD, use raw (dense, truncated) TF-IDF
            self.svd = None
            self.dim = min(n_features, self.max_features) or 1
            self.fitted = True
            return

        self.svd = TruncatedSVD(n_components=safe_components, random_state=42)
        self.svd.fit(tfidf)
        self.dim = safe_components
        self.fitted = True

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed one or more texts. Returns shape (n, dim)."""
        if not self.fitted or self.vectorizer is None:
            raise RuntimeError("TextEmbedder.fit_corpus() must be called before embed().")
        texts = [t if t and t.strip() else "empty" for t in texts]
        tfidf = self.vectorizer.transform(texts)
        if self.svd is not None:
            vecs = self.svd.transform(tfidf)
        else:
            vecs = tfidf.toarray()[:, : self.dim]
            if vecs.shape[1] < self.dim:
                pad = np.zeros((vecs.shape[0], self.dim - vecs.shape[1]))
                vecs = np.hstack([vecs, pad])
        vecs = normalize(vecs, norm="l2", axis=1)
        return vecs.astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "vectorizer": self.vectorizer,
                    "svd": self.svd,
                    "dim": self.dim,
                    "fitted": self.fitted,
                    "max_features": self.max_features,
                    "requested_components": self.requested_components,
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> "TextEmbedder":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(max_features=state["max_features"], n_components=state["requested_components"])
        obj.vectorizer = state["vectorizer"]
        obj.svd = state["svd"]
        obj.dim = state["dim"]
        obj.fitted = state["fitted"]
        return obj
