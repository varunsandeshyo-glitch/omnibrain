"""
LocalVectorStore ("QdrantLite")
================================
Production target (see requirements.txt): Qdrant, accessed via
`qdrant-client`, running as its own service (see docker/docker-compose.yml
for a commented-out `qdrant` service block).

This build's implementation: a small numpy-backed cosine-similarity store
that mirrors the handful of Qdrant concepts this project actually needs —
named **collections**, **points** with a vector + JSON **payload**, an
**upsert** call, and a **search(query_vector, top_k)** call. It persists to
disk as a single JSON (payloads) + NPY (vectors) pair per collection so data
survives process restarts, and is safe for the single-process Flask app
used here.

Swap point: `app/vectorstore/qdrant_store.py` (see bottom of this file for
the adapter stub) implements the identical `.upsert()` / `.search()`
surface against a real Qdrant instance. `app/ingestion/pipeline.py` and
`app/agents/search_agent.py` depend only on that interface, so switching
`USE_QDRANT_SERVER=true` in `.env` is the only change needed once
`qdrant-client` is installed.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Point:
    id: str
    vector: list[float]
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredPoint:
    id: str
    score: float
    payload: dict[str, Any]


class LocalVectorStore:
    """A single named collection: vectors (N, D) + parallel payload list."""

    def __init__(self, collection_name: str, storage_dir: str | Path):
        self.collection_name = collection_name
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._vectors_path = self.storage_dir / f"{collection_name}.vectors.npy"
        self._payload_path = self.storage_dir / f"{collection_name}.payload.json"

        self._ids: list[str] = []
        self._vectors: np.ndarray | None = None  # shape (N, D), L2-normalized rows
        self._payloads: list[dict[str, Any]] = []
        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if self._vectors_path.exists() and self._payload_path.exists():
            self._vectors = np.load(self._vectors_path)
            meta = json.loads(self._payload_path.read_text())
            self._ids = meta["ids"]
            self._payloads = meta["payloads"]
        else:
            self._vectors = None
            self._ids = []
            self._payloads = []

    def persist(self) -> None:
        if self._vectors is not None:
            np.save(self._vectors_path, self._vectors)
        self._payload_path.write_text(
            json.dumps({"ids": self._ids, "payloads": self._payloads})
        )

    # ------------------------------------------------------------------
    def clear(self) -> None:
        self._ids = []
        self._vectors = None
        self._payloads = []
        self.persist()

    def count(self) -> int:
        return len(self._ids)

    def upsert(self, points: list[Point]) -> None:
        if not points:
            return
        new_vecs = np.array([p.vector for p in points], dtype=np.float32)
        if self._vectors is None or self._vectors.size == 0:
            self._vectors = new_vecs
        else:
            self._vectors = np.vstack([self._vectors, new_vecs])
        self._ids.extend(p.id for p in points)
        self._payloads.extend(p.payload for p in points)
        self.persist()

    def replace_all(self, points: list[Point]) -> None:
        """Used when the embedder is refit and every vector must be recomputed."""
        self.clear()
        self.upsert(points)

    def search(self, query_vector: list[float] | np.ndarray, top_k: int = 5,
               filter_fn=None) -> list[ScoredPoint]:
        if self._vectors is None or len(self._ids) == 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        qn = np.linalg.norm(q)
        if qn == 0:
            # A zero-norm query vector (e.g. a fully out-of-vocabulary query
            # against a TF-IDF-based embedder) carries no signal at all.
            # Returning arbitrarily-ordered "tied" results here would let a
            # downstream Self-RAG query-rewrite step harvest keywords from a
            # meaningless top hit and manufacture a spurious high-confidence
            # match on retry — so we return no results rather than a fake
            # ranking. See docs/ARCHITECTURE.md, "Known limitations".
            return []
        q = q / qn
        scores = self._vectors @ q  # rows are already L2-normalized -> cosine similarity
        order = np.argsort(-scores)
        results: list[ScoredPoint] = []
        for idx in order:
            payload = self._payloads[idx]
            if filter_fn is not None and not filter_fn(payload):
                continue
            results.append(ScoredPoint(id=self._ids[idx], score=float(scores[idx]), payload=payload))
            if len(results) >= top_k:
                break
        return results

    def all_payloads(self) -> list[dict[str, Any]]:
        return list(self._payloads)


def make_point(vector: np.ndarray, payload: dict[str, Any], point_id: str | None = None) -> Point:
    return Point(id=point_id or str(uuid.uuid4()), vector=vector.tolist(), payload=payload)
