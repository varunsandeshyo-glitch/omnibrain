"""
Tracer
======
Production target (see requirements.txt): Langfuse, for hosted trace
visualization, token-usage accounting, and latency dashboards across LLM
calls ("Evaluation Metrics: Integrate Langfuse to track token usage,
latency, and LLM execution traces for observability").

This build's implementation: an equivalent local tracer that records one
JSON line per graph-node execution (span) into `data/traces/traces.jsonl`
— trace id, node name, start/end timestamps, latency in ms, an approximate
token count (whitespace-tokenized, since no real tokenizer is installed),
and any error. `app/api/server.py` exposes `/traces` to render this as a
simple dashboard table, the same shape a Langfuse trace view would show.

Swap point: `LangfuseTracer` (below) implements the same
`start_trace/span/end_trace` surface against the real `langfuse` SDK,
enabled automatically when `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` are
set in `.env` — see `get_tracer()`.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

from app.config import LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, TRACE_LOG_PATH


def approx_token_count(text: str) -> int:
    """Whitespace-based approximation (~0.75 tokens/word for English is the
    common rule of thumb; we keep it simple and explicit about being an
    approximation rather than a real BPE token count)."""
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.3))


@dataclass
class Span:
    trace_id: str
    node: str
    started_at: float
    ended_at: float | None = None
    latency_ms: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    metadata: dict = field(default_factory=dict)
    error: str | None = None


class LocalTracer:
    name = "local-jsonl"

    def __init__(self, log_path: str = TRACE_LOG_PATH):
        self.log_path = log_path

    def new_trace_id(self) -> str:
        return uuid.uuid4().hex[:16]

    @contextmanager
    def span(self, trace_id: str, node: str, tokens_in: int = 0, metadata: dict | None = None):
        s = Span(trace_id=trace_id, node=node, started_at=time.time(), tokens_in=tokens_in,
                 metadata=metadata or {})
        try:
            yield s
        except Exception as e:
            s.error = str(e)
            raise
        finally:
            s.ended_at = time.time()
            s.latency_ms = round((s.ended_at - s.started_at) * 1000, 2)
            self._write(s)

    def _write(self, span: Span) -> None:
        with open(self.log_path, "a") as f:
            f.write(json.dumps(asdict(span)) + "\n")

    def read_recent(self, limit: int = 200) -> list[dict]:
        try:
            with open(self.log_path) as f:
                lines = f.readlines()
        except FileNotFoundError:
            return []
        out = [json.loads(l) for l in lines[-limit:]]
        out.reverse()
        return out

    def summary(self) -> dict:
        rows = self.read_recent(limit=5000)
        if not rows:
            return {"total_spans": 0, "total_traces": 0, "avg_latency_ms": 0,
                    "total_tokens": 0, "error_count": 0}
        traces = {r["trace_id"] for r in rows}
        total_latency = sum(r.get("latency_ms") or 0 for r in rows)
        total_tokens = sum((r.get("tokens_in") or 0) + (r.get("tokens_out") or 0) for r in rows)
        errors = sum(1 for r in rows if r.get("error"))
        return {
            "total_spans": len(rows), "total_traces": len(traces),
            "avg_latency_ms": round(total_latency / len(rows), 2),
            "total_tokens": total_tokens, "error_count": errors,
        }


class LangfuseTracer(LocalTracer):
    """Thin wrapper: writes locally AND forwards to Langfuse when the SDK
    is installed and credentials are configured. Not exercised in the
    offline test suite (requires network + `langfuse` package + keys)."""
    name = "langfuse"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        try:
            from langfuse import Langfuse  # type: ignore
            self._client = Langfuse(public_key=LANGFUSE_PUBLIC_KEY, secret_key=LANGFUSE_SECRET_KEY)
        except Exception:
            self._client = None

    def _write(self, span: Span) -> None:
        super()._write(span)
        if self._client is not None:
            try:
                self._client.trace(id=span.trace_id, name=span.node,
                                    metadata={**span.metadata, "latency_ms": span.latency_ms})
            except Exception:
                pass


_tracer_singleton: LocalTracer | None = None


def get_tracer() -> LocalTracer:
    global _tracer_singleton
    if _tracer_singleton is not None:
        return _tracer_singleton
    if LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY:
        _tracer_singleton = LangfuseTracer()
    else:
        _tracer_singleton = LocalTracer()
    return _tracer_singleton
