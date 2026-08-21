"""
Text chunking: fixed-size sliding-window chunker over per-page text, keeping
page-number provenance on every chunk so answers can be cited back to an
exact PDF page (see synthesis_agent.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import CHUNK_OVERLAP_CHARS, CHUNK_SIZE_CHARS

_NUMERIC_TOKEN_RE = re.compile(r"^[-+]?\$?\d[\d,]*\.?\d*%?$")


def strip_tabular_lines(text: str) -> str:
    """Drop lines that are almost certainly a rendered table row (e.g.
    "Q1 2025 412 58 14.1") from free-flowing page text before it is chunked
    for narrative retrieval. PDF text extractors (pdfplumber included) pull
    table cell text out as part of the page's running text alongside real
    prose, with no structural marker distinguishing the two — so without
    this filter, narrative-text chunks end up interleaved with jumbled
    table numbers. The *complete, correctly-shaped* table is still captured
    separately via `chunk_table()` (see pipeline.py), so no information is
    lost — this only cleans up the prose-search index.
    """
    kept = []
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) >= 3:
            numeric = sum(1 for t in tokens if _NUMERIC_TOKEN_RE.match(t))
            if numeric >= 2 and numeric >= len(tokens) / 2:
                continue  # looks like a table row, drop it
        kept.append(line)
    return "\n".join(kept)


@dataclass
class TextChunk:
    text: str
    page_number: int
    chunk_index: int
    doc_id: str
    source_path: str


def chunk_page_text(text: str, page_number: int, doc_id: str, source_path: str,
                     chunk_size: int = CHUNK_SIZE_CHARS,
                     overlap: int = CHUNK_OVERLAP_CHARS) -> list[TextChunk]:
    text = (text or "").strip()
    if not text:
        return []

    chunks: list[TextChunk] = []
    start = 0
    idx = 0
    n = len(text)
    step = max(1, chunk_size - overlap)
    while start < n:
        end = min(start + chunk_size, n)
        piece = text[start:end].strip()
        if piece:
            chunks.append(TextChunk(
                text=piece, page_number=page_number, chunk_index=idx,
                doc_id=doc_id, source_path=source_path,
            ))
            idx += 1
        if end >= n:
            break
        start += step
    return chunks


def chunk_table(table: list[list[str | None]], page_number: int, doc_id: str,
                 source_path: str, table_index: int) -> TextChunk:
    """Render a table as a compact markdown-ish string so it embeds/retrieves
    like text while remaining human-readable in the UI/citations."""
    rows = []
    for row in table:
        cells = [str(c).strip() if c is not None else "" for c in row]
        rows.append(" | ".join(cells))
    text = f"[TABLE page {page_number}]\n" + "\n".join(rows)
    return TextChunk(text=text, page_number=page_number, chunk_index=1000 + table_index,
                      doc_id=doc_id, source_path=source_path)
