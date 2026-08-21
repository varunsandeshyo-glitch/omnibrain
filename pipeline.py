"""
IngestionPipeline: ties together pdf_parser -> chunker -> TextEmbedder /
ImageEmbedder -> LocalVectorStore. This is the Week-1 deliverable from the
project's week-wise plan ("Multi-Modal Ingestion: Build a pipeline to parse
PDFs, chunk text, and extract images. Embed both modalities into a vector
database").

Because the text embedder (TF-IDF+SVD) must be refit over the *whole*
corpus whenever new text is added (see text_embedder.py), ingesting a new
document re-embeds and replaces every text point in the store. Image
embeddings, being a fixed deterministic feature extractor, are appended
incrementally instead.
"""
from __future__ import annotations

import hashlib
import io
import uuid
from dataclasses import dataclass

from app.config import COLLECTION_IMAGE, COLLECTION_TEXT, VECTOR_STORE_DIR
from app.embeddings.image_embedder import ImageEmbedder
from app.embeddings.text_embedder import TextEmbedder
from app.ingestion.chunker import TextChunk, chunk_page_text, chunk_table, strip_tabular_lines
from app.ingestion.pdf_parser import ParsedDocument, parse_pdf
from app.vectorstore.local_store import LocalVectorStore, make_point

TEXT_EMBEDDER_PATH = VECTOR_STORE_DIR / "text_embedder.pkl"


@dataclass
class IngestResult:
    doc_id: str
    source_path: str
    n_pages: int
    n_text_chunks: int
    n_images: int


class IngestionPipeline:
    def __init__(self, storage_dir=VECTOR_STORE_DIR):
        """storage_dir is injectable (rather than hardcoded to the module
        constant) so tests can point the whole pipeline at an isolated
        temp directory instead of mutating the real app data on disk."""
        self.storage_dir = storage_dir
        self.text_store = LocalVectorStore(COLLECTION_TEXT, storage_dir)
        self.image_store = LocalVectorStore(COLLECTION_IMAGE, storage_dir)
        self.image_embedder = ImageEmbedder()
        self.text_embedder_path = storage_dir / "text_embedder.pkl" if hasattr(storage_dir, "__truediv__") \
            else TEXT_EMBEDDER_PATH
        self.text_embedder = self._load_or_new_text_embedder()

        # Raw chunk registry kept alongside the vector store payloads so the
        # TF-IDF embedder can be refit on the *complete* corpus on every
        # ingest (see module docstring).
        self._all_chunks: list[TextChunk] = self._rehydrate_chunks()

    def _load_or_new_text_embedder(self) -> TextEmbedder:
        if self.text_embedder_path.exists():
            try:
                return TextEmbedder.load(self.text_embedder_path)
            except Exception:
                pass
        return TextEmbedder()

    def _rehydrate_chunks(self) -> list[TextChunk]:
        chunks = []
        for payload in self.text_store.all_payloads():
            chunks.append(TextChunk(
                text=payload["text"], page_number=payload["page_number"],
                chunk_index=payload["chunk_index"], doc_id=payload["doc_id"],
                source_path=payload["source_path"],
            ))
        return chunks

    # ------------------------------------------------------------------
    def ingest_pdf(self, pdf_path: str, doc_id: str | None = None) -> IngestResult:
        doc_id = doc_id or hashlib.sha1(pdf_path.encode()).hexdigest()[:12]
        parsed: ParsedDocument = parse_pdf(pdf_path)

        new_chunks: list[TextChunk] = []
        image_points = []
        for page in parsed.pages:
            narrative_text = strip_tabular_lines(page.text) if page.tables else page.text
            new_chunks.extend(chunk_page_text(narrative_text, page.page_number, doc_id, pdf_path))
            for i, table in enumerate(page.tables):
                new_chunks.append(chunk_table(table, page.page_number, doc_id, pdf_path, i))

            for img in page.images:
                vec = self.image_embedder.embed(img.image)
                buf = io.BytesIO()
                img.image.convert("RGB").save(buf, format="JPEG", quality=80)
                img_id = f"{doc_id}-p{page.page_number}-{img.source}-{img.index}-{uuid.uuid4().hex[:6]}"
                thumb_path = self._save_thumbnail(img_id, buf.getvalue())
                image_points.append(make_point(vec, {
                    "doc_id": doc_id, "page_number": page.page_number,
                    "source": img.source, "index": img.index,
                    "thumbnail_path": thumb_path, "source_path": pdf_path,
                }, point_id=img_id))

        # Drop any prior chunks for this doc_id (re-ingest = replace)
        self._all_chunks = [c for c in self._all_chunks if c.doc_id != doc_id] + new_chunks

        self._refit_and_store_text()
        if image_points:
            self.image_store.upsert(image_points)

        return IngestResult(doc_id=doc_id, source_path=pdf_path, n_pages=len(parsed.pages),
                             n_text_chunks=len(new_chunks), n_images=len(image_points))

    @staticmethod
    def _save_thumbnail(img_id: str, jpeg_bytes: bytes) -> str:
        from app.config import UPLOADS_DIR
        thumb_dir = UPLOADS_DIR / "thumbnails"
        thumb_dir.mkdir(parents=True, exist_ok=True)
        path = thumb_dir / f"{img_id}.jpg"
        path.write_bytes(jpeg_bytes)
        return str(path)

    def _refit_and_store_text(self) -> None:
        texts = [c.text for c in self._all_chunks]
        if not texts:
            self.text_store.clear()
            return
        self.text_embedder.fit_corpus(texts)
        self.text_embedder.save(self.text_embedder_path)
        vectors = self.text_embedder.embed(texts)

        points = []
        for chunk, vec in zip(self._all_chunks, vectors):
            points.append(make_point(vec, {
                "text": chunk.text, "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index, "doc_id": chunk.doc_id,
                "source_path": chunk.source_path,
            }))
        self.text_store.replace_all(points)

    # ------------------------------------------------------------------
    def is_empty(self) -> bool:
        return self.text_store.count() == 0

    def ingest_sample_corpus(self) -> IngestResult:
        from app.config import SAMPLE_DOCS_DIR
        from scripts.generate_sample_data import build_pdf
        pdf_path = SAMPLE_DOCS_DIR / "omnicorp_fy2025_financial_review.pdf"
        if not pdf_path.exists():
            build_pdf()
        return self.ingest_pdf(str(pdf_path), doc_id="sample-omnicorp-fy2025")
