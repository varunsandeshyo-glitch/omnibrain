import shutil
import tempfile
import unittest
from pathlib import Path

from app.config import SAMPLE_DOCS_DIR
from app.ingestion.pipeline import IngestionPipeline
from scripts.generate_sample_data import build_pdf


class TestIngestionPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdf_path = SAMPLE_DOCS_DIR / "omnicorp_fy2025_financial_review.pdf"
        if not cls.pdf_path.exists():
            build_pdf()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.pipeline = IngestionPipeline(storage_dir=self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pipeline_starts_empty(self):
        self.assertTrue(self.pipeline.is_empty())

    def test_ingest_pdf_produces_chunks_and_images(self):
        result = self.pipeline.ingest_pdf(str(self.pdf_path), doc_id="test-doc")
        self.assertEqual(result.doc_id, "test-doc")
        self.assertGreater(result.n_pages, 0)
        self.assertGreater(result.n_text_chunks, 0)
        self.assertGreater(result.n_images, 0)
        self.assertFalse(self.pipeline.is_empty())
        self.assertEqual(self.pipeline.text_store.count(), result.n_text_chunks)
        self.assertEqual(self.pipeline.image_store.count(), result.n_images)

    def test_semantic_search_returns_relevant_chunk(self):
        self.pipeline.ingest_pdf(str(self.pdf_path), doc_id="test-doc")
        vec = self.pipeline.text_embedder.embed_one("What drove Q4 revenue acceleration?")
        hits = self.pipeline.text_store.search(vec, top_k=3)
        self.assertTrue(hits)
        joined = " ".join(h.payload["text"] for h in hits).lower()
        self.assertIn("omnicloud vector platform", joined)

    def test_reingesting_same_doc_id_replaces_not_duplicates(self):
        self.pipeline.ingest_pdf(str(self.pdf_path), doc_id="dup-doc")
        first_count = self.pipeline.text_store.count()
        self.pipeline.ingest_pdf(str(self.pdf_path), doc_id="dup-doc")
        second_count = self.pipeline.text_store.count()
        self.assertEqual(first_count, second_count)

    def test_out_of_vocabulary_query_yields_zero_similarity(self):
        self.pipeline.ingest_pdf(str(self.pdf_path), doc_id="test-doc")
        vec = self.pipeline.text_embedder.embed_one("xylophone quantum kangaroo skateboard")
        hits = self.pipeline.text_store.search(vec, top_k=3)
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
