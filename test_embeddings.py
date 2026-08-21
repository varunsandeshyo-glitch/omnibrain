import unittest

import numpy as np

from app.embeddings.image_embedder import ImageEmbedder
from app.embeddings.text_embedder import TextEmbedder

CORPUS = [
    "Revenue grew 12% year over year driven by cloud adoption.",
    "Net income declined due to higher operating costs.",
    "The stock price rallied sharply after strong earnings.",
    "Quarterly revenue increased significantly across all regions.",
]


class TestTextEmbedder(unittest.TestCase):
    def test_fit_and_embed_shapes(self):
        te = TextEmbedder(n_components=3)
        te.fit_corpus(CORPUS)
        vecs = te.embed(CORPUS)
        self.assertEqual(vecs.shape[0], len(CORPUS))
        self.assertEqual(te.dim, vecs.shape[1])

    def test_embeddings_are_unit_normalized(self):
        te = TextEmbedder(n_components=3)
        te.fit_corpus(CORPUS)
        vecs = te.embed(CORPUS)
        norms = np.linalg.norm(vecs, axis=1)
        for n in norms:
            self.assertAlmostEqual(n, 1.0, places=4)

    def test_semantically_related_query_ranks_first(self):
        te = TextEmbedder(n_components=3)
        te.fit_corpus(CORPUS)
        doc_vecs = te.embed(CORPUS)
        q_vec = te.embed_one("How did revenue change this year?")
        sims = doc_vecs @ q_vec
        best_idx = int(np.argmax(sims))
        self.assertIn("revenue", CORPUS[best_idx].lower())

    def test_save_and_load_roundtrip(self, tmp_path=None):
        import tempfile
        from pathlib import Path
        te = TextEmbedder(n_components=3)
        te.fit_corpus(CORPUS)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "embedder.pkl"
            te.save(path)
            loaded = TextEmbedder.load(path)
            np.testing.assert_allclose(te.embed_one(CORPUS[0]), loaded.embed_one(CORPUS[0]))

    def test_embed_before_fit_raises(self):
        te = TextEmbedder()
        with self.assertRaises(RuntimeError):
            te.embed(["hello"])


class TestImageEmbedder(unittest.TestCase):
    def test_embed_returns_fixed_length_unit_vector(self):
        ie = ImageEmbedder()
        img = (np.random.rand(200, 300, 3) * 255).astype("uint8")
        vec = ie.embed(img)
        self.assertEqual(vec.shape[0], ie.dim)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=4)

    def test_identical_images_have_similarity_one(self):
        ie = ImageEmbedder()
        img = (np.random.rand(100, 100, 3) * 255).astype("uint8")
        v1 = ie.embed(img)
        v2 = ie.embed(img.copy())
        self.assertAlmostEqual(float(v1 @ v2), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
