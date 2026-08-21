import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.vectorstore.local_store import LocalVectorStore, make_point


class TestLocalVectorStore(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_upsert_and_search_ranks_by_cosine_similarity(self):
        store = LocalVectorStore("t", self.tmp)
        store.upsert([
            make_point(np.array([1.0, 0.0, 0.0]), {"label": "a"}),
            make_point(np.array([0.0, 1.0, 0.0]), {"label": "b"}),
            make_point(np.array([0.9, 0.1, 0.0]), {"label": "c"}),
        ])
        results = store.search([1.0, 0.0, 0.0], top_k=3)
        labels_in_order = [r.payload["label"] for r in results]
        self.assertEqual(labels_in_order, ["a", "c", "b"])
        self.assertAlmostEqual(results[0].score, 1.0, places=4)

    def test_zero_vector_query_returns_no_results(self):
        """A zero-norm query vector carries no signal and must not produce
        an arbitrary 'tied' ranking (regression test for the bug where an
        out-of-vocabulary query spuriously matched real documents)."""
        store = LocalVectorStore("t2", self.tmp)
        store.upsert([make_point(np.array([1.0, 0.0]), {"label": "a"})])
        results = store.search([0.0, 0.0], top_k=5)
        self.assertEqual(results, [])

    def test_empty_store_search_returns_empty(self):
        store = LocalVectorStore("empty", self.tmp)
        self.assertEqual(store.search([1.0, 0.0], top_k=3), [])
        self.assertEqual(store.count(), 0)

    def test_persistence_across_reload(self):
        store = LocalVectorStore("persist", self.tmp)
        store.upsert([make_point(np.array([1.0, 0.0]), {"label": "x"})])
        reloaded = LocalVectorStore("persist", self.tmp)
        self.assertEqual(reloaded.count(), 1)
        self.assertEqual(reloaded.all_payloads()[0]["label"], "x")

    def test_replace_all_clears_prior_points(self):
        store = LocalVectorStore("replace", self.tmp)
        store.upsert([make_point(np.array([1.0, 0.0]), {"label": "old"})])
        store.replace_all([make_point(np.array([0.0, 1.0]), {"label": "new"})])
        self.assertEqual(store.count(), 1)
        self.assertEqual(store.all_payloads()[0]["label"], "new")


if __name__ == "__main__":
    unittest.main()
