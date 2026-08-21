import io
import unittest

from app.api.server import create_app
from app.sql.seed_data import seed


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed(force=False)
        cls.app = create_app()
        cls.app.testing = True

    def setUp(self):
        self.client = self.app.test_client()

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")

    def test_index_page_renders(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"OmniBrain", resp.data)

    def test_traces_page_renders(self):
        resp = self.client.get("/traces")
        self.assertEqual(resp.status_code, 200)

    def test_query_endpoint_requires_query_field(self):
        resp = self.client.post("/api/query", json={})
        self.assertEqual(resp.status_code, 400)

    def test_query_endpoint_happy_path(self):
        resp = self.client.post("/api/query", json={"query": "What is the highest OMNI stock price?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("answer", data)
        self.assertIn("route", data)
        self.assertIn("trace_id", data)

    def test_upload_rejects_non_pdf(self):
        data = {"file": (io.BytesIO(b"not a pdf"), "notes.txt")}
        resp = self.client.post("/api/documents", data=data, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 400)

    def test_upload_rejects_missing_file(self):
        resp = self.client.post("/api/documents", data={}, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
