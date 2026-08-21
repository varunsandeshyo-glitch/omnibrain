import shutil
import tempfile
import unittest
from pathlib import Path

from app.sql.seed_data import seed
from app.sql.sql_agent import SQLAgent


class TestSQLAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.db_path = str(cls.tmp / "test.sqlite3")
        seed(db_path=cls.db_path, force=True)
        cls.agent = SQLAgent(db_path=cls.db_path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_unrelated_query_has_no_sql_intent(self):
        self.assertIsNone(self.agent.parse_intent("Tell me a joke about pandas"))

    def test_ticker_and_aggregation_are_recognized(self):
        intent = self.agent.parse_intent("What was the highest OMNI stock price?")
        self.assertEqual(intent.ticker, "OMNI")
        self.assertEqual(intent.metric_sql, "MAX(close)")

    def test_execute_returns_rows_and_summary(self):
        result = self.agent.execute("What was the average closing price of OMNI in Q2 2025?")
        self.assertIsNotNone(result)
        self.assertEqual(result.rows[0]["ticker"], "OMNI")
        self.assertIn("OMNI", result.natural_language_summary)
        self.assertTrue(result.sql.strip().upper().startswith("SELECT"))

    def test_sql_injection_attempt_is_neutralized_by_whitelist(self):
        """The ticker extractor only ever matches literal known-ticker
        substrings inside the query text, and those matched values are
        passed as bound SQL parameters (never string-interpolated) — so an
        injection payload embedded in the query can, at worst, fail to
        match a ticker at all. This test asserts it does not sneak through
        as executable SQL."""
        malicious = "OMNI'; DROP TABLE stock_prices; --"
        result = self.agent.execute(f"What is the closing price of {malicious}?")
        # Either no intent is found, or (since "OMNI" is a substring) it
        # safely executes a normal parameterized SELECT for ticker OMNI.
        if result is not None:
            self.assertNotIn("DROP TABLE", result.sql.upper())
            self.assertEqual(result.intent.ticker, "OMNI")
        # Whatever happens, the table must still exist and be queryable.
        sanity = self.agent.execute("What was the highest OMNI stock price?")
        self.assertIsNotNone(sanity)

    def test_unknown_ticker_is_rejected(self):
        # Use a throwaway agent instance (not the shared cls.agent) so the
        # parse_intent monkeypatch below can't leak into other tests.
        from app.sql.sql_agent import SQLAgent, SQLIntent
        throwaway = SQLAgent(db_path=self.db_path)
        bad_intent = SQLIntent(ticker="HACK", metric_sql="close", metric_label="closing price",
                                date_from=None, date_to=None, exact_date=None)
        throwaway.parse_intent = lambda q: bad_intent
        with self.assertRaises(ValueError):
            throwaway.execute("irrelevant")


if __name__ == "__main__":
    unittest.main()
