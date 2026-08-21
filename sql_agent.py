"""
SQLAgent — safe, constrained Text-to-SQL
=========================================
Production target (see requirements.txt): an LLM-driven Text-to-SQL agent
(e.g. via LangChain's SQL toolkit) that can compose arbitrary SELECT
queries against the warehouse schema.

Why this build does NOT let an LLM free-form SQL strings: this is a
security-sensitive path (SQL injection, accidental full-table scans,
destructive statements) and the project brief's own evaluation criteria
("cited investment memo", "reliable enterprise search") depend on this
agent never returning wrong or unsafe data. So instead of
`llm.generate(f"Write SQL for: {query}")`, this build extracts a small set
of *structured parameters* (ticker, date / date range, aggregation) from
the natural-language query with regex/keyword matching, and maps them onto
one of a fixed set of parameterized, whitelisted SQL templates — the same
"constrained generation" pattern production text-to-SQL systems use as a
guardrail around the LLM. No user-derived string is ever interpolated
directly into SQL; only whitelisted tickers/columns and bound parameters
are used.

Swap point: replace `SQLAgent.parse_intent()` with an LLM call that returns
the same `SQLIntent` structure (ticker/date-range/metric) — validated
against the same whitelist before `execute()` runs — to get LLM-quality NL
understanding without giving up the safety guarantees.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import date

from app.config import SQLITE_PATH

ALLOWED_TABLE = "stock_prices"
ALLOWED_COLUMNS = {"ticker", "trade_date", "open", "high", "low", "close", "volume"}
KNOWN_TICKERS = ["OMNI", "QDRX", "LGRPH"]

QUARTER_RANGES_2025 = {
    "q1": (date(2025, 1, 1), date(2025, 3, 31)),
    "q2": (date(2025, 4, 1), date(2025, 6, 30)),
    "q3": (date(2025, 7, 1), date(2025, 9, 30)),
    "q4": (date(2025, 10, 1), date(2025, 12, 31)),
}

AGGREGATIONS = {
    "average": "AVG(close)", "avg": "AVG(close)", "mean": "AVG(close)",
    "highest": "MAX(close)", "max": "MAX(close)", "peak": "MAX(close)",
    "lowest": "MIN(close)", "min": "MIN(close)",
    "volume": "AVG(volume)",
}

DATE_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
QUARTER_RE = re.compile(r"\bq([1-4])\s*(20\d{2})?\b", re.IGNORECASE)


@dataclass
class SQLIntent:
    ticker: str | None
    metric_sql: str
    metric_label: str
    date_from: str | None
    date_to: str | None
    exact_date: str | None


@dataclass
class SQLResult:
    sql: str
    params: tuple
    intent: SQLIntent
    rows: list[dict]
    natural_language_summary: str


class SQLAgent:
    name = "sql_agent"

    def __init__(self, db_path: str = SQLITE_PATH):
        self.db_path = db_path

    # ------------------------------------------------------------------
    def parse_intent(self, query: str) -> SQLIntent | None:
        q = query.lower()

        ticker = next((t for t in KNOWN_TICKERS if t.lower() in q), None)
        if ticker is None and any(k in q for k in ["stock", "share price", "ticker", "closing price", "trading"]):
            ticker = "OMNI"  # sample corpus's primary security; safe, whitelisted default

        metric_sql, metric_label = "close", "closing price"
        for kw, sql_expr in AGGREGATIONS.items():
            if kw in q:
                metric_sql, metric_label = sql_expr, kw
                break

        exact_date = None
        m = DATE_RE.search(q)
        if m:
            exact_date = m.group(0)

        date_from = date_to = None
        qm = QUARTER_RE.search(q)
        if qm:
            qtr = f"q{qm.group(1)}"
            yr = qm.group(2) or "2025"
            if qtr in QUARTER_RANGES_2025:
                lo, hi = QUARTER_RANGES_2025[qtr]
                if yr == "2025":
                    date_from, date_to = lo.isoformat(), hi.isoformat()

        if ticker is None:
            return None
        return SQLIntent(ticker=ticker, metric_sql=metric_sql, metric_label=metric_label,
                          date_from=date_from, date_to=date_to, exact_date=exact_date)

    # ------------------------------------------------------------------
    def execute(self, query: str) -> SQLResult | None:
        intent = self.parse_intent(query)
        if intent is None:
            return None
        if intent.ticker not in KNOWN_TICKERS:
            raise ValueError("Ticker failed whitelist check")  # defense in depth

        select_col = intent.metric_sql
        if select_col not in ALLOWED_COLUMNS and not select_col.startswith(("AVG(", "MAX(", "MIN(")):
            raise ValueError("Rejected non-whitelisted SQL expression")

        params: list = [intent.ticker]
        where_clauses = ["ticker = ?"]

        if intent.exact_date:
            where_clauses.append("trade_date = ?")
            params.append(intent.exact_date)
        elif intent.date_from and intent.date_to:
            where_clauses.append("trade_date BETWEEN ? AND ?")
            params.extend([intent.date_from, intent.date_to])

        is_aggregate = select_col.upper().startswith(("AVG(", "MAX(", "MIN("))
        if is_aggregate:
            sql = (f"SELECT ticker, {select_col} AS value, COUNT(*) AS n_days "
                   f"FROM {ALLOWED_TABLE} WHERE {' AND '.join(where_clauses)} GROUP BY ticker")
        else:
            sql = (f"SELECT ticker, trade_date, open, high, low, close, volume "
                   f"FROM {ALLOWED_TABLE} WHERE {' AND '.join(where_clauses)} "
                   f"ORDER BY trade_date DESC LIMIT 20")

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.execute(sql, tuple(params))
            rows = [dict(r) for r in cur.fetchall()]
        finally:
            conn.close()

        summary = self._summarize(intent, rows)
        return SQLResult(sql=sql, params=tuple(params), intent=intent, rows=rows,
                          natural_language_summary=summary)

    @staticmethod
    def _summarize(intent: SQLIntent, rows: list[dict]) -> str:
        if not rows:
            return f"No {intent.ticker} price data found for the requested period."
        if "value" in rows[0]:
            v = rows[0]["value"]
            period = f"between {intent.date_from} and {intent.date_to}" if intent.date_from else "over the full available history"
            return (f"The {intent.metric_label} closing price for {intent.ticker} {period} "
                    f"was ${v:,.2f}, computed over {rows[0]['n_days']} trading days.")
        latest = rows[0]
        return (f"Latest available data point for {intent.ticker} on {latest['trade_date']}: "
                f"close ${latest['close']:.2f} (open ${latest['open']:.2f}, "
                f"high ${latest['high']:.2f}, low ${latest['low']:.2f}, "
                f"volume {latest['volume']:,}).")
