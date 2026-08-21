"""
Seeds a local SQLite "market data warehouse" with mock daily stock prices for
ticker OMNI (matching the sample financial PDF) plus two comparison tickers,
so the SQL Agent has real historical data to query.
"""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta

from app.config import SQLITE_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS stock_prices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume INTEGER NOT NULL,
    UNIQUE(ticker, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_stock_ticker_date ON stock_prices(ticker, trade_date);
"""

TICKERS = {
    "OMNI": {"start": 58.10, "end": 97.85, "vol_base": 3_200_000},
    "QDRX": {"start": 22.40, "end": 31.10, "vol_base": 1_100_000},
    "LGRPH": {"start": 145.0, "end": 168.5, "vol_base": 800_000},
}


def _generate_series(start: float, end: float, n_days: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    closes = []
    price = start
    drift = (end - start) / n_days
    for _ in range(n_days):
        noise = rng.uniform(-0.015, 0.015) * price
        price = max(1.0, price + drift + noise)
        closes.append(round(price, 2))
    closes[-1] = end
    return closes


def seed(db_path: str = SQLITE_PATH, force: bool = False) -> int:
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA)
        existing = conn.execute("SELECT COUNT(*) FROM stock_prices").fetchone()[0]
        if existing > 0 and not force:
            return existing
        if force:
            conn.execute("DELETE FROM stock_prices")

        start_date = date(2025, 1, 2)
        n_days = 250  # ~ FY2025 trading days
        rows = []
        for seed_offset, (ticker, cfg) in enumerate(TICKERS.items()):
            closes = _generate_series(cfg["start"], cfg["end"], n_days, seed=100 + seed_offset)
            rng = random.Random(seed_offset)
            d = start_date
            for i, close in enumerate(closes):
                if d.weekday() >= 5:
                    d += timedelta(days=1)
                open_p = closes[i - 1] if i > 0 else close
                high = round(max(open_p, close) * (1 + rng.uniform(0, 0.01)), 2)
                low = round(min(open_p, close) * (1 - rng.uniform(0, 0.01)), 2)
                volume = int(cfg["vol_base"] * rng.uniform(0.6, 1.6))
                rows.append((ticker, d.isoformat(), round(open_p, 2), high, low, close, volume))
                d += timedelta(days=1)

        conn.executemany(
            "INSERT OR IGNORE INTO stock_prices (ticker, trade_date, open, high, low, close, volume) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
        return len(rows)
    finally:
        conn.close()


if __name__ == "__main__":
    n = seed(force=True)
    print(f"Seeded {n} stock_prices rows into {SQLITE_PATH}")
