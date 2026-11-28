"""Sanity-check one day of aggTrades with DuckDB, including a cross-check against 1m klines.

    uv run python data/check_data.py --symbol BTCUSDT --day 2026-11-26

Klines are built by Binance from individual trades, independently of the
aggTrades file. Comparing the two tells us whether trades are missing and
whether we read the aggressor side correctly.

One known, harmless difference: an aggregated trade merges several fills of
one taker order but carries a single timestamp. When those fills straddle a
minute boundary, Binance's kline puts part of the volume in the next minute,
while we put all of it in the earlier one. So we require exact agreement on
daily totals, and per minute we require every shortfall to be explained by
such a straddling trade.

Exits with code 1 if any CHECK fails. INFO lines are reported, not judged.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb

from perp_research.binance import parquet_path

PARQUET_DIR = Path(__file__).resolve().parent / "parquet"

SUMMARY_SQL = """
SELECT
    count(*)                                        AS n_agg_trades,
    sum(last_trade_id - first_trade_id + 1)         AS n_fills,
    min(ts)                                         AS first_ts,
    max(ts)                                         AS last_ts,
    min(price)                                      AS min_price,
    max(price)                                      AS max_price,
    round(sum(quantity), 3)                         AS volume_base,
    round(sum(price * quantity) / 1e6, 1)           AS notional_musd,
    round(avg(CASE WHEN is_buyer_maker THEN 0 ELSE 1 END), 4) AS taker_buy_share_count,
    round(sum(quantity) FILTER (WHERE NOT is_buyer_maker) / sum(quantity), 4) AS taker_buy_share_volume
FROM trades
"""

# Each query returns one number: how many rows break the rule. 0 = pass.
INTEGRITY_CHECKS = {
    "no nulls": """
        SELECT count(*) FROM trades
        WHERE agg_trade_id IS NULL OR price IS NULL OR quantity IS NULL
           OR first_trade_id IS NULL OR last_trade_id IS NULL
           OR ts IS NULL OR is_buyer_maker IS NULL
    """,
    "price and quantity > 0": "SELECT count(*) FROM trades WHERE price <= 0 OR quantity <= 0",
    "all trades inside the UTC day": """
        SELECT count(*) FROM trades WHERE ts < $day_start OR ts >= $day_end
    """,
    "agg_trade_id has no gaps": """
        SELECT count(*) FROM (
            SELECT agg_trade_id - lag(agg_trade_id) OVER (ORDER BY agg_trade_id) AS step FROM trades
        ) WHERE step <> 1
    """,
    "time never goes backwards": """
        SELECT count(*) FROM (
            SELECT ts < lag(ts) OVER (ORDER BY agg_trade_id) AS backwards FROM trades
        ) WHERE backwards
    """,
}

# Gaps in the underlying fill ids. Seen on real data, but daily volume still
# matches the klines exactly, so these ids carry no traded volume.
FILL_ID_GAPS_SQL = """
    SELECT count(*) FROM (
        SELECT first_trade_id - lag(last_trade_id) OVER (ORDER BY agg_trade_id) AS step FROM trades
    ) WHERE step <> 1
"""

DAILY_TOTALS_SQL = """
SELECT
    (SELECT count(*) FROM klines)                                   AS kline_minutes,
    (SELECT count(DISTINCT date_trunc('minute', ts)) FROM trades)   AS trade_minutes,
    (SELECT sum(volume) FROM klines)                                AS kline_volume,
    (SELECT sum(quantity) FROM trades)                              AS trade_volume,
    (SELECT sum(taker_buy_volume) FROM klines)                      AS kline_taker_buy,
    (SELECT sum(quantity) FILTER (WHERE NOT is_buyer_maker) FROM trades) AS trade_taker_buy
"""

# Rebuild 1-minute volume from trades and compare with the klines minute by minute.
# `shortfall` > 0 means the kline has LESS volume than our bar. That is expected
# only when our last aggregated trade of the minute has several fills (so some
# fills can belong to the next minute) and the shortfall is smaller than its size.
PER_MINUTE_SQL = """
WITH bars AS (
    SELECT
        date_trunc('minute', ts)                           AS minute,
        sum(quantity)                                      AS volume,
        arg_max(last_trade_id - first_trade_id + 1, agg_trade_id) AS last_agg_fills,
        arg_max(quantity, agg_trade_id)                    AS last_agg_size
    FROM trades
    GROUP BY 1
),
cmp AS (
    SELECT b.volume - k.volume AS shortfall, b.last_agg_fills, b.last_agg_size
    FROM klines k JOIN bars b ON k.ts = b.minute
)
SELECT
    count(*) FILTER (WHERE abs(shortfall) > 1e-6)                AS minutes_with_volume_diff,
    round(sum(abs(shortfall)) / 2, 3)                            AS volume_in_wrong_minute,
    count(*) FILTER (WHERE shortfall > 1e-6
                     AND NOT (last_agg_fills > 1 AND shortfall < last_agg_size + 1e-9)) AS unexplained_minutes
FROM cmp
"""


def query_one_row(con: duckdb.DuckDBPyConnection, sql: str, params: dict | None = None) -> dict:
    """Run a query that returns a single row and give it back as {column: value}."""
    cursor = con.execute(sql, params or {})
    names = [column[0] for column in cursor.description]
    return dict(zip(names, cursor.fetchone()))


def close(a: float, b: float) -> bool:
    """Equal up to floating-point rounding of summed decimal quantities."""
    return abs(a - b) <= 1e-6 * max(1.0, abs(a))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--day", type=date.fromisoformat, required=True)
    args = parser.parse_args()

    con = duckdb.connect()
    for dataset, view in [("aggTrades", "trades"), ("klines", "klines")]:
        path = parquet_path(PARQUET_DIR, dataset, args.symbol, args.day)
        if not path.exists():
            sys.exit(f"missing {path}, run data/download.py first")
        con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet('{path}')")

    failures = 0

    def check(name: str, ok: bool, detail: object) -> None:
        nonlocal failures
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    print(f"=== {args.symbol} {args.day} summary ===")
    for name, value in query_one_row(con, SUMMARY_SQL).items():
        print(f"{name:>24}: {value}")

    print("\n=== integrity checks (number of bad rows) ===")
    params = {"day_start": args.day, "day_end": args.day + timedelta(days=1)}
    for name, sql in INTEGRITY_CHECKS.items():
        used = {k: v for k, v in params.items() if f"${k}" in sql}
        (bad,) = query_one_row(con, sql, used).values()
        check(name, bad == 0, bad)
    (fill_gaps,) = query_one_row(con, FILL_ID_GAPS_SQL).values()
    print(f"INFO  gaps in underlying fill ids: {fill_gaps}")

    print("\n=== cross-check against Binance 1m klines ===")
    t = query_one_row(con, DAILY_TOTALS_SQL)
    check("same minutes covered", t["kline_minutes"] == t["trade_minutes"],
          f"{t['kline_minutes']} kline vs {t['trade_minutes']} trade minutes")
    check("daily volume matches", close(t["kline_volume"], t["trade_volume"]),
          f"{t['kline_volume']:.3f} vs {t['trade_volume']:.3f}")
    check("daily taker-buy volume matches (aggressor side read correctly)",
          close(t["kline_taker_buy"], t["trade_taker_buy"]),
          f"{t['kline_taker_buy']:.3f} vs {t['trade_taker_buy']:.3f}")

    m = query_one_row(con, PER_MINUTE_SQL)
    print(f"INFO  minutes where volume differs: {m['minutes_with_volume_diff']}")
    print(f"INFO  volume landing in a neighbouring minute: {m['volume_in_wrong_minute']} "
          f"({100 * m['volume_in_wrong_minute'] / t['kline_volume']:.4f}% of the day)")
    check("every per-minute shortfall explained by a boundary-straddling agg trade",
          m["unexplained_minutes"] == 0, f"{m['unexplained_minutes']} unexplained")

    print("\nALL CHECKS PASSED" if failures == 0 else f"\n{failures} CHECK(S) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
