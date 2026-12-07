"""Sanity-check days of aggTrades with DuckDB, including a cross-check against 1m klines.

    uv run python data/check_data.py --start 2026-11-26 --end 2026-11-26 --verbose

Klines are built by Binance from individual trades, independently of the
aggTrades file. Comparing the two tells us whether trades are missing and
whether we read the aggressor side correctly.

One known, harmless difference: an aggregated trade merges several fills of
one taker order but carries a single timestamp. When those fills straddle a
minute boundary, Binance's kline puts part of the volume in the next minute,
while we put all of it in the earlier one. So per minute we require every
shortfall to be explained by such a straddling trade, and daily totals must
agree to within one part per million (on most days they are identical, on a
few they differ by thousandths of a BTC; see the README). A dropped trade is
caught by the agg_trade_id gap check even when it is too small to move the
daily volume.

Prints one line per day, or every check with --verbose (and always for a
failing day). Exits with code 1 if any CHECK fails. INFO lines are reported,
not judged.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb

from perp_research.binance import parquet_path

PARQUET_DIR = Path(__file__).resolve().parent / "parquet"
DAILY_TOLERANCE = 1e-6  # daily volume may differ from the klines by one part per million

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

# Volumes are multiples of 0.001 BTC, so we compare them exactly as integers in those units.
DAILY_TOTALS_SQL = """
SELECT
    (SELECT count(*) FROM klines)                                   AS kline_minutes,
    (SELECT count(DISTINCT date_trunc('minute', ts)) FROM trades)   AS trade_minutes,
    (SELECT sum(round(volume * 1000)::BIGINT) FROM klines)          AS kline_volume,
    (SELECT sum(round(quantity * 1000)::BIGINT) FROM trades)        AS trade_volume,
    (SELECT sum(round(taker_buy_volume * 1000)::BIGINT) FROM klines) AS kline_taker_buy,
    (SELECT sum(round(quantity * 1000)::BIGINT) FILTER (WHERE NOT is_buyer_maker) FROM trades) AS trade_taker_buy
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
    return dict(zip(names, cursor.fetchone(), strict=True))


def check_day(symbol: str, day: date, verbose: bool) -> int:
    """Run all checks for one day. Returns the number of failed checks."""
    con = duckdb.connect()
    for dataset, view in [("aggTrades", "trades"), ("klines", "klines")]:
        path = parquet_path(PARQUET_DIR, dataset, symbol, day)
        if not path.exists():
            print(f"{day}  MISSING {path.name} for {dataset}, run data/download.py first")
            return 1
        con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet('{path}')")

    lines: list[str] = []
    failures = 0

    def check(name: str, ok: bool, detail: object) -> None:
        nonlocal failures
        failures += not ok
        lines.append(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    lines.append(f"=== {symbol} {day} summary ===")
    summary = query_one_row(con, SUMMARY_SQL)
    for name, value in summary.items():
        lines.append(f"{name:>24}: {value}")

    lines.append("\n=== integrity checks (number of bad rows) ===")
    params = {"day_start": day, "day_end": day + timedelta(days=1)}
    for name, sql in INTEGRITY_CHECKS.items():
        used = {k: v for k, v in params.items() if f"${k}" in sql}
        (bad,) = query_one_row(con, sql, used).values()
        check(name, bad == 0, bad)
    (fill_gaps,) = query_one_row(con, FILL_ID_GAPS_SQL).values()
    lines.append(f"INFO  gaps in underlying fill ids: {fill_gaps}")

    lines.append("\n=== cross-check against Binance 1m klines ===")
    t = query_one_row(con, DAILY_TOTALS_SQL)
    check("same minutes covered", t["kline_minutes"] == t["trade_minutes"],
          f"{t['kline_minutes']} kline vs {t['trade_minutes']} trade minutes")
    # Daily totals: equal to within one part per million of the day's volume.
    # A dropped trade is caught separately by the agg_trade_id gap check.
    allowed = DAILY_TOLERANCE * t["kline_volume"]
    pairs = [("volume", "kline_volume", "trade_volume"), ("taker-buy volume", "kline_taker_buy", "trade_taker_buy")]
    for label, k, tr in pairs:
        diff = t[k] - t[tr]
        check(f"daily {label} matches klines within 1 ppm", abs(diff) <= allowed,
              f"klines - trades = {diff / 1000:+.3f} BTC (allowed {allowed / 1000:.3f})")

    m = query_one_row(con, PER_MINUTE_SQL)
    shifted_pct = 100 * m["volume_in_wrong_minute"] / (t["kline_volume"] / 1000)
    lines.append(f"INFO  minutes where volume differs: {m['minutes_with_volume_diff']}")
    lines.append(f"INFO  volume landing in a neighbouring minute: {m['volume_in_wrong_minute']} "
                 f"({shifted_pct:.4f}% of the day)")
    check("every per-minute shortfall explained by a boundary-straddling agg trade",
          m["unexplained_minutes"] == 0, f"{m['unexplained_minutes']} unexplained")

    if verbose or failures:
        print("\n".join(lines) + "\n")
    else:
        daily_diff_btc = (t["kline_volume"] - t["trade_volume"]) / 1000
        print(f"{day}  PASS  {summary['n_agg_trades']:>9,} agg trades  "
              f"{summary['volume_base']:>11,.1f} BTC  daily diff {daily_diff_btc:+.3f} BTC  "
              f"fill-id gaps {fill_gaps:>5}  shifted {shifted_pct:.4f}%")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--verbose", action="store_true", help="print every check for every day")
    args = parser.parse_args()

    days = [args.start + timedelta(days=i) for i in range((args.end - args.start).days + 1)]
    failures = sum(check_day(args.symbol, day, args.verbose) for day in days)
    print("\nALL CHECKS PASSED" if failures == 0 else f"\n{failures} CHECK(S) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
