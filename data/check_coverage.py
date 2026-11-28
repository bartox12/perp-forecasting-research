"""Check the slower datasets (funding rate, 1h klines, 5-minute metrics) for gaps and oddities.

    uv run python data/check_coverage.py

DuckDB reads every Parquet file of a dataset at once through a glob pattern
like data/parquet/fundingRate/BTCUSDT/*.parquet, so there is no loop over files.

Each CHECK query returns the number of bad rows (0 = pass). INFO queries are
reported, not judged. Exits with code 1 if any CHECK fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

PARQUET_DIR = Path(__file__).resolve().parent / "parquet"

# dataset name -> list of (kind, description, SQL returning one value). `t` is the dataset's table.
CHECKS: dict[str, list[tuple[str, str, str]]] = {
    "fundingRate": [
        ("INFO", "funding events", "SELECT count(*) FROM t"),
        ("INFO", "first / last event", "SELECT min(ts) || '  ->  ' || max(ts) FROM t"),
        ("INFO", "interval lengths seen (hours: count)",
         "SELECT string_agg(h || 'h: ' || n, ', ') FROM "
         "(SELECT funding_interval_hours AS h, count(*) AS n FROM t GROUP BY 1 ORDER BY 1)"),
        ("INFO", "max distance of event time from a whole hour (ms)",
         "SELECT max(least(epoch_ms(ts) % 3600000, 3600000 - epoch_ms(ts) % 3600000)) FROM t"),
        ("INFO", "funding rate min / mean / max (%)",
         "SELECT round(100*min(last_funding_rate), 4) || ' / ' || round(100*avg(last_funding_rate), 4)"
         " || ' / ' || round(100*max(last_funding_rate), 4) FROM t"),
        ("INFO", "share of events with positive funding (longs pay shorts)",
         "SELECT round(avg((last_funding_rate > 0)::INT), 3) FROM t"),
        ("CHECK", "duplicate events", "SELECT count(*) - count(DISTINCT ts) FROM t"),
        ("CHECK", "gap to previous event differs from funding_interval_hours",
         "SELECT count(*) FROM (SELECT funding_interval_hours AS h, "
         "round((epoch_ms(ts) - epoch_ms(lag(ts) OVER (ORDER BY ts))) / 3600000) AS gap FROM t) "
         "WHERE gap IS NOT NULL AND gap <> h"),
    ],
    "klines_1h": [
        ("INFO", "hourly bars", "SELECT count(*) FROM t"),
        ("INFO", "first / last bar", "SELECT min(ts) || '  ->  ' || max(ts) FROM t"),
        ("CHECK", "duplicate bars", "SELECT count(*) - count(DISTINCT ts) FROM t"),
        ("CHECK", "missing hours between bars",
         "SELECT coalesce(sum(gap - 1), 0)::BIGINT FROM (SELECT (epoch_ms(ts) - epoch_ms(lag(ts) OVER (ORDER BY ts)))"
         " / 3600000 AS gap FROM t) WHERE gap > 1"),
        ("CHECK", "bars with high < low or close outside [low, high]",
         "SELECT count(*) FROM t WHERE high < low OR close > high OR close < low"),
    ],
    "metrics": [
        ("INFO", "5-minute snapshots", "SELECT count(*) FROM t"),
        ("INFO", "first / last snapshot", "SELECT min(ts) || '  ->  ' || max(ts) FROM t"),
        ("INFO", "days with fewer than 288 snapshots",
         "SELECT count(*) FROM (SELECT ts::DATE AS d, count(*) AS n FROM t GROUP BY 1) WHERE n < 288"),
        ("INFO", "open interest min / max (BTC)",
         "SELECT round(min(sum_open_interest)) || ' / ' || round(max(sum_open_interest)) FROM t"),
        ("CHECK", "duplicate snapshots", "SELECT count(*) - count(DISTINCT ts) FROM t"),
        ("CHECK", "snapshots not on a 5-minute grid", "SELECT count(*) FROM t WHERE epoch(ts)::BIGINT % 300 <> 0"),
        ("CHECK", "missing 5-minute snapshots",
         "SELECT coalesce(sum(gap - 1), 0)::BIGINT FROM (SELECT (epoch(ts) - epoch(lag(ts) OVER (ORDER BY ts)))"
         " / 300 AS gap FROM t) WHERE gap > 1"),
        ("CHECK", "non-positive open interest", "SELECT count(*) FROM t WHERE sum_open_interest <= 0"),
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--symbol", default="BTCUSDT")
    args = parser.parse_args()

    failures = 0
    for name, checks in CHECKS.items():
        folder = PARQUET_DIR / name / args.symbol
        print(f"\n=== {name} ===")
        if not any(folder.glob("*.parquet")):
            print(f"SKIP  no files in {folder}")
            continue
        con = duckdb.connect()
        con.execute(f"CREATE VIEW t AS SELECT * FROM read_parquet('{folder}/*.parquet')")
        for kind, description, sql in checks:
            (value,) = con.execute(sql).fetchone()
            if kind == "INFO":
                print(f"INFO  {description}: {value}")
            else:
                failures += value > 0
                print(f"{'PASS' if value == 0 else 'FAIL'}  {description}: {value}")

    print("\nALL CHECKS PASSED" if failures == 0 else f"\n{failures} CHECK(S) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
