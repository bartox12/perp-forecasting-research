"""Download daily Binance USD-M futures data and save it as Parquet.

Example (one day of BTCUSDT trades and 1-minute bars):

    uv run python data/download.py --symbol BTCUSDT --start 2026-11-26 --end 2026-11-26

Zips are cached in data/raw/ and verified against their SHA-256 checksum;
Parquet files go to data/parquet/<dataset>/<symbol>/<date>.parquet.
"""

from __future__ import annotations

import argparse
import urllib.error
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from perp_research.binance import download_day

DATA_DIR = Path(__file__).resolve().parent


def days_between(start: date, end: date) -> list[date]:
    """All days from start to end, both included."""
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--datasets", nargs="+", default=["aggTrades", "klines"])
    args = parser.parse_args()

    for day in days_between(args.start, args.end):
        for dataset in args.datasets:
            try:
                path = download_day(
                    dataset, args.symbol, day, DATA_DIR / "raw", DATA_DIR / "parquet"
                )
            except urllib.error.HTTPError as err:
                # Binance publishes a day's file roughly one day later.
                print(f"{day} {dataset}: HTTP {err.code}, file not available (yet?)")
                continue
            rows = pl.scan_parquet(path).select(pl.len()).collect().item()
            size_mb = path.stat().st_size / 1e6
            print(f"{day} {dataset}: {rows:,} rows, {size_mb:.1f} MB -> {path.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
