"""Download Binance USD-M futures data and save it as Parquet.

Examples:

    # one day of trades, 1-minute bars and open-interest metrics
    uv run python data/download.py --start 2026-11-26 --end 2026-11-26 --datasets aggTrades klines metrics

    # monthly files: every month that overlaps the date range
    uv run python data/download.py --start 2020-01-01 --end 2026-10-31 --datasets fundingRate klines_1h

Zips are cached in data/raw/ and verified against their SHA-256 checksum;
Parquet files go to data/parquet/<dataset>/<symbol>/<day or month>.parquet.
"""

from __future__ import annotations

import argparse
import urllib.error
from datetime import date
from pathlib import Path

import polars as pl

from perp_research.binance import DATASETS, download_period, period_label, periods

DATA_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--datasets", nargs="+", default=["aggTrades", "klines"], choices=list(DATASETS))
    args = parser.parse_args()

    for name in args.datasets:
        dataset = DATASETS[name]
        for period in periods(dataset.frequency, args.start, args.end):
            label = f"{name} {period_label(dataset, period)}"
            try:
                path = download_period(name, args.symbol, period, DATA_DIR / "raw", DATA_DIR / "parquet")
            except urllib.error.HTTPError as err:
                # Daily files appear about a day later, monthly files after the month ends.
                print(f"{label}: HTTP {err.code}, file not available (yet?)")
                continue
            rows = pl.scan_parquet(path).select(pl.len()).collect().item()
            size_mb = path.stat().st_size / 1e6
            print(f"{label}: {rows:,} rows, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
