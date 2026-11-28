"""Download and parse Binance USD-M futures public data from data.binance.vision.

Each daily file is a zip with one CSV inside, plus a `.CHECKSUM` file holding
its SHA-256 hash. We download both, check the hash, parse the CSV with fixed
column names and types, and save the result as Parquet.

All timestamps are UTC. Parquet files store them as naive datetimes (no time
zone attached), which keeps DuckDB and Polars queries simple.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import polars as pl

BASE_URL = "https://data.binance.vision/data/futures/um/daily"

# Column names and types for each dataset. Recent files start with a header
# row and older ones do not, so we never rely on the header for names.
SCHEMAS: dict[str, dict[str, pl.DataType]] = {
    "aggTrades": {
        "agg_trade_id": pl.Int64,
        "price": pl.Float64,
        "quantity": pl.Float64,  # in BTC for BTCUSDT
        "first_trade_id": pl.Int64,
        "last_trade_id": pl.Int64,
        "transact_time": pl.Int64,  # epoch time of the trade
        "is_buyer_maker": pl.String,  # "true"/"false", cast to bool below
    },
    "klines": {
        "open_time": pl.Int64,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "volume": pl.Float64,
        "close_time": pl.Int64,
        "quote_volume": pl.Float64,
        "count": pl.Int64,  # number of individual trades in the bar
        "taker_buy_volume": pl.Float64,
        "taker_buy_quote_volume": pl.Float64,
        "ignore": pl.String,
    },
}

# The epoch column that becomes the `ts` datetime column in each dataset.
TIME_COLUMN = {"aggTrades": "transact_time", "klines": "open_time"}


def daily_url(dataset: str, symbol: str, day: date, interval: str = "1m") -> str:
    """Build the URL of one daily zip file."""
    if dataset == "aggTrades":
        return f"{BASE_URL}/aggTrades/{symbol}/{symbol}-aggTrades-{day:%Y-%m-%d}.zip"
    if dataset == "klines":
        return f"{BASE_URL}/klines/{symbol}/{interval}/{symbol}-{interval}-{day:%Y-%m-%d}.zip"
    raise ValueError(f"unknown dataset: {dataset}")


def fetch(url: str, timeout: float = 120.0) -> bytes:
    """Download a URL and return its raw bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": "perp-forecasting-research"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def verify_sha256(payload: bytes, checksum_text: str) -> None:
    """Raise if the payload's SHA-256 does not match the `.CHECKSUM` file.

    A `.CHECKSUM` file looks like: "<64 hex chars>  BTCUSDT-aggTrades-2026-11-26.zip".
    """
    expected = checksum_text.split()[0].lower()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f"checksum mismatch: expected {expected}, got {actual}")


def download_zip(url: str, cache_dir: Path) -> bytes:
    """Return the verified zip bytes, downloading them only if not cached yet."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / url.rsplit("/", 1)[-1]
    checksum_path = zip_path.with_name(zip_path.name + ".CHECKSUM")

    if not (zip_path.exists() and checksum_path.exists()):
        checksum_path.write_text(fetch(url + ".CHECKSUM").decode())
        zip_path.write_bytes(fetch(url))

    payload = zip_path.read_bytes()
    verify_sha256(payload, checksum_path.read_text())
    return payload


def _has_header(first_line: bytes) -> bool:
    """A data row starts with a digit; a header row starts with a column name."""
    return not first_line[:1].isdigit()


def epoch_unit(values: pl.Series) -> str:
    """Guess whether epoch integers are milliseconds or microseconds.

    Binance futures files use milliseconds (about 1.7e12 in 2026), but Binance
    switched spot files to microseconds (about 1.7e15) in 2025. Checking the
    magnitude means a silent format change cannot shift every timestamp.
    """
    return "us" if values.max() > 10**14 else "ms"


def parse_zip(payload: bytes, dataset: str) -> pl.DataFrame:
    """Read the single CSV inside a daily zip into a typed DataFrame."""
    schema = SCHEMAS[dataset]
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        (csv_name,) = archive.namelist()  # fails loudly if there is not exactly one file
        raw = archive.read(csv_name)

    df = pl.read_csv(
        io.BytesIO(raw),
        has_header=False,
        skip_rows=1 if _has_header(raw) else 0,
        schema=schema,
    )

    time_col = TIME_COLUMN[dataset]
    df = df.with_columns(
        ts=pl.from_epoch(time_col, time_unit=epoch_unit(df[time_col])).dt.cast_time_unit("us")
    )

    if dataset == "aggTrades":
        # is_buyer_maker = true means the buyer's order was resting in the book,
        # so the seller crossed the spread: the aggressor (taker) was a SELLER.
        df = df.with_columns(pl.col("is_buyer_maker").str.to_lowercase() == "true")
    if dataset == "klines":
        df = df.drop("ignore")
    return df


def parquet_path(root: Path, dataset: str, symbol: str, day: date) -> Path:
    """Where one day of one dataset lives, e.g. data/parquet/aggTrades/BTCUSDT/2026-11-26.parquet."""
    return root / dataset / symbol / f"{day:%Y-%m-%d}.parquet"


def download_day(
    dataset: str, symbol: str, day: date, raw_dir: Path, parquet_dir: Path
) -> Path:
    """Download, verify and convert one day of one dataset. Returns the Parquet path."""
    url = daily_url(dataset, symbol, day)
    df = parse_zip(download_zip(url, raw_dir / dataset / symbol), dataset)
    out = parquet_path(parquet_dir, dataset, symbol, day)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    return out
