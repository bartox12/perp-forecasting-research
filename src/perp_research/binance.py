"""Download and parse Binance USD-M futures public data from data.binance.vision.

Each file is a zip with one CSV inside, plus a `.CHECKSUM` file holding its
SHA-256 hash. We download both, check the hash, parse the CSV with fixed
column names and types, and save the result as Parquet.

Some datasets come as one file per day, others as one file per month.

All timestamps are UTC. Parquet files store them as naive datetimes (no time
zone attached) in a column called `ts`, which keeps DuckDB and Polars simple.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import polars as pl

BASE_URL = "https://data.binance.vision/data/futures/um"

KLINE_SCHEMA = {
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
}


@dataclass(frozen=True)
class Dataset:
    """Where a dataset lives on data.binance.vision and how to read it."""

    kind: str  # folder name on the website, e.g. "aggTrades"
    frequency: str  # "daily" or "monthly": one file per day or per month
    schema: dict[str, pl.DataType]  # column names and types, in file order
    time_column: str  # column that becomes the `ts` datetime
    interval: str | None = None  # bar length, only for klines


DATASETS: dict[str, Dataset] = {
    # Every trade; fills of one taker order at one price are merged into one row.
    "aggTrades": Dataset(
        kind="aggTrades",
        frequency="daily",
        schema={
            "agg_trade_id": pl.Int64,
            "price": pl.Float64,
            "quantity": pl.Float64,  # in BTC for BTCUSDT
            "first_trade_id": pl.Int64,
            "last_trade_id": pl.Int64,
            "transact_time": pl.Int64,  # epoch time of the trade
            "is_buyer_maker": pl.String,  # "true"/"false", cast to bool below
        },
        time_column="transact_time",
    ),
    # 1-minute bars, used to cross-check aggTrades.
    "klines": Dataset("klines", "daily", KLINE_SCHEMA, "open_time", interval="1m"),
    # 1-hour bars over years, for the funding-rate experiment.
    "klines_1h": Dataset("klines", "monthly", KLINE_SCHEMA, "open_time", interval="1h"),
    # Funding rate paid between longs and shorts, usually every 8 hours.
    "fundingRate": Dataset(
        kind="fundingRate",
        frequency="monthly",
        schema={
            "calc_time": pl.Int64,  # epoch time of the funding event
            "funding_interval_hours": pl.Int64,
            "last_funding_rate": pl.Float64,  # 0.0001 = 0.01% per interval
        },
        time_column="calc_time",
    ),
    # 5-minute snapshots: open interest and long/short ratios.
    "metrics": Dataset(
        kind="metrics",
        frequency="daily",
        schema={
            "create_time": pl.String,  # "2026-11-26 00:05:00"
            "symbol": pl.String,
            "sum_open_interest": pl.Float64,  # open positions, in BTC
            "sum_open_interest_value": pl.Float64,  # the same in USDT
            "count_toptrader_long_short_ratio": pl.Float64,
            "sum_toptrader_long_short_ratio": pl.Float64,
            "count_long_short_ratio": pl.Float64,
            "sum_taker_long_short_vol_ratio": pl.Float64,
        },
        time_column="create_time",
    ),
}


def period_label(dataset: Dataset, period: date) -> str:
    """'2026-11-26' for daily files, '2026-11' for monthly files."""
    return f"{period:%Y-%m-%d}" if dataset.frequency == "daily" else f"{period:%Y-%m}"


def periods(frequency: str, start: date, end: date) -> list[date]:
    """Days from start to end, or the first day of every month they overlap. Both ends included."""
    if frequency == "daily":
        return [start + timedelta(days=i) for i in range((end - start).days + 1)]
    months, current = [], start.replace(day=1)
    while current <= end:
        months.append(current)
        current = (current + timedelta(days=32)).replace(day=1)  # jump into next month, go to day 1
    return months


def file_url(name: str, symbol: str, period: date) -> str:
    """Build the URL of one zip file, e.g. .../daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2026-11-26.zip."""
    ds = DATASETS[name]
    folder = f"{BASE_URL}/{ds.frequency}/{ds.kind}/{symbol}"
    if ds.interval:
        folder += f"/{ds.interval}"
    return f"{folder}/{symbol}-{ds.interval or ds.kind}-{period_label(ds, period)}.zip"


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


def read_header(raw: bytes) -> list[str] | None:
    """Column names from the first line, or None if the file has no header row.

    A data row starts with a digit (an id or a timestamp); a header row starts
    with a column name. Recent files have a header, older ones do not.
    """
    first_line = raw.split(b"\n", 1)[0].decode().strip()
    if first_line[:1].isdigit():
        return None
    return [name.strip() for name in first_line.split(",")]


def epoch_unit(values: pl.Series) -> str:
    """Guess whether epoch integers are milliseconds or microseconds.

    Binance futures files use milliseconds (about 1.8e12 in 2026), but Binance
    switched spot files to microseconds (about 1.8e15) in 2025. Checking the
    magnitude means a silent format change cannot shift every timestamp.
    """
    return "us" if values.max() > 10**14 else "ms"


def parse_zip(payload: bytes, name: str) -> pl.DataFrame:
    """Read the single CSV inside a zip into a typed DataFrame with a `ts` column."""
    ds = DATASETS[name]
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        (csv_name,) = archive.namelist()  # fails loudly if there is not exactly one file
        raw = archive.read(csv_name)

    header = read_header(raw)
    if header is not None and header != list(ds.schema):
        # We never saw this file format before: stop instead of mislabeling columns.
        raise ValueError(f"{csv_name}: unexpected columns {header}, expected {list(ds.schema)}")

    df = pl.read_csv(
        io.BytesIO(raw),
        has_header=False,
        skip_rows=0 if header is None else 1,
        schema=ds.schema,
    )

    time = pl.col(ds.time_column)
    if ds.schema[ds.time_column] == pl.String:
        ts = time.str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us")
    else:
        ts = pl.from_epoch(time, time_unit=epoch_unit(df[ds.time_column])).dt.cast_time_unit("us")
    df = df.with_columns(ts=ts)

    if name == "aggTrades":
        # is_buyer_maker = true means the buyer's order was resting in the book,
        # so the seller crossed the spread: the aggressor (taker) was a SELLER.
        df = df.with_columns(pl.col("is_buyer_maker").str.to_lowercase() == "true")
    if "ignore" in df.columns:
        df = df.drop("ignore")
    return df


def parquet_path(root: Path, name: str, symbol: str, period: date) -> Path:
    """Where one file lives, e.g. data/parquet/aggTrades/BTCUSDT/2026-11-26.parquet."""
    return root / name / symbol / f"{period_label(DATASETS[name], period)}.parquet"


def download_period(name: str, symbol: str, period: date, raw_dir: Path, parquet_dir: Path) -> Path:
    """Download, verify and convert one day or month of one dataset. Returns the Parquet path."""
    url = file_url(name, symbol, period)
    df = parse_zip(download_zip(url, raw_dir / name / symbol), name)
    out = parquet_path(parquet_dir, name, symbol, period)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    return out
