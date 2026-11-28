"""Samples for H1: does the funding rate predict the return over the next 8 hours?

One sample per funding event (00:00, 08:00, 16:00 UTC). At each event we know
the funding rate just settled and past prices; we forecast the log return
from now until the next event.

Features and outcomes are built by separate functions on purpose: features may
only look back, outcomes look forward by definition. The leakage test in
tests/test_funding.py checks the feature function.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

FEATURES = ["funding", "funding_mean_1d", "funding_mean_3d", "past_return"]


def load_base(parquet_dir: Path, symbol: str = "BTCUSDT") -> pl.DataFrame:
    """One row per funding event: time, funding rate, and the price at that time.

    The price is the open of the 1-hour bar starting at the event, i.e. the
    first trade price after funding settles. Event times are a few ms after
    the hour, so we round them down to the hour to match the bars.
    """
    funding = pl.read_parquet(parquet_dir / "fundingRate" / symbol / "*.parquet").select(
        ts=pl.col("ts").dt.truncate("1h"), funding=pl.col("last_funding_rate")
    )
    hourly = pl.read_parquet(parquet_dir / "klines_1h" / symbol / "*.parquet").select("ts", price="open")
    return funding.join(hourly, on="ts", how="left").sort("ts")


def make_features(base: pl.DataFrame) -> pl.DataFrame:
    """Everything known at the event: current and recent funding, return over the last 8 h."""
    f = pl.col("funding")
    return base.select(
        "ts",
        funding=f,
        funding_mean_1d=f.rolling_mean(3),  # last 3 events = 24 h
        funding_mean_3d=f.rolling_mean(9),  # last 9 events = 72 h
        past_return=pl.col("price").log().diff(),  # log return since the previous event
    )


def make_outcomes(base: pl.DataFrame) -> pl.DataFrame:
    """What happens after the event: next 8 h log return and the funding paid at the next event."""
    return base.select(
        "ts",
        label_end=pl.col("ts").shift(-1),
        target=pl.col("price").log().diff().shift(-1),  # log(price at next event / price now)
        next_funding=pl.col("funding").shift(-1),  # paid by longs (if > 0) at the end of the holding period
    )


def build_samples(base: pl.DataFrame) -> pl.DataFrame:
    """Features and outcomes side by side; rows with any missing value dropped."""
    return make_features(base).join(make_outcomes(base), on="ts").drop_nulls()
