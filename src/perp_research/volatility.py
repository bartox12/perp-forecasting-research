"""Samples for H3: how large will the next price moves be (realized volatility)?

Realized variance over a window = sum of squared 1-second log returns in it.
We forecast its logarithm, which is much closer to normally distributed than
the variance itself.

Samples are taken every 5 minutes (at :00, :05, ...). At each sample time T
the features use 1-second bars up to T; the targets use the bars after T.

Open interest comes from Binance's 5-minute `metrics` snapshots. We do not know
exactly when a snapshot is published, so at time T we only use the snapshot
from 5 minutes earlier.
"""

from __future__ import annotations

import math

import polars as pl

PAST_WINDOWS = {"5m": 300, "30m": 1800, "1h": 3600, "4h": 14400}  # seconds
HORIZONS = {"5m": 300, "1h": 3600}  # seconds
EPS = 1e-12  # keeps log() finite in a window with no price change at all


def add_open_interest(bars: pl.DataFrame, metrics: pl.DataFrame) -> pl.DataFrame:
    """Attach to each 1-second bar the open interest from the snapshot at least 5 minutes old."""
    snapshots = metrics.sort("ts").select(
        ts=pl.col("ts") + pl.duration(minutes=5), open_interest=pl.col("sum_open_interest")
    )
    return bars.sort("ts").join_asof(snapshots, on="ts", strategy="backward")


def on_grid(df: pl.DataFrame) -> pl.DataFrame:
    """Keep only the rows at whole 5-minute marks."""
    ts = pl.col("ts")
    return df.filter((ts.dt.second() == 0) & (ts.dt.minute() % 5 == 0))


def make_features(frame: pl.DataFrame) -> pl.DataFrame:
    """Features known at each 5-minute mark T. Input: 1-second bars with open_interest."""
    r2 = pl.col("price").log().diff() ** 2
    volume = pl.col("buy_volume") + pl.col("sell_volume")
    buy_5m, sell_5m = pl.col("buy_volume").rolling_sum(300), pl.col("sell_volume").rolling_sum(300)
    seconds_of_day = pl.col("ts").dt.hour() * 3600 + pl.col("ts").dt.minute() * 60 + pl.col("ts").dt.second()
    angle = 2 * math.pi * seconds_of_day / 86_400
    features = frame.select(
        "ts",
        *[(r2.rolling_sum(k) + EPS).log().alias(f"log_rv_past_{name}") for name, k in PAST_WINDOWS.items()],
        log_volume_5m=volume.rolling_sum(300).log1p(),
        log_volume_1h=volume.rolling_sum(3600).log1p(),
        abs_imbalance_5m=((buy_5m - sell_5m) / (buy_5m + sell_5m)).abs().fill_nan(0.0),
        oi_change_1h=(pl.col("open_interest") / pl.col("open_interest").shift(3600)).log(),
        tod_sin=angle.sin(),  # time of day as a point on a circle, so 23:55 is close to 00:00
        tod_cos=angle.cos(),
        weekend=(pl.col("ts").dt.weekday() >= 6).cast(pl.Float64),
    )
    return on_grid(features)


def feature_names() -> list[str]:
    return [
        *[f"log_rv_past_{name}" for name in PAST_WINDOWS],
        "log_volume_5m", "log_volume_1h", "abs_imbalance_5m", "oi_change_1h", "tod_sin", "tod_cos", "weekend",
    ]


def make_outcomes(frame: pl.DataFrame) -> pl.DataFrame:
    """Log realized variance and log return over the next 5 minutes and the next hour."""
    log_price = pl.col("price").log()
    r2 = log_price.diff() ** 2
    columns = []
    for name, h in HORIZONS.items():
        # rolling_sum(h) at row T+h covers rows T+1..T+h; shift(-h) moves it back to row T.
        columns.append((r2.rolling_sum(h).shift(-h) + EPS).log().alias(f"target_{name}"))
        columns.append((log_price.shift(-h) - log_price).alias(f"return_{name}"))
    return on_grid(frame.select("ts", *columns))
