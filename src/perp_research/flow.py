"""Samples for H2: does trade-flow imbalance predict returns over seconds to minutes?

Pipeline:
1. `trades_to_bars`: aggregate each day of aggTrades to 1-second bars.
   A bar labeled T holds the trades with T - 1s <= ts < T, so everything in
   it is known at time T. Its price is the last trade price before T.
2. `make_features`: at each second T, the buy/sell imbalance and the price
   change over the last 1, 10, 60 and 300 seconds.
3. `make_outcomes`: log return from T to T + h for several horizons h.

Imbalance over a window = (taker buy volume - taker sell volume) / total volume,
between -1 (only aggressive sells) and +1 (only aggressive buys).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

WINDOWS = (1, 10, 60, 300)  # seconds of history in the features
HORIZONS = (1, 10, 60, 300)  # seconds ahead in the target


def trades_to_bars(trades: pl.LazyFrame, day: date) -> pl.DataFrame:
    """One row per second of `day`, labeled by the bar's END time, with no gaps."""
    taker_buy = ~pl.col("is_buyer_maker")  # buyer was the aggressor
    bars = (
        trades.select("ts", "price", "quantity", taker_buy=taker_buy)
        .sort("ts")
        .group_by_dynamic("ts", every="1s", closed="left", label="right")
        .agg(
            price=pl.col("price").last(),
            buy_volume=pl.col("quantity").filter(pl.col("taker_buy")).sum(),
            sell_volume=pl.col("quantity").filter(~pl.col("taker_buy")).sum(),
            n_trades=pl.len(),
        )
        .collect()
    )
    start = datetime(day.year, day.month, day.day) + timedelta(seconds=1)
    grid = pl.DataFrame({"ts": pl.datetime_range(start, start + timedelta(days=1, seconds=-1), "1s", eager=True)})
    grid = grid.with_columns(pl.col("ts").dt.cast_time_unit("us"))
    # Seconds without trades: zero volume; price is filled forward later, across days.
    return grid.join(bars, on="ts", how="left").with_columns(
        pl.col("buy_volume", "sell_volume").fill_null(0.0), pl.col("n_trades").fill_null(0).cast(pl.UInt32)
    )


def build_bars(parquet_dir: Path, symbol: str, days: list[date]) -> pl.DataFrame:
    """1-second bars for several days. Reads one day at a time to keep memory low."""
    frames = []
    for day in days:
        path = parquet_dir / "aggTrades" / symbol / f"{day:%Y-%m-%d}.parquet"
        frames.append(trades_to_bars(pl.scan_parquet(path), day))
    return pl.concat(frames).sort("ts").with_columns(pl.col("price").forward_fill())


def make_features(bars: pl.DataFrame) -> pl.DataFrame:
    """Order-flow and price features known at each second T (uses rows up to and including T)."""
    log_price = pl.col("price").log()
    columns = []
    for k in WINDOWS:
        buy = pl.col("buy_volume").rolling_sum(k)
        sell = pl.col("sell_volume").rolling_sum(k)
        total = buy + sell
        columns.append(pl.when(total > 0).then((buy - sell) / total).otherwise(0.0).alias(f"imbalance_{k}s"))
        columns.append(log_price.diff(k).alias(f"past_return_{k}s"))
    total_60 = (pl.col("buy_volume") + pl.col("sell_volume")).rolling_sum(60)
    columns.append(total_60.log1p().alias("log_volume_60s"))
    return bars.select("ts", *columns)


def feature_names() -> list[str]:
    names = [f"{kind}_{k}s" for k in WINDOWS for kind in ("imbalance", "past_return")]
    return [*names, "log_volume_60s"]


def make_outcomes(bars: pl.DataFrame) -> pl.DataFrame:
    """Forward log returns over each horizon (these look into the future by design)."""
    log_price = pl.col("price").log()
    return bars.select(
        "ts", *[(log_price.shift(-h) - log_price).alias(f"target_{h}s") for h in HORIZONS]
    )
