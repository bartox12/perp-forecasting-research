"""The leakage detector must pass honest features and catch leaky ones."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from perp_research.leakage import assert_no_lookahead

START = datetime(2026, 1, 1)


@pytest.fixture
def prices() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "ts": [START + timedelta(minutes=i) for i in range(500)],
            "price": 100 + np.cumsum(rng.normal(size=500)),
        }
    )


CUTS = [START + timedelta(minutes=m) for m in (100, 250, 400)]


def honest(df: pl.DataFrame) -> pl.DataFrame:
    ret = pl.col("price").log().diff()
    return df.select("ts", past_ret=ret, past_vol=ret.rolling_std(20))


def uses_next_return(df: pl.DataFrame) -> pl.DataFrame:
    return df.select("ts", next_ret=pl.col("price").log().diff().shift(-1))


def centered_window(df: pl.DataFrame) -> pl.DataFrame:
    return df.select("ts", smooth=pl.col("price").rolling_mean(21, center=True))


def full_sample_zscore(df: pl.DataFrame) -> pl.DataFrame:
    p = pl.col("price")
    return df.select("ts", z=(p - p.mean()) / p.std())


def test_honest_features_pass(prices):
    assert_no_lookahead(honest, prices, CUTS)


@pytest.mark.parametrize("leaky", [uses_next_return, centered_window, full_sample_zscore])
def test_leaky_features_are_caught(prices, leaky):
    with pytest.raises(AssertionError, match="looks into the future"):
        assert_no_lookahead(leaky, prices, CUTS)
