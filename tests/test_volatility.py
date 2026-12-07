"""H3 samples: grid, no look-ahead, targets cover exactly the next window, lagged open interest."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from perp_research.leakage import assert_no_lookahead
from perp_research.volatility import add_open_interest, make_features, make_outcomes

T0 = datetime(2026, 11, 2)  # a Monday
N = 6 * 3600  # six hours of 1-second bars


def fake_frame() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    bars = pl.DataFrame(
        {
            "ts": [T0 + timedelta(seconds=i + 1) for i in range(N)],
            "price": 60_000 * np.exp(np.cumsum(rng.normal(0, 1e-4, N))),
            "buy_volume": rng.exponential(1.0, N),
            "sell_volume": rng.exponential(1.0, N),
        }
    )
    n_snapshots = N // 300 + 1
    metrics = pl.DataFrame({
        "ts": [T0 + timedelta(minutes=5 * i) for i in range(n_snapshots)],
        "sum_open_interest": 9e4 + np.arange(float(n_snapshots)),
    })
    return add_open_interest(bars, metrics)


def test_features_do_not_look_ahead():
    frame = fake_frame()
    assert_no_lookahead(make_features, frame, [T0 + timedelta(hours=h) for h in (4.5, 5, 5.75)])


def test_samples_every_five_minutes():
    f = make_features(fake_frame())
    assert f["ts"].diff().drop_nulls().unique().to_list() == [timedelta(minutes=5)]


def test_target_is_variance_of_the_next_window():
    frame = fake_frame()
    T = T0 + timedelta(hours=2)
    row = make_outcomes(frame).filter(pl.col("ts") == T).row(0, named=True)
    i = frame["ts"].to_list().index(T)
    r = np.diff(np.log(frame["price"].to_numpy()))  # r[j] = return from row j to row j+1
    assert np.isclose(row["target_5m"], np.log(np.sum(r[i : i + 300] ** 2) + 1e-12))
    past = make_features(frame).filter(pl.col("ts") == T).row(0, named=True)
    assert np.isclose(past["log_rv_past_5m"], np.log(np.sum(r[i - 300 : i] ** 2) + 1e-12))


def test_open_interest_is_at_least_five_minutes_old():
    frame = fake_frame()
    at = frame.filter(pl.col("ts") == T0 + timedelta(minutes=12)).row(0, named=True)
    # snapshots at 0, 5, 10 min; at 12 min only the 5-min snapshot (index 1) is old enough
    assert at["open_interest"] == 9e4 + 1
