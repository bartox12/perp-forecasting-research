"""H1 sample construction: features must not look ahead, outcomes must line up."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from perp_research.funding import build_samples, make_features
from perp_research.leakage import assert_no_lookahead

START = datetime(2024, 1, 1)


def fake_base(n: int = 60) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "ts": [START + timedelta(hours=8 * i) for i in range(n)],
            "funding": rng.normal(1e-4, 5e-5, n),
            "price": 50_000 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
        }
    )


def test_features_do_not_look_ahead():
    base = fake_base()
    assert_no_lookahead(make_features, base, [START + timedelta(hours=8 * k) for k in (10, 30, 50)])


def test_target_is_the_next_return_and_next_funding():
    base = fake_base()
    s = build_samples(base)
    row = s.filter(pl.col("ts") == START + timedelta(hours=8 * 20)).row(0, named=True)
    p, f = base["price"].to_numpy(), base["funding"].to_numpy()
    assert np.isclose(row["target"], np.log(p[21] / p[20]))
    assert np.isclose(row["past_return"], np.log(p[20] / p[19]))
    assert row["next_funding"] == f[21]
    assert row["label_end"] == START + timedelta(hours=8 * 21)


def test_rows_with_missing_history_or_future_are_dropped():
    s = build_samples(fake_base(60))
    assert s["ts"].min() == START + timedelta(hours=8 * 8)  # 9-event mean needs 8 earlier events
    assert s["ts"].max() == START + timedelta(hours=8 * 58)  # last event has no next return
