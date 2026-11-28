"""H2 bars and features: correct second labels, no look-ahead."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import polars as pl

from perp_research.flow import make_features, make_outcomes, trades_to_bars
from perp_research.leakage import assert_no_lookahead

DAY = date(2026, 11, 26)
T0 = datetime(2026, 11, 26)


def trades(rows: list[tuple[float, float, float, bool]]) -> pl.LazyFrame:
    """rows: (seconds after midnight, price, quantity, is_buyer_maker)."""
    return pl.LazyFrame(
        {
            "ts": [T0 + timedelta(seconds=s) for s, *_ in rows],
            "price": [r[1] for r in rows],
            "quantity": [r[2] for r in rows],
            "is_buyer_maker": [r[3] for r in rows],
        }
    ).with_columns(pl.col("ts").dt.cast_time_unit("us"))


def test_bar_labeled_by_end_time_and_sides_split():
    bars = trades_to_bars(
        trades([(0.2, 100.0, 1.0, False), (0.9, 101.0, 3.0, True), (1.0, 102.0, 2.0, False)]), DAY
    )
    first = bars.row(0, named=True)
    assert first["ts"] == T0 + timedelta(seconds=1)  # holds trades in [0s, 1s)
    assert first["price"] == 101.0  # last trade before 1s
    assert (first["buy_volume"], first["sell_volume"], first["n_trades"]) == (1.0, 3.0, 2)
    second = bars.row(1, named=True)  # the trade at exactly 1.0s belongs to [1s, 2s)
    assert (second["price"], second["buy_volume"]) == (102.0, 2.0)


def test_full_grid_without_gaps():
    bars = trades_to_bars(trades([(5.5, 100.0, 1.0, False)]), DAY)
    assert bars.height == 86_400
    assert bars["buy_volume"].sum() == 1.0
    assert bars["ts"].diff().drop_nulls().unique().to_list() == [timedelta(seconds=1)]


def fake_bars(n: int = 900) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "ts": [T0 + timedelta(seconds=i + 1) for i in range(n)],
            "price": 60_000 * np.exp(np.cumsum(rng.normal(0, 1e-4, n))),
            "buy_volume": rng.exponential(1.0, n),
            "sell_volume": rng.exponential(1.0, n),
        }
    )


def test_features_do_not_look_ahead():
    assert_no_lookahead(make_features, fake_bars(), [T0 + timedelta(seconds=s) for s in (301, 500, 777)])


def test_imbalance_and_targets():
    bars = fake_bars()
    f = make_features(bars).row(400, named=True)
    b, s = bars["buy_volume"].to_numpy(), bars["sell_volume"].to_numpy()
    assert np.isclose(f["imbalance_10s"], (b[391:401].sum() - s[391:401].sum()) / (b[391:401].sum() + s[391:401].sum()))
    o = make_outcomes(bars).row(400, named=True)
    p = bars["price"].to_numpy()
    assert np.isclose(o["target_60s"], np.log(p[460] / p[400]))
