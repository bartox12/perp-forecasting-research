"""Tests for baselines, cost model and metrics, on small hand-checkable examples."""

from __future__ import annotations

import numpy as np
import pytest

from perp_research import baselines
from perp_research.costs import CostModel, half_spread_bps, strategy_returns
from perp_research.metrics import hit_rate, oos_r2, sharpe

TRAIN, TEST = np.arange(0, 6), np.arange(6, 9)
Y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])


def test_zero_and_mean():
    assert baselines.zero(Y, TRAIN, TEST).tolist() == [0, 0, 0]
    assert baselines.train_mean(Y, TRAIN, TEST).tolist() == [3.5, 3.5, 3.5]


def test_last_value_uses_only_known_targets():
    assert baselines.last_value(Y, TRAIN, TEST).tolist() == [6, 7, 8]
    assert baselines.last_value(Y, TRAIN, TEST, lag=3).tolist() == [4, 5, 6]


def test_ar1_recovers_a_known_process():
    rng = np.random.default_rng(1)
    y = np.zeros(5000)
    for t in range(1, len(y)):
        y[t] = 0.1 + 0.6 * y[t - 1] + rng.normal(scale=0.1)
    train, test = np.arange(0, 4000), np.arange(4000, 5000)
    pred = baselines.autoregressive(y, train, test, p=1)
    np.testing.assert_allclose(pred, 0.1 + 0.6 * y[test - 1], atol=0.02)


def test_ar_never_uses_the_value_it_forecasts():
    y = Y.copy()
    before = baselines.autoregressive(y, TRAIN, TEST, p=2)
    y[TEST] = 1e6  # change the future targets: forecasts must not move
    after = baselines.autoregressive(y, TRAIN, TEST, p=2)
    np.testing.assert_array_equal(before[:1], after[:1])  # first test row only sees training values


def test_costs_charged_on_position_changes():
    position = np.array([1, 1, -1, 0])
    ret = np.array([0.01, 0.0, -0.02, 0.05])
    r = strategy_returns(position, ret, CostModel(taker_fee_bps=5, half_spread_bps=1, slippage_bps=0))
    assert r.turnover.tolist() == [1, 0, 2, 1]
    np.testing.assert_allclose(r.gross, [0.01, 0.0, 0.02, 0.0])
    np.testing.assert_allclose(r.trading_cost, np.array([1, 0, 2, 1]) * 6e-4)
    np.testing.assert_allclose(r.net, r.gross - r.trading_cost)


def test_long_pays_positive_funding_short_receives_it():
    r = strategy_returns(np.array([1, -1]), np.zeros(2), CostModel(taker_fee_bps=0), np.array([1e-4, 1e-4]))
    np.testing.assert_allclose(r.funding, [-1e-4, 1e-4])


def test_half_spread_of_one_tick():
    assert half_spread_bps(0.1, 50_000) == pytest.approx(0.01)


def test_metrics():
    y = np.array([1.0, -1.0, 2.0, -2.0])
    assert oos_r2(y, y, np.zeros(4)) == 1.0
    assert oos_r2(y, np.zeros(4), np.zeros(4)) == 0.0
    assert hit_rate(y, np.array([1.0, 1.0, 1.0, -1.0])) == 0.75
    assert sharpe(np.array([0.01, 0.03, 0.01, 0.03]), periods_per_year=4) == pytest.approx(0.02 / np.std([0.01, 0.03, 0.01, 0.03], ddof=1) * 2)


def test_qlike_is_zero_for_perfect_forecast_and_asymmetric():
    from perp_research.metrics import qlike

    rv = np.array([1.0, 2.0])
    np.testing.assert_allclose(qlike(rv, rv), [0.0, 0.0])
    assert qlike(np.array([2.0]), np.array([1.0]))[0] > qlike(np.array([1.0]), np.array([2.0]))[0]


def test_diebold_mariano_detects_a_clearly_better_model():
    from perp_research.metrics import diebold_mariano

    rng = np.random.default_rng(0)
    worse = rng.normal(1.0, 0.1, 2000)
    better = worse - 0.05 + rng.normal(0, 0.05, 2000)
    t, p = diebold_mariano(better, worse, lags=5)
    assert t < -10 and p < 1e-6
    t_same, p_same = diebold_mariano(worse, worse + rng.normal(0, 0.05, 2000), lags=5)
    assert p_same > 0.01


def test_deflated_sharpe_penalises_many_trials():
    from perp_research.metrics import deflated_sharpe, expected_max_sharpe, probabilistic_sharpe

    rng = np.random.default_rng(0)
    good = rng.normal(0.1, 1.0, 2000)  # per-period Sharpe about 0.1, about 4.5 standard errors
    assert probabilistic_sharpe(good) > 0.95
    few = np.array([0.05, 0.0, -0.01])
    many = rng.normal(0.0, 0.03, 100)
    assert expected_max_sharpe(many) > expected_max_sharpe(few)
    assert deflated_sharpe(good, many) < probabilistic_sharpe(good)


def test_pure_noise_is_not_significant():
    from perp_research.metrics import probabilistic_sharpe

    noise = np.random.default_rng(1).normal(0.0, 1.0, 3000)
    assert 0.05 < probabilistic_sharpe(noise) < 0.95
