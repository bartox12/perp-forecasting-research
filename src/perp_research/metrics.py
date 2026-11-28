"""Forecast and trading metrics."""

from __future__ import annotations

import numpy as np


def mse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean((y - pred) ** 2))


def oos_r2(y: np.ndarray, pred: np.ndarray, benchmark: np.ndarray) -> float:
    """Out-of-sample R^2 against a benchmark forecast: 1 - MSE(model) / MSE(benchmark).

    > 0: the model beats the benchmark; < 0: it does worse. With a zero
    benchmark this is the usual way to report return predictability.
    """
    return 1.0 - mse(y, pred) / mse(y, benchmark)


def hit_rate(y: np.ndarray, pred: np.ndarray) -> float:
    """Share of rows where the forecast has the right sign (rows with y == 0 or pred == 0 skipped)."""
    use = (y != 0) & (pred != 0)
    return float(np.mean(np.sign(y[use]) == np.sign(pred[use])))


def sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    """Annualised Sharpe ratio of per-period returns (no risk-free rate)."""
    sd = np.std(returns, ddof=1)
    return float(np.mean(returns) / sd * np.sqrt(periods_per_year)) if sd > 0 else float("nan")
