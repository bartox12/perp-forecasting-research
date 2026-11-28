"""Simple forecasts that every model has to beat.

All functions take the full target series `y` (one value per sample, in time
order) plus the row indices of the training and test samples, and return one
forecast per test row.

`lag` is how many rows back the most recent *fully known* target is. With
non-overlapping targets (forecast the next 8 h, one sample every 8 h) it is 1.
With a 8 h target sampled every hour it would be 8.
"""

from __future__ import annotations

import numpy as np


def zero(y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Forecast 0: 'returns are unpredictable'. The usual benchmark for returns."""
    return np.zeros(len(test))


def train_mean(y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Forecast the average target seen in training."""
    return np.full(len(test), np.nanmean(y[train]))


def last_value(y: np.ndarray, train: np.ndarray, test: np.ndarray, lag: int = 1) -> np.ndarray:
    """Forecast the most recent known target ('tomorrow looks like today')."""
    if test.min() < lag:
        raise ValueError("not enough history before the first test row")
    return y[test - lag]


def autoregressive(
    y: np.ndarray, train: np.ndarray, test: np.ndarray, p: int = 1, lag: int = 1
) -> np.ndarray:
    """AR(p): y_t = a + b_1 y_{t-lag} + ... + b_p y_{t-lag-p+1}, fitted by least squares on training rows."""

    def regressors(rows: np.ndarray) -> np.ndarray:
        lags = [y[rows - lag - k] for k in range(p)]
        return np.column_stack([np.ones(len(rows)), *lags])

    fit_rows = train[train >= lag + p - 1]
    X, target = regressors(fit_rows), y[fit_rows]
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(target)
    coef, *_ = np.linalg.lstsq(X[ok], target[ok], rcond=None)
    return regressors(test) @ coef
