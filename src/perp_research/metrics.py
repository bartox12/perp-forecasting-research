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


def qlike(realized_variance: np.ndarray, forecast_variance: np.ndarray) -> np.ndarray:
    """QLIKE loss per row: RV/F - log(RV/F) - 1. Zero for a perfect forecast.

    The standard loss for variance forecasts: it ranks models correctly even
    when the realized variance is a noisy proxy for the true one (Patton, 2011),
    and it punishes under-prediction more than over-prediction.
    """
    ratio = realized_variance / forecast_variance
    return ratio - np.log(ratio) - 1.0


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int) -> tuple[float, float]:
    """Diebold-Mariano test of equal average loss. Returns (t-statistic, two-sided p-value).

    t < 0 means model a has lower loss. The variance of the loss difference is
    estimated with Newey-West weights up to `lags`, because losses of
    neighbouring (and overlapping) forecasts are correlated.
    """
    from scipy.stats import norm

    d = loss_a - loss_b
    n = len(d)
    u = d - d.mean()
    long_run_var = u @ u / n
    for k in range(1, lags + 1):
        long_run_var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    t = d.mean() / np.sqrt(long_run_var / n)
    return float(t), float(2 * norm.sf(abs(t)))


EULER_GAMMA = 0.5772156649015329


def probabilistic_sharpe(returns: np.ndarray, benchmark_sr: float = 0.0) -> float:
    """Probability that the true per-period Sharpe ratio exceeds `benchmark_sr` (Bailey & Lopez de Prado).

    Corrects the usual standard error for sample length, skewness and fat tails:
    a strategy with rare big losses needs a higher Sharpe to be convincing.
    """
    from scipy.stats import kurtosis, norm, skew

    sr = returns.mean() / returns.std(ddof=1)
    g3, g4 = skew(returns), kurtosis(returns, fisher=False)  # g4 = 3 for a normal distribution
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(norm.cdf((sr - benchmark_sr) * np.sqrt(len(returns) - 1) / denom))


def expected_max_sharpe(trial_sharpes: np.ndarray) -> float:
    """Sharpe ratio (per period) the best of N trials reaches by luck alone when all true Sharpes are 0."""
    from scipy.stats import norm

    n = len(trial_sharpes)
    sd = np.std(trial_sharpes, ddof=1)
    return float(sd * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e))))


def deflated_sharpe(best_returns: np.ndarray, trial_sharpes: np.ndarray) -> float:
    """Deflated Sharpe Ratio: probabilistic Sharpe of the chosen strategy against the luck benchmark of N trials."""
    return probabilistic_sharpe(best_returns, expected_max_sharpe(trial_sharpes))
