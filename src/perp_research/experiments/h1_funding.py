"""H1: does the funding rate predict the BTCUSDT perp return over the next 8 hours?

    uv run python -m perp_research.experiments.h1_funding

Steps:
1. Descriptive look at the full sample: average next-8h return by funding
   decile, and a regression slope with autocorrelation-robust (HAC) errors.
2. Walk-forward forecasts (expanding window, purged) from baselines and two
   linear models; out-of-sample R^2 against the zero forecast.
3. Trade the sign of each forecast (+1 long / -1 short) and report Sharpe
   before costs, after the taker fee, and after funding payments.

Writes reports/h1_funding.json with every number used in the README.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import statsmodels.api as sm

from perp_research.plotting import plot_buckets, plot_cumulative

from perp_research import baselines
from perp_research.costs import CostModel, strategy_returns
from perp_research.funding import FEATURES, build_samples, load_base
from perp_research.metrics import deflated_sharpe, expected_max_sharpe, hit_rate, oos_r2, probabilistic_sharpe, sharpe
from perp_research.validation import walk_forward

ROOT = Path(__file__).resolve().parents[3]
PERIODS_PER_YEAR = 3 * 365  # three funding events per day
N_FOLDS = 7
BPS = 1e4

Forecaster = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def linear(X: np.ndarray) -> Forecaster:
    """Least-squares regression of the target on the columns of X (plus an intercept)."""
    A = np.column_stack([np.ones(len(X)), X])

    def forecast(y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
        coef, *_ = np.linalg.lstsq(A[train], y[train], rcond=None)
        return A[test] @ coef

    return forecast


def extremes_rule(funding: np.ndarray, folds: list, low_q: float = 0.1, high_q: float = 0.9) -> np.ndarray:
    """Long when funding is below its training 10th percentile, short above the 90th, else flat.

    Thresholds come from each fold's training rows only. Added after seeing that only
    the extreme buckets show any effect, so it counts as an extra trial.
    """
    out = []
    for fold in folds:
        low, high = np.quantile(funding[fold.train], [low_q, high_q])
        f = funding[fold.test]
        out.append(np.where(f < low, 1.0, np.where(f > high, -1.0, 0.0)))
    return np.concatenate(out)


def describe(samples: pl.DataFrame) -> dict:
    """Full-sample, in-sample statistics. Not a forecast test: they use all the data at once."""
    # Fixed buckets instead of deciles: about a third of all events sit exactly at
    # 1 bp (0.01%), Binance's default rate, so equal-count deciles would split ties arbitrarily.
    f_bps = pl.col("funding") * BPS
    bucket = (
        pl.when(f_bps < 0).then(pl.lit("1: below 0"))
        .when(f_bps < 0.5).then(pl.lit("2: 0 to 0.5 bp"))
        .when(f_bps < 0.999).then(pl.lit("3: 0.5 to 1 bp"))
        .when(f_bps <= 1.001).then(pl.lit("4: exactly 1 bp"))
        .when(f_bps <= 3).then(pl.lit("5: 1 to 3 bp"))
        .otherwise(pl.lit("6: above 3 bp"))
    )
    buckets = (
        samples.group_by(bucket.alias("bucket"))
        .agg(
            n=pl.len(),
            funding_bps_mean=f_bps.mean(),
            next_return_bps_mean=pl.col("target").mean() * BPS,
            next_return_bps_se=pl.col("target").std() / pl.len().sqrt() * BPS,
        )
        .sort("bucket")
    )
    y = samples["target"].to_numpy()
    X = sm.add_constant(samples["funding"].to_numpy())
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 9})
    return {
        "buckets": buckets.to_dicts(),
        "slope": float(fit.params[1]),
        "slope_t_hac": float(fit.tvalues[1]),
        "slope_p_hac": float(fit.pvalues[1]),
        "r2_in_sample": float(fit.rsquared),
    }


def main() -> None:
    samples = build_samples(load_base(ROOT / "data" / "parquet"))
    y = samples["target"].to_numpy()
    folds = walk_forward(
        samples["ts"].to_numpy(), samples["label_end"].to_numpy(), n_folds=N_FOLDS, first_test_fraction=0.5
    )
    test = np.concatenate([f.test for f in folds])

    models: dict[str, Forecaster] = {
        "zero": baselines.zero,
        "train mean": baselines.train_mean,
        "AR(1) on returns": lambda y, tr, te: baselines.autoregressive(y, tr, te, p=1),
        "linear: funding": linear(samples.select("funding").to_numpy()),
        "linear: all features": linear(samples.select(FEATURES).to_numpy()),
    }
    preds = {name: np.full(len(y), np.nan) for name in models}
    for fold in folds:
        for name, model in models.items():
            preds[name][fold.test] = model(y, fold.train, fold.test)

    # Trading: sign of the forecast, plus fixed rules that need no fitting.
    positions = {name: np.sign(p[test]) for name, p in preds.items() if name != "zero"}
    positions["rule: short if funding > 0"] = -np.sign(samples["funding"].to_numpy()[test])
    positions["always long"] = np.ones(len(test))
    positions["rule: trade only extreme funding"] = extremes_rule(samples["funding"].to_numpy(), folds)

    y_test = y[test]
    asset_return = np.expm1(y_test)  # simple return over the 8 hours
    next_funding = samples["next_funding"].to_numpy()[test]
    fee_only = CostModel()  # 5 bps per unit traded; spread is ~0.008 bps (see README)

    forecasts, trading, net_paths, net_returns = {}, {}, {}, {}
    for name, p in preds.items():
        forecasts[name] = {
            "oos_r2_vs_zero_pct": 100 * oos_r2(y_test, p[test], np.zeros(len(test))),
            "hit_rate": hit_rate(y_test, p[test]) if name != "zero" else None,
            "r2_by_fold_pct": [
                100 * oos_r2(y[f.test], p[f.test], np.zeros(len(f.test))) for f in folds
            ],
        }
    for name, pos in positions.items():
        r = strategy_returns(pos, asset_return, fee_only, next_funding)
        net_paths[name] = np.cumsum(np.log1p(r.net))
        net_returns[name] = r.net
        trading[name] = {
            "sharpe_gross": sharpe(r.gross, PERIODS_PER_YEAR),
            "sharpe_after_fees": sharpe(r.gross - r.trading_cost, PERIODS_PER_YEAR),
            "sharpe_net": sharpe(r.net, PERIODS_PER_YEAR),
            "mean_gross_bps": float(r.gross.mean() * BPS),
            "mean_fee_bps": float(r.trading_cost.mean() * BPS),
            "mean_funding_bps": float(r.funding.mean() * BPS),
            "mean_net_bps": float(r.net.mean() * BPS),
            "trades_per_day": float(r.turnover.mean() * 3),
            "share_long": float((pos > 0).mean()),
            "share_short": float((pos < 0).mean()),
        }

    # Deflated Sharpe: the funding-based strategies we tried are the trials ("always long"
    # and "train mean", which is the same position, are the benchmark, not trials).
    trials = [n for n in net_returns if n not in ("always long", "train mean")]
    trial_sr = np.array([net_returns[n].mean() / net_returns[n].std(ddof=1) for n in trials])
    best = trials[int(np.argmax(trial_sr))]
    multiple_testing = {
        "trials": trials,
        "best_trial": best,
        "best_sharpe_annual": float(trial_sr.max() * np.sqrt(PERIODS_PER_YEAR)),
        "luck_benchmark_sharpe_annual": float(expected_max_sharpe(trial_sr) * np.sqrt(PERIODS_PER_YEAR)),
        "psr_vs_zero": probabilistic_sharpe(net_returns[best]),
        "deflated_sharpe": deflated_sharpe(net_returns[best], trial_sr),
        "psr_vs_always_long": probabilistic_sharpe(net_returns[best] - net_returns["always long"]),
    }

    results = {
        "samples": samples.height,
        "sample_range": [str(samples["ts"].min()), str(samples["ts"].max())],
        "test_range": [str(samples["ts"][int(test[0])]), str(samples["ts"][int(test[-1])])],
        "test_samples": len(test),
        "folds": [
            {"train": len(f.train), "test_start": str(samples["ts"][int(f.test[0])]), "test": len(f.test)}
            for f in folds
        ],
        "describe": describe(samples),
        "forecasts": forecasts,
        "trading": trading,
        "multiple_testing": multiple_testing,
    }
    figures = ROOT / "reports" / "figures"
    plot_buckets(results["describe"]["buckets"], figures / "h1_funding_buckets.png")
    shown = ["always long", "linear: funding", "rule: trade only extreme funding", "rule: short if funding > 0"]
    plot_cumulative(
        samples["ts"].to_numpy()[test], {k: net_paths[k] for k in shown}, figures / "h1_cumulative_net.png"
    )

    out = ROOT / "reports" / "h1_funding.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
