"""H2: does trade-flow imbalance predict BTCUSDT perp returns over 1 s to 5 min, after costs?

    uv run python -m perp_research.experiments.h2_order_flow

Steps:
1. Build 1-second bars from 28 days of aggTrades (cached in data/derived/).
2. For each horizon h in 1, 10, 60, 300 s: walk-forward forecasts of the next
   h-second log return from baselines, linear models and gradient boosting.
   The first 14 days only train; the last 14 days are 7 test blocks of 2 days.
3. Out-of-sample R^2 against the zero forecast.
4. Edge per trade: for the strongest signals (top 10%, 1%, 0.1% of |forecast|,
   thresholds taken from training data), the average return in the forecast
   direction. A taker pays 5 bp to enter and 5 bp to exit, so the edge has to
   beat 10 bp per round trip.

Writes reports/h2_order_flow.json and a figure.
"""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

from perp_research.costs import BINANCE_TAKER_FEE_BPS
from perp_research.flow import HORIZONS, build_bars, feature_names, make_features, make_outcomes
from perp_research.metrics import hit_rate, oos_r2
from perp_research.plotting import plot_edge
from perp_research.validation import walk_forward

ROOT = Path(__file__).resolve().parents[3]
SYMBOL = "BTCUSDT"
DAYS = [date(2026, 10, 30) + timedelta(days=i) for i in range(28)]
BARS_PATH = ROOT / "data" / "derived" / f"{SYMBOL}_bars_1s.parquet"
N_FOLDS = 7
GAP = np.timedelta64(300, "s")  # longest feature window
QUANTILES = (0.9, 0.99, 0.999)
BPS = 1e4
SEED = 0
GBM_TRAIN_STRIDE = 5  # fit boosting on every 5th second: neighbouring rows are nearly identical
IMBALANCE = [f for f in feature_names() if f.startswith("imbalance")]


def load_samples() -> pl.DataFrame:
    if not BARS_PATH.exists():
        BARS_PATH.parent.mkdir(parents=True, exist_ok=True)
        build_bars(ROOT / "data" / "parquet", SYMBOL, DAYS).write_parquet(BARS_PATH)
    bars = pl.read_parquet(BARS_PATH)
    return make_features(bars).join(make_outcomes(bars), on="ts")


def fit_linear(X: np.ndarray, y: np.ndarray, train: np.ndarray):
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A[train], y[train], rcond=None)
    return lambda rows: A[rows] @ coef


def fit_gbm(X: np.ndarray, y: np.ndarray, train: np.ndarray):
    model = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=2000,
        l2_regularization=1.0, early_stopping=False, random_state=SEED,
    )
    rows = train[::GBM_TRAIN_STRIDE]
    model.fit(X[rows], y[rows])
    return lambda r: model.predict(X[r])


def run_horizon(samples: pl.DataFrame, h: int) -> dict:
    target = f"target_{h}s"
    data = samples.drop_nulls(subset=[*feature_names(), target])
    ts = data["ts"].to_numpy()
    y = data[target].to_numpy()
    X_all = data.select(feature_names()).to_numpy()
    X_imb = data.select(IMBALANCE).to_numpy()
    past_same_h = data[f"past_return_{h}s"].to_numpy()  # last fully known h-second return
    folds = walk_forward(ts, ts + np.timedelta64(h, "s"), n_folds=N_FOLDS, first_test_fraction=0.5, gap=GAP)

    models = {
        "zero": lambda tr: (lambda r: np.zeros(len(r))),
        "AR(1) on past h-second return": lambda tr: fit_linear(past_same_h[:, None], y, tr),
        "linear: imbalance": lambda tr: fit_linear(X_imb, y, tr),
        "linear: all features": lambda tr: fit_linear(X_all, y, tr),
        "gradient boosting: all features": lambda tr: fit_gbm(X_all, y, tr),
    }
    test = np.concatenate([f.test for f in folds])
    out = {}
    for name, fit in models.items():
        t0 = time.time()
        pred = np.full(len(y), np.nan)
        edges = {q: [] for q in QUANTILES}
        for fold in folds:
            predict = fit(fold.train)
            pred[fold.test] = predict(fold.test)
            if name == "zero":
                continue
            train_pred = predict(fold.train[::GBM_TRAIN_STRIDE])
            for q in QUANTILES:
                threshold = np.quantile(np.abs(train_pred), q)
                signal = fold.test[np.abs(pred[fold.test]) > threshold]
                edges[q].append(np.sign(pred[signal]) * y[signal])
        result = {
            "oos_r2_vs_zero_pct": 100 * oos_r2(y[test], pred[test], np.zeros(len(test))),
            "r2_by_fold_pct": [100 * oos_r2(y[f.test], pred[f.test], np.zeros(len(f.test))) for f in folds],
        }
        if name != "zero":
            result["hit_rate"] = hit_rate(y[test], pred[test])
            result["edge"] = {}
            for q in QUANTILES:
                e = np.concatenate(edges[q])
                result["edge"][f"top_{100 * (1 - q):g}pct"] = {
                    "signals": int(len(e)),
                    "signals_per_day": len(e) / 14,
                    "mean_bps": float(e.mean() * BPS) if len(e) else None,
                    "se_bps": float(e.std(ddof=1) / np.sqrt(len(e)) * BPS) if len(e) > 1 else None,
                }
        out[name] = result
        seconds = time.time() - t0  # printed only: run time in the results file would make reruns differ
        print(f"  h={h:>3}s {name:<34} OOS R2 {result['oos_r2_vs_zero_pct']:+.3f}%  ({seconds:.1f}s)", flush=True)
    return {
        "samples": len(y),
        "test_samples": len(test),
        "mean_abs_return_bps": float(np.mean(np.abs(y[test])) * BPS),
        "models": out,
    }


def main() -> None:
    samples = load_samples()
    results = {"days": [str(DAYS[0]), str(DAYS[-1])], "round_trip_taker_bps": 2 * BINANCE_TAKER_FEE_BPS}
    for h in HORIZONS:
        results[f"{h}s"] = run_horizon(samples, h)
    out = ROOT / "reports" / "h2_order_flow.json"
    out.write_text(json.dumps(results, indent=2))
    plot_edge(results, "linear: imbalance", ROOT / "reports" / "figures" / "h2_edge_vs_fee.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
