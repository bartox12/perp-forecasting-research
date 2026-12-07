"""H3: change the target. Can we forecast how large BTCUSDT moves will be (realized volatility)?

    uv run python -m perp_research.experiments.h3_volatility

Target: log realized variance (sum of squared 1-second returns) over the next
5 minutes and the next hour, forecast every 5 minutes. 28 days of data: the
first 14 only train, the last 14 are 7 walk-forward test blocks of 2 days.

Models: last value (random walk), training mean, HAR (linear on past 5 m, 1 h
and 4 h volatility, the standard benchmark), linear on all features, gradient
boosting, and a small neural network (MLP with 32 and 16 units).

Evaluation:
- out-of-sample R^2 of log variance (vs the training mean) and QLIKE loss;
- Diebold-Mariano test of each model against HAR;
- Model Confidence Set (arch.bootstrap.MCS): the set of models that cannot be
  told apart from the best one at the 10% level, accounting for the fact
  that we compare several models at once;
- usefulness: how often the next return falls inside the forecast's 95% band.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from arch.bootstrap import MCS
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from perp_research.experiments.h2_order_flow import BARS_PATH, DAYS, SYMBOL
from perp_research.flow import build_bars
from perp_research.metrics import diebold_mariano, oos_r2, qlike
from perp_research.plotting import plot_vol_forecast
from perp_research.validation import walk_forward
from perp_research.volatility import HORIZONS, add_open_interest, feature_names, make_features, make_outcomes

ROOT = Path(__file__).resolve().parents[3]
N_FOLDS = 7
SEED = 0
HAR = ["log_rv_past_5m", "log_rv_past_1h", "log_rv_past_4h"]
MCS_SIZE = 0.10


def load_samples() -> pl.DataFrame:
    if not BARS_PATH.exists():
        BARS_PATH.parent.mkdir(parents=True, exist_ok=True)
        build_bars(ROOT / "data" / "parquet", SYMBOL, DAYS).write_parquet(BARS_PATH)
    metrics = pl.read_parquet(ROOT / "data" / "parquet" / "metrics" / SYMBOL / "*.parquet")
    frame = add_open_interest(pl.read_parquet(BARS_PATH), metrics)
    return make_features(frame).join(make_outcomes(frame), on="ts").drop_nulls()


def linear(columns: list[str]):
    def fit(data: pl.DataFrame, y: np.ndarray, train: np.ndarray):
        A = np.column_stack([np.ones(data.height), data.select(columns).to_numpy()])
        coef, *_ = np.linalg.lstsq(A[train], y[train], rcond=None)
        return lambda rows: A[rows] @ coef
    return fit


def sklearn_model(make):
    def fit(data: pl.DataFrame, y: np.ndarray, train: np.ndarray):
        X = data.select(feature_names()).to_numpy()
        model = make().fit(X[train], y[train])
        return lambda rows: model.predict(X[rows])
    return fit


def gbm():
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=False, random_state=SEED,
    )


def mlp():
    # early_stopping holds out a random 20% of the TRAINING rows to decide when to stop;
    # the test block is never seen.
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, learning_rate_init=1e-3, max_iter=2000,
                     early_stopping=True, validation_fraction=0.2, n_iter_no_change=30, random_state=SEED),
    )


def run_horizon(samples: pl.DataFrame, name: str, h: int) -> tuple[dict, dict]:
    y = samples[f"target_{name}"].to_numpy()
    realized_var = np.exp(y)
    ret = samples[f"return_{name}"].to_numpy()
    ts = samples["ts"].to_numpy()
    folds = walk_forward(ts, ts + np.timedelta64(h, "s"), n_folds=N_FOLDS, first_test_fraction=0.5)
    test = np.concatenate([f.test for f in folds])
    same_window = samples[f"log_rv_past_{name}"].to_numpy()

    models = {
        "last value": lambda d, y, tr: (lambda rows: same_window[rows]),
        "training mean": lambda d, y, tr: (lambda rows: np.full(len(rows), y[tr].mean())),
        "HAR (5m, 1h, 4h)": linear(HAR),
        "linear: all features": linear(feature_names()),
        "gradient boosting": sklearn_model(gbm),
        "neural net (MLP 32-16)": sklearn_model(mlp),
    }
    preds, var_forecasts = {}, {}
    for model_name, fit in models.items():
        pred, var_f = np.full(len(y), np.nan), np.full(len(y), np.nan)
        for fold in folds:
            predict = fit(samples, y, fold.train)
            pred[fold.test] = predict(fold.test)
            # log forecast -> variance forecast: exp(mean + s^2/2), s^2 = training residual variance
            s2 = np.var(y[fold.train] - predict(fold.train))
            var_f[fold.test] = np.exp(pred[fold.test] + s2 / 2)
        preds[model_name], var_forecasts[model_name] = pred, var_f
        print(f"  {name}: {model_name} done", flush=True)

    sq_loss = {m: (y[test] - p[test]) ** 2 for m, p in preds.items()}
    ql_loss = {m: qlike(realized_var[test], v[test]) for m, v in var_forecasts.items()}
    lags = max(1, h // 300)  # overlapping 1 h targets: 12 neighbours share data
    block = max(12, 2 * lags)

    results = {
        "samples": len(y), "test_samples": len(test), "test_start": str(samples["ts"][int(test[0])]), "models": {},
    }
    for m in models:
        if m == "HAR (5m, 1h, 4h)":
            dm_t, dm_p = None, None  # the benchmark itself
        else:
            dm_t, dm_p = diebold_mariano(sq_loss[m], sq_loss["HAR (5m, 1h, 4h)"], lags=lags)
        z = np.abs(ret[test]) / np.sqrt(var_forecasts[m][test])  # return in units of forecast volatility
        inside = z <= 1.96
        results["models"][m] = {
            "oos_r2_vs_train_mean_pct": 100 * oos_r2(y[test], preds[m][test], preds["training mean"][test]),
            "mse_log": float(sq_loss[m].mean()),
            "qlike": float(ql_loss[m].mean()),
            "dm_vs_har_t": dm_t,
            "dm_vs_har_p": dm_p,
            "coverage_95_pct": float(100 * inside.mean()),
            # how many forecast sigmas a band needs to really hold 95% of returns (1.96 if normal)
            "multiplier_for_95": float(np.quantile(z, 0.95)),
            "r2_by_fold_pct": [
                100 * oos_r2(y[f.test], preds[m][f.test], preds["training mean"][f.test]) for f in folds
            ],
        }
    for loss_name, losses in [("mse_log", sq_loss), ("qlike", ql_loss)]:
        names = list(losses)
        loss_matrix = np.column_stack([losses[m] for m in names])
        mcs = MCS(loss_matrix, size=MCS_SIZE, reps=2000, block_size=block, method="r", seed=SEED)
        mcs.compute()
        pvalues = mcs.pvalues["Pvalue"].to_dict()
        for i, m in enumerate(names):
            results["models"][m][f"mcs_{loss_name}_pvalue"] = float(pvalues[i])
            results["models"][m][f"in_mcs_{loss_name}"] = i in mcs.included
    shown = ("HAR (5m, 1h, 4h)", "gradient boosting")
    plot_data = {"ts": ts[test], "realized": y[test], "forecasts": {m: preds[m][test] for m in shown}}
    return results, plot_data


def main() -> None:
    samples = load_samples()
    results = {"days": [str(DAYS[0]), str(DAYS[-1])], "samples_total": samples.height}
    plots = {}
    for name, h in HORIZONS.items():
        results[name], plots[name] = run_horizon(samples, name, h)
    out = ROOT / "reports" / "h3_volatility.json"
    out.write_text(json.dumps(results, indent=2))
    plot_vol_forecast(plots["1h"], ROOT / "reports" / "figures" / "h3_vol_forecast_1h.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
