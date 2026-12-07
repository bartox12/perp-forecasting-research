"""Static figures for the README (PNG, light background)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no screen needed
import matplotlib.pyplot as plt
import numpy as np

# Categorical slots in fixed order (validated palette), plus text and grid inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

def colors(n: int) -> list[str]:
    """The first n categorical colours. More series than colours is an error, not a silently dropped line."""
    if n > len(SERIES):
        raise ValueError(f"{n} series but only {len(SERIES)} colours: fold some into 'other' or split the chart")
    return SERIES[:n]


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "figure.dpi": 150,
    }
)


def plot_buckets(buckets: list[dict], path: Path) -> None:
    """Mean next-8h return per funding bucket, with +-2 standard errors."""
    labels = [b["bucket"].split(": ", 1)[1] for b in buckets]
    mean = np.array([b["next_return_bps_mean"] for b in buckets])
    se = np.array([b["next_return_bps_se"] for b in buckets])
    x = np.arange(len(buckets))

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x, mean, width=0.55, color=SERIES[0], zorder=2)
    ax.errorbar(x, mean, yerr=2 * se, fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=3, zorder=3)
    ax.axhline(0, color=TEXT_2, linewidth=0.8, zorder=1)
    ax.set_xticks(x, [f"{lab}\nn={b['n']:,}" for lab, b in zip(labels, buckets, strict=True)], fontsize=8)
    ax.set_xlabel("funding rate at the event")
    ax.set_ylabel("next 8 h return (bp)")
    ax.set_title("Next 8 h BTCUSDT return by funding bucket, 2020-2026 (mean, ±2 s.e.)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_cumulative(times: np.ndarray, paths: dict[str, np.ndarray], path: Path) -> None:
    """Cumulative net log return of several strategies, legend plus a label at each line's end."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for color, (name, values) in zip(colors(len(paths)), paths.items(), strict=True):
        ax.plot(times, values, color=color, linewidth=1.6, label=name)
        ax.annotate(
            f"{values[-1]:+.2f}", (times[-1], values[-1]), xytext=(4, 0), textcoords="offset points",
            va="center", fontsize=8, color=TEXT,
        )
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_ylabel("cumulative log return, net")
    ax.set_title("Out-of-sample trading, after fees and funding (2023-06 to 2026-10)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.margins(x=0.06)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_edge(results: dict, model: str, path: Path) -> None:
    """Average return in the forecast direction for the strongest signals, against the taker round trip."""
    horizons = [k for k in results if k.endswith("s") and k[:-1].isdigit()]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = None
    for color, h in zip(colors(len(horizons)), horizons, strict=True):
        edge = results[h]["models"][model]["edge"]
        labels = list(edge)
        means = [edge[k]["mean_bps"] for k in labels]
        ax.plot(range(len(labels)), means, color=color, linewidth=1.6, marker="o", markersize=5, label=f"{h} ahead")
    fee = results["round_trip_taker_bps"]
    ax.axhline(fee, color=TEXT, linewidth=1, linestyle="--")
    ax.annotate(f"taker round trip: {fee:g} bp", (0, fee), xytext=(0, 4), textcoords="offset points",
                fontsize=8, color=TEXT)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xticks(range(len(labels)), [k.replace("top_", "top ").replace("pct", "%") + " of signals" for k in labels])
    ax.set_ylabel("return in forecast direction (bp)")
    ax.set_title(f"Edge per trade vs. fee, out of sample ({model})")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0, 0.55))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_vol_forecast(data: dict, path: Path, days: int = 4) -> None:
    """Realized vs forecast 1-hour volatility over the first few test days (annualised is avoided: bp per hour)."""
    ts = data["ts"]
    keep = ts < ts[0] + np.timedelta64(days, "D")

    def to_bp(log_var: np.ndarray) -> np.ndarray:
        """log variance -> volatility in bp"""
        return np.sqrt(np.exp(log_var)) * 1e4

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(ts[keep], to_bp(data["realized"][keep]), color="#b3b3b3", linewidth=1.0, label="realized")
    forecasts = data["forecasts"]
    for color, (name, pred) in zip(colors(len(forecasts)), forecasts.items(), strict=True):
        ax.plot(ts[keep], to_bp(pred[keep]), color=color, linewidth=1.6, label=f"forecast: {name}")
    ax.set_ylabel("next-hour volatility (bp)")
    ax.set_title(f"Next-hour BTCUSDT volatility, first {days} test days (out of sample)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
