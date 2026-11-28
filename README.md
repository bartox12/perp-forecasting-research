# Perp Forecasting Research

**Do funding rates and order flow predict short-term returns on crypto perpetual futures? An experiment journal.**

Each experiment is written up as *hypothesis → data and setup → result (with numbers) → decision*,
including the ones that failed. No result in this README is written before the code producing it has been run.

| # | Hypothesis | Status |
|---|------------|--------|
| H1 | The funding rate predicts the next 8 h return | **closed: negative** |
| H2 | Trade-flow imbalance predicts returns over seconds to minutes, after costs | **closed: predictable, not tradable** |
| H3 | If direction is not predictable after costs: forecast next-period realized volatility instead | **closed: predictable; boosting edges out HAR at 5 min only** |

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Downloads about 1 GB.

```bash
uv sync                                                        # install pinned dependencies

# 4 weeks of tick data: trades, 1-minute bars, 5-minute open interest
uv run python data/download.py --start 2026-10-30 --end 2026-11-26 --datasets aggTrades klines metrics
# years of funding history and hourly bars (monthly files)
uv run python data/download.py --start 2020-01-01 --end 2026-10-31 --datasets fundingRate klines_1h

uv run python data/check_data.py --start 2026-10-30 --end 2026-11-26   # trades vs klines, per day
uv run python data/check_coverage.py                                   # gaps in funding, 1h bars, metrics
uv run pytest                                                          # unit tests

uv run python -m perp_research.experiments.h1_funding                  # H1 -> reports/h1_funding.json, figures
uv run python -m perp_research.experiments.h2_order_flow               # H2 -> reports/h2_order_flow.json, figure
uv run python -m perp_research.experiments.h3_volatility               # H3 -> reports/h3_volatility.json, figure
```

`notebooks/walkthrough.ipynb` presents the data checks, the evaluation framework and all three
experiments, using the code in `src/` and the results in `reports/` (run the experiments first).

## Data

Source: [Binance public data](https://data.binance.vision), USD-M futures, daily and monthly files.

| Dataset | Files | What it is | Used for |
|---------|-------|------------|----------|
| `aggTrades` | daily | Every trade; fills of one taker order at one price merged into one row | order flow (H2), realized volatility (H3) |
| `klines` (1m) | daily | 1-minute OHLCV bars built by Binance | independent cross-check of `aggTrades` |
| `metrics` | daily | 5-minute snapshots of open interest and long/short ratios | features (H3) |
| `fundingRate` | monthly | Funding rate paid between longs and shorts, usually every 8 h | H1 |
| `klines_1h` | monthly | 1-hour OHLCV bars | returns over funding intervals (H1) |

`data/download.py` downloads each zip with its `.CHECKSUM`, verifies the SHA-256 hash, checks the CSV
header against the expected columns, and saves a typed Parquet file to
`data/parquet/<dataset>/<symbol>/<day or month>.parquet`. Raw data is never committed.

### Data validation

`data/check_data.py` runs DuckDB queries that check each day of trades:

- no nulls, positive prices and sizes, all timestamps inside the requested UTC day;
- `agg_trade_id` has no gaps and time never goes backwards;
- **daily volume and taker-buy volume match Binance's 1-minute klines to within one part per million**
  (compared exactly, in units of 0.001 BTC). Klines are built by Binance separately, so this means no
  trades are missing and the aggressor side (`is_buyer_maker`) is read correctly.

**Finding (BTCUSDT, 2026-11-26).** Daily totals match exactly (134,244.348 BTC traded, 67,517.879 BTC
taker-buy), but at first 182 of 1,440 minutes did not. The cause: an aggregated trade merges several
fills of one taker order under one timestamp. When those fills straddle a minute boundary, the kline
puts part of the volume in the next minute and we put all of it in the earlier one. Evidence: in all
91 minutes where the kline has less volume than our bar, the last aggregated trade of that minute has
several fills (vs. 41% of minutes overall), the missing volume is smaller than that trade, and the
next kline opens exactly at its price; in 80 of the 91 the next minute has exactly the opposite
difference. In total 12.1 BTC (0.009% of the day) lands in a neighbouring minute. **Decision:** this is
negligible for 1-minute bars and keep it in mind for second-level features; the check now requires
daily totals to agree within one part per million and fails on any per-minute shortfall this does not
explain. The underlying fill
ids also have 284 single-id gaps, which carry no volume (daily totals still match) and are reported
for information only. Confirming both points fully would need the individual `trades` files.

**Coverage of the downloaded data (all checks pass).**

| Dataset | Range | Size | Notes |
|---------|-------|------|-------|
| `aggTrades` + `klines` 1m | 2026-10-30 to 2026-11-26 (28 days) | 0.28 to 3.7 M agg trades per day | daily volume identical to the klines on 17 days, off by 0.004 to 0.129 BTC (at most 0.5 ppm) on 11; volume landing in a neighbouring minute 0.003% to 0.041% per day |
| `metrics` | same 28 days | 8,064 snapshots | no missing 5-minute snapshots |
| `fundingRate` | 2020-01-01 to 2026-10-31 | 7,488 events | all 8 h apart, timestamps within 47 ms of the hour; rate between -0.3% and +0.3%, positive 86% of the time |
| `klines_1h` | 2020-01-01 to 2026-10-31 | 59,904 bars | no missing hours |

Of the 11 days with a daily difference, 10 form five pairs of equal size and opposite sign (four on
consecutive days, one two days apart), which looks like volume attributed to a different day; the
+0.129 BTC on 2026-10-30 has no partner in the downloaded range. I could not establish the cause.
An earlier version of the check used a tolerance loose enough to hide these differences and this
README said the totals matched exactly; comparing in exact units showed otherwise.

Fill-id gaps are 4,000 to 11,000 per day until 2026-11-15 and 280 to 1,000 per day from 2026-11-16 on.
They never break the volume match, so they are ids without public trades. The cause of the drop is unknown.

## Evaluation framework

Every experiment goes through the same code in `src/perp_research/`:

| Piece | What it does | Why |
|-------|--------------|-----|
| `validation.walk_forward` | Expanding-window walk-forward. Training samples whose target ends after the test block starts are purged, plus an optional extra gap | an 8 h target sampled every hour overlaps the test period by up to 8 h; without purging the model trains on test prices |
| `leakage.assert_no_lookahead` | Computes features on all data and on data cut at time c; rows up to c must be identical | catches `shift(-1)`, centered windows, full-sample normalisation. Tested on three deliberately leaky features |
| `baselines` | zero, training mean, last value, AR(p) | a model that does not beat these is a negative result |
| `costs` | taker fee 5 bps (Binance regular user), half spread, fixed slippage, funding payments | results are reported gross and net |
| `metrics` | out-of-sample R² against a benchmark, hit rate, Sharpe, QLIKE, Diebold-Mariano test, probabilistic and Deflated Sharpe Ratio | comparing several models or strategies on the same data needs a correction for the number of tries |

**Spread assumption.** The BTCUSDT price grid is 0.1 USDT: 51,913,265 of 51,913,308 trades in the 28 days
are on it (the other 43, all of tiny size, happened within two minutes on 2026-11-21). A one-tick spread
at about 60,000 USDT is 0.008 bps per side, so the taker fee (5 bps) dominates trading costs.

## Experiments

### H1: does the funding rate predict the next 8 h return? **No.**

**Hypothesis.** When funding is high, longs are crowded and pay to stay in, so the price should drift down
over the next funding period; when funding is negative, the opposite. If true, funding forecasts the
8 h return and a strategy trading on it earns money after costs.

**Data and setup.** BTCUSDT perpetual, one sample per funding event (00:00, 08:00, 16:00 UTC),
2020-01-03 to 2026-10-31: 7,479 samples. Target: log return from this event to the next (price = open
of the 1 h bar at the event). Features, all known at the event: current funding, its 1-day and 3-day
average, and the return over the past 8 h (`src/perp_research/funding.py`, look-ahead tested).
Walk-forward: the first half (to 2023-06) is training only; the second half is 7 test blocks of about
6 months, expanding training window, purged. Trading: hold +1 or -1 by the sign of the forecast,
pay 5 bps per unit traded, pay or receive funding at the next event. Code:
`src/perp_research/experiments/h1_funding.py`, every number below is in `reports/h1_funding.json`.

**Result 1, in sample (all data at once).** The relation has the expected sign but is weak:

![next return by funding bucket](reports/figures/h1_funding_buckets.png)

Regression of the next 8 h return on funding: slope -2.31, HAC t-statistic -1.55 (p = 0.12),
R² = 0.075%. Only the bucket with negative funding stands out (+15.5 bp, s.e. 6.5); the top bucket
(above 3 bp, mean 6.5 bp) has -5.6 bp with s.e. 10.0, indistinguishable from zero. About a third
of events sit at exactly 1 bp, Binance's default rate, so funding carries little information most of
the time.

**Result 2, out of sample forecasts (2023-06 to 2026-10, 3,740 samples).**

| Model | OOS R² vs zero forecast | Hit rate |
|-------|------------------------:|---------:|
| zero (benchmark) | 0 | – |
| training mean | +0.030% | 51.9% |
| AR(1) on past returns | -0.068% | 50.1% |
| linear: funding | -0.006% | 51.7% |
| linear: funding + averages + past return | -0.061% | 50.0% |

The funding model is positive in the first three test blocks (+0.46%, +0.30%, +0.18%) and negative in the
last four (-0.02% to -0.42%), so whatever it learned did not last. Adding features makes it worse.

**Result 3, trading after costs.**

| Strategy | Sharpe gross | after fees | after fees + funding | Long / short share | Trades per day |
|----------|------:|------:|------:|------:|------:|
| always long (reference) | 0.92 | 0.92 | 0.75 | 100% / 0% | 0 |
| linear: funding | 0.78 | 0.75 | 0.64 | 97% / 3% | 0.09 |
| linear: all features | 0.90 | 0.31 | 0.22 | 84% / 16% | 1.42 |
| AR(1) on past returns | 1.02 | 0.36 | 0.25 | 84% / 16% | 1.57 |
| rule: short if funding > 0 | -0.58 | -0.92 | -0.76 | 14% / 86% | 0.83 |
| rule: trade only extreme funding* | 0.62 | 0.26 | 0.31 | 9% / 1% | 0.32 |

![cumulative net returns](reports/figures/h1_cumulative_net.png)

\*Long below the training 10th percentile of funding, short above the 90th. Added **after** seeing the
bucket chart, so it is an extra trial, not a pre-registered test.

What the table shows:
- The funding model forecasts a positive return 97% of the time, so it is a noisier copy of buy-and-hold
  and does worse than simply being long (0.64 vs 0.75).
- Models that actually change position (AR(1), all features) lose about two thirds of their Sharpe to the
  5 bps taker fee.
- The literal contrarian rule (short whenever funding is positive) collects funding (+0.66 bp per period)
  but loses far more on price in a rising market.
- The extreme-funding rule is mostly "buy when funding turns negative". It is in the market 10% of the
  time and ends with +0.13 log return over 3.4 years; with a Sharpe of 0.31 over 3.4 years (standard
  error of a Sharpe estimate is about 1/sqrt(years) = 0.54) it is not distinguishable from zero.

**Result 4, correcting for the number of trials.** Five funding-based strategies were tried (AR(1),
both linear models, both rules). The best one by net Sharpe is "linear: funding" (0.64 per year).
Picking the best of five strategies whose true Sharpe is zero would give about 0.62 by luck alone,
given how much their Sharpe ratios differ. The Deflated Sharpe Ratio (Bailey and López de Prado: the
probability that the true Sharpe beats that luck level, corrected for sample length, skewness and fat
tails) is **0.51**, a coin flip. Even without the correction, the probability that its true Sharpe is
above zero is 0.88, below the usual 0.95, and the probability that it beats buy-and-hold is 0.29.

**Decision.** H1 is rejected. Funding does not forecast the 8 h BTCUSDT return out of sample, and no
funding-based strategy beats buy-and-hold after costs. "Always long" earning 0.75 is the 2023-2026 bull
market, not a skill. The one hint (negative funding followed by higher returns) rests on about 1,000
events in sample and fails to make money out of sample.

**What changes next.** An 8 h horizon with a slow signal gives few independent samples and every trade
pays 5 bps against moves of tens of bp. H2 moves to the opposite end: a fast signal (who is aggressing
in the trade flow) at horizons of seconds to minutes, where there are millions of samples, and checks
whether the edge is larger than the fee.

### H2: does trade-flow imbalance predict returns over seconds to minutes? **Yes, but by far less than the fee.**

**Hypothesis.** When aggressive buyers dominate the recent trades, the price keeps moving up for a short
while (and the opposite for sellers). If the effect is large enough, trading in the direction of the
flow earns more than the cost of trading.

**Data and setup.** 28 days of BTCUSDT trades (2026-10-30 to 2026-11-26, 51.9 M aggregated trades)
turned into 1-second bars: 2.4 M samples. A bar labeled T holds trades from T-1 s to T, so all its
features are known at T (`src/perp_research/flow.py`, look-ahead tested). Features: imbalance
(taker buy volume - taker sell volume) / total volume over the last 1, 10, 60 and 300 s, past returns
over the same windows, and log volume over 60 s. Target: log return of the last trade price over the next
1, 10, 60 or 300 s. Walk-forward: the first 14 days train only, the last 14 days are 7 test blocks of
2 days; overlapping targets are purged and there is a 300 s gap. Models: zero, AR(1) on the past return
of the same length, linear on imbalance only, linear on all features, gradient boosting on all features
(`HistGradientBoostingRegressor`, fitted on every 5th second). Code:
`src/perp_research/experiments/h2_order_flow.py`; numbers in `reports/h2_order_flow.json`.

**Result 1, predictability (out-of-sample R² vs the zero forecast).**

| Horizon | mean \|return\| | AR(1) | linear: imbalance | linear: all | gradient boosting |
|--------:|-------------:|------:|------------------:|------------:|------------------:|
| 1 s | 0.5 bp | +0.28% | +0.38% | +0.48% | **+0.52%** |
| 10 s | 2.4 bp | +0.01% | **+0.12%** | +0.12% | -0.00% |
| 60 s | 6.1 bp | -0.06% | +0.02% | -0.10% | -0.63% |
| 300 s | 13.8 bp | -0.08% | +0.00% | -0.14% | -1.02% |

The imbalance model is positive in all 7 test blocks at 1 s and at 10 s, so the effect is real and
stable. It is gone by 60 s. More flexible models help only at 1 s; at longer horizons gradient
boosting fits noise and does clearly worse than predicting zero.

**Result 2, edge per trade vs. the fee.** For the strongest forecasts (the top 10%, 1%, 0.1% by size,
with thresholds set on training data) the average return in the forecast direction:

![edge vs fee](reports/figures/h2_edge_vs_fee.png)

The best edge of any model at any horizon is about +0.5 bp per trade (gradient boosting, 10 s, top 0.1%:
+0.45 ± 0.21 bp; imbalance, 300 s, top 1%: +0.46 ± 0.19 bp). A taker pays 5 bp to enter and 5 bp to exit,
so the edge is at least 20 times smaller than the cost. Even the whole typical move is smaller than the
fee: the average absolute return over 10 s is 2.4 bp. A maker paying 2 bp per side would still need
4 bp, and would be filled mostly when the price moves against the order. The very strongest signals at
60 and 300 s even have a negative edge (for example -1.6 ± 0.3 bp for imbalance at 60 s): after
extreme one-sided flow the price tends to come back.

Caveat: returns use the last trade price, which jumps between bid and ask. With a one-tick spread that
bounce is about 0.02 bp, small next to the 0.1 to 0.5 bp edges, and far too small to change the decision.

**Decision.** H2 is rejected as a trading strategy: order-flow imbalance does predict the next 1 to 10
seconds, consistently across all test blocks, but the edge is 0.1 to 0.5 bp against 10 bp of costs.
The direction of BTCUSDT is not profitably predictable with these data, at 8 hours (H1) or at seconds (H2).

**What changes next.** Instead of a new signal for the same target, change the target. H3 asks how
*large* the next moves will be (realized volatility), which matters for position sizing, risk limits and
for a market maker's quoted spread, and is known to be far more predictable than direction.

### H3: change the target. Can we forecast how large the next moves will be? **Yes, mostly from past volatility.**

**Hypothesis.** Direction is not predictable after costs (H1, H2), but the size of moves is: volatility
clusters. A model using past volatility plus order flow, volume, open interest and time of day should
beat the standard benchmark (HAR) for the next 5 minutes and the next hour.

**Data and setup.** The same 28 days, one sample every 5 minutes (8,004 samples). Target: log realized
variance, the sum of squared 1-second returns over the next 5 minutes or hour. Features at time T
(`src/perp_research/volatility.py`, look-ahead tested): past realized variance over 5 min, 30 min, 1 h
and 4 h; volume over 5 min and 1 h; absolute flow imbalance over 5 min; change in open interest over
1 h (taken from the snapshot at least 5 minutes old, since its publication delay is unknown); time of
day; weekend flag. Walk-forward: 14 days training only, then 7 test blocks of 2 days (4,002 test
samples); overlapping 1 h targets are purged. Models: last value, training mean, HAR (linear on past
5 min, 1 h and 4 h variance), linear on all features, gradient boosting, and a small neural network
(MLP, 32 and 16 units, early stopping on a random 20% of training rows). Comparison: Diebold-Mariano
test against HAR (Newey-West variance) and the Model Confidence Set at 10% (`arch.bootstrap.MCS`,
block bootstrap, 2,000 replications) under two losses, squared error of log variance and QLIKE.
Code: `src/perp_research/experiments/h3_volatility.py`; numbers in `reports/h3_volatility.json`.

**Result 1, accuracy.** R² of log variance against the training mean, out of sample:

| Model | 5 min ahead | DM vs HAR (t) | In MCS (sq. error / QLIKE) | 1 h ahead | DM vs HAR (t) | In MCS (sq. error / QLIKE) |
|-------|------:|------:|:------:|------:|------:|:------:|
| training mean | 0% | +29.9 | no / no | 0% | +12.1 | no / no |
| last value | 81.0% | +8.6 | no / no | 74.9% | +4.9 | no / no |
| **HAR** (benchmark) | 83.9% | – | no / yes | 78.5% | – | yes / yes |
| linear: all features | 83.7% | +1.4 | no / yes | 76.5% | +2.0 | no / no |
| **gradient boosting** | **84.6%** | **-3.3** | **yes / yes** | **80.0%** | -1.3 | yes / yes |
| neural net (MLP 32-16) | 80.3% | +7.9 | no / no | 70.2% | +4.0 | no / no |

Negative DM t = lower loss than HAR. Every model beats the training mean in all 7 test blocks.

![volatility forecast](reports/figures/h3_vol_forecast_1h.png)

What the table shows:
- **Almost all of the predictability is persistence.** Just repeating the last 5 minutes' volatility
  explains 81% of the variation in the next 5 minutes'. HAR, which mixes three past windows, adds 3
  points.
- **Gradient boosting is the only model better than HAR, and only at 5 minutes.** There it is better
  under squared error (DM t = -3.3, p = 0.001) and is the only model in the confidence set for that
  loss. Under QLIKE, HAR and the linear model cannot be rejected. At 1 hour the difference is not
  significant (p = 0.18) and the confidence set keeps both. The extra features help a little and only
  through a non-linear model.
- **The neural network is worse than HAR** at both horizons, with 4,000 to 7,000 training rows it has
  more to learn than the data support. Adding features to a linear model makes the 1 h forecast worse.
- The figure shows the main limitation: forecasts follow volatility spikes with a delay instead of
  anticipating them.

**Result 2, usefulness.** If the forecast is used to set a 95% band for the next return (e.g. a risk
limit), the band holds 92% to 94% of 5-minute returns and 90% to 91% of 1-hour returns for HAR and
boosting, instead of 95%. Returns have fatter tails than a normal distribution with the forecast
volatility. To really cover 95% the band needs 2.1 to 2.3 forecast sigmas at 5 minutes and 2.5 at 1 hour
instead of 1.96.

**Decision.** H3 is confirmed: volatility is forecastable out of sample (R² 80 to 85%), unlike direction.
For a production forecast I would use HAR as the default and gradient boosting only for the 5-minute
horizon, where it is significantly better; the improvement (0.7 R² points) is small, so the simpler
model is a reasonable choice if it needs to be explained or maintained. Any risk band built on it needs
a fat-tail multiplier (about 2.2 to 2.5 instead of 1.96).

**Caveat.** 28 days is a short sample: the test half (2026-11-13 to 11-26) contains only a few volatility
regimes. The ranking of HAR and boosting at 1 hour could change with more data.

## Repository layout

```
data/        download and validation scripts (downloaded data is git-ignored)
src/         library code (perp_research package)
tests/       unit tests, no network needed
notebooks/   walkthrough.ipynb: presentation of data, framework and results (no logic of its own)
reports/     figures and tables used in this README
```

## Limitations and next steps

- **One instrument, short tick-data sample.** Everything is BTCUSDT. H2 and H3 use 28 days, so the
  test halves cover two weeks and few market regimes. H1 has 6.8 years, but its test half (2023-2026)
  is mostly a rising market.
- **No order book.** Without bid/ask quotes, prices are last-trade prices and the spread is assumed to
  be one tick. For BTCUSDT this is small next to the 5 bp fee, but it would not hold for less liquid
  contracts.
- **Simple cost model.** Fixed taker fee, one-tick spread, no market impact. All strategies here are
  rejected even before impact, so a better model would only make them worse; it would matter for a
  strategy that passed.
- **Maker execution not tested.** H2's edge (0.1 to 0.5 bp) is below even a maker's 4 bp round trip,
  but whether order-flow signals help a market maker decide when to quote is a different question
  (queue position, adverse selection). That needs order book data.
- **Next steps:** repeat H2 and H3 on more months and more contracts (ETH, SOL); add a fat-tailed
  (Student t) distribution to the volatility forecast so the 95% band holds; test whether the
  volatility forecast improves a volatility-targeted position.

