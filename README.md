# Perp Forecasting Research

**Do funding rates and order flow predict short-term returns on crypto perpetual futures? An experiment journal.**

Each experiment is written up as *hypothesis → data and setup → result (with numbers) → decision*,
including the ones that failed. No result in this README is written before the code producing it has been run.

| # | Hypothesis | Status |
|---|------------|--------|
| H1 | The funding rate predicts the next 8 h return | data ready |
| H2 | Trade-flow imbalance predicts returns over seconds to minutes, after costs | not started |
| H3 | If direction is not predictable after costs: forecast next-period realized volatility instead | not started |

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
```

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
- **daily volume and taker-buy volume match Binance's 1-minute klines exactly.** Klines are built
  by Binance separately, so this means no trades are missing and the aggressor side
  (`is_buyer_maker`) is read correctly.

**Finding (BTCUSDT, 2026-11-26).** Daily totals match exactly (134,244.348 BTC traded, 67,517.879 BTC
taker-buy), but at first 182 of 1,440 minutes did not. The cause: an aggregated trade merges several
fills of one taker order under one timestamp. When those fills straddle a minute boundary, the kline
puts part of the volume in the next minute and we put all of it in the earlier one. Evidence: in all
91 minutes where the kline has less volume than our bar, the last aggregated trade of that minute has
several fills (vs. 41% of minutes overall), the missing volume is smaller than that trade, and the
next kline opens exactly at its price; in 80 of the 91 the next minute has exactly the opposite
difference. In total 12.1 BTC (0.009% of the day) lands in a neighbouring minute. **Decision:** this is
negligible for 1-minute bars and keep it in mind for second-level features; the check now requires
exact daily totals and fails on any per-minute shortfall this does not explain. The underlying fill
ids also have 284 single-id gaps, which carry no volume (daily totals still match) and are reported
for information only. Confirming both points fully would need the individual `trades` files.

**Coverage of the downloaded data (all checks pass).**

| Dataset | Range | Size | Notes |
|---------|-------|------|-------|
| `aggTrades` + `klines` 1m | 2026-10-30 to 2026-11-26 (28 days) | 0.28 to 3.7 M agg trades per day | daily totals match klines on every day; volume landing in a neighbouring minute 0.003% to 0.041% per day |
| `metrics` | same 28 days | 8,064 snapshots | no missing 5-minute snapshots |
| `fundingRate` | 2020-01-01 to 2026-10-31 | 7,488 events | all 8 h apart, timestamps within 47 ms of the hour; rate between -0.3% and +0.3%, positive 86% of the time |
| `klines_1h` | 2020-01-01 to 2026-10-31 | 59,904 bars | no missing hours |

Fill-id gaps are 4,000 to 11,000 per day until 2026-11-15 and 280 to 1,000 per day from 2026-11-16 on.
They never break the volume match, so they are ids without public trades. The cause of the drop is unknown.

## Experiments

*To be filled in as experiments are run.*

## Repository layout

```
data/        download and validation scripts (downloaded data is git-ignored)
src/         library code (perp_research package)
tests/       unit tests, no network needed
notebooks/   presentation only
reports/     figures and tables used in this README
```

## Limitations and next steps

*To be filled in.*

## Use of AI

*To be filled in honestly: what was done by an AI assistant and what by me.*
