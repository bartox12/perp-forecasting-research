# One command reproduces the project: `make all` (about 1 GB of downloads the first time).
# Every step can also be run on its own, e.g. `make test` or `make experiments`.

TICK_START := 2026-10-30
TICK_END   := 2026-11-26
HIST_START := 2020-01-01
HIST_END   := 2026-10-31

.PHONY: all data check lint test experiments clean-derived

all: data check lint test experiments

data:  ## download Binance files (cached zips are verified, not downloaded again)
	uv run python data/download.py --start $(TICK_START) --end $(TICK_END) --datasets aggTrades klines metrics
	uv run python data/download.py --start $(HIST_START) --end $(HIST_END) --datasets fundingRate klines_1h

check:  ## data checks: trades vs klines per day, gaps in funding / 1h bars / metrics
	uv run python data/check_data.py --start $(TICK_START) --end $(TICK_END)
	uv run python data/check_coverage.py

lint:
	uv run ruff check .

test:
	uv run pytest

experiments:  ## H1-H3 -> reports/*.json and reports/figures/
	uv run python -m perp_research.experiments.h1_funding
	uv run python -m perp_research.experiments.h2_order_flow
	uv run python -m perp_research.experiments.h3_volatility

clean-derived:  ## remove cached 1-second bars (rebuilt by the next H2/H3 run)
	rm -f data/derived/*.parquet
