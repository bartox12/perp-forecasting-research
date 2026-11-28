"""Turn forecasts into trading returns, before and after costs.

Convention: position[t] is decided at sample time t (using information up to t)
and held over period t, which earns asset_return[t]. Changing the position
costs `per_trade_bps` per unit of notional traded.

Costs per unit traded:
    taker fee     0.05% for a regular user on Binance USD-M futures
    half spread   crossing the spread with a market order loses half of it
    slippage      extra price impact for larger orders (simple fixed number here)

Perpetual futures also pay funding: when the funding rate is positive, longs
pay shorts that rate times the position's notional at each funding time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BINANCE_TAKER_FEE_BPS = 5.0  # 0.05%, regular user, USD-M futures


def half_spread_bps(tick_size: float, price: float) -> float:
    """Half of a one-tick spread, in basis points of the price."""
    return 0.5 * tick_size / price * 1e4


@dataclass(frozen=True)
class CostModel:
    taker_fee_bps: float = BINANCE_TAKER_FEE_BPS
    half_spread_bps: float = 0.0
    slippage_bps: float = 0.0

    @property
    def per_trade_bps(self) -> float:
        return self.taker_fee_bps + self.half_spread_bps + self.slippage_bps


@dataclass(frozen=True)
class StrategyReturns:
    gross: np.ndarray  # position * asset return
    trading_cost: np.ndarray  # fee + half spread + slippage on position changes
    funding: np.ndarray  # funding received (+) or paid (-)
    net: np.ndarray  # gross - trading_cost + funding
    turnover: np.ndarray  # |change in position| per period


def strategy_returns(
    position: np.ndarray,
    asset_return: np.ndarray,
    costs: CostModel,
    funding_rate: np.ndarray | None = None,
) -> StrategyReturns:
    """Per-period returns of holding `position` (e.g. -1, 0, +1) with costs and funding.

    `funding_rate[t]` is the rate settled at the end of period t (0 if none).
    The strategy starts flat, so entering the first position is a trade too.
    """
    position = np.asarray(position, dtype=float)
    turnover = np.abs(np.diff(position, prepend=0.0))
    gross = position * asset_return
    trading_cost = turnover * costs.per_trade_bps / 1e4
    funding = np.zeros_like(gross) if funding_rate is None else -position * funding_rate
    return StrategyReturns(gross, trading_cost, funding, gross - trading_cost + funding, turnover)
