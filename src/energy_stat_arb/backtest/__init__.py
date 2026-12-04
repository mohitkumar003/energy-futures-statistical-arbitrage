"""Causal spread backtesting and expanding walk-forward OOS evaluation."""

from energy_stat_arb.backtest.engine import (
    BacktestConfig,
    BacktestResult,
    TradeRecord,
    WalkForwardFoldResult,
    WalkForwardResult,
    run_causal_backtest,
    run_walk_forward_backtest,
)

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "TradeRecord",
    "WalkForwardFoldResult",
    "WalkForwardResult",
    "run_causal_backtest",
    "run_walk_forward_backtest",
]
