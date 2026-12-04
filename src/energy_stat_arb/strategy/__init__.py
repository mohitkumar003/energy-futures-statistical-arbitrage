"""Mean-reversion signal generation and causal hedge-ratio estimators."""

from energy_stat_arb.strategy.signals import (
    CausalSignalSeries,
    SignalConfig,
    WindowMode,
    generate_causal_spread_signals,
)

__all__ = [
    "CausalSignalSeries",
    "SignalConfig",
    "WindowMode",
    "generate_causal_spread_signals",
]
