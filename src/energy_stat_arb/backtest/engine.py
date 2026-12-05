"""Causal spread backtesting engine with transaction costs, slippage, and walk-forward OOS."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from energy_stat_arb.econometrics.cointegration import engle_granger_test
from energy_stat_arb.strategy.signals import SignalConfig, generate_causal_spread_signals

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Execution, cost, and capital configuration for spread backtesting."""

    initial_capital_usd: float = 100_000.0
    spread_unit_scale: float = 100.0  # e.g., number of base-leg price units per 1x signal
    commission_per_unit_leg_usd: float = 0.0025
    slippage_per_unit_leg_usd: float = 0.01  # e.g., 1 tick ($0.01/bbl on CL/BRN)
    annualization_periods: float = 252.0

    def __post_init__(self) -> None:
        if self.initial_capital_usd <= 0.0 or self.spread_unit_scale <= 0.0:
            raise ValueError("initial_capital_usd and spread_unit_scale must be positive.")
        if self.commission_per_unit_leg_usd < 0.0 or self.slippage_per_unit_leg_usd < 0.0:
            raise ValueError("Transaction costs and slippage must be non-negative.")
        if self.annualization_periods <= 0.0:
            raise ValueError("annualization_periods must be positive.")


@dataclass(frozen=True, slots=True)
class TradeRecord:
    """Completed round-trip spread trade record."""

    entry_bar: int
    exit_bar: int
    direction: int  # +1 long spread, -1 short spread
    hedge_ratio: float
    gross_pnl_usd: float
    costs_usd: float
    net_pnl_usd: float

    @property
    def holding_bars(self) -> int:
        return self.exit_bar - self.entry_bar


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Equity curve, cost breakdown, trade log, and summary risk/return metrics."""

    equity_curve_usd: FloatArray
    bar_net_pnl_usd: FloatArray
    bar_gross_pnl_usd: FloatArray
    bar_costs_usd: FloatArray
    trades: tuple[TradeRecord, ...]
    total_return_pct: float
    annualized_return_pct: float
    annualized_sharpe: float
    max_drawdown_pct: float
    total_turnover_units: float
    total_costs_usd: float
    n_trades: int
    win_rate: float
    profit_factor: float | None
    avg_holding_bars: float | None


@dataclass(frozen=True, slots=True)
class WalkForwardFoldResult:
    """Single expanding-window out-of-sample walk-forward fold summary."""

    fold_index: int
    train_end_idx: int
    test_start_idx: int
    test_end_idx: int
    in_sample_cointegrated_5pct: bool
    in_sample_eg_t_stat: float
    in_sample_beta: float
    oos_net_pnl_usd: float
    oos_costs_usd: float
    oos_n_trades: int


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    """Aggregated multi-fold strictly out-of-sample walk-forward backtest results."""

    folds: tuple[WalkForwardFoldResult, ...]
    n_active_folds: int
    combined_oos_net_pnl_usd: float
    combined_oos_costs_usd: float
    combined_oos_sharpe: float
    combined_oos_max_drawdown_pct: float
    combined_oos_n_trades: int


def _compute_metrics(
    *,
    bar_net: FloatArray,
    bar_gross: FloatArray,
    bar_costs: FloatArray,
    trades: list[TradeRecord],
    total_turnover: float,
    cfg: BacktestConfig,
) -> BacktestResult:
    equity = cfg.initial_capital_usd + np.cumsum(bar_net)
    full_eq = np.concatenate([[cfg.initial_capital_usd], equity])
    running_peak = np.maximum.accumulate(full_eq)
    drawdowns = (full_eq - running_peak) / running_peak
    max_dd_pct = float(abs(np.min(drawdowns)) * 100.0)

    n_bars = bar_net.size
    total_net = float(np.sum(bar_net))
    total_ret = total_net / cfg.initial_capital_usd
    ann_factor = cfg.annualization_periods / max(n_bars, 1)
    if 1.0 + total_ret > 0.0:
        ann_ret_pct = ((1.0 + total_ret) ** ann_factor - 1.0) * 100.0
    else:
        ann_ret_pct = -100.0

    returns = bar_net / cfg.initial_capital_usd
    ret_std = float(np.std(returns, ddof=1)) if n_bars > 1 else 0.0
    sharpe = (
        (float(np.mean(returns)) / ret_std) * math.sqrt(cfg.annualization_periods)
        if ret_std > 1e-12
        else 0.0
    )

    n_trades = len(trades)
    if n_trades > 0:
        wins = [tr.net_pnl_usd for tr in trades if tr.net_pnl_usd > 0.0]
        losses = [-tr.net_pnl_usd for tr in trades if tr.net_pnl_usd < 0.0]
        win_rate = len(wins) / n_trades
        sum_wins = sum(wins)
        sum_losses = sum(losses)
        profit_factor: float | None = (sum_wins / sum_losses) if sum_losses > 1e-12 else None
        avg_hold: float | None = sum(tr.holding_bars for tr in trades) / n_trades
    else:
        win_rate = 0.0
        profit_factor = None
        avg_hold = None

    return BacktestResult(
        equity_curve_usd=equity,
        bar_net_pnl_usd=bar_net,
        bar_gross_pnl_usd=bar_gross,
        bar_costs_usd=bar_costs,
        trades=tuple(trades),
        total_return_pct=total_ret * 100.0,
        annualized_return_pct=ann_ret_pct,
        annualized_sharpe=sharpe,
        max_drawdown_pct=max_dd_pct,
        total_turnover_units=total_turnover,
        total_costs_usd=float(np.sum(bar_costs)),
        n_trades=n_trades,
        win_rate=win_rate,
        profit_factor=profit_factor,
        avg_holding_bars=avg_hold,
    )


def run_causal_backtest(
    y_coint_levels: FloatArray,
    x_coint_levels: FloatArray,
    *,
    signal_cfg: SignalConfig | None = None,
    backtest_cfg: BacktestConfig | None = None,
    y_pnl_changes: FloatArray | None = None,
    x_pnl_changes: FloatArray | None = None,
    eval_start_idx: int = 0,
    eval_end_idx: int | None = None,
) -> BacktestResult:
    """Execute a causal spread backtest separating cointegration levels from P&L changes.

    Signals decided at bar ``t`` execute immediately into bar ``t -> t+1`` returns,
    incurring explicit per-unit commission + slippage on every position or hedge-ratio delta.
    Signal trading state initializes flat at ``eval_start_idx`` (while historical bars prior
    to ``eval_start_idx`` remain available for causal parameter warm-up) and any open
    position is force-flattened on the final bar ``eval_end_idx - 1``.
    Passing ``y_pnl_changes`` / ``x_pnl_changes`` from roll-adjusted series prevents roll
    discontinuities from creating phantom backtest P&L while keeping level cointegration pure.
    """
    sig_cfg = signal_cfg if signal_cfg is not None else SignalConfig()
    bt_cfg = backtest_cfg if backtest_cfg is not None else BacktestConfig()

    y_lvl = np.asarray(y_coint_levels, dtype=np.float64)
    x_lvl = np.asarray(x_coint_levels, dtype=np.float64)
    n = y_lvl.size
    end_idx = n if eval_end_idx is None else eval_end_idx
    if not (0 <= eval_start_idx < end_idx <= n):
        raise ValueError("Invalid eval_start_idx / eval_end_idx bounds.")

    signals = generate_causal_spread_signals(
        y_lvl, x_lvl, sig_cfg, trading_start_idx=eval_start_idx
    )

    if y_pnl_changes is None:
        dy = np.concatenate([[0.0], np.diff(y_lvl)])
    else:
        dy = np.asarray(y_pnl_changes, dtype=np.float64)
    if x_pnl_changes is None:
        dx = np.concatenate([[0.0], np.diff(x_lvl)])
    else:
        dx = np.asarray(x_pnl_changes, dtype=np.float64)
    if dy.size != n or dx.size != n:
        raise ValueError("y_pnl_changes and x_pnl_changes must match series length.")

    eval_len = end_idx - eval_start_idx
    bar_gross = np.zeros(eval_len, dtype=np.float64)
    bar_costs = np.zeros(eval_len, dtype=np.float64)
    bar_net = np.zeros(eval_len, dtype=np.float64)

    cost_per_unit = bt_cfg.commission_per_unit_leg_usd + bt_cfg.slippage_per_unit_leg_usd
    prev_qy = 0.0
    prev_qx = 0.0
    total_turnover = 0.0

    trades: list[TradeRecord] = []
    open_entry_bar: int | None = None
    open_dir = 0
    open_beta = 0.0
    open_gross = 0.0
    open_costs = 0.0

    for t in range(eval_start_idx, end_idx):
        out_i = t - eval_start_idx
        sig_pos = int(signals.target_positions[t])
        beta_t = float(signals.active_hedge_ratios[t])

        # Target unit quantities realized for interval t -> t+1
        target_qy = float(sig_pos) * bt_cfg.spread_unit_scale if t < end_idx - 1 else 0.0
        target_qx = -float(sig_pos) * beta_t * bt_cfg.spread_unit_scale if t < end_idx - 1 else 0.0

        dqy = abs(target_qy - prev_qy)
        dqx = abs(target_qx - prev_qx)
        turnover_t = dqy + dqx
        cost_t = turnover_t * cost_per_unit
        total_turnover += turnover_t
        bar_costs[out_i] = cost_t

        # Track round-trip trades across position openings/closings
        was_open = prev_qy != 0.0
        is_open = target_qy != 0.0
        if (not was_open) and is_open:
            open_entry_bar = t
            open_dir = sig_pos
            open_beta = beta_t
            open_gross = 0.0
            open_costs = cost_t
        elif was_open:
            open_costs += cost_t

        # Mark-to-market return realized over t -> t+1 using target units held from bar t close
        if t < end_idx - 1:
            gross_next = target_qy * float(dy[t + 1]) + target_qx * float(dx[t + 1])
            bar_gross[out_i + 1] = gross_next
            if is_open:
                open_gross += gross_next

        if was_open and not is_open and open_entry_bar is not None:
            trades.append(
                TradeRecord(
                    entry_bar=open_entry_bar,
                    exit_bar=t,
                    direction=open_dir,
                    hedge_ratio=open_beta,
                    gross_pnl_usd=open_gross,
                    costs_usd=open_costs,
                    net_pnl_usd=open_gross - open_costs,
                )
            )
            open_entry_bar = None

        bar_net[out_i] = bar_gross[out_i] - bar_costs[out_i]
        prev_qy = target_qy
        prev_qx = target_qx

    return _compute_metrics(
        bar_net=bar_net,
        bar_gross=bar_gross,
        bar_costs=bar_costs,
        trades=trades,
        total_turnover=total_turnover,
        cfg=bt_cfg,
    )


def run_walk_forward_backtest(
    y_coint_levels: FloatArray,
    x_coint_levels: FloatArray,
    *,
    initial_train_bars: int = 250,
    test_bars: int = 60,
    signal_cfg: SignalConfig | None = None,
    backtest_cfg: BacktestConfig | None = None,
    y_pnl_changes: FloatArray | None = None,
    x_pnl_changes: FloatArray | None = None,
    gate_by_in_sample_coint: bool = True,
) -> WalkForwardResult:
    """Run expanding-window walk-forward evaluation gating each OOS fold by in-sample EG.

    Each OOS fold retains trailing pre-fold observations strictly for causal parameter warm-up,
    starts with flat signal/inventory state at ``train_end``, and force-flattens any open
    position on the final bar ``test_end - 1`` so fold P&L and costs are self-contained.
    """
    y_lvl = np.asarray(y_coint_levels, dtype=np.float64)
    x_lvl = np.asarray(x_coint_levels, dtype=np.float64)
    n = y_lvl.size
    if initial_train_bars < 60 or test_bars < 10 or initial_train_bars + test_bars > n:
        raise ValueError("Invalid walk-forward window dimensions for series length.")

    bt_cfg = backtest_cfg if backtest_cfg is not None else BacktestConfig()
    sig_cfg = signal_cfg if signal_cfg is not None else SignalConfig()

    folds: list[WalkForwardFoldResult] = []
    oos_net_blocks: list[FloatArray] = []
    active_folds = 0
    total_oos_trades = 0
    total_oos_costs = 0.0

    fold_idx = 0
    train_end = initial_train_bars
    while train_end + 5 <= n:
        test_end = min(n, train_end + test_bars)
        eg_train = engle_granger_test(y_lvl[:train_end], x_lvl[:train_end])
        eligible = (not gate_by_in_sample_coint) or eg_train.is_cointegrated_5pct

        if eligible:
            fold_bt = run_causal_backtest(
                y_lvl[:test_end],
                x_lvl[:test_end],
                signal_cfg=sig_cfg,
                backtest_cfg=bt_cfg,
                y_pnl_changes=(y_pnl_changes[:test_end] if y_pnl_changes is not None else None),
                x_pnl_changes=(x_pnl_changes[:test_end] if x_pnl_changes is not None else None),
                eval_start_idx=train_end,
                eval_end_idx=test_end,
            )
            fold_net = float(np.sum(fold_bt.bar_net_pnl_usd))
            fold_costs = fold_bt.total_costs_usd
            fold_trades = fold_bt.n_trades
            oos_net_blocks.append(fold_bt.bar_net_pnl_usd)
            active_folds += 1
        else:
            fold_len = test_end - train_end
            fold_net = 0.0
            fold_costs = 0.0
            fold_trades = 0
            oos_net_blocks.append(np.zeros(fold_len, dtype=np.float64))

        total_oos_trades += fold_trades
        total_oos_costs += fold_costs
        folds.append(
            WalkForwardFoldResult(
                fold_index=fold_idx,
                train_end_idx=train_end,
                test_start_idx=train_end,
                test_end_idx=test_end,
                in_sample_cointegrated_5pct=eg_train.is_cointegrated_5pct,
                in_sample_eg_t_stat=eg_train.residual_coint_adf.t_stat,
                in_sample_beta=eg_train.beta_hedge_ratio,
                oos_net_pnl_usd=fold_net,
                oos_costs_usd=fold_costs,
                oos_n_trades=fold_trades,
            )
        )
        fold_idx += 1
        train_end = test_end

    combined_net = np.concatenate(oos_net_blocks)
    combined_eq = bt_cfg.initial_capital_usd + np.cumsum(combined_net)
    full_eq = np.concatenate([[bt_cfg.initial_capital_usd], combined_eq])
    peaks = np.maximum.accumulate(full_eq)
    max_dd = float(abs(np.min((full_eq - peaks) / peaks)) * 100.0)
    rets = combined_net / bt_cfg.initial_capital_usd
    std_r = float(np.std(rets, ddof=1)) if rets.size > 1 else 0.0
    sharpe = (
        (float(np.mean(rets)) / std_r) * math.sqrt(bt_cfg.annualization_periods)
        if std_r > 1e-12
        else 0.0
    )

    return WalkForwardResult(
        folds=tuple(folds),
        n_active_folds=active_folds,
        combined_oos_net_pnl_usd=float(np.sum(combined_net)),
        combined_oos_costs_usd=total_oos_costs,
        combined_oos_sharpe=sharpe,
        combined_oos_max_drawdown_pct=max_dd,
        combined_oos_n_trades=total_oos_trades,
    )
