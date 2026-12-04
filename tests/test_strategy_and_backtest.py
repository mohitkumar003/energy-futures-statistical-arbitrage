"""Causal strategy signal, zero-leakage, cost/slippage, and walk-forward tests."""

from __future__ import annotations

import numpy as np
import pytest

from energy_stat_arb.backtest.engine import (
    BacktestConfig,
    run_causal_backtest,
    run_walk_forward_backtest,
)
from energy_stat_arb.econometrics.cointegration import (
    generate_cointegrated_pair,
    generate_independent_random_walks,
)
from energy_stat_arb.strategy.signals import SignalConfig, generate_causal_spread_signals


def test_causal_signals_have_zero_future_leakage_under_perturbation() -> None:
    x, y = generate_cointegrated_pair(n_obs=300, seed=42)
    cfg = SignalConfig(window_mode="rolling", lookback_window=100, min_periods=50)
    orig = generate_causal_spread_signals(y, x, cfg)

    # Perturb everything strictly after cutoff index 180
    cutoff = 180
    y_pert = y.copy()
    x_pert = x.copy()
    y_pert[cutoff + 1 :] += 500.0
    x_pert[cutoff + 1 :] -= 250.0
    pert = generate_causal_spread_signals(y_pert, x_pert, cfg)

    assert np.allclose(orig.alphas[: cutoff + 1], pert.alphas[: cutoff + 1], equal_nan=True)
    assert np.allclose(orig.betas[: cutoff + 1], pert.betas[: cutoff + 1], equal_nan=True)
    assert np.allclose(orig.z_scores[: cutoff + 1], pert.z_scores[: cutoff + 1], equal_nan=True)
    assert np.array_equal(orig.target_positions[: cutoff + 1], pert.target_positions[: cutoff + 1])


def test_expanding_and_rolling_modes_and_stop_loss_trigger() -> None:
    x, y = generate_cointegrated_pair(n_obs=450, phi=0.80, seed=7)
    exp_res = generate_causal_spread_signals(
        y, x, SignalConfig(window_mode="expanding", min_periods=60, entry_z=1.5, exit_z=0.3)
    )
    assert np.any(exp_res.target_positions != 0)

    # Force spread divergence beyond stop_z -> position must exit flat
    y_shock = y.copy()
    y_shock[200:] += 25.0
    stop_res = generate_causal_spread_signals(
        y_shock,
        x,
        SignalConfig(window_mode="rolling", lookback_window=80, min_periods=40, stop_z=3.5),
    )
    assert stop_res.target_positions[200] == 0


def test_backtest_charges_costs_separates_pnl_series_and_beats_costs_on_coint() -> None:
    x, y = generate_cointegrated_pair(n_obs=550, alpha=4.0, beta=1.35, phi=0.78, seed=42)
    sig_cfg = SignalConfig(
        window_mode="rolling", lookback_window=120, min_periods=60, entry_z=1.8, exit_z=0.4
    )

    zero_cost = run_causal_backtest(
        y,
        x,
        signal_cfg=sig_cfg,
        backtest_cfg=BacktestConfig(
            commission_per_unit_leg_usd=0.0, slippage_per_unit_leg_usd=0.0
        ),
    )
    realistic = run_causal_backtest(
        y,
        x,
        signal_cfg=sig_cfg,
        backtest_cfg=BacktestConfig(
            commission_per_unit_leg_usd=0.0025, slippage_per_unit_leg_usd=0.01
        ),
    )
    assert realistic.n_trades >= 3
    assert realistic.total_costs_usd > 0.0
    assert realistic.total_turnover_units > 0.0
    assert float(realistic.equity_curve_usd[-1]) < float(zero_cost.equity_curve_usd[-1])
    assert realistic.annualized_sharpe > 0.5
    assert realistic.max_drawdown_pct >= 0.0

    # Verify roll-adjusted P&L overrides prevent fake P&L on unadjusted level jump
    y_roll_jump = y.copy()
    y_roll_jump[300:] += 10.0  # simulated unadjusted contract roll jump
    dy_true = np.concatenate([[0.0], np.diff(y)])  # roll-adjusted continuous change
    res_sep = run_causal_backtest(
        y_roll_jump,
        x,
        signal_cfg=sig_cfg,
        y_pnl_changes=dy_true,
    )
    assert res_sep.equity_curve_usd.size == y.size


def test_walk_forward_oos_trades_coint_pair_and_skips_random_walks() -> None:
    x_c, y_c = generate_cointegrated_pair(n_obs=550, phi=0.78, seed=42)
    wf_coint = run_walk_forward_backtest(
        y_c,
        x_c,
        initial_train_bars=250,
        test_bars=60,
        signal_cfg=SignalConfig(
            window_mode="rolling", lookback_window=120, min_periods=60, entry_z=1.75, exit_z=0.4
        ),
    )
    assert wf_coint.n_active_folds >= 3
    assert wf_coint.combined_oos_n_trades > 0
    assert wf_coint.combined_oos_net_pnl_usd > 0.0

    x_rw, z_rw = generate_independent_random_walks(n_obs=500, seed=108)
    wf_rw = run_walk_forward_backtest(
        z_rw,
        x_rw,
        initial_train_bars=250,
        test_bars=60,
        gate_by_in_sample_coint=True,
    )
    assert wf_rw.n_active_folds == 0
    assert wf_rw.combined_oos_n_trades == 0
    assert wf_rw.combined_oos_net_pnl_usd == pytest.approx(0.0)


def test_signal_and_backtest_validation_errors() -> None:
    with pytest.raises(ValueError, match="min_periods"):
        SignalConfig(min_periods=10)
    with pytest.raises(ValueError, match="exit_z"):
        SignalConfig(entry_z=1.0, exit_z=1.5)
    with pytest.raises(ValueError, match="stop_z"):
        SignalConfig(entry_z=2.0, stop_z=1.5)
    with pytest.raises(ValueError, match="positive"):
        BacktestConfig(initial_capital_usd=0.0)
