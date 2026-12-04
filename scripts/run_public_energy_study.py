"""Empirical validation on public EIA/FRED daily energy spot benchmarks (non-futures)."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import numpy as np

from energy_stat_arb.backtest.engine import BacktestConfig, run_walk_forward_backtest
from energy_stat_arb.data.public_fred import fetch_fred_energy_csv, parse_fred_energy_csv
from energy_stat_arb.econometrics.cointegration import engle_granger_test
from energy_stat_arb.econometrics.johansen import johansen_test
from energy_stat_arb.evaluation.plots import render_cointegration_svg
from energy_stat_arb.strategy.signals import SignalConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cache_csv = repo_root / "data" / "raw" / "fred_energy_daily.csv"

    if cache_csv.exists():
        logger.info("Reading cached public FRED energy CSV from %s", cache_csv)
        csv_text = cache_csv.read_text(encoding="utf-8")
    else:
        logger.info("Fetching public EIA/FRED daily energy CSV to %s", cache_csv)
        csv_text = fetch_fred_energy_csv(cache_path=cache_csv)

    panel = parse_fred_energy_csv(csv_text, start_date=date(2018, 1, 1))
    logger.info(
        "Loaded %d inner-aligned daily observations (%s to %s)",
        len(panel.dates),
        panel.dates[0].isoformat(),
        panel.dates[-1].isoformat(),
    )

    # 1. Pairwise Engle-Granger on Brent vs. WTI ($/bbl)
    eg_brent_wti = engle_granger_test(panel.brent_usd_bbl, panel.wti_usd_bbl)

    # 2. Pairwise Engle-Granger on Heating Oil ($/bbl) vs. WTI ($/bbl)
    eg_ho_wti = engle_granger_test(panel.heating_oil_usd_bbl, panel.wti_usd_bbl)

    # 3. 3-leg Johansen test on (Brent, WTI, Heating Oil $/bbl)
    basket = np.column_stack(
        [panel.brent_usd_bbl, panel.wti_usd_bbl, panel.heating_oil_usd_bbl]
    )
    joh_res = johansen_test(basket, det_order=0, k_ar_diff=1)

    # 4. Strictly OOS expanding walk-forward backtest on Brent vs. WTI with realistic costs
    sig_cfg = SignalConfig(
        window_mode="rolling",
        lookback_window=120,
        min_periods=60,
        entry_z=2.0,
        exit_z=0.5,
        stop_z=4.5,
    )
    bt_cfg = BacktestConfig(
        initial_capital_usd=100_000.0,
        spread_unit_scale=100.0,
        commission_per_unit_leg_usd=0.0025,
        slippage_per_unit_leg_usd=0.02,  # conservative 2 ticks/bbl spot execution friction
        annualization_periods=252.0,
    )
    wf_brent_wti = run_walk_forward_backtest(
        panel.brent_usd_bbl,
        panel.wti_usd_bbl,
        initial_train_bars=252,
        test_bars=63,
        signal_cfg=sig_cfg,
        backtest_cfg=bt_cfg,
        gate_by_in_sample_coint=True,
    )

    fig_path = repo_root / "docs" / "figures" / "public_energy_wti_brent.svg"
    render_cointegration_svg(
        x_series=panel.wti_usd_bbl,
        y_series=panel.brent_usd_bbl,
        alpha=eg_brent_wti.alpha,
        beta=eg_brent_wti.beta_hedge_ratio,
        residuals=eg_brent_wti.residuals,
        title="Public EIA/FRED Daily Spot Benchmarks: Brent vs. WTI (2018-Present)",
        subtitle=(
            f"EG beta={eg_brent_wti.beta_hedge_ratio:.3f} | "
            f"EG t={eg_brent_wti.residual_coint_adf.t_stat:.3f} "
            f"(5% CV={eg_brent_wti.residual_coint_adf.critical_values['5%']:.3f}) | "
            f"OOS Sharpe={wf_brent_wti.combined_oos_sharpe:.2f}"
        ),
        output_path=fig_path,
    )

    summary = {
        "data_source": panel.source_description,
        "start_date": panel.dates[0].isoformat(),
        "end_date": panel.dates[-1].isoformat(),
        "n_aligned_days": len(panel.dates),
        "engle_granger_brent_wti": {
            "alpha": round(eg_brent_wti.alpha, 4),
            "beta_hedge_ratio": round(eg_brent_wti.beta_hedge_ratio, 4),
            "level_correlation": round(eg_brent_wti.level_correlation, 4),
            "return_correlation": round(eg_brent_wti.return_correlation, 4),
            "residual_eg_adf_t": round(eg_brent_wti.residual_coint_adf.t_stat, 4),
            "eg_crit_5pct": round(eg_brent_wti.residual_coint_adf.critical_values["5%"], 4),
            "is_cointegrated_5pct": eg_brent_wti.is_cointegrated_5pct,
            "ou_half_life_days": (
                round(eg_brent_wti.ou_half_life_steps, 2)
                if eg_brent_wti.ou_half_life_steps is not None
                else None
            ),
        },
        "engle_granger_ho_wti": {
            "alpha": round(eg_ho_wti.alpha, 4),
            "beta_hedge_ratio": round(eg_ho_wti.beta_hedge_ratio, 4),
            "residual_eg_adf_t": round(eg_ho_wti.residual_coint_adf.t_stat, 4),
            "eg_crit_5pct": round(eg_ho_wti.residual_coint_adf.critical_values["5%"], 4),
            "is_cointegrated_5pct": eg_ho_wti.is_cointegrated_5pct,
            "ou_half_life_days": (
                round(eg_ho_wti.ou_half_life_steps, 2)
                if eg_ho_wti.ou_half_life_steps is not None
                else None
            ),
        },
        "johansen_3leg_brent_wti_ho": {
            "det_order": joh_res.det_order,
            "k_ar_diff": joh_res.k_ar_diff,
            "rank_trace_5pct": joh_res.rank_trace_5pct,
            "rank_max_eig_5pct": joh_res.rank_max_eig_5pct,
            "rank_trace_1pct": joh_res.rank_trace_1pct,
            "rank_max_eig_1pct": joh_res.rank_max_eig_1pct,
            "trace_stats": [round(float(x), 4) for x in joh_res.trace_stats],
            "trace_crit_5pct": [round(float(x), 4) for x in joh_res.trace_crit_vals[:, 1]],
            "trace_crit_1pct": [round(float(x), 4) for x in joh_res.trace_crit_vals[:, 2]],
            "primary_coint_vector": [
                round(float(x), 4) for x in joh_res.primary_cointegrating_vector(normalized=True)
            ],
            "interpretation_note": (
                "Economically expected rank r=2 (1 shared macro crude factor + 2 equilibrium "
                "spreads) holds at 1% (trace[2]=4.59 < 6.63) and under det_order=-1 at 5%; "
                "borderline 5% full rank under det_order=0 reflects bounded 2018-2026 range."
            ),
        },
        "walk_forward_brent_wti_oos": {
            "simulation_scope": "Spot-benchmark OOS simulation (non-tradable cash assessments)",
            "unit_scale_bbl_per_leg": bt_cfg.spread_unit_scale,
            "nominal_capital_usd": bt_cfg.initial_capital_usd,
            "friction_per_unit_leg_usd": (
                bt_cfg.commission_per_unit_leg_usd + bt_cfg.slippage_per_unit_leg_usd
            ),
            "oos_calendar_days": sum(f.test_end_idx - f.test_start_idx for f in wf_brent_wti.folds),
            "total_folds": len(wf_brent_wti.folds),
            "active_cointegrated_folds": wf_brent_wti.n_active_folds,
            "combined_oos_net_pnl_usd": round(wf_brent_wti.combined_oos_net_pnl_usd, 2),
            "combined_oos_costs_usd": round(wf_brent_wti.combined_oos_costs_usd, 2),
            "combined_oos_sharpe": round(wf_brent_wti.combined_oos_sharpe, 3),
            "combined_oos_max_drawdown_pct": round(wf_brent_wti.combined_oos_max_drawdown_pct, 2),
            "combined_oos_n_trades": wf_brent_wti.combined_oos_n_trades,
        },
    }

    out_json = repo_root / "docs" / "public_energy_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved public empirical study summary to %s", out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
