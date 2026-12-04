"""Run reproducible synthetic Engle-Granger cointegration vs. spurious correlation demo."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from energy_stat_arb.econometrics.cointegration import (
    EngleGrangerResult,
    engle_granger_test,
    generate_cointegrated_pair,
    generate_independent_random_walks,
)
from energy_stat_arb.evaluation.plots import render_cointegration_svg


def _summarize(name: str, res: EngleGrangerResult) -> dict[str, object]:
    return {
        "scenario": name,
        "n_obs": res.n_obs,
        "alpha": round(res.alpha, 4),
        "beta_hedge_ratio": round(res.beta_hedge_ratio, 4),
        "ols_r_squared": round(res.ols_r_squared, 4),
        "level_correlation": round(res.level_correlation, 4),
        "return_correlation": round(res.return_correlation, 4),
        "y_level_adf_t": round(res.y_level_adf.t_stat, 4),
        "x_level_adf_t": round(res.x_level_adf.t_stat, 4),
        "both_i1_5pct": res.both_i1_5pct,
        "residual_eg_adf_t": round(res.residual_coint_adf.t_stat, 4),
        "residual_eg_lag": res.residual_coint_adf.lag_order,
        "eg_crit_1pct": round(res.residual_coint_adf.critical_values["1%"], 4),
        "eg_crit_5pct": round(res.residual_coint_adf.critical_values["5%"], 4),
        "eg_crit_10pct": round(res.residual_coint_adf.critical_values["10%"], 4),
        "is_cointegrated_5pct": res.is_cointegrated_5pct,
        "is_cointegrated_1pct": res.is_cointegrated_1pct,
        "ou_ar1_phi": round(res.ou_ar1_phi, 4),
        "ou_kappa_per_step": (
            round(res.ou_kappa_per_step, 4) if res.ou_kappa_per_step is not None else None
        ),
        "ou_half_life_steps": (
            round(res.ou_half_life_steps, 2) if res.ou_half_life_steps is not None else None
        ),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    fig_dir = repo_root / "docs" / "figures"

    # Case 1: True cointegrated pair (beta_true = 1.35, AR(1) phi = 0.85 -> half-life ~ 4.26)
    x_c, y_c = generate_cointegrated_pair(seed=42)
    res_c = engle_granger_test(y_c, x_c)
    render_cointegration_svg(
        x_series=x_c,
        y_series=y_c,
        alpha=res_c.alpha,
        beta=res_c.beta_hedge_ratio,
        residuals=res_c.residuals,
        title="Synthetic Cointegrated Pair (True beta = 1.35, phi = 0.85)",
        subtitle=(
            f"OLS beta={res_c.beta_hedge_ratio:.3f} | EG t={res_c.residual_coint_adf.t_stat:.3f} "
            f"(5% CV={res_c.residual_coint_adf.critical_values['5%']:.3f}) -> Cointegrated"
        ),
        output_path=fig_dir / "cointegrated_pair.svg",
    )

    # Case 2: Independent random walks (high level correlation, NOT cointegrated)
    x_r, z_r = generate_independent_random_walks(seed=108)
    res_r = engle_granger_test(z_r, x_r)
    render_cointegration_svg(
        x_series=x_r,
        y_series=z_r,
        alpha=res_r.alpha,
        beta=res_r.beta_hedge_ratio,
        residuals=res_r.residuals,
        title="Synthetic Independent Random Walks (Spurious Level Correlation)",
        subtitle=(
            f"Level corr={res_r.level_correlation:.3f} | "
            f"EG t={res_r.residual_coint_adf.t_stat:.3f} "
            f"(5% CV={res_r.residual_coint_adf.critical_values['5%']:.3f}) -> NOT Cointegrated"
        ),
        output_path=fig_dir / "independent_random_walks.svg",
    )

    summary = [
        _summarize("synthetic_cointegrated_pair", res_c),
        _summarize("synthetic_independent_random_walks", res_r),
    ]
    out_json = repo_root / "docs" / "synthetic_cointegration_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logger = logging.getLogger(__name__)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Wrote synthetic cointegration summary to %s", out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
