"""Unit tests for Engle-Granger cointegration, MacKinnon CVs, ADF trends, and OU half-life."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from energy_stat_arb.econometrics.cointegration import (
    adfuller_test,
    engle_granger_test,
    estimate_ou_half_life,
    generate_cointegrated_pair,
    generate_independent_random_walks,
    mackinnon_critical_values,
)
from energy_stat_arb.evaluation.plots import render_cointegration_svg


def test_mackinnon_2010_critical_values_and_finite_sample_scaling() -> None:
    adf_cv_small = mackinnon_critical_values(50, test_kind="univariate_adf", trend="c")
    adf_cv_large = mackinnon_critical_values(500, test_kind="univariate_adf", trend="c")
    eg_cv = mackinnon_critical_values(487, test_kind="engle_granger_coint", trend="c")

    # Finite-sample critical values are stricter (more negative) than large-sample CVs
    assert adf_cv_small["5%"] < adf_cv_large["5%"] < -2.86
    assert eg_cv["1%"] < adf_cv_large["1%"]
    assert eg_cv["5%"] < adf_cv_large["5%"]
    assert eg_cv["10%"] < adf_cv_large["10%"]
    # Exact MacKinnon (2010) 5% N=2 constant response surface (beta_2 = -6.823, non-zero)
    expected_5 = -3.33613 - (6.1101 / 487.0) - (6.823 / (487.0**2))
    assert eg_cv["5%"] == pytest.approx(expected_5, abs=1e-9)

    eg_ct = mackinnon_critical_values(487, test_kind="engle_granger_coint", trend="ct")
    assert eg_ct["5%"] < eg_cv["5%"]


def test_engle_granger_recovers_hedge_ratio_and_positive_ou_half_life() -> None:
    x, y = generate_cointegrated_pair(n_obs=500, alpha=4.0, beta=1.35, phi=0.85, seed=42)
    res = engle_granger_test(y, x)

    assert res.both_i1_5pct is True
    assert res.beta_hedge_ratio == pytest.approx(1.35, abs=0.06)
    assert res.is_cointegrated_5pct is True
    assert res.is_cointegrated_1pct is True
    assert res.residual_coint_adf.test_kind == "engle_granger_coint"
    assert res.ou_kappa_per_step is not None and res.ou_kappa_per_step > 0.0
    assert res.ou_half_life_steps is not None
    assert res.ou_half_life_steps == pytest.approx(
        math.log(2.0) / res.ou_kappa_per_step, rel=1e-9
    )
    assert 2.0 < res.ou_half_life_steps < 10.0


def test_independent_random_walks_reject_cointegration_and_suppress_half_life() -> None:
    x, z = generate_independent_random_walks(n_obs=500, seed=108)
    res = engle_granger_test(z, x)

    assert res.both_i1_5pct is True
    # Demonstrates spurious level correlation without cointegration
    assert abs(res.level_correlation) > 0.45
    assert abs(res.return_correlation) < 0.15
    assert res.is_cointegrated_5pct is False
    assert res.residual_coint_adf.t_stat > res.residual_coint_adf.critical_values["5%"]
    # Half-life must NOT be reported as meaningful when cointegration is rejected
    assert res.ou_half_life_steps is None
    assert res.ou_kappa_per_step is None


def test_adf_trend_option_and_svd_stability_under_large_offset() -> None:
    x, y = generate_cointegrated_pair(n_obs=300, seed=7)
    res_base = engle_granger_test(y, x)
    # Adding 1e5 offset to x tests SVD conditioning (avoids pinv(X'X) squaring issues)
    res_shifted = engle_granger_test(y + 2e5, x + 1e5)
    assert res_shifted.beta_hedge_ratio == pytest.approx(res_base.beta_hedge_ratio, rel=1e-7)

    # Trend-stationary series should reject unit root under trend="ct"
    rng = np.random.default_rng(123)
    t_idx = np.arange(250, dtype=np.float64)
    trend_stationary = 10.0 + 0.15 * t_idx + rng.normal(0.0, 0.5, size=250)
    adf_ct = adfuller_test(trend_stationary, trend="ct")
    assert adf_ct.trend == "ct"
    assert adf_ct.is_stationary_5pct is True


def test_ou_half_life_edge_cases_and_validation() -> None:
    # Oscillatory AR(1) (phi <= 0) or explosive/unit-root (phi >= 1) has undefined OU half-life
    osc = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    res_osc = estimate_ou_half_life(osc, is_stationary=True)
    assert res_osc.is_meaningful is False
    assert res_osc.half_life_steps is None

    # Exact exponential decay: u_t = 0.5^t -> phi=0.5, kappa=ln(2), half_life=1.0
    exact = np.array([0.5**i for i in range(40)], dtype=np.float64)
    res_exact = estimate_ou_half_life(exact, is_stationary=True, dt=1.0)
    assert res_exact.is_meaningful is True
    assert res_exact.phi == pytest.approx(0.5, abs=1e-9)
    assert res_exact.half_life_steps == pytest.approx(1.0, abs=1e-9)


def test_reproducibility_and_input_validation(tmp_path: Path) -> None:
    x1, y1 = generate_cointegrated_pair(seed=99)
    x2, y2 = generate_cointegrated_pair(seed=99)
    assert np.array_equal(x1, x2)
    assert np.array_equal(y1, y2)

    svg_path = render_cointegration_svg(
        x_series=x1,
        y_series=y1,
        alpha=4.0,
        beta=1.35,
        residuals=y1 - (4.0 + 1.35 * x1),
        title="Test SVG",
        subtitle="Subtitle",
        output_path=tmp_path / "test.svg",
    )
    assert svg_path.exists()
    assert "<svg" in svg_path.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="equal length"):
        engle_granger_test(np.arange(50.0), np.arange(49.0))

    with pytest.raises(ValueError, match="Constant series"):
        adfuller_test(np.ones(50, dtype=np.float64))
