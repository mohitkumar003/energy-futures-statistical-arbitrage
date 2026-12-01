"""Unit tests for Stage 1B synthetic Engle-Granger cointegration mathematics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from energy_stat_arb.econometrics.cointegration import (
    adfuller_test,
    engle_granger_test,
    generate_cointegrated_pair,
    generate_independent_random_walks,
    mackinnon_critical_values,
)
from energy_stat_arb.evaluation.plots import render_cointegration_svg


def test_cointegration_critical_values_stricter_than_univariate_adf() -> None:
    adf_cv = mackinnon_critical_values(480, test_kind="univariate_adf")
    eg_cv = mackinnon_critical_values(480, test_kind="engle_granger_coint")
    assert eg_cv["1%"] < adf_cv["1%"]
    assert eg_cv["5%"] < adf_cv["5%"]
    assert eg_cv["10%"] < adf_cv["10%"]
    assert eg_cv["5%"] < -3.33  # MacKinnon (2010) N=2 finite-sample 5% CV


def test_engle_granger_recovers_hedge_ratio_and_detects_stationarity() -> None:
    x, y = generate_cointegrated_pair(n_obs=500, alpha=4.0, beta=1.35, phi=0.85, seed=42)
    res = engle_granger_test(y, x)

    assert res.both_i1_5pct is True
    assert res.beta_hedge_ratio == pytest.approx(1.35, abs=0.06)
    assert res.is_cointegrated_5pct is True
    assert res.is_cointegrated_1pct is True
    assert res.residual_coint_adf.test_kind == "engle_granger_coint"
    assert res.ou_half_life_steps is not None
    assert 2.0 < res.ou_half_life_steps < 10.0


def test_independent_random_walks_not_identified_as_cointegrated() -> None:
    x, z = generate_independent_random_walks(n_obs=500, seed=108)
    res = engle_granger_test(z, x)

    assert res.both_i1_5pct is True
    # Demonstrates spurious level correlation without cointegration
    assert abs(res.level_correlation) > 0.45
    assert abs(res.return_correlation) < 0.15
    assert res.is_cointegrated_5pct is False
    assert res.residual_coint_adf.t_stat > res.residual_coint_adf.critical_values["5%"]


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
