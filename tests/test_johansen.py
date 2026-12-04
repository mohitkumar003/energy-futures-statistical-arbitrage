"""Unit tests for custom NumPy/SciPy Johansen VECM cointegration rank estimation."""

from __future__ import annotations

import numpy as np
import pytest

from energy_stat_arb.econometrics.johansen import (
    DetOrder,
    generate_cointegrated_basket,
    generate_independent_multivariate_walks,
    johansen_critical_values,
    johansen_test,
)


def test_johansen_identifies_rank1_cointegrated_3leg_basket() -> None:
    basket = generate_cointegrated_basket(n_obs=650, weights=(0.60, 0.40), phi=0.78, seed=42)
    res = johansen_test(basket, det_order=0, k_ar_diff=1)

    assert res.rank_trace_5pct == 1
    assert res.rank_max_eig_5pct == 1
    assert res.rank_trace_1pct == 1
    assert res.rank_max_eig_1pct == 1
    assert res.eigenvalues[0] > res.eigenvalues[1]
    assert np.all((res.eigenvalues >= 0.0) & (res.eigenvalues < 1.0))

    # Normalized primary eigenvector [1.0, -0.60, -0.40] recovers known weights
    vec = res.primary_cointegrating_vector(normalized=True)
    assert vec[0] == pytest.approx(1.0, abs=1e-9)
    assert vec[1] == pytest.approx(-0.60, abs=0.05)
    assert vec[2] == pytest.approx(-0.40, abs=0.05)

    # Check stationary spread derived from eigenvector
    spread = basket @ vec
    assert np.std(spread) < 1.2


def test_johansen_detects_rank2_system_with_two_cointegrating_relations() -> None:
    rng = np.random.default_rng(7)
    n = 700
    x0 = 70.0 + np.cumsum(rng.normal(0.0, 0.7, size=n))
    u1 = np.zeros(n, dtype=np.float64)
    u2 = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        u1[t] = 0.70 * u1[t - 1] + float(rng.normal(0.0, 0.3))
        u2[t] = 0.65 * u2[t - 1] + float(rng.normal(0.0, 0.3))
    x1 = 2.0 + 1.2 * x0 + u1
    x2 = -3.0 + 0.8 * x0 + u2
    system = np.column_stack([x0, x1, x2])

    res = johansen_test(system, det_order=0, k_ar_diff=1)
    assert res.rank_trace_5pct == 2
    assert res.rank_max_eig_5pct == 2


def test_johansen_rejects_independent_multivariate_random_walks() -> None:
    walks = generate_independent_multivariate_walks(n_obs=600, n_series=3, seed=108)
    res = johansen_test(walks, det_order=0, k_ar_diff=1)

    assert res.rank_trace_5pct == 0
    assert res.rank_max_eig_5pct == 0
    assert res.trace_stats[0] < res.trace_crit_vals[0, 1]


def test_johansen_deterministic_orders_and_table_matches_published() -> None:
    basket = generate_cointegrated_basket(n_obs=500, seed=17)
    orders: tuple[DetOrder, ...] = (-1, 0, 1)
    for order in orders:
        res = johansen_test(basket, det_order=order, k_ar_diff=1)
        assert res.det_order == order
        assert res.trace_stats.shape == (3,)
        assert res.max_eig_stats.shape == (3,)

    trace_cv, max_cv = johansen_critical_values(3, det_order=0)
    # Exact MacKinnon-Haug-Michelis (1999) 5% values (col 1) for m=3, det_order=0
    assert trace_cv[0, 1] == pytest.approx(29.7961, abs=1e-4)
    assert trace_cv[1, 1] == pytest.approx(15.4943, abs=1e-4)
    assert trace_cv[2, 1] == pytest.approx(3.8415, abs=1e-4)
    assert max_cv[0, 1] == pytest.approx(21.1314, abs=1e-4)


def test_johansen_rejects_collinear_degenerate_and_short_inputs() -> None:
    rng = np.random.default_rng(1)
    base = np.cumsum(rng.normal(size=200))
    collinear = np.column_stack([base, 2.0 * base + 5.0, rng.normal(size=200)])
    with pytest.raises(ValueError, match="Collinear or constant"):
        johansen_test(collinear)

    with pytest.raises(ValueError, match="2 <= n_series <= 12"):
        johansen_test(np.ones((200, 1), dtype=np.float64))

    with pytest.raises(ValueError, match="Insufficient observations"):
        johansen_test(np.ones((15, 2), dtype=np.float64), k_ar_diff=2)

    bad = generate_independent_multivariate_walks(n_obs=100, n_series=2)
    bad[10, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        johansen_test(bad)
