"""Synthetic Engle-Granger two-step cointegration and unit-root analysis (NumPy-native)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
TestKind = Literal["univariate_adf", "engle_granger_coint"]

# MacKinnon (2010) response-surface critical value parameters (constant, no trend):
# CV(T) = beta_inf + beta_1 / T + beta_2 / T^2
_MACKINNON_N2_CONSTANT: dict[str, tuple[float, float, float]] = {
    "1%": (-3.9001, -10.534, -30.03),
    "5%": (-3.3377, -5.967, 0.0),
    "10%": (-3.0462, -4.069, -5.73),
}

# MacKinnon (2010) asymptotic critical values for univariate ADF (N=1, constant, no trend)
_MACKINNON_N1_ASYMPTOTIC: dict[str, float] = {
    "1%": -3.4335,
    "5%": -2.8620,
    "10%": -2.5670,
}


def mackinnon_critical_values(n_obs: int, *, test_kind: TestKind) -> dict[str, float]:
    """Return critical values for univariate ADF (N=1) or Engle-Granger (N=2, constant)."""
    if n_obs <= 10:
        raise ValueError(f"Sample size n_obs={n_obs} is too small for critical value lookup.")
    if test_kind == "univariate_adf":
        return dict(_MACKINNON_N1_ASYMPTOTIC)
    t_float = float(n_obs)
    return {
        level: b_inf + (b1 / t_float) + (b2 / (t_float * t_float))
        for level, (b_inf, b1, b2) in _MACKINNON_N2_CONSTANT.items()
    }


@dataclass(frozen=True, slots=True)
class ADFResult:
    """Result from an Augmented Dickey-Fuller unit-root or cointegration residual test."""

    test_kind: TestKind
    t_stat: float
    lag_order: int
    n_obs: int
    gamma: float
    critical_values: dict[str, float]
    is_stationary_1pct: bool
    is_stationary_5pct: bool
    is_stationary_10pct: bool


@dataclass(frozen=True, slots=True)
class EngleGrangerResult:
    """Complete two-step Engle-Granger cointegration output on two time series."""

    n_obs: int
    alpha: float
    beta_hedge_ratio: float
    ols_r_squared: float
    level_correlation: float
    return_correlation: float
    y_level_adf: ADFResult
    x_level_adf: ADFResult
    y_diff_adf: ADFResult
    x_diff_adf: ADFResult
    residual_coint_adf: ADFResult
    both_i1_5pct: bool
    is_cointegrated_5pct: bool
    is_cointegrated_1pct: bool
    ou_ar1_phi: float
    ou_half_life_steps: float | None
    residual_mean: float
    residual_std: float
    residuals: FloatArray


def _ols_fit(design_x: FloatArray, target_y: FloatArray) -> tuple[FloatArray, FloatArray, float]:
    """Solve OLS beta = (X'X)^-1 X'y stably via least squares."""
    coeffs, _, _, _ = np.linalg.lstsq(design_x, target_y, rcond=None)
    residuals = target_y - (design_x @ coeffs)
    rss = float(np.dot(residuals, residuals))
    return coeffs, residuals, rss


def adfuller_test(
    series: FloatArray,
    *,
    max_lags: int | None = None,
    test_kind: TestKind = "univariate_adf",
    include_constant: bool = True,
) -> ADFResult:
    """Run Augmented Dickey-Fuller regression with BIC lag selection on a common sample."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 30:
        raise ValueError("Series must be 1-D with at least 30 observations.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Series contains non-finite values.")
    if float(np.std(arr)) == 0.0:
        raise ValueError("Constant series cannot be tested for a unit root.")

    n_total = arr.size
    diff = np.diff(arr)
    k_max = (
        int(min(12, max(1, round(12.0 * (n_total / 100.0) ** 0.25))))
        if max_lags is None
        else max_lags
    )
    if k_max < 0 or (n_total - 1 - k_max) < 15:
        raise ValueError(f"Invalid max_lags={k_max} for series length {n_total}.")

    # Common effective sample across all lag orders k in 0..k_max for valid BIC comparison
    start_idx = k_max
    y_dep = diff[start_idx:]
    n_eff = y_dep.size
    y_lag1 = arr[start_idx : n_total - 1]

    best_bic = math.inf
    best_lag = 0
    best_t_stat = 0.0
    best_gamma = 0.0

    for k in range(k_max + 1):
        cols: list[FloatArray] = [y_lag1]
        if include_constant:
            cols.append(np.ones(n_eff, dtype=np.float64))
        for j in range(1, k + 1):
            cols.append(diff[start_idx - j : diff.size - j])
        design = np.column_stack(cols)
        n_params = design.shape[1]
        coeffs, resid, rss = _ols_fit(design, y_dep)
        dof = n_eff - n_params
        if dof <= 2:
            continue
        sigma2 = max(rss / dof, 1e-18)
        bic = n_eff * math.log(max(rss / n_eff, 1e-18)) + n_params * math.log(n_eff)
        xtx_inv = np.linalg.pinv(design.T @ design)
        se_gamma = math.sqrt(max(float(xtx_inv[0, 0]) * sigma2, 1e-18))
        gamma = float(coeffs[0])
        t_stat = gamma / se_gamma
        if bic < best_bic:
            best_bic = bic
            best_lag = k
            best_t_stat = t_stat
            best_gamma = gamma

    crit = mackinnon_critical_values(n_eff, test_kind=test_kind)
    return ADFResult(
        test_kind=test_kind,
        t_stat=best_t_stat,
        lag_order=best_lag,
        n_obs=n_eff,
        gamma=best_gamma,
        critical_values=crit,
        is_stationary_1pct=best_t_stat < crit["1%"],
        is_stationary_5pct=best_t_stat < crit["5%"],
        is_stationary_10pct=best_t_stat < crit["10%"],
    )


def engle_granger_test(
    y_series: FloatArray,
    x_series: FloatArray,
    *,
    max_lags: int | None = None,
) -> EngleGrangerResult:
    """Run two-step Engle-Granger cointegration test with MacKinnon (2010) N=2 critical values."""
    y = np.asarray(y_series, dtype=np.float64)
    x = np.asarray(x_series, dtype=np.float64)
    if y.ndim != 1 or x.ndim != 1 or y.size != x.size:
        raise ValueError("y_series and x_series must be 1-D arrays of equal length.")
    if y.size < 40:
        raise ValueError("At least 40 observations are required for Engle-Granger testing.")

    y_lvl_adf = adfuller_test(y, max_lags=max_lags, test_kind="univariate_adf")
    x_lvl_adf = adfuller_test(x, max_lags=max_lags, test_kind="univariate_adf")
    y_diff_adf = adfuller_test(np.diff(y), max_lags=max_lags, test_kind="univariate_adf")
    x_diff_adf = adfuller_test(np.diff(x), max_lags=max_lags, test_kind="univariate_adf")

    both_i1 = (
        (not y_lvl_adf.is_stationary_5pct)
        and (not x_lvl_adf.is_stationary_5pct)
        and y_diff_adf.is_stationary_5pct
        and x_diff_adf.is_stationary_5pct
    )

    # Step 1: OLS y_t = alpha + beta * x_t + u_t
    design = np.column_stack([np.ones(y.size, dtype=np.float64), x])
    coeffs, residuals, rss = _ols_fit(design, y)
    alpha = float(coeffs[0])
    beta = float(coeffs[1])
    tss = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - (rss / max(tss, 1e-18))

    lvl_corr = float(np.corrcoef(x, y)[0, 1])
    ret_corr = float(np.corrcoef(np.diff(x), np.diff(y))[0, 1])

    # Step 2: ADF on OLS residuals (no intercept since OLS residual has mean 0; N=2 MacKinnon CVs)
    resid_adf = adfuller_test(
        residuals,
        max_lags=max_lags,
        test_kind="engle_granger_coint",
        include_constant=False,
    )

    # AR(1) / OU half-life diagnostics on residual u_t = a + phi * u_{t-1} + eps_t
    u_curr = residuals[1:]
    u_prev = residuals[:-1]
    ar_design = np.column_stack([np.ones(u_prev.size, dtype=np.float64), u_prev])
    ar_coeffs, _, _ = _ols_fit(ar_design, u_curr)
    phi = float(ar_coeffs[1])
    half_life = (-math.log(2.0) / math.log(phi)) if 0.0 < phi < 1.0 else None

    return EngleGrangerResult(
        n_obs=int(y.size),
        alpha=alpha,
        beta_hedge_ratio=beta,
        ols_r_squared=r2,
        level_correlation=lvl_corr,
        return_correlation=ret_corr,
        y_level_adf=y_lvl_adf,
        x_level_adf=x_lvl_adf,
        y_diff_adf=y_diff_adf,
        x_diff_adf=x_diff_adf,
        residual_coint_adf=resid_adf,
        both_i1_5pct=both_i1,
        is_cointegrated_5pct=both_i1 and resid_adf.is_stationary_5pct,
        is_cointegrated_1pct=both_i1 and resid_adf.is_stationary_1pct,
        ou_ar1_phi=phi,
        ou_half_life_steps=half_life,
        residual_mean=float(np.mean(residuals)),
        residual_std=float(np.std(residuals, ddof=1)),
        residuals=residuals,
    )


def generate_cointegrated_pair(
    *,
    n_obs: int = 500,
    x0: float = 70.0,
    alpha: float = 4.0,
    beta: float = 1.35,
    phi: float = 0.85,
    sigma_x: float = 0.80,
    sigma_u: float = 0.45,
    seed: int = 42,
) -> tuple[FloatArray, FloatArray]:
    """Generate a synthetic I(1) pair Y_t = alpha + beta * X_t + u_t with stationary AR(1) u_t."""
    rng = random.Random(seed)
    x = np.empty(n_obs, dtype=np.float64)
    u = np.empty(n_obs, dtype=np.float64)
    x[0] = x0
    u[0] = rng.gauss(0.0, sigma_u)
    for t in range(1, n_obs):
        x[t] = x[t - 1] + rng.gauss(0.0, sigma_x)
        u[t] = phi * u[t - 1] + rng.gauss(0.0, sigma_u)
    y = alpha + beta * x + u
    return x, y


def generate_independent_random_walks(
    *,
    n_obs: int = 500,
    x0: float = 70.0,
    z0: float = 65.0,
    drift_x: float = 0.03,
    drift_z: float = 0.04,
    sigma_x: float = 0.80,
    sigma_z: float = 0.85,
    seed: int = 108,
) -> tuple[FloatArray, FloatArray]:
    """Generate two independent I(1) random walks (not cointegrated, even if correlated)."""
    rng = random.Random(seed)
    x = np.empty(n_obs, dtype=np.float64)
    z = np.empty(n_obs, dtype=np.float64)
    x[0] = x0
    z[0] = z0
    for t in range(1, n_obs):
        x[t] = x[t - 1] + rng.gauss(drift_x, sigma_x)
        z[t] = z[t - 1] + rng.gauss(drift_z, sigma_z)
    return x, z
