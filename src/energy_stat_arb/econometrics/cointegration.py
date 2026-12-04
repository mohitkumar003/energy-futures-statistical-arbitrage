"""Engle-Granger two-step cointegration, ADF unit-root tests, and OU half-life diagnostics."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
TestKind = Literal["univariate_adf", "engle_granger_coint"]
DeterministicTrend = Literal["n", "c", "ct"]

# MacKinnon (2010, Working Paper 1227) 4-term response-surface coefficients:
# CV(T) = beta_inf + beta_1 / T + beta_2 / T^2 + beta_3 / T^3
_MACKINNON_2010_SURFACE: dict[
    tuple[TestKind, DeterministicTrend],
    dict[str, tuple[float, float, float, float]],
] = {
    ("univariate_adf", "n"): {
        "1%": (-2.56574, -2.2358, -3.627, 0.0),
        "5%": (-1.94100, -0.2686, -3.365, 31.223),
        "10%": (-1.61682, 0.2656, -2.714, 25.364),
    },
    ("univariate_adf", "c"): {
        "1%": (-3.43035, -6.5393, -16.786, -79.433),
        "5%": (-2.86154, -2.8903, -4.234, -40.040),
        "10%": (-2.56677, -1.5384, -2.809, 0.0),
    },
    ("univariate_adf", "ct"): {
        "1%": (-3.95877, -9.0531, -28.428, -134.155),
        "5%": (-3.41049, -4.3904, -9.036, -45.374),
        "10%": (-3.12705, -2.5856, -3.925, -22.380),
    },
    ("engle_granger_coint", "c"): {
        "1%": (-3.89644, -10.9519, -33.527, 0.0),
        "5%": (-3.33613, -6.1101, -6.823, 0.0),
        "10%": (-3.04445, -4.2412, -2.720, 0.0),
    },
    ("engle_granger_coint", "ct"): {
        "1%": (-4.32762, -15.4387, -35.679, 0.0),
        "5%": (-3.78057, -9.5106, -12.074, 0.0),
        "10%": (-3.49631, -7.0815, -7.538, 21.892),
    },
}


def mackinnon_critical_values(
    n_obs: int,
    *,
    test_kind: TestKind,
    trend: DeterministicTrend = "c",
) -> dict[str, float]:
    """Return finite-sample MacKinnon (2010) critical values for N=1 ADF or N=2 EG tests."""
    if n_obs <= 10:
        raise ValueError(f"Sample size n_obs={n_obs} is too small for critical value lookup.")
    key = (test_kind, trend)
    if key not in _MACKINNON_2010_SURFACE:
        raise ValueError(
            f"Unsupported MacKinnon (2010) critical value specification: {test_kind!r}, {trend!r}"
        )
    inv_t = 1.0 / float(n_obs)
    inv_t2 = inv_t * inv_t
    inv_t3 = inv_t2 * inv_t
    return {
        level: b_inf + (b1 * inv_t) + (b2 * inv_t2) + (b3 * inv_t3)
        for level, (b_inf, b1, b2, b3) in _MACKINNON_2010_SURFACE[key].items()
    }


@dataclass(frozen=True, slots=True)
class ADFResult:
    """Result from an Augmented Dickey-Fuller unit-root or cointegration residual test."""

    test_kind: TestKind
    trend: DeterministicTrend
    t_stat: float
    lag_order: int
    n_obs: int
    gamma: float
    critical_values: dict[str, float]
    is_stationary_1pct: bool
    is_stationary_5pct: bool
    is_stationary_10pct: bool


@dataclass(frozen=True, slots=True)
class OUHalfLifeResult:
    """Discrete AR(1) -> continuous Ornstein-Uhlenbeck half-life estimate."""

    phi: float
    kappa: float | None
    half_life_steps: float | None
    is_meaningful: bool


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
    ou_kappa_per_step: float | None
    ou_half_life_steps: float | None
    residual_mean: float
    residual_std: float
    residuals: FloatArray


def _ols_svd(
    design_x: FloatArray,
    target_y: FloatArray,
) -> tuple[FloatArray, FloatArray, float, FloatArray]:
    """Solve OLS via thin SVD and return (coeffs, residuals, rss, diag((X'X)^-1)).

    Avoids squaring the design-matrix condition number from forming (X'X)^-1 explicitly.
    """
    u_mat, singular_vals, vt_mat = np.linalg.svd(design_x, full_matrices=False)
    if singular_vals.size == 0 or singular_vals[0] <= 0.0:
        raise ValueError("Degenerate zero design matrix in OLS regression.")
    rcond_tol = max(design_x.shape) * float(np.finfo(np.float64).eps) * float(singular_vals[0])
    inv_s = np.where(singular_vals > rcond_tol, 1.0 / singular_vals, 0.0)
    coeffs = vt_mat.T @ (inv_s * (u_mat.T @ target_y))
    residuals = target_y - (design_x @ coeffs)
    rss = float(np.dot(residuals, residuals))
    scaled_v = vt_mat * inv_s[:, np.newaxis]
    cov_diag = np.sum(scaled_v * scaled_v, axis=0)
    return coeffs, residuals, rss, cov_diag


def estimate_ou_half_life(
    spread: FloatArray,
    *,
    dt: float = 1.0,
    is_stationary: bool = True,
) -> OUHalfLifeResult:
    """Estimate Ornstein-Uhlenbeck mean-reversion speed and half-life from AR(1) fit.

    Continuous OU: ``du_t = -kappa * (u_t - mu) * dt + sigma * dW_t``.
    Exact discrete sampling at step ``dt`` gives ``u_t = c + phi * u_{t-1} + eta_t``
    where ``phi = exp(-kappa * dt)``. For ``0 < phi < 1``:
    ``kappa = -ln(phi) / dt > 0`` and ``t_{1/2} = +ln(2) / kappa = -dt * ln(2) / ln(phi) > 0``.
    If stationarity is rejected or ``phi`` lies outside ``(0, 1)``, half-life is undefined.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}.")
    arr = np.asarray(spread, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 3:
        raise ValueError("spread must be 1-D with at least 3 observations.")
    u_curr = arr[1:]
    u_prev = arr[:-1]
    ar_design = np.column_stack([np.ones(u_prev.size, dtype=np.float64), u_prev])
    ar_coeffs, _, _, _ = _ols_svd(ar_design, u_curr)
    phi = float(ar_coeffs[1])
    if (not is_stationary) or (not (0.0 < phi < 1.0)):
        return OUHalfLifeResult(
            phi=phi,
            kappa=None,
            half_life_steps=None,
            is_meaningful=False,
        )
    kappa = -math.log(phi) / dt
    half_life = math.log(2.0) / kappa
    return OUHalfLifeResult(
        phi=phi,
        kappa=kappa,
        half_life_steps=half_life,
        is_meaningful=True,
    )


def adfuller_test(
    series: FloatArray,
    *,
    max_lags: int | None = None,
    test_kind: TestKind = "univariate_adf",
    trend: DeterministicTrend = "c",
    include_constant: bool | None = None,
    cv_trend: DeterministicTrend | None = None,
) -> ADFResult:
    """Run Augmented Dickey-Fuller regression with BIC lag selection on a common sample."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 30:
        raise ValueError("Series must be 1-D with at least 30 observations.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Series contains non-finite values.")
    if float(np.std(arr)) == 0.0:
        raise ValueError("Constant series cannot be tested for a unit root.")

    eff_trend: DeterministicTrend = (
        ("c" if include_constant else "n") if include_constant is not None else trend
    )
    eff_cv_trend: DeterministicTrend = cv_trend if cv_trend is not None else eff_trend

    n_total = arr.size
    diff = np.diff(arr)
    schwert_lags = max(1, int(12.0 * (n_total / 100.0) ** 0.25))
    k_max = min(schwert_lags, n_total - 16) if max_lags is None else max_lags
    if k_max < 0 or (n_total - 1 - k_max) < 15:
        raise ValueError(f"Invalid max_lags={k_max} for series length {n_total}.")

    # Common effective sample across all lag orders k in 0..k_max for valid BIC comparison
    start_idx = k_max
    y_dep = diff[start_idx:]
    n_eff = y_dep.size
    y_lag1 = arr[start_idx : n_total - 1]
    time_idx = np.arange(1, n_eff + 1, dtype=np.float64)

    best_bic = math.inf
    best_lag = 0
    best_t_stat = 0.0
    best_gamma = 0.0
    found_valid = False

    for k in range(k_max + 1):
        cols: list[FloatArray] = [y_lag1]
        if eff_trend in ("c", "ct"):
            cols.append(np.ones(n_eff, dtype=np.float64))
        if eff_trend == "ct":
            cols.append(time_idx)
        for j in range(1, k + 1):
            cols.append(diff[start_idx - j : diff.size - j])
        design = np.column_stack(cols)
        n_params = design.shape[1]
        dof = n_eff - n_params
        if dof <= 2:
            continue
        coeffs, _, rss, cov_diag = _ols_svd(design, y_dep)
        sigma2 = max(rss / dof, 1e-18)
        bic = n_eff * math.log(max(rss / n_eff, 1e-18)) + n_params * math.log(n_eff)
        se_gamma = math.sqrt(max(float(cov_diag[0]) * sigma2, 1e-18))
        gamma = float(coeffs[0])
        t_stat = gamma / se_gamma
        if bic < best_bic:
            best_bic = bic
            best_lag = k
            best_t_stat = t_stat
            best_gamma = gamma
            found_valid = True

    if not found_valid:
        raise ValueError(f"No valid lag order with dof > 2 for max_lags={k_max}, n_obs={n_total}.")

    crit = mackinnon_critical_values(n_eff, test_kind=test_kind, trend=eff_cv_trend)
    return ADFResult(
        test_kind=test_kind,
        trend=eff_trend,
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
    level_trend: DeterministicTrend = "c",
    coint_trend: Literal["c", "ct"] = "c",
) -> EngleGrangerResult:
    """Run two-step Engle-Granger cointegration test with MacKinnon (2010) N=2 critical values."""
    y = np.asarray(y_series, dtype=np.float64)
    x = np.asarray(x_series, dtype=np.float64)
    if y.ndim != 1 or x.ndim != 1 or y.size != x.size:
        raise ValueError("y_series and x_series must be 1-D arrays of equal length.")
    if y.size < 40:
        raise ValueError("At least 40 observations are required for Engle-Granger testing.")

    y_lvl_adf = adfuller_test(y, max_lags=max_lags, test_kind="univariate_adf", trend=level_trend)
    x_lvl_adf = adfuller_test(x, max_lags=max_lags, test_kind="univariate_adf", trend=level_trend)
    y_diff_adf = adfuller_test(
        np.diff(y), max_lags=max_lags, test_kind="univariate_adf", trend="c"
    )
    x_diff_adf = adfuller_test(
        np.diff(x), max_lags=max_lags, test_kind="univariate_adf", trend="c"
    )

    both_i1 = (
        (not y_lvl_adf.is_stationary_5pct)
        and (not x_lvl_adf.is_stationary_5pct)
        and y_diff_adf.is_stationary_5pct
        and x_diff_adf.is_stationary_5pct
    )

    # Step 1: OLS y_t = alpha + beta * x_t (+ trend) + u_t
    step1_cols: list[FloatArray] = [np.ones(y.size, dtype=np.float64), x]
    if coint_trend == "ct":
        step1_cols.append(np.arange(1, y.size + 1, dtype=np.float64))
    design = np.column_stack(step1_cols)
    coeffs, residuals, rss, _ = _ols_svd(design, y)
    alpha = float(coeffs[0])
    beta = float(coeffs[1])
    tss = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - (rss / max(tss, 1e-18))

    lvl_corr = float(np.corrcoef(x, y)[0, 1])
    ret_corr = float(np.corrcoef(np.diff(x), np.diff(y))[0, 1])

    # Step 2: ADF without intercept on OLS residuals, evaluated against N=2 MacKinnon CVs
    resid_adf = adfuller_test(
        residuals,
        max_lags=max_lags,
        test_kind="engle_granger_coint",
        trend="n",
        cv_trend=coint_trend,
    )

    is_coint_5 = both_i1 and resid_adf.is_stationary_5pct
    is_coint_1 = both_i1 and resid_adf.is_stationary_1pct

    # Only report half-life when residual stationarity/cointegration holds
    ou_res = estimate_ou_half_life(residuals, is_stationary=is_coint_5)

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
        is_cointegrated_5pct=is_coint_5,
        is_cointegrated_1pct=is_coint_1,
        ou_ar1_phi=ou_res.phi,
        ou_kappa_per_step=ou_res.kappa,
        ou_half_life_steps=ou_res.half_life_steps,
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
