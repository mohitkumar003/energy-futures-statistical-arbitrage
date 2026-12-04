"""Custom NumPy/SciPy Johansen (1991, 1995) VECM cointegration rank estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import linalg

FloatArray = NDArray[np.float64]
DetOrder = Literal[-1, 0, 1]

# MacKinnon, Haug & Michelis (1999) asymptotic critical values [90%, 95%, 99%] for (n - r) = 1..12
# Trace test critical values (det_order = -1, 0, 1)
_TRACE_CV_NONE = np.array(
    [
        [2.9762, 4.1296, 6.9406],
        [10.4741, 12.3212, 16.3640],
        [21.7781, 24.2761, 29.5147],
        [37.0339, 40.1749, 46.5716],
        [56.2839, 60.0627, 67.6367],
        [79.5329, 83.9383, 92.7136],
        [106.7351, 111.7797, 121.7375],
        [137.9954, 143.6691, 154.7977],
        [173.2292, 179.5199, 191.8122],
        [212.4721, 219.4051, 232.8291],
        [255.6732, 263.2603, 277.9962],
        [302.9054, 311.1288, 326.9716],
    ],
    dtype=np.float64,
)

_TRACE_CV_CONST = np.array(
    [
        [2.7055, 3.8415, 6.6349],
        [13.4294, 15.4943, 19.9349],
        [27.0669, 29.7961, 35.4628],
        [44.4929, 47.8545, 54.6815],
        [65.8202, 69.8189, 77.8202],
        [91.1090, 95.7542, 104.9637],
        [120.3673, 125.6185, 135.9825],
        [153.6341, 159.5290, 171.0905],
        [190.8714, 197.3772, 210.0366],
        [232.1030, 239.2468, 253.2526],
        [277.3740, 285.1402, 300.2821],
        [326.5354, 334.9795, 351.2150],
    ],
    dtype=np.float64,
)

_TRACE_CV_TREND = np.array(
    [
        [2.7055, 3.8415, 6.6349],
        [16.1619, 18.3985, 23.1485],
        [32.0645, 35.0116, 41.0815],
        [51.6492, 55.2459, 62.5202],
        [75.1027, 79.3422, 87.7748],
        [102.4674, 107.3429, 116.9829],
        [133.7852, 139.2780, 150.0778],
        [169.0618, 175.1584, 187.1891],
        [208.3582, 215.1268, 228.2226],
        [251.6293, 259.0267, 273.3838],
        [298.8836, 306.8988, 322.4264],
        [350.1125, 358.7190, 375.3203],
    ],
    dtype=np.float64,
)

# Maximum eigenvalue test critical values [90%, 95%, 99%] for (n - r) = 1..12
_MAXEIG_CV_NONE = np.array(
    [
        [2.9762, 4.1296, 6.9406],
        [9.4748, 11.2246, 15.0923],
        [15.7175, 17.7961, 22.2519],
        [21.8370, 24.1592, 29.0609],
        [27.9160, 30.4428, 35.7359],
        [33.9271, 36.6301, 42.2333],
        [39.9085, 42.7679, 48.6606],
        [45.8930, 48.8795, 55.0335],
        [51.8528, 54.9629, 61.3449],
        [57.7954, 61.0404, 67.6415],
        [63.7248, 67.0756, 73.8856],
        [69.6513, 73.0946, 80.0937],
    ],
    dtype=np.float64,
)

_MAXEIG_CV_CONST = np.array(
    [
        [2.7055, 3.8415, 6.6349],
        [12.2971, 14.2639, 18.5200],
        [18.8928, 21.1314, 25.8650],
        [25.1236, 27.5858, 32.7172],
        [31.2379, 33.8777, 39.3693],
        [37.2786, 40.0763, 45.8662],
        [43.2947, 46.2299, 52.3069],
        [49.2855, 52.3622, 58.6634],
        [55.2412, 58.4332, 64.9960],
        [61.2041, 64.5040, 71.2525],
        [67.1307, 70.5392, 77.4877],
        [73.0563, 76.5734, 83.7105],
    ],
    dtype=np.float64,
)

_MAXEIG_CV_TREND = np.array(
    [
        [2.7055, 3.8415, 6.6349],
        [15.0006, 17.1481, 21.7465],
        [21.8731, 24.2522, 29.2631],
        [28.2398, 30.8151, 36.1930],
        [34.4202, 37.1646, 42.8612],
        [40.5244, 43.4183, 49.4095],
        [46.5583, 49.5875, 55.8171],
        [52.5858, 55.7302, 62.1741],
        [58.5316, 61.8051, 68.5030],
        [64.5292, 67.9040, 74.7434],
        [70.4630, 73.9355, 81.0678],
        [76.4081, 79.9878, 87.2395],
    ],
    dtype=np.float64,
)

_TRACE_TABLES: dict[DetOrder, FloatArray] = {
    -1: _TRACE_CV_NONE,
    0: _TRACE_CV_CONST,
    1: _TRACE_CV_TREND,
}
_MAXEIG_TABLES: dict[DetOrder, FloatArray] = {
    -1: _MAXEIG_CV_NONE,
    0: _MAXEIG_CV_CONST,
    1: _MAXEIG_CV_TREND,
}


@dataclass(frozen=True, slots=True)
class JohansenResult:
    """Output from Johansen reduced-rank VECM cointegration estimation."""

    n_obs_effective: int
    n_series: int
    det_order: DetOrder
    k_ar_diff: int
    eigenvalues: FloatArray
    trace_stats: FloatArray
    max_eig_stats: FloatArray
    trace_crit_vals: FloatArray  # shape (n_series, 3) for [90%, 95%, 99%]
    max_eig_crit_vals: FloatArray  # shape (n_series, 3) for [90%, 95%, 99%]
    eigenvectors: FloatArray  # columns satisfy beta' S_kk beta = I
    normalized_eigenvectors: FloatArray  # columns scaled so leading non-zero entry == 1.0
    loadings_alpha: FloatArray  # alpha = S_0k beta (speed-of-adjustment matrix)
    rank_trace_5pct: int
    rank_max_eig_5pct: int
    rank_trace_1pct: int
    rank_max_eig_1pct: int

    def primary_cointegrating_vector(self, *, normalized: bool = True) -> FloatArray:
        """Return the highest-eigenvalue cointegrating vector beta[:, 0]."""
        mat = self.normalized_eigenvectors if normalized else self.eigenvectors
        return mat[:, 0].copy()


def johansen_critical_values(
    n_variables: int,
    *,
    det_order: DetOrder,
) -> tuple[FloatArray, FloatArray]:
    """Return [90%, 95%, 99%] (trace, max_eig) critical-value tables for 1..n_variables."""
    if not (1 <= n_variables <= 12):
        raise ValueError(f"Critical values only tabulated for 1 <= n <= 12, got {n_variables}.")
    if det_order not in _TRACE_TABLES:
        raise ValueError(f"Unsupported det_order={det_order}; expected -1, 0, or 1.")
    trace_tbl = np.array(
        [_TRACE_TABLES[det_order][n_variables - r - 1] for r in range(n_variables)]
    )
    maxeig_tbl = np.array(
        [_MAXEIG_TABLES[det_order][n_variables - r - 1] for r in range(n_variables)]
    )
    return trace_tbl, maxeig_tbl


def _detrend_polynomial(arr: FloatArray, order: int) -> FloatArray:
    """Project out polynomial deterministic terms (order -1=none, 0=constant, 1=linear)."""
    if order < 0:
        return arr
    n = arr.shape[0]
    t_grid = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    design = np.vander(t_grid, order + 1)
    coeffs, _, _, _ = np.linalg.lstsq(design, arr, rcond=None)
    return arr - (design @ coeffs)


def _concentrate_out(target: FloatArray, nuisance: FloatArray) -> FloatArray:
    """Regress target on nuisance lagged differences via stable least squares."""
    if nuisance.size == 0 or nuisance.shape[1] == 0:
        return target
    coeffs, _, _, _ = np.linalg.lstsq(nuisance, target, rcond=None)
    return target - (nuisance @ coeffs)


def _inv_sqrt_spd(mat: FloatArray, *, name: str) -> tuple[FloatArray, FloatArray]:
    """Compute symmetric inverse and inverse-square-root of SPD moment matrix with rank check."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = linalg.eigh(sym)
    max_eig = float(np.max(eigvals))
    if max_eig <= 0.0:
        raise ValueError(f"Moment matrix {name} is zero or indefinite (max eig={max_eig:.3e}).")
    min_eig = float(np.min(eigvals))
    tol = max(1e-12 * max_eig, 1e-15)
    if min_eig <= tol:
        raise ValueError(
            f"Collinear or constant series detected in Johansen {name} "
            f"(min eigenvalue {min_eig:.3e} <= {tol:.3e})."
        )
    inv_sqrt = (eigvecs / np.sqrt(eigvals)) @ eigvecs.T
    inv = (eigvecs / eigvals) @ eigvecs.T
    return inv_sqrt, inv


def select_cointegration_rank(
    stats: FloatArray,
    crit_vals: FloatArray,
    *,
    alpha_level: Literal["10%", "5%", "1%"] = "5%",
) -> int:
    """Run sequential Johansen rank test H0(rank <= r) from r=0 upward."""
    col_idx = {"10%": 0, "5%": 1, "1%": 2}[alpha_level]
    rank = 0
    for r in range(stats.shape[0]):
        if float(stats[r]) < float(crit_vals[r, col_idx]):
            break
        rank += 1
    return rank


def johansen_test(
    series_matrix: FloatArray,
    *,
    det_order: DetOrder = 0,
    k_ar_diff: int = 1,
) -> JohansenResult:
    """Run Johansen trace & maximum-eigenvalue reduced-rank VECM cointegration analysis.

    Deterministic specifications follow Lütkepohl (2005) / MacKinnon-Haug-Michelis (1999):
    - ``det_order=-1``: No constant or linear trend (zero equilibrium intercept).
    - ``det_order=0``: Constant inside cointegrating space, no linear drift in levels.
    - ``det_order=1``: Constant + linear deterministic trend allowed.
    """
    y = np.asarray(series_matrix, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError(f"series_matrix must be 2-D (n_obs, n_series), got shape {y.shape}.")
    n_obs, m = y.shape
    if not (2 <= m <= 12):
        raise ValueError(f"Johansen test requires 2 <= n_series <= 12, got {m}.")
    if k_ar_diff < 0:
        raise ValueError(f"k_ar_diff must be non-negative, got {k_ar_diff}.")
    if not np.all(np.isfinite(y)):
        raise ValueError("series_matrix contains non-finite values.")

    n_eff = n_obs - 1 - k_ar_diff
    if n_eff <= m * (k_ar_diff + 1) + 10:
        raise ValueError(
            f"Insufficient observations (n_eff={n_eff}) for {m} series and k_ar_diff={k_ar_diff}."
        )

    # Concentrate deterministic terms out of levels and first differences cleanly
    sub_order = 0 if det_order >= 0 else -1
    y_det = _detrend_polynomial(y, det_order)
    dy = np.diff(y_det, axis=0)

    # Build lagged difference matrix Z_t = [dY_{t-1}, ..., dY_{t-k_ar_diff}]
    dy_curr = dy[k_ar_diff:]
    y_lag1 = y_det[k_ar_diff : n_obs - 1]
    if k_ar_diff > 0:
        lag_blocks = [
            dy[k_ar_diff - j : dy.shape[0] - j] for j in range(1, k_ar_diff + 1)
        ]
        z_lags = _detrend_polynomial(np.hstack(lag_blocks), sub_order)
    else:
        z_lags = np.empty((n_eff, 0), dtype=np.float64)

    r0 = _concentrate_out(_detrend_polynomial(dy_curr, sub_order), z_lags)
    rk = _concentrate_out(_detrend_polynomial(y_lag1, sub_order), z_lags)

    # Reduced-rank canonical correlations via symmetric SPD whitening
    inv_t = 1.0 / float(n_eff)
    s00 = (r0.T @ r0) * inv_t
    skk = (rk.T @ rk) * inv_t
    sk0 = (rk.T @ r0) * inv_t

    skk_inv_sqrt, _ = _inv_sqrt_spd(skk, name="S_kk")
    _, s00_inv = _inv_sqrt_spd(s00, name="S_00")

    canonical_mat = skk_inv_sqrt @ sk0 @ s00_inv @ sk0.T @ skk_inv_sqrt
    canonical_sym = 0.5 * (canonical_mat + canonical_mat.T)
    eigvals_asc, eigvecs_white = linalg.eigh(canonical_sym)

    order_desc = np.argsort(eigvals_asc)[::-1]
    raw_eigs = eigvals_asc[order_desc]
    lambdas = np.clip(raw_eigs, 0.0, 1.0 - 1e-15)

    # Transform back: beta = S_kk^{-1/2} V so beta' S_kk beta == I_m
    beta = skk_inv_sqrt @ eigvecs_white[:, order_desc]
    alpha = sk0.T @ beta  # S_0k @ beta

    # Normalize each eigenvector by its leading non-negligible entry for readable spread weights
    norm_beta = beta.copy()
    for col in range(m):
        vec = norm_beta[:, col]
        nonzero_idx = np.flatnonzero(np.abs(vec) > 1e-10)
        pivot_idx = int(nonzero_idx[0]) if nonzero_idx.size > 0 else 0
        denom = float(vec[pivot_idx])
        if abs(denom) > 1e-12:
            norm_beta[:, col] = vec / denom

    log_one_minus = np.log(1.0 - lambdas)
    trace_stats = np.array([-float(n_eff) * float(np.sum(log_one_minus[r:])) for r in range(m)])
    max_eig_stats = np.array([-float(n_eff) * float(log_one_minus[r]) for r in range(m)])

    trace_cv, maxeig_cv = johansen_critical_values(m, det_order=det_order)
    rank_trace = select_cointegration_rank(trace_stats, trace_cv, alpha_level="5%")
    rank_maxeig = select_cointegration_rank(max_eig_stats, maxeig_cv, alpha_level="5%")
    rank_trace_1 = select_cointegration_rank(trace_stats, trace_cv, alpha_level="1%")
    rank_maxeig_1 = select_cointegration_rank(max_eig_stats, maxeig_cv, alpha_level="1%")

    return JohansenResult(
        n_obs_effective=n_eff,
        n_series=m,
        det_order=det_order,
        k_ar_diff=k_ar_diff,
        eigenvalues=lambdas,
        trace_stats=trace_stats,
        max_eig_stats=max_eig_stats,
        trace_crit_vals=trace_cv,
        max_eig_crit_vals=maxeig_cv,
        eigenvectors=beta,
        normalized_eigenvectors=norm_beta,
        loadings_alpha=alpha,
        rank_trace_5pct=rank_trace,
        rank_max_eig_5pct=rank_maxeig,
        rank_trace_1pct=rank_trace_1,
        rank_max_eig_1pct=rank_maxeig_1,
    )


def generate_cointegrated_basket(
    *,
    n_obs: int = 600,
    weights: tuple[float, float] = (0.6, 0.4),
    intercept: float = 5.0,
    phi: float = 0.80,
    seed: int = 42,
) -> FloatArray:
    """Generate a synthetic 3-series I(1) basket Y_0 - w1*Y_1 - w2*Y_2 = c + u_t (rank=1)."""
    rng = np.random.default_rng(seed)
    y1 = np.cumsum(rng.normal(0.0, 0.75, size=n_obs)) + 68.0
    y2 = np.cumsum(rng.normal(0.0, 0.80, size=n_obs)) + 72.0
    u = np.empty(n_obs, dtype=np.float64)
    u[0] = float(rng.normal(0.0, 0.35))
    for t in range(1, n_obs):
        u[t] = phi * u[t - 1] + float(rng.normal(0.0, 0.35))
    y0 = intercept + weights[0] * y1 + weights[1] * y2 + u
    return np.column_stack([y0, y1, y2])


def generate_independent_multivariate_walks(
    *,
    n_obs: int = 600,
    n_series: int = 3,
    seed: int = 108,
) -> FloatArray:
    """Generate independent I(1) random walks with true cointegration rank == 0."""
    rng = np.random.default_rng(seed)
    increments = rng.normal(0.0, 0.80, size=(n_obs, n_series))
    return 70.0 + np.cumsum(increments, axis=0)


def check_orthogonality_error(result: JohansenResult, s_kk: FloatArray) -> float:
    """Diagnostic helper returning ||beta' S_kk beta - I||_F (zero under exact whitening)."""
    gram = result.eigenvectors.T @ s_kk @ result.eigenvectors
    return float(math.sqrt(float(np.sum((gram - np.eye(result.n_series)) ** 2))))
