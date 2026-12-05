"""Causal rolling/expanding hedge-ratio estimation and Z-score spread signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
WindowMode = Literal["rolling", "expanding"]


@dataclass(frozen=True, slots=True)
class SignalConfig:
    """Validated parameters for strictly causal spread-trading signal generation."""

    window_mode: WindowMode = "rolling"
    lookback_window: int = 120
    min_periods: int = 60
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float | None = 4.5
    max_holding_bars: int | None = None
    freeze_hedge_while_open: bool = True

    def __post_init__(self) -> None:
        if self.min_periods < 20:
            raise ValueError(f"min_periods must be >= 20, got {self.min_periods}.")
        if self.window_mode == "rolling" and self.lookback_window < self.min_periods:
            raise ValueError(
                f"lookback_window ({self.lookback_window}) must be >= min_periods "
                f"({self.min_periods})."
            )
        if self.exit_z < 0.0 or self.entry_z <= self.exit_z:
            raise ValueError(
                f"Expected 0 <= exit_z < entry_z, got exit_z={self.exit_z}, entry_z={self.entry_z}."
            )
        if self.stop_z is not None and self.stop_z <= self.entry_z:
            raise ValueError(
                f"stop_z ({self.stop_z}) must exceed entry_z ({self.entry_z})."
            )
        if self.max_holding_bars is not None and self.max_holding_bars < 1:
            raise ValueError("max_holding_bars must be >= 1 when specified.")


@dataclass(frozen=True, slots=True)
class CausalSignalSeries:
    """Causal per-bar estimates and discrete spread position targets (+1 long, -1 short, 0 flat)."""

    alphas: FloatArray
    betas: FloatArray
    spreads: FloatArray
    z_scores: FloatArray
    target_positions: IntArray
    active_hedge_ratios: FloatArray


def _causal_ols_stats(y_hist: FloatArray, x_hist: FloatArray) -> tuple[float, float, float, float]:
    """Fit Y = alpha + beta*X strictly on past history and return (alpha, beta, mean_u, std_u)."""
    x_mean = float(np.mean(x_hist))
    y_mean = float(np.mean(y_hist))
    dx = x_hist - x_mean
    dy = y_hist - y_mean
    var_x = float(np.dot(dx, dx))
    if var_x <= 1e-12:
        return y_mean, 0.0, 0.0, 0.0
    beta = float(np.dot(dx, dy) / var_x)
    alpha = y_mean - beta * x_mean
    resid = y_hist - (alpha + beta * x_hist)
    mu_u = float(np.mean(resid))
    sigma_u = float(np.std(resid, ddof=1))
    return alpha, beta, mu_u, sigma_u


def generate_causal_spread_signals(
    y_series: FloatArray,
    x_series: FloatArray,
    cfg: SignalConfig | None = None,
    *,
    trading_start_idx: int = 0,
) -> CausalSignalSeries:
    """Compute causal hedge ratios, Z-scores, and entry/exit positions with zero look-ahead.

    At bar ``t``, parameters ``(alpha_t, beta_t, mu_t, sigma_t)`` are estimated strictly
    from ``[start_idx .. t - 1]`` and applied to observation ``t`` to form ``z_scores[t]``.
    Trading state initializes flat (``curr_pos = 0``) at ``trading_start_idx`` so historical
    observations prior to ``trading_start_idx`` warm up parameter estimates without carrying
    stale pre-boundary positions into an evaluation window.
    """
    config = cfg if cfg is not None else SignalConfig()
    y = np.asarray(y_series, dtype=np.float64)
    x = np.asarray(x_series, dtype=np.float64)
    if y.ndim != 1 or x.ndim != 1 or y.size != x.size:
        raise ValueError("y_series and x_series must be 1-D arrays of equal length.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
        raise ValueError("y_series and x_series must contain only finite values.")

    n = y.size
    if n <= config.min_periods:
        raise ValueError(
            f"Series length {n} must exceed min_periods={config.min_periods}."
        )
    if not (0 <= trading_start_idx < n):
        raise ValueError(
            f"trading_start_idx ({trading_start_idx}) must satisfy 0 <= trading_start_idx < {n}."
        )

    alphas = np.full(n, np.nan, dtype=np.float64)
    betas = np.full(n, np.nan, dtype=np.float64)
    spreads = np.full(n, np.nan, dtype=np.float64)
    z_scores = np.full(n, np.nan, dtype=np.float64)
    positions = np.zeros(n, dtype=np.int64)
    active_betas = np.zeros(n, dtype=np.float64)

    curr_pos = 0
    active_beta = 0.0
    hold_bars = 0

    for t in range(config.min_periods, n):
        start_idx = 0 if config.window_mode == "expanding" else max(0, t - config.lookback_window)
        alpha_t, beta_t, mu_u, sigma_u = _causal_ols_stats(y[start_idx:t], x[start_idx:t])
        spread_t = float(y[t] - (alpha_t + beta_t * x[t]))
        alphas[t] = alpha_t
        betas[t] = beta_t
        spreads[t] = spread_t

        if sigma_u <= 1e-12:
            curr_pos = 0
            active_beta = 0.0
            hold_bars = 0
            positions[t] = 0
            active_betas[t] = 0.0
            continue

        z_t = (spread_t - mu_u) / sigma_u
        z_scores[t] = z_t

        if t < trading_start_idx:
            curr_pos = 0
            active_beta = 0.0
            hold_bars = 0
            positions[t] = 0
            active_betas[t] = 0.0
            continue

        if curr_pos == 0:
            in_stop_zone = config.stop_z is not None and abs(z_t) >= config.stop_z
            if not in_stop_zone:
                if z_t <= -config.entry_z:
                    curr_pos = 1
                    active_beta = beta_t
                    hold_bars = 0
                elif z_t >= config.entry_z:
                    curr_pos = -1
                    active_beta = beta_t
                    hold_bars = 0
        else:
            hold_bars += 1
            hit_mean_revert = (curr_pos == 1 and z_t >= -config.exit_z) or (
                curr_pos == -1 and z_t <= config.exit_z
            )
            hit_stop = config.stop_z is not None and (
                (curr_pos == 1 and z_t <= -config.stop_z)
                or (curr_pos == -1 and z_t >= config.stop_z)
            )
            hit_max_hold = (
                config.max_holding_bars is not None and hold_bars >= config.max_holding_bars
            )
            if hit_mean_revert or hit_stop or hit_max_hold:
                curr_pos = 0
                active_beta = 0.0
                hold_bars = 0
            elif not config.freeze_hedge_while_open:
                active_beta = beta_t

        positions[t] = curr_pos
        active_betas[t] = active_beta if curr_pos != 0 else 0.0

    return CausalSignalSeries(
        alphas=alphas,
        betas=betas,
        spreads=spreads,
        z_scores=z_scores,
        target_positions=positions,
        active_hedge_ratios=active_betas,
    )
