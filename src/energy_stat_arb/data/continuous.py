"""Causal futures contract rolling and separation of unadjusted levels vs. P&L changes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray

from energy_stat_arb.config import OpenInterestPolicyConfig
from energy_stat_arb.data.schemas import (
    ALIGNED_SNAPSHOT_POLARS_SCHEMA,
    OPEN_INTEREST_POLARS_SCHEMA,
    validate_polars_schema,
)

FloatArray = NDArray[np.float64]


def filter_causal_open_interest(
    oi_df: pl.DataFrame,
    *,
    session_date_et: date,
    decision_ts_utc: datetime,
    policy: OpenInterestPolicyConfig,
) -> pl.DataFrame:
    """Filter Open Interest observations strictly available before decision_ts_utc.

    Enforces ``ts_available_utc <= decision_ts_utc`` and (when ``disallow_same_day_oi``
    is enabled) ``ts_ref < session_date_et``, returning the most recent eligible reference
    date per ``raw_symbol``.
    """
    oi_cols = list(OPEN_INTEREST_POLARS_SCHEMA.keys())
    view = oi_df.select(oi_cols)
    validate_polars_schema(view, OPEN_INTEREST_POLARS_SCHEMA, table_name="open_interest")

    cond = pl.lit(True)
    if policy.require_ts_available_le_decision:
        cond = cond & (pl.col("ts_available_utc") <= decision_ts_utc)
    if policy.disallow_same_day_oi:
        cond = cond & (pl.col("ts_ref") < session_date_et)

    eligible = view.filter(cond)
    if eligible.is_empty():
        return eligible
    return (
        eligible.sort(["raw_symbol", "ts_ref", "ts_available_utc"])
        .group_by("raw_symbol", maintain_order=True)
        .last()
    )


def count_business_days(start_date: date, end_date: date, holidays: set[date] | None = None) -> int:
    """Count trading business days strictly after start_date up to and including end_date."""
    if end_date <= start_date:
        return 0
    hols = holidays or set()
    days = 0
    cur = start_date + timedelta(days=1)
    while cur <= end_date:
        if cur.weekday() < 5 and cur not in hols:
            days += 1
        cur += timedelta(days=1)
    return days


@dataclass(frozen=True, slots=True)
class ContinuousLegSeries:
    """Separated unadjusted cointegration levels and roll-free contract P&L increments."""

    session_dates: tuple[date, ...]
    active_symbols: tuple[str, ...]
    unadjusted_coint_levels: FloatArray
    roll_free_pnl_changes: FloatArray
    is_roll_date: tuple[bool, ...]


def build_causal_continuous_leg(
    aligned_df: pl.DataFrame,
    *,
    canonical_symbol: str,
    contract_ltd_dates: Mapping[str, date],
    roll_buffer_bd: int = 3,
    holidays: set[date] | None = None,
) -> ContinuousLegSeries:
    """Construct causal M1 front-contract series without back-adjustment P&L leakage.

    On each ``session_date_et``, picks the earliest-delivery contract with
    ``days_to_ltd_bd > roll_buffer_bd``. ``unadjusted_coint_levels`` holds the raw contract
    close for econometric analysis; ``roll_free_pnl_changes[t]`` computes the price change
    strictly within the contract held from ``t-1 -> t`` (0.0 on the entry day of a new roll
    if the rolled-to contract was not observed on ``t-1``—zero phantom roll-gap P&L).
    """
    validate_polars_schema(
        aligned_df, ALIGNED_SNAPSHOT_POLARS_SCHEMA, table_name="aligned_snapshots"
    )
    leg = aligned_df.filter(pl.col("canonical_symbol") == canonical_symbol).sort(
        ["session_date_et", "delivery_year", "delivery_month", "raw_symbol"]
    )
    if leg.is_empty():
        raise ValueError(f"No aligned bars found for canonical_symbol={canonical_symbol!r}.")

    # Group snapshots by session_date_et
    by_date: dict[date, list[tuple[int, int, str, float]]] = {}
    for row in leg.select(
        ["session_date_et", "delivery_year", "delivery_month", "raw_symbol", "close"]
    ).iter_rows():
        sess_d, d_yr, d_mo, raw_sym, close_px = row
        by_date.setdefault(sess_d, []).append((d_yr, d_mo, raw_sym, float(close_px)))

    dates_sorted = sorted(by_date.keys())
    selected_syms: list[str] = []
    raw_levels: list[float] = []
    pnl_changes: list[float] = []
    roll_flags: list[bool] = []

    prev_sym: str | None = None
    prev_prices_by_sym: dict[str, float] = {}

    for sess_d in dates_sorted:
        candidates = sorted(by_date[sess_d], key=lambda item: (item[0], item[1], item[2]))
        chosen: tuple[int, int, str, float] | None = None
        for cand in candidates:
            ltd = contract_ltd_dates.get(cand[2])
            if ltd is None:
                raise KeyError(f"Missing LTD expiry date for contract {cand[2]!r}.")
            if count_business_days(sess_d, ltd, holidays=holidays) > roll_buffer_bd:
                chosen = cand
                break
        if chosen is None:
            chosen = candidates[-1]  # fallback to furthest listed contract if near expiry

        _, _, sym, close_px = chosen
        curr_prices_by_sym = {c[2]: c[3] for c in candidates}
        rolled = prev_sym is not None and sym != prev_sym
        if prev_sym is None:
            dp = 0.0
        elif rolled and prev_sym in curr_prices_by_sym and prev_sym in prev_prices_by_sym:
            # Position held overnight from t-1 to t was prev_sym; roll happens at t cutoff
            dp = curr_prices_by_sym[prev_sym] - prev_prices_by_sym[prev_sym]
        elif (not rolled) and sym in prev_prices_by_sym:
            dp = close_px - prev_prices_by_sym[sym]
        else:
            dp = 0.0

        selected_syms.append(sym)
        raw_levels.append(close_px)
        pnl_changes.append(dp)
        roll_flags.append(rolled)

        prev_sym = sym
        prev_prices_by_sym = curr_prices_by_sym

    return ContinuousLegSeries(
        session_dates=tuple(dates_sorted),
        active_symbols=tuple(selected_syms),
        unadjusted_coint_levels=np.asarray(raw_levels, dtype=np.float64),
        roll_free_pnl_changes=np.asarray(pnl_changes, dtype=np.float64),
        is_roll_date=tuple(roll_flags),
    )
