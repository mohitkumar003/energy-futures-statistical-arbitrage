"""DST-safe causal timestamp alignment for 1-minute futures bars."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import polars as pl

from energy_stat_arb.config import AlignmentConfig, InstrumentSpec
from energy_stat_arb.data.schemas import (
    ALIGNED_SNAPSHOT_POLARS_SCHEMA,
    QA_OHLCV_1M_POLARS_SCHEMA,
    empty_polars_frame,
    parse_contract_symbol,
    validate_polars_schema,
)


def align_completed_bars_to_cutoff(
    qa_df: pl.DataFrame,
    instruments: Mapping[str, InstrumentSpec],
    alignment_cfg: AlignmentConfig,
    *,
    two_digit_century: int = 2000,
) -> pl.DataFrame:
    """Align QA-audited 1m bars to the last completed bar ending at/before cutoff (e.g., 14:30 ET).

    Enforces Databento's ``ts_event`` = inclusive bar start convention:
    only bars with ``bar_end_utc <= decision_ts_utc`` and ``staleness_seconds <= max_staleness``
    are eligible. Never computes synthetic VWAP or forward-fills across missing sessions.
    """
    validate_polars_schema(
        qa_df,
        QA_OHLCV_1M_POLARS_SCHEMA,
        table_name="qa_ohlcv_1m",
        non_null_columns=list(QA_OHLCV_1M_POLARS_SCHEMA.keys()),
    )

    valid_bars = qa_df.filter(pl.col("qa_passed"))
    if valid_bars.is_empty():
        return empty_polars_frame(ALIGNED_SNAPSHOT_POLARS_SCHEMA)

    et_tz = ZoneInfo(alignment_cfg.target_timezone)
    cutoff_t = alignment_cfg.decision_cutoff_time_et
    max_stale_sec = alignment_cfg.max_staleness_minutes * 60

    with_et = valid_bars.with_columns(
        pl.col("bar_end_utc").dt.convert_time_zone(alignment_cfg.target_timezone).alias("_end_et")
    ).with_columns(pl.col("_end_et").dt.date().alias("session_date_et"))

    unique_dates = with_et.select("session_date_et").unique()["session_date_et"].to_list()
    cutoff_rows = []
    for session_d in unique_dates:
        decision_et = datetime.combine(session_d, cutoff_t, tzinfo=et_tz)
        decision_utc = decision_et.astimezone(UTC)
        cutoff_rows.append(
            {
                "session_date_et": session_d,
                "decision_ts_et": decision_et,
                "decision_ts_utc": decision_utc,
            }
        )
    cutoff_df = pl.DataFrame(
        cutoff_rows,
        schema={
            "session_date_et": pl.Date(),
            "decision_ts_et": pl.Datetime("ns", alignment_cfg.target_timezone),
            "decision_ts_utc": pl.Datetime("ns", "UTC"),
        },
    )

    causal = (
        with_et.join(cutoff_df, on="session_date_et", how="inner")
        .filter(pl.col("bar_end_utc") <= pl.col("decision_ts_utc"))
        .with_columns(
            ((pl.col("decision_ts_utc") - pl.col("bar_end_utc")).dt.total_seconds()).alias(
                "staleness_seconds"
            )
        )
    )

    if causal.is_empty():
        return empty_polars_frame(ALIGNED_SNAPSHOT_POLARS_SCHEMA)

    cum_vol = causal.group_by(["session_date_et", "raw_symbol"]).agg(
        pl.col("volume").sum().cast(pl.Int64).alias("session_cum_volume_to_cutoff")
    )

    latest_fresh = (
        causal.filter(pl.col("staleness_seconds") <= max_stale_sec)
        .sort(["session_date_et", "raw_symbol", "bar_end_utc"])
        .group_by(["session_date_et", "raw_symbol"], maintain_order=True)
        .last()
        .join(cum_vol, on=["session_date_et", "raw_symbol"], how="inner")
    )

    if latest_fresh.is_empty():
        return empty_polars_frame(ALIGNED_SNAPSHOT_POLARS_SCHEMA)

    years: list[int] = []
    months: list[int] = []
    symbol_rows = latest_fresh.select(["canonical_symbol", "raw_symbol", "session_date_et"])
    for canon, raw_sym, sess_date in symbol_rows.iter_rows():
        spec = instruments.get(canon)
        if spec is None:
            raise KeyError(f"Unknown canonical_symbol {canon!r} not in instruments config.")
        parsed = parse_contract_symbol(
            raw_sym,
            spec.symbol_formats,
            two_digit_century=two_digit_century,
            reference_year=sess_date.year,
        )
        years.append(parsed.delivery_year)
        months.append(parsed.delivery_month)

    aligned = latest_fresh.with_columns(
        pl.Series("delivery_year", years, dtype=pl.Int32),
        pl.Series("delivery_month", months, dtype=pl.Int32),
    ).select(list(ALIGNED_SNAPSHOT_POLARS_SCHEMA.keys()))

    validate_polars_schema(
        aligned,
        ALIGNED_SNAPSHOT_POLARS_SCHEMA,
        table_name="aligned_snapshots",
        non_null_columns=list(ALIGNED_SNAPSHOT_POLARS_SCHEMA.keys()),
    )
    return aligned


def filter_common_exchange_sessions(
    aligned_df: pl.DataFrame,
    required_canonical_symbols: Sequence[str],
) -> pl.DataFrame:
    """Keep only session_date_et values where all required symbols have snapshots (no ffill)."""
    validate_polars_schema(aligned_df, ALIGNED_SNAPSHOT_POLARS_SCHEMA, table_name="aligned")
    req = set(required_canonical_symbols)
    if not req or aligned_df.is_empty():
        return empty_polars_frame(ALIGNED_SNAPSHOT_POLARS_SCHEMA)

    valid_dates = (
        aligned_df.filter(pl.col("canonical_symbol").is_in(list(req)))
        .group_by("session_date_et")
        .agg(pl.col("canonical_symbol").n_unique().alias("_n_syms"))
        .filter(pl.col("_n_syms") == len(req))
        .select("session_date_et")
    )
    return aligned_df.join(valid_dates, on="session_date_et", how="inner").sort(
        ["session_date_et", "canonical_symbol", "raw_symbol"]
    )
