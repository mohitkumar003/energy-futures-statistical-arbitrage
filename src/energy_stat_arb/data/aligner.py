"""DST-safe, calendar-aware causal timestamp alignment for 1-minute futures bars."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import polars as pl

from energy_stat_arb.config import (
    AlignmentConfig,
    ExchangeCode,
    ExchangeSessionConfig,
    InstrumentSpec,
)
from energy_stat_arb.data.schemas import (
    ALIGNED_SNAPSHOT_POLARS_SCHEMA,
    QA_OHLCV_1M_POLARS_SCHEMA,
    empty_polars_frame,
    parse_contract_symbol,
    validate_polars_schema,
)


def _map_overnight_trade_date(
    local_dt: datetime,
    *,
    regular_open_local: time,
    regular_close_local: time,
) -> date:
    """Map an exchange-local timestamp to its trading session date.

    For overnight Globex-style sessions (e.g., 18:00 ET open -> 17:00 ET close), bars ending
    on or after the evening open belong to the next trading weekday (Sunday evening -> Monday).
    """
    local_d = local_dt.date()
    if regular_open_local >= regular_close_local and local_dt.time() >= regular_open_local:
        candidate = local_d + timedelta(days=1)
        while candidate.weekday() >= 5:
            candidate += timedelta(days=1)
        return candidate
    return local_d


def align_completed_bars_to_cutoff(
    qa_df: pl.DataFrame,
    instruments: Mapping[str, InstrumentSpec],
    alignment_cfg: AlignmentConfig,
    *,
    calendars: Mapping[ExchangeCode, ExchangeSessionConfig] | None = None,
    two_digit_century: int = 2000,
) -> pl.DataFrame:
    """Align QA-audited 1m bars to the last completed bar ending at/before cutoff (e.g., 14:30 ET).

    Enforces ``ts_event`` = inclusive bar start semantics:
    only bars with ``bar_end_utc <= decision_ts_utc`` and ``staleness_seconds <= max_staleness``
    are eligible. When ``calendars`` are supplied, exchange holidays are dropped, early closes
    bound ``decision_ts_utc``, and overnight sessions (e.g., 18:00 ET open) aggregate into the
    following trading date's cumulative session volume.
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

    if calendars is None:
        with_et = valid_bars.with_columns(
            pl.col("bar_end_utc")
            .dt.convert_time_zone(alignment_cfg.target_timezone)
            .alias("_end_et")
        ).with_columns(pl.col("_end_et").dt.date().alias("session_date_et"))
        session_dates = with_et["session_date_et"].to_list()
        unique_pairs = {
            (canon, sess_d)
            for canon, sess_d in zip(
                with_et["canonical_symbol"].to_list(), session_dates, strict=True
            )
        }
    else:
        mapped_dates: list[date] = []
        canon_list = valid_bars["canonical_symbol"].to_list()
        end_utc_list = valid_bars["bar_end_utc"].to_list()
        for canon, end_dt in zip(canon_list, end_utc_list, strict=True):
            spec = instruments.get(canon)
            if spec is None:
                raise KeyError(f"Unknown canonical_symbol {canon!r} not in instruments config.")
            cal = calendars.get(spec.exchange)
            if cal is None:
                mapped_dates.append(end_dt.astimezone(et_tz).date())
            else:
                local_dt = end_dt.astimezone(ZoneInfo(cal.timezone))
                mapped_dates.append(
                    _map_overnight_trade_date(
                        local_dt,
                        regular_open_local=cal.regular_open_local,
                        regular_close_local=cal.regular_close_local,
                    )
                )
        with_et = valid_bars.with_columns(
            pl.Series("session_date_et", mapped_dates, dtype=pl.Date())
        )
        unique_pairs = set(zip(canon_list, mapped_dates, strict=True))

    cutoff_rows = []
    for canon, session_d in sorted(unique_pairs):
        spec = instruments.get(canon)
        if spec is None:
            raise KeyError(f"Unknown canonical_symbol {canon!r} not in instruments config.")
        decision_et = datetime.combine(session_d, cutoff_t, tzinfo=et_tz)
        decision_utc = decision_et.astimezone(UTC)

        if calendars is not None and spec.exchange in calendars:
            cal = calendars[spec.exchange]
            if session_d in set(cal.holidays):
                continue
            if session_d in cal.early_closes:
                early_t = cal.early_closes[session_d]
                early_utc = datetime.combine(
                    session_d, early_t, tzinfo=ZoneInfo(cal.timezone)
                ).astimezone(UTC)
                if early_utc < decision_utc:
                    decision_utc = early_utc
                    decision_et = early_utc.astimezone(et_tz)

        cutoff_rows.append(
            {
                "canonical_symbol": canon,
                "session_date_et": session_d,
                "decision_ts_et": decision_et,
                "decision_ts_utc": decision_utc,
            }
        )

    if not cutoff_rows:
        return empty_polars_frame(ALIGNED_SNAPSHOT_POLARS_SCHEMA)

    cutoff_df = pl.DataFrame(
        cutoff_rows,
        schema={
            "canonical_symbol": pl.String(),
            "session_date_et": pl.Date(),
            "decision_ts_et": pl.Datetime("ns", alignment_cfg.target_timezone),
            "decision_ts_utc": pl.Datetime("ns", "UTC"),
        },
    )

    causal = (
        with_et.join(cutoff_df, on=["canonical_symbol", "session_date_et"], how="inner")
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
        spec = instruments[canon]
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
    *,
    require_simultaneous_cutoff: bool = True,
) -> pl.DataFrame:
    """Keep only session_date_et values where all required symbols have snapshots (no ffill)."""
    validate_polars_schema(aligned_df, ALIGNED_SNAPSHOT_POLARS_SCHEMA, table_name="aligned")
    req = set(required_canonical_symbols)
    if not req or aligned_df.is_empty():
        return empty_polars_frame(ALIGNED_SNAPSHOT_POLARS_SCHEMA)

    filtered = aligned_df.filter(pl.col("canonical_symbol").is_in(list(req)))
    aggs = [pl.col("canonical_symbol").n_unique().alias("_n_syms")]
    if require_simultaneous_cutoff:
        aggs.append(pl.col("decision_ts_utc").n_unique().alias("_n_cutoffs"))

    grouped = filtered.group_by("session_date_et").agg(aggs)
    cond = pl.col("_n_syms") == len(req)
    if require_simultaneous_cutoff:
        cond = cond & (pl.col("_n_cutoffs") == 1)

    valid_dates = grouped.filter(cond).select("session_date_et")
    return aligned_df.join(valid_dates, on="session_date_et", how="inner").sort(
        ["session_date_et", "canonical_symbol", "raw_symbol"]
    )
