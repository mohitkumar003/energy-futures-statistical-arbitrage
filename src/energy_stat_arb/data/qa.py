"""Auditable data-quality validation for 1-minute futures OHLCV bars."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from energy_stat_arb.config import QAConfig
from energy_stat_arb.data.schemas import (
    QA_OHLCV_1M_POLARS_SCHEMA,
    RAW_OHLCV_1M_POLARS_SCHEMA,
    validate_bar_timestamp_order,
    validate_polars_schema,
)


@dataclass(frozen=True, slots=True)
class QAReport:
    """Summary counts emitted alongside flagged QA frames (no silent drops)."""

    total_rows: int
    out_of_order_rows: int
    duplicate_rows: int
    incomplete_bar_rows: int
    nonpositive_price_rows: int
    ohlc_inconsistent_rows: int
    extreme_jump_rows: int
    qa_passed_rows: int
    qa_rejected_rows: int


def run_ohlcv_qa(df: pl.DataFrame, qa_cfg: QAConfig) -> tuple[pl.DataFrame, QAReport]:
    """Audit raw 1m OHLCV bars without silently dropping negative prices or bad records.

    Negative futures prices (e.g., 2020-04-20 WTI) are flagged via ``is_nonpositive_price``
    and preserved with ``qa_passed=True`` when structurally valid. Duplicates, incomplete
    bars, and inconsistent OHLC candles are marked ``qa_passed=False`` for downstream filtering.
    """
    raw_cols = list(RAW_OHLCV_1M_POLARS_SCHEMA.keys())
    raw_view = df.select(raw_cols)
    validate_polars_schema(
        raw_view,
        RAW_OHLCV_1M_POLARS_SCHEMA,
        table_name="raw_ohlcv_1m",
        non_null_columns=raw_cols,
    )
    validate_bar_timestamp_order(raw_view, table_name="raw_ohlcv_1m")

    if raw_view.is_empty():
        empty_qa = raw_view.with_columns(
            pl.lit(False).alias("is_duplicate"),
            pl.lit(False).alias("is_incomplete_bar"),
            pl.lit(False).alias("is_nonpositive_price"),
            pl.lit(False).alias("is_extreme_jump"),
            pl.lit(False).alias("is_ohlc_inconsistent"),
            pl.lit(True).alias("qa_passed"),
        )
        validate_polars_schema(empty_qa, QA_OHLCV_1M_POLARS_SCHEMA, table_name="qa_ohlcv_1m")
        return empty_qa, QAReport(0, 0, 0, 0, 0, 0, 0, 0, 0)

    out_of_order_rows = int(
        raw_view.with_row_index("_row_idx")
        .with_columns(
            (
                pl.col("bar_start_utc") < pl.col("bar_start_utc").shift(1).over("raw_symbol")
            )
            .fill_null(False)
            .alias("_ooo")
        )
        .select(pl.col("_ooo").sum())
        .item()
    )

    sorted_df = raw_view.sort(["raw_symbol", "bar_start_utc", "bar_end_utc"])
    expected_dur = pl.duration(seconds=qa_cfg.expected_bar_duration_seconds)

    flagged = sorted_df.with_columns(
        pl.struct(["bar_start_utc", "raw_symbol"]).is_duplicated().alias("_key_dup"),
        ((pl.col("bar_end_utc") - pl.col("bar_start_utc")) != expected_dur).alias(
            "is_incomplete_bar"
        ),
        (
            (pl.col("open") <= 0.0)
            | (pl.col("high") <= 0.0)
            | (pl.col("low") <= 0.0)
            | (pl.col("close") <= 0.0)
        ).alias("is_nonpositive_price"),
        (
            (pl.col("high") < pl.col("low"))
            | (pl.col("high") < pl.col("open"))
            | (pl.col("high") < pl.col("close"))
            | (pl.col("low") > pl.col("open"))
            | (pl.col("low") > pl.col("close"))
        ).alias("is_ohlc_inconsistent"),
        pl.col("close").shift(1).over("raw_symbol").alias("_prev_close"),
    ).with_columns(
        # Keep first occurrence valid when deduplicating, flag subsequent duplicate keys
        (
            pl.col("_key_dup")
            & (pl.cum_count("bar_start_utc").over(["raw_symbol", "bar_start_utc"]) > 1)
            if qa_cfg.flag_duplicate_bars
            else pl.lit(False)
        ).alias("is_duplicate"),
        pl.when((pl.col("_prev_close") > 0.0) & (pl.col("close") > 0.0))
        .then(
            ((pl.col("close") - pl.col("_prev_close")).abs() / pl.col("_prev_close"))
            > qa_cfg.extreme_return_jump_threshold
        )
        .otherwise(False)
        .alias("is_extreme_jump"),
    )

    qa_df = flagged.drop(["_key_dup", "_prev_close"]).with_columns(
        (
            ~(
                pl.col("is_duplicate")
                | (pl.col("is_incomplete_bar") if qa_cfg.reject_incomplete_bars else pl.lit(False))
                | pl.col("is_ohlc_inconsistent")
                | (
                    pl.col("is_nonpositive_price")
                    if not qa_cfg.retain_negative_prices
                    else pl.lit(False)
                )
            )
        ).alias("qa_passed")
    )

    validate_polars_schema(
        qa_df,
        QA_OHLCV_1M_POLARS_SCHEMA,
        table_name="qa_ohlcv_1m",
        non_null_columns=list(QA_OHLCV_1M_POLARS_SCHEMA.keys()),
    )

    total = qa_df.height
    passed = int(qa_df.select(pl.col("qa_passed").sum()).item())
    report = QAReport(
        total_rows=total,
        out_of_order_rows=out_of_order_rows,
        duplicate_rows=int(qa_df.select(pl.col("is_duplicate").sum()).item()),
        incomplete_bar_rows=int(qa_df.select(pl.col("is_incomplete_bar").sum()).item()),
        nonpositive_price_rows=int(qa_df.select(pl.col("is_nonpositive_price").sum()).item()),
        ohlc_inconsistent_rows=int(qa_df.select(pl.col("is_ohlc_inconsistent").sum()).item()),
        extreme_jump_rows=int(qa_df.select(pl.col("is_extreme_jump").sum()).item()),
        qa_passed_rows=passed,
        qa_rejected_rows=total - passed,
    )
    return qa_df, report
