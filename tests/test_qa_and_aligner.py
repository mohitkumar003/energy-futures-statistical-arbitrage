"""Tests for Stage 1A QA checks and DST-safe causal bar alignment."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import polars as pl
import pytest

from energy_stat_arb.data.aligner import (
    align_completed_bars_to_cutoff,
    filter_common_exchange_sessions,
)
from energy_stat_arb.data.qa import run_ohlcv_qa
from energy_stat_arb.data.schemas import RAW_OHLCV_1M_POLARS_SCHEMA


def test_qa_flags_duplicates_incomplete_and_retains_negative_wti(
    synthetic_ohlcv_raw_df: pl.DataFrame,
    pipeline_config: Any,
) -> None:
    qa_df, report = run_ohlcv_qa(synthetic_ohlcv_raw_df, pipeline_config.qa)
    assert report.total_rows == 16
    assert report.out_of_order_rows >= 1
    assert report.duplicate_rows == 1
    assert report.incomplete_bar_rows == 1
    assert report.nonpositive_price_rows == 1
    assert report.qa_rejected_rows == 2  # 1 duplicate + 1 incomplete 45s bar

    neg = qa_df.filter(pl.col("is_nonpositive_price"))
    assert neg.height == 1
    assert neg["close"][0] == pytest.approx(-37.63)
    assert neg["qa_passed"][0] is True


def test_aligner_selects_1429_bar_excludes_1430_incomplete_and_stale(
    synthetic_ohlcv_raw_df: pl.DataFrame,
    instruments_config: Any,
    pipeline_config: Any,
) -> None:
    qa_df, _ = run_ohlcv_qa(synthetic_ohlcv_raw_df, pipeline_config.qa)
    aligned = align_completed_bars_to_cutoff(
        qa_df,
        instruments_config,
        pipeline_config.alignment,
    )

    # 2025-03-10 CLJ25 must pick 18:29->18:30 UTC (67.90), NOT 18:30->18:31 (99.99)
    mar10_clj25 = aligned.filter(
        (pl.col("session_date_et") == date(2025, 3, 10))
        & (pl.col("raw_symbol") == "CLJ25")
    )
    assert mar10_clj25.height == 1
    assert mar10_clj25["close"][0] == pytest.approx(67.90)
    assert mar10_clj25["staleness_seconds"][0] == 0
    assert mar10_clj25["session_cum_volume_to_cutoff"][0] == 260

    # 2025-03-11 CLJ25 bar at 17:10->17:11 UTC is > 60m stale before 18:30 UTC -> excluded
    mar11_clj25 = aligned.filter(
        (pl.col("session_date_et") == date(2025, 3, 11))
        & (pl.col("raw_symbol") == "CLJ25")
    )
    assert mar11_clj25.is_empty()

    # Negative WTI price (-37.63) preserved in aligned snapshots
    apr20_clk20 = aligned.filter(
        (pl.col("session_date_et") == date(2020, 4, 20))
        & (pl.col("raw_symbol") == "CLK20")
    )
    assert apr20_clk20.height == 1
    assert apr20_clk20["close"][0] == pytest.approx(-37.63)
    assert apr20_clk20["is_nonpositive_price"][0] is True


def test_aligner_dst_transitions_and_zero_future_leakage(
    synthetic_ohlcv_raw_df: pl.DataFrame,
    instruments_config: Any,
    pipeline_config: Any,
) -> None:
    qa_df, _ = run_ohlcv_qa(synthetic_ohlcv_raw_df, pipeline_config.qa)
    aligned = align_completed_bars_to_cutoff(
        qa_df,
        instruments_config,
        pipeline_config.alignment,
    )
    common = filter_common_exchange_sessions(aligned, ["CL", "BRN"])
    common_dates = sorted(common["session_date_et"].unique().to_list())
    assert date(2024, 11, 1) in common_dates
    assert date(2024, 11, 4) in common_dates
    assert date(2025, 3, 7) in common_dates
    assert date(2025, 3, 10) in common_dates
    assert date(2020, 4, 20) not in common_dates  # no BRN row on 2020-04-20 -> no ffill!

    # Zero-leakage perturbation test: mutate future bars after cutoff & verify snapshot identical
    perturbed = synthetic_ohlcv_raw_df.with_columns(
        pl.when(pl.col("bar_end_utc") > datetime(2025, 3, 10, 18, 30, tzinfo=UTC))
        .then(pl.col("close") + 500.0)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    qa_pert, _ = run_ohlcv_qa(perturbed, pipeline_config.qa)
    aligned_pert = align_completed_bars_to_cutoff(
        qa_pert,
        instruments_config,
        pipeline_config.alignment,
    )
    orig_mar10 = aligned.filter(pl.col("session_date_et") <= date(2025, 3, 10)).sort(
        ["session_date_et", "raw_symbol"]
    )
    pert_mar10 = aligned_pert.filter(pl.col("session_date_et") <= date(2025, 3, 10)).sort(
        ["session_date_et", "raw_symbol"]
    )
    assert orig_mar10.equals(pert_mar10)


def test_qa_and_aligner_empty_input_handled_cleanly(
    instruments_config: Any,
    pipeline_config: Any,
) -> None:
    empty_raw = pl.DataFrame(schema=RAW_OHLCV_1M_POLARS_SCHEMA)
    qa_df, report = run_ohlcv_qa(empty_raw, pipeline_config.qa)
    assert report.total_rows == 0
    aligned = align_completed_bars_to_cutoff(qa_df, instruments_config, pipeline_config.alignment)
    assert aligned.is_empty()
