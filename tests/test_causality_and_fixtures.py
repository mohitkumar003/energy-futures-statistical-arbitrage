"""Offline causality invariant tests against synthetic M1 fixtures."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl

from energy_stat_arb.data.schemas import OPEN_INTEREST_POLARS_SCHEMA, validate_polars_schema

ET = ZoneInfo("America/New_York")


def test_deferred_m1_modules_not_prematurely_added(repo_root: Path) -> None:
    data_dir = repo_root / "src" / "energy_stat_arb" / "data"
    for deferred in ("roll_rules.py", "chain_builder.py", "databento_client.py"):
        assert not (data_dir / deferred).exists(), f"{deferred} must remain deferred"


def test_synthetic_bars_encode_completed_vs_incomplete_and_post_cutoff_boundaries(
    synthetic_ohlcv_raw_df: pl.DataFrame,
    pipeline_config: Any,
) -> None:
    # Confirm out-of-order timestamps exist in raw synthetic fixture before sorting
    deltas = (
        synthetic_ohlcv_raw_df["bar_start_utc"].cast(pl.Int64).diff().drop_nulls().to_list()
    )
    assert any(d < 0 for d in deltas), "Fixture must include out-of-order bar timestamps."

    # Evaluate causal bar selection on 2025-03-10 (EDT: 14:30 ET == 18:30 UTC)
    decision_et = datetime(2025, 3, 10, 14, 30, 0, tzinfo=ET)
    decision_utc = decision_et.astimezone(UTC)
    staleness_floor_utc = decision_utc - pl.duration(
        minutes=pipeline_config.alignment.max_staleness_minutes
    )

    clj25 = synthetic_ohlcv_raw_df.filter(
        (pl.col("raw_symbol") == "CLJ25")
        & (pl.col("bar_start_utc").dt.date() == date(2025, 3, 10))
    )
    # Must contain post-cutoff (18:30->18:31), incomplete (18:28->18:28:45), valid (18:29->18:30)
    assert clj25.height == 4

    eligible = clj25.filter(
        ((pl.col("bar_end_utc") - pl.col("bar_start_utc")) == pl.duration(seconds=60))
        & (pl.col("bar_end_utc") <= decision_utc)
        & (pl.col("bar_end_utc") >= staleness_floor_utc)
    ).unique(subset=["bar_start_utc", "raw_symbol"], keep="first")

    assert eligible.height == 1
    assert eligible["bar_start_utc"][0] == datetime(2025, 3, 10, 18, 29, tzinfo=UTC)
    assert eligible["bar_end_utc"][0] == datetime(2025, 3, 10, 18, 30, tzinfo=UTC)
    assert eligible["close"][0] == 67.90  # 99.99 post-cutoff bar never enters


def test_stale_observation_excluded_by_staleness_window(
    synthetic_ohlcv_raw_df: pl.DataFrame,
) -> None:
    decision_utc = datetime(2025, 3, 11, 14, 30, 0, tzinfo=ET).astimezone(UTC)
    day_bars = synthetic_ohlcv_raw_df.filter(
        (pl.col("raw_symbol") == "CLJ25")
        & (pl.col("bar_start_utc").dt.date() == date(2025, 3, 11))
    )
    assert day_bars.height == 1
    staleness_seconds = int((decision_utc - day_bars["bar_end_utc"][0]).total_seconds())
    assert staleness_seconds > 60 * 60


def test_open_interest_causality_separates_ts_ref_from_ts_available_utc(
    synthetic_open_interest_df: pl.DataFrame,
    pipeline_config: Any,
) -> None:
    oi_cols = list(OPEN_INTEREST_POLARS_SCHEMA.keys())
    oi_df = synthetic_open_interest_df.select(oi_cols)
    validate_polars_schema(
        oi_df,
        OPEN_INTEREST_POLARS_SCHEMA,
        table_name="synthetic_open_interest",
        non_null_columns=oi_cols,
    )

    session_date = date(2025, 3, 10)
    decision_utc = datetime(2025, 3, 10, 14, 30, 0, tzinfo=ET).astimezone(UTC)

    # Strict causal filter matching M1 OpenInterestPolicyConfig
    assert pipeline_config.open_interest.require_ts_available_le_decision is True
    assert pipeline_config.open_interest.disallow_same_day_oi is True

    usable = oi_df.filter(
        (pl.col("ts_available_utc") <= decision_utc)
        & (pl.col("ts_ref") < session_date)
    )

    # Brent 2025-03-07 OI (published 19:00 UTC > 18:30 UTC) excluded even though ts_ref < 2025-03-10
    brent_usable = usable.filter(pl.col("canonical_symbol") == "BRN")
    assert brent_usable.height == 1
    assert brent_usable["ts_ref"][0] == date(2025, 3, 6)
    assert brent_usable["open_interest"][0] == 205000

    # Same-day CL OI (ts_ref == 2025-03-10, even with 18:00 UTC < 18:30 UTC) must remain excluded
    cl_usable = usable.filter(pl.col("raw_symbol") == "CLJ25")
    assert cl_usable.height == 1
    assert cl_usable["ts_ref"][0] == date(2025, 3, 7)
    assert cl_usable["open_interest"][0] == 285000

    # Gasoil fallback 08:00 ET (12:00 UTC during EDT) on D+1 is valid at 14:30 ET
    gasoil_usable = usable.filter(pl.col("canonical_symbol") == "G")
    assert gasoil_usable.height == 1
    assert gasoil_usable["availability_source"][0] == "conservative_fallback"
