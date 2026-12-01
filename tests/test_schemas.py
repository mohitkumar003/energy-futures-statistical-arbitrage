"""Offline Polars/PyArrow schema and timestamp validation tests."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest

from energy_stat_arb.data.schemas import (
    ALIGNED_SNAPSHOT_POLARS_SCHEMA,
    MATCHED_DELIVERY_PANEL_POLARS_SCHEMA,
    OPEN_INTEREST_POLARS_SCHEMA,
    QA_OHLCV_1M_POLARS_SCHEMA,
    RANKED_CHAIN_POLARS_SCHEMA,
    RAW_OHLCV_1M_ARROW_SCHEMA,
    RAW_OHLCV_1M_POLARS_SCHEMA,
    ROLL_METADATA_POLARS_SCHEMA,
    SchemaValidationError,
    empty_polars_frame,
    polars_to_arrow_table,
    validate_bar_timestamp_order,
    validate_polars_schema,
)


def _sample_raw_df(
    *,
    bar_start: datetime = datetime(2020, 4, 20, 18, 29, tzinfo=UTC),
    bar_end: datetime = datetime(2020, 4, 20, 18, 30, tzinfo=UTC),
    close_price: float = -37.63,
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts_event": [bar_start],
            "bar_start_utc": [bar_start],
            "bar_end_utc": [bar_end],
            "instrument_id": [1001],
            "raw_symbol": ["CLK20"],
            "canonical_symbol": ["CL"],
            "dataset": ["GLBX.MDP3"],
            "open": [-12.50],
            "high": [-10.00],
            "low": [-40.32],
            "close": [close_price],
            "volume": [420],
        },
        schema=RAW_OHLCV_1M_POLARS_SCHEMA,
    )


@pytest.mark.parametrize(
    "schema_dict",
    [
        RAW_OHLCV_1M_POLARS_SCHEMA,
        QA_OHLCV_1M_POLARS_SCHEMA,
        ALIGNED_SNAPSHOT_POLARS_SCHEMA,
        OPEN_INTEREST_POLARS_SCHEMA,
        MATCHED_DELIVERY_PANEL_POLARS_SCHEMA,
        RANKED_CHAIN_POLARS_SCHEMA,
        ROLL_METADATA_POLARS_SCHEMA,
    ],
)
def test_empty_canonical_frames_validate(schema_dict: dict[str, pl.DataType]) -> None:
    df = empty_polars_frame(schema_dict)
    validate_polars_schema(df, schema_dict, table_name="canonical_empty")


def test_empty_bar_timestamp_order_noop() -> None:
    validate_bar_timestamp_order(empty_polars_frame(RAW_OHLCV_1M_POLARS_SCHEMA))


def test_polars_to_arrow_roundtrip_compatibility() -> None:
    df = _sample_raw_df(close_price=-37.63)
    validate_polars_schema(
        df,
        RAW_OHLCV_1M_POLARS_SCHEMA,
        table_name="raw_negative_wti",
        non_null_columns=list(RAW_OHLCV_1M_POLARS_SCHEMA.keys()),
    )
    validate_bar_timestamp_order(df)
    arrow_tbl = polars_to_arrow_table(df, RAW_OHLCV_1M_ARROW_SCHEMA)
    assert arrow_tbl.num_rows == 1
    assert arrow_tbl.schema.equals(RAW_OHLCV_1M_ARROW_SCHEMA)
    assert arrow_tbl.column("close").to_pylist() == [-37.63]


def test_missing_columns_and_dtype_mismatch_rejected() -> None:
    df = _sample_raw_df().drop("volume")
    with pytest.raises(SchemaValidationError, match="missing required columns"):
        validate_polars_schema(df, RAW_OHLCV_1M_POLARS_SCHEMA)

    bad_dtype = _sample_raw_df().with_columns(pl.col("volume").cast(pl.Float64))
    with pytest.raises(SchemaValidationError, match="schema dtype mismatch"):
        validate_polars_schema(bad_dtype, RAW_OHLCV_1M_POLARS_SCHEMA)


def test_non_utc_timestamps_rejected() -> None:
    naive_df = _sample_raw_df().with_columns(pl.col("ts_event").dt.replace_time_zone(None))
    with pytest.raises(SchemaValidationError, match="schema dtype mismatch"):
        validate_polars_schema(naive_df, RAW_OHLCV_1M_POLARS_SCHEMA)

    et_df = _sample_raw_df().with_columns(
        pl.col("bar_start_utc").dt.convert_time_zone("America/New_York")
    )
    with pytest.raises(SchemaValidationError, match="schema dtype mismatch"):
        validate_polars_schema(et_df, RAW_OHLCV_1M_POLARS_SCHEMA)


def test_null_and_invalid_timestamps_rejected() -> None:
    null_ts_df = pl.DataFrame(
        {
            "ts_event": [None],
            "bar_start_utc": [datetime(2025, 3, 10, 18, 29, tzinfo=UTC)],
            "bar_end_utc": [datetime(2025, 3, 10, 18, 30, tzinfo=UTC)],
            "instrument_id": [2001],
            "raw_symbol": ["CLJ25"],
            "canonical_symbol": ["CL"],
            "dataset": ["GLBX.MDP3"],
            "open": [67.8],
            "high": [67.9],
            "low": [67.7],
            "close": [67.85],
            "volume": [100],
        },
        schema=RAW_OHLCV_1M_POLARS_SCHEMA,
    )
    with pytest.raises(SchemaValidationError, match="null values in non-nullable"):
        validate_polars_schema(
            null_ts_df,
            RAW_OHLCV_1M_POLARS_SCHEMA,
            non_null_columns=["ts_event", "bar_start_utc", "bar_end_utc"],
        )
    with pytest.raises(SchemaValidationError, match="Arrow schema cast failed"):
        polars_to_arrow_table(null_ts_df, RAW_OHLCV_1M_ARROW_SCHEMA)

    inverted_interval = _sample_raw_df(
        bar_start=datetime(2025, 3, 10, 18, 30, tzinfo=UTC),
        bar_end=datetime(2025, 3, 10, 18, 29, tzinfo=UTC),
    )
    with pytest.raises(SchemaValidationError, match="invalid bar intervals"):
        validate_bar_timestamp_order(inverted_interval)

    mismatched_event = _sample_raw_df().with_columns(
        (pl.col("ts_event") + pl.duration(seconds=1)).alias("ts_event")
    )
    with pytest.raises(SchemaValidationError, match="invalid bar intervals"):
        validate_bar_timestamp_order(mismatched_event)


def test_synthetic_raw_fixture_retains_negative_prices_duplicates_and_malformed_intervals(
    synthetic_ohlcv_raw_df: pl.DataFrame,
) -> None:
    raw_cols = list(RAW_OHLCV_1M_POLARS_SCHEMA.keys())
    raw_df = synthetic_ohlcv_raw_df.select(raw_cols)
    validate_polars_schema(
        raw_df,
        RAW_OHLCV_1M_POLARS_SCHEMA,
        table_name="synthetic_ohlcv_1m",
        non_null_columns=raw_cols,
    )
    validate_bar_timestamp_order(raw_df)

    negative_rows = synthetic_ohlcv_raw_df.filter(pl.col("close") < 0.0)
    assert negative_rows.height == 1
    assert negative_rows["close"][0] == pytest.approx(-37.63)

    dup_rows = synthetic_ohlcv_raw_df.filter(
        pl.struct(["bar_start_utc", "raw_symbol"]).is_duplicated()
    )
    assert dup_rows.height == 2

    incomplete_rows = synthetic_ohlcv_raw_df.filter(
        (pl.col("bar_end_utc") - pl.col("bar_start_utc")) != pl.duration(seconds=60)
    )
    assert incomplete_rows.height == 1
