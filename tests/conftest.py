"""Shared offline fixtures for Milestone M1 tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import polars as pl
import pytest

from energy_stat_arb.config import (
    DataPipelineConfig,
    ExchangeCode,
    ExchangeSessionConfig,
    InstrumentSpec,
    load_calendars,
    load_instruments,
    load_pipeline_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
SYNTHETIC_DIR = REPO_ROOT / "data" / "synthetic"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def instruments_config() -> dict[str, InstrumentSpec]:
    return load_instruments(CONFIGS_DIR / "instruments.yaml")


@pytest.fixture(scope="session")
def calendars_config() -> dict[ExchangeCode, ExchangeSessionConfig]:
    return load_calendars(CONFIGS_DIR / "calendars.yaml")


@pytest.fixture(scope="session")
def pipeline_config() -> DataPipelineConfig:
    return load_pipeline_config(CONFIGS_DIR / "m1_data_pipeline.yaml")


@pytest.fixture(scope="session")
def synthetic_ohlcv_raw_df() -> pl.DataFrame:
    df = pl.read_csv(SYNTHETIC_DIR / "synthetic_ohlcv_1m.csv")
    return df.with_columns(
        pl.col("ts_event").str.to_datetime(time_unit="ns", time_zone="UTC"),
        pl.col("bar_start_utc").str.to_datetime(time_unit="ns", time_zone="UTC"),
        pl.col("bar_end_utc").str.to_datetime(time_unit="ns", time_zone="UTC"),
        pl.col("instrument_id").cast(pl.Int64),
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("volume").cast(pl.Int64),
    )


@pytest.fixture(scope="session")
def synthetic_open_interest_df() -> pl.DataFrame:
    df = pl.read_csv(SYNTHETIC_DIR / "synthetic_open_interest.csv")
    return df.with_columns(
        pl.col("ts_ref").str.to_date("%Y-%m-%d"),
        pl.col("ts_available_utc").str.to_datetime(time_unit="ns", time_zone="UTC"),
        pl.col("instrument_id").cast(pl.Int64),
        pl.col("open_interest").cast(pl.Int64),
    )


@pytest.fixture(scope="session")
def synthetic_calendars() -> dict[ExchangeCode, ExchangeSessionConfig]:
    with (SYNTHETIC_DIR / "synthetic_calendars.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_cals = cast(dict[str, object], payload["calendars"])
    return {
        cast(ExchangeCode, key): ExchangeSessionConfig.model_validate(val)
        for key, val in raw_cals.items()
    }
