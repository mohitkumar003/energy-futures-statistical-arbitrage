"""Validated configuration schemas and YAML loaders for Milestone M1."""

from __future__ import annotations

import math
from datetime import date, time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ExchangeCode = Literal["NYMEX", "IFEU"]
DatabentoDataset = Literal["GLBX.MDP3", "IFEU.IMPACT"]
SymbolFormat = Literal["cme_short", "cme_long", "ice_fm"]
PhysicalUnit = Literal["bbl", "gal", "MMBtu", "MT"]
DeliveryType = Literal["physical", "efp_cash_option"]
LtdRuleCode = Literal[
    "nymex_cl_ch200",
    "nymex_refined_last_bd",
    "nymex_ng_ch220",
    "ice_brent_2nd_prev_month",
    "ice_gasoil_14th",
]


def _validate_iana_timezone(value: str) -> str:
    """Ensure a timezone string resolves to a valid IANA ZoneInfo entry."""
    try:
        ZoneInfo(value)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Invalid IANA timezone: {value!r}") from exc
    return value


class ExchangeSessionConfig(BaseModel):
    """Authoritative exchange session, holiday, and early-close schedule config."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    exchange: ExchangeCode
    timezone: str
    regular_open_local: time
    regular_close_local: time
    holidays: tuple[date, ...] = ()
    early_closes: dict[date, time] = Field(default_factory=dict)
    historical_coverage_verified: bool = False
    coverage_notes: str = ""

    @field_validator("timezone")
    @classmethod
    def _check_timezone(cls, v: str) -> str:
        return _validate_iana_timezone(v)

    @model_validator(mode="after")
    def _check_holidays_and_early_closes(self) -> ExchangeSessionConfig:
        holiday_set = set(self.holidays)
        for early_date, close_t in self.early_closes.items():
            if early_date in holiday_set:
                raise ValueError(f"Date {early_date} cannot be both a holiday and early close.")
            if close_t >= self.regular_close_local:
                raise ValueError(
                    f"Early close {close_t} on {early_date} must precede "
                    f"regular close {self.regular_close_local}."
                )
        return self


class InstrumentSpec(BaseModel):
    """Contract specification, unit conversion, and exchange-specific roll metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    exchange: ExchangeCode
    exchange_product_code: str
    databento_dataset: DatabentoDataset
    databento_parent: str
    symbol_formats: tuple[SymbolFormat, ...] = Field(min_length=1)
    historical_symbology_verified: bool = False
    physical_unit: PhysicalUnit
    contract_multiplier: float = Field(gt=0.0)
    bbl_per_unit: float | None = Field(default=None, gt=0.0)
    currency: Literal["USD"]
    tick_size: float = Field(gt=0.0)
    tick_value_usd: float = Field(gt=0.0)
    settlement_timezone: str
    settlement_time_local: time
    delivery_type: DeliveryType
    rulebook_source: str
    ltd_rule_code: LtdRuleCode
    ltd_rule_description: str
    fnd_notice_rule_description: str
    roll_buffer_bd: int = Field(ge=1)
    roll_cutoff_timezone: str
    roll_cutoff_time_local: time

    @field_validator("settlement_timezone", "roll_cutoff_timezone")
    @classmethod
    def _check_timezones(cls, v: str) -> str:
        return _validate_iana_timezone(v)

    @model_validator(mode="after")
    def _check_contract_economics_and_dataset(self) -> InstrumentSpec:
        expected_tick_value = self.tick_size * self.contract_multiplier
        if not math.isclose(expected_tick_value, self.tick_value_usd, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"tick_size ({self.tick_size}) * contract_multiplier ({self.contract_multiplier}) "
                f"= {expected_tick_value}, expected tick_value_usd={self.tick_value_usd}"
            )
        expected_dataset = "GLBX.MDP3" if self.exchange == "NYMEX" else "IFEU.IMPACT"
        if self.databento_dataset != expected_dataset:
            raise ValueError(
                f"Exchange {self.exchange} expects dataset {expected_dataset}, "
                f"got {self.databento_dataset}"
            )
        return self


class PipelineSectionConfig(BaseModel):
    """Date range and market-data schema scope for M1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start_date: date
    end_date: date | None = None
    primary_schema: Literal["ohlcv-1m"]
    deferred_schemas: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_dates(self) -> PipelineSectionConfig:
        if self.end_date is not None and self.end_date < self.start_date:
            raise ValueError(
                f"end_date ({self.end_date}) cannot precede start_date ({self.start_date})."
            )
        return self


class AlignmentConfig(BaseModel):
    """Timestamp alignment rules enforcing last completed 1m bar ending <= 14:30 ET."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_timezone: str
    decision_cutoff_time_et: time
    bar_timestamp_semantics: Literal["interval_start_inclusive"]
    bar_duration_seconds: Literal[60]
    allow_synthetic_vwap: Literal[False]
    max_staleness_minutes: int = Field(gt=0)
    cross_exchange_join: Literal["inner"]

    @field_validator("target_timezone")
    @classmethod
    def _check_timezone(cls, v: str) -> str:
        return _validate_iana_timezone(v)


class QAConfig(BaseModel):
    """Data-quality validation thresholds (retaining negative prices with flags)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    expected_bar_duration_seconds: Literal[60]
    reject_incomplete_bars: bool = True
    retain_negative_prices: bool = True
    flag_nonpositive_prices: bool = True
    flag_duplicate_bars: bool = True
    extreme_return_jump_threshold: float = Field(gt=0.0)


class OpenInterestPolicyConfig(BaseModel):
    """Strict causal open-interest publication/availability policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    require_ts_available_le_decision: Literal[True]
    disallow_same_day_oi: Literal[True]
    fallback_availability_timezone: str
    fallback_availability_time_local: time
    fallback_day_offset: int = Field(ge=1)

    @field_validator("fallback_availability_timezone")
    @classmethod
    def _check_timezone(cls, v: str) -> str:
        return _validate_iana_timezone(v)


class RollPolicyConfig(BaseModel):
    """Contract-roll policy keeping definition.expiration strictly as cross-check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    use_definition_expiration_as_crosscheck_only: Literal[True]
    rank_roles: tuple[str, ...] = Field(min_length=1)


class DatabentoClientConfig(BaseModel):
    """Spend-guard settings enforcing $0.00 default dry-run mode."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_cost_usd: float = Field(default=0.0, ge=0.0)
    allow_paid_downloads: bool = False
    dry_run_only: bool = True

    @model_validator(mode="after")
    def _enforce_zero_spend_guard(self) -> DatabentoClientConfig:
        if (self.dry_run_only or not self.allow_paid_downloads) and self.max_cost_usd > 0.0:
            raise ValueError(
                "max_cost_usd must be 0.0 while dry_run_only=True or allow_paid_downloads=False."
            )
        return self


class StorageConfig(BaseModel):
    """Local gitignored raw/processed directories and committed synthetic fixtures dir."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw_dir: Path
    processed_dir: Path
    synthetic_dir: Path


class DataPipelineConfig(BaseModel):
    """Top-level Milestone M1 data pipeline configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pipeline: PipelineSectionConfig
    alignment: AlignmentConfig
    qa: QAConfig
    open_interest: OpenInterestPolicyConfig
    roll_policy: RollPolicyConfig
    databento: DatabentoClientConfig
    storage: StorageConfig


class _InstrumentsFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    instruments: dict[str, InstrumentSpec]


class _CalendarsFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    calendars: dict[ExchangeCode, ExchangeSessionConfig]


def _load_yaml_dict(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at root of {path}, got {type(loaded).__name__}")
    return loaded


def load_instruments(path: Path) -> dict[str, InstrumentSpec]:
    """Load and validate instrument specifications keyed by canonical symbol."""
    raw = _load_yaml_dict(path)
    parsed = _InstrumentsFile.model_validate(raw)
    if not parsed.instruments:
        raise ValueError(f"No instruments defined in {path}")
    return parsed.instruments


def load_calendars(path: Path) -> dict[ExchangeCode, ExchangeSessionConfig]:
    """Load and validate exchange session schedules keyed by exchange code."""
    raw = _load_yaml_dict(path)
    parsed = _CalendarsFile.model_validate(raw)
    if not parsed.calendars:
        raise ValueError(f"No calendars defined in {path}")
    return parsed.calendars


def load_pipeline_config(path: Path) -> DataPipelineConfig:
    """Load and validate the Milestone M1 data pipeline YAML configuration."""
    raw = _load_yaml_dict(path)
    return DataPipelineConfig.model_validate(raw)
