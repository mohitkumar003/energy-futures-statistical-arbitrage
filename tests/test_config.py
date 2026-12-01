"""Offline configuration validation tests (positive and negative)."""

from __future__ import annotations

from datetime import date, time
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from energy_stat_arb.config import (
    AlignmentConfig,
    DatabentoClientConfig,
    ExchangeSessionConfig,
    InstrumentSpec,
    OpenInterestPolicyConfig,
    PipelineSectionConfig,
    RollPolicyConfig,
    load_calendars,
    load_instruments,
    load_pipeline_config,
)


def _valid_instrument_payload(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "Test WTI",
        "exchange": "NYMEX",
        "exchange_product_code": "CL",
        "databento_dataset": "GLBX.MDP3",
        "databento_parent": "CL.FUT",
        "symbol_formats": ["cme_short", "cme_long"],
        "historical_symbology_verified": False,
        "physical_unit": "bbl",
        "contract_multiplier": 1000.0,
        "bbl_per_unit": 1.0,
        "currency": "USD",
        "tick_size": 0.01,
        "tick_value_usd": 10.0,
        "settlement_timezone": "America/New_York",
        "settlement_time_local": "14:30:00",
        "delivery_type": "physical",
        "rulebook_source": "CME/NYMEX Rulebook Chapter 200",
        "ltd_rule_code": "nymex_cl_ch200",
        "ltd_rule_description": "3rd BD prior to 25th calendar day.",
        "fnd_notice_rule_description": "1st BD after LTD.",
        "roll_buffer_bd": 3,
        "roll_cutoff_timezone": "America/New_York",
        "roll_cutoff_time_local": "14:30:00",
    }
    base.update(overrides)
    return base


def test_load_repo_configs_succeeds(
    instruments_config: Any,
    calendars_config: Any,
    pipeline_config: Any,
) -> None:
    assert set(instruments_config.keys()) == {"CL", "HO", "RB", "NG", "BRN", "G"}
    assert instruments_config["BRN"].exchange_product_code == "B"
    assert instruments_config["BRN"].databento_parent == "BRN.FUT"
    assert all(not spec.historical_symbology_verified for spec in instruments_config.values())
    assert set(calendars_config.keys()) == {"NYMEX", "IFEU"}
    assert all(not cal.historical_coverage_verified for cal in calendars_config.values())
    assert pipeline_config.databento.max_cost_usd == 0.0
    assert pipeline_config.databento.dry_run_only is True
    assert pipeline_config.databento.allow_paid_downloads is False


def test_missing_or_malformed_yaml_files_rejected(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_instruments(tmp_path / "missing.yaml")

    bad_root = tmp_path / "list.yaml"
    bad_root.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected YAML mapping"):
        load_pipeline_config(bad_root)

    empty_inst = tmp_path / "empty_inst.yaml"
    empty_inst.write_text(yaml.safe_dump({"instruments": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="No instruments defined"):
        load_instruments(empty_inst)

    empty_cal = tmp_path / "empty_cal.yaml"
    empty_cal.write_text(yaml.safe_dump({"calendars": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="No calendars defined"):
        load_calendars(empty_cal)


def test_unknown_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        InstrumentSpec.model_validate(_valid_instrument_payload(unexpected_field=123))

    with pytest.raises(ValidationError):
        DatabentoClientConfig.model_validate(
            {"max_cost_usd": 0.0, "allow_paid_downloads": False, "dry_run_only": True, "extra": 1}
        )


@pytest.mark.parametrize(
    "bad_tz",
    ["EST5EDT_FAKE", "Mars/Olympus", "UTC+5", "America/Not_A_City"],
)
def test_invalid_timezones_rejected(bad_tz: str) -> None:
    with pytest.raises(ValidationError, match="Invalid IANA timezone"):
        InstrumentSpec.model_validate(_valid_instrument_payload(settlement_timezone=bad_tz))

    with pytest.raises(ValidationError, match="Invalid IANA timezone"):
        ExchangeSessionConfig(
            exchange="NYMEX",
            timezone=bad_tz,
            regular_open_local=time(18, 0),
            regular_close_local=time(17, 0),
        )

    with pytest.raises(ValidationError, match="Invalid IANA timezone"):
        OpenInterestPolicyConfig(
            require_ts_available_le_decision=True,
            disallow_same_day_oi=True,
            fallback_availability_timezone=bad_tz,
            fallback_availability_time_local=time(8, 0),
            fallback_day_offset=1,
        )


def test_invalid_instrument_economics_and_dataset_mismatch_rejected() -> None:
    with pytest.raises(ValidationError, match="tick_value_usd"):
        InstrumentSpec.model_validate(_valid_instrument_payload(tick_value_usd=25.0))

    with pytest.raises(ValidationError, match="expects dataset GLBX.MDP3"):
        InstrumentSpec.model_validate(_valid_instrument_payload(databento_dataset="IFEU.IMPACT"))

    with pytest.raises(ValidationError):
        InstrumentSpec.model_validate(_valid_instrument_payload(contract_multiplier=-100.0))

    with pytest.raises(ValidationError):
        InstrumentSpec.model_validate(_valid_instrument_payload(roll_buffer_bd=0))


def test_nonzero_databento_spend_limits_rejected_under_default_guards() -> None:
    with pytest.raises(ValidationError, match="max_cost_usd must be 0.0"):
        DatabentoClientConfig(max_cost_usd=10.0, allow_paid_downloads=False, dry_run_only=True)

    with pytest.raises(ValidationError, match="max_cost_usd must be 0.0"):
        DatabentoClientConfig(max_cost_usd=1.0, allow_paid_downloads=True, dry_run_only=True)

    with pytest.raises(ValidationError):
        DatabentoClientConfig(max_cost_usd=-5.0, allow_paid_downloads=False, dry_run_only=True)


def test_guardrail_settings_cannot_be_overridden_accidentally() -> None:
    with pytest.raises(ValidationError):
        AlignmentConfig.model_validate(
            {
                "target_timezone": "America/New_York",
                "decision_cutoff_time_et": "14:30:00",
                "bar_timestamp_semantics": "interval_start_inclusive",
                "bar_duration_seconds": 60,
                "allow_synthetic_vwap": True,
                "max_staleness_minutes": 60,
                "cross_exchange_join": "inner",
            }
        )

    with pytest.raises(ValidationError):
        AlignmentConfig.model_validate(
            {
                "target_timezone": "America/New_York",
                "decision_cutoff_time_et": "14:30:00",
                "bar_timestamp_semantics": "interval_end_inclusive",
                "bar_duration_seconds": 60,
                "allow_synthetic_vwap": False,
                "max_staleness_minutes": 60,
                "cross_exchange_join": "inner",
            }
        )

    with pytest.raises(ValidationError):
        OpenInterestPolicyConfig.model_validate(
            {
                "require_ts_available_le_decision": False,
                "disallow_same_day_oi": True,
                "fallback_availability_timezone": "America/New_York",
                "fallback_availability_time_local": "08:00:00",
                "fallback_day_offset": 1,
            }
        )

    with pytest.raises(ValidationError):
        OpenInterestPolicyConfig.model_validate(
            {
                "require_ts_available_le_decision": True,
                "disallow_same_day_oi": False,
                "fallback_availability_timezone": "America/New_York",
                "fallback_availability_time_local": "08:00:00",
                "fallback_day_offset": 1,
            }
        )

    with pytest.raises(ValidationError):
        RollPolicyConfig.model_validate(
            {
                "use_definition_expiration_as_crosscheck_only": False,
                "rank_roles": ["M1", "M2"],
            }
        )

    with pytest.raises(ValidationError, match="cannot precede start_date"):
        PipelineSectionConfig(
            start_date=date(2025, 1, 10),
            end_date=date(2025, 1, 1),
            primary_schema="ohlcv-1m",
        )
