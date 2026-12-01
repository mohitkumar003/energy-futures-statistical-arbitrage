"""Exchange session schedule, DST, holiday, and early-close configuration tests."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from energy_stat_arb.config import ExchangeCode, ExchangeSessionConfig


def test_repo_calendars_explicitly_marked_unverified(calendars_config: Any) -> None:
    for exchange_code, cal in calendars_config.items():
        assert cal.historical_coverage_verified is False, (
            f"{exchange_code} must not claim verified historical coverage yet."
        )
        assert cal.holidays == ()
        assert cal.early_closes == {}


def test_explicit_holidays_and_early_closes_respected(
    synthetic_calendars: dict[ExchangeCode, ExchangeSessionConfig],
) -> None:
    nymex = synthetic_calendars["NYMEX"]
    ifeu = synthetic_calendars["IFEU"]

    assert date(2025, 1, 1) in nymex.holidays
    assert date(2025, 5, 5) in ifeu.holidays
    assert date(2025, 5, 5) not in nymex.holidays  # US open while UK bank holiday closed

    early_day = date(2024, 11, 29)
    assert nymex.early_closes[early_day] == time(13, 45)
    assert nymex.early_closes[early_day] < nymex.regular_close_local


def test_holiday_and_early_close_conflicts_rejected() -> None:
    with pytest.raises(ValidationError, match="both a holiday and early close"):
        ExchangeSessionConfig(
            exchange="NYMEX",
            timezone="America/New_York",
            regular_open_local=time(18, 0),
            regular_close_local=time(17, 0),
            holidays=(date(2024, 11, 29),),
            early_closes={date(2024, 11, 29): time(13, 45)},
        )

    with pytest.raises(ValidationError, match="must precede regular close"):
        ExchangeSessionConfig(
            exchange="IFEU",
            timezone="Europe/London",
            regular_open_local=time(1, 0),
            regular_close_local=time(23, 0),
            early_closes={date(2024, 12, 24): time(23, 30)},
        )


def test_dst_transitions_across_us_and_uk_timezones(
    synthetic_calendars: dict[ExchangeCode, ExchangeSessionConfig],
) -> None:
    et_tz = ZoneInfo(synthetic_calendars["NYMEX"].timezone)
    ldn_tz = ZoneInfo(synthetic_calendars["IFEU"].timezone)

    # 2025-03-07: US EST (-05:00), UK GMT (+00:00) -> 14:30 ET == 19:30 UTC == 19:30 LDN
    pre_dst_utc = datetime(2025, 3, 7, 14, 30, tzinfo=et_tz).astimezone(UTC)
    assert pre_dst_utc == datetime(2025, 3, 7, 19, 30, tzinfo=UTC)
    assert pre_dst_utc.astimezone(ldn_tz).hour == 19

    # 2025-03-10: US sprang forward to EDT (-04:00), UK still GMT (+00:00) -> 14:30 ET == 18:30 UTC
    post_us_dst_utc = datetime(2025, 3, 10, 14, 30, tzinfo=et_tz).astimezone(UTC)
    assert post_us_dst_utc == datetime(2025, 3, 10, 18, 30, tzinfo=UTC)
    assert post_us_dst_utc.astimezone(ldn_tz).hour == 18

    # 2024-11-01: UK already fell back to GMT (+00:00), US still EDT (-04:00)
    nov1_utc = datetime(2024, 11, 1, 14, 30, tzinfo=et_tz).astimezone(UTC)
    assert nov1_utc == datetime(2024, 11, 1, 18, 30, tzinfo=UTC)

    # 2024-11-04: US fell back to EST (-05:00) -> 14:30 ET == 19:30 UTC
    nov4_utc = datetime(2024, 11, 4, 14, 30, tzinfo=et_tz).astimezone(UTC)
    assert nov4_utc == datetime(2024, 11, 4, 19, 30, tzinfo=UTC)
