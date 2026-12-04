"""Tests for causal contract rolling, OI gating, and public FRED spot parser."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from energy_stat_arb.data.aligner import align_completed_bars_to_cutoff
from energy_stat_arb.data.continuous import (
    build_causal_continuous_leg,
    filter_causal_open_interest,
)
from energy_stat_arb.data.public_fred import panel_to_polars, parse_fred_energy_csv
from energy_stat_arb.data.qa import run_ohlcv_qa
from energy_stat_arb.data.schemas import OPEN_INTEREST_POLARS_SCHEMA, RAW_OHLCV_1M_POLARS_SCHEMA

ET = ZoneInfo("America/New_York")


def test_filter_causal_open_interest_enforces_availability_and_no_same_day(
    synthetic_open_interest_df: pl.DataFrame,
    pipeline_config: Any,
) -> None:
    decision_utc = datetime(2025, 3, 10, 14, 30, tzinfo=ET).astimezone(UTC)
    eligible = filter_causal_open_interest(
        synthetic_open_interest_df,
        session_date_et=date(2025, 3, 10),
        decision_ts_utc=decision_utc,
        policy=pipeline_config.open_interest,
    )
    brent = eligible.filter(pl.col("canonical_symbol") == "BRN")
    assert brent.height == 1
    assert brent["ts_ref"][0] == date(2025, 3, 6)  # 2025-03-07 published at 19:00 UTC excluded

    clj = eligible.filter(pl.col("raw_symbol") == "CLJ25")
    assert clj.height == 1
    assert clj["ts_ref"][0] == date(2025, 3, 7)  # same-day 2025-03-10 excluded
    assert OPEN_INTEREST_POLARS_SCHEMA["open_interest"] == pl.Int64()


def test_continuous_roll_separates_unadjusted_levels_from_roll_free_pnl(
    instruments_config: Any,
    pipeline_config: Any,
) -> None:
    # Two contracts (CLJ25 expires 2025-03-20, CLK25 expires 2025-04-22) with $3.00 contango gap!
    # Roll buffer = 3 BD -> rolls off CLJ25 cleanly before expiry without artificial +$3 P&L
    bars = [
        # Day 1: 2025-03-14 (CLJ25 = 67.00, CLK25 = 70.00) -> selects CLJ25
        (date(2025, 3, 14), 2001, "CLJ25", 67.00),
        (date(2025, 3, 14), 2002, "CLK25", 70.00),
        # Day 2: 2025-03-17 (CLJ25 = 67.40, CLK25 = 70.50; 3 BD left -> rolls to CLK25!)
        (date(2025, 3, 17), 2001, "CLJ25", 67.40),
        (date(2025, 3, 17), 2002, "CLK25", 70.50),
        # Day 3: 2025-03-18 (CLK25 = 71.10)
        (date(2025, 3, 18), 2002, "CLK25", 71.10),
    ]
    raw = pl.DataFrame(
        {
            "ts_event": [
                datetime(d.year, d.month, d.day, 14, 29, tzinfo=ET).astimezone(UTC)
                for d, _, _, _ in bars
            ],
            "bar_start_utc": [
                datetime(d.year, d.month, d.day, 14, 29, tzinfo=ET).astimezone(UTC)
                for d, _, _, _ in bars
            ],
            "bar_end_utc": [
                datetime(d.year, d.month, d.day, 14, 30, tzinfo=ET).astimezone(UTC)
                for d, _, _, _ in bars
            ],
            "instrument_id": [iid for _, iid, _, _ in bars],
            "raw_symbol": [sym for _, _, sym, _ in bars],
            "canonical_symbol": ["CL" for _ in bars],
            "dataset": ["GLBX.MDP3" for _ in bars],
            "open": [px for _, _, _, px in bars],
            "high": [px + 0.1 for _, _, _, px in bars],
            "low": [px - 0.1 for _, _, _, px in bars],
            "close": [px for _, _, _, px in bars],
            "volume": [100 for _ in bars],
        },
        schema=RAW_OHLCV_1M_POLARS_SCHEMA,
    )
    qa_df, _ = run_ohlcv_qa(raw, pipeline_config.qa)
    aligned = align_completed_bars_to_cutoff(qa_df, instruments_config, pipeline_config.alignment)
    cont = build_causal_continuous_leg(
        aligned,
        canonical_symbol="CL",
        contract_ltd_dates={"CLJ25": date(2025, 3, 20), "CLK25": date(2025, 4, 22)},
        roll_buffer_bd=3,
    )
    assert cont.active_symbols == ("CLJ25", "CLK25", "CLK25")
    assert cont.is_roll_date == (False, True, False)
    assert list(cont.unadjusted_coint_levels) == pytest.approx([67.00, 70.50, 71.10])
    # Roll-free PnL on day 2 uses held CLJ25(67.40) - CLJ25(67.00) = +0.40, NOT +3.50 jump!
    assert cont.roll_free_pnl_changes[1] == pytest.approx(0.40)
    assert cont.roll_free_pnl_changes[2] == pytest.approx(0.60)


def test_parse_fred_energy_csv_drops_holidays_and_scales_heating_oil() -> None:
    lines = ["observation_date,DCOILWTICO,DCOILBRENTEU,DHOILNYH,DHHNGSP"]
    # 70 valid rows + 1 holiday row with missing WTI/HO
    for idx in range(70):
        day = idx % 28 + 1
        mo = (idx // 28) + 1
        lines.append(
            f"2024-{mo:02d}-{day:02d},{70.0 + idx * 0.1:.2f},{74.0 + idx * 0.1:.2f},2.50,3.10"
        )
    lines.append("2024-07-04,,86.50,,")  # US holiday -> must be dropped cleanly
    csv_text = "\n".join(lines) + "\n"

    panel = parse_fred_energy_csv(csv_text, start_date=date(2024, 1, 1))
    assert len(panel.dates) == 70
    assert date(2024, 7, 4) not in panel.dates
    assert panel.heating_oil_usd_bbl[0] == pytest.approx(2.50 * 42.0)

    df = panel_to_polars(panel)
    assert df.height == 70
