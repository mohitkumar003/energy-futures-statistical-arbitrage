"""Configurable futures contract symbol parsing tests (zero silent guessing)."""

from __future__ import annotations

import pytest

from energy_stat_arb.data.schemas import SymbolParseError, parse_contract_symbol


def test_parse_ice_fm_symbols_with_explicit_century_or_four_digit_year() -> None:
    brent = parse_contract_symbol(
        "BRN FMF0027!",
        allowed_formats=("ice_fm",),
        expected_roots=("BRN", "B"),
        two_digit_century=2000,
    )
    assert brent.root == "BRN"
    assert brent.delivery_year == 2027
    assert brent.delivery_month == 1
    assert brent.month_code == "F"
    assert brent.delivery_ym == "2027-01"
    assert brent.symbol_format == "ice_fm"

    gasoil = parse_contract_symbol(
        "G   FMJ0025!",
        allowed_formats=("ice_fm",),
        expected_roots=("G",),
        reference_year=2025,
    )
    assert gasoil.root == "G"
    assert gasoil.delivery_year == 2025
    assert gasoil.delivery_month == 4
    assert gasoil.delivery_ym == "2025-04"

    explicit_4d = parse_contract_symbol(
        "BRN FMF2027!",
        allowed_formats=("ice_fm",),
        expected_roots=("BRN",),
    )
    assert explicit_4d.delivery_year == 2027


def test_parse_cme_explicit_four_digit_year_without_reference() -> None:
    parsed = parse_contract_symbol(
        "CLZ2024",
        allowed_formats=("cme_short", "cme_long"),
        expected_roots=("CL",),
    )
    assert parsed.root == "CL"
    assert parsed.delivery_year == 2024
    assert parsed.delivery_month == 12
    assert parsed.symbol_format == "cme_long"


def test_parse_cme_short_requires_explicit_century_or_reference_year() -> None:
    with pytest.raises(SymbolParseError, match="silent century guessing is disallowed"):
        parse_contract_symbol("CLZ24", allowed_formats=("cme_short",), expected_roots=("CL",))

    with pytest.raises(SymbolParseError, match="silent century guessing is disallowed"):
        parse_contract_symbol("BRN FMF0027!", allowed_formats=("ice_fm",))

    two_digit = parse_contract_symbol(
        "CLZ24",
        allowed_formats=("cme_short",),
        expected_roots=("CL",),
        two_digit_century=2000,
    )
    assert two_digit.delivery_year == 2024


def test_parse_cme_one_digit_year_requires_reference_year_and_handles_rollover() -> None:
    with pytest.raises(SymbolParseError, match="requires an explicit reference_year"):
        parse_contract_symbol("CLZ4", allowed_formats=("cme_short",), two_digit_century=2000)

    same_decade = parse_contract_symbol(
        "CLZ4",
        allowed_formats=("cme_short",),
        expected_roots=("CL",),
        reference_year=2024,
    )
    assert same_decade.delivery_year == 2024

    next_decade = parse_contract_symbol(
        "CLF0",
        allowed_formats=("cme_short",),
        expected_roots=("CL",),
        reference_year=2029,
    )
    assert next_decade.delivery_year == 2030


@pytest.mark.parametrize(
    "bad_symbol",
    [
        "",
        "   ",
        "CLA24",          # invalid futures month code A
        "CLI24",          # invalid futures month code I
        "CL24",           # missing month code
        "CLZ024",         # invalid 3-digit year suffix
        "CLZ1800",        # out-of-range 4-digit year
        "BRN FMF0207!",   # malformed ICE year suffix
        "BRN FMA0027!",   # invalid ICE month code
        "UNKNOWN_FMT",
    ],
)
def test_malformed_symbols_and_invalid_month_codes_rejected(bad_symbol: str) -> None:
    with pytest.raises(SymbolParseError):
        parse_contract_symbol(
            bad_symbol,
            allowed_formats=("ice_fm", "cme_short", "cme_long"),
            two_digit_century=2000,
            reference_year=2025,
        )


def test_unexpected_root_and_invalid_century_rejected() -> None:
    with pytest.raises(SymbolParseError, match="not in"):
        parse_contract_symbol(
            "HOZ24",
            allowed_formats=("cme_short",),
            expected_roots=("CL",),
            two_digit_century=2000,
        )

    with pytest.raises(SymbolParseError, match="Invalid two_digit_century"):
        parse_contract_symbol(
            "CLZ24",
            allowed_formats=("cme_short",),
            two_digit_century=2025,
        )
