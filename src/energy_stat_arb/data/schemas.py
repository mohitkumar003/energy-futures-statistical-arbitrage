"""Canonical Polars/PyArrow data schemas and configurable futures symbol parsing."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import polars as pl
import pyarrow as pa

from energy_stat_arb.config import SymbolFormat

MONTH_CODE_TO_INT: dict[str, int] = {
    "F": 1,
    "G": 2,
    "H": 3,
    "J": 4,
    "K": 5,
    "M": 6,
    "N": 7,
    "Q": 8,
    "U": 9,
    "V": 10,
    "X": 11,
    "Z": 12,
}
INT_TO_MONTH_CODE: dict[int, str] = {v: k for k, v in MONTH_CODE_TO_INT.items()}

_ICE_FM_PATTERN = re.compile(
    r"^(?P<root>[A-Z0-9]{1,6})\s+FM(?P<month>[FGHJKMNQUVXZ])(?P<year>\d{4})!$"
)
_CME_SHORT_PATTERN = re.compile(
    r"^(?P<root>[A-Z0-9]{1,6})(?P<month>[FGHJKMNQUVXZ])(?P<year>\d{1,2})$"
)
_CME_LONG_PATTERN = re.compile(
    r"^(?P<root>[A-Z0-9]{1,6})(?P<month>[FGHJKMNQUVXZ])(?P<year>\d{4})$"
)


class SymbolParseError(ValueError):
    """Raised when a raw futures symbol cannot be parsed under configured formats."""


class SchemaValidationError(ValueError):
    """Raised when a DataFrame violates required columns or data types."""


@dataclass(frozen=True, slots=True)
class ParsedContractSymbol:
    """Normalized components extracted from an individual outright contract symbol."""

    raw_symbol: str
    root: str
    delivery_year: int
    delivery_month: int
    month_code: str
    symbol_format: SymbolFormat

    @property
    def delivery_ym(self) -> str:
        """Return canonical YYYY-MM delivery identifier for cross-exchange pairing."""
        return f"{self.delivery_year:04d}-{self.delivery_month:02d}"


def _resolve_century(
    *,
    two_digit_century: int | None,
    reference_year: int | None,
    raw_symbol: str,
) -> int:
    if two_digit_century is not None:
        if two_digit_century % 100 != 0 or not (1900 <= two_digit_century <= 2100):
            raise SymbolParseError(
                f"Invalid two_digit_century={two_digit_century} for {raw_symbol!r}."
            )
        return two_digit_century
    if reference_year is not None:
        return (reference_year // 100) * 100
    raise SymbolParseError(
        f"Ambiguous two-digit year in {raw_symbol!r}: provide explicit two_digit_century "
        "or reference_year (silent century guessing is disallowed)."
    )


def _resolve_ice_fm_year(
    year_digits: str,
    *,
    two_digit_century: int | None,
    reference_year: int | None,
    raw_symbol: str,
) -> int:
    """Resolve ICE FM 4-digit year suffix ('0027' via explicit century, or explicit '2027')."""
    if year_digits.startswith("00"):
        century = _resolve_century(
            two_digit_century=two_digit_century,
            reference_year=reference_year,
            raw_symbol=raw_symbol,
        )
        return century + int(year_digits)
    parsed = int(year_digits)
    if 1900 <= parsed <= 2199:
        return parsed
    raise SymbolParseError(f"Unsupported ICE FM year suffix: {year_digits!r}")


def _resolve_short_year(
    year_digits: str,
    *,
    two_digit_century: int | None,
    reference_year: int | None,
    raw_symbol: str,
) -> int:
    if len(year_digits) == 2:
        century = _resolve_century(
            two_digit_century=two_digit_century,
            reference_year=reference_year,
            raw_symbol=raw_symbol,
        )
        return century + int(year_digits)
    if reference_year is None:
        raise SymbolParseError(
            f"Single-digit year suffix {year_digits!r} in {raw_symbol!r} requires an explicit "
            "reference_year to resolve decade ambiguity."
        )
    decade_base = (reference_year // 10) * 10
    candidate = decade_base + int(year_digits)
    if candidate < reference_year - 2:
        candidate += 10
    return candidate


def _build_parsed_symbol(
    *,
    raw_symbol: str,
    root: str,
    month_code: str,
    delivery_year: int,
    symbol_format: SymbolFormat,
    expected_roots: Sequence[str] | None,
) -> ParsedContractSymbol:
    if expected_roots is not None and root not in expected_roots:
        raise SymbolParseError(
            f"Parsed root {root!r} from {raw_symbol!r} not in {list(expected_roots)}"
        )
    return ParsedContractSymbol(
        raw_symbol=raw_symbol,
        root=root,
        delivery_year=delivery_year,
        delivery_month=MONTH_CODE_TO_INT[month_code],
        month_code=month_code,
        symbol_format=symbol_format,
    )


def parse_contract_symbol(
    raw_symbol: str,
    allowed_formats: Sequence[SymbolFormat],
    *,
    expected_roots: Sequence[str] | None = None,
    two_digit_century: int | None = None,
    reference_year: int | None = None,
) -> ParsedContractSymbol:
    """Parse an outright futures contract symbol using explicitly configured formats.

    Historical raw_symbol conventions (especially pre-2023 IFEU.IMPACT records)
    must remain configurable; unrecognized or decade/century-ambiguous symbols
    fail loudly via SymbolParseError.
    """
    cleaned = raw_symbol.strip()
    if not cleaned:
        raise SymbolParseError("Empty contract symbol cannot be parsed.")

    for fmt in allowed_formats:
        if fmt == "ice_fm":
            match = _ICE_FM_PATTERN.match(cleaned)
            if match:
                return _build_parsed_symbol(
                    raw_symbol=cleaned,
                    root=match.group("root"),
                    month_code=match.group("month"),
                    delivery_year=_resolve_ice_fm_year(
                        match.group("year"),
                        two_digit_century=two_digit_century,
                        reference_year=reference_year,
                        raw_symbol=cleaned,
                    ),
                    symbol_format="ice_fm",
                    expected_roots=expected_roots,
                )
        elif fmt == "cme_long":
            match = _CME_LONG_PATTERN.match(cleaned)
            if match:
                year = int(match.group("year"))
                if not (1900 <= year <= 2199):
                    raise SymbolParseError(
                        f"Out-of-range 4-digit year {year} in symbol {raw_symbol!r}."
                    )
                return _build_parsed_symbol(
                    raw_symbol=cleaned,
                    root=match.group("root"),
                    month_code=match.group("month"),
                    delivery_year=year,
                    symbol_format="cme_long",
                    expected_roots=expected_roots,
                )
        elif fmt == "cme_short":
            match = _CME_SHORT_PATTERN.match(cleaned)
            if match:
                year = _resolve_short_year(
                    match.group("year"),
                    two_digit_century=two_digit_century,
                    reference_year=reference_year,
                    raw_symbol=cleaned,
                )
                return _build_parsed_symbol(
                    raw_symbol=cleaned,
                    root=match.group("root"),
                    month_code=match.group("month"),
                    delivery_year=year,
                    symbol_format="cme_short",
                    expected_roots=expected_roots,
                )

    raise SymbolParseError(
        f"Symbol {raw_symbol!r} did not match configured formats {list(allowed_formats)}."
    )


UTC_NS = pl.Datetime("ns", "UTC")
ET_NS = pl.Datetime("ns", "America/New_York")

RAW_OHLCV_1M_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "ts_event": UTC_NS,
    "bar_start_utc": UTC_NS,
    "bar_end_utc": UTC_NS,
    "instrument_id": pl.Int64(),
    "raw_symbol": pl.String(),
    "canonical_symbol": pl.String(),
    "dataset": pl.String(),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Int64(),
}

QA_OHLCV_1M_POLARS_SCHEMA: dict[str, pl.DataType] = {
    **RAW_OHLCV_1M_POLARS_SCHEMA,
    "is_duplicate": pl.Boolean(),
    "is_incomplete_bar": pl.Boolean(),
    "is_nonpositive_price": pl.Boolean(),
    "is_extreme_jump": pl.Boolean(),
    "is_ohlc_inconsistent": pl.Boolean(),
    "qa_passed": pl.Boolean(),
}

ALIGNED_SNAPSHOT_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "session_date_et": pl.Date(),
    "decision_ts_et": ET_NS,
    "decision_ts_utc": UTC_NS,
    "bar_start_utc": UTC_NS,
    "bar_end_utc": UTC_NS,
    "canonical_symbol": pl.String(),
    "raw_symbol": pl.String(),
    "instrument_id": pl.Int64(),
    "delivery_year": pl.Int32(),
    "delivery_month": pl.Int32(),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "session_cum_volume_to_cutoff": pl.Int64(),
    "staleness_seconds": pl.Int64(),
    "is_nonpositive_price": pl.Boolean(),
}

OPEN_INTEREST_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "ts_ref": pl.Date(),
    "ts_available_utc": UTC_NS,
    "availability_source": pl.String(),
    "canonical_symbol": pl.String(),
    "raw_symbol": pl.String(),
    "instrument_id": pl.Int64(),
    "open_interest": pl.Int64(),
}

MATCHED_DELIVERY_PANEL_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "session_date_et": pl.Date(),
    "decision_ts_utc": UTC_NS,
    "delivery_ym": pl.String(),
    "canonical_symbol": pl.String(),
    "raw_symbol": pl.String(),
    "instrument_id": pl.Int64(),
    "close": pl.Float64(),
    "session_cum_volume_to_cutoff": pl.Int64(),
    "exchange_ltd_date": pl.Date(),
    "definition_expiration_date": pl.Date(),
    "expiration_crosscheck_match": pl.Boolean(),
    "days_to_ltd_bd": pl.Int32(),
}

RANKED_CHAIN_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "session_date_et": pl.Date(),
    "decision_ts_utc": UTC_NS,
    "canonical_symbol": pl.String(),
    "rank_role": pl.String(),
    "raw_symbol": pl.String(),
    "instrument_id": pl.Int64(),
    "delivery_ym": pl.String(),
    "close": pl.Float64(),
    "session_cum_volume_to_cutoff": pl.Int64(),
    "causal_open_interest": pl.Int64(),
    "oi_ts_ref": pl.Date(),
    "oi_ts_available_utc": UTC_NS,
    "exchange_ltd_date": pl.Date(),
    "days_to_ltd_bd": pl.Int32(),
    "is_roll_date": pl.Boolean(),
}

ROLL_METADATA_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "session_date_et": pl.Date(),
    "decision_ts_utc": UTC_NS,
    "canonical_symbol": pl.String(),
    "rank_role": pl.String(),
    "roll_from_symbol": pl.String(),
    "roll_to_symbol": pl.String(),
    "roll_trigger_reason": pl.String(),
    "oi_ts_ref": pl.Date(),
    "oi_ts_available_utc": UTC_NS,
}

RAW_OHLCV_1M_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("ts_event", pa.timestamp("ns", tz="UTC"), nullable=False),
        pa.field("bar_start_utc", pa.timestamp("ns", tz="UTC"), nullable=False),
        pa.field("bar_end_utc", pa.timestamp("ns", tz="UTC"), nullable=False),
        pa.field("instrument_id", pa.int64(), nullable=False),
        pa.field("raw_symbol", pa.string(), nullable=False),
        pa.field("canonical_symbol", pa.string(), nullable=False),
        pa.field("dataset", pa.string(), nullable=False),
        pa.field("open", pa.float64(), nullable=False),
        pa.field("high", pa.float64(), nullable=False),
        pa.field("low", pa.float64(), nullable=False),
        pa.field("close", pa.float64(), nullable=False),
        pa.field("volume", pa.int64(), nullable=False),
    ]
)


def validate_polars_schema(
    df: pl.DataFrame,
    expected_schema: Mapping[str, pl.DataType],
    *,
    table_name: str = "DataFrame",
    non_null_columns: Sequence[str] | None = None,
) -> None:
    """Validate that a Polars DataFrame contains required columns, dtypes, and non-null keys."""
    actual = df.schema
    missing = [col for col in expected_schema if col not in actual]
    if missing:
        raise SchemaValidationError(f"{table_name} missing required columns: {missing}")

    mismatches = [
        f"{col}: expected {dtype}, got {actual[col]}"
        for col, dtype in expected_schema.items()
        if actual[col] != dtype
    ]
    if mismatches:
        raise SchemaValidationError(
            f"{table_name} schema dtype mismatch(es): {'; '.join(mismatches)}"
        )

    if non_null_columns is not None:
        null_cols = [col for col in non_null_columns if col in actual and df[col].null_count() > 0]
        if null_cols:
            raise SchemaValidationError(
                f"{table_name} contains null values in non-nullable column(s): {null_cols}"
            )


def validate_bar_timestamp_order(df: pl.DataFrame, *, table_name: str = "OHLCV") -> None:
    """Ensure every bar has bar_end_utc > bar_start_utc and ts_event == bar_start_utc."""
    if df.is_empty():
        return
    invalid_bounds = df.filter(
        (pl.col("bar_end_utc") <= pl.col("bar_start_utc"))
        | (pl.col("ts_event") != pl.col("bar_start_utc"))
    )
    if not invalid_bounds.is_empty():
        raise SchemaValidationError(
            f"{table_name} contains {invalid_bounds.height} row(s) with invalid bar intervals "
            "(expected bar_end_utc > bar_start_utc and ts_event == bar_start_utc)."
        )


def empty_polars_frame(schema: Mapping[str, pl.DataType]) -> pl.DataFrame:
    """Create an empty Polars DataFrame adhering to a canonical schema."""
    return pl.DataFrame(schema=dict(schema))


def polars_to_arrow_table(df: pl.DataFrame, arrow_schema: pa.Schema) -> pa.Table:
    """Convert a Polars DataFrame to a PyArrow Table cast against an explicit schema."""
    table: pa.Table = df.to_arrow()
    try:
        return table.cast(arrow_schema)
    except (pa.ArrowInvalid, ValueError) as exc:
        raise SchemaValidationError(
            f"Arrow schema cast failed for target schema {arrow_schema.names}: {exc}"
        ) from exc
