"""Reproducible public EIA/FRED physical spot energy benchmark loader (not exchange futures)."""

from __future__ import annotations

import csv
import io
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

FRED_BASE_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
FRED_ENERGY_SERIES: tuple[str, ...] = (
    "DCOILWTICO",    # WTI Cushing Spot ($/bbl)
    "DCOILBRENTEU",  # Brent Europe Spot ($/bbl)
    "DHOILNYH",      # NY Harbor No. 2 Heating Oil Spot ($/gal -> *42 for $/bbl)
    "DHHNGSP",       # Henry Hub Natural Gas Spot ($/MMBtu)
)


@dataclass(frozen=True, slots=True)
class PublicEnergyPanel:
    """Common-date inner-aligned public EIA/FRED energy benchmark spot panel ($/bbl)."""

    dates: tuple[date, ...]
    wti_usd_bbl: FloatArray
    brent_usd_bbl: FloatArray
    heating_oil_usd_bbl: FloatArray
    henry_hub_usd_mmbtu: FloatArray
    source_description: str


def fetch_fred_energy_csv(
    *,
    cache_path: Path | None = None,
    timeout_seconds: float = 15.0,
) -> str:
    """Download public EIA-sourced daily energy spot benchmarks from FRED CSV endpoint."""
    url = FRED_BASE_URL + ",".join(FRED_ENERGY_SERIES)
    req = urllib.request.Request(url, headers={"User-Agent": "energy-stat-arb-research/0.1"})
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        text = str(resp.read().decode("utf-8"))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")
    return text


def parse_fred_energy_csv(
    csv_text: str,
    *,
    start_date: date = date(2018, 1, 1),
    end_date: date | None = None,
) -> PublicEnergyPanel:
    """Parse FRED CSV with strict inner alignment (drops missing/holiday rows, zero ffill).

    Converts ``DHOILNYH`` from USD/gallon to USD/barrel (``* 42.0``) so crude and ULSD/heating
    oil sit in economically comparable $/bbl units.
    """
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames is None or "observation_date" not in reader.fieldnames:
        raise ValueError("Invalid FRED CSV header: expected 'observation_date' column.")

    dates: list[date] = []
    wti_vals: list[float] = []
    brn_vals: list[float] = []
    ho_vals: list[float] = []
    ng_vals: list[float] = []

    for row in reader:
        obs_str = (row.get("observation_date") or "").strip()
        if not obs_str:
            continue
        obs_d = date.fromisoformat(obs_str)
        if obs_d < start_date or (end_date is not None and obs_d > end_date):
            continue

        raw_vals = [
            (row.get(col) or "").strip()
            for col in ("DCOILWTICO", "DCOILBRENTEU", "DHOILNYH", "DHHNGSP")
        ]
        # Inner-join semantics: drop any date where any benchmark series is missing (".", "")
        if any(v in ("", ".") for v in raw_vals):
            continue

        wti, brn, ho_gal, ng = (float(v) for v in raw_vals)
        dates.append(obs_d)
        wti_vals.append(wti)
        brn_vals.append(brn)
        ho_vals.append(ho_gal * 42.0)
        ng_vals.append(ng)

    if len(dates) < 60:
        raise ValueError(
            f"Insufficient aligned public energy observations ({len(dates)}) after {start_date}."
        )

    return PublicEnergyPanel(
        dates=tuple(dates),
        wti_usd_bbl=np.asarray(wti_vals, dtype=np.float64),
        brent_usd_bbl=np.asarray(brn_vals, dtype=np.float64),
        heating_oil_usd_bbl=np.asarray(ho_vals, dtype=np.float64),
        henry_hub_usd_mmbtu=np.asarray(ng_vals, dtype=np.float64),
        source_description="FRED / EIA Daily Physical Spot Benchmarks (Public Data, Non-Futures)",
    )


def panel_to_polars(panel: PublicEnergyPanel) -> pl.DataFrame:
    """Convert a parsed PublicEnergyPanel to a strongly-typed Polars DataFrame."""
    return pl.DataFrame(
        {
            "observation_date": list(panel.dates),
            "wti_usd_bbl": panel.wti_usd_bbl,
            "brent_usd_bbl": panel.brent_usd_bbl,
            "heating_oil_usd_bbl": panel.heating_oil_usd_bbl,
            "henry_hub_usd_mmbtu": panel.henry_hub_usd_mmbtu,
        }
    )
