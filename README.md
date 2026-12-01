# Energy Futures Statistical Arbitrage

**Status:** Minimum Viable Research Demonstration (Synthetic Engle–Granger + Core M1 Data Foundation)

Quantitative research on cointegration, mean-reversion spread modeling, and causal futures data alignment in global energy futures markets (`CL`, `B`/`BRN`, `G`, `HO`, `RB`, `NG`).

> [!NOTE]
> **Synthetic Demonstration Only:** All numerical results and plots currently reported in this repository come from deterministic **synthetic time-series simulations and synthetic 1-minute bar fixtures**. They demonstrate econometric correctness and anti-leakage pipeline mechanics and **are not empirical evidence from live energy futures markets**.

---

## Motivation & Research Questions

Cross-exchange energy futures spreads (e.g., WTI–Brent locational spreads, Gasoil–ULSD distillate spreads, and refinery crack baskets) are widely discussed as mean-reverting relative-value trades. However, naïve statistical arbitrage backtests suffer from three pervasive methodological failures:
1. **Conflating correlation with cointegration** (two drifting $I(1)$ random walks can exhibit strong level correlation without any stationary long-run equilibrium).
2. **Look-ahead bias from asynchronous exchange closes and incomplete bars** (e.g., interpreting bar-start timestamps as completed bars, or pairing ICE London settlements with NYMEX 14:30 ET settlements).
3. **Continuous-contract price distortion** from arithmetic or ratio back-adjustment prior to cointegration testing.

This project addresses two foundational questions:
- **Q1 (Data Causality):** How do we enforce strict DST-safe completed-bar alignment (`bar_end_et <= 14:30:00 ET`), negative futures price retention (`2020-04-20` WTI regime), and causal Open Interest publication gating (`ts_available_utc <= decision_ts_utc`) on raw 1-minute data?
- **Q2 (Econometric Identification):** Under the Engle–Granger two-step framework with **MacKinnon (2010) $N=2$ cointegration critical values**, does our estimator accurately recover known hedge ratios and OU half-lives on a cointegrated $I(1)$ pair while rejecting independent random walks?

---

## Methodology

### 1. Causal Data Foundation (`src/energy_stat_arb/data/`)
- **Config & Schema Contracts (`config.py`, `schemas.py`):** Frozen `pydantic` v2 schemas validate instrument contract economics (`tick_size * contract_multiplier == tick_value_usd`), IANA timezones (`America/New_York`, `Europe/London`), configurable futures symbol formats (`cme_short`, `cme_long`, `ice_fm` with no silent century guessing), and strict UTC Polars/PyArrow dtypes.
- **Auditable QA (`qa.py`):** Flags out-of-order records, duplicate `(bar_start_utc, raw_symbol)` keys, incomplete intervals (`!= 60s`), OHLC inconsistencies, and non-positive prices—explicitly **retaining negative prices** as valid market observations.
- **DST-Safe Completed-Bar Alignment (`aligner.py`):** Treats `ts_event` as the inclusive bar start (`bar_end_utc = bar_start_utc + 60s`), selecting strictly the last completed 1-minute bar with `bar_end_et <= 14:30:00 ET` within configurable staleness bounds—without synthetic VWAP proxies or forward-filling across closed holidays.

### 2. Engle–Granger Two-Step Cointegration (`src/energy_stat_arb/econometrics/cointegration.py`)
1. **Integration Order Check ($I(1)$):** Verify both $Y_t$ and $X_t$ fail to reject unit root in levels and reject unit root in first differences via Augmented Dickey–Fuller (BIC lag selection over a common effective sample) using MacKinnon (2010) $N=1$ asymptotic critical values.
2. **Step 1 (Cointegrating Regression):** Fit $Y_t = \alpha + \beta X_t + u_t$ via OLS to estimate hedge ratio $\hat{\beta}$.
3. **Step 2 (Residual Stationarity with Cointegration Critical Values):** Test $\hat{u}_t$ via ADF against **MacKinnon (2010) finite-sample $N=2$ cointegration critical values** ($\text{CV}(T) = \beta_\infty + \beta_1 / T + \beta_2 / T^2$, stricter than standard univariate ADF critical values).
4. **Spread Mean-Reversion Speed:** Fit discrete AR(1) $u_t = a + \phi u_{t-1} + \eta_t$ to compute implied Ornstein–Uhlenbeck half-life $t_{1/2} = -\ln(2)/\ln(\phi)$.

---

## How to Run

### Setup (Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

*(Note: On Windows hosts where Application Control blocks `mypyc` compiled extensions in `mypy`, reinstall pure-Python `mypy` via `python -m pip install --no-binary mypy --no-deps --force-reinstall mypy`.)*

### Run Offline Test Suite, Linter & Type Checker
```powershell
python -m pytest --cov=energy_stat_arb --cov-report=term-missing -v
ruff check src tests scripts
python -m mypy --config-file pyproject.toml src tests scripts
```

### Run Reproducible Synthetic Cointegration Experiment
```powershell
python scripts/run_synthetic_cointegration.py
```

---

## Reproducible Synthetic Results ($T = 500$)

Generated deterministically by `scripts/run_synthetic_cointegration.py` (saved to [synthetic_cointegration_summary.json](docs/synthetic_cointegration_summary.json)):

| Scenario | $\hat{\alpha}$ | $\hat{\beta}$ (Hedge Ratio) | Level Corr | Return Corr | Both $I(1)$ (5%) | EG Residual $t$-stat | MacKinnon $N=2$ 5% CV | Cointegrated (5%) | Implied OU Half-Life |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Synthetic Cointegrated Pair** (true $\beta=1.35, \phi=0.85$) | `3.9786` | `1.3505` | `0.9964` | `0.9143` | `True` | `-5.8212` | `-3.3500` | **`True`** | `4.94` steps |
| **Synthetic Independent Random Walks** | `32.7084` | `0.4304` | `0.5060` | `-0.0256` | `True` | `-1.7787` | `-3.3500` | **`False`** | `46.15` steps *(non-stationary)* |

### Synthetic Cointegrated Pair (`seed=42`)
![Synthetic Cointegrated Pair](docs/figures/cointegrated_pair.svg)

### Synthetic Independent Random Walks (`seed=108`)
![Synthetic Independent Random Walks](docs/figures/independent_random_walks.svg)

---

## Repository Structure

```text
energy-futures-statistical-arbitrage/
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── pyproject.toml
├── configs/                 # Instrument specs, session schedules, M1 pipeline configs
├── data/
│   ├── README.md
│   └── synthetic/           # Lightweight deterministic CSV/JSON test fixtures
├── docs/
│   └── figures/             # Reproducible SVG plots from synthetic experiments
├── scripts/                 # Runnable experiment entry points
├── src/
│   └── energy_stat_arb/
│       ├── config.py        # Pydantic v2 configuration schemas & loaders
│       ├── data/            # schemas.py, qa.py, aligner.py (implemented)
│       ├── econometrics/    # cointegration.py (Engle-Granger + MacKinnon 2010 CVs)
│       ├── evaluation/      # plots.py (deterministic SVG visualization)
│       ├── strategy/        # Planned (M3)
│       └── backtest/        # Planned (M3)
└── tests/                   # Offline pytest unit & causality test suite
```

---

## Limitations & Planned Future Work

- **Synthetic Data Only:** No commercial exchange feeds (`GLBX.MDP3` / `IFEU.IMPACT`) have been downloaded (`$0.00` spend limit enforced); empirical testing on licensed futures curves remains future work.
- **Deferred M1/M2/M3 Modules:** Separate `calendar.py`, instrument-specific `roll_rules.py`, causal `chain_builder.py`, dry-run `databento_client.py`, multivariate **Johansen VECM** (`r >= 1` trace/max-eigenvalue testing), and walk-forward multi-leg roll/cost simulation are planned next stages and are **not** yet implemented.
- **Unverified Historical Symbology & Calendars:** Pre-2023 `IFEU.IMPACT` raw symbol variants and historical CME/ICE special holidays/early closes are explicitly flagged `verified: false` in `configs/` pending licensed metadata inspection.

---

## Data & Reproducibility Policy

- **No raw commercial datasets, vendor extracts, employer materials, or API credentials are committed.**
- All `data/raw/`, `data/processed/`, `.env`, and binary market-data files are excluded via `.gitignore`.

## License

This project is licensed under the [MIT License](LICENSE).
