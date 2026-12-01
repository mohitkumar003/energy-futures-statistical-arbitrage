# Energy Futures Statistical Arbitrage

**Status:** Research Design & Repository Initialization (Pre-Implementation)

Quantitative research on cointegration, Johansen methodology, and systematic mean-reversion strategies in global energy futures markets.

---

## Project Description

This repository investigates the existence, persistence, and net tradability of long-run equilibrium relationships across major global energy futures contracts:

- **WTI Crude Oil** (`CL`, CME/NYMEX)
- **Brent Crude Oil** (`BZ` / `B`, ICE Futures Europe)
- **Low Sulphur Gasoil** (`G`, ICE Futures Europe)
- **NY Harbor ULSD / Heating Oil** (`HO`, CME/NYMEX)
- **RBOB Gasoline** (`RB`, CME/NYMEX)
- **Henry Hub Natural Gas** (`NG`, CME/NYMEX)

Rather than treating return correlation as cointegration or assuming pre-adjusted continuous futures series preserve price-level equilibria, this project tests cointegration hypotheses directly on **individual contract expiration chains** and **timestamp-synchronized intraday/daily bars**.

---

## Core Research Objectives

1. **Econometric Rigor:** Verify $I(1)$ integration order (ADF, KPSS, Zivot–Andrews) and test multivariate cointegrating rank via the **Johansen Maximum Likelihood** procedure (Trace and Maximum Eigenvalue statistics, BIC lag selection, residual autocorrelation checks, and weak exogeneity analysis), benchmarked against Engle–Granger two-step regressions.
2. **Continuous-Contract Integrity:** Avoid price-level distortion from arithmetic/ratio back-adjustment and artificial roll jumps by estimating cointegrating vectors on matched-expiry windows and accounting for explicit contract-roll trades in simulation.
3. **Cross-Exchange Timestamp Alignment:** Eliminate asynchronous settlement bias (e.g., ICE Futures Europe vs. NYMEX settlement times) using synchronized intraday pricing windows.
4. **Ornstein–Uhlenbeck Spread Modeling & Walk-Forward Validation:** Calibrate mean-reversion speed and half-life on strictly causal rolling training windows, freezing parameters over out-of-sample trading blocks and reserving a held-out lockbox period.
5. **Execution Realism:** Separate gross theoretical research signals from net tradable PnL by modeling exchange/clearing fees, bid-ask crossing slippage, integer lot-size rounding across physical contract multipliers, legging risk, and explicit contract rolls.

---

## Planned Repository Structure

```text
energy-futures-statistical-arbitrage/
├── README.md
├── LICENSE
├── .gitignore
├── configs/                 # Universe specifications, roll calendars, and experiment configs
├── data/                    # Gitignored local raw/processed vendor cache + synthetic fixtures
├── docs/                    # Architecture specifications and research notes
├── notebooks/               # Read-only analysis and diagnostic reports
├── src/
│   ├── data/                # Vendor ingestion adapters, timezone sync, roll calendar engine
│   ├── econometrics/        # Stationarity tests, Engle-Granger, Johansen VECM, OU calibration
│   ├── strategy/            # Spread builder, causal Z-score signals, integer lot sizing, stops
│   ├── backtest/            # Multi-leg individual-contract simulator, roll & cost accounting
│   └── evaluation/          # Performance metrics, multiple-testing controls (DSR/FDR)
└── tests/                   # Synthetic verification, zero-leakage, and accounting tests
```

---

## Data & Reproducibility Policy

- **No raw commercial datasets, vendor extracts, or API credentials are committed to this repository.**
- All `data/raw/`, `data/processed/`, `.env`, and binary market-data files are excluded via `.gitignore`.
- Implementation will begin following final review of the research specification.

---

## License

This project is licensed under the [MIT License](LICENSE).
