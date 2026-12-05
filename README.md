# Energy Futures Statistical Arbitrage

[![CI](https://github.com/mohitkumar003/energy-futures-statistical-arbitrage/actions/workflows/ci.yml/badge.svg)](https://github.com/mohitkumar003/energy-futures-statistical-arbitrage/actions/workflows/ci.yml)

**Status:** Research Framework (Causal Alignment, Engle–Granger + MacKinnon 2010, Custom Johansen VECM, Causal Walk-Forward Backtest & Public EIA/FRED Empirical Validation)

Quantitative research framework for testing cointegration, multivariate equilibrium rank, and causal mean-reversion spread strategies across energy markets (`CL`, `BRN`/`B`, `HO`, `RB`, `G`, `NG`).

> [!IMPORTANT]
> **Synthetic vs. Public Empirical Data Boundary:**
> - **Synthetic Tests (`run_synthetic_cointegration.py`):** Deterministic unit tests and synthetic series validating Engle–Granger, Johansen, causal rolling/walk-forward mechanics, and contract-roll P&L separation.
> - **Public Benchmark Study (`run_public_energy_study.py`):** Empirical validation on **2,190 aligned daily observations (`2018-01-02` to `2026-12-01`) of public EIA/FRED physical spot benchmarks** (`DCOILWTICO`, `DCOILBRENTEU`, `DHOILNYH`). These are public cash assessments, **not** exchange-traded futures bars; commercial CME/ICE tick downloads remain excluded under zero-spend controls.

---

## 1. Research Problem & Motivation

Relative-value spreads across energy benchmarks (WTI vs. Brent, Heating Oil/ULSD vs. Crude, 3-2-1 crack baskets) exhibit strong structural co-movement, yet naïve statistical arbitrage research routinely fails from four errors:
1. **Conflating correlation with cointegration:** Independent drifting $I(1)$ random walks can show high level correlation without an equilibrium restoring force.
2. **Look-ahead bias in timestamps and parameters:** Using incomplete 1-minute bars, ignoring London–New York DST mismatch weeks or exchange early closes, and estimating OLS hedge ratios $\hat{\beta}$ over the full sample before computing trading Z-scores.
3. **Contaminated futures P&L on rolls:** Computing backtest returns on back-adjusted levels or across unadjusted contract roll gaps produces phantom P&L.
4. **Mis-specified half-lives and critical values:** Using univariate ADF tables on Step 2 cointegration residuals or reporting Ornstein–Uhlenbeck half-lives on non-stationary spreads.

---

## 2. Methodology & Mathematical Foundations

### A. Causal Data, Calendar & Roll Separation (`src/energy_stat_arb/data/`)
- **Strict Contracts & QA (`config.py`, `schemas.py`, `qa.py`):** Validates contract economics (`tick_size * contract_multiplier == tick_value_usd`), IANA timezones, explicit symbol formats (`cme_short`, `cme_long`, `ice_fm`), and preserves negative prices (`2020-04-20` WTI) with audit flags.
- **Calendar-Aware DST Alignment (`aligner.py`):** Enforces `ts_event` = inclusive bar start (`bar_end_utc = bar_start_utc + 60s`), maps overnight Globex sessions (`18:00 ET` open) to the subsequent trading day, filters holidays/early closes from `calendars.yaml`, and pairs cross-exchange snapshots strictly at identical `decision_ts_utc` cutoffs.
- **Causal Rolling & P&L Separation (`continuous.py`):** Separates unadjusted active contract prices (`unadjusted_coint_levels`) from contract-consistent daily changes (`roll_free_pnl_changes`) and filters Open Interest strictly by `ts_available_utc <= decision_ts_utc` and `ts_ref < session_date_et`.

### B. Engle–Granger Two-Step, MacKinnon (2010) CVs & OU Half-Life (`econometrics/cointegration.py`)
1. **Unit-Root & Trend Check:** Tests levels and first differences via ADF with BIC lag selection over a common effective sample using 4-term **MacKinnon (2010)** finite-sample $N=1$ critical values ($\text{CV}(T) = \beta_\infty + \beta_1/T + \beta_2/T^2 + \beta_3/T^3$), supporting `"n"`, `"c"`, and `"ct"` deterministic terms and thin-SVD covariance estimation.
2. **Cointegrating Regression & Step 2 Test:** Estimates $Y_t = \alpha + \beta X_t + u_t$ via SVD least squares, then tests $\hat{u}_t$ without an intercept against finite-sample $N=2$ MacKinnon (2010) critical values.
3. **Ornstein–Uhlenbeck Mean Reversion:** Discretizing $du_t = -\kappa(u_t - \mu)\,dt + \sigma\,dW_t$ over step $\Delta t$ yields $u_t = a + \phi u_{t-1} + \eta_t$ with $\phi = e^{-\kappa\Delta t}$. When $0 < \phi < 1$ and stationarity holds, $\kappa = -\ln(\phi)/\Delta t > 0$ and the half-life is $t_{1/2} = +\ln(2)/\kappa = -\Delta t\,\ln(2)/\ln(\phi) > 0$. If stationarity is rejected or $\phi \notin (0, 1)$, half-life is reported as `None`.

### C. Custom Johansen VECM Rank Estimation (`econometrics/johansen.py`)
Implements Johansen (1991, 1995) reduced-rank VECM estimation ($\Delta Y_t = \Pi Y_{t-1} + \sum_{i=1}^{k} \Gamma_i \Delta Y_{t-i} + \Phi D_t + \varepsilon_t$) directly in NumPy/SciPy:
- Concentrates out deterministic terms (`det_order` $\in \{-1, 0, 1\}$) and lagged differences via least squares.
- Whitens $S_{kk}$ and $S_{00}$ via symmetric eigendecomposition (`scipy.linalg.eigh`) with rank-deficiency guards, solving the canonical correlation eigenproblem $S_{kk}^{-1/2} S_{k0} S_{00}^{-1} S_{0k} S_{kk}^{-1/2}$ to obtain real ordered eigenvalues $\lambda_1 \ge \dots \ge \lambda_m$.
- Computes Trace and Maximum-Eigenvalue likelihood-ratio statistics against MacKinnon–Haug–Michelis (1999) tables (`1 <= m <= 12`).

### D. Strictly Causal Signal & Walk-Forward Backtest (`strategy/signals.py`, `backtest/engine.py`)
- At each bar $t$, `(alpha_t, beta_t, mu_t, sigma_t)` are fitted strictly on `[start .. t-1]` (`rolling` or `expanding`) and applied out-of-sample to bar $t$ to compute `z_scores[t]` and discrete entry/exit/stop targets (`entry_z`, `exit_z`, `stop_z`).
- Open positions optionally freeze entry `beta_t` to avoid micro-rebalance churn, execute into $t \to t+1$ returns (supporting separate roll-free `pnl_changes`), charge explicit per-unit commission + tick slippage, and are evaluated via expanding walk-forward folds gated by strictly in-sample cointegration tests. Each OOS fold retains trailing pre-fold observations strictly for causal parameter warm-up, initializes signal trading state flat (`curr_pos = 0`) at `train_end`, and force-flattens any open position on the final fold bar `test_end - 1` so fold P&L and exit costs remain self-contained.

---

## 3. Repository Architecture

```text
energy-futures-statistical-arbitrage/
├── .github/workflows/ci.yml   # GitHub Actions CI (pytest, Ruff, strict mypy)
├── pyproject.toml             # Dependencies & strict tool configs
├── configs/                   # Instrument specs, session schedules, M1 pipeline configs
├── data/
│   ├── README.md
│   └── synthetic/             # Lightweight deterministic CSV/JSON test fixtures
├── docs/
│   ├── synthetic_cointegration_summary.json
│   ├── public_energy_summary.json
│   └── figures/               # Reproducible SVG outputs
├── scripts/
│   ├── run_synthetic_cointegration.py
│   └── run_public_energy_study.py
├── src/energy_stat_arb/
│   ├── config.py              # Pydantic v2 config contracts
│   ├── data/                  # schemas.py, qa.py, aligner.py, continuous.py, public_fred.py
│   ├── econometrics/          # cointegration.py (EG/ADF/OU), johansen.py (VECM)
│   ├── strategy/              # signals.py (causal rolling/expanding Z-score signals)
│   ├── backtest/              # engine.py (cost-aware spread + walk-forward engine)
│   └── evaluation/            # plots.py (pure-Python SVG rendering)
└── tests/                     # Offline pytest unit, causality, and statistical tests
```

---

## 4. Installation & Reproduction

### Setup (Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

### Run Tests, Linter & Strict Type Checker
```powershell
python -m pytest --cov=energy_stat_arb --cov-report=term-missing -v
ruff check src tests scripts
python -m mypy --config-file pyproject.toml src tests scripts
```

### Reproduce Synthetic & Public Benchmark Experiments
```powershell
python scripts/run_synthetic_cointegration.py
python scripts/run_public_energy_study.py
```

### Public FRED / EIA Benchmark Attribution & Scope
- **Data Source:** Daily spot assessments (`DCOILWTICO`, `DCOILBRENTEU`, `DHOILNYH`) originate from the U.S. Energy Information Administration (EIA) and are retrieved via public St. Louis Fed FRED CSV endpoints (`run_public_energy_study.py`), cached locally to gitignored `data/raw/fred_energy_daily.csv`.
- **Scope:** Free public daily cash spot benchmarks only (no commercial futures tick data, no roll mechanics, and not a substitute for exchange-traded `CL`/`BRN`/`HO` futures backtests).

---

## 5. Experimental Results

### Experiment A — Synthetic Cointegration Controls ($T = 500$, Seeded)
From [synthetic_cointegration_summary.json](docs/synthetic_cointegration_summary.json):

| Scenario | $\hat{\beta}$ | Level Corr | Return Corr | EG $t$-stat | MacKinnon 5% CV | Coint (5%) | OU Half-Life |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Synthetic Cointegrated Pair** ($\beta=1.35, \phi=0.85$) | `1.3505` | `0.9964` | `0.9143` | `-5.7694` | `-3.3488` | **`True`** | `4.94` steps |
| **Synthetic Independent Random Walks** | `0.4304` | `0.5060` | `-0.0256` | `-1.7920` | `-3.3488` | **`False`** | `None` *(non-stationary)* |

![Synthetic Cointegrated Pair](docs/figures/cointegrated_pair.svg)

![Synthetic Independent Random Walks](docs/figures/independent_random_walks.svg)

### Experiment B — Public EIA/FRED Energy Spot Benchmarks (`2018-01-02` to `2026-12-01`, $N = 2{,}190$ days)
From [public_energy_summary.json](docs/public_energy_summary.json) (inner-aligned daily public spot assessments; `DHOILNYH` converted from `$/gal` to `$/bbl` via `× 42`):

- **Brent vs. WTI (`DCOILBRENTEU` vs `DCOILWTICO`):** $\hat{\beta} = 1.0667$, EG $t = -6.1941$ (5% CV `-3.3390`, cointegrated), OU half-life `3.57` days.
- **Heating Oil vs. WTI (`DHOILNYH*42` vs `DCOILWTICO`):** $\hat{\beta} = 1.7736$, EG $t = -3.7889$ (5% CV `-3.3390`, cointegrated), OU half-life `21.62` days.
- **3-Leg Johansen (`det_order=0`, `k_ar_diff=1`):** Trace stats `[131.3600, 27.0365, 4.5889]` vs. 5% CVs `[29.7961, 15.4943, 3.8415]` and 1% CVs `[35.4628, 19.9349, 6.6349]`; primary vector `[1.0, -0.9911, -0.0561]`.
  - *Economic rank interpretation:* All 3 spot series individually fail to reject a unit root at 5% (ADF `t = -2.62, -2.51, -2.14` vs 5% CV `-2.86`). The hypothesized economic structure of 1 shared crude factor motivates rank **$r = 2$** (`Brent-WTI` locational spread + `HO-WTI` crack spread), which is selected at **1% (`4.5889 < 6.6349`)** and under `det_order=-1` at 5% (`0.0717 < 4.1296`). However, at 5% under the Case III benchmark specification (`det_order=0`), `trace[2] = 4.5889` exceeds `3.8415` (`r = 3`), reflecting sensitivity to deterministic assumptions, significance thresholds, and bounded `2018–2026` range behavior rather than an unambiguous statistical proof of rank 2.
- **Spot-Benchmark Walk-Forward Simulation (Brent vs. WTI — Non-Tradable Cash Assessments, Not Futures):**
  - Sizing & assumptions: `100` bbl base leg (`Brent`) vs `-100 * beta` bbl (`WTI`) on `$100,000` nominal capital (`~0.17x` unlevered notional, `1,938` OOS trading days across `31` expanding `63d` folds; `27` active cointegrated folds, `4` skipped flat; friction `$0.0225`/bbl/leg). Each fold starts with flat trading state at `train_end` (preserving pre-fold bars only for rolling parameter warm-up) and force-flattens on `test_end - 1`.
  - OOS Net P&L: **`$9,831.78`** (`+9.83%` cumulative / `~1.23%` annualized on `$100k` nominal capital; `$460.09` costs, `50` trades).
  - OOS Annualized Sharpe: **`0.729`** (`mean(daily_ret) / std(daily_ret) * sqrt(252)`, invariant to capital denominator) | Max Drawdown: **`2.16%`**.

![Public Energy Brent vs WTI](docs/figures/public_energy_wti_brent.svg)

---

## 6. Limitations & Future Research Directions

- **Spot Benchmarks vs. Futures Execution:** FRED assessments are non-tradable daily spot benchmarks without exchange settlement synchronization, contract rolls, funding/storage carry, or intraday bid-ask depth. Do **not** treat spot OOS Sharpe (`0.729`) as tradable net futures strategy alpha.
- **Unverified Historical Exchange Schedules:** `configs/calendars.yaml` and pre-2023 `IFEU.IMPACT` historical symbology remain marked `verified: false` until licensed exchange feeds (`GLBX.MDP3`, `IFEU.IMPACT`) are ingested.
- **Future Directions:** State-space Kalman filter hedge-ratio tracking, Markov regime-switching spread models to guard against structural breaks (e.g., 2020 negative WTI / refinery supply shocks), and multi-leg Johansen VECM execution simulation across full CME/ICE futures curves.

## License

This project is licensed under the [MIT License](LICENSE).
