# Data Directory Policy

Commercial and exchange-licensed market datasets (e.g., Databento, Norgate Data, CME/ICE historical feeds) are strictly excluded from version control via `.gitignore`.

- Store local raw downloads and processed Parquet caches under `data/raw/` and `data/processed/` (both gitignored).
- Only tiny synthetic fixtures for unit testing belong in `data/synthetic/`.
