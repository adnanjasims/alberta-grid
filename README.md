# Alberta Grid

Multi-source Medallion (`Bronze -> Silver -> Gold`) data lakehouse, data-quality firewall, and 1-hour-ahead wholesale electricity price-spike engine for the Alberta power market.

Integrates 2025 hourly weather observations across Calgary (`YYC`), Edmonton (`YEG`), and the Pincher Creek wind corridor (`YPC`) with Alberta wholesale market load/price records and per-plant generator dispatch streams into **DuckDB** and Snappy-compressed **Parquet**.

## Architecture

1. **Multi-Source Ingestion & Bronze Layer (`src/grid_lakehouse/ingestion.py`)**
   - Ingests three heterogeneous upstream formats (`JSONL` station weather, `CSV` wholesale market load/pool prices, `NDJSON` plant dispatch stream) plus a `JSON` generator registry change log (`113,984` raw records across full-year 2025).
   - Preserves raw strings verbatim in Bronze DuckDB tables and Parquet snapshots stamped with `_batch_id`, `_source_file`, `_source_sha256`, and `_ingested_at_utc` lineage metadata.
   - Supports live historical pulls from the Open-Meteo Archive API as well as deterministic `--offline` execution.

2. **Silver Quality Firewall, Quarantine & SCD Type 2 (`src/grid_lakehouse/quality.py`)**
   - Validates upstream column contracts (`SchemaContractError` on schema drift) and enforces a null-burst circuit breaker (`>20%` critical nulls halts promotion).
   - Builds `dim_generator_asset_scd2` (**Slowly Changing Dimension Type 2**) with half-open `[effective_from_utc, effective_to_utc)` intervals tracking forced winter thermal derates (`SHE1`, `GEN3`) and wind capacity expansions (`CRR1`).
   - Deduplicates upstream poll retries idempotently via `ROW_NUMBER()` windows and routes domain violations (prices outside AESO statutory `$0.00-$999.99/MWh` bounds, orphan plant IDs, dispatch exceeding active SCD2 rated capacity, corrupt timestamps) into `silver_quarantine_rejects`.

3. **Gold Star Schema & Analytical BI Marts (`src/grid_lakehouse/transform.py`)**
   - Dimensions: `dim_date_hour` (Mountain Time `America/Edmonton` peak/off-peak market conventions), `dim_weather_station`, `dim_generator_asset_scd2`.
   - Facts: `fact_hourly_grid_market` (`8,760` hourly grain rows) and `fact_hourly_asset_dispatch` (`78,840` rows joined point-in-time to active SCD2 surrogate keys).
   - BI Marts: `mart_cold_snap_attribution` and `mart_fuel_mix_daily`.

4. **Statistical Drift Observatory & Data Chaos Harness (`observability.py`, `chaos.py`)**
   - Monitors continuous distributions with two-sample **Kolmogorov-Smirnov (`ks_2samp`)** tests and **Population Stability Index (PSI)**.
   - Verifies pipeline resilience against **8 automated fault-injection scenarios**: schema drift, AESO price-cap violations, 35% null bursts, 400-row duplicate storms, SCD2 derated capacity breaches, orphan foreign keys, malformed timestamps, and +22% silent unit-scaling drift.

5. **Gold-Layer Price-Spike & Quantile Forecasting (`modeling.py`, `api.py`)**
   - Trains strictly causal 1-hour-ahead **LightGBM** models (binary `>=$200/MWh` spike classifier, L1 point regressor, and `p90` upper-tail risk quantile regressor) benchmarked against a 24-hour seasonal-naive baseline.
   - Serves Gold KPIs, cold-snap attribution tables, SCD2 history, quarantine summaries, and holdout forecast bands via **FastAPI** (`http://127.0.0.1:8000`).

## Verified 2025 Pipeline Results

| Layer / Suite | Metric | Verified Result |
|---|---|---|
| **Bronze Ingestion** | Raw multi-format records (`JSONL` + `CSV` + `NDJSON` + `JSON`) | **113,984 rows** (`5.68s` full build + chaos + ML) |
| **Silver & SCD2** | Generator SCD2 versions / poll duplicates removed | **14 versions** / **90 duplicates removed** |
| **Gold Star Schema** | `fact_hourly_grid_market` / `fact_hourly_asset_dispatch` | **8,760 rows** / **78,840 rows** (`750` spike hours `>=$200/MWh`) |
| **Data Chaos Suite** | Injected upstream disasters caught / leaked to Gold | **8/8 caught (100%)**, **0 corrupted Gold rows** |
| **LightGBM Spike Model** | 1-hour-ahead `>=$200/MWh` ROC-AUC / PR-AUC | **0.996 ROC-AUC** / **0.975 PR-AUC** |
| **LightGBM Price Model** | Holdout MAE vs. 24h seasonal-naive baseline | **\$20.66/MWh** vs. **\$76.81/MWh** (**73.1% lower MAE**) |

### Sample Gold BI Finding (`mart_cold_snap_attribution`)

- **Mild (`-5C to 15C`) + High Wind (`>=420 MW`):** Avg price **\$72.32/MWh**, spike probability **0.0%**
- **Extreme Cold (`<=-18C`) + High Wind (`>=420 MW`):** Avg price **\$135.51/MWh**, spike probability **14.8%**
- **Extreme Cold (`<=-18C`) + Low Wind (`<180 MW`) + Thermal Outage:** Avg price **\$815.03/MWh** (**11.3x** baseline), `p95 = $999.99/MWh`, spike probability **93.2%**

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

#run the 20-test pytest suite (Medallion grain, SCD2 intervals, quarantine, chaos, ML, FastAPI)
pytest -v

#build Bronze/Silver/Gold, run all 8 chaos scenarios, and train LightGBM models (offline cached 2025 weather)
./scripts/run.sh all --offline

#optional: refresh 2025 weather directly from Open-Meteo Archive API
./scripts/run.sh all --start-date 2025-01-01 --end-date 2025-12-31

#launch the FastAPI analytics API and executive dashboard at http://127.0.0.1:8000
./scripts/run.sh serve --port 8000

#run standalone SQL showcase queries against the Gold Star Schema
./scripts/query.sh
```

## API Endpoints & CI

- `GET /api/health` readiness check with DuckDB status and Gold row counts
- `GET /api/kpis` executive market summary, quarantine count, SCD2 versions, and ML metrics
- `GET /api/daily-fuel-mix?season=WINTER_HEATING` daily generation mix and wholesale cost mart
- `GET /api/cold-snap-attribution` temperature, wind regime, and thermal outage price attribution
- `GET /api/scd2-history` generator fleet SCD Type 2 version history
- `GET /api/quality-summary` quarantine reject breakdown and 8-scenario chaos results
- `GET /api/spike-predictions?limit=168` holdout actuals, `p50`/`p90` forecast bands, and spike probabilities

Automated `pytest` checks run on every push and pull request to `main` via `.github/workflows/ci.yml`.
