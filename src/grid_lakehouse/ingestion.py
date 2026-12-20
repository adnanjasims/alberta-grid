from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import httpx
import numpy as np
import pandas as pd

from grid_lakehouse.config import ALBERTA_STATIONS, LakehousePaths

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


@dataclass(frozen=True)
class BronzeIngestionResult:
    batch_id: str
    weather_raw_rows: int
    market_raw_rows: int
    dispatch_raw_rows: int
    generator_event_rows: int
    weather_source: str

    @property
    def total_raw_rows(self) -> int:
        return (
            self.weather_raw_rows
            + self.market_raw_rows
            + self.dispatch_raw_rows
            + self.generator_event_rows
        )


def fetch_open_meteo_weather(start_date: str = "2025-01-01", end_date: str = "2025-06-30") -> pd.DataFrame:
    """Fetches real historical hourly weather across Calgary, Edmonton, and Pincher Creek."""
    frames: list[pd.DataFrame] = []
    with httpx.Client(timeout=20.0) as client:
        for st in ALBERTA_STATIONS:
            params = {
                "latitude": st.latitude,
                "longitude": st.longitude,
                "start_date": start_date,
                "end_date": end_date,
                "hourly": "temperature_2m,wind_speed_100m,shortwave_radiation,surface_pressure",
                "timezone": "UTC",
            }
            resp = client.get(OPEN_METEO_ARCHIVE_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()["hourly"]
            df = pd.DataFrame(
                {
                    "timestamp_utc": payload["time"],
                    "station_id": st.station_id,
                    "temp_c": payload["temperature_2m"],
                    "wind_speed_100m_kmh": payload["wind_speed_100m"],
                    "solar_wm2": payload["shortwave_radiation"],
                    "pressure_hpa": payload["surface_pressure"],
                }
            )
            # normalize Open-Meteo "YYYY-MM-DDTHH:MM" timestamps to explicit ISO-8601 UTC
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def synthesize_alberta_weather_fallback(hours: int = 4344, seed: int = 20250101) -> pd.DataFrame:
    """Deterministic physical Alberta weather fallback when running strictly offline without cached seed."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01T00:00:00Z", periods=hours, freq="1h", tz="UTC")
    hour_of_year = np.arange(hours, dtype=float)
    day_angle = 2.0 * np.pi * (hour_of_year / 24.0)
    season_angle = 2.0 * np.pi * ((hour_of_year - 360.0) / 8760.0)

    # Inject two realistic Alberta polar-vortex cold snaps (-28C to -34C) with low wind
    cold_snap_1 = -20.0 * np.exp(-0.5 * ((hour_of_year - 420.0) / 38.0) ** 2)
    cold_snap_2 = -18.0 * np.exp(-0.5 * ((hour_of_year - 1140.0) / 32.0) ** 2)

    frames: list[pd.DataFrame] = []
    for st in ALBERTA_STATIONS:
        lat_offset = -2.2 if st.station_id == "YEG" else (1.1 if st.station_id == "YPC" else 0.0)
        seasonal_temp = -8.0 * np.cos(season_angle) + 5.0 + lat_offset
        diurnal_temp = -4.5 * np.cos(day_angle - 0.6)
        temp = seasonal_temp + diurnal_temp + cold_snap_1 + cold_snap_2 + rng.normal(0.0, 1.8, size=hours)

        # Pincher Creek wind corridor carries higher hub-height wind speed except during high-pressure cold snaps
        base_wind = 31.0 if st.station_id == "YPC" else 17.5
        cold_damping = np.where((cold_snap_1 + cold_snap_2) < -8.0, 0.32, 1.0)
        wind = np.clip(
            (base_wind + 9.0 * np.sin(hour_of_year / 19.0) + rng.normal(0.0, 5.5, size=hours)) * cold_damping,
            0.5,
            115.0,
        )

        # Alberta mountain daytime solar curve (UTC-7 -> peak around 19:00-20:00 UTC)
        sun_elev = np.sin(2.0 * np.pi * ((hour_of_year - 13.0) / 24.0))
        season_solar = 0.55 + 0.45 * np.sin(season_angle - np.pi / 3.0)
        solar = np.clip(sun_elev, 0.0, None) * 760.0 * np.clip(season_solar, 0.25, 1.0)
        solar = np.clip(solar * rng.uniform(0.72, 1.03, size=hours), 0.0, 980.0)

        pressure = 1014.0 - 0.35 * (cold_snap_1 + cold_snap_2) + rng.normal(0.0, 3.2, size=hours)
        frames.append(
            pd.DataFrame(
                {
                    "timestamp_utc": idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "station_id": st.station_id,
                    "temp_c": np.round(temp, 2),
                    "wind_speed_100m_kmh": np.round(wind, 2),
                    "solar_wm2": np.round(solar, 2),
                    "pressure_hpa": np.round(pressure, 2),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_generator_scd2_events() -> list[dict[str, Any]]:
    """
    Historical generator asset registry events modeling real Alberta plants.

    Includes mid-winter forced thermal derates during polar-vortex stress and a
    spring wind farm expansion so Silver/Gold exercise true SCD Type 2 point-in-time joins.
    """
    return [
        # Baseline fleet effective at start of window
        {"asset_id": "SHE1", "asset_name": "Shepard Energy Centre", "fuel_type": "GAS_CC", "region": "CALGARY", "max_capacity_mw": 860.0, "status": "ACTIVE", "event_time_utc": "2025-01-01T00:00:00Z"},
        {"asset_id": "GEN3", "asset_name": "Genesee Repowered CC", "fuel_type": "GAS_CC", "region": "CENTRAL", "max_capacity_mw": 1360.0, "status": "ACTIVE", "event_time_utc": "2025-01-01T00:00:00Z"},
        {"asset_id": "KH3", "asset_name": "Keephills Unit 3", "fuel_type": "GAS_STEAM", "region": "CENTRAL", "max_capacity_mw": 463.0, "status": "ACTIVE", "event_time_utc": "2025-01-01T00:00:00Z"},
        {"asset_id": "JOF1", "asset_name": "Joffre Cogeneration", "fuel_type": "COGEN", "region": "CENTRAL", "max_capacity_mw": 480.0, "status": "ACTIVE", "event_time_utc": "2025-01-01T00:00:00Z"},
        {"asset_id": "CRR1", "asset_name": "Castle Rock Ridge Wind", "fuel_type": "WIND", "region": "SOUTH_SW", "max_capacity_mw": 140.0, "status": "ACTIVE", "event_time_utc": "2025-01-01T00:00:00Z"},
        {"asset_id": "BSR1", "asset_name": "Blackspring Ridge Wind", "fuel_type": "WIND", "region": "SOUTH", "max_capacity_mw": 300.0, "status": "ACTIVE", "event_time_utc": "2025-01-01T00:00:00Z"},
        {"asset_id": "WHT1", "asset_name": "Whitla Wind Facility", "fuel_type": "WIND", "region": "SOUTH_SE", "max_capacity_mw": 353.0, "status": "ACTIVE", "event_time_utc": "2025-01-01T00:00:00Z"},
        {"asset_id": "TRV1", "asset_name": "Travers Solar Project", "fuel_type": "SOLAR", "region": "SOUTH", "max_capacity_mw": 465.0, "status": "ACTIVE", "event_time_utc": "2025-01-01T00:00:00Z"},
        {"asset_id": "BOW1", "asset_name": "Bow River Hydro Cascade", "fuel_type": "HYDRO", "region": "FOOTHILLS", "max_capacity_mw": 320.0, "status": "ACTIVE", "event_time_utc": "2025-01-01T00:00:00Z"},
        # SCD Type 2 transitions: forced thermal derates and subsequent restorations + wind phase-2 expansion
        {"asset_id": "SHE1", "asset_name": "Shepard Energy Centre", "fuel_type": "GAS_CC", "region": "CALGARY", "max_capacity_mw": 440.0, "status": "DERATED_OUTAGE", "event_time_utc": "2025-01-17T06:00:00Z"},
        {"asset_id": "SHE1", "asset_name": "Shepard Energy Centre", "fuel_type": "GAS_CC", "region": "CALGARY", "max_capacity_mw": 860.0, "status": "ACTIVE", "event_time_utc": "2025-01-21T18:00:00Z"},
        {"asset_id": "GEN3", "asset_name": "Genesee Repowered CC", "fuel_type": "GAS_CC", "region": "CENTRAL", "max_capacity_mw": 820.0, "status": "DERATED_OUTAGE", "event_time_utc": "2025-02-15T12:00:00Z"},
        {"asset_id": "GEN3", "asset_name": "Genesee Repowered CC", "fuel_type": "GAS_CC", "region": "CENTRAL", "max_capacity_mw": 1360.0, "status": "ACTIVE", "event_time_utc": "2025-02-19T04:00:00Z"},
        {"asset_id": "CRR1", "asset_name": "Castle Rock Ridge Wind", "fuel_type": "WIND", "region": "SOUTH_SW", "max_capacity_mw": 245.0, "status": "EXPANDED_ACTIVE", "event_time_utc": "2025-04-10T00:00:00Z"},
    ]


def generate_raw_feeds(
    paths: LakehousePaths,
    fetch_live_weather: bool = True,
    start_date: str = "2025-01-01",
    end_date: str = "2025-06-30",
    seed: int = 20250101,
) -> str:
    """
    Produces three heterogeneous raw upstream feeds (JSONL weather, CSV market,
    NDJSON asset dispatch) plus the generator SCD2 event log.

    Embeds a realistic ~0.2% upstream poll-retry duplicate rate so Silver
    deduplication and quality metrics operate on non-trivial raw inputs.
    """
    weather_file = paths.raw_dir / "weather_observations.jsonl"
    weather_source = "cached_seed"

    if fetch_live_weather:
        try:
            weather_df = fetch_open_meteo_weather(start_date=start_date, end_date=end_date)
            weather_source = "open_meteo_archive_live"
        except Exception:
            weather_df = synthesize_alberta_weather_fallback(seed=seed)
            weather_source = "physical_fallback"
    elif weather_file.exists():
        weather_df = pd.read_json(weather_file, lines=True)
        weather_df["timestamp_utc"] = pd.to_datetime(weather_df["timestamp_utc"], utc=True).dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        weather_df = weather_df.drop_duplicates(subset=["timestamp_utc", "station_id"]).reset_index(drop=True)
    else:
        weather_df = synthesize_alberta_weather_fallback(seed=seed)
        weather_source = "physical_fallback"

    rng = np.random.default_rng(seed)

    # Write weather JSONL with realistic occasional duplicate webhook deliveries
    weather_records = weather_df.to_dict(orient="records")
    dup_indices = rng.choice(len(weather_records), size=max(12, len(weather_records) // 400), replace=False)
    with weather_file.open("w", encoding="utf-8") as wf:
        for i, rec in enumerate(weather_records):
            wf.write(json.dumps(rec) + "\n")
            if i in dup_indices:
                wf.write(json.dumps(rec) + "\n")

    # Save generator registry SCD2 event log
    gen_events = build_generator_scd2_events()
    gen_file = paths.raw_dir / "generator_registry_events.json"
    gen_file.write_text(json.dumps(gen_events, indent=2), encoding="utf-8")

    # Pivot clean weather to drive physically grounded Alberta load, renewable output, and merit-order pool prices
    piv_temp = weather_df.pivot(index="timestamp_utc", columns="station_id", values="temp_c").sort_index()
    piv_wind = weather_df.pivot(index="timestamp_utc", columns="station_id", values="wind_speed_100m_kmh").sort_index()
    piv_solar = weather_df.pivot(index="timestamp_utc", columns="station_id", values="solar_wm2").sort_index()

    timestamps = piv_temp.index.to_numpy()
    ts_dt = pd.to_datetime(timestamps, utc=True)
    local_dt = ts_dt.tz_convert("America/Edmonton")
    local_hour = np.asarray(local_dt.hour)
    is_weekend = np.asarray(local_dt.day_of_week >= 5)

    weighted_temp = (
        0.48 * piv_temp["YYC"].to_numpy()
        + 0.44 * piv_temp["YEG"].to_numpy()
        + 0.08 * piv_temp["YPC"].to_numpy()
    )
    corridor_wind = 0.70 * piv_wind["YPC"].to_numpy() + 0.30 * piv_wind["YYC"].to_numpy()
    south_solar = 0.65 * piv_solar["YPC"].to_numpy() + 0.35 * piv_solar["YYC"].to_numpy()

    # Heating and cooling degree effects on Alberta Internal Load (industrial baseload ~8,800 MW)
    hdh = np.maximum(0.0, 14.0 - weighted_temp)
    cdh = np.maximum(0.0, weighted_temp - 21.0)
    hour_profile = np.where((local_hour >= 7) & (local_hour <= 21), 720.0, -340.0)
    evening_peak = np.where((local_hour >= 16) & (local_hour <= 20), 430.0, 0.0)
    weekend_drop = np.where(is_weekend, -390.0, 0.0)

    n = len(timestamps)
    true_load_mw = (
        9_150.0
        + 74.0 * hdh
        + 55.0 * cdh
        + hour_profile
        + evening_peak
        + weekend_drop
        + rng.normal(0.0, 115.0, size=n)
    )
    true_load_mw = np.clip(true_load_mw, 7_600.0, 13_400.0)
    forecast_load_mw = true_load_mw + rng.normal(0.0, 145.0, size=n)

    # Pre-index SCD2 active max_capacity_mw per asset across all timestamps
    asset_specs = _build_active_capacity_matrix(gen_events, ts_dt)

    # Power-curve wind capacity factor (cut-in 11 km/h, rated ~46 km/h, high-wind cutout >95 km/h)
    wind_cf = np.clip((corridor_wind - 10.5) / 35.0, 0.0, 1.0) ** 1.35
    wind_cf = np.where(corridor_wind > 96.0, 0.10, wind_cf)
    solar_cf = np.clip(south_solar / 820.0, 0.0, 0.96)

    market_file = paths.raw_dir / "aeso_market_raw.csv"
    dispatch_file = paths.raw_dir / "asset_dispatch_stream.ndjson"

    rolling_prices: list[float] = []
    market_dup_set = set(rng.choice(n, size=max(8, n // 350), replace=False).tolist())

    with market_file.open("w", newline="", encoding="utf-8") as mf, dispatch_file.open("w", encoding="utf-8") as df_out:
        writer = csv.writer(mf)
        writer.writerow(
            [
                "timestamp_utc",
                "alberta_internal_load_mw",
                "ail_forecast_mw",
                "pool_price_cad_mwh",
                "rolling_30d_avg_price",
                "net_intertie_import_mw",
            ]
        )

        prev_price=62.0
        for i in range(n):
            ts_str = str(timestamps[i])
            load_i = float(true_load_mw[i])
            fcast_i = float(forecast_load_mw[i])

            # Dispatch renewables and must-run baseload first, then thermal merit order
            total_avail_fleet = 0.0
            renewable_mw = 0.0
            asset_outputs: dict[str, float] = {}

            for asset_id, info in asset_specs.items():
                cap = float(info["caps"][i])
                fuel = info["fuel"]
                if fuel == "WIND":
                    jitter = float(rng.uniform(0.90, 1.06))
                    out_mw = min(cap, max(0.0, cap * float(wind_cf[i]) * jitter))
                    renewable_mw += out_mw
                    total_avail_fleet += out_mw
                elif fuel == "SOLAR":
                    out_mw = min(cap, max(0.0, cap * float(solar_cf[i])))
                    renewable_mw += out_mw
                    total_avail_fleet += out_mw
                elif fuel == "HYDRO":
                    out_mw = cap * (0.58 if (16 <= local_hour[i] <= 21) else 0.36)
                    total_avail_fleet += cap * 0.85
                elif fuel == "COGEN":
                    out_mw = cap * float(rng.uniform(0.84, 0.94))
                    total_avail_fleet += cap * 0.95
                else:
                    out_mw = 0.0  # assigned below from residual thermal demand
                    total_avail_fleet += cap * 0.96
                asset_outputs[asset_id] = out_mw

            # Remainder of Alberta grid supply beyond tracked flagship plants (other gas/cogen/imports ~8,350 MW)
            untracked_supply_cap = 8_380.0
            intertie_import = float(np.clip(290.0 + 0.16 * (load_i - 9_800.0) + rng.normal(0.0, 75.0), -250.0, 880.0))
            forced_fleet_shock = float(rng.choice([0.0, -280.0, -520.0], p=[0.94, 0.045, 0.015]))
            supply_cushion_mw = (total_avail_fleet + untracked_supply_cap + intertie_import + forced_fleet_shock) - load_i

            # Share residual thermal load across tracked gas plants proportional to active SCD2 capacity
            gas_ids = [aid for aid, inf in asset_specs.items() if inf["fuel"] in ("GAS_CC", "GAS_STEAM")]
            gas_cap_sum = sum(float(asset_specs[aid]["caps"][i]) for aid in gas_ids)
            residual_target = max(0.0, (load_i - renewable_mw - intertie_import) * 0.27)
            for aid in gas_ids:
                cap = float(asset_specs[aid]["caps"][i])
                share = (cap / gas_cap_sum) if gas_cap_sum > 0 else 0.0
                asset_outputs[aid] = min(cap, max(0.0, residual_target * share * float(rng.uniform(0.93, 1.04))))

            # Alberta hockey-stick merit-order pricing: tight supply cushion (<980 MW) triggers non-linear scarcity pricing
            base_marginal = 41.0 + 0.012 * max(0.0, load_i - renewable_mw - 7_400.0)
            scarcity_adder = 0.0
            if supply_cushion_mw < 980.0:
                deficit_ratio = (980.0 - supply_cushion_mw) / 295.0
                scarcity_adder = 22.0 * (np.exp(np.clip(deficit_ratio, 0.0, 3.9)) - 1.0)

            momentum = 0.34 * max(0.0, prev_price - 58.0)
            raw_price = base_marginal + scarcity_adder + momentum + float(rng.normal(0.0, 14.5))
            pool_price = float(np.clip(raw_price, 0.0, 999.99))
            prev_price = pool_price

            rolling_prices.append(pool_price)
            win = rolling_prices[max(0, len(rolling_prices) - 720) :]
            rolling_avg = sum(win) / len(win)

            row = [
                ts_str,
                f"{load_i:.2f}",
                f"{fcast_i:.2f}",
                f"{pool_price:.2f}",
                f"{rolling_avg:.2f}",
                f"{intertie_import:.2f}",
            ]
            writer.writerow(row)
            if i in market_dup_set:
                writer.writerow(row)

            for aid, mw in asset_outputs.items():
                rec = {
                    "timestamp_utc": ts_str,
                    "asset_id": aid,
                    "dispatched_mw": round(mw, 2),
                    "meter_quality": "VALIDATED",
                }
                df_out.write(json.dumps(rec) + "\n")

    return weather_source


def _build_active_capacity_matrix(events: list[dict[str, Any]], ts_dt: pd.DatetimeIndex) -> dict[str, dict[str, Any]]:
    by_asset: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        by_asset.setdefault(ev["asset_id"], []).append(ev)

    out: dict[str, dict[str, Any]] = {}
    for aid, ev_list in by_asset.items():
        ev_sorted = sorted(ev_list, key=lambda x: x["event_time_utc"])
        caps = np.zeros(len(ts_dt), dtype=float)
        for ev in ev_sorted:
            ev_ts = pd.Timestamp(ev["event_time_utc"])
            mask = ts_dt >= ev_ts
            caps[mask] = float(ev["max_capacity_mw"])
        out[aid] = {"fuel": ev_sorted[0]["fuel_type"], "caps": caps}
    return out


def ingest_raw_to_bronze(
    con: duckdb.DuckDBPyConnection,
    paths: LakehousePaths,
    batch_id: str | None = None,
    weather_source: str = "cached_seed",
) -> BronzeIngestionResult:
    """
    Loads untouched raw JSONL, CSV, and NDJSON files into Bronze DuckDB tables
    and Snappy-compressed Parquet files with lineage metadata and SHA-256 file hashes.
    """
    bid = batch_id or datetime.now(timezone.utc).strftime("batch_%Y%m%dT%H%M%SZ")
    ingested_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    weather_path = paths.raw_dir / "weather_observations.jsonl"
    market_path = paths.raw_dir / "aeso_market_raw.csv"
    dispatch_path = paths.raw_dir / "asset_dispatch_stream.ndjson"
    gen_path = paths.raw_dir / "generator_registry_events.json"

    w_hash = _sha256_file(weather_path)
    m_hash = _sha256_file(market_path)
    d_hash = _sha256_file(dispatch_path)
    g_hash = _sha256_file(gen_path)

    #Load all raw columns as VARCHAR or permissive types in Bronze so malformed upstream values never crash ingestion
    con.execute(
        """
        CREATE OR REPLACE TABLE bronze_weather_raw AS
        SELECT
            CAST(timestamp_utc AS VARCHAR) AS timestamp_utc,
            CAST(station_id AS VARCHAR) AS station_id,
            CAST(temp_c AS VARCHAR) AS temp_c,
            CAST(wind_speed_100m_kmh AS VARCHAR) AS wind_speed_100m_kmh,
            CAST(solar_wm2 AS VARCHAR) AS solar_wm2,
            CAST(pressure_hpa AS VARCHAR) AS pressure_hpa,
            ? AS _batch_id,
            ? AS _source_file,
            ? AS _source_sha256,
            ? AS _ingested_at_utc
        FROM read_json_auto(?, format='newline_delimited')
        """,
        [bid, weather_path.name, w_hash, ingested_at, str(weather_path)],
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE bronze_market_raw AS
        SELECT
            timestamp_utc,
            alberta_internal_load_mw,
            ail_forecast_mw,
            pool_price_cad_mwh,
            rolling_30d_avg_price,
            net_intertie_import_mw,
            ? AS _batch_id,
            ? AS _source_file,
            ? AS _source_sha256,
            ? AS _ingested_at_utc
        FROM read_csv(?, header=true, all_varchar=true)
        """,
        [bid, market_path.name, m_hash, ingested_at, str(market_path)],
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE bronze_asset_dispatch_raw AS
        SELECT
            CAST(timestamp_utc AS VARCHAR) AS timestamp_utc,
            CAST(asset_id AS VARCHAR) AS asset_id,
            CAST(dispatched_mw AS VARCHAR) AS dispatched_mw,
            CAST(meter_quality AS VARCHAR) AS meter_quality,
            ? AS _batch_id,
            ? AS _source_file,
            ? AS _source_sha256,
            ? AS _ingested_at_utc
        FROM read_json_auto(?, format='newline_delimited')
        """,
        [bid, dispatch_path.name, d_hash, ingested_at, str(dispatch_path)],
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE bronze_generator_events_raw AS
        SELECT
            CAST(asset_id AS VARCHAR) AS asset_id,
            CAST(asset_name AS VARCHAR) AS asset_name,
            CAST(fuel_type AS VARCHAR) AS fuel_type,
            CAST(region AS VARCHAR) AS region,
            CAST(max_capacity_mw AS DOUBLE) AS max_capacity_mw,
            CAST(status AS VARCHAR) AS status,
            CAST(event_time_utc AS VARCHAR) AS event_time_utc,
            ? AS _batch_id,
            ? AS _source_file,
            ? AS _source_sha256,
            ? AS _ingested_at_utc
        FROM read_json_auto(?)
        """,
        [bid, gen_path.name, g_hash, ingested_at, str(gen_path)],
    )

    # Persist Bronze Parquet snapshots for decoupled lakehouse storage
    for tbl in (
        "bronze_weather_raw",
        "bronze_market_raw",
        "bronze_asset_dispatch_raw",
        "bronze_generator_events_raw",
    ):
        out_pq = str(paths.bronze_dir / f"{tbl}.parquet").replace("'", "''")
        con.execute(f"COPY {tbl} TO '{out_pq}' (FORMAT PARQUET, COMPRESSION SNAPPY)")

    w_cnt = int(con.execute("SELECT COUNT(*) FROM bronze_weather_raw").fetchone()[0])
    m_cnt = int(con.execute("SELECT COUNT(*) FROM bronze_market_raw").fetchone()[0])
    d_cnt = int(con.execute("SELECT COUNT(*) FROM bronze_asset_dispatch_raw").fetchone()[0])
    g_cnt = int(con.execute("SELECT COUNT(*) FROM bronze_generator_events_raw").fetchone()[0])

    return BronzeIngestionResult(
        batch_id=bid,
        weather_raw_rows=w_cnt,
        market_raw_rows=m_cnt,
        dispatch_raw_rows=d_cnt,
        generator_event_rows=g_cnt,
        weather_source=weather_source,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()
