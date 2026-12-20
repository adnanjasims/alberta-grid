from __future__ import annotations

from dataclasses import dataclass

import duckdb

from grid_lakehouse.config import ALBERTA_STATIONS, LakehousePaths, SPIKE_THRESHOLD_CAD_MWH


@dataclass(frozen=True)
class GoldBuildResult:
    fact_market_rows: int
    fact_dispatch_rows: int
    dim_date_hour_rows: int
    dim_station_rows: int
    spike_hours_count: int


def build_gold_star_schema(con: duckdb.DuckDBPyConnection, paths: LakehousePaths) -> GoldBuildResult:
    """
    Materializes the Gold dimensional Star Schema and analytical BI marts:
      - dim_weather_station
      - dim_date_hour (Alberta Mountain Time market hour-ending conventions)
      - dim_generator_asset_scd2 (promoted from Silver)
      - fact_hourly_asset_dispatch
      - fact_hourly_grid_market (unified hourly grain for BI + LightGBM modeling)
      - mart_cold_snap_attribution & mart_fuel_mix_daily
    """
    station_values = ", ".join(
        f"('{s.station_id}', '{s.station_name}', {s.latitude}, {s.longitude}, {s.elevation_m}, '{s.grid_role}', {s.load_weight})"
        for s in ALBERTA_STATIONS
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE dim_weather_station AS
        SELECT * FROM (
            VALUES {station_values}
        ) AS t(station_id, station_name, latitude, longitude, elevation_m, grid_role, load_weight)
        """
    )

    # Alberta power market uses Mountain Time (America/Edmonton) with Peak hours 08:00-22:59 local
    con.execute(
        """
        CREATE OR REPLACE TABLE dim_date_hour AS
        SELECT DISTINCT
            CAST(strftime(ts_utc AT TIME ZONE 'UTC', '%Y%m%d%H') AS BIGINT) AS date_hour_key,
            ts_utc,
            (ts_utc AT TIME ZONE 'America/Edmonton') AS ts_mountain_local,
            CAST(EXTRACT(YEAR FROM (ts_utc AT TIME ZONE 'America/Edmonton')) AS INTEGER) AS local_year,
            CAST(EXTRACT(MONTH FROM (ts_utc AT TIME ZONE 'America/Edmonton')) AS INTEGER) AS local_month,
            CAST(EXTRACT(DAY FROM (ts_utc AT TIME ZONE 'America/Edmonton')) AS INTEGER) AS local_day,
            CAST(EXTRACT(HOUR FROM (ts_utc AT TIME ZONE 'America/Edmonton')) AS INTEGER) AS local_hour,
            CAST(EXTRACT(ISODOW FROM (ts_utc AT TIME ZONE 'America/Edmonton')) AS INTEGER) AS iso_dayofweek,
            (EXTRACT(ISODOW FROM (ts_utc AT TIME ZONE 'America/Edmonton')) >= 6) AS is_weekend,
            (EXTRACT(HOUR FROM (ts_utc AT TIME ZONE 'America/Edmonton')) BETWEEN 8 AND 22) AS is_aeso_peak_hour,
            CASE
                WHEN EXTRACT(MONTH FROM (ts_utc AT TIME ZONE 'America/Edmonton')) IN (11, 12, 1, 2, 3) THEN 'WINTER_HEATING'
                WHEN EXTRACT(MONTH FROM (ts_utc AT TIME ZONE 'America/Edmonton')) IN (6, 7, 8) THEN 'SUMMER_COOLING'
                ELSE 'SHOULDER'
            END AS season_regime
        FROM silver_market_hourly
        ORDER BY ts_utc
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE fact_hourly_asset_dispatch AS
        SELECT
            CAST(strftime(d.ts_utc AT TIME ZONE 'UTC', '%Y%m%d%H') AS BIGINT) AS date_hour_key,
            d.ts_utc,
            d.asset_sk,
            d.asset_id,
            d.fuel_type,
            d.dispatched_mw,
            d.active_capacity_mw,
            ROUND(100.0 * d.dispatched_mw / NULLIF(d.active_capacity_mw, 0.0), 2) AS utilization_pct,
            (d.active_asset_status = 'DERATED_OUTAGE') AS is_derated_outage
        FROM silver_asset_dispatch_hourly d
        ORDER BY d.ts_utc, d.asset_id
        """
    )

    # Aggregate fuel-mix generation, active SCD2 outage losses, and population-weighted Alberta weather into central fact table
    con.execute(
        f"""
        CREATE OR REPLACE TABLE fact_hourly_grid_market AS
        WITH weather_agg AS (
            SELECT
                w.ts_utc,
                SUM(w.temp_c * s.load_weight) AS weighted_temp_c,
                MAX(CASE WHEN w.station_id = 'YYC' THEN w.temp_c END) AS calgary_temp_c,
                MAX(CASE WHEN w.station_id = 'YEG' THEN w.temp_c END) AS edmonton_temp_c,
                MAX(CASE WHEN w.station_id = 'YPC' THEN w.wind_speed_100m_kmh END) AS pincher_creek_wind_kmh,
                AVG(w.solar_wm2) AS avg_solar_wm2
            FROM silver_weather_hourly w
            INNER JOIN dim_weather_station s ON w.station_id = s.station_id
            GROUP BY w.ts_utc
        ),
        dispatch_agg AS (
            SELECT
                ts_utc,
                SUM(CASE WHEN fuel_type = 'WIND' THEN dispatched_mw ELSE 0.0 END) AS wind_mw,
                SUM(CASE WHEN fuel_type = 'SOLAR' THEN dispatched_mw ELSE 0.0 END) AS solar_mw,
                SUM(CASE WHEN fuel_type IN ('GAS_CC', 'GAS_STEAM') THEN dispatched_mw ELSE 0.0 END) AS gas_mw,
                SUM(CASE WHEN fuel_type = 'COGEN' THEN dispatched_mw ELSE 0.0 END) AS cogen_mw,
                SUM(CASE WHEN fuel_type = 'HYDRO' THEN dispatched_mw ELSE 0.0 END) AS hydro_mw,
                SUM(active_capacity_mw) AS tracked_active_capacity_mw,
                SUM(CASE WHEN fuel_type NOT IN ('WIND', 'SOLAR') THEN active_capacity_mw ELSE 0.0 END) AS tracked_dispatchable_capacity_mw,
                SUM(CASE WHEN is_derated_outage THEN 1 ELSE 0 END) AS derated_plant_count
            FROM fact_hourly_asset_dispatch
            GROUP BY ts_utc
        )
        SELECT
            CAST(strftime(m.ts_utc AT TIME ZONE 'UTC', '%Y%m%d%H') AS BIGINT) AS date_hour_key,
            m.ts_utc,
            m.pool_price_cad_mwh,
            m.rolling_30d_avg_price,
            m.alberta_internal_load_mw,
            m.ail_forecast_mw,
            ROUND(m.alberta_internal_load_mw - m.ail_forecast_mw, 2) AS load_forecast_error_mw,
            m.net_intertie_import_mw,
            ROUND(d.wind_mw, 2) AS wind_mw,
            ROUND(d.solar_mw, 2) AS solar_mw,
            ROUND(d.gas_mw, 2) AS gas_mw,
            ROUND(d.cogen_mw, 2) AS cogen_mw,
            ROUND(d.hydro_mw, 2) AS hydro_mw,
            ROUND(d.wind_mw + d.solar_mw, 2) AS renewable_mw,
            ROUND(100.0 * (d.wind_mw + d.solar_mw) / NULLIF(m.alberta_internal_load_mw, 0.0), 2) AS renewable_share_pct,
            d.tracked_active_capacity_mw,
            d.derated_plant_count,
            ROUND(
                (d.wind_mw + d.solar_mw + d.tracked_dispatchable_capacity_mw + 8380.0 + m.net_intertie_import_mw)
                - m.alberta_internal_load_mw,
                2
            ) AS estimated_supply_cushion_mw,
            ROUND(w.weighted_temp_c, 2) AS weighted_temp_c,
            ROUND(w.calgary_temp_c, 2) AS calgary_temp_c,
            ROUND(w.edmonton_temp_c, 2) AS edmonton_temp_c,
            ROUND(w.pincher_creek_wind_kmh, 2) AS pincher_creek_wind_kmh,
            ROUND(w.avg_solar_wm2, 2) AS avg_solar_wm2,
            ROUND(GREATEST(0.0, 14.0 - w.weighted_temp_c), 2) AS heating_degree_hours,
            ROUND(
                d.wind_mw - LAG(d.wind_mw, 3, d.wind_mw) OVER (ORDER BY m.ts_utc),
                2
            ) AS wind_ramp_3h_mw,
            (m.pool_price_cad_mwh >= {SPIKE_THRESHOLD_CAD_MWH}) AS is_price_spike
        FROM silver_market_hourly m
        INNER JOIN weather_agg w ON m.ts_utc = w.ts_utc
        INNER JOIN dispatch_agg d ON m.ts_utc = d.ts_utc
        ORDER BY m.ts_utc
        """
    )

    # Analyst BI Mart 1: Cold-snap + wind-drought + plant-outage price attribution
    con.execute(
        """
        CREATE OR REPLACE TABLE mart_cold_snap_attribution AS
        SELECT
            CASE
                WHEN weighted_temp_c <= -18.0 THEN '1_EXTREME_COLD (<= -18C)'
                WHEN weighted_temp_c <= -5.0 THEN '2_WINTER_COLD (-18C to -5C)'
                WHEN weighted_temp_c <= 15.0 THEN '3_MILD (-5C to 15C)'
                ELSE '4_WARM (> 15C)'
            END AS temp_band,
            CASE
                WHEN wind_mw < 180.0 THEN 'LOW_WIND (<180 MW)'
                WHEN wind_mw < 420.0 THEN 'MODERATE_WIND (180-420 MW)'
                ELSE 'HIGH_WIND (>=420 MW)'
            END AS wind_regime,
            (derated_plant_count > 0) AS has_thermal_outage,
            COUNT(*) AS hours_observed,
            ROUND(AVG(alberta_internal_load_mw), 1) AS avg_load_mw,
            ROUND(AVG(pool_price_cad_mwh), 2) AS avg_pool_price_cad,
            ROUND(QUANTILE_CONT(pool_price_cad_mwh, 0.95), 2) AS p95_pool_price_cad,
            SUM(CASE WHEN is_price_spike THEN 1 ELSE 0 END) AS spike_hours,
            ROUND(100.0 * SUM(CASE WHEN is_price_spike THEN 1 ELSE 0 END) / COUNT(*), 2) AS spike_probability_pct
        FROM fact_hourly_grid_market
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
        """
    )

    #Analyst BI Mart 2: Daily executive summary across generation mix and wholesale market cost
    con.execute(
        """
        CREATE OR REPLACE TABLE mart_fuel_mix_daily AS
        SELECT
            CAST(dh.ts_mountain_local AS DATE) AS market_date_local,
            dh.season_regime,
            COUNT(*) AS hours_in_day,
            ROUND(AVG(f.pool_price_cad_mwh), 2) AS avg_pool_price_cad,
            ROUND(MAX(f.pool_price_cad_mwh), 2) AS max_pool_price_cad,
            ROUND(AVG(f.alberta_internal_load_mw), 1) AS avg_load_mw,
            ROUND(AVG(f.renewable_share_pct), 2) AS avg_renewable_share_pct,
            ROUND(SUM(f.alberta_internal_load_mw * f.pool_price_cad_mwh) / 1e6, 3) AS wholesale_energy_cost_m_cad,
            SUM(CASE WHEN f.is_price_spike THEN 1 ELSE 0 END) AS spike_hours
        FROM fact_hourly_grid_market f
        INNER JOIN dim_date_hour dh ON f.date_hour_key = dh.date_hour_key
        GROUP BY 1, 2
        ORDER BY 1
        """
    )

    for tbl in (
        "dim_weather_station",
        "dim_date_hour",
        "dim_generator_asset_scd2",
        "fact_hourly_asset_dispatch",
        "fact_hourly_grid_market",
        "mart_cold_snap_attribution",
        "mart_fuel_mix_daily",
    ):
        out_pq = str(paths.gold_dir / f"{tbl}.parquet").replace("'", "''")
        con.execute(f"COPY {tbl} TO '{out_pq}' (FORMAT PARQUET, COMPRESSION SNAPPY)")

    fm_cnt = int(con.execute("SELECT COUNT(*) FROM fact_hourly_grid_market").fetchone()[0])
    fd_cnt = int(con.execute("SELECT COUNT(*) FROM fact_hourly_asset_dispatch").fetchone()[0])
    dh_cnt = int(con.execute("SELECT COUNT(*) FROM dim_date_hour").fetchone()[0])
    st_cnt = int(con.execute("SELECT COUNT(*) FROM dim_weather_station").fetchone()[0])
    sp_cnt=int(con.execute("SELECT COUNT(*) FROM fact_hourly_grid_market WHERE is_price_spike").fetchone()[0])

    return GoldBuildResult(
        fact_market_rows=fm_cnt,
        fact_dispatch_rows=fd_cnt,
        dim_date_hour_rows=dh_cnt,
        dim_station_rows=st_cnt,
        spike_hours_count=sp_cnt,
    )
