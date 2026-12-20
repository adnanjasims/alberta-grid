from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import duckdb

from grid_lakehouse.config import (
    AESO_MAX_POOL_PRICE_CAD,
    AESO_MIN_POOL_PRICE_CAD,
    ALBERTA_STATIONS,
    LakehousePaths,
    MAX_ALBERTA_LOAD_MW,
    MAX_TEMP_C,
    MAX_WIND_SPEED_KMH,
    MIN_ALBERTA_LOAD_MW,
    MIN_TEMP_C,
)


class SchemaContractError(RuntimeError):
    """Raised when an upstream Bronze table violates its required column contract."""


REQUIRED_BRONZE_COLUMNS: dict[str, tuple[str, ...]] = {
    "bronze_weather_raw": (
        "timestamp_utc",
        "station_id",
        "temp_c",
        "wind_speed_100m_kmh",
        "solar_wm2",
        "pressure_hpa",
    ),
    "bronze_market_raw": (
        "timestamp_utc",
        "alberta_internal_load_mw",
        "ail_forecast_mw",
        "pool_price_cad_mwh",
        "rolling_30d_avg_price",
        "net_intertie_import_mw",
    ),
    "bronze_asset_dispatch_raw": (
        "timestamp_utc",
        "asset_id",
        "dispatched_mw",
        "meter_quality",
    ),
    "bronze_generator_events_raw": (
        "asset_id",
        "asset_name",
        "fuel_type",
        "region",
        "max_capacity_mw",
        "status",
        "event_time_utc",
    ),
}


@dataclass(frozen=True)
class SilverBuildResult:
    weather_clean_rows: int
    market_clean_rows: int
    dispatch_clean_rows: int
    scd2_asset_versions: int
    duplicates_removed: int
    quarantined_rows: int
    null_rate_market_pct: float


def validate_bronze_contracts(con: duckdb.DuckDBPyConnection) -> None:
    """Fails fast before Silver promotion if upstream schema drift drops required columns."""
    for table_name, expected_cols in REQUIRED_BRONZE_COLUMNS.items():
        rows = con.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = ?",
            [table_name],
        ).fetchall()
        present = {r[0] for r in rows}
        if not present:
            raise SchemaContractError(f"Missing Bronze table: {table_name}")
        missing = [c for c in expected_cols if c not in present]
        if missing:
            raise SchemaContractError(
                f"Schema drift detected on {table_name}: missing required columns {missing}"
            )


def build_silver_layer(
    con: duckdb.DuckDBPyConnection,
    paths: LakehousePaths,
    max_null_burst_pct: float = 20.0,
) -> SilverBuildResult:
    """
    Promotes Bronze tables to typed, deduplicated Silver tables and builds the
    SCD Type 2 generator dimension while routing invalid records to quarantine.
    """
    validate_bronze_contracts(con)
    checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    valid_stations_sql = ", ".join(f"'{s.station_id}'" for s in ALBERTA_STATIONS)

    con.execute(
        """
        CREATE OR REPLACE TABLE silver_quarantine_rejects (
            source_table VARCHAR,
            rule_id VARCHAR,
            severity VARCHAR,
            batch_id VARCHAR,
            raw_key VARCHAR,
            raw_payload VARCHAR,
            rejected_at_utc VARCHAR
        )
        """
    )

    # 1. Build SCD Type 2 Generator Asset Dimension first so dispatch validation can check active rated capacity
    _build_scd2_generator_dimension(con)

    # 2. Check upstream null-burst circuit breaker on market load/price before promoting batch
    total_market_raw = int(con.execute("SELECT COUNT(*) FROM bronze_market_raw").fetchone()[0])
    null_market_raw = int(
        con.execute(
            """
            SELECT COUNT(*) FROM bronze_market_raw
            WHERE TRY_CAST(alberta_internal_load_mw AS DOUBLE) IS NULL
               OR TRY_CAST(pool_price_cad_mwh AS DOUBLE) IS NULL
            """
        ).fetchone()[0]
    )
    null_pct = (100.0 * null_market_raw / total_market_raw) if total_market_raw > 0 else 0.0
    # Trip the circuit breaker before overwriting Silver tables or Parquet snapshots
    if null_pct > max_null_burst_pct:
        raise SchemaContractError(
            f"Upstream null-burst SLA breached on bronze_market_raw: {null_pct:.1f}% > {max_null_burst_pct:.1f}%"
        )

    #Quarantine malformed, out-of-range, or unparseable weather rows
    con.execute(
        f"""
        INSERT INTO silver_quarantine_rejects
        SELECT
            'bronze_weather_raw' AS source_table,
            CASE
                WHEN TRY_CAST(timestamp_utc AS TIMESTAMPTZ) IS NULL THEN 'WEATHER_INVALID_TIMESTAMP'
                WHEN station_id NOT IN ({valid_stations_sql}) THEN 'WEATHER_UNKNOWN_STATION'
                WHEN TRY_CAST(temp_c AS DOUBLE) IS NULL
                  OR TRY_CAST(wind_speed_100m_kmh AS DOUBLE) IS NULL
                  OR TRY_CAST(solar_wm2 AS DOUBLE) IS NULL THEN 'WEATHER_NULL_METRIC'
                ELSE 'WEATHER_OUT_OF_PHYSICAL_BOUNDS'
            END AS rule_id,
            'ERROR' AS severity,
            _batch_id AS batch_id,
            COALESCE(timestamp_utc, 'NULL') || '|' || COALESCE(station_id, 'NULL') AS raw_key,
            to_json(struct_pack(
                timestamp_utc := timestamp_utc,
                station_id := station_id,
                temp_c := temp_c,
                wind_speed_100m_kmh := wind_speed_100m_kmh
            ))::VARCHAR AS raw_payload,
            ? AS rejected_at_utc
        FROM bronze_weather_raw
        WHERE TRY_CAST(timestamp_utc AS TIMESTAMPTZ) IS NULL
           OR station_id NOT IN ({valid_stations_sql})
           OR TRY_CAST(temp_c AS DOUBLE) IS NULL
           OR TRY_CAST(temp_c AS DOUBLE) < {MIN_TEMP_C}
           OR TRY_CAST(temp_c AS DOUBLE) > {MAX_TEMP_C}
           OR TRY_CAST(wind_speed_100m_kmh AS DOUBLE) IS NULL
           OR TRY_CAST(wind_speed_100m_kmh AS DOUBLE) < 0.0
           OR TRY_CAST(wind_speed_100m_kmh AS DOUBLE) > {MAX_WIND_SPEED_KMH}
           OR TRY_CAST(solar_wm2 AS DOUBLE) IS NULL
           OR TRY_CAST(solar_wm2 AS DOUBLE) < 0.0
        """,
        [checked_at],
    )

    con.execute(
        f"""
        CREATE OR REPLACE TABLE silver_weather_hourly AS
        WITH valid_rows AS (
            SELECT
                CAST(timestamp_utc AS TIMESTAMPTZ) AS ts_utc,
                station_id,
                CAST(temp_c AS DOUBLE) AS temp_c,
                CAST(wind_speed_100m_kmh AS DOUBLE) AS wind_speed_100m_kmh,
                CAST(solar_wm2 AS DOUBLE) AS solar_wm2,
                COALESCE(TRY_CAST(pressure_hpa AS DOUBLE), 1013.25) AS pressure_hpa,
                _batch_id,
                _ingested_at_utc,
                ROW_NUMBER() OVER (
                    PARTITION BY CAST(timestamp_utc AS TIMESTAMPTZ), station_id
                    ORDER BY _ingested_at_utc DESC
                ) AS rn
            FROM bronze_weather_raw
            WHERE TRY_CAST(timestamp_utc AS TIMESTAMPTZ) IS NOT NULL
              AND station_id IN ({valid_stations_sql})
              AND TRY_CAST(temp_c AS DOUBLE) BETWEEN {MIN_TEMP_C} AND {MAX_TEMP_C}
              AND TRY_CAST(wind_speed_100m_kmh AS DOUBLE) BETWEEN 0.0 AND {MAX_WIND_SPEED_KMH}
              AND TRY_CAST(solar_wm2 AS DOUBLE) >= 0.0
        )
        SELECT
            ts_utc,
            station_id,
            temp_c,
            wind_speed_100m_kmh,
            solar_wm2,
            pressure_hpa,
            _batch_id
        FROM valid_rows
        WHERE rn = 1
        ORDER BY ts_utc, station_id
        """
    )

    # 3. Quarantine market rows violating AESO statutory pool-price bounds ($0.00 to $999.99/MWh) or load bounds
    con.execute(
        f"""
        INSERT INTO silver_quarantine_rejects
        SELECT
            'bronze_market_raw' AS source_table,
            CASE
                WHEN TRY_CAST(timestamp_utc AS TIMESTAMPTZ) IS NULL THEN 'MARKET_INVALID_TIMESTAMP'
                WHEN TRY_CAST(pool_price_cad_mwh AS DOUBLE) IS NULL
                  OR TRY_CAST(alberta_internal_load_mw AS DOUBLE) IS NULL THEN 'MARKET_NULL_CRITICAL_FIELD'
                WHEN TRY_CAST(pool_price_cad_mwh AS DOUBLE) < {AESO_MIN_POOL_PRICE_CAD}
                  OR TRY_CAST(pool_price_cad_mwh AS DOUBLE) > {AESO_MAX_POOL_PRICE_CAD} THEN 'MARKET_AESO_PRICE_CAP_VIOLATION'
                ELSE 'MARKET_LOAD_OUT_OF_BOUNDS'
            END AS rule_id,
            'ERROR' AS severity,
            _batch_id AS batch_id,
            COALESCE(timestamp_utc, 'NULL') AS raw_key,
            to_json(struct_pack(
                timestamp_utc := timestamp_utc,
                load_mw := alberta_internal_load_mw,
                pool_price := pool_price_cad_mwh
            ))::VARCHAR AS raw_payload,
            ? AS rejected_at_utc
        FROM bronze_market_raw
        WHERE TRY_CAST(timestamp_utc AS TIMESTAMPTZ) IS NULL
           OR TRY_CAST(pool_price_cad_mwh AS DOUBLE) IS NULL
           OR TRY_CAST(pool_price_cad_mwh AS DOUBLE) < {AESO_MIN_POOL_PRICE_CAD}
           OR TRY_CAST(pool_price_cad_mwh AS DOUBLE) > {AESO_MAX_POOL_PRICE_CAD}
           OR TRY_CAST(alberta_internal_load_mw AS DOUBLE) IS NULL
           OR TRY_CAST(alberta_internal_load_mw AS DOUBLE) < {MIN_ALBERTA_LOAD_MW}
           OR TRY_CAST(alberta_internal_load_mw AS DOUBLE) > {MAX_ALBERTA_LOAD_MW}
        """,
        [checked_at],
    )

    con.execute(
        f"""
        CREATE OR REPLACE TABLE silver_market_hourly AS
        WITH valid_market AS (
            SELECT
                CAST(timestamp_utc AS TIMESTAMPTZ) AS ts_utc,
                CAST(alberta_internal_load_mw AS DOUBLE) AS alberta_internal_load_mw,
                COALESCE(TRY_CAST(ail_forecast_mw AS DOUBLE), CAST(alberta_internal_load_mw AS DOUBLE)) AS ail_forecast_mw,
                CAST(pool_price_cad_mwh AS DOUBLE) AS pool_price_cad_mwh,
                COALESCE(TRY_CAST(rolling_30d_avg_price AS DOUBLE), CAST(pool_price_cad_mwh AS DOUBLE)) AS rolling_30d_avg_price,
                COALESCE(TRY_CAST(net_intertie_import_mw AS DOUBLE), 0.0) AS net_intertie_import_mw,
                _batch_id,
                ROW_NUMBER() OVER (
                    PARTITION BY CAST(timestamp_utc AS TIMESTAMPTZ)
                    ORDER BY _ingested_at_utc DESC
                ) AS rn
            FROM bronze_market_raw
            WHERE TRY_CAST(timestamp_utc AS TIMESTAMPTZ) IS NOT NULL
              AND TRY_CAST(pool_price_cad_mwh AS DOUBLE) BETWEEN {AESO_MIN_POOL_PRICE_CAD} AND {AESO_MAX_POOL_PRICE_CAD}
              AND TRY_CAST(alberta_internal_load_mw AS DOUBLE) BETWEEN {MIN_ALBERTA_LOAD_MW} AND {MAX_ALBERTA_LOAD_MW}
        )
        SELECT
            ts_utc,
            alberta_internal_load_mw,
            ail_forecast_mw,
            pool_price_cad_mwh,
            rolling_30d_avg_price,
            net_intertie_import_mw,
            _batch_id
        FROM valid_market
        WHERE rn = 1
        ORDER BY ts_utc
        """
    )

    # 4. Validate asset dispatch against active SCD Type 2 generator records (foreign key + physical capacity ceiling)
    con.execute(
        """
        INSERT INTO silver_quarantine_rejects
        SELECT
            'bronze_asset_dispatch_raw' AS source_table,
            CASE
                WHEN d.ts_parsed IS NULL THEN 'DISPATCH_INVALID_TIMESTAMP'
                WHEN d.mw_parsed IS NULL OR d.mw_parsed < 0.0 THEN 'DISPATCH_NEGATIVE_OR_NULL_MW'
                WHEN g.asset_sk IS NULL THEN 'DISPATCH_UNKNOWN_ASSET_FK'
                ELSE 'DISPATCH_EXCEEDS_SCD2_CAPACITY'
            END AS rule_id,
            'ERROR' AS severity,
            d._batch_id AS batch_id,
            COALESCE(d.timestamp_utc, 'NULL') || '|' || COALESCE(d.asset_id, 'NULL') AS raw_key,
            to_json(struct_pack(
                timestamp_utc := d.timestamp_utc,
                asset_id := d.asset_id,
                dispatched_mw := d.dispatched_mw
            ))::VARCHAR AS raw_payload,
            ? AS rejected_at_utc
        FROM (
            SELECT
                *,
                TRY_CAST(timestamp_utc AS TIMESTAMPTZ) AS ts_parsed,
                TRY_CAST(dispatched_mw AS DOUBLE) AS mw_parsed
            FROM bronze_asset_dispatch_raw
        ) d
        LEFT JOIN dim_generator_asset_scd2 g
          ON d.asset_id = g.asset_id
         AND d.ts_parsed >= g.effective_from_utc
         AND d.ts_parsed < g.effective_to_utc
        WHERE d.ts_parsed IS NULL
           OR d.mw_parsed IS NULL
           OR d.mw_parsed < 0.0
           OR g.asset_sk IS NULL
           OR d.mw_parsed > (g.max_capacity_mw * 1.08)
        """,
        [checked_at],
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE silver_asset_dispatch_hourly AS
        WITH joined AS (
            SELECT
                d.ts_parsed AS ts_utc,
                d.asset_id,
                g.asset_sk,
                g.fuel_type,
                d.mw_parsed AS dispatched_mw,
                g.max_capacity_mw AS active_capacity_mw,
                g.status AS active_asset_status,
                d._batch_id,
                ROW_NUMBER() OVER (
                    PARTITION BY d.ts_parsed, d.asset_id
                    ORDER BY d._ingested_at_utc DESC
                ) AS rn
            FROM (
                SELECT
                    *,
                    TRY_CAST(timestamp_utc AS TIMESTAMPTZ) AS ts_parsed,
                    TRY_CAST(dispatched_mw AS DOUBLE) AS mw_parsed
                FROM bronze_asset_dispatch_raw
            ) d
            INNER JOIN dim_generator_asset_scd2 g
              ON d.asset_id = g.asset_id
             AND d.ts_parsed >= g.effective_from_utc
             AND d.ts_parsed < g.effective_to_utc
            WHERE d.ts_parsed IS NOT NULL
              AND d.mw_parsed >= 0.0
              AND d.mw_parsed <= (g.max_capacity_mw * 1.08)
        )
        SELECT
            ts_utc,
            asset_id,
            asset_sk,
            fuel_type,
            dispatched_mw,
            active_capacity_mw,
            active_asset_status,
            _batch_id
        FROM joined
        WHERE rn = 1
        ORDER BY ts_utc, asset_id
        """
    )

    #Export Silver tables and quarantine rejects to Snappy Parquet
    for tbl in (
        "dim_generator_asset_scd2",
        "silver_weather_hourly",
        "silver_market_hourly",
        "silver_asset_dispatch_hourly",
        "silver_quarantine_rejects",
    ):
        out_pq = str(paths.silver_dir / f"{tbl}.parquet").replace("'", "''")
        con.execute(f"COPY {tbl} TO '{out_pq}' (FORMAT PARQUET, COMPRESSION SNAPPY)")

    w_clean = int(con.execute("SELECT COUNT(*) FROM silver_weather_hourly").fetchone()[0])
    m_clean = int(con.execute("SELECT COUNT(*) FROM silver_market_hourly").fetchone()[0])
    d_clean = int(con.execute("SELECT COUNT(*) FROM silver_asset_dispatch_hourly").fetchone()[0])
    scd2_cnt = int(con.execute("SELECT COUNT(*) FROM dim_generator_asset_scd2").fetchone()[0])
    q_cnt=int(con.execute("SELECT COUNT(*) FROM silver_quarantine_rejects").fetchone()[0])

    raw_total = int(
        con.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM bronze_weather_raw)
              + (SELECT COUNT(*) FROM bronze_market_raw)
              + (SELECT COUNT(*) FROM bronze_asset_dispatch_raw)
            """
        ).fetchone()[0]
    )
    dups_removed = max(0, raw_total - (w_clean + m_clean + d_clean) - q_cnt)

    return SilverBuildResult(
        weather_clean_rows=w_clean,
        market_clean_rows=m_clean,
        dispatch_clean_rows=d_clean,
        scd2_asset_versions=scd2_cnt,
        duplicates_removed=dups_removed,
        quarantined_rows=q_cnt,
        null_rate_market_pct=round(null_pct, 3),
    )


def _build_scd2_generator_dimension(con: duckdb.DuckDBPyConnection) -> None:
    """
    Constructs a Slowly Changing Dimension Type 2 table from generator state-change
    events using LEAD() windowing over event_time_utc.

    Intervals are half-open [effective_from_utc, effective_to_utc) so point-in-time
    joins never double-match boundary timestamps.
    """
    con.execute(
        """
        CREATE OR REPLACE TABLE dim_generator_asset_scd2 AS
        WITH dedup_events AS (
            SELECT
                asset_id,
                asset_name,
                fuel_type,
                region,
                max_capacity_mw,
                status,
                CAST(event_time_utc AS TIMESTAMPTZ) AS effective_from_utc,
                ROW_NUMBER() OVER (
                    PARTITION BY asset_id, CAST(event_time_utc AS TIMESTAMPTZ)
                    ORDER BY _ingested_at_utc DESC
                ) AS rn
            FROM bronze_generator_events_raw
            WHERE TRY_CAST(event_time_utc AS TIMESTAMPTZ) IS NOT NULL
              AND max_capacity_mw > 0
        ),
        windowed AS (
            SELECT
                ROW_NUMBER() OVER (ORDER BY asset_id, effective_from_utc) AS asset_sk,
                asset_id,
                asset_name,
                fuel_type,
                region,
                max_capacity_mw,
                status,
                effective_from_utc,
                LEAD(effective_from_utc) OVER (
                    PARTITION BY asset_id
                    ORDER BY effective_from_utc
                ) AS next_effective_utc
            FROM dedup_events
            WHERE rn = 1
        )
        SELECT
            CAST(asset_sk AS INTEGER) AS asset_sk,
            asset_id,
            asset_name,
            fuel_type,
            region,
            max_capacity_mw,
            status,
            effective_from_utc,
            COALESCE(next_effective_utc, TIMESTAMPTZ '2099-12-31 00:00:00+00') AS effective_to_utc,
            (next_effective_utc IS NULL) AS is_current
        FROM windowed
        ORDER BY asset_sk
        """
    )
