from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from grid_lakehouse.config import LakehousePaths
from grid_lakehouse.ingestion import generate_raw_feeds, ingest_raw_to_bronze, synthesize_alberta_weather_fallback
from grid_lakehouse.quality import SchemaContractError, build_silver_layer
from grid_lakehouse.transform import build_gold_star_schema


def _seed_small_workspace(tmp_path: Path) -> LakehousePaths:
    paths = LakehousePaths(tmp_path)
    paths.ensure_dirs()
    # 1,400 hours spans Jan + Feb so Shepard and Genesee SCD2 outages fall inside the window
    w_df = synthesize_alberta_weather_fallback(hours=1400, seed=202)
    w_df.to_json(paths.raw_dir / "weather_observations.jsonl", orient="records", lines=True)
    generate_raw_feeds(paths, fetch_live_weather=False, seed=202)
    return paths


def test_scd2_intervals_are_contiguous_and_non_overlapping(tmp_path: Path) -> None:
    paths = _seed_small_workspace(tmp_path)
    with duckdb.connect(str(paths.duckdb_path)) as con:
        ingest_raw_to_bronze(con, paths)
        build_silver_layer(con, paths)

        overlaps = con.execute(
            """
            SELECT COUNT(*)
            FROM dim_generator_asset_scd2 a
            INNER JOIN dim_generator_asset_scd2 b
              ON a.asset_id = b.asset_id
             AND a.asset_sk < b.asset_sk
             AND a.effective_from_utc < b.effective_to_utc
             AND b.effective_from_utc < a.effective_to_utc
            """
        ).fetchone()[0]
        assert overlaps == 0

        # Verify Shepard Energy Centre transitions 860 MW -> 440 MW (DERATED_OUTAGE) -> 860 MW
        she_caps = con.execute(
            """
            SELECT max_capacity_mw, status, is_current
            FROM dim_generator_asset_scd2
            WHERE asset_id = 'SHE1'
            ORDER BY effective_from_utc
            """
        ).fetchall()
        assert len(she_caps) == 3
        assert she_caps[0] == (860.0, "ACTIVE", False)
        assert she_caps[1] == (440.0, "DERATED_OUTAGE", False)
        assert she_caps[2] == (860.0, "ACTIVE", True)


def test_point_in_time_scd2_join_applies_derated_capacity(tmp_path: Path) -> None:
    paths = _seed_small_workspace(tmp_path)
    with duckdb.connect(str(paths.duckdb_path)) as con:
        ingest_raw_to_bronze(con, paths)
        build_silver_layer(con, paths)
        build_gold_star_schema(con, paths)

        cap_before = con.execute(
            """
            SELECT active_capacity_mw, is_derated_outage
            FROM fact_hourly_asset_dispatch
            WHERE asset_id = 'SHE1' AND ts_utc = TIMESTAMPTZ '2025-01-16 12:00:00+00'
            """
        ).fetchone()
        cap_during = con.execute(
            """
            SELECT active_capacity_mw, is_derated_outage
            FROM fact_hourly_asset_dispatch
            WHERE asset_id = 'SHE1' AND ts_utc = TIMESTAMPTZ '2025-01-18 12:00:00+00'
            """
        ).fetchone()
        assert cap_before == (860.0, False)
        assert cap_during == (440.0, True)


def test_quarantines_illegal_aeso_pool_prices_and_orphan_assets(tmp_path: Path) -> None:
    paths = _seed_small_workspace(tmp_path)
    with duckdb.connect(str(paths.duckdb_path)) as con:
        ingest_raw_to_bronze(con, paths)
        #inject negative price, >$999.99 price, and an unknown power plant ID
        con.execute(
            """
            INSERT INTO bronze_market_raw VALUES
            ('2025-05-01T00:00:00Z', '9500.0', '9450.0', '-12.50', '55.0', '100.0', 'b1', 'inj', '0', '2025-05-01T00:01:00Z'),
            ('2025-05-01T01:00:00Z', '9600.0', '9550.0', '1250.00', '55.0', '100.0', 'b1', 'inj', '0', '2025-05-01T01:01:00Z')
            """
        )
        con.execute(
            """
            INSERT INTO bronze_asset_dispatch_raw VALUES
            ('2025-01-10T00:00:00Z', 'ROGUE_UNIT_7', '200.0', 'RAW', 'b1', 'inj', '0', '2025-01-10T00:01:00Z')
            """
        )
        res = build_silver_layer(con, paths)
        assert res.quarantined_rows == 3

        rules = dict(
            con.execute(
                "SELECT rule_id, COUNT(*) FROM silver_quarantine_rejects GROUP BY 1"
            ).fetchall()
        )
        assert rules["MARKET_AESO_PRICE_CAP_VIOLATION"] == 2
        assert rules["DISPATCH_UNKNOWN_ASSET_FK"] == 1


def test_schema_drift_raises_contract_error(tmp_path: Path) -> None:
    paths = _seed_small_workspace(tmp_path)
    with duckdb.connect(str(paths.duckdb_path)) as con:
        ingest_raw_to_bronze(con, paths)
        con.execute("ALTER TABLE bronze_market_raw RENAME COLUMN pool_price_cad_mwh TO broken_col")
        with pytest.raises(SchemaContractError, match="Schema drift detected"):
            build_silver_layer(con, paths)


def test_null_burst_circuit_breaker_trips(tmp_path: Path) -> None:
    paths = _seed_small_workspace(tmp_path)
    with duckdb.connect(str(paths.duckdb_path)) as con:
        ingest_raw_to_bronze(con, paths)
        con.execute("UPDATE bronze_market_raw SET pool_price_cad_mwh = 'NULL' WHERE rowid % 2 = 0")
        with pytest.raises(SchemaContractError, match="null-burst SLA breached"):
            build_silver_layer(con, paths, max_null_burst_pct=20.0)
