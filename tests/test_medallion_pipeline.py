from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from grid_lakehouse.config import LakehousePaths
from grid_lakehouse.ingestion import generate_raw_feeds, ingest_raw_to_bronze, synthesize_alberta_weather_fallback
from grid_lakehouse.quality import build_silver_layer
from grid_lakehouse.transform import build_gold_star_schema


@pytest.fixture()
def built_lakehouse(tmp_path: Path) -> LakehousePaths:
    paths = LakehousePaths(tmp_path)
    paths.ensure_dirs()
    #Pre-seed 30 days (720 hours) of deterministic weather for fast unit test execution
    weather_df = synthesize_alberta_weather_fallback(hours=720, seed=101)
    weather_file = paths.raw_dir / "weather_observations.jsonl"
    weather_df.to_json(weather_file, orient="records", lines=True)

    generate_raw_feeds(paths, fetch_live_weather=False, seed=101)
    with duckdb.connect(str(paths.duckdb_path)) as con:
        ingest_raw_to_bronze(con, paths, batch_id="test_batch")
        build_silver_layer(con, paths)
        build_gold_star_schema(con, paths)
    return paths


def test_bronze_parquet_and_lineage_columns(built_lakehouse: LakehousePaths) -> None:
    for name in (
        "bronze_weather_raw",
        "bronze_market_raw",
        "bronze_asset_dispatch_raw",
        "bronze_generator_events_raw",
    ):
        assert (built_lakehouse.bronze_dir / f"{name}.parquet").is_file()

    with duckdb.connect(str(built_lakehouse.duckdb_path), read_only=True) as con:
        batch_id, sha = con.execute(
            "SELECT _batch_id, _source_sha256 FROM bronze_market_raw LIMIT 1"
        ).fetchone()
        assert batch_id == "test_batch"
        assert len(sha) == 64


def test_silver_deduplicates_raw_poll_retries(built_lakehouse: LakehousePaths) -> None:
    with duckdb.connect(str(built_lakehouse.duckdb_path), read_only=True) as con:
        raw_cnt = con.execute("SELECT COUNT(*) FROM bronze_market_raw").fetchone()[0]
        clean_cnt = con.execute("SELECT COUNT(*) FROM silver_market_hourly").fetchone()[0]
        assert raw_cnt > clean_cnt
        assert clean_cnt == 720


def test_gold_star_schema_primary_key_uniqueness(built_lakehouse: LakehousePaths) -> None:
    with duckdb.connect(str(built_lakehouse.duckdb_path), read_only=True) as con:
        total, distinct_ts = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT ts_utc) FROM fact_hourly_grid_market"
        ).fetchone()
        assert total == 720
        assert total == distinct_ts

        disp_total, disp_distinct = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT ts_utc::VARCHAR || '|' || asset_id) FROM fact_hourly_asset_dispatch"
        ).fetchone()
        assert disp_total == 720 * 9
        assert disp_total == disp_distinct


def test_gold_referential_integrity_across_dimensions(built_lakehouse: LakehousePaths) -> None:
    with duckdb.connect(str(built_lakehouse.duckdb_path), read_only=True) as con:
        orphan_dates = con.execute(
            """
            SELECT COUNT(*)
            FROM fact_hourly_grid_market f
            LEFT JOIN dim_date_hour d ON f.date_hour_key = d.date_hour_key
            WHERE d.date_hour_key IS NULL
            """
        ).fetchone()[0]
        assert orphan_dates == 0

        orphan_scd2 = con.execute(
            """
            SELECT COUNT(*)
            FROM fact_hourly_asset_dispatch f
            LEFT JOIN dim_generator_asset_scd2 g ON f.asset_sk = g.asset_sk
            WHERE g.asset_sk IS NULL
            """
        ).fetchone()[0]
        assert orphan_scd2 == 0


def test_gold_bi_marts_populated_and_consistent(built_lakehouse: LakehousePaths) -> None:
    with duckdb.connect(str(built_lakehouse.duckdb_path), read_only=True) as con:
        attr_hours = con.execute("SELECT SUM(hours_observed) FROM mart_cold_snap_attribution").fetchone()[0]
        assert attr_hours == 720

        daily_rows=con.execute("SELECT COUNT(*) FROM mart_fuel_mix_daily").fetchone()[0]
        assert daily_rows >= 29


def test_weather_physical_bounds_quarantine(tmp_path: Path) -> None:
    paths = LakehousePaths(tmp_path)
    paths.ensure_dirs()
    w_df = synthesize_alberta_weather_fallback(hours=48, seed=12)
    w_df.to_json(paths.raw_dir / "weather_observations.jsonl", orient="records", lines=True)
    generate_raw_feeds(paths, fetch_live_weather=False, seed=12)

    with duckdb.connect(str(paths.duckdb_path)) as con:
        ingest_raw_to_bronze(con, paths)
        #inject unphysical -95C temp, 260 km/h wind, and unknown station ID
        con.execute(
            """
            INSERT INTO bronze_weather_raw VALUES
            ('2025-02-01T00:00:00Z', 'YYC', '-95.0', '20.0', '0.0', '1012.0', 'b1', 'inj', '0', '2025-02-01T00:01:00Z'),
            ('2025-02-01T01:00:00Z', 'YPC', '-5.0', '260.0', '0.0', '1012.0', 'b1', 'inj', '0', '2025-02-01T01:01:00Z'),
            ('2025-02-01T02:00:00Z', 'UNKNOWN_STN', '-5.0', '20.0', '0.0', '1012.0', 'b1', 'inj', '0', '2025-02-01T02:01:00Z')
            """
        )
        res = build_silver_layer(con, paths)
        assert res.quarantined_rows == 3


def test_api_returns_503_when_lakehouse_missing(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from grid_lakehouse.api import create_app

    empty_paths = LakehousePaths(tmp_path / "unbuilt")
    empty_paths.ensure_dirs()
    client = TestClient(create_app(empty_paths))
    resp = client.get("/api/kpis")
    assert resp.status_code == 503


def test_gold_parquet_exports_exist(built_lakehouse: LakehousePaths) -> None:
    for tbl in (
        "dim_weather_station",
        "dim_date_hour",
        "dim_generator_asset_scd2",
        "fact_hourly_asset_dispatch",
        "fact_hourly_grid_market",
        "mart_cold_snap_attribution",
        "mart_fuel_mix_daily",
    ):
        assert (built_lakehouse.gold_dir / f"{tbl}.parquet").is_file()


def test_supply_cushion_drops_during_high_load(built_lakehouse: LakehousePaths) -> None:
    with duckdb.connect(str(built_lakehouse.duckdb_path), read_only=True) as con:
        corr = con.execute(
            "SELECT CORR(alberta_internal_load_mw, estimated_supply_cushion_mw) FROM fact_hourly_grid_market"
        ).fetchone()[0]
        assert corr < -0.3


def test_console_summary_formatter(tmp_path: Path) -> None:
    from grid_lakehouse.cli import format_console_summary, run_full_pipeline

    paths = LakehousePaths(tmp_path)
    paths.ensure_dirs()
    w_df = synthesize_alberta_weather_fallback(hours=400, seed=55)
    w_df.to_json(paths.raw_dir / "weather_observations.jsonl", orient="records", lines=True)
    report = run_full_pipeline(paths, fetch_live_weather=False, run_chaos=False)
    text = format_console_summary(report)
    assert "Alberta Grid Medallion Lakehouse" in text
    assert "ROC-AUC" in text
