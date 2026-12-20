from __future__ import annotations

from pathlib import Path

import duckdb
from fastapi.testclient import TestClient

from grid_lakehouse.api import create_app
from grid_lakehouse.cli import run_full_pipeline
from grid_lakehouse.config import LakehousePaths
from grid_lakehouse.ingestion import synthesize_alberta_weather_fallback


def _build_temp_lakehouse(tmp_path: Path) -> LakehousePaths:
    paths = LakehousePaths(tmp_path)
    paths.ensure_dirs()
    w_df = synthesize_alberta_weather_fallback(hours=400, seed=707)
    w_df.to_json(paths.raw_dir / "weather_observations.jsonl", orient="records", lines=True)
    run_full_pipeline(paths, fetch_live_weather=False, run_chaos=False)
    return paths


def test_health_endpoint_reports_ok_and_degraded(tmp_path: Path) -> None:
    empty_paths = LakehousePaths(tmp_path / "empty")
    empty_paths.ensure_dirs()
    empty_client = TestClient(create_app(empty_paths))
    degraded = empty_client.get("/api/health")
    assert degraded.status_code == 200
    assert degraded.json()["status"] == "degraded"
    assert degraded.json()["database_ready"] is False

    built_paths = _build_temp_lakehouse(tmp_path / "built")
    built_client = TestClient(create_app(built_paths))
    ok = built_client.get("/api/health")
    assert ok.status_code == 200
    body = ok.json()
    assert body["status"] == "ok"
    assert body["database_ready"] is True
    assert body["gold_market_rows"] == 400
    assert body["scd2_asset_versions"] == 14


def test_daily_fuel_mix_filtering_and_validation(tmp_path: Path) -> None:
    paths = _build_temp_lakehouse(tmp_path)
    client = TestClient(create_app(paths))

    all_resp = client.get("/api/daily-fuel-mix")
    assert all_resp.status_code == 200
    all_rows = all_resp.json()
    assert len(all_rows) >= 16

    winter_resp = client.get("/api/daily-fuel-mix?season=winter_heating")
    assert winter_resp.status_code == 200
    assert all(r["season_regime"] == "WINTER_HEATING" for r in winter_resp.json())

    bad_resp = client.get("/api/daily-fuel-mix?season=MONSOON")
    assert bad_resp.status_code == 400


def test_showcase_sql_queries_execute_cleanly(tmp_path: Path) -> None:
    paths = _build_temp_lakehouse(tmp_path)
    sql_file = Path(__file__).resolve().parents[1] / "sql" / "analytics_queries.sql"
    raw_sql = sql_file.read_text(encoding="utf-8")
    statements = [
        s.strip()
        for s in raw_sql.split(";")
        if s.strip() and not all(l.strip().startswith("--") or not l.strip() for l in s.splitlines())
    ]
    assert len(statements) == 4

    with duckdb.connect(str(paths.duckdb_path), read_only=True) as con:
        for stmt in statements:
            res = con.execute(stmt).fetchall()
            assert isinstance(res, list)
