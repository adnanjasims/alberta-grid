from __future__ import annotations

from pathlib import Path

import duckdb
from fastapi.testclient import TestClient

from grid_lakehouse.api import create_app
from grid_lakehouse.cli import run_full_pipeline
from grid_lakehouse.config import LakehousePaths
from grid_lakehouse.ingestion import synthesize_alberta_weather_fallback
from grid_lakehouse.modeling import FEATURE_COLUMNS, build_feature_frame


def test_feature_frame_is_strictly_causal_and_models_beat_naive(tmp_path: Path) -> None:
    paths = LakehousePaths(tmp_path)
    paths.ensure_dirs()
    w_df = synthesize_alberta_weather_fallback(hours=1800, seed=404)
    w_df.to_json(paths.raw_dir / "weather_observations.jsonl", orient="records", lines=True)

    report = run_full_pipeline(paths, fetch_live_weather=False, run_chaos=False)
    metrics = report["model_metrics"]

    assert metrics["spike_roc_auc"] >= 0.80
    assert metrics["point_mae_cad"] < metrics["seasonal_naive_mae_cad"]
    assert metrics["mae_improvement_pct"] > 5.0
    assert (paths.models_dir / "price_spike_bundle.pkl").is_file()

    with duckdb.connect(str(paths.duckdb_path), read_only=True) as con:
        feat_df = build_feature_frame(con)
        # Ensure realized target columns are excluded from predictor list
        assert "pool_price_cad_mwh" not in FEATURE_COLUMNS
        assert "is_price_spike" not in FEATURE_COLUMNS
        assert "alberta_internal_load_mw" not in FEATURE_COLUMNS
        # Verify lag_1h_price equals previous row's actual pool_price_cad_mwh
        assert feat_df["lag_1h_price"].iloc[1] == feat_df["pool_price_cad_mwh"].iloc[0]

        bad_quantile_order=con.execute(
            "SELECT COUNT(*) FROM gold_holdout_predictions WHERE predicted_price_p90_cad < predicted_price_p50_cad"
        ).fetchone()[0]
        assert bad_quantile_order == 0


def test_fastapi_endpoints_serve_gold_analytics(tmp_path: Path) -> None:
    paths = LakehousePaths(tmp_path)
    paths.ensure_dirs()
    w_df = synthesize_alberta_weather_fallback(hours=1600, seed=505)
    w_df.to_json(paths.raw_dir / "weather_observations.jsonl", orient="records", lines=True)
    run_full_pipeline(paths, fetch_live_weather=False, run_chaos=True)

    client = TestClient(create_app(paths))

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Alberta Power Grid Medallion Lakehouse" in r_home.text

    r_kpis = client.get("/api/kpis")
    assert r_kpis.status_code == 200
    body = r_kpis.json()
    assert body["market_summary"]["total_hours"] == 1600
    assert body["scd2_asset_versions"] == 14

    r_attr = client.get("/api/cold-snap-attribution")
    assert r_attr.status_code == 200
    assert len(r_attr.json()) >= 3

    r_scd = client.get("/api/scd2-history")
    assert r_scd.status_code == 200
    assert len(r_scd.json()) == 14

    r_qual = client.get("/api/quality-summary")
    assert r_qual.status_code == 200
    assert len(r_qual.json()["chaos_verification"]) == 8

    r_preds = client.get("/api/spike-predictions?limit=48")
    assert r_preds.status_code == 200
    assert len(r_preds.json()) == 48
