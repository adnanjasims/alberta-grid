from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np

from grid_lakehouse.chaos import run_data_chaos_suite
from grid_lakehouse.config import LakehousePaths
from grid_lakehouse.ingestion import generate_raw_feeds, ingest_raw_to_bronze, synthesize_alberta_weather_fallback
from grid_lakehouse.observability import calculate_psi, evaluate_distribution_drift
from grid_lakehouse.quality import build_silver_layer
from grid_lakehouse.transform import build_gold_star_schema


def test_stationary_distribution_does_not_flag_drift() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(loc=9800.0, scale=420.0, size=2000)
    recent = rng.normal(loc=9815.0, scale=425.0, size=400)

    metric = evaluate_distribution_drift(base, recent, "load_mw")
    assert not metric.drift_flagged
    assert metric.psi_score < 0.15


def test_shifted_distribution_flags_ks_and_psi_drift() -> None:
    rng = np.random.default_rng(8)
    base = rng.normal(loc=9800.0, scale=420.0, size=2000)
    shifted = rng.normal(loc=11500.0, scale=500.0, size=400)

    psi = calculate_psi(base, shifted)
    metric = evaluate_distribution_drift(base, shifted, "load_mw")
    assert psi > 0.5
    assert metric.drift_flagged


def test_all_eight_chaos_scenarios_detected_with_zero_gold_leakage(tmp_path: Path) -> None:
    paths = LakehousePaths(tmp_path)
    paths.ensure_dirs()
    #1,600 hours gives >1,500 rows for scenario 8 drift check plus Jan/Feb SCD2 outage windows
    w_df = synthesize_alberta_weather_fallback(hours=1600, seed=303)
    w_df.to_json(paths.raw_dir / "weather_observations.jsonl", orient="records", lines=True)
    generate_raw_feeds(paths, fetch_live_weather=False, seed=303)

    with duckdb.connect(str(paths.duckdb_path)) as con:
        ingest_raw_to_bronze(con, paths)
        build_silver_layer(con, paths)
        build_gold_star_schema(con, paths)

    results = run_data_chaos_suite(paths)
    assert len(results) == 8
    for r in results:
        assert r.detected, f"Chaos scenario failed detection: {r.scenario_id}"
        assert r.gold_corrupted_rows == 0, f"Corrupted rows leaked to Gold in {r.scenario_id}"
