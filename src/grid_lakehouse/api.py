from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from grid_lakehouse.config import LakehousePaths, default_paths


def create_app(paths: LakehousePaths | None = None) -> FastAPI:
    lake_paths = paths or default_paths()
    static_dir = Path(__file__).resolve().parent / "static"

    app = FastAPI(
        title="Alberta Grid Lakehouse API",
        version="1.0.0",
        description="Gold Star Schema analytics, SCD2 lineage, data-quality quarantine, and LightGBM price-spike API",
    )

    def _query_dicts(sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        if not lake_paths.duckdb_path.exists():
            raise HTTPException(status_code=503, detail="Lakehouse database not built yet; run cli build first")
        try:
            with duckdb.connect(str(lake_paths.duckdb_path), read_only=True) as con:
                cur = con.execute(sql, params or [])
                cols = [d[0] for d in cur.description]
                out: list[dict[str, Any]] = []
                for row in cur.fetchall():
                    rec: dict[str, Any] = {}
                    for col_name, val in zip(cols, row):
                        if hasattr(val, "isoformat"):
                            rec[col_name] = val.isoformat()
                        elif isinstance(val, float) and not math.isfinite(val):
                            rec[col_name] = None
                        else:
                            rec[col_name] = val
                    out.append(rec)
                return out
        except duckdb.CatalogException as exc:
            raise HTTPException(status_code=503, detail=f"Gold table unavailable: {exc}") from exc

    @app.get("/")
    def serve_dashboard() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/api/kpis")
    def get_executive_kpis() -> dict[str, Any]:
        summary = _query_dicts(
            """
            SELECT
                COUNT(*) AS total_hours,
                ROUND(AVG(pool_price_cad_mwh), 2) AS avg_pool_price_cad,
                ROUND(MAX(pool_price_cad_mwh), 2) AS max_pool_price_cad,
                SUM(CASE WHEN is_price_spike THEN 1 ELSE 0 END) AS total_spike_hours,
                ROUND(AVG(alberta_internal_load_mw), 1) AS avg_load_mw,
                ROUND(MAX(alberta_internal_load_mw), 1) AS peak_load_mw,
                ROUND(AVG(renewable_share_pct), 2) AS avg_renewable_share_pct,
                MIN(weighted_temp_c) AS min_weighted_temp_c
            FROM fact_hourly_grid_market
            """
        )[0]
        q_count = _query_dicts("SELECT COUNT(*) AS quarantined FROM silver_quarantine_rejects")[0]["quarantined"]
        scd2_count = _query_dicts("SELECT COUNT(*) AS versions FROM dim_generator_asset_scd2")[0]["versions"]

        model_file = lake_paths.reports_dir / "model_metrics.json"
        model_meta = json.loads(model_file.read_text(encoding="utf-8")) if model_file.exists() else {}
        return {
            "market_summary": summary,
            "quarantined_rows": q_count,
            "scd2_asset_versions": scd2_count,
            "model_metrics": model_meta,
        }

    @app.get("/api/cold-snap-attribution")
    def get_cold_snap_attribution() -> list[dict[str, Any]]:
        return _query_dicts("SELECT * FROM mart_cold_snap_attribution")

    @app.get("/api/scd2-history")
    def get_scd2_generator_history() -> list[dict[str, Any]]:
        return _query_dicts(
            """
            SELECT
                asset_sk,
                asset_id,
                asset_name,
                fuel_type,
                region,
                max_capacity_mw,
                status,
                effective_from_utc,
                effective_to_utc,
                is_current
            FROM dim_generator_asset_scd2
            ORDER BY asset_id, effective_from_utc
            """
        )

    @app.get("/api/quality-summary")
    def get_quality_summary() -> dict[str, Any]:
        rules = _query_dicts(
            """
            SELECT source_table, rule_id, COUNT(*) AS rejected_count
            FROM silver_quarantine_rejects
            GROUP BY 1, 2
            ORDER BY rejected_count DESC
            """
        )
        report_path = lake_paths.reports_dir / "pipeline_report.json"
        chaos = []
        if report_path.exists():
            chaos = json.loads(report_path.read_text(encoding="utf-8")).get("chaos_results", [])
        return {"quarantine_by_rule": rules, "chaos_verification": chaos}

    @app.get("/api/spike-predictions")
    def get_spike_predictions(limit: int = Query(default=168, ge=24, le=1000)) -> list[dict[str, Any]]:
        #Return the highest-volatility holdout slice or recent window for visual inspection
        return _query_dicts(
            """
            SELECT *
            FROM gold_holdout_predictions
            ORDER BY ts_utc DESC
            LIMIT ?
            """,
            [limit],
        )[::-1]

    return app
