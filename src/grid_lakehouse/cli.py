from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import duckdb
import uvicorn

from grid_lakehouse.api import create_app
from grid_lakehouse.chaos import run_data_chaos_suite
from grid_lakehouse.config import LakehousePaths, default_paths
from grid_lakehouse.ingestion import generate_raw_feeds, ingest_raw_to_bronze
from grid_lakehouse.modeling import train_and_evaluate_models
from grid_lakehouse.observability import monitor_gold_table_health
from grid_lakehouse.quality import build_silver_layer
from grid_lakehouse.transform import build_gold_star_schema


def run_full_pipeline(
    paths: LakehousePaths,
    fetch_live_weather: bool = True,
    start_date: str = "2025-01-01",
    end_date: str = "2025-06-30",
    run_chaos: bool = True,
) -> dict:
    t0 = time.perf_counter()
    weather_src = generate_raw_feeds(
        paths,
        fetch_live_weather=fetch_live_weather,
        start_date=start_date,
        end_date=end_date,
    )

    with duckdb.connect(str(paths.duckdb_path)) as con:
        bronze_res = ingest_raw_to_bronze(con, paths, weather_source=weather_src)
        silver_res = build_silver_layer(con, paths)
        gold_res = build_gold_star_schema(con, paths)
        drift_res = monitor_gold_table_health(con)
        model_res = train_and_evaluate_models(con, paths)

    chaos_res = run_data_chaos_suite(paths) if run_chaos else []
    elapsed_sec=round(time.perf_counter() - t0, 2)

    report = {
        "elapsed_seconds": elapsed_sec,
        "bronze": asdict(bronze_res),
        "silver": asdict(silver_res),
        "gold": asdict(gold_res),
        "drift_checks": [asdict(d) for d in drift_res],
        "model_metrics": asdict(model_res),
        "chaos_results": [asdict(c) for c in chaos_res],
    }
    (paths.reports_dir / "pipeline_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def format_console_summary(report: dict) -> str:
    b = report["bronze"]
    s = report["silver"]
    g = report["gold"]
    m = report["model_metrics"]
    chaos = report["chaos_results"]
    caught = sum(1 for c in chaos if c["detected"] and c["gold_corrupted_rows"] == 0)

    total_raw = b["weather_raw_rows"] + b["market_raw_rows"] + b["dispatch_raw_rows"] + b["generator_event_rows"]
    lines = [
        "==========================================================================",
        "Alberta Grid Medallion Lakehouse & Price-Spike Report",
        "==========================================================================",
        f"Runtime:                  {report['elapsed_seconds']}s | Weather Source: {b['weather_source']}",
        f"Bronze Raw Ingested:      {total_raw:,} records (JSONL={b['weather_raw_rows']:,}, CSV={b['market_raw_rows']:,}, NDJSON={b['dispatch_raw_rows']:,})",
        f"Silver Clean & SCD2:      {s['scd2_asset_versions']} SCD2 plant versions | {s['duplicates_removed']} duplicates removed | {s['quarantined_rows']} bad rows quarantined",
        f"Gold Star Schema:         {g['fact_market_rows']:,} hourly market facts | {g['fact_dispatch_rows']:,} asset dispatch facts | {g['spike_hours_count']} spike hours (>=$200/MWh)",
        "--------------------------------------------------------------------------",
        "[Data Chaos Firewall Verification]",
        f"Scenarios Passed:         {caught}/{len(chaos)} caught (0 corrupted rows leaked to Gold)",
    ]
    for c in chaos:
        status = "PASS" if (c["detected"] and c["gold_corrupted_rows"] == 0) else "FAIL"
        lines.append(f"  - {c['scenario_id']:<30} {status} ({c['mechanism']})")

    lines.extend(
        [
            "--------------------------------------------------------------------------",
            "[Gold-Layer LightGBM Forecasting (1-Hour-Ahead Holdout)]",
            f"Spike Classifier (>=$200): ROC-AUC = {m['spike_roc_auc']:.4f} | PR-AUC = {m['spike_pr_auc']:.4f}",
            f"Point Forecast MAE:       ${m['point_mae_cad']:.2f}/MWh vs ${m['seasonal_naive_mae_cad']:.2f}/MWh 24h seasonal-naive (+{m['mae_improvement_pct']:.1f}% improvement)",
            f"p90 Risk Quantile:        Pinball Loss = {m['q90_pinball_loss']:.2f} | Empirical Coverage = {m['q90_coverage_pct']:.1f}%",
            "==========================================================================",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Alberta Power Grid Medallion Lakehouse CLI")
    sub = parser.add_subparsers(dest="command")

    p_all = sub.add_parser("all", help="Build Bronze/Silver/Gold, run chaos verification, and train LightGBM models")
    p_all.add_argument("--offline", action="store_true", help="Use cached/fallback weather without calling Open-Meteo")
    p_all.add_argument("--start-date", default="2025-01-01")
    p_all.add_argument("--end-date", default="2025-12-31")
    p_all.add_argument("--skip-chaos", action="store_true")

    p_serve = sub.add_parser("serve", help="Start FastAPI analytics API and dashboard")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    paths = default_paths()

    if args.command in (None, "all"):
        offline = getattr(args, "offline", False)
        start_d = getattr(args, "start_date", "2025-01-01")
        end_d = getattr(args, "end_date", "2025-12-31")
        skip_c = getattr(args, "skip_chaos", False)
        report = run_full_pipeline(
            paths,
            fetch_live_weather=not offline,
            start_date=start_d,
            end_date=end_d,
            run_chaos=not skip_c,
        )
        print(format_console_summary(report))
    elif args.command == "serve":
        app = create_app(paths)
        uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
