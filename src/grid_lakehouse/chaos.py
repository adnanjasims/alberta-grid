from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from grid_lakehouse.config import LakehousePaths
from grid_lakehouse.ingestion import ingest_raw_to_bronze
from grid_lakehouse.observability import evaluate_distribution_drift
from grid_lakehouse.quality import SchemaContractError, build_silver_layer
from grid_lakehouse.transform import build_gold_star_schema


@dataclass(frozen=True)
class ChaosScenarioResult:
    scenario_id: str
    description: str
    detected: bool
    mechanism: str
    quarantined_rows: int
    gold_corrupted_rows: int


def run_data_chaos_suite(source_paths: LakehousePaths) -> list[ChaosScenarioResult]:
    """
    Executes 8 isolated fault-injection scenarios against real pipeline code to
    verify that upstream data disasters are 100% caught or quarantined and never
    silently corrupt Gold analytical tables.
    """
    work_root = source_paths.root_dir / "artifacts" / "chaos_tmp"
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    results: list[ChaosScenarioResult] = []
    try:
        results.append(_scenario_schema_drift(source_paths, work_root / "s1"))
        results.append(_scenario_price_cap_violation(source_paths, work_root / "s2"))
        results.append(_scenario_null_burst(source_paths, work_root / "s3"))
        results.append(_scenario_duplicate_storm(source_paths, work_root / "s4"))
        results.append(_scenario_scd2_capacity_breach(source_paths, work_root / "s5"))
        results.append(_scenario_unknown_asset_fk(source_paths, work_root / "s6"))
        results.append(_scenario_corrupt_timestamps(source_paths, work_root / "s7"))
        results.append(_scenario_unit_scale_drift(source_paths))
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    return results


def _clone_raw_workspace(source_paths: LakehousePaths, target_root: Path) -> LakehousePaths:
    p = LakehousePaths(target_root)
    p.ensure_dirs()
    for f in source_paths.raw_dir.iterdir():
        if f.is_file():
            shutil.copy2(f, p.raw_dir / f.name)
    return p


def _scenario_schema_drift(source_paths: LakehousePaths, target_root: Path) -> ChaosScenarioResult:
    p = _clone_raw_workspace(source_paths, target_root)
    market_csv = p.raw_dir / "aeso_market_raw.csv"
    #Upstream vendor renames pool_price_cad_mwh -> price_usd_mwh without warning
    text = market_csv.read_text(encoding="utf-8").replace("pool_price_cad_mwh", "price_usd_mwh", 1)
    market_csv.write_text(text, encoding="utf-8")

    with duckdb.connect(str(p.duckdb_path)) as con:
        con.execute(
            f"CREATE TABLE bronze_market_raw AS SELECT * FROM read_csv('{market_csv}', header=true, all_varchar=true)"
        )
        con.execute(
            f"CREATE TABLE bronze_weather_raw AS SELECT * FROM read_json_auto('{p.raw_dir / 'weather_observations.jsonl'}', format='newline_delimited')"
        )
        con.execute(
            f"CREATE TABLE bronze_asset_dispatch_raw AS SELECT * FROM read_json_auto('{p.raw_dir / 'asset_dispatch_stream.ndjson'}', format='newline_delimited')"
        )
        con.execute(
            f"CREATE TABLE bronze_generator_events_raw AS SELECT * FROM read_json_auto('{p.raw_dir / 'generator_registry_events.json'}')"
        )
        caught = False
        try:
            build_silver_layer(con, p)
        except SchemaContractError:
            caught = True

    return ChaosScenarioResult(
        scenario_id="1_SCHEMA_DRIFT",
        description="Upstream renames required column pool_price_cad_mwh",
        detected=caught,
        mechanism="SchemaContractError circuit breaker",
        quarantined_rows=0,
        gold_corrupted_rows=0,
    )


def _scenario_price_cap_violation(source_paths: LakehousePaths, target_root: Path) -> ChaosScenarioResult:
    p = _clone_raw_workspace(source_paths, target_root)
    with duckdb.connect(str(p.duckdb_path)) as con:
        ingest_raw_to_bronze(con, p, batch_id="chaos_price")
        # Inject 6 illegal prices (-45.00 CAD and 2450.00 CAD exceeding AESO $0-$999.99 statutory bounds)
        con.execute(
            """
            INSERT INTO bronze_market_raw VALUES
            ('2025-07-15T01:00:00Z', '9800.0', '9750.0', '-45.00', '60.0', '200.0', 'chaos', 'inject', '0', '2025-07-15T01:05:00Z'),
            ('2025-07-15T02:00:00Z', '9850.0', '9800.0', '1850.00', '60.0', '200.0', 'chaos', 'inject', '0', '2025-07-15T02:05:00Z'),
            ('2025-07-15T03:00:00Z', '9900.0', '9880.0', '-0.01', '60.0', '200.0', 'chaos', 'inject', '0', '2025-07-15T03:05:00Z')
            """
        )
        build_silver_layer(con, p)
        build_gold_star_schema(con, p)

        q = int(
            con.execute(
                "SELECT COUNT(*) FROM silver_quarantine_rejects WHERE rule_id = 'MARKET_AESO_PRICE_CAP_VIOLATION'"
            ).fetchone()[0]
        )
        leaked = int(
            con.execute(
                "SELECT COUNT(*) FROM fact_hourly_grid_market WHERE pool_price_cad_mwh < 0 OR pool_price_cad_mwh > 999.99"
            ).fetchone()[0]
        )

    return ChaosScenarioResult(
        scenario_id="2_AESO_PRICE_CAP_BREACH",
        description="Negative (-$45) and >$999.99/MWh illegal pool prices injected",
        detected=(q == 3 and leaked == 0),
        mechanism="Silver quarantine MARKET_AESO_PRICE_CAP_VIOLATION",
        quarantined_rows=q,
        gold_corrupted_rows=leaked,
    )


def _scenario_null_burst(source_paths: LakehousePaths, target_root: Path) -> ChaosScenarioResult:
    p = _clone_raw_workspace(source_paths, target_root)
    with duckdb.connect(str(p.duckdb_path)) as con:
        ingest_raw_to_bronze(con, p, batch_id="chaos_nulls")
        # Wipe 35% of load readings to "N/A" simulating an upstream telemetry outage
        con.execute(
            """
            UPDATE bronze_market_raw
            SET alberta_internal_load_mw = 'N/A'
            WHERE hash(timestamp_utc) % 100 < 35
            """
        )
        caught = False
        try:
            build_silver_layer(con, p, max_null_burst_pct=20.0)
        except SchemaContractError:
            caught = True

    return ChaosScenarioResult(
        scenario_id="3_NULL_BURST_35PCT",
        description="35% of load readings arrive as 'N/A' string bursts",
        detected=caught,
        mechanism="Null-burst SLA circuit breaker (>20%)",
        quarantined_rows=0,
        gold_corrupted_rows=0,
    )


def _scenario_duplicate_storm(source_paths: LakehousePaths, target_root: Path) -> ChaosScenarioResult:
    p = _clone_raw_workspace(source_paths, target_root)
    with duckdb.connect(str(p.duckdb_path)) as con:
        ingest_raw_to_bronze(con, p, batch_id="chaos_dups")
        con.execute("INSERT INTO bronze_market_raw SELECT * FROM bronze_market_raw LIMIT 400")
        res = build_silver_layer(con, p)
        build_gold_star_schema(con, p)

        dup_gold = int(
            con.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT ts_utc, COUNT(*) AS c FROM fact_hourly_grid_market GROUP BY ts_utc HAVING COUNT(*) > 1
                )
                """
            ).fetchone()[0]
        )

    return ChaosScenarioResult(
        scenario_id="4_DUPLICATE_KEY_STORM",
        description="400 replayed duplicate market timestamps injected",
        detected=(res.duplicates_removed >= 400 and dup_gold == 0),
        mechanism="Idempotent ROW_NUMBER() window deduplication",
        quarantined_rows=0,
        gold_corrupted_rows=dup_gold,
    )


def _scenario_scd2_capacity_breach(source_paths: LakehousePaths, target_root: Path) -> ChaosScenarioResult:
    p = _clone_raw_workspace(source_paths, target_root)
    with duckdb.connect(str(p.duckdb_path)) as con:
        ingest_raw_to_bronze(con, p, batch_id="chaos_scd2")
        # During Shepard's Jan 17-21 DERATED_OUTAGE (active SCD2 cap = 440 MW), inject an impossible 810 MW reading
        con.execute(
            """
            INSERT INTO bronze_asset_dispatch_raw VALUES
            ('2025-01-18T14:00:00Z', 'SHE1', '810.00', 'CORRUPT', 'chaos_scd2', 'inject', '0', '2025-01-18T14:05:00Z')
            """
        )
        build_silver_layer(con, p)
        build_gold_star_schema(con, p)

        q = int(
            con.execute(
                "SELECT COUNT(*) FROM silver_quarantine_rejects WHERE rule_id = 'DISPATCH_EXCEEDS_SCD2_CAPACITY'"
            ).fetchone()[0]
        )
        leaked = int(
            con.execute(
                """
                SELECT COUNT(*) FROM fact_hourly_asset_dispatch
                WHERE asset_id = 'SHE1' AND ts_utc = TIMESTAMPTZ '2025-01-18 14:00:00+00' AND dispatched_mw > 500
                """
            ).fetchone()[0]
        )

    return ChaosScenarioResult(
        scenario_id="5_SCD2_OUTAGE_CAPACITY_BREACH",
        description="Generator reports 810 MW while SCD2 derated capacity is 440 MW",
        detected=(q == 1 and leaked == 0),
        mechanism="Point-in-time SCD2 capacity ceiling check",
        quarantined_rows=q,
        gold_corrupted_rows=leaked,
    )


def _scenario_unknown_asset_fk(source_paths: LakehousePaths, target_root: Path) -> ChaosScenarioResult:
    p = _clone_raw_workspace(source_paths, target_root)
    with duckdb.connect(str(p.duckdb_path)) as con:
        ingest_raw_to_bronze(con, p, batch_id="chaos_fk")
        con.execute(
            """
            INSERT INTO bronze_asset_dispatch_raw VALUES
            ('2025-03-01T00:00:00Z', 'GHOST_PLANT_99', '125.0', 'RAW', 'chaos_fk', 'inject', '0', '2025-03-01T00:05:00Z'),
            ('2025-03-01T01:00:00Z', 'GHOST_PLANT_99', '130.0', 'RAW', 'chaos_fk', 'inject', '0', '2025-03-01T01:05:00Z')
            """
        )
        build_silver_layer(con, p)
        build_gold_star_schema(con, p)

        q = int(
            con.execute(
                "SELECT COUNT(*) FROM silver_quarantine_rejects WHERE rule_id = 'DISPATCH_UNKNOWN_ASSET_FK'"
            ).fetchone()[0]
        )
        leaked = int(
            con.execute(
                "SELECT COUNT(*) FROM fact_hourly_asset_dispatch WHERE asset_id = 'GHOST_PLANT_99'"
            ).fetchone()[0]
        )

    return ChaosScenarioResult(
        scenario_id="6_ORPHAN_FOREIGN_KEY",
        description="Unregistered generator ID GHOST_PLANT_99 appears in stream",
        detected=(q == 2 and leaked == 0),
        mechanism="SCD2 dimension referential integrity quarantine",
        quarantined_rows=q,
        gold_corrupted_rows=leaked,
    )


def _scenario_corrupt_timestamps(source_paths: LakehousePaths, target_root: Path) -> ChaosScenarioResult:
    p = _clone_raw_workspace(source_paths, target_root)
    with duckdb.connect(str(p.duckdb_path)) as con:
        ingest_raw_to_bronze(con, p, batch_id="chaos_ts")
        con.execute(
            """
            INSERT INTO bronze_weather_raw VALUES
            ('NOT-A-DATE', 'YYC', '-5.0', '20.0', '100.0', '1012.0', 'chaos_ts', 'inject', '0', '2025-03-01T00:00:00Z'),
            ('2025-99-99T99:00:00Z', 'YEG', '-8.0', '15.0', '80.0', '1011.0', 'chaos_ts', 'inject', '0', '2025-03-01T00:00:00Z')
            """
        )
        build_silver_layer(con, p)
        q=int(
            con.execute(
                "SELECT COUNT(*) FROM silver_quarantine_rejects WHERE rule_id = 'WEATHER_INVALID_TIMESTAMP'"
            ).fetchone()[0]
        )

    return ChaosScenarioResult(
        scenario_id="7_MALFORMED_TIMESTAMPS",
        description="Unparseable ISO-8601 timestamps injected into weather JSONL",
        detected=(q == 2),
        mechanism="TRY_CAST timestamp quarantine guard",
        quarantined_rows=q,
        gold_corrupted_rows=0,
    )


def _scenario_unit_scale_drift(source_paths: LakehousePaths) -> ChaosScenarioResult:
    with duckdb.connect(str(source_paths.duckdb_path), read_only=True) as con:
        baseline = con.execute(
            "SELECT alberta_internal_load_mw FROM fact_hourly_grid_market ORDER BY ts_utc LIMIT 1500"
        ).fetchnumpy()["alberta_internal_load_mw"]

    # Simulate an upstream unit regression shifting load readings by +22% (e.g. gross vs net meter mixup)
    rng = np.random.default_rng(99)
    drifted = baseline[:336] * 1.22 + rng.normal(0.0, 25.0, size=336)
    metric = evaluate_distribution_drift(baseline, drifted, "alberta_internal_load_mw")

    return ChaosScenarioResult(
        scenario_id="8_SILENT_DISTRIBUTION_DRIFT",
        description="Silent +22% load unit-scaling shift inside legal min/max bounds",
        detected=metric.drift_flagged,
        mechanism=f"KS-test (D={metric.ks_statistic:.2f}) + PSI ({metric.psi_score:.2f})",
        quarantined_rows=0,
        gold_corrupted_rows=0,
    )
