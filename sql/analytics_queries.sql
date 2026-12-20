--Analytical showcase queries over the Alberta Grid Gold Star Schema (DuckDB SQL).
--Run via: ./scripts/query.sh

--1. Top 10 highest wholesale energy cost days in 2025
SELECT
    market_date_local,
    season_regime,
    avg_pool_price_cad,
    max_pool_price_cad,
    avg_renewable_share_pct,
    wholesale_energy_cost_m_cad,
    spike_hours
FROM mart_fuel_mix_daily
ORDER BY wholesale_energy_cost_m_cad DESC
LIMIT 10;

--2. Peak vs. off-peak wholesale price spread by season regime
SELECT
    d.season_regime,
    d.is_aeso_peak_hour,
    COUNT(*) AS hours_observed,
    ROUND(AVG(f.pool_price_cad_mwh), 2) AS avg_pool_price_cad,
    ROUND(QUANTILE_CONT(f.pool_price_cad_mwh, 0.95), 2) AS p95_pool_price_cad,
    ROUND(100.0 * SUM(CASE WHEN f.is_price_spike THEN 1 ELSE 0 END) / COUNT(*), 2) AS spike_pct
FROM fact_hourly_grid_market f
INNER JOIN dim_date_hour d ON f.date_hour_key = d.date_hour_key
GROUP BY 1, 2
ORDER BY 1, 2 DESC;

--3. SCD Type 2 outage impact: compare average pool price and supply cushion during forced derates
SELECT
    g.asset_id,
    g.asset_name,
    g.status,
    g.max_capacity_mw,
    COUNT(*) AS active_hours,
    ROUND(AVG(f.pool_price_cad_mwh), 2) AS avg_pool_price_cad,
    ROUND(AVG(f.estimated_supply_cushion_mw), 1) AS avg_supply_cushion_mw
FROM fact_hourly_asset_dispatch a
INNER JOIN dim_generator_asset_scd2 g ON a.asset_sk = g.asset_sk
INNER JOIN fact_hourly_grid_market f ON a.date_hour_key = f.date_hour_key
WHERE g.asset_id IN ('SHE1', 'GEN3', 'CRR1')
GROUP BY 1, 2, 3, 4
ORDER BY g.asset_id, g.status;

--4. Steepest 3-hour wind ramp-downs and their average pool price impact
SELECT
    d.ts_mountain_local,
    f.wind_mw,
    f.wind_ramp_3h_mw,
    f.weighted_temp_c,
    f.pool_price_cad_mwh,
    f.is_price_spike
FROM fact_hourly_grid_market f
INNER JOIN dim_date_hour d ON f.date_hour_key = d.date_hour_key
WHERE f.wind_ramp_3h_mw <= -150.0
ORDER BY f.wind_ramp_3h_mw ASC
LIMIT 15;
