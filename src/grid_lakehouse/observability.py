from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
from scipy import stats


@dataclass(frozen=True)
class DriftMetric:
    feature_name: str
    ks_statistic: float
    ks_p_value: float
    psi_score: float
    mean_baseline: float
    mean_recent: float
    drift_flagged: bool


def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index (PSI) measuring distributional shift between a
    reference window and an incoming batch. PSI >= 0.25 indicates major drift.
    """
    quantiles = np.linspace(0.0, 100.0, bins + 1)
    breakpoints = np.unique(np.percentile(expected, quantiles))
    if len(breakpoints) < 3:
        return 0.0
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)

    #Laplace-style floor prevents log(0) when an extreme bin is empty
    exp_pct = np.clip(exp_counts / max(1, len(expected)), 1e-4, None)
    act_pct = np.clip(act_counts / max(1, len(actual)), 1e-4, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_distribution_drift(
    baseline: np.ndarray,
    incoming: np.ndarray,
    feature_name: str,
    psi_threshold: float = 0.25,
    ks_alpha: float = 0.001,
) -> DriftMetric:
    """Runs two-sample Kolmogorov-Smirnov test and PSI on a continuous metric."""
    base_clean = np.asarray(baseline, dtype=float)
    inc_clean = np.asarray(incoming, dtype=float)
    base_clean = base_clean[~np.isnan(base_clean)]
    inc_clean = inc_clean[~np.isnan(inc_clean)]

    ks_res = stats.ks_2samp(base_clean, inc_clean)
    psi = calculate_psi(base_clean, inc_clean)
    flagged = bool((psi >= psi_threshold) and (ks_res.pvalue < ks_alpha))

    return DriftMetric(
        feature_name=feature_name,
        ks_statistic=round(float(ks_res.statistic), 4),
        ks_p_value=float(ks_res.pvalue),
        psi_score=round(psi, 4),
        mean_baseline=round(float(np.mean(base_clean)), 3),
        mean_recent=round(float(np.mean(inc_clean)), 3),
        drift_flagged=flagged,
    )


def monitor_gold_table_health(con: duckdb.DuckDBPyConnection) -> list[DriftMetric]:
    """Compares early reference history against the most recent 14-day window in Gold."""
    df = con.execute(
        """
        SELECT
            alberta_internal_load_mw,
            pool_price_cad_mwh,
            renewable_mw,
            weighted_temp_c
        FROM fact_hourly_grid_market
        ORDER BY ts_utc
        """
    ).df()
    if len(df) < 400:
        return []

    split_idx = len(df) - 336
    results: list[DriftMetric] = []
    for col in ("alberta_internal_load_mw", "pool_price_cad_mwh", "renewable_mw"):
        results.append(
            evaluate_distribution_drift(
                df[col].iloc[:split_idx].to_numpy(),
                df[col].iloc[split_idx:].to_numpy(),
                feature_name=col,
                psi_threshold=0.35,
            )
        )
    return results
