"""Task 4 — Transparent 0-100 Engine Health Score.

Combines four bounded [0, 100] components with documented weights summing to 1.0:
- 45% RUL Remaining        (normalized against healthy reference RUL = 150 cycles)
- 30% Sensor Stability     (exponential decay on combined max/top-3 |robust z|)
- 15% Anomaly Score        (penalties for global IF, severe/warning sensors, persistence)
- 10% Cycle Exposure       (remaining share of subset p95 training lifecycle)

Bands:
- Healthy  : 80–100
- Monitor  : 60–79
- Warning  : 35–59
- Critical :  0–34
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.anomaly import AnomalyAssessment
from src.sensor_monitor import SensorAnomalyIndicators

HEALTH_WEIGHTS: Dict[str, float] = {
    "rul": 0.45,
    "sensor_stability": 0.30,
    "anomaly": 0.15,
    "cycle_exposure": 0.10,
}

HEALTH_COLORS: Dict[str, str] = {
    "Healthy": "#159654",
    "Monitor": "#2563eb",
    "Warning": "#d97706",
    "Critical": "#dc2626",
}

HEALTH_BG_COLORS: Dict[str, str] = {
    "Healthy": "#e8f9ee",
    "Monitor": "#eaf3ff",
    "Warning": "#fff4e0",
    "Critical": "#fdecec",
}

DEFAULT_REF_HEALTHY_RUL = 150.0
DEFAULT_REF_P95_LIFECYCLE = 250.0


@dataclass(frozen=True)
class HealthComponent:
    name: str
    key: str
    raw_score: float          # [0, 100]
    weight: float             # Sums to 1.0 across all 4 components
    weighted_points: float    # raw_score * weight
    detail: str


@dataclass(frozen=True)
class HealthAssessment:
    score: float
    category: str             # "Healthy" | "Monitor" | "Warning" | "Critical"
    color: str
    bg_color: str
    components: List[HealthComponent]
    weakest_component: str
    explanation: str


def classify_health_band(score: float) -> str:
    s = float(np.clip(score, 0.0, 100.0))
    if s >= 80.0:
        return "Healthy"
    if s >= 60.0:
        return "Monitor"
    if s >= 35.0:
        return "Warning"
    return "Critical"


def _compute_stability_score(abs_z_values: np.ndarray) -> tuple[float, float]:
    if abs_z_values.size == 0:
        return 100.0, 0.0
    sorted_desc = np.sort(abs_z_values)[::-1]
    max_z = float(sorted_desc[0])
    top3_mean = float(np.mean(sorted_desc[: min(3, sorted_desc.size)]))
    eff_z = 0.6 * max_z + 0.4 * top3_mean
    score = 100.0 * float(np.exp(-0.35 * max(0.0, eff_z - 1.0)))
    return float(np.clip(score, 0.0, 100.0)), eff_z


def _compute_anomaly_score(
    global_flag: bool,
    n_severe: int,
    n_warn: int,
    persist_count: int,
    persist_window: int,
) -> float:
    penalty = 0.0
    if global_flag:
        penalty += 35.0
    penalty += min(60.0, 30.0 * max(0, int(n_severe)))
    penalty += min(36.0, 12.0 * max(0, int(n_warn)))
    if persist_window > 0:
        penalty += 30.0 * (max(0, int(persist_count)) / float(persist_window))
    return float(np.clip(100.0 - penalty, 0.0, 100.0))


def compute_health_score(
    predicted_rul: float,
    cycle: int,
    sensor_indicators: Optional[SensorAnomalyIndicators] = None,
    anomaly: Optional[AnomalyAssessment] = None,
    ref_healthy_rul: float = DEFAULT_REF_HEALTHY_RUL,
    ref_p95_lifecycle: float = DEFAULT_REF_P95_LIFECYCLE,
) -> HealthAssessment:
    """Calculate a transparent, bounded [0, 100] composite engine health score."""
    # 1. RUL component (45%)
    rul = max(0.0, float(predicted_rul))
    rul_raw = float(np.clip(rul / max(ref_healthy_rul, 1.0) * 100.0, 0.0, 100.0))

    # 2. Sensor stability (30%) & 3. Anomaly score (15%)
    if anomaly is not None:
        abs_z_arr = np.asarray([d.abs_z for d in anomaly.all_deviations], dtype=float)
        g_flag = anomaly.global_multivariate_flag
        n_sev = len(anomaly.severe_sensors)
        n_warn = len(anomaly.warning_sensors)
        p_cnt = anomaly.persistence_count
        p_win = anomaly.persistence_window
    elif sensor_indicators is not None:
        abs_z_arr = np.asarray([d.abs_z for d in sensor_indicators.all_deviations], dtype=float)
        g_flag = False
        n_sev = len(sensor_indicators.severe_sensors)
        n_warn = len(sensor_indicators.warning_sensors)
        p_cnt = sensor_indicators.persistence_count
        p_win = sensor_indicators.persistence_window
    else:
        abs_z_arr = np.asarray([], dtype=float)
        g_flag, n_sev, n_warn, p_cnt, p_win = False, 0, 0, 0, 5

    stab_raw, eff_z = _compute_stability_score(abs_z_arr)
    anom_raw = _compute_anomaly_score(g_flag, n_sev, n_warn, p_cnt, p_win)

    # 4. Cycle exposure (10%)
    cyc_raw = float(np.clip((1.0 - max(0, int(cycle)) / max(ref_p95_lifecycle, 1.0)) * 100.0, 0.0, 100.0))

    components = [
        HealthComponent(
            name="RUL Remaining",
            key="rul",
            raw_score=round(rul_raw, 1),
            weight=HEALTH_WEIGHTS["rul"],
            weighted_points=round(rul_raw * HEALTH_WEIGHTS["rul"], 2),
            detail=f"Predicted RUL {rul:.1f} cyc vs {ref_healthy_rul:.0f} cyc healthy cap.",
        ),
        HealthComponent(
            name="Sensor Stability",
            key="sensor_stability",
            raw_score=round(stab_raw, 1),
            weight=HEALTH_WEIGHTS["sensor_stability"],
            weighted_points=round(stab_raw * HEALTH_WEIGHTS["sensor_stability"], 2),
            detail=f"Effective deviation {eff_z:.2f}σ (60% max |z| + 40% top-3 mean |z|).",
        ),
        HealthComponent(
            name="Anomaly Status",
            key="anomaly",
            raw_score=round(anom_raw, 1),
            weight=HEALTH_WEIGHTS["anomaly"],
            weighted_points=round(anom_raw * HEALTH_WEIGHTS["anomaly"], 2),
            detail=f"Global IF: {'FLAG' if g_flag else 'OK'} · {n_sev} severe · {n_warn} warn · {p_cnt}/{p_win} persist.",
        ),
        HealthComponent(
            name="Cycle Exposure",
            key="cycle_exposure",
            raw_score=round(cyc_raw, 1),
            weight=HEALTH_WEIGHTS["cycle_exposure"],
            weighted_points=round(cyc_raw * HEALTH_WEIGHTS["cycle_exposure"], 2),
            detail=f"Cycle {int(cycle)} vs subset p95 lifecycle ({ref_p95_lifecycle:.0f} cyc).",
        ),
    ]

    total = float(np.clip(sum(c.raw_score * c.weight for c in components), 0.0, 100.0))
    total_r = round(total, 1)
    category = classify_health_band(total_r)
    weakest = min(components, key=lambda c: c.raw_score)

    explanation = (
        f"Health Score {total_r:.1f}/100 ({category}). "
        f"Weakest sub-score: {weakest.name} ({weakest.raw_score:.1f}/100) — {weakest.detail}"
    )

    return HealthAssessment(
        score=total_r,
        category=category,
        color=HEALTH_COLORS[category],
        bg_color=HEALTH_BG_COLORS[category],
        components=components,
        weakest_component=weakest.name,
        explanation=explanation,
    )


def compute_health_trajectory(
    traj_df: pd.DataFrame,
    abs_z_matrix: np.ndarray,
    ref_healthy_rul: float = DEFAULT_REF_HEALTHY_RUL,
    ref_p95_lifecycle: float = DEFAULT_REF_P95_LIFECYCLE,
    z_warn: float = 3.0,
    z_severe: float = 4.5,
) -> pd.DataFrame:
    """Compute cycle-by-cycle health scores and bands aligned with traj_df."""
    n = len(traj_df)
    if n == 0:
        return pd.DataFrame(columns=["health_score", "health_category"])

    ruls = np.maximum(0.0, traj_df["predicted_rul"].to_numpy(dtype=float))
    cycles = traj_df["cycle"].to_numpy(dtype=float)
    global_flags = (
        traj_df["is_global_anomaly"].to_numpy(dtype=bool)
        if "is_global_anomaly" in traj_df.columns
        else np.zeros(n, dtype=bool)
    )
    scores = np.zeros(n, dtype=float)
    cats: List[str] = []

    has_z = abs_z_matrix.shape[0] == n and abs_z_matrix.shape[1] > 0
    for i in range(n):
        rul_raw = float(np.clip(ruls[i] / max(ref_healthy_rul, 1.0) * 100.0, 0.0, 100.0))
        if has_z:
            row_z = abs_z_matrix[i]
            stab_raw, _ = _compute_stability_score(row_z)
            n_sev = int(np.sum(row_z >= z_severe))
            n_warn = int(np.sum((row_z >= z_warn) & (row_z < z_severe)))
        else:
            stab_raw, n_sev, n_warn = 100.0, 0, 0

        if "is_any_anomaly" in traj_df.columns:
            p_cnt = int(np.sum(traj_df["is_any_anomaly"].to_numpy(dtype=bool)[max(0, i - 4): i + 1]))
        elif "persist_count" in traj_df.columns:
            p_cnt = int(traj_df["persist_count"].iloc[i])
        else:
            p_cnt = 0

        anom_raw = _compute_anomaly_score(bool(global_flags[i]), n_sev, n_warn, p_cnt, 5)
        cyc_raw = float(np.clip((1.0 - cycles[i] / max(ref_p95_lifecycle, 1.0)) * 100.0, 0.0, 100.0))
        total = (
            rul_raw * HEALTH_WEIGHTS["rul"]
            + stab_raw * HEALTH_WEIGHTS["sensor_stability"]
            + anom_raw * HEALTH_WEIGHTS["anomaly"]
            + cyc_raw * HEALTH_WEIGHTS["cycle_exposure"]
        )
        total_r = round(float(np.clip(total, 0.0, 100.0)), 1)
        scores[i] = total_r
        cats.append(classify_health_band(total_r))

    return pd.DataFrame({"health_score": scores, "health_category": cats}, index=traj_df.index)
