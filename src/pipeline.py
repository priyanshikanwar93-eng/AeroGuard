"""Unified single-snapshot evaluation pipeline for AeroGuard.

Guarantees that every KPI, sensor status pill, chart marker, risk badge, and
maintenance alert rendered in the dashboard comes from the exact same
(dataset, engine_id, current_cycle) causal snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.anomaly import (
    AnomalyAssessment,
    MultivariateAnomalyDetector,
    inject_anomaly_scenario,
)
from src.data_loader import DatasetBundle
from src.health import (
    DEFAULT_REF_P95_LIFECYCLE,
    HealthAssessment,
    compute_health_score,
    compute_health_trajectory,
)
from src.maintenance import (
    MaintenanceRecommendation,
    build_alert_history,
    recommend_maintenance,
)
from src.risk import RiskAssessment, assess_engine_risk, evaluate_engine_risk_trajectory
from src.rul_model import (
    BaselineModelBundle,
    ImprovedModelBundle,
    predict_improved_rul_series,
    predict_rul_series,
)
from src.sensor_monitor import SensorAnomalyIndicators


@dataclass
class EngineSnapshot:
    subset: str
    engine_id: int
    current_cycle: int
    max_cycle: int
    is_held_out_test_engine: bool
    is_simulated_spike: bool
    simulated_sensor: Optional[str]
    simulation_description: Optional[str]
    active_model_version: str
    history_df: pd.DataFrame          # Rows strictly with cycle <= current_cycle
    full_engine_df: pd.DataFrame      # Full engine rows (bounds / optional ground truth)
    latest_row: pd.Series
    prev_row: pd.Series
    predicted_rul: float
    baseline_predicted_rul: float
    actual_rul: Optional[float]
    trajectory_df: pd.DataFrame       # Causal cycle-by-cycle RUL, risk & IF score
    sensor_indicators: SensorAnomalyIndicators
    anomaly: Optional[AnomalyAssessment]
    risk: RiskAssessment
    health: HealthAssessment
    maintenance: MaintenanceRecommendation
    alert_history: pd.DataFrame


def evaluate_snapshot(
    bundle_data: DatasetBundle,
    model_bundle: BaselineModelBundle,
    engine_id: int,
    current_cycle: Optional[int] = None,
    simulate_spike_sensor: Optional[str] = None,
    simulate_spike_sigma: float = 6.0,
    anomaly_detector: Optional[MultivariateAnomalyDetector] = None,
    simulate_scenario: str = "spike",
    improved_bundle: Optional[ImprovedModelBundle] = None,
    use_improved_model: bool = True,
) -> EngineSnapshot:
    """Compute a strictly causal snapshot for one engine at one selected cycle."""
    df = bundle_data.df
    full_eng = df[df["unit"] == int(engine_id)].sort_values("cycle", ascending=True).reset_index(drop=True)
    if full_eng.empty:
        raise ValueError(f"Engine #{engine_id} not found in {bundle_data.name}.")

    max_cycle = int(full_eng["cycle"].iloc[-1])
    if current_cycle is None:
        target_cycle = max_cycle
    else:
        target_cycle = max(int(full_eng["cycle"].iloc[0]), min(int(current_cycle), max_cycle))

    # Strict causal slice: never pass rows with cycle > target_cycle into inference.
    history_df = full_eng[full_eng["cycle"] <= target_cycle].copy().reset_index(drop=True)

    is_sim = False
    sim_sensor_used: Optional[str] = None
    sim_desc: Optional[str] = None
    if simulate_spike_sensor:
        history_df, sim_desc = inject_anomaly_scenario(
            history_df,
            reference=model_bundle.sensor_reference,
            scenario=simulate_scenario,
            primary_sensor=simulate_spike_sensor,
            magnitude_sigma=float(simulate_spike_sigma),
        )
        is_sim = True
        sim_sensor_used = simulate_spike_sensor

    feature_hist = history_df.drop(columns=["RUL"]) if "RUL" in history_df.columns else history_df
    base_preds = predict_rul_series(model_bundle, feature_hist)
    if improved_bundle is not None and use_improved_model:
        active_preds = predict_improved_rul_series(improved_bundle, feature_hist)
        active_ver = improved_bundle.model_version
    else:
        active_preds = base_preds
        active_ver = model_bundle.model_version
    pred_now = float(active_preds[-1])
    base_now = float(base_preds[-1])

    anomaly_res: Optional[AnomalyAssessment] = None
    if anomaly_detector is not None:
        anomaly_res = anomaly_detector.evaluate_engine_snapshot(history_df)
        sensor_ind = anomaly_res.to_sensor_indicators()
    else:
        sensor_ind = model_bundle.sensor_reference.evaluate_engine_snapshot(history_df)

    risk = assess_engine_risk(
        engine_id=int(engine_id),
        cycle=int(history_df["cycle"].iloc[-1]),
        predicted_rul=pred_now,
        sensor_indicators=sensor_ind,
    )
    traj_df = evaluate_engine_risk_trajectory(history_df, model_bundle, rul_preds=active_preds)
    traj_df["baseline_rul"] = base_preds
    if anomaly_detector is not None:
        scored_hist = anomaly_detector.score_frame(history_df)
        traj_df["if_score"] = scored_hist["if_score"].to_numpy(dtype=float)
        traj_df["if_threshold"] = float(anomaly_detector.score_threshold_)
        traj_df["is_global_anomaly"] = scored_hist["is_global_anomaly"].to_numpy(dtype=bool)
        traj_df["is_any_anomaly"] = scored_hist["is_any_anomaly"].to_numpy(dtype=bool)

    if "RUL" in history_df.columns:
        traj_df["actual_rul"] = history_df["RUL"].astype(float).to_numpy()
        actual_now: Optional[float] = float(history_df["RUL"].iloc[-1])
    else:
        actual_now = None

    ref_p95 = (
        float(improved_bundle.ref_p95_lifecycle)
        if improved_bundle is not None
        else DEFAULT_REF_P95_LIFECYCLE
    )
    latest_row = history_df.iloc[-1]
    health = compute_health_score(
        predicted_rul=pred_now,
        cycle=int(latest_row["cycle"]),
        sensor_indicators=sensor_ind,
        anomaly=anomaly_res,
        ref_p95_lifecycle=ref_p95,
    )
    z_hist_df, _ = model_bundle.sensor_reference.score_frame(history_df)
    abs_z_mat = z_hist_df.abs().to_numpy(dtype=float) if not z_hist_df.empty else np.zeros((len(history_df), 0))
    hlt_traj = compute_health_trajectory(
        traj_df,
        abs_z_mat,
        ref_p95_lifecycle=ref_p95,
        z_warn=model_bundle.sensor_reference.z_warn,
        z_severe=model_bundle.sensor_reference.z_severe,
    )
    traj_df["health_score"] = hlt_traj["health_score"].to_numpy(dtype=float)
    traj_df["health_category"] = hlt_traj["health_category"].to_numpy()

    maintenance = recommend_maintenance(
        engine_id=int(engine_id),
        cycle=int(latest_row["cycle"]),
        predicted_rul=pred_now,
        risk=risk,
        health=health,
        anomaly=anomaly_res,
    )
    alert_history = build_alert_history(traj_df)

    prev_row = history_df.iloc[-2] if len(history_df) > 1 else latest_row

    return EngineSnapshot(
        subset=bundle_data.name,
        engine_id=int(engine_id),
        current_cycle=int(latest_row["cycle"]),
        max_cycle=max_cycle,
        is_held_out_test_engine=int(engine_id) in model_bundle.test_engine_ids,
        is_simulated_spike=is_sim,
        simulated_sensor=sim_sensor_used,
        simulation_description=sim_desc,
        active_model_version=active_ver,
        history_df=history_df,
        full_engine_df=full_eng,
        latest_row=latest_row,
        prev_row=prev_row,
        predicted_rul=pred_now,
        baseline_predicted_rul=base_now,
        actual_rul=actual_now,
        trajectory_df=traj_df,
        sensor_indicators=sensor_ind,
        anomaly=anomaly_res,
        risk=risk,
        health=health,
        maintenance=maintenance,
        alert_history=alert_history,
    )
