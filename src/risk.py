"""Task 1 — Engine Failure Risk Detection.

Classifies an aircraft engine at a given operating cycle as Normal, Warning,
or Critical using predicted RUL and operating-regime-aware abnormal sensor
indicators, emitting clear maintenance alerts and human-readable reasons.

All thresholds are tunable prototype policies (see src/config.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import (
    MIN_SEVERE_SENSORS_FOR_CRITICAL,
    PROTOTYPE_DISCLAIMER,
    RISK_BG_COLORS,
    RISK_BORDER_COLORS,
    RISK_COLORS,
    RUL_CRITICAL_THRESHOLD,
    RUL_WARNING_THRESHOLD,
)
from src.rul_model import BaselineModelBundle, predict_rul_series
from src.sensor_monitor import SensorAnomalyIndicators

_RANK = {"Normal": 0, "Warning": 1, "Critical": 2}


@dataclass(frozen=True)
class RiskAssessment:
    engine_id: int
    cycle: int
    predicted_rul: float
    risk_level: str                # "Normal" | "Warning" | "Critical"
    rul_only_level: str            # What RUL alone would classify
    sensor_only_level: str         # What sensors alone would classify
    escalated_by_sensors: bool
    primary_driver: str            # "Healthy" | "RUL" | "Sensor Anomaly" | "RUL + Sensor Anomaly"
    maintenance_alert: str
    alert_action: str
    abnormal_sensor_names: List[str]
    reasons: List[str]
    color: str
    bg_color: str
    border_color: str
    disclaimer: str = PROTOTYPE_DISCLAIMER


def classify_rul_level(
    predicted_rul: float,
    rul_critical: float = RUL_CRITICAL_THRESHOLD,
    rul_warning: float = RUL_WARNING_THRESHOLD,
) -> str:
    """Inclusive boundary policy: <= critical is Critical; <= warning is Warning."""
    rul = float(predicted_rul)
    if rul <= rul_critical:
        return "Critical"
    if rul <= rul_warning:
        return "Warning"
    return "Normal"


def _fmt_sensor_list(deviations, limit: int = 4) -> str:
    items = [
        f"{d.label} ({d.z_score:+.1f}σ, {d.value:,.2f} {d.unit})"
        for d in deviations[:limit]
    ]
    extra = len(deviations) - limit
    if extra > 0:
        items.append(f"+{extra} more")
    return ", ".join(items)


def assess_engine_risk(
    engine_id: int,
    cycle: int,
    predicted_rul: float,
    sensor_indicators: Optional[SensorAnomalyIndicators] = None,
    rul_critical: float = RUL_CRITICAL_THRESHOLD,
    rul_warning: float = RUL_WARNING_THRESHOLD,
    min_severe_sensors: int = MIN_SEVERE_SENSORS_FOR_CRITICAL,
) -> RiskAssessment:
    """Classify failure risk as Normal / Warning / Critical with explicit explanations."""
    rul = float(predicted_rul)
    if not np.isfinite(rul):
        raise ValueError(f"predicted_rul must be finite, got {predicted_rul!r}")
    if rul_critical >= rul_warning:
        raise ValueError(
            f"rul_critical ({rul_critical}) must be less than rul_warning ({rul_warning})."
        )

    rul_level = classify_rul_level(rul, rul_critical=rul_critical, rul_warning=rul_warning)
    reasons: List[str] = []

    if rul_level == "Critical":
        reasons.append(
            f"Predicted RUL ({rul:.1f} cycles) is at or below the Critical threshold ({rul_critical:.0f} cycles)."
        )
    elif rul_level == "Warning":
        reasons.append(
            f"Predicted RUL ({rul:.1f} cycles) is within the Warning band "
            f"({rul_critical:.0f} < RUL <= {rul_warning:.0f} cycles)."
        )
    else:
        reasons.append(
            f"Predicted RUL ({rul:.1f} cycles) is above the Warning threshold ({rul_warning:.0f} cycles)."
        )

    sensor_level = "Normal"
    abnormal_names: List[str] = []
    if sensor_indicators is not None:
        abnormal_names = [d.label for d in sensor_indicators.abnormal_sensors]
        n_severe = len(sensor_indicators.severe_sensors)
        n_warn = len(sensor_indicators.warning_sensors)

        if n_severe >= min_severe_sensors:
            sensor_level = "Critical"
            reasons.append(
                f"Severe sensor anomaly detected (|z| >= {sensor_indicators.all_deviations[0].abs_z:.1f}σ max) "
                f"in regime {sensor_indicators.regime_id}: {_fmt_sensor_list(sensor_indicators.severe_sensors)}."
            )
        elif sensor_indicators.is_persistent:
            sensor_level = "Warning"
            reasons.append(
                f"Persistent abnormal sensor behavior: {sensor_indicators.persistence_count} of the last "
                f"{sensor_indicators.persistence_window} cycles exceeded the deviation threshold."
            )
            if n_warn > 0:
                reasons.append(
                    f"Currently flagged sensor(s): {_fmt_sensor_list(sensor_indicators.warning_sensors)}."
                )
        elif n_warn > 0:
            sensor_level = "Warning"
            reasons.append(
                f"Abnormal sensor reading(s) detected in regime {sensor_indicators.regime_id}: "
                f"{_fmt_sensor_list(sensor_indicators.warning_sensors)}."
            )
        else:
            reasons.append(
                f"All {sensor_indicators.active_sensor_count} active sensors are within normal "
                f"operating-regime reference bounds (regime {sensor_indicators.regime_id})."
            )

    final_level = rul_level if _RANK[rul_level] >= _RANK[sensor_level] else sensor_level
    escalated = _RANK[final_level] > _RANK[rul_level]

    if escalated:
        reasons.append(
            f"Risk escalated from {rul_level} (RUL only) to {final_level} due to abnormal sensor indicators."
        )

    if final_level == "Normal":
        primary_driver = "Healthy"
        alert = "Normal Operating Condition — Continue Routine Monitoring"
        action = (
            f"Continue standard monitoring cadence for Engine #{int(engine_id):02d}; "
            "re-evaluate after the next operating cycle window."
        )
    elif final_level == "Warning":
        if rul_level == "Warning" and sensor_level == "Warning":
            primary_driver = "RUL + Sensor Anomaly"
        elif escalated:
            primary_driver = "Sensor Anomaly"
        else:
            primary_driver = "RUL"
        alert = "Maintenance Warning — Schedule Inspection"
        action = (
            f"Prioritize Engine #{int(engine_id):02d} for upcoming inspection "
            f"(predicted RUL ~{rul:.0f} cycles) and track flagged sensor trends closely."
        )
    else:
        if rul_level == "Critical" and sensor_level == "Critical":
            primary_driver = "RUL + Sensor Anomaly"
        elif escalated:
            primary_driver = "Sensor Anomaly"
        else:
            primary_driver = "RUL"
        alert = "Critical Failure Risk — Immediate Maintenance Alert"
        if escalated:
            action = (
                f"Flag Engine #{int(engine_id):02d} for immediate engineering review despite "
                f"predicted RUL of {rul:.0f} cycles — severe sensor deviation detected."
            )
        else:
            window = max(3, int(round(max(rul, 0.0) * 0.25)))
            action = (
                f"Schedule urgent borescope/maintenance inspection for Engine #{int(engine_id):02d} "
                f"within ~{window} cycles and prepare spare-parts / downtime planning."
            )

    return RiskAssessment(
        engine_id=int(engine_id),
        cycle=int(cycle),
        predicted_rul=rul,
        risk_level=final_level,
        rul_only_level=rul_level,
        sensor_only_level=sensor_level,
        escalated_by_sensors=escalated,
        primary_driver=primary_driver,
        maintenance_alert=alert,
        alert_action=action,
        abnormal_sensor_names=abnormal_names,
        reasons=reasons,
        color=RISK_COLORS[final_level],
        bg_color=RISK_BG_COLORS[final_level],
        border_color=RISK_BORDER_COLORS[final_level],
    )


def evaluate_engine_risk_trajectory(
    engine_df: pd.DataFrame,
    bundle: BaselineModelBundle,
    rul_preds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Evaluate predicted RUL and Task 1 risk level for every cycle of a single engine."""
    hist = engine_df.sort_values("cycle", ascending=True).reset_index(drop=True)
    if hist.empty:
        return pd.DataFrame(
            columns=["unit", "cycle", "predicted_rul", "max_abs_z", "abnormal_count", "risk_level", "escalated"]
        )

    feature_frame = hist.drop(columns=["RUL"]) if "RUL" in hist.columns else hist
    if rul_preds is None:
        rul_preds = predict_rul_series(bundle, feature_frame)
    else:
        rul_preds = np.asarray(rul_preds, dtype=float)

    ref = bundle.sensor_reference
    z_df, _ = ref.score_frame(hist)
    abs_z = z_df.abs().to_numpy(dtype=float) if not z_df.empty else np.zeros((len(hist), 0))
    row_max_z = abs_z.max(axis=1) if abs_z.shape[1] > 0 else np.zeros(len(hist))
    row_severe = (abs_z >= ref.z_severe).sum(axis=1) if abs_z.shape[1] > 0 else np.zeros(len(hist), dtype=int)
    row_warn = (abs_z >= ref.z_warn).sum(axis=1) if abs_z.shape[1] > 0 else np.zeros(len(hist), dtype=int)
    row_anom = row_warn > 0

    levels: List[str] = []
    escalated_flags: List[bool] = []
    persist_counts: List[int] = []
    for i in range(len(hist)):
        rul_lv = classify_rul_level(rul_preds[i])
        recent_anom = int(row_anom[max(0, i - 4): i + 1].sum())
        persist_counts.append(recent_anom)
        if row_severe[i] >= MIN_SEVERE_SENSORS_FOR_CRITICAL:
            s_lv = "Critical"
        elif recent_anom >= 3 or row_warn[i] > 0:
            s_lv = "Warning"
        else:
            s_lv = "Normal"
        final_lv = rul_lv if _RANK[rul_lv] >= _RANK[s_lv] else s_lv
        levels.append(final_lv)
        escalated_flags.append(_RANK[final_lv] > _RANK[rul_lv])

    return pd.DataFrame(
        {
            "unit": hist["unit"].astype(int).to_numpy(),
            "cycle": hist["cycle"].astype(int).to_numpy(),
            "predicted_rul": rul_preds,
            "max_abs_z": row_max_z,
            "abnormal_count": row_warn.astype(int),
            "severe_count": row_severe.astype(int),
            "persist_count": persist_counts,
            "risk_level": levels,
            "escalated": escalated_flags,
        }
    )


def evaluate_fleet_latest_risk(
    dataset_df: pd.DataFrame,
    bundle: BaselineModelBundle,
) -> pd.DataFrame:
    """Compute latest-cycle predicted RUL and risk classification for every engine ID."""
    sorted_df = dataset_df.sort_values(["unit", "cycle"], ascending=[True, True]).reset_index(drop=True)
    feature_df = sorted_df.drop(columns=["RUL"]) if "RUL" in sorted_df.columns else sorted_df
    all_preds = predict_rul_series(bundle, feature_df)

    ref = bundle.sensor_reference
    z_df, regimes = ref.score_frame(sorted_df)
    abs_z = z_df.abs().to_numpy(dtype=float) if not z_df.empty else np.zeros((len(sorted_df), 0))
    row_max_z = abs_z.max(axis=1) if abs_z.shape[1] > 0 else np.zeros(len(sorted_df))
    row_severe = (abs_z >= ref.z_severe).sum(axis=1) if abs_z.shape[1] > 0 else np.zeros(len(sorted_df), dtype=int)
    row_warn = (abs_z >= ref.z_warn).sum(axis=1) if abs_z.shape[1] > 0 else np.zeros(len(sorted_df), dtype=int)

    work = pd.DataFrame(
        {
            "unit": sorted_df["unit"].astype(int).to_numpy(),
            "cycle": sorted_df["cycle"].astype(int).to_numpy(),
            "predicted_rul": all_preds,
            "regime": regimes.astype(int),
            "max_abs_z": row_max_z,
            "abnormal_count": row_warn.astype(int),
            "severe_count": row_severe.astype(int),
            "is_anom": (row_warn > 0).astype(int),
            "is_test_engine": sorted_df["unit"].isin(bundle.test_engine_ids).to_numpy(),
        }
    )
    if "RUL" in sorted_df.columns:
        work["actual_rul"] = sorted_df["RUL"].astype(float).to_numpy()

    rows: List[Dict[str, object]] = []
    for unit_id, grp in work.groupby("unit", sort=True):
        last = grp.iloc[-1]
        persist_cnt = int(grp["is_anom"].tail(5).sum())
        rul_lv = classify_rul_level(float(last["predicted_rul"]))
        if int(last["severe_count"]) >= MIN_SEVERE_SENSORS_FOR_CRITICAL:
            s_lv = "Critical"
        elif persist_cnt >= 3 or int(last["abnormal_count"]) > 0:
            s_lv = "Warning"
        else:
            s_lv = "Normal"
        final_lv = rul_lv if _RANK[rul_lv] >= _RANK[s_lv] else s_lv

        rec: Dict[str, object] = {
            "unit": int(unit_id),
            "cycle": int(last["cycle"]),
            "predicted_rul": round(float(last["predicted_rul"]), 1),
            "regime": int(last["regime"]),
            "abnormal_count": int(last["abnormal_count"]),
            "severe_count": int(last["severe_count"]),
            "max_abs_z": round(float(last["max_abs_z"]), 2),
            "risk_level": final_lv,
            "rul_only_level": rul_lv,
            "escalated": bool(_RANK[final_lv] > _RANK[rul_lv]),
            "split": "Held-out Test" if bool(last["is_test_engine"]) else "Train",
        }
        if "actual_rul" in grp.columns:
            rec["actual_rul"] = round(float(last["actual_rul"]), 1)
        rows.append(rec)

    return pd.DataFrame(rows)
