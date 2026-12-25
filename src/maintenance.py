"""Task 6 — Explainable Predictive Maintenance Decision System.

Synthesizes predicted RUL, failure risk (Task 1), sensor anomaly attribution &
global multivariate IF flag (Task 2), and 0-100 health score (Task 4) into one
of four clear maintenance actions:
- Routine monitoring
- Schedule inspection
- Urgent maintenance
- Immediate engineering review  (explicitly flags conflicting signals!)

Also generates a cumulative Alert History Log up to the current operating cycle.
Prototype research policy — NOT certified aviation maintenance advice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from src.anomaly import AnomalyAssessment
from src.config import PROTOTYPE_DISCLAIMER, RUL_CRITICAL_THRESHOLD, RUL_WARNING_THRESHOLD
from src.health import HealthAssessment
from src.risk import RiskAssessment

MAINTENANCE_ACTIONS = (
    "Routine monitoring",
    "Schedule inspection",
    "Urgent maintenance",
    "Immediate engineering review",
)

ACTION_STYLES: Dict[str, Dict[str, str]] = {
    "Routine monitoring": {"color": "#159654", "bg": "#e8f9ee", "border": "#a7e3be", "icon": "✅"},
    "Schedule inspection": {"color": "#d97706", "bg": "#fff4e0", "border": "#ffd58a", "icon": "🟡"},
    "Urgent maintenance": {"color": "#dc2626", "bg": "#fdecec", "border": "#f5b5b5", "icon": "🔴"},
    "Immediate engineering review": {"color": "#991b1b", "bg": "#fee2e2", "border": "#ef4444", "icon": "🚨"},
}


@dataclass(frozen=True)
class MaintenanceRecommendation:
    engine_id: int
    cycle: int
    action: str                      # One of MAINTENANCE_ACTIONS
    urgency: str                     # "Low" | "Medium" | "High" | "Critical"
    inspection_window: str
    conflicting_signal: bool
    conflict_note: str
    trigger_rules: List[str]
    affected_sensors: List[str]
    color: str
    bg_color: str
    border_color: str
    icon: str
    disclaimer: str = PROTOTYPE_DISCLAIMER


def recommend_maintenance(
    engine_id: int,
    cycle: int,
    predicted_rul: float,
    risk: RiskAssessment,
    health: HealthAssessment,
    anomaly: Optional[AnomalyAssessment] = None,
) -> MaintenanceRecommendation:
    """Apply transparent, deterministic top-down maintenance decision rules."""
    rul = float(predicted_rul)
    has_severe = bool(anomaly.severe_sensors) if anomaly is not None else False
    has_global_if = bool(anomaly.global_multivariate_flag) if anomaly is not None else False
    if_severe = (anomaly.multivariate_severity == "Severe") if anomaly is not None else False
    n_abn = len(anomaly.abnormal_sensors) if anomaly is not None else 0
    persist_cnt = anomaly.persistence_count if anomaly is not None else 0
    is_persistent = anomaly.is_persistent if anomaly is not None else False
    max_z = anomaly.max_abs_z if anomaly is not None else 0.0
    affected = [
        f"{d.label} ({d.z_score:+.1f}σ {d.direction})"
        for d in (anomaly.abnormal_sensors if anomaly is not None else [])
    ]

    triggers: List[str] = []
    conflicting = False
    conflict_note = ""

    # Rule 1 — Conflicting signal: High RUL (> 70) BUT severe or multi-sensor anomaly.
    if rul > RUL_WARNING_THRESHOLD and (has_severe or if_severe or (has_global_if and n_abn >= 2)):
        action = "Immediate engineering review"
        urgency = "Critical"
        window = "Immediate (before next operating cycle / next inspection hold)"
        conflicting = True
        conflict_note = (
            f"CONFLICTING SIGNALS: Predicted RUL is still high ({rul:.1f} cyc > {RUL_WARNING_THRESHOLD:.0f}), "
            "yet severe or multi-sensor abnormal readings were detected. Do NOT wait for RUL decay — "
            "verify sensor integrity and inspect for incipient fault."
        )
        triggers.append(
            f"Rule M1 (Conflicting Signal): High RUL ({rul:.1f} cyc) paired with severe/multivariate anomaly."
        )
        if has_severe:
            triggers.append(f"{len(anomaly.severe_sensors)} sensor(s) exceeded severe deviation threshold (|z| >= 4.5σ).")  # type: ignore[union-attr]
        if has_global_if:
            triggers.append(
                f"Isolation Forest flagged global multivariate anomaly ({anomaly.multivariate_score:.3f} >= {anomaly.multivariate_threshold:.3f})."  # type: ignore[union-attr]
            )

    # Rule 2 — End-of-life Critical state or severe combined fault.
    elif (risk.risk_level == "Critical") or (health.score < 35.0) or (rul <= 20.0):
        if has_severe and n_abn >= 2:
            action = "Immediate engineering review"
            window = "Immediate (ground for engineering inspection)"
            triggers.append("Rule M2a: Critical risk compounded by multiple severe sensor deviations.")
        else:
            action = "Urgent maintenance"
            cycles_buf = max(3, int(round(max(rul, 0.0) * 0.25)))
            window = f"Within next ~{cycles_buf} cycles"
            triggers.append(
                f"Rule M2b: Critical threshold breached (Risk={risk.risk_level}, Health={health.score:.1f}/100, RUL={rul:.1f} cyc)."
            )
        urgency = "Critical"

        # Flag opposite conflict: Low RUL even though sensors currently look calm!
        if rul <= RUL_CRITICAL_THRESHOLD and max_z < 2.0 and not has_global_if:
            conflicting = True
            conflict_note = (
                f"CONFLICTING SIGNALS: Predicted RUL is critically low ({rul:.1f} cyc <= {RUL_CRITICAL_THRESHOLD:.0f}), "
                f"even though current sensor deviations appear calm (max |z| = {max_z:.2f}σ). "
                "Driven by cumulative cycle wear / gradual trend rather than a sudden spike."
            )
            triggers.append("Low RUL with calm instantaneous sensors — schedule maintenance based on lifecycle risk.")

    # Rule 3 — Warning risk, Warning health band, or persistent anomalies.
    elif (risk.risk_level == "Warning") or (health.score < 60.0) or is_persistent or (has_global_if and n_abn >= 1):
        action = "Schedule inspection"
        urgency = "High" if (rul <= 50.0 or is_persistent) else "Medium"
        window = "Next 10–15 operating cycles" if urgency == "High" else "Next scheduled maintenance window"
        triggers.append(
            f"Rule M3: Warning criteria met (Risk={risk.risk_level}, Health={health.score:.1f}/100, Persist={persist_cnt}/5)."
        )
        if is_persistent:
            triggers.append(f"Persistent anomaly streak: {persist_cnt} of last 5 cycles flagged.")
        if has_global_if:
            triggers.append("Global multivariate Isolation Forest anomaly active.")

    # Rule 4 — Monitor health band (60–79) or isolated mild multivariate flag.
    elif (health.category == "Monitor") or has_global_if:
        action = "Schedule inspection" if has_global_if else "Routine monitoring"
        urgency = "Medium" if has_global_if else "Low"
        window = "Next routine line check (monitor closely)" if has_global_if else "Standard watch-list cadence"
        triggers.append(
            f"Rule M4: Monitor state (Health={health.score:.1f}/100, Risk={risk.risk_level}, Global IF={'FLAG' if has_global_if else 'OK'})."
        )

    # Rule 5 — Fully Healthy & Normal.
    else:
        action = "Routine monitoring"
        urgency = "Low"
        window = "Standard monitoring cadence (re-check after next cycle block)"
        triggers.append(
            f"Rule M5: All checks nominal (RUL={rul:.1f} cyc, Risk={risk.risk_level}, Health={health.score:.1f}/100, 0 anomalies)."
        )

    style = ACTION_STYLES[action]
    return MaintenanceRecommendation(
        engine_id=int(engine_id),
        cycle=int(cycle),
        action=action,
        urgency=urgency,
        inspection_window=window,
        conflicting_signal=conflicting,
        conflict_note=conflict_note,
        trigger_rules=triggers,
        affected_sensors=affected,
        color=style["color"],
        bg_color=style["bg"],
        border_color=style["border"],
        icon=style["icon"],
    )


def build_alert_history(traj_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize notable risk/anomaly state transitions up to the current cycle."""
    cols = ["Cycle", "Predicted RUL", "Health", "Risk", "IF Anomaly", "Abnormal Sensors", "Event"]
    if traj_df.empty:
        return pd.DataFrame(columns=cols)

    events: List[Dict[str, object]] = []
    prev_risk: Optional[str] = None
    prev_anom: bool = False
    for _, row in traj_df.iterrows():
        risk_now = str(row["risk_level"])
        anom_now = bool(row["is_any_anomaly"]) if "is_any_anomaly" in row else (int(row.get("abnormal_count", 0)) > 0)
        mv_now = bool(row["is_global_anomaly"]) if "is_global_anomaly" in row else False
        abn_cnt = int(row.get("abnormal_count", 0))
        cyc = int(row["cycle"])
        rul = round(float(row["predicted_rul"]), 1)
        hlt = round(float(row["health_score"]), 1) if "health_score" in row else None

        reason = None
        if prev_risk is None and (risk_now != "Normal" or anom_now):
            reason = f"Initial alert ({risk_now})"
        elif prev_risk is not None and risk_now != prev_risk:
            reason = f"Risk changed: {prev_risk} → {risk_now}"
        elif anom_now and not prev_anom:
            reason = "Anomaly burst started"
        elif bool(row.get("escalated", False)) and risk_now == "Critical" and prev_risk != "Critical":
            reason = "Sensor-driven Critical escalation"

        if reason is not None:
            events.append(
                {
                    "Cycle": cyc,
                    "Predicted RUL": rul,
                    "Health": hlt if hlt is not None else "-",
                    "Risk": risk_now,
                    "IF Anomaly": "Yes" if mv_now else "No",
                    "Abnormal Sensors": abn_cnt,
                    "Event": reason,
                }
            )
        prev_risk = risk_now
        prev_anom = anom_now

    # Most recent first for quick operator scanning.
    return pd.DataFrame(list(reversed(events)), columns=cols)
