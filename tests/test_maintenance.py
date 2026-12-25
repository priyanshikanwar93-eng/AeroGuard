"""Tests for Task 6 — Predictive Maintenance System (incl. conflicting signals)."""

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.anomaly import AnomalyAssessment
from src.health import compute_health_score
from src.maintenance import build_alert_history, recommend_maintenance
from src.risk import assess_engine_risk
from src.sensor_monitor import SensorDeviation


def _mock_anomaly(
    severity: str = "None",
    global_flag: bool = False,
    n_severe: int = 0,
    n_warn: int = 0,
    persist_cnt: int = 0,
    max_z: float = 0.5,
) -> AnomalyAssessment:
    devs = []
    for i in range(n_severe):
        devs.append(
            SensorDeviation(
                f"sensor_{i+2}", f"Sensor {i+2}", "°R", 1620.0, 0, 1590.0, 4.0, 1578.0, 1602.0, 6.0, 6.0, "high", "Severe"
            )
        )
    for i in range(n_warn):
        devs.append(
            SensorDeviation(
                f"sensor_{i+7}", f"Sensor {i+7}", "psia", 545.0, 0, 554.0, 2.5, 546.5, 561.5, -3.5, 3.5, "low", "Warning"
            )
        )
    sev_list = [d for d in devs if d.status == "Severe"]
    wrn_list = [d for d in devs if d.status == "Warning"]
    any_flag = bool(devs or global_flag)
    return AnomalyAssessment(
        regime_id=0,
        active_sensor_count=12,
        excluded_sensors=[],
        anomaly_detected=any_flag,
        global_multivariate_flag=global_flag,
        sensor_specific_flag=bool(devs),
        anomaly_type="Both (Global + Sensor-Specific)" if (global_flag and devs) else ("Global Multivariate Only" if global_flag else ("Sensor-Specific Only" if devs else "None")),
        multivariate_score=0.08 if global_flag else -0.10,
        multivariate_threshold=0.00,
        multivariate_severity="Severe" if (global_flag and severity == "Severe") else ("Warning" if global_flag else "Normal"),
        severity=severity,
        abnormal_sensors=devs,
        severe_sensors=sev_list,
        warning_sensors=wrn_list,
        all_deviations=devs,
        max_abs_z=max([d.abs_z for d in devs], default=max_z),
        persistence_count=persist_cnt,
        persistence_window=5,
        is_persistent=persist_cnt >= 3,
        condition_summary="mock",
    )


def test_all_four_maintenance_actions_and_conflicting_signals():
    # 1. Routine monitoring
    a_ok = _mock_anomaly("None", False, 0, 0, 0, 0.5)
    r_ok = assess_engine_risk(1, 20, 160.0, a_ok.to_sensor_indicators())
    h_ok = compute_health_score(160.0, 20, anomaly=a_ok)
    m_ok = recommend_maintenance(1, 20, 160.0, r_ok, h_ok, a_ok)
    assert m_ok.action == "Routine monitoring"
    assert m_ok.urgency == "Low"
    assert m_ok.conflicting_signal is False

    # 2. Schedule inspection (Warning RUL + persistent anomaly)
    a_w = _mock_anomaly("Moderate", False, 0, 1, 3, 3.5)
    r_w = assess_engine_risk(2, 120, 58.0, a_w.to_sensor_indicators())
    h_w = compute_health_score(58.0, 120, anomaly=a_w)
    m_w = recommend_maintenance(2, 120, 58.0, r_w, h_w, a_w)
    assert m_w.action == "Schedule inspection"
    assert m_w.urgency == "High"

    # 3. Urgent maintenance + conflicting signal: LOW RUL despite CALM sensors!
    a_calm = _mock_anomaly("None", False, 0, 0, 0, 0.8)
    r_low = assess_engine_risk(3, 210, 24.0, a_calm.to_sensor_indicators())
    h_low = compute_health_score(24.0, 210, anomaly=a_calm)
    m_low = recommend_maintenance(3, 210, 24.0, r_low, h_low, a_calm)
    assert m_low.action == "Urgent maintenance"
    assert m_low.urgency == "Critical"
    assert m_low.conflicting_signal is True
    assert "calm" in m_low.conflict_note.lower()

    # 4. Immediate engineering review + conflicting signal: HIGH RUL (>70) + SEVERE spike!
    a_sev = _mock_anomaly("Severe", True, 1, 0, 1, 6.0)
    r_hi = assess_engine_risk(4, 30, 145.0, a_sev.to_sensor_indicators())
    h_hi = compute_health_score(145.0, 30, anomaly=a_sev)
    m_hi = recommend_maintenance(4, 30, 145.0, r_hi, h_hi, a_sev)
    assert m_hi.action == "Immediate engineering review"
    assert m_hi.urgency == "Critical"
    assert m_hi.conflicting_signal is True
    assert "not wait" in m_hi.conflict_note.lower()
    assert len(m_hi.affected_sensors) == 1
    assert "NOT certified" in m_hi.disclaimer


def test_build_alert_history_captures_transitions():
    traj = pd.DataFrame(
        {
            "cycle": [1, 2, 3, 4],
            "predicted_rul": [120.0, 68.0, 28.0, 25.0],
            "health_score": [88.0, 65.0, 32.0, 30.0],
            "risk_level": ["Normal", "Warning", "Critical", "Critical"],
            "is_any_anomaly": [False, False, True, True],
            "is_global_anomaly": [False, False, True, True],
            "abnormal_count": [0, 0, 2, 2],
            "escalated": [False, False, False, False],
        }
    )
    hist = build_alert_history(traj)
    assert len(hist) == 2  # Normal->Warning, Warning->Critical
    assert list(hist["Cycle"]) == [3, 2]
