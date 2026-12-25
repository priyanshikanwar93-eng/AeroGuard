"""Tests for Task 4 — Engine Health Score."""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.health import HEALTH_WEIGHTS, classify_health_band, compute_health_score
from src.sensor_monitor import SensorAnomalyIndicators, SensorDeviation


def _mock_indicators(z_val: float, status: str = "Normal", persist: int = 0) -> SensorAnomalyIndicators:
    dev = SensorDeviation(
        sensor="sensor_3",
        label="HPC Outlet Temp",
        unit="°R",
        value=1590.0 + z_val * 4.0,
        regime_id=0,
        median=1590.0,
        robust_std=4.0,
        ref_low=1578.0,
        ref_high=1602.0,
        z_score=z_val,
        abs_z=abs(z_val),
        direction="high" if status != "Normal" else "normal",
        status=status,
    )
    sev = [dev] if status == "Severe" else []
    wrn = [dev] if status == "Warning" else []
    return SensorAnomalyIndicators(
        regime_id=0,
        active_sensor_count=12,
        abnormal_sensors=sev + wrn,
        severe_sensors=sev,
        warning_sensors=wrn,
        all_deviations=[dev],
        max_abs_z=abs(z_val),
        anomaly_detected=bool(sev or wrn),
        has_severe_anomaly=bool(sev),
        persistence_count=persist,
        persistence_window=5,
        is_persistent=persist >= 3,
        excluded_sensors=[],
    )


def test_weights_sum_to_one():
    assert pytest.approx(sum(HEALTH_WEIGHTS.values()), rel=1e-9) == 1.0


@pytest.mark.parametrize(
    "score,band",
    [
        (100.0, "Healthy"),
        (80.0, "Healthy"),
        (79.9, "Monitor"),
        (60.0, "Monitor"),
        (59.9, "Warning"),
        (35.0, "Warning"),
        (34.9, "Critical"),
        (0.0, "Critical"),
    ],
)
def test_exact_health_band_boundaries(score, band):
    assert classify_health_band(score) == band


def test_all_four_categories_reachable_and_bounded():
    healthy = compute_health_score(180.0, cycle=10, sensor_indicators=_mock_indicators(0.4, "Normal", 0))
    monitor = compute_health_score(100.0, cycle=120, sensor_indicators=_mock_indicators(2.1, "Normal", 1))
    warning = compute_health_score(55.0, cycle=160, sensor_indicators=_mock_indicators(3.4, "Warning", 3))
    critical = compute_health_score(12.0, cycle=240, sensor_indicators=_mock_indicators(6.0, "Severe", 5))

    assert 80.0 <= healthy.score <= 100.0 and healthy.category == "Healthy"
    assert 60.0 <= monitor.score < 80.0 and monitor.category == "Monitor"
    assert 35.0 <= warning.score < 60.0 and warning.category == "Warning"
    assert 0.0 <= critical.score < 35.0 and critical.category == "Critical"
    assert healthy.score > monitor.score > warning.score > critical.score
    assert len(healthy.components) == 4
