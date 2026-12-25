"""Tests for Task 1 — Engine Failure Risk Detection."""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import RUL_CRITICAL_THRESHOLD, RUL_WARNING_THRESHOLD, SUPPORTED_DATASETS
from src.data_loader import load_dataset
from src.pipeline import evaluate_snapshot
from src.risk import assess_engine_risk, classify_rul_level, evaluate_fleet_latest_risk
from src.rul_model import load_baseline_bundle
from src.sensor_monitor import SensorAnomalyIndicators, SensorDeviation, inject_sensor_spike


def _make_indicator(
    max_abs_z: float = 0.5,
    status: str = "Normal",
    persist_count: int = 0,
    sensor_label: str = "HPC Outlet Temp",
) -> SensorAnomalyIndicators:
    dev = SensorDeviation(
        sensor="sensor_3",
        label=sensor_label,
        unit="°R",
        value=1610.0,
        regime_id=0,
        median=1590.0,
        robust_std=4.0,
        ref_low=1578.0,
        ref_high=1602.0,
        z_score=max_abs_z,
        abs_z=abs(max_abs_z),
        direction="high" if status != "Normal" else "normal",
        status=status,
    )
    severe = [dev] if status == "Severe" else []
    warning = [dev] if status == "Warning" else []
    abnormal = severe + warning
    return SensorAnomalyIndicators(
        regime_id=0,
        active_sensor_count=14,
        abnormal_sensors=abnormal,
        severe_sensors=severe,
        warning_sensors=warning,
        all_deviations=[dev],
        max_abs_z=abs(max_abs_z),
        anomaly_detected=bool(abnormal),
        has_severe_anomaly=bool(severe),
        persistence_count=persist_count,
        persistence_window=5,
        is_persistent=persist_count >= 3,
        excluded_sensors=["sensor_1"],
    )


@pytest.mark.parametrize(
    "rul,expected",
    [
        (0.0, "Critical"),
        (29.99, "Critical"),
        (RUL_CRITICAL_THRESHOLD, "Critical"),       # Exact boundary: 30.0 -> Critical
        (RUL_CRITICAL_THRESHOLD + 0.01, "Warning"),  # Just above boundary: 30.01 -> Warning
        (50.0, "Warning"),
        (RUL_WARNING_THRESHOLD, "Warning"),          # Exact boundary: 70.0 -> Warning
        (RUL_WARNING_THRESHOLD + 0.01, "Normal"),    # Just above boundary: 70.01 -> Normal
        (180.0, "Normal"),
    ],
)
def test_exact_rul_threshold_boundaries(rul, expected):
    assert classify_rul_level(rul) == expected
    res = assess_engine_risk(engine_id=7, cycle=100, predicted_rul=rul, sensor_indicators=None)
    assert res.risk_level == expected
    assert res.escalated_by_sensors is False
    assert len(res.reasons) >= 1


def test_sensor_driven_escalation_warning_and_critical():
    # High RUL (150) + single Warning sensor -> escalates Normal -> Warning.
    warn_res = assess_engine_risk(
        engine_id=5,
        cycle=40,
        predicted_rul=150.0,
        sensor_indicators=_make_indicator(max_abs_z=3.4, status="Warning", persist_count=1),
    )
    assert warn_res.rul_only_level == "Normal"
    assert warn_res.risk_level == "Warning"
    assert warn_res.escalated_by_sensors is True
    assert "HPC Outlet Temp" in warn_res.abnormal_sensor_names
    assert warn_res.primary_driver == "Sensor Anomaly"

    # High RUL (150) + persistent anomaly (3/5 cycles) -> escalates Normal -> Warning.
    pers_res = assess_engine_risk(
        engine_id=5,
        cycle=42,
        predicted_rul=150.0,
        sensor_indicators=_make_indicator(max_abs_z=2.0, status="Normal", persist_count=3),
    )
    assert pers_res.risk_level == "Warning"
    assert pers_res.escalated_by_sensors is True
    assert any("Persistent" in r for r in pers_res.reasons)

    # High RUL (150) + Severe sensor spike -> escalates Normal -> Critical.
    crit_res = assess_engine_risk(
        engine_id=5,
        cycle=45,
        predicted_rul=150.0,
        sensor_indicators=_make_indicator(max_abs_z=5.6, status="Severe", persist_count=1),
    )
    assert crit_res.rul_only_level == "Normal"
    assert crit_res.risk_level == "Critical"
    assert crit_res.escalated_by_sensors is True
    assert "immediate engineering review" in crit_res.alert_action.lower()


@pytest.mark.parametrize("subset", SUPPORTED_DATASETS)
def test_multiple_engines_and_early_mid_late_cycles(subset):
    data = load_dataset(subset)
    bundle = load_baseline_bundle(subset)

    for unit_id in bundle.test_engine_ids[:5]:
        eng = data.df[data.df["unit"] == unit_id]
        cycles = sorted(eng["cycle"].unique().tolist())
        probes = [cycles[0], cycles[len(cycles) // 2], cycles[-1]]
        for cyc in probes:
            snap = evaluate_snapshot(data, bundle, unit_id, current_cycle=cyc)
            assert snap.current_cycle == cyc
            assert snap.risk.risk_level in ("Normal", "Warning", "Critical")
            assert len(snap.risk.reasons) >= 1
            assert snap.risk.engine_id == unit_id
            assert snap.trajectory_df["cycle"].iloc[-1] == cyc


def test_real_injected_spike_escalates_on_fd001_and_fd002():
    for subset in ("FD001", "FD002"):
        data = load_dataset(subset)
        bundle = load_baseline_bundle(subset)
        unit_id = bundle.test_engine_ids[0]
        eng = data.df[data.df["unit"] == unit_id].sort_values("cycle").reset_index(drop=True)
        # Early healthy cycle.
        early_cyc = int(eng["cycle"].iloc[min(10, len(eng) - 1)])
        active_sensor = bundle.sensor_reference.active_sensors_[0]

        base_snap = evaluate_snapshot(data, bundle, unit_id, current_cycle=early_cyc)
        spiked_snap = evaluate_snapshot(
            data,
            bundle,
            unit_id,
            current_cycle=early_cyc,
            simulate_spike_sensor=active_sensor,
            simulate_spike_sigma=6.5,
        )
        assert spiked_snap.is_simulated_spike is True
        assert spiked_snap.risk.risk_level == "Critical"
        assert spiked_snap.sensor_indicators.has_severe_anomaly is True
        assert any(d.sensor == active_sensor for d in spiked_snap.sensor_indicators.severe_sensors)
        assert base_snap.risk.risk_level in ("Normal", "Warning", "Critical")


def test_constant_and_discrete_channels_excluded_cleanly():
    b1 = load_baseline_bundle("FD001")
    b2 = load_baseline_bundle("FD002")
    assert "sensor_1" in b1.sensor_reference.excluded_sensors_
    assert "sensor_5" in b1.sensor_reference.excluded_sensors_
    assert "sensor_16" in b2.sensor_reference.excluded_sensors_
    assert len(b2.sensor_reference.active_sensors_) >= len(b1.sensor_reference.active_sensors_)


def test_fleet_summary_covers_all_engines_and_multiple_risk_classes():
    data = load_dataset("FD001")
    bundle = load_baseline_bundle("FD001")
    fleet = evaluate_fleet_latest_risk(data.df, bundle)
    assert len(fleet) == data.diagnostics["engines"]
    assert set(fleet["risk_level"]).issubset({"Normal", "Warning", "Critical"})
    assert len(set(fleet["risk_level"])) >= 2
