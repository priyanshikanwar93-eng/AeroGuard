"""Tests for Task 2 — Two-Layer Sensor Anomaly Detection (Isolation Forest + attribution)."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.anomaly import ANOMALY_TYPES, inject_anomaly_scenario, load_anomaly_detector
from src.config import SUPPORTED_DATASETS
from src.data_loader import load_dataset
from src.rul_model import load_baseline_bundle


@pytest.mark.parametrize("subset", SUPPORTED_DATASETS)
def test_detector_loads_and_scores_unseen_engines(subset):
    det = load_anomaly_detector(subset)
    bundle = load_baseline_bundle(subset)
    df = load_dataset(subset).df

    test_unit = bundle.test_engine_ids[0]
    eng = df[df["unit"] == test_unit].sort_values("cycle").reset_index(drop=True)
    res = det.evaluate_engine_snapshot(eng)

    assert res.anomaly_type in ANOMALY_TYPES
    assert np.isfinite(res.multivariate_score)
    assert res.active_sensor_count == len(det.feature_sensors_)
    assert res.severity in ("None", "Moderate", "Severe")
    assert len(res.condition_summary) > 10


@pytest.mark.parametrize("subset", ("FD001", "FD002", "FD004"))
def test_injected_single_spike_names_exact_sensor(subset):
    det = load_anomaly_detector(subset)
    bundle = load_baseline_bundle(subset)
    df = load_dataset(subset).df
    eng = df[df["unit"] == bundle.test_engine_ids[0]].sort_values("cycle").head(25).reset_index(drop=True)

    target_sensor = det.feature_sensors_[0]
    spiked, desc = inject_anomaly_scenario(eng, det.sensor_reference, "spike", target_sensor, magnitude_sigma=6.5)
    assert "spike" in desc.lower()

    res = det.evaluate_engine_snapshot(spiked)
    assert res.anomaly_detected is True
    assert res.sensor_specific_flag is True
    assert res.severity == "Severe"
    assert any(d.sensor == target_sensor for d in res.severe_sensors)


def test_gradual_drift_triggers_persistent_anomaly():
    det = load_anomaly_detector("FD001")
    bundle = load_baseline_bundle("FD001")
    df = load_dataset("FD001").df
    eng = df[df["unit"] == bundle.test_engine_ids[0]].sort_values("cycle").head(30).reset_index(drop=True)

    target_sensor = det.feature_sensors_[1]
    drifted, desc = inject_anomaly_scenario(eng, det.sensor_reference, "gradual_drift", target_sensor, magnitude_sigma=5.5)
    assert "drift" in desc.lower()

    res = det.evaluate_engine_snapshot(drifted)
    assert res.anomaly_detected is True
    assert res.is_persistent is True
    assert res.persistence_count >= 3
    assert any(d.sensor == target_sensor for d in res.abnormal_sensors)


def test_multi_sensor_simultaneous_anomaly():
    det = load_anomaly_detector("FD002")
    bundle = load_baseline_bundle("FD002")
    df = load_dataset("FD002").df
    eng = df[df["unit"] == bundle.test_engine_ids[0]].sort_values("cycle").head(25).reset_index(drop=True)

    s1, s2 = det.feature_sensors_[0], det.feature_sensors_[1]
    faulted, _ = inject_anomaly_scenario(eng, det.sensor_reference, "multi_sensor", s1, magnitude_sigma=6.0)
    res = det.evaluate_engine_snapshot(faulted)

    flagged_ids = {d.sensor for d in res.abnormal_sensors}
    assert s1 in flagged_ids and s2 in flagged_ids
    assert res.global_multivariate_flag is True
    assert res.anomaly_type == "Both (Global + Sensor-Specific)"
    assert res.severity == "Severe"


def test_global_vs_sensor_distinction_helper_healthy_baseline_fp_bounded():
    det = load_anomaly_detector("FD001")
    bundle = load_baseline_bundle("FD001")
    df = load_dataset("FD001").df
    te = df[df["unit"].isin(bundle.test_engine_ids)].reset_index(drop=True)
    hmask = te["RUL"] >= det.sensor_reference.healthy_rul_cutoff_
    scored = det.score_frame(te.loc[hmask])
    # Healthy global IF false-positive rate should stay low (nominal ~2%, allow generous bound <= 10%).
    assert scored["is_global_anomaly"].mean() <= 0.10
