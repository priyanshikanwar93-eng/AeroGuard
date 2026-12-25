"""End-to-end integration test verifying unified single-snapshot consistency across all 6 tasks."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.anomaly import load_anomaly_detector
from src.config import SUPPORTED_DATASETS
from src.data_loader import load_dataset
from src.health import HEALTH_COLORS
from src.maintenance import MAINTENANCE_ACTIONS
from src.pipeline import evaluate_snapshot
from src.rul_model import load_baseline_bundle, load_improved_bundle


@pytest.mark.parametrize("subset", SUPPORTED_DATASETS)
def test_unified_snapshot_synchronizes_all_six_tasks(subset):
    data = load_dataset(subset)
    base = load_baseline_bundle(subset)
    imp = load_improved_bundle(subset)
    det = load_anomaly_detector(subset)

    unit_id = imp.test_engine_ids[0]
    eng = data.df[data.df["unit"] == unit_id].sort_values("cycle")
    mid_cycle = int(eng["cycle"].iloc[len(eng) // 2])

    snap = evaluate_snapshot(
        bundle_data=data,
        model_bundle=base,
        engine_id=unit_id,
        current_cycle=mid_cycle,
        anomaly_detector=det,
        improved_bundle=imp,
        use_improved_model=True,
    )

    # Single-snapshot invariant: every task agrees on exact engine & cycle & RUL.
    assert snap.engine_id == unit_id
    assert snap.current_cycle == mid_cycle
    assert snap.risk.engine_id == unit_id
    assert snap.risk.cycle == mid_cycle
    assert snap.maintenance.engine_id == unit_id
    assert snap.maintenance.cycle == mid_cycle
    assert snap.risk.predicted_rul == pytest.approx(snap.predicted_rul)
    assert snap.trajectory_df["cycle"].iloc[-1] == mid_cycle

    # Bounds and valid enum checks.
    assert np.isfinite(snap.predicted_rul) and snap.predicted_rul >= 0
    assert 0.0 <= snap.health.score <= 100.0
    assert snap.health.category in HEALTH_COLORS
    assert snap.risk.risk_level in ("Normal", "Warning", "Critical")
    assert snap.anomaly is not None and snap.anomaly.anomaly_type
    assert snap.maintenance.action in MAINTENANCE_ACTIONS
    assert snap.active_model_version == imp.model_version


def test_end_to_end_spike_triggers_conflicting_signal_engineering_review():
    data = load_dataset("FD001")
    base = load_baseline_bundle("FD001")
    imp = load_improved_bundle("FD001")
    det = load_anomaly_detector("FD001")

    # Engine #01 at cycle 15 is healthy with high RUL.
    snap = evaluate_snapshot(
        bundle_data=data,
        model_bundle=base,
        engine_id=1,
        current_cycle=15,
        anomaly_detector=det,
        improved_bundle=imp,
        use_improved_model=True,
        simulate_spike_sensor="sensor_3",
        simulate_spike_sigma=6.5,
        simulate_scenario="spike",
    )
    assert snap.is_simulated_spike is True
    assert snap.predicted_rul > 70.0
    assert snap.anomaly is not None and len(snap.anomaly.severe_sensors) >= 1
    assert snap.risk.risk_level == "Critical"
    assert snap.maintenance.action == "Immediate engineering review"
    assert snap.maintenance.conflicting_signal is True
