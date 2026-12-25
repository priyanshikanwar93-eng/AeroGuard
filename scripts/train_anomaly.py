"""Train Task 2 Isolation Forest anomaly detectors per AeroGuard subset (FD001-FD004).

Uses the exact same held-out engine split and healthy-reference RegimeSensorReference
saved by scripts/train_baseline.py — zero test-engine leakage.

Usage:
    python scripts/train_anomaly.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict

import joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.anomaly import MultivariateAnomalyDetector, anomaly_bundle_path
from src.config import REPORTS_DIR, SUPPORTED_DATASETS
from src.data_loader import load_dataset
from src.rul_model import load_baseline_bundle


def main() -> None:
    report: Dict[str, object] = {}
    print("Training Task 2 Isolation Forest detectors...")
    for subset in SUPPORTED_DATASETS:
        df = load_dataset(subset).df
        bundle = load_baseline_bundle(subset)
        train_df = df[df["unit"].isin(bundle.train_engine_ids)].reset_index(drop=True)
        test_df = df[df["unit"].isin(bundle.test_engine_ids)].reset_index(drop=True)

        detector = MultivariateAnomalyDetector(
            sensor_reference=bundle.sensor_reference,
            contamination=0.02,
            n_estimators=200,
            random_state=42,
            threshold_quantile=0.98,
        ).fit(train_df)

        out_path = anomaly_bundle_path(subset)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        joblib.dump(detector, out_path, compress=3)

        # Evaluate false-positive rate on healthy held-out test rows vs detection rate on late rows (RUL <= 30).
        scored_te = detector.score_frame(test_df)
        h_mask = test_df["RUL"] >= bundle.sensor_reference.healthy_rul_cutoff_
        late_mask = test_df["RUL"] <= 30.0
        h_global_fp = round(float(scored_te.loc[h_mask, "is_global_anomaly"].mean() * 100.0), 2) if int(h_mask.sum()) else 0.0
        h_any_fp = round(float(scored_te.loc[h_mask, "is_any_anomaly"].mean() * 100.0), 2) if int(h_mask.sum()) else 0.0
        late_any_det = round(float(scored_te.loc[late_mask, "is_any_anomaly"].mean() * 100.0), 2) if int(late_mask.sum()) else 0.0
        late_global_det = round(float(scored_te.loc[late_mask, "is_global_anomaly"].mean() * 100.0), 2) if int(late_mask.sum()) else 0.0

        info = {
            "subset": subset,
            "active_sensors": len(detector.feature_sensors_),
            "excluded_sensors": detector.sensor_reference.excluded_sensors_,
            "healthy_ref_rows": detector.healthy_ref_rows_,
            "if_threshold": round(detector.score_threshold_, 4),
            "if_severe_threshold": round(detector.severe_score_threshold_, 4),
            "healthy_test_rows": int(h_mask.sum()),
            "healthy_test_global_fp_pct": h_global_fp,
            "healthy_test_any_fp_pct": h_any_fp,
            "late_test_rows_rul_le_30": int(late_mask.sum()),
            "late_test_global_detect_pct": late_global_det,
            "late_test_any_detect_pct": late_any_det,
        }
        report[subset] = info
        print(
            f"  [{subset}] active={info['active_sensors']} thr={info['if_threshold']:.4f} | "
            f"Healthy FP: global={h_global_fp}% any={h_any_fp}% | "
            f"Late (RUL<=30) detect: global={late_global_det}% any={late_any_det}% (n={info['late_test_rows_rul_le_30']})"
        )

    os.makedirs(REPORTS_DIR, exist_ok=True)
    rep_path = os.path.join(REPORTS_DIR, "anomaly_evaluation.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved anomaly evaluation report to {rep_path}")


if __name__ == "__main__":
    main()
