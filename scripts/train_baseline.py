"""Reproducibly train AeroGuard baseline GBR models & regime-aware sensor references.

Fixes the baseline repository's three major ML issues:
1. Retrains under current scikit-learn so artifacts unpickle cleanly (no `_loss` crash).
2. Uses strict engine-grouped splits (GroupShuffleSplit) so the same engine NEVER
   appears in both train and test. Also logs the naive random row-split score in
   reports/ solely as an audit comparison proving leakage inflation.
3. Saves exact feature column names, scaler, metrics, and regime-aware median/MAD
   sensor baselines (fitted only on healthy-reference training rows).

Usage:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --verify-only
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from typing import Dict, List

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import (
    BASELINE_FEATURE_COLUMNS,
    BASELINE_METADATA_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    SPLIT_RANDOM_STATE,
    SPLIT_TEST_SIZE,
    SUBSET_REGIME_COUNT,
    SUPPORTED_DATASETS,
)
from src.data_loader import load_dataset, split_features_target
from src.features import build_baseline_features
from src.rul_model import (
    BaselineModelBundle,
    bundle_path,
    compute_regression_metrics,
    load_baseline_bundle,
    predict_rul_series,
)
from src.sensor_monitor import RegimeSensorReference


def train_subset(subset: str) -> Dict[str, object]:
    bundle_data = load_dataset(subset)
    df = bundle_data.df

    # 1. Strict held-out engine split (zero leakage across engines/rolling windows).
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=SPLIT_TEST_SIZE, random_state=SPLIT_RANDOM_STATE
    )
    train_idx, test_idx = next(splitter.split(df, groups=df["unit"]))
    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    test_df = df.iloc[test_idx].copy().reset_index(drop=True)

    train_engines = sorted(train_df["unit"].unique().astype(int).tolist())
    test_engines = sorted(test_df["unit"].unique().astype(int).tolist())
    assert not (set(train_engines) & set(test_engines)), "Engine leakage detected!"

    # Build causal features strictly separately inside train and test splits.
    X_train_all, y_train = split_features_target(train_df)
    X_test_all, y_test = split_features_target(test_df)
    assert y_train is not None and y_test is not None

    X_train = build_baseline_features(X_train_all)
    X_test = build_baseline_features(X_test_all)

    scaler = StandardScaler().fit(X_train.to_numpy(dtype=float))
    model = GradientBoostingRegressor(random_state=SPLIT_RANDOM_STATE)
    model.fit(scaler.transform(X_train.to_numpy(dtype=float)), y_train.to_numpy(dtype=float))

    preds_test = model.predict(scaler.transform(X_test.to_numpy(dtype=float)))
    preds_test = preds_test.clip(min=0.0)
    held_out_metrics = compute_regression_metrics(y_test.to_numpy(dtype=float), preds_test)

    # 2. Audit comparison ONLY: naive random row-split (like original notebook.ipynb)
    #    to honestly quantify how row-level splitting inflates baseline metrics.
    X_full_all, y_full = split_features_target(df)
    X_full = build_baseline_features(X_full_all)
    assert y_full is not None
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
        X_full.to_numpy(dtype=float),
        y_full.to_numpy(dtype=float),
        test_size=SPLIT_TEST_SIZE,
        random_state=SPLIT_RANDOM_STATE,
    )
    sc_r = StandardScaler().fit(Xr_tr)
    m_r = GradientBoostingRegressor(random_state=SPLIT_RANDOM_STATE)
    m_r.fit(sc_r.transform(Xr_tr), yr_tr)
    random_split_metrics = compute_regression_metrics(yr_te, m_r.predict(sc_r.transform(Xr_te)).clip(min=0.0))

    # 3. Fit operating-regime-aware robust sensor reference on training engines ONLY.
    sensor_ref = RegimeSensorReference(
        n_regimes=SUBSET_REGIME_COUNT[subset],
        random_state=SPLIT_RANDOM_STATE,
    ).fit(train_df)

    # Check false-positive rate on healthy held-out test rows (diagnostic transparency).
    z_test, _ = sensor_ref.score_frame(test_df)
    healthy_test_mask = test_df["RUL"] >= sensor_ref.healthy_rul_cutoff_
    if int(healthy_test_mask.sum()) > 0 and not z_test.empty:
        row_max_z = z_test.loc[healthy_test_mask].abs().max(axis=1)
        healthy_any_sensor_fp_pct = round(float((row_max_z >= sensor_ref.z_warn).mean() * 100.0), 2)
        healthy_severe_fp_pct = round(float((row_max_z >= sensor_ref.z_severe).mean() * 100.0), 2)
    else:
        healthy_any_sensor_fp_pct = 0.0
        healthy_severe_fp_pct = 0.0

    trained_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    model_bundle = BaselineModelBundle(
        subset=subset,
        model_version="baseline-gbr-v1.0",
        sklearn_version=sklearn.__version__,
        feature_columns=list(BASELINE_FEATURE_COLUMNS),
        scaler=scaler,
        model=model,
        sensor_reference=sensor_ref,
        train_engine_ids=train_engines,
        test_engine_ids=test_engines,
        metrics=held_out_metrics,
        leakage_audit_random_split=random_split_metrics,
        trained_at_utc=trained_at,
    )

    out_path = bundle_path(subset)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump(model_bundle, out_path, compress=3)

    return {
        "subset": subset,
        "model_version": model_bundle.model_version,
        "sklearn_version": sklearn.__version__,
        "n_train_rows": int(len(train_df)),
        "n_test_rows": int(len(test_df)),
        "n_train_engines": len(train_engines),
        "n_test_engines": len(test_engines),
        "regimes": SUBSET_REGIME_COUNT[subset],
        "active_sensors": len(sensor_ref.active_sensors_),
        "excluded_sensors": sensor_ref.excluded_sensors_,
        "healthy_rul_cutoff": round(sensor_ref.healthy_rul_cutoff_, 2),
        "healthy_ref_rows": sensor_ref.healthy_row_count_,
        "healthy_test_warn_flag_pct": healthy_any_sensor_fp_pct,
        "healthy_test_severe_flag_pct": healthy_severe_fp_pct,
        "held_out_engine_split": held_out_metrics,
        "naive_random_row_split_audit": random_split_metrics,
        "diagnostics": bundle_data.diagnostics,
        "trained_at_utc": trained_at,
    }


def verify_all() -> None:
    print(f"Verifying baseline bundles under scikit-learn {sklearn.__version__}...")
    for subset in SUPPORTED_DATASETS:
        bundle = load_baseline_bundle(subset)
        data = load_dataset(subset).df
        first_test_unit = bundle.test_engine_ids[0]
        sample = data[data["unit"] == first_test_unit].drop(columns=["RUL"])
        preds = predict_rul_series(bundle, sample)
        assert len(preds) == len(sample), f"{subset}: prediction count mismatch"
        assert (preds >= 0).all(), f"{subset}: negative RUL predicted"
        print(
            f"  [OK] {subset}: version={bundle.model_version} "
            f"MAE={bundle.metrics['mae']:.2f} RMSE={bundle.metrics['rmse']:.2f} "
            f"R2={bundle.metrics['r2']:.4f} "
            f"sample_unit={first_test_unit} pred_last={preds[-1]:.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AeroGuard baseline GBR bundles.")
    parser.add_argument("--verify-only", action="store_true", help="Only load and smoke-test saved bundles.")
    args = parser.parse_args()

    if args.verify_only:
        verify_all()
        return

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    summary: Dict[str, object] = {
        "sklearn_version": sklearn.__version__,
        "split_strategy": f"GroupShuffleSplit(test_size={SPLIT_TEST_SIZE}, random_state={SPLIT_RANDOM_STATE})",
        "feature_columns": list(BASELINE_FEATURE_COLUMNS),
        "subsets": {},
    }
    csv_rows: List[Dict[str, object]] = []

    print(f"Training baseline bundles under scikit-learn {sklearn.__version__}...")
    for subset in SUPPORTED_DATASETS:
        info = train_subset(subset)
        summary["subsets"][subset] = info  # type: ignore[index]
        m = info["held_out_engine_split"]
        rm = info["naive_random_row_split_audit"]
        print(
            f"  [{subset}] engines={info['n_train_engines']}/{info['n_test_engines']} "
            f"regimes={info['regimes']} active_sensors={info['active_sensors']} | "
            f"Held-out MAE={m['mae']:.2f} RMSE={m['rmse']:.2f} R2={m['r2']:.4f} | "
            f"(Naive random-split MAE={rm['mae']:.2f} RMSE={rm['rmse']:.2f} R2={rm['r2']:.4f}) | "
            f"healthy_warn_pct={info['healthy_test_warn_flag_pct']}%"
        )
        csv_rows.append(
            {
                "subset": subset,
                "model_version": info["model_version"],
                "n_train_engines": info["n_train_engines"],
                "n_test_engines": info["n_test_engines"],
                "regimes": info["regimes"],
                "active_sensors": info["active_sensors"],
                "held_out_mae": m["mae"],  # type: ignore[index]
                "held_out_rmse": m["rmse"],  # type: ignore[index]
                "held_out_r2": m["r2"],  # type: ignore[index]
                "held_out_nasa_score": m["nasa_score"],  # type: ignore[index]
                "random_split_mae_audit": rm["mae"],  # type: ignore[index]
                "random_split_rmse_audit": rm["rmse"],  # type: ignore[index]
                "random_split_r2_audit": rm["r2"],  # type: ignore[index]
            }
        )

    with open(BASELINE_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(REPORTS_DIR, "baseline_evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(csv_rows).to_csv(os.path.join(REPORTS_DIR, "baseline_comparison.csv"), index=False)

    verify_all()
    print(f"\nSaved metadata to {BASELINE_METADATA_PATH} and reports to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
