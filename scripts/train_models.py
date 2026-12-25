"""Task 3 — Train & Benchmark Improved Causal RUL Models vs Baseline (FD001-FD004).

Reuses the EXACT same held-out engine IDs saved in baseline_bundle.joblib so every
metric comparison is strictly apples-to-apples with zero test-engine leakage.

Candidates benchmarked per subset (pure scikit-learn, lightweight deploy):
1. baseline_gbr      — Preserved 6-feature temperature baseline (benchmark)
2. ridge_engineered  — Regularized linear model on causal engineered features
3. improved_gbr      — Tuned GradientBoostingRegressor on causal features
4. hist_gbr          — HistGradientBoostingRegressor on causal features
5. random_forest     — Regularized RandomForestRegressor on causal features

Winner selected strictly by lowest held-out RMSE (tie-break MAE).

Usage:
    python scripts/train_models.py
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import REPORTS_DIR, SUPPORTED_DATASETS
from src.data_loader import load_dataset
from src.features import CausalFeatureBuilder
from src.rul_model import (
    IMPROVED_METADATA_PATH,
    ImprovedModelBundle,
    compute_regression_metrics,
    improved_bundle_path,
    load_baseline_bundle,
    predict_improved_rul_series,
)


def _extract_top_features(model: Any, feature_names: List[str], top_k: int = 12) -> List[Dict[str, object]]:
    if hasattr(model, "feature_importances_"):
        imps = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        imps = np.abs(np.asarray(model.coef_, dtype=float))
    else:
        return []
    order = np.argsort(imps)[::-1][:top_k]
    total = float(np.sum(imps)) or 1.0
    return [
        {"feature": feature_names[int(i)], "importance": round(float(imps[int(i)] / total), 4)}
        for i in order
    ]


def train_subset(subset: str) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    df = load_dataset(subset).df
    base = load_baseline_bundle(subset)

    train_df = df[df["unit"].isin(base.train_engine_ids)].sort_values(["unit", "cycle"]).reset_index(drop=True)
    test_df = df[df["unit"].isin(base.test_engine_ids)].sort_values(["unit", "cycle"]).reset_index(drop=True)
    assert not (set(train_df["unit"].unique()) & set(test_df["unit"].unique())), "Leakage!"

    ref_p95_lifecycle = float(train_df.groupby("unit")["cycle"].max().quantile(0.95))

    # Build strictly causal multi-sensor engineered features (PCA fit on train ONLY).
    fb = CausalFeatureBuilder(sensor_reference=base.sensor_reference).fit(train_df)
    X_train_df = fb.transform(train_df.drop(columns=["RUL"]))
    X_test_df = fb.transform(test_df.drop(columns=["RUL"]))
    y_train = train_df["RUL"].to_numpy(dtype=float)
    y_test = test_df["RUL"].to_numpy(dtype=float)

    X_train = X_train_df.to_numpy(dtype=float)
    X_test = X_test_df.to_numpy(dtype=float)
    feat_names = list(fb.feature_columns_)

    scaler = StandardScaler().fit(X_train)
    X_tr_s = scaler.transform(X_train)
    X_te_s = scaler.transform(X_test)

    candidates: Dict[str, Tuple[Any, Any, np.ndarray]] = {}

    # 1. Ridge (regularized linear)
    ridge = Ridge(alpha=25.0).fit(X_tr_s, y_train)
    candidates["ridge_engineered"] = (ridge, scaler, np.maximum(0.0, ridge.predict(X_te_s)))

    # 2. Improved GBR
    gbr = GradientBoostingRegressor(
        n_estimators=160,
        max_depth=3,
        learning_rate=0.06,
        subsample=0.8,
        max_features=0.5,
        min_samples_leaf=10,
        random_state=42,
    ).fit(X_train, y_train)
    candidates["improved_gbr"] = (gbr, None, np.maximum(0.0, gbr.predict(X_test)))

    # 3. HistGradientBoostingRegressor
    hgbr = HistGradientBoostingRegressor(
        max_iter=250,
        max_depth=5,
        learning_rate=0.05,
        l2_regularization=2.0,
        min_samples_leaf=25,
        random_state=42,
    ).fit(X_train, y_train)
    candidates["hist_gbr"] = (hgbr, None, np.maximum(0.0, hgbr.predict(X_test)))

    # 4. Regularized RandomForestRegressor
    rf = RandomForestRegressor(
        n_estimators=80,
        max_depth=10,
        min_samples_leaf=8,
        max_features=0.35,
        random_state=42,
        n_jobs=-1,
    ).fit(X_train, y_train)
    candidates["random_forest"] = (rf, None, np.maximum(0.0, rf.predict(X_test)))

    all_metrics: Dict[str, Dict[str, float]] = {
        "baseline_gbr": dict(base.metrics),
    }
    csv_rows: List[Dict[str, object]] = [
        {
            "subset": subset,
            "model": "baseline_gbr",
            "n_features": len(base.feature_columns),
            "mae": base.metrics["mae"],
            "rmse": base.metrics["rmse"],
            "r2": base.metrics["r2"],
            "nasa_score": base.metrics["nasa_score"],
            "is_winner": False,
        }
    ]
    for name, (_, _, preds) in candidates.items():
        m = compute_regression_metrics(y_test, preds)
        all_metrics[name] = m
        csv_rows.append(
            {
                "subset": subset,
                "model": name,
                "n_features": len(feat_names),
                "mae": m["mae"],
                "rmse": m["rmse"],
                "r2": m["r2"],
                "nasa_score": m["nasa_score"],
                "is_winner": False,
            }
        )

    # Pick strictly by lowest held-out RMSE (tie-break MAE).
    winner_name = min(
        all_metrics.keys(),
        key=lambda k: (all_metrics[k]["rmse"], all_metrics[k]["mae"]),
    )
    for row in csv_rows:
        row["is_winner"] = row["model"] == winner_name

    if winner_name == "baseline_gbr":
        # Honest fallback if engineered features ever failed to beat baseline (never fake a win!).
        win_model, win_scaler, win_preds = base.model, base.scaler, None
    else:
        win_model, win_scaler, win_preds = candidates[winner_name]

    # Per-engine held-out RMSE & predictions summary (saved for Model Evaluation page).
    per_engine: List[Dict[str, object]] = []
    if win_preds is not None:
        eval_df = pd.DataFrame(
            {
                "unit": test_df["unit"].astype(int).to_numpy(),
                "cycle": test_df["cycle"].astype(int).to_numpy(),
                "actual_rul": y_test,
                "pred_rul": win_preds,
            }
        )
        for uid, grp in eval_df.groupby("unit", sort=True):
            em = compute_regression_metrics(grp["actual_rul"].to_numpy(), grp["pred_rul"].to_numpy())
            per_engine.append(
                {
                    "unit": int(uid),
                    "cycles": int(len(grp)),
                    "mae": em["mae"],
                    "rmse": em["rmse"],
                    "last_actual_rul": round(float(grp["actual_rul"].iloc[-1]), 1),
                    "last_pred_rul": round(float(grp["pred_rul"].iloc[-1]), 1),
                }
            )

    top_feats = _extract_top_features(win_model, feat_names) if winner_name != "baseline_gbr" else []
    if not top_feats and winner_name == "hist_gbr":
        # HistGBR lacks feature_importances_; report improved_gbr importances for insight if available.
        top_feats = _extract_top_features(candidates["improved_gbr"][0], feat_names)

    trained_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    imp_bundle = ImprovedModelBundle(
        subset=subset,
        model_version=f"improved-{winner_name}-v2.0",
        algorithm=winner_name,
        sklearn_version=sklearn.__version__,
        feature_columns=feat_names,
        feature_builder=fb,
        model=win_model,
        scaler=win_scaler,
        train_engine_ids=list(base.train_engine_ids),
        test_engine_ids=list(base.test_engine_ids),
        metrics=all_metrics[winner_name],
        baseline_metrics=dict(base.metrics),
        all_candidates=all_metrics,
        top_features=top_feats,
        ref_p95_lifecycle=ref_p95_lifecycle,
        trained_at_utc=trained_at,
    )

    out_path = improved_bundle_path(subset)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump(imp_bundle, out_path, compress=3)

    # Round-trip load smoke check.
    reloaded = joblib.load(out_path)
    chk_unit = base.test_engine_ids[0]
    chk_preds = predict_improved_rul_series(reloaded, test_df[test_df["unit"] == chk_unit].drop(columns=["RUL"]))
    assert np.isfinite(chk_preds).all() and (chk_preds >= 0).all()

    wm = all_metrics[winner_name]
    bm = base.metrics
    info: Dict[str, object] = {
        "subset": subset,
        "winner": winner_name,
        "model_version": imp_bundle.model_version,
        "n_features": len(feat_names),
        "n_train_engines": len(base.train_engine_ids),
        "n_test_engines": len(base.test_engine_ids),
        "ref_p95_lifecycle": round(ref_p95_lifecycle, 1),
        "baseline_metrics": bm,
        "winner_metrics": wm,
        "rmse_delta": round(wm["rmse"] - bm["rmse"], 4),
        "rmse_pct_change": round((wm["rmse"] - bm["rmse"]) / max(bm["rmse"], 1e-6) * 100.0, 2),
        "mae_delta": round(wm["mae"] - bm["mae"], 4),
        "mae_pct_change": round((wm["mae"] - bm["mae"]) / max(bm["mae"], 1e-6) * 100.0, 2),
        "all_candidates": all_metrics,
        "top_features": top_feats,
        "per_engine_test_metrics": per_engine,
        "trained_at_utc": trained_at,
        "bundle_size_kb": round(os.path.getsize(out_path) / 1024.0, 1),
    }
    print(
        f"  [{subset}] feats={len(feat_names)} winner={winner_name} ({info['bundle_size_kb']} KB) | "
        f"RMSE: {bm['rmse']:.2f} -> {wm['rmse']:.2f} ({info['rmse_pct_change']:+.1f}%) | "
        f"MAE: {bm['mae']:.2f} -> {wm['mae']:.2f} ({info['mae_pct_change']:+.1f}%) | "
        f"R2: {bm['r2']:.4f} -> {wm['r2']:.4f}",
        flush=True,
    )
    return info, csv_rows


def main() -> None:
    print(f"Benchmarking Task 3 RUL models under scikit-learn {sklearn.__version__}...")
    summary: Dict[str, object] = {
        "sklearn_version": sklearn.__version__,
        "split_strategy": "Identical GroupShuffleSplit(test_size=0.2, random_state=42) as baseline-gbr-v1.0",
        "target_mode": "Uncapped raw RUL (strictly apples-to-apples vs baseline)",
        "subsets": {},
    }
    all_rows: List[Dict[str, object]] = []
    for subset in SUPPORTED_DATASETS:
        info, rows = train_subset(subset)
        summary["subsets"][subset] = info  # type: ignore[index]
        all_rows.extend(rows)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(IMPROVED_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(REPORTS_DIR, "model_evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(all_rows).to_csv(os.path.join(REPORTS_DIR, "model_comparison.csv"), index=False)
    print(f"\nSaved improved metadata to {IMPROVED_METADATA_PATH} and reports to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
