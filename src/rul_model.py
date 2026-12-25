"""Baseline & Improved RUL model bundle loading and strict-schema inference.

No silent heuristic fallback, no positional feature truncation/padding.
Missing artifacts or mismatched columns raise explicit ModelArtifactError.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from src.config import BASELINE_METADATA_PATH, MODELS_DIR
from src.features import CausalFeatureBuilder, build_baseline_features
from src.sensor_monitor import RegimeSensorReference

IMPROVED_METADATA_PATH = os.path.join(MODELS_DIR, "improved_metadata.json")


class ModelArtifactError(RuntimeError):
    """Raised when a required model bundle is missing, incompatible, or malformed."""


@dataclass
class BaselineModelBundle:
    subset: str
    model_version: str
    sklearn_version: str
    feature_columns: List[str]
    scaler: StandardScaler
    model: GradientBoostingRegressor
    sensor_reference: RegimeSensorReference
    train_engine_ids: List[int]
    test_engine_ids: List[int]
    metrics: Dict[str, float]
    leakage_audit_random_split: Dict[str, float]
    trained_at_utc: str


@dataclass
class ImprovedModelBundle:
    subset: str
    model_version: str
    algorithm: str
    sklearn_version: str
    feature_columns: List[str]
    feature_builder: CausalFeatureBuilder
    model: Any
    scaler: Any
    train_engine_ids: List[int]
    test_engine_ids: List[int]
    metrics: Dict[str, float]
    baseline_metrics: Dict[str, float]
    all_candidates: Dict[str, Dict[str, float]]
    top_features: List[Dict[str, object]]
    ref_p95_lifecycle: float
    trained_at_utc: str


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, R², and NASA PHM08 asymmetric score."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt  # positive = late/optimistic prediction (worse in aviation!)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    nasa_terms = np.where(
        err < 0,
        np.exp(np.clip(-err / 13.0, 0.0, 50.0)) - 1.0,
        np.exp(np.clip(err / 10.0, 0.0, 50.0)) - 1.0,
    )
    nasa_score = float(np.sum(nasa_terms))
    nasa_mean = float(np.mean(nasa_terms))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "nasa_score": round(nasa_score, 2),
        "nasa_mean": round(nasa_mean, 4),
    }


def bundle_path(subset: str, models_dir: str = MODELS_DIR) -> str:
    return os.path.join(models_dir, subset, "baseline_bundle.joblib")


def improved_bundle_path(subset: str, models_dir: str = MODELS_DIR) -> str:
    return os.path.join(models_dir, subset, "improved_bundle.joblib")


def load_baseline_bundle(subset: str, models_dir: str = MODELS_DIR) -> BaselineModelBundle:
    path = bundle_path(subset, models_dir=models_dir)
    if not os.path.isfile(path):
        raise ModelArtifactError(
            f"Model bundle not found for {subset} at {path}. "
            "Run `python scripts/train_baseline.py` to generate compatible artifacts."
        )
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise ModelArtifactError(
            f"Failed to load model bundle for {subset} from {path} "
            f"(installed scikit-learn={sklearn.__version__}): {exc}. "
            "Re-run `python scripts/train_baseline.py` in this environment."
        ) from exc

    if not isinstance(bundle, BaselineModelBundle):
        raise ModelArtifactError(f"Unexpected object in {path}: {type(bundle).__name__}")
    return bundle


def load_improved_bundle(subset: str, models_dir: str = MODELS_DIR) -> ImprovedModelBundle:
    path = improved_bundle_path(subset, models_dir=models_dir)
    if not os.path.isfile(path):
        raise ModelArtifactError(
            f"Improved model bundle not found for {subset} at {path}. "
            "Run `python scripts/train_models.py`."
        )
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise ModelArtifactError(
            f"Failed to load improved bundle for {subset} from {path}: {exc}"
        ) from exc
    if not isinstance(bundle, ImprovedModelBundle):
        raise ModelArtifactError(f"Unexpected object in {path}: {type(bundle).__name__}")
    return bundle


def load_baseline_metadata(metadata_path: str = BASELINE_METADATA_PATH) -> Dict[str, object]:
    if not os.path.isfile(metadata_path):
        raise ModelArtifactError(
            f"Baseline metadata not found at {metadata_path}. "
            "Run `python scripts/train_baseline.py`."
        )
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_improved_metadata(metadata_path: str = IMPROVED_METADATA_PATH) -> Dict[str, object]:
    if not os.path.isfile(metadata_path):
        raise ModelArtifactError(
            f"Improved metadata not found at {metadata_path}. "
            "Run `python scripts/train_models.py`."
        )
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_rul_series(bundle: BaselineModelBundle, df: pd.DataFrame) -> np.ndarray:
    """Predict RUL using baseline-gbr-v1.0 with strict feature order validation."""
    feats = build_baseline_features(df)
    missing = [c for c in bundle.feature_columns if c not in feats.columns]
    if missing:
        raise ModelArtifactError(
            f"Inference feature mismatch for {bundle.subset}; missing {missing}."
        )
    X = feats.loc[:, bundle.feature_columns].to_numpy(dtype=float)
    X_scaled = bundle.scaler.transform(X)
    preds = bundle.model.predict(X_scaled)
    return np.maximum(0.0, np.asarray(preds, dtype=float))


def predict_improved_rul_series(bundle: ImprovedModelBundle, df: pd.DataFrame) -> np.ndarray:
    """Predict RUL using improved causal multi-sensor bundle with strict feature order."""
    feats = bundle.feature_builder.transform(df)
    missing = [c for c in bundle.feature_columns if c not in feats.columns]
    if missing:
        raise ModelArtifactError(
            f"Improved inference feature mismatch for {bundle.subset}; missing {missing}."
        )
    X = feats.loc[:, bundle.feature_columns].to_numpy(dtype=float)
    if bundle.scaler is not None:
        X = bundle.scaler.transform(X)
    preds = bundle.model.predict(X)
    return np.maximum(0.0, np.asarray(preds, dtype=float))
