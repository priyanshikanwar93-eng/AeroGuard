"""Tests for baseline GBR bundles, causality, strict feature ordering, and zero leakage."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import BASELINE_FEATURE_COLUMNS, SUPPORTED_DATASETS
from src.data_loader import load_dataset
from src.features import build_baseline_features
from src.rul_model import ModelArtifactError, load_baseline_bundle, predict_rul_series


@pytest.mark.parametrize("subset", SUPPORTED_DATASETS)
def test_bundle_loads_with_zero_engine_overlap(subset):
    bundle = load_baseline_bundle(subset)
    assert bundle.feature_columns == list(BASELINE_FEATURE_COLUMNS)
    assert len(bundle.train_engine_ids) > 0
    assert len(bundle.test_engine_ids) > 0
    assert not (set(bundle.train_engine_ids) & set(bundle.test_engine_ids))
    assert np.isfinite(bundle.metrics["mae"])
    assert np.isfinite(bundle.metrics["rmse"])
    assert bundle.metrics["mae"] > 0


@pytest.mark.parametrize("subset", SUPPORTED_DATASETS)
def test_predictions_finite_non_negative_and_strictly_causal(subset):
    bundle = load_baseline_bundle(subset)
    df = load_dataset(subset).df
    test_unit = bundle.test_engine_ids[0]
    eng_df = df[df["unit"] == test_unit].drop(columns=["RUL"]).reset_index(drop=True)

    full_preds = predict_rul_series(bundle, eng_df)
    assert len(full_preds) == len(eng_df)
    assert np.isfinite(full_preds).all()
    assert (full_preds >= 0).all()

    # Causality invariant: truncating future rows OR mutating future rows must NOT
    # change the prediction at cycle cut_idx.
    cut_idx = min(20, len(eng_df) - 2)
    prefix_preds = predict_rul_series(bundle, eng_df.iloc[: cut_idx + 1].copy())
    np.testing.assert_allclose(prefix_preds, full_preds[: cut_idx + 1], rtol=0.0, atol=1e-12)

    mutated = eng_df.copy()
    mutated.loc[cut_idx + 1 :, "sensor_3"] = 99999.0
    mutated_preds = predict_rul_series(bundle, mutated)
    np.testing.assert_allclose(mutated_preds[: cut_idx + 1], full_preds[: cut_idx + 1], rtol=0.0, atol=1e-12)


def test_short_engine_history_1_and_2_rows():
    bundle = load_baseline_bundle("FD001")
    df = load_dataset("FD001").df
    eng = df[df["unit"] == bundle.test_engine_ids[0]].drop(columns=["RUL"]).reset_index(drop=True)

    p1 = predict_rul_series(bundle, eng.iloc[:1])
    p2 = predict_rul_series(bundle, eng.iloc[:2])
    assert len(p1) == 1 and np.isfinite(p1[0]) and p1[0] >= 0
    assert len(p2) == 2 and np.isfinite(p2).all() and (p2 >= 0).all()


def test_build_baseline_features_ignores_rul_column():
    df = load_dataset("FD001").df.head(50)
    f_with = build_baseline_features(df)
    f_without = build_baseline_features(df.drop(columns=["RUL"]))
    assert list(f_with.columns) == list(BASELINE_FEATURE_COLUMNS)
    assert f_with.equals(f_without)


def test_missing_artifact_raises_explicit_error(tmp_path):
    with pytest.raises(ModelArtifactError, match="Model bundle not found"):
        load_baseline_bundle("FD001", models_dir=str(tmp_path))
