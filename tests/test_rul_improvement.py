"""Tests for Task 3 — RUL Prediction Improvement (causality, leakage & benchmarks)."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import SUPPORTED_DATASETS
from src.data_loader import load_dataset
from src.rul_model import (
    load_baseline_bundle,
    load_improved_bundle,
    predict_improved_rul_series,
)


@pytest.mark.parametrize("subset", SUPPORTED_DATASETS)
def test_improved_bundle_shares_exact_split_and_zero_leakage(subset):
    base = load_baseline_bundle(subset)
    imp = load_improved_bundle(subset)

    assert imp.train_engine_ids == base.train_engine_ids
    assert imp.test_engine_ids == base.test_engine_ids
    assert not (set(imp.train_engine_ids) & set(imp.test_engine_ids))
    assert "RUL" not in imp.feature_columns
    assert "unit" not in imp.feature_columns
    assert len(imp.feature_columns) > len(base.feature_columns)
    assert imp.metrics["rmse"] <= base.metrics["rmse"]


@pytest.mark.parametrize("subset", SUPPORTED_DATASETS)
def test_improved_predictions_strictly_causal_and_finite(subset):
    imp = load_improved_bundle(subset)
    df = load_dataset(subset).df
    test_unit = imp.test_engine_ids[0]
    eng_df = df[df["unit"] == test_unit].drop(columns=["RUL"]).reset_index(drop=True)

    full_preds = predict_improved_rul_series(imp, eng_df)
    assert len(full_preds) == len(eng_df)
    assert np.isfinite(full_preds).all()
    assert (full_preds >= 0).all()

    cut = min(22, len(eng_df) - 2)
    prefix_preds = predict_improved_rul_series(imp, eng_df.iloc[: cut + 1].copy())
    np.testing.assert_allclose(prefix_preds, full_preds[: cut + 1], rtol=0.0, atol=1e-10)

    mutated = eng_df.copy()
    mutated.loc[cut + 1 :, "sensor_3"] = 50000.0
    mut_preds = predict_improved_rul_series(imp, mutated)
    np.testing.assert_allclose(mut_preds[: cut + 1], full_preds[: cut + 1], rtol=0.0, atol=1e-10)


def test_improved_short_engine_history_1_and_2_rows():
    imp = load_improved_bundle("FD001")
    df = load_dataset("FD001").df
    eng = df[df["unit"] == imp.test_engine_ids[0]].drop(columns=["RUL"]).reset_index(drop=True)

    p1 = predict_improved_rul_series(imp, eng.iloc[:1])
    p2 = predict_improved_rul_series(imp, eng.iloc[:2])
    assert len(p1) == 1 and np.isfinite(p1[0]) and p1[0] >= 0
    assert len(p2) == 2 and np.isfinite(p2).all() and (p2 >= 0).all()
