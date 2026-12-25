"""Tests for validated AeroGuard CSV loading and schema enforcement."""

import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import EXPECTED_RAW_COLUMNS, SUPPORTED_DATASETS
from src.data_loader import SchemaValidationError, load_dataset, split_features_target, validate_and_canonicalize


@pytest.mark.parametrize("subset", SUPPORTED_DATASETS)
def test_all_datasets_load_and_pass_integrity(subset):
    bundle = load_dataset(subset)
    df = bundle.df
    diag = bundle.diagnostics

    assert not df.empty
    assert "RUL" in df.columns
    assert "unit" in df.columns
    assert "cycle" in df.columns
    assert diag["nulls"] == 0
    assert diag["duplicates"] == 0
    assert diag["starts_at_cycle_1"] is True
    assert diag["cycles_contiguous"] is True
    assert diag["rul_decrements_by_1"] is True

    # Ensure deterministic sort order per engine.
    for _, grp in df.groupby("unit"):
        assert grp["cycle"].is_monotonic_increasing


def test_split_features_target_excludes_rul():
    bundle = load_dataset("FD001")
    X, y = split_features_target(bundle.df)
    assert "RUL" not in X.columns
    assert y is not None
    assert len(X) == len(y) == len(bundle.df)


def test_missing_column_raises_explicit_error():
    bundle = load_dataset("FD001")
    bad = pd.read_csv(bundle.file_path).drop(columns=["RUL"])
    with pytest.raises(SchemaValidationError, match="missing required columns"):
        validate_and_canonicalize(bad, source_label="bad.csv")


def test_unexpected_extra_column_raises_explicit_error():
    bundle = load_dataset("FD001")
    bad = pd.read_csv(bundle.file_path)
    bad["extra_rogue_col"] = 1.0
    with pytest.raises(SchemaValidationError, match="unexpected columns"):
        validate_and_canonicalize(bad, source_label="rogue.csv")


def test_missing_file_raises_instead_of_synthetic_fallback(tmp_path):
    with pytest.raises(SchemaValidationError, match="Synthetic fallback is disabled"):
        load_dataset("FD001", data_dir=str(tmp_path))


def test_shuffled_rows_are_sorted_deterministically():
    bundle = load_dataset("FD001")
    raw = pd.read_csv(bundle.file_path).sample(frac=1.0, random_state=7)
    canon, diag = validate_and_canonicalize(raw, source_label="shuffled.csv")
    assert list(raw.columns) == list(EXPECTED_RAW_COLUMNS)
    assert diag["cycles_contiguous"] is True
    assert canon.equals(bundle.df)


def test_duplicate_unit_cycle_rejected():
    bundle = load_dataset("FD001")
    raw = pd.read_csv(bundle.file_path).head(10)
    dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    with pytest.raises(SchemaValidationError, match="duplicate"):
        validate_and_canonicalize(dup, source_label="dup.csv")
