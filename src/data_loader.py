"""Explicitly validated CSV loader for AeroGuard descriptive NASA C-MAPSS datasets.

Replaces positional column slicing with strict header validation, explicit sorting
by (unit, cycle), numeric/null checks, and strict target (RUL) separation.
Never silently substitutes synthetic data when a dataset fails to load.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CONST_STD_THRESHOLD,
    DATA_DIR,
    EXPECTED_RAW_COLUMNS,
    NEAR_CONST_CV_THRESHOLD,
    OP_COLS,
    RAW_TO_CANONICAL,
    SENSOR_COLS,
    SUPPORTED_DATASETS,
)


class SchemaValidationError(ValueError):
    """Raised when a dataset file is missing or violates the expected AeroGuard schema."""


@dataclass
class DatasetBundle:
    name: str
    file_path: str
    df: pd.DataFrame
    diagnostics: Dict[str, object]


def resolve_dataset_path(fd_choice: str, data_dir: str = DATA_DIR) -> str:
    if fd_choice not in SUPPORTED_DATASETS:
        raise SchemaValidationError(
            f"Unsupported dataset '{fd_choice}'. Expected one of {SUPPORTED_DATASETS}."
        )
    expected_path = os.path.join(data_dir, f"test_{fd_choice}_descriptive.csv")
    if not os.path.isfile(expected_path):
        raise SchemaValidationError(
            f"Required AeroGuard dataset file not found: {expected_path}. "
            "Synthetic fallback is disabled so errors are never hidden."
        )
    return expected_path


def validate_and_canonicalize(raw_df: pd.DataFrame, source_label: str = "dataset") -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Validate raw descriptive headers explicitly and map to canonical internal names."""
    actual_cols = list(raw_df.columns)
    missing = [c for c in EXPECTED_RAW_COLUMNS if c not in actual_cols]
    unexpected = [c for c in actual_cols if c not in EXPECTED_RAW_COLUMNS]
    if missing:
        raise SchemaValidationError(
            f"{source_label} is missing required columns: {missing}."
        )
    if unexpected:
        raise SchemaValidationError(
            f"{source_label} contains unexpected columns: {unexpected}."
        )

    # Reorder strictly to expected schema and rename via explicit dictionary (never position).
    df = raw_df.loc[:, list(EXPECTED_RAW_COLUMNS)].rename(columns=RAW_TO_CANONICAL).copy()

    if df.empty:
        raise SchemaValidationError(f"{source_label} has zero rows.")

    # Enforce numeric dtypes explicitly.
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    null_counts = df.isna().sum()
    cols_with_nulls = {c: int(v) for c, v in null_counts.items() if v > 0}
    if cols_with_nulls:
        raise SchemaValidationError(
            f"{source_label} contains missing or non-numeric values: {cols_with_nulls}."
        )

    # Reject infinite values.
    numeric_vals = df.to_numpy(dtype=float)
    if not np.isfinite(numeric_vals).all():
        raise SchemaValidationError(f"{source_label} contains infinite values.")

    # Cast identifiers cleanly to int64.
    for int_col in ("unit", "cycle"):
        if not np.all(df[int_col] == np.floor(df[int_col])):
            raise SchemaValidationError(f"{source_label} column '{int_col}' must contain integer values.")
        df[int_col] = df[int_col].astype(np.int64)

    # Sort deterministically by (unit, cycle) before any continuity or rolling logic.
    df = df.sort_values(["unit", "cycle"], ascending=[True, True]).reset_index(drop=True)

    dup_count = int(df.duplicated(subset=["unit", "cycle"]).sum())
    if dup_count > 0:
        raise SchemaValidationError(
            f"{source_label} contains {dup_count} duplicate (unit, cycle) rows."
        )

    # Compute integrity diagnostics.
    groups = df.groupby("unit", sort=True)
    cycle_lengths = groups["cycle"].count()
    starts_at_1 = bool(all(g["cycle"].iloc[0] == 1 for _, g in groups))
    contiguous = bool(all((g["cycle"].diff().dropna() == 1).all() for _, g in groups if len(g) > 1))
    rul_step_ok = bool(all((g["RUL"].diff().dropna() == -1).all() for _, g in groups if len(g) > 1))

    constant_cols: List[str] = []
    near_constant_cols: List[str] = []
    for col in OP_COLS + SENSOR_COLS:
        std = float(df[col].std(ddof=0))
        mean_abs = max(abs(float(df[col].mean())), 1e-12)
        if std < CONST_STD_THRESHOLD or df[col].nunique() <= 1:
            constant_cols.append(col)
        elif (std / mean_abs) < NEAR_CONST_CV_THRESHOLD:
            near_constant_cols.append(col)

    diagnostics: Dict[str, object] = {
        "rows": int(len(df)),
        "engines": int(df["unit"].nunique()),
        "cycle_min": int(cycle_lengths.min()),
        "cycle_median": float(cycle_lengths.median()),
        "cycle_max": int(cycle_lengths.max()),
        "nulls": 0,
        "duplicates": 0,
        "starts_at_cycle_1": starts_at_1,
        "cycles_contiguous": contiguous,
        "rul_decrements_by_1": rul_step_ok,
        "rul_min": float(df["RUL"].min()),
        "rul_median": float(df["RUL"].median()),
        "rul_max": float(df["RUL"].max()),
        "constant_channels": constant_cols,
        "near_constant_channels": near_constant_cols,
    }
    return df, diagnostics


def load_dataset(fd_choice: str, data_dir: str = DATA_DIR) -> DatasetBundle:
    """Load, validate, and sort an AeroGuard descriptive CSV dataset."""
    file_path = resolve_dataset_path(fd_choice, data_dir=data_dir)
    raw_df = pd.read_csv(file_path)
    df, diagnostics = validate_and_canonicalize(raw_df, source_label=os.path.basename(file_path))
    return DatasetBundle(name=fd_choice, file_path=file_path, df=df, diagnostics=diagnostics)


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Return input columns with target 'RUL' strictly removed, plus optional target series."""
    if "RUL" in df.columns:
        X = df.drop(columns=["RUL"]).copy()
        y = df["RUL"].astype(float).copy()
        return X, y
    return df.copy(), None
