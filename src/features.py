"""Strict causal feature engineering for AeroGuard baseline & improved RUL models.

Every rolling, lag, and early-life drift calculation operates within a single
engine sorted ascending by cycle and uses only observations up to and including
the current cycle t (zero future leakage). True RUL and engine ID are never used
as model features.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import BASELINE_FEATURE_COLUMNS
from src.sensor_monitor import RegimeSensorReference


def build_baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the exact 6-column temperature baseline feature matrix.

    Uses min_periods=1 on the 3-cycle rolling mean so cycles 1 and 2 are predicted
    causally without dropping early rows at inference time.
    """
    required = {"unit", "cycle", "sensor_1", "sensor_2", "sensor_3"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Cannot build baseline features; missing columns: {missing}.")
    work = df.drop(columns=["RUL"]).copy() if "RUL" in df.columns else df.copy()

    work["_orig_pos"] = range(len(work))
    work = work.sort_values(["unit", "cycle"], ascending=[True, True])

    hpc_roll = (
        work.groupby("unit", sort=False)["sensor_3"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
    )
    temp_diff = work["sensor_3"] - work["sensor_2"]

    features = pd.DataFrame(
        {
            "cycle": work["cycle"].astype(float).values,
            "Fan inlet temperature (°R)": work["sensor_1"].astype(float).values,
            "LPC outlet temperature (°R)": work["sensor_2"].astype(float).values,
            "HPC outlet temperature (°R)": work["sensor_3"].astype(float).values,
            "temperature_difference": temp_diff.astype(float).values,
            "HPC_temperature_rolling_mean": hpc_roll.astype(float).values,
            "_orig_pos": work["_orig_pos"].values,
        }
    )
    features = features.sort_values("_orig_pos").drop(columns=["_orig_pos"]).reset_index(drop=True)
    return features.loc[:, list(BASELINE_FEATURE_COLUMNS)]


class CausalFeatureBuilder:
    """Leakage-free causal multi-sensor feature generator for Task 3 RUL models.

    Fitted strictly on training engines to learn:
    - Active regime-normalized sensors (from RegimeSensorReference)
    - 1D PCA Health Index oriented to correlate positively with RUL
    - Exact saved output feature column ordering
    """

    def __init__(self, sensor_reference: RegimeSensorReference) -> None:
        self.sensor_reference = sensor_reference
        self.active_sensors_: List[str] = list(sensor_reference.active_sensors_)
        self.pca_: Optional[PCA] = None
        self.pca_sign_: float = 1.0
        self.feature_columns_: List[str] = []

    def _compute_z_matrix(self, work: pd.DataFrame) -> pd.DataFrame:
        z_df, _ = self.sensor_reference.score_frame(work)
        return z_df.loc[:, self.active_sensors_].clip(-12.0, 12.0)

    def fit(self, train_df: pd.DataFrame) -> "CausalFeatureBuilder":
        if not self.active_sensors_:
            raise ValueError("Cannot fit CausalFeatureBuilder with zero active sensors.")
        work = train_df.sort_values(["unit", "cycle"], ascending=[True, True]).reset_index(drop=True)
        z_df = self._compute_z_matrix(work)
        pca = PCA(n_components=1, random_state=42).fit(z_df.to_numpy(dtype=float))
        pc1 = pca.transform(z_df.to_numpy(dtype=float)).ravel()

        # Orient PC1 so higher value = healthier engine (positive correlation with RUL).
        if "RUL" in work.columns and np.std(pc1) > 1e-12:
            corr = float(np.corrcoef(pc1, work["RUL"].to_numpy(dtype=float))[0, 1])
            self.pca_sign_ = -1.0 if corr < 0 else 1.0
        else:
            corr = float(np.corrcoef(pc1, work["cycle"].to_numpy(dtype=float))[0, 1]) if np.std(pc1) > 1e-12 else 0.0
            self.pca_sign_ = -1.0 if corr > 0 else 1.0

        self.pca_ = pca
        sample_feats = self.transform(work.head(5))
        self.feature_columns_ = list(sample_feats.columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.pca_ is None:
            raise RuntimeError("CausalFeatureBuilder must be fitted before transform().")

        work = df.drop(columns=["RUL"]).copy() if "RUL" in df.columns else df.copy()
        work["_orig_pos"] = np.arange(len(work))
        work = work.sort_values(["unit", "cycle"], ascending=[True, True]).reset_index(drop=True)

        z_df = self._compute_z_matrix(work)
        units = work["unit"]
        cycles = work["cycle"].astype(float).to_numpy()

        cols: Dict[str, np.ndarray] = {
            "cycle": cycles,
            "log_cycle": np.log1p(np.maximum(cycles, 0.0)),
        }

        # 1. Regime-normalized sensors + causal rolling means/stds + lags + early-life drift.
        for s in self.active_sensors_:
            arr = z_df[s].to_numpy(dtype=float)
            ser = pd.Series(arr, index=work.index)
            g = ser.groupby(units, sort=False)

            cols[f"z_{s}"] = arr
            cols[f"roll5_mean_{s}"] = g.transform(lambda x: x.rolling(5, min_periods=1).mean()).to_numpy(dtype=float)
            cols[f"roll15_mean_{s}"] = g.transform(lambda x: x.rolling(15, min_periods=1).mean()).to_numpy(dtype=float)
            cols[f"roll15_std_{s}"] = (
                g.transform(lambda x: x.rolling(15, min_periods=1).std(ddof=0)).fillna(0.0).to_numpy(dtype=float)
            )
            lag1 = g.shift(1)
            lag5 = g.shift(5)
            cols[f"delta1_{s}"] = (ser - lag1).fillna(0.0).to_numpy(dtype=float)
            cols[f"delta5_{s}"] = (ser - lag5).fillna(0.0).to_numpy(dtype=float)

            # Causal early-life baseline: mean of first min(10, t) cycles for this engine.
            # Implemented purely causally via expanding mean up to row 10 then frozen forward.
            early_base = g.transform(
                lambda x: x.expanding(min_periods=1).mean().where(np.arange(len(x)) < 10).ffill()
            ).to_numpy(dtype=float)
            cols[f"drift_early_{s}"] = arr - early_base

        # 2. Physical domain deltas on regime-normalized sensors.
        def _has(*names: str) -> bool:
            return all(n in z_df.columns for n in names)

        if _has("sensor_3", "sensor_2"):
            cols["delta_hpc_minus_lpc_z"] = z_df["sensor_3"].to_numpy() - z_df["sensor_2"].to_numpy()
        if _has("sensor_4", "sensor_3"):
            cols["delta_lpt_minus_hpc_z"] = z_df["sensor_4"].to_numpy() - z_df["sensor_3"].to_numpy()
        if _has("sensor_4", "sensor_2"):
            cols["delta_lpt_minus_lpc_z"] = z_df["sensor_4"].to_numpy() - z_df["sensor_2"].to_numpy()
        if _has("sensor_11", "sensor_7"):
            cols["delta_pstat_minus_ptot_z"] = z_df["sensor_11"].to_numpy() - z_df["sensor_7"].to_numpy()
        if _has("sensor_15", "sensor_12"):
            cols["delta_bypass_minus_fuel_z"] = z_df["sensor_15"].to_numpy() - z_df["sensor_12"].to_numpy()
        if _has("sensor_20", "sensor_21"):
            cols["mean_coolant_z"] = 0.5 * (z_df["sensor_20"].to_numpy() + z_df["sensor_21"].to_numpy())

        # 3. 1D PCA Health Index + causal smoothed trend + lag velocity.
        pc1 = self.pca_.transform(z_df.to_numpy(dtype=float)).ravel() * self.pca_sign_
        hi_ser = pd.Series(pc1, index=work.index)
        hi_g = hi_ser.groupby(units, sort=False)
        cols["hi_pc1"] = pc1
        cols["hi_roll10"] = hi_g.transform(lambda x: x.rolling(10, min_periods=1).mean()).to_numpy(dtype=float)
        cols["hi_roll20"] = hi_g.transform(lambda x: x.rolling(20, min_periods=1).mean()).to_numpy(dtype=float)
        cols["hi_drift_early"] = pc1 - hi_g.transform(
            lambda x: x.expanding(min_periods=1).mean().where(np.arange(len(x)) < 10).ffill()
        ).to_numpy(dtype=float)

        feat_df = pd.DataFrame(cols)
        feat_df["_orig_pos"] = work["_orig_pos"].to_numpy()
        feat_df = feat_df.sort_values("_orig_pos").drop(columns=["_orig_pos"]).reset_index(drop=True)

        if self.feature_columns_:
            return feat_df.loc[:, self.feature_columns_]
        return feat_df
