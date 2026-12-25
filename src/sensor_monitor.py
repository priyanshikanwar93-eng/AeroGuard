"""Operating-condition-aware robust sensor baseline & deviation scoring.

Fitted strictly on healthy-reference rows of training engines only (zero leakage).
Excludes constant and near-constant channels within each operating regime so
flat sensors never inflate deviation scores. Provides abnormal sensor indicators
for Task 1 (and serves as the per-sensor attribution layer Task 2 extends with
Isolation Forest).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.config import (
    CONST_STD_THRESHOLD,
    NEAR_CONST_CV_THRESHOLD,
    OP_COLS,
    PERSIST_MIN_ANOMALOUS_CYCLES,
    PERSIST_WINDOW,
    SENSOR_COLS,
    SENSOR_LABELS,
    SENSOR_UNITS,
    SENSOR_Z_SEVERE,
    SENSOR_Z_WARN,
)


@dataclass(frozen=True)
class SensorDeviation:
    sensor: str
    label: str
    unit: str
    value: float
    regime_id: int
    median: float
    robust_std: float
    ref_low: float
    ref_high: float
    z_score: float
    abs_z: float
    direction: str          # "high" | "low" | "normal"
    status: str             # "Normal" | "Warning" | "Severe"


@dataclass(frozen=True)
class SensorAnomalyIndicators:
    regime_id: int
    active_sensor_count: int
    abnormal_sensors: List[SensorDeviation]
    severe_sensors: List[SensorDeviation]
    warning_sensors: List[SensorDeviation]
    all_deviations: List[SensorDeviation]
    max_abs_z: float
    anomaly_detected: bool
    has_severe_anomaly: bool
    persistence_count: int
    persistence_window: int
    is_persistent: bool
    excluded_sensors: List[str]


class RegimeSensorReference:
    """Robust per-(regime, sensor) median/MAD baseline fitted on healthy training rows."""

    def __init__(
        self,
        n_regimes: int = 1,
        random_state: int = 42,
        z_warn: float = SENSOR_Z_WARN,
        z_severe: float = SENSOR_Z_SEVERE,
    ) -> None:
        self.n_regimes = int(n_regimes)
        self.random_state = int(random_state)
        self.z_warn = float(z_warn)
        self.z_severe = float(z_severe)

        self._op_scaler: Optional[StandardScaler] = None
        self._kmeans: Optional[KMeans] = None
        self.active_sensors_: List[str] = []
        self.excluded_sensors_: List[str] = []
        # regime_id -> sensor -> (median, robust_std)
        self.stats_: Dict[int, Dict[str, Tuple[float, float]]] = {}
        self.global_stats_: Dict[str, Tuple[float, float]] = {}
        self.healthy_rul_cutoff_: float = 0.0
        self.healthy_row_count_: int = 0

    def assign_regimes(self, df: pd.DataFrame) -> np.ndarray:
        if self.n_regimes <= 1 or self._kmeans is None or self._op_scaler is None:
            return np.zeros(len(df), dtype=int)
        ops = df.loc[:, list(OP_COLS)].to_numpy(dtype=float)
        return self._kmeans.predict(self._op_scaler.transform(ops)).astype(int)

    @staticmethod
    def _robust_center_scale(values: np.ndarray) -> Tuple[float, float]:
        med = float(np.median(values))
        mad = float(np.median(np.abs(values - med)))
        q25, q75 = np.percentile(values, [25.0, 75.0])
        iqr_std = float((q75 - q25) / 1.349)
        sample_std = float(np.std(values, ddof=0))
        # Use MAD/IQR for continuous sensors; fall back to full sample std when
        # quantization collapses MAD or IQR to zero (avoids amplifying rounding ticks).
        if mad > 0.0 and iqr_std > 0.0:
            robust_std = max(1.4826 * mad, iqr_std)
        else:
            robust_std = sample_std
        return med, robust_std

    def fit(self, train_df: pd.DataFrame, healthy_quantile: float = 0.60) -> "RegimeSensorReference":
        """Fit operating-regime clustering and per-sensor robust baselines on training engines."""
        if self.n_regimes > 1:
            ops = train_df.loc[:, list(OP_COLS)].to_numpy(dtype=float)
            self._op_scaler = StandardScaler().fit(ops)
            self._kmeans = KMeans(
                n_clusters=self.n_regimes,
                random_state=self.random_state,
                n_init=10,
            ).fit(self._op_scaler.transform(ops))
            all_regimes = self._kmeans.predict(self._op_scaler.transform(ops)).astype(int)
        else:
            all_regimes = np.zeros(len(train_df), dtype=int)

        # Select healthy-reference training rows: higher RUL or early engine cycles (<=30).
        if "RUL" in train_df.columns:
            rul_cut = float(train_df["RUL"].quantile(healthy_quantile))
            healthy_mask = (train_df["RUL"] >= rul_cut) | (train_df["cycle"] <= 30)
            self.healthy_rul_cutoff_ = rul_cut
        else:
            healthy_mask = train_df["cycle"] <= 30
            self.healthy_rul_cutoff_ = float("nan")

        if int(healthy_mask.sum()) < max(50, self.n_regimes * 25):
            healthy_mask = np.ones(len(train_df), dtype=bool)

        ref_df = train_df.loc[healthy_mask].copy()
        ref_regimes = all_regimes[healthy_mask]
        self.healthy_row_count_ = int(len(ref_df))

        # Determine active vs constant/near-constant/ultra-discrete channels using
        # *within-regime* dispersion in healthy training rows.
        active: List[str] = []
        excluded: List[str] = []
        for sensor in SENSOR_COLS:
            within_cvs: List[float] = []
            within_stds: List[float] = []
            within_nuniq: List[int] = []
            for reg_id in range(self.n_regimes):
                vals = ref_df.loc[ref_regimes == reg_id, sensor].to_numpy(dtype=float)
                if len(vals) < 10:
                    continue
                std = float(np.std(vals, ddof=0))
                mean_abs = max(abs(float(np.mean(vals))), 1e-12)
                within_stds.append(std)
                within_cvs.append(std / mean_abs)
                within_nuniq.append(int(np.unique(vals).size))
            if (
                not within_stds
                or max(within_stds) < CONST_STD_THRESHOLD
                or max(within_cvs) < NEAR_CONST_CV_THRESHOLD
                or min(within_nuniq) <= 3
            ):
                excluded.append(sensor)
            else:
                active.append(sensor)

        self.active_sensors_ = active
        self.excluded_sensors_ = excluded

        # Global fallback stats (only used if a regime had very few healthy rows).
        self.global_stats_ = {}
        for sensor in active:
            self.global_stats_[sensor] = self._robust_center_scale(
                ref_df[sensor].to_numpy(dtype=float)
            )

        self.stats_ = {}
        for reg_id in range(self.n_regimes):
            reg_mask = ref_regimes == reg_id
            reg_stats: Dict[str, Tuple[float, float]] = {}
            for sensor in active:
                vals = ref_df.loc[reg_mask, sensor].to_numpy(dtype=float)
                if len(vals) >= 15:
                    med, rstd = self._robust_center_scale(vals)
                    # Guard against zero spread inside one sparse regime.
                    if rstd < CONST_STD_THRESHOLD:
                        med, rstd = self.global_stats_[sensor]
                else:
                    med, rstd = self.global_stats_[sensor]
                reg_stats[sensor] = (med, rstd)
            self.stats_[reg_id] = reg_stats

        return self

    def score_frame(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """Compute per-sensor signed robust z-scores for every row in df."""
        regimes = self.assign_regimes(df)
        z_data: Dict[str, np.ndarray] = {}
        for sensor in self.active_sensors_:
            vals = df[sensor].to_numpy(dtype=float)
            z_arr = np.zeros(len(df), dtype=float)
            for reg_id in np.unique(regimes):
                mask = regimes == reg_id
                med, rstd = self.stats_.get(int(reg_id), self.global_stats_).get(
                    sensor, self.global_stats_[sensor]
                )
                z_arr[mask] = (vals[mask] - med) / max(rstd, 1e-12)
            z_data[sensor] = z_arr
        return pd.DataFrame(z_data, index=df.index), regimes

    def evaluate_engine_snapshot(
        self,
        engine_history_df: pd.DataFrame,
        persist_window: int = PERSIST_WINDOW,
        persist_min_count: int = PERSIST_MIN_ANOMALOUS_CYCLES,
    ) -> SensorAnomalyIndicators:
        """Evaluate sensor deviations at the latest row of engine_history_df (causal)."""
        if engine_history_df.empty:
            raise ValueError("engine_history_df must contain at least 1 row.")

        hist = engine_history_df.sort_values("cycle", ascending=True).reset_index(drop=True)
        z_df, regimes = self.score_frame(hist)

        latest_row = hist.iloc[-1]
        latest_z = z_df.iloc[-1]
        latest_reg = int(regimes[-1])

        deviations: List[SensorDeviation] = []
        for sensor in self.active_sensors_:
            val = float(latest_row[sensor])
            med, rstd = self.stats_.get(latest_reg, self.global_stats_)[sensor]
            z_val = float(latest_z[sensor])
            abs_z = abs(z_val)
            if abs_z >= self.z_severe:
                status = "Severe"
                direction = "high" if z_val > 0 else "low"
            elif abs_z >= self.z_warn:
                status = "Warning"
                direction = "high" if z_val > 0 else "low"
            else:
                status = "Normal"
                direction = "normal"

            deviations.append(
                SensorDeviation(
                    sensor=sensor,
                    label=SENSOR_LABELS.get(sensor, sensor),
                    unit=SENSOR_UNITS.get(sensor, ""),
                    value=val,
                    regime_id=latest_reg,
                    median=med,
                    robust_std=rstd,
                    ref_low=med - self.z_warn * rstd,
                    ref_high=med + self.z_warn * rstd,
                    z_score=z_val,
                    abs_z=abs_z,
                    direction=direction,
                    status=status,
                )
            )

        deviations.sort(key=lambda d: d.abs_z, reverse=True)
        severe = [d for d in deviations if d.status == "Severe"]
        warning = [d for d in deviations if d.status == "Warning"]
        abnormal = severe + warning

        # Persistence across last `persist_window` cycles (strictly <= current cycle).
        if not z_df.empty and len(self.active_sensors_) > 0:
            row_max_z = z_df.abs().max(axis=1).to_numpy(dtype=float)
            recent = row_max_z[-persist_window:]
            persist_count = int(np.sum(recent >= self.z_warn))
        else:
            persist_count = 0

        max_abs_z = deviations[0].abs_z if deviations else 0.0
        return SensorAnomalyIndicators(
            regime_id=latest_reg,
            active_sensor_count=len(self.active_sensors_),
            abnormal_sensors=abnormal,
            severe_sensors=severe,
            warning_sensors=warning,
            all_deviations=deviations,
            max_abs_z=max_abs_z,
            anomaly_detected=bool(abnormal),
            has_severe_anomaly=bool(severe),
            persistence_count=persist_count,
            persistence_window=persist_window,
            is_persistent=persist_count >= persist_min_count,
            excluded_sensors=list(self.excluded_sensors_),
        )


def inject_sensor_spike(
    engine_df: pd.DataFrame,
    sensor_col: str,
    reference: RegimeSensorReference,
    sigma_shift: float = 6.0,
    cycles_from_end: int = 1,
) -> pd.DataFrame:
    """Explicit test/sandbox helper: return a COPY with a synthetic spike injected.

    Never modifies the original dataset on disk.
    """
    if sensor_col not in reference.active_sensors_:
        raise ValueError(
            f"Sensor '{sensor_col}' is not an active (non-constant) sensor for this subset."
        )
    out = engine_df.copy().sort_values("cycle", ascending=True).reset_index(drop=True)
    regimes = reference.assign_regimes(out)
    n = max(1, min(cycles_from_end, len(out)))
    for idx in range(len(out) - n, len(out)):
        reg_id = int(regimes[idx])
        _, rstd = reference.stats_.get(reg_id, reference.global_stats_)[sensor_col]
        out.loc[idx, sensor_col] = float(out.loc[idx, sensor_col]) + sigma_shift * rstd
    return out
