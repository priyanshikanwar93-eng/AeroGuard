"""Task 2 — Two-Layer Operating-Regime-Aware Sensor Anomaly Detection.

Combines:
1. Global multivariate anomaly detection using IsolationForest trained strictly
   on regime-normalized active sensors of healthy-reference training rows.
2. Per-sensor robust median/MAD deviation attribution (reusing RegimeSensorReference
   from src/sensor_monitor.py) to identify exact abnormal sensor(s), direction,
   reference band, and severity.

Explicitly distinguishes global multivariate anomalies from sensor-specific
deviations, and isolates constant/near-constant/ultra-discrete channels.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.config import (
    MODELS_DIR,
    PERSIST_MIN_ANOMALOUS_CYCLES,
    PERSIST_WINDOW,
    SENSOR_LABELS,
)
from src.sensor_monitor import (
    RegimeSensorReference,
    SensorAnomalyIndicators,
    SensorDeviation,
    inject_sensor_spike,
)

ANOMALY_TYPES = (
    "None",
    "Sensor-Specific Only",
    "Global Multivariate Only",
    "Both (Global + Sensor-Specific)",
)


@dataclass(frozen=True)
class AnomalyAssessment:
    regime_id: int
    active_sensor_count: int
    excluded_sensors: List[str]
    anomaly_detected: bool
    global_multivariate_flag: bool
    sensor_specific_flag: bool
    anomaly_type: str                 # One of ANOMALY_TYPES
    multivariate_score: float         # Higher = more anomalous (-decision_function)
    multivariate_threshold: float     # Training-reference quantile threshold
    multivariate_severity: str        # "Normal" | "Warning" | "Severe"
    severity: str                     # Overall: "None" | "Moderate" | "Severe"
    abnormal_sensors: List[SensorDeviation]
    severe_sensors: List[SensorDeviation]
    warning_sensors: List[SensorDeviation]
    all_deviations: List[SensorDeviation]
    max_abs_z: float
    persistence_count: int
    persistence_window: int
    is_persistent: bool
    condition_summary: str

    def to_sensor_indicators(self) -> SensorAnomalyIndicators:
        """Backward-compatible adapter for Task 1 RiskAssessment."""
        return SensorAnomalyIndicators(
            regime_id=self.regime_id,
            active_sensor_count=self.active_sensor_count,
            abnormal_sensors=self.abnormal_sensors,
            severe_sensors=self.severe_sensors,
            warning_sensors=self.warning_sensors,
            all_deviations=self.all_deviations,
            max_abs_z=self.max_abs_z,
            anomaly_detected=self.anomaly_detected,
            has_severe_anomaly=bool(self.severe_sensors),
            persistence_count=self.persistence_count,
            persistence_window=self.persistence_window,
            is_persistent=self.is_persistent,
            excluded_sensors=self.excluded_sensors,
        )


class MultivariateAnomalyDetector:
    """Operating-regime-aware Isolation Forest + per-sensor robust attribution."""

    def __init__(
        self,
        sensor_reference: RegimeSensorReference,
        contamination: float = 0.02,
        n_estimators: int = 200,
        random_state: int = 42,
        threshold_quantile: float = 0.98,
    ) -> None:
        self.sensor_reference = sensor_reference
        self.contamination = float(contamination)
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)
        self.threshold_quantile = float(threshold_quantile)

        self.isolation_forest_: Optional[IsolationForest] = None
        self.score_threshold_: float = 0.0
        self.severe_score_threshold_: float = 0.0
        self.score_median_: float = 0.0
        self.score_max_ref_: float = 0.0
        self.feature_sensors_: List[str] = []
        self.healthy_ref_rows_: int = 0

    def fit(self, train_df: pd.DataFrame, healthy_quantile: float = 0.60) -> "MultivariateAnomalyDetector":
        """Fit Isolation Forest strictly on healthy-reference training rows."""
        ref = self.sensor_reference
        self.feature_sensors_ = list(ref.active_sensors_)
        if not self.feature_sensors_:
            raise ValueError("Cannot fit IsolationForest: no active sensors available.")

        if "RUL" in train_df.columns:
            rul_cut = ref.healthy_rul_cutoff_ if np.isfinite(ref.healthy_rul_cutoff_) else float(train_df["RUL"].quantile(healthy_quantile))
            healthy_mask = (train_df["RUL"] >= rul_cut) | (train_df["cycle"] <= 30)
        else:
            healthy_mask = train_df["cycle"] <= 30

        if int(healthy_mask.sum()) < 50:
            healthy_mask = np.ones(len(train_df), dtype=bool)

        ref_df = train_df.loc[healthy_mask].copy()
        self.healthy_ref_rows_ = int(len(ref_df))

        z_ref, _ = ref.score_frame(ref_df)
        X_ref = np.clip(z_ref.loc[:, self.feature_sensors_].to_numpy(dtype=float), -12.0, 12.0)

        iso = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1,
        ).fit(X_ref)

        ref_scores = -iso.decision_function(X_ref)
        self.isolation_forest_ = iso
        self.score_median_ = float(np.median(ref_scores))
        self.score_threshold_ = float(np.quantile(ref_scores, self.threshold_quantile))
        # Severe multivariate cutoff: clear tail above warning quantile.
        p995 = float(np.quantile(ref_scores, 0.995))
        self.severe_score_threshold_ = max(p995, self.score_threshold_ + 0.05)
        self.score_max_ref_ = float(np.max(ref_scores))
        return self

    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return per-row multivariate IF score, flags, and max per-sensor z-score."""
        if self.isolation_forest_ is None:
            raise RuntimeError("MultivariateAnomalyDetector must be fitted before scoring.")
        z_df, regimes = self.sensor_reference.score_frame(df)
        X = np.clip(z_df.loc[:, self.feature_sensors_].to_numpy(dtype=float), -12.0, 12.0)
        if_scores = -self.isolation_forest_.decision_function(X)

        abs_z = z_df.abs().to_numpy(dtype=float)
        row_max_z = abs_z.max(axis=1)
        row_warn = (abs_z >= self.sensor_reference.z_warn).sum(axis=1)
        row_severe = (abs_z >= self.sensor_reference.z_severe).sum(axis=1)
        is_global = if_scores >= self.score_threshold_
        is_sensor = row_warn > 0
        is_any = is_global | is_sensor

        return pd.DataFrame(
            {
                "regime": regimes.astype(int),
                "if_score": if_scores.astype(float),
                "if_threshold": float(self.score_threshold_),
                "is_global_anomaly": is_global,
                "is_sensor_anomaly": is_sensor,
                "is_any_anomaly": is_any,
                "max_abs_z": row_max_z.astype(float),
                "abnormal_sensor_count": row_warn.astype(int),
                "severe_sensor_count": row_severe.astype(int),
            },
            index=df.index,
        )

    def evaluate_engine_snapshot(
        self,
        engine_history_df: pd.DataFrame,
        persist_window: int = PERSIST_WINDOW,
        persist_min_count: int = PERSIST_MIN_ANOMALOUS_CYCLES,
    ) -> AnomalyAssessment:
        """Evaluate global + per-sensor anomaly status at the latest cycle (causal)."""
        if engine_history_df.empty:
            raise ValueError("engine_history_df must contain at least 1 row.")

        hist = engine_history_df.sort_values("cycle", ascending=True).reset_index(drop=True)
        sensor_ind = self.sensor_reference.evaluate_engine_snapshot(
            hist,
            persist_window=persist_window,
            persist_min_count=persist_min_count,
        )
        scored = self.score_frame(hist)
        latest = scored.iloc[-1]

        if_score = float(latest["if_score"])
        is_global = bool(latest["is_global_anomaly"])
        is_sensor = bool(sensor_ind.anomaly_detected)
        is_any = is_global or is_sensor

        if if_score >= self.severe_score_threshold_:
            mv_sev = "Severe"
        elif is_global:
            mv_sev = "Warning"
        else:
            mv_sev = "Normal"

        # Combined persistence includes BOTH global IF flags and per-sensor flags.
        recent_any = scored["is_any_anomaly"].to_numpy(dtype=bool)[-persist_window:]
        persist_cnt = int(np.sum(recent_any))
        is_persistent = persist_cnt >= persist_min_count

        if is_global and is_sensor:
            anom_type = "Both (Global + Sensor-Specific)"
        elif is_global:
            anom_type = "Global Multivariate Only"
        elif is_sensor:
            anom_type = "Sensor-Specific Only"
        else:
            anom_type = "None"

        if sensor_ind.has_severe_anomaly or mv_sev == "Severe" or (is_global and len(sensor_ind.warning_sensors) >= 2):
            severity = "Severe"
        elif is_any or is_persistent:
            severity = "Moderate"
        else:
            severity = "None"

        cycle_now = int(hist["cycle"].iloc[-1])
        if not is_any:
            summary = (
                f"Cycle {cycle_now} (regime {sensor_ind.regime_id}): Normal — "
                f"all {sensor_ind.active_sensor_count} active sensors within reference bounds "
                f"and Isolation Forest score ({if_score:.3f}) below threshold ({self.score_threshold_:.3f})."
            )
        elif anom_type == "Global Multivariate Only":
            summary = (
                f"Cycle {cycle_now} (regime {sensor_ind.regime_id}): Global multivariate anomaly "
                f"(IF score {if_score:.3f} >= {self.score_threshold_:.3f}) — unusual cross-sensor pattern "
                f"even though no single sensor exceeded ±{self.sensor_reference.z_warn:.1f}σ individually."
            )
        else:
            top = ", ".join(
                f"{d.label} ({d.z_score:+.1f}σ {d.direction})"
                for d in sensor_ind.abnormal_sensors[:4]
            )
            prefix = "Global + sensor-specific" if is_global else "Sensor-specific"
            summary = (
                f"Cycle {cycle_now} (regime {sensor_ind.regime_id}): {prefix} {severity.lower()} anomaly — "
                f"flagged sensor(s): {top}. IF score {if_score:.3f} (threshold {self.score_threshold_:.3f})."
            )

        return AnomalyAssessment(
            regime_id=sensor_ind.regime_id,
            active_sensor_count=sensor_ind.active_sensor_count,
            excluded_sensors=sensor_ind.excluded_sensors,
            anomaly_detected=is_any,
            global_multivariate_flag=is_global,
            sensor_specific_flag=is_sensor,
            anomaly_type=anom_type,
            multivariate_score=if_score,
            multivariate_threshold=self.score_threshold_,
            multivariate_severity=mv_sev,
            severity=severity,
            abnormal_sensors=sensor_ind.abnormal_sensors,
            severe_sensors=sensor_ind.severe_sensors,
            warning_sensors=sensor_ind.warning_sensors,
            all_deviations=sensor_ind.all_deviations,
            max_abs_z=sensor_ind.max_abs_z,
            persistence_count=persist_cnt,
            persistence_window=persist_window,
            is_persistent=is_persistent,
            condition_summary=summary,
        )


def anomaly_bundle_path(subset: str, models_dir: str = MODELS_DIR) -> str:
    return os.path.join(models_dir, subset, "anomaly_detector.joblib")


def load_anomaly_detector(subset: str, models_dir: str = MODELS_DIR) -> MultivariateAnomalyDetector:
    path = anomaly_bundle_path(subset, models_dir=models_dir)
    if not os.path.isfile(path):
        raise RuntimeError(
            f"Anomaly detector artifact missing for {subset} at {path}. "
            "Run `python scripts/train_anomaly.py`."
        )
    obj = joblib.load(path)
    if not isinstance(obj, MultivariateAnomalyDetector):
        raise RuntimeError(f"Unexpected artifact type in {path}: {type(obj).__name__}")
    return obj


def inject_anomaly_scenario(
    engine_df: pd.DataFrame,
    reference: RegimeSensorReference,
    scenario: str,
    primary_sensor: Optional[str] = None,
    magnitude_sigma: float = 6.0,
) -> tuple[pd.DataFrame, str]:
    """Explicit in-memory sandbox/test injector supporting 3 fault patterns.

    Returns (modified_copy, human_readable_description). Never modifies CSV files.
    """
    active = reference.active_sensors_
    if not active:
        raise ValueError("No active sensors available for anomaly injection.")
    s1 = primary_sensor if (primary_sensor in active) else active[0]
    s2 = active[1] if len(active) > 1 and active[1] != s1 else (active[0] if active[0] != s1 else s1)

    if scenario == "spike":
        out = inject_sensor_spike(engine_df, s1, reference, sigma_shift=magnitude_sigma, cycles_from_end=1)
        desc = f"Single-sensor spike (+{magnitude_sigma:.1f}σ) on {SENSOR_LABELS.get(s1, s1)} at latest cycle"
        return out, desc

    if scenario == "gradual_drift":
        out = engine_df.copy().sort_values("cycle", ascending=True).reset_index(drop=True)
        regimes = reference.assign_regimes(out)
        ramp_len = min(15, len(out))
        start_idx = len(out) - ramp_len
        weights = np.linspace(0.5, float(magnitude_sigma), ramp_len)
        for offset, w in enumerate(weights):
            idx = start_idx + offset
            reg_id = int(regimes[idx])
            _, rstd = reference.stats_.get(reg_id, reference.global_stats_)[s1]
            out.loc[idx, s1] = float(out.loc[idx, s1]) + w * rstd
        desc = f"Gradual drift (+0.5σ to +{magnitude_sigma:.1f}σ over {ramp_len} cycles) on {SENSOR_LABELS.get(s1, s1)}"
        return out, desc

    if scenario == "multi_sensor":
        s3 = active[2] if len(active) > 2 else s1
        m2 = max(4.8, magnitude_sigma * 0.85)
        m3 = max(4.6, magnitude_sigma * 0.80)
        out = inject_sensor_spike(engine_df, s1, reference, sigma_shift=magnitude_sigma, cycles_from_end=1)
        out = inject_sensor_spike(out, s2, reference, sigma_shift=-m2, cycles_from_end=1)
        if s3 not in (s1, s2):
            out = inject_sensor_spike(out, s3, reference, sigma_shift=m3, cycles_from_end=1)
            desc = (
                f"Multi-sensor fault: {SENSOR_LABELS.get(s1, s1)} (+{magnitude_sigma:.1f}σ), "
                f"{SENSOR_LABELS.get(s2, s2)} (-{m2:.1f}σ), & "
                f"{SENSOR_LABELS.get(s3, s3)} (+{m3:.1f}σ) at latest cycle"
            )
        else:
            desc = (
                f"Multi-sensor fault: {SENSOR_LABELS.get(s1, s1)} (+{magnitude_sigma:.1f}σ) & "
                f"{SENSOR_LABELS.get(s2, s2)} (-{m2:.1f}σ) at latest cycle"
            )
        return out, desc

    raise ValueError(f"Unknown anomaly scenario '{scenario}'. Choose 'spike', 'gradual_drift', or 'multi_sensor'.")
