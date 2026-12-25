"""Central configuration, verified dataset schema, and prototype policies for AeroGuard.

All risk thresholds and deviation cutoffs below are engineered prototype policies
for educational/research demonstration on NASA C-MAPSS data — NOT certified
aviation maintenance or airworthiness limits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
BASELINE_METADATA_PATH = os.path.join(MODELS_DIR, "baseline_metadata.json")

SUPPORTED_DATASETS: Tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")

# Number of operating regimes per NASA C-MAPSS subset (verified from op_setting_1..3).
SUBSET_REGIME_COUNT: Dict[str, int] = {
    "FD001": 1,
    "FD002": 6,
    "FD003": 1,
    "FD004": 6,
}

# Verified exact column names in data/test_FD001..FD004_descriptive.csv (27 columns).
RAW_META_MAP: Dict[str, str] = {
    "engine": "unit",
    "cycle": "cycle",
    "op_setting_1": "op1",
    "op_setting_2": "op2",
    "op_setting_3": "op3",
}

RAW_TARGET_COLUMN = "RUL"


@dataclass(frozen=True)
class SensorSpec:
    canonical: str
    raw_column: str
    label: str
    unit: str
    subsystem: str


SENSOR_SPECS: Tuple[SensorSpec, ...] = (
    SensorSpec("sensor_1", "Fan inlet temperature (°R)", "Fan Inlet Temp", "°R", "Temperature"),
    SensorSpec("sensor_2", "LPC outlet temperature (°R)", "LPC Outlet Temp", "°R", "Temperature"),
    SensorSpec("sensor_3", "HPC outlet temperature (°R)", "HPC Outlet Temp", "°R", "Temperature"),
    SensorSpec("sensor_4", "LPT outlet temperature (°R)", "LPT Outlet Temp", "°R", "Temperature"),
    SensorSpec("sensor_5", "Fan inlet Pressure (psia)", "Fan Inlet Pressure", "psia", "Pressure"),
    SensorSpec("sensor_6", "bypass-duct pressure (psia)", "Bypass-Duct Pressure", "psia", "Pressure"),
    SensorSpec("sensor_7", "HPC outlet pressure (psia)", "HPC Outlet Pressure", "psia", "Pressure"),
    SensorSpec("sensor_8", "Physical fan speed (rpm)", "Physical Fan Speed", "rpm", "Rotational Speed"),
    SensorSpec("sensor_9", "Physical core speed (rpm)", "Physical Core Speed", "rpm", "Rotational Speed"),
    SensorSpec("sensor_10", "Engine pressure ratio (P50/P2)", "Engine Pressure Ratio", "P50/P2", "Pressure"),
    SensorSpec("sensor_11", "HPC outlet Static pressure (psia)", "HPC Static Pressure", "psia", "Pressure"),
    SensorSpec("sensor_12", "Ratio of fuel flow to Ps30 (pps/psia)", "Fuel Flow Ratio", "pps/psia", "Fuel & Ratio"),
    SensorSpec("sensor_13", "Corrected fan speed (rpm)", "Corrected Fan Speed", "rpm", "Rotational Speed"),
    SensorSpec("sensor_14", "Corrected core speed (rpm)", "Corrected Core Speed", "rpm", "Rotational Speed"),
    SensorSpec("sensor_15", "Bypass Ratio", "Bypass Ratio", "ratio", "Bleed & Bypass"),
    SensorSpec("sensor_16", "Burner fuel-air ratio", "Burner Fuel-Air Ratio", "ratio", "Fuel & Ratio"),
    SensorSpec("sensor_17", "Bleed Enthalpy", "Bleed Enthalpy", "idx", "Bleed & Bypass"),
    SensorSpec("sensor_18", "Required fan speed", "Required Fan Speed", "rpm", "Rotational Speed"),
    SensorSpec("sensor_19", "Required fan conversion speed", "Req. Fan Conv. Speed", "%", "Rotational Speed"),
    SensorSpec("sensor_20", "High-pressure turbines Cool air flow", "HPT Coolant Bleed", "lbm/s", "Flow & Coolant"),
    SensorSpec("sensor_21", "Low-pressure turbines Cool air flow", "LPT Coolant Bleed", "lbm/s", "Flow & Coolant"),
)

RAW_TO_CANONICAL: Dict[str, str] = {
    **RAW_META_MAP,
    **{spec.raw_column: spec.canonical for spec in SENSOR_SPECS},
    RAW_TARGET_COLUMN: "RUL",
}

EXPECTED_RAW_COLUMNS: Tuple[str, ...] = (
    tuple(RAW_META_MAP.keys())
    + tuple(spec.raw_column for spec in SENSOR_SPECS)
    + (RAW_TARGET_COLUMN,)
)

SENSOR_BY_CANONICAL: Dict[str, SensorSpec] = {spec.canonical: spec for spec in SENSOR_SPECS}
SENSOR_COLS: Tuple[str, ...] = tuple(spec.canonical for spec in SENSOR_SPECS)
OP_COLS: Tuple[str, ...] = ("op1", "op2", "op3")
SENSOR_LABELS: Dict[str, str] = {spec.canonical: spec.label for spec in SENSOR_SPECS}
SENSOR_UNITS: Dict[str, str] = {spec.canonical: spec.unit for spec in SENSOR_SPECS}

SUBSYSTEM_COLORS: Dict[str, str] = {
    "Temperature": "#2563eb",
    "Pressure": "#16a34a",
    "Rotational Speed": "#d97706",
    "Fuel & Ratio": "#dc2626",
    "Flow & Coolant": "#0d9488",
    "Bleed & Bypass": "#7c3aed",
}


def build_subsystem_map() -> Dict[str, List[str]]:
    grouped: Dict[str, List[str]] = {}
    for spec in SENSOR_SPECS:
        grouped.setdefault(spec.subsystem, []).append(spec.canonical)
    return grouped


CATEGORY_MAP: Dict[str, List[str]] = build_subsystem_map()

# Exact 6 baseline features for the temperature-only benchmark model
# (Fan inlet temperature is retained for strict benchmark parity).
BASELINE_FEATURE_COLUMNS: Tuple[str, ...] = (
    "cycle",
    "Fan inlet temperature (°R)",
    "LPC outlet temperature (°R)",
    "HPC outlet temperature (°R)",
    "temperature_difference",
    "HPC_temperature_rolling_mean",
)

# Sensor variability exclusion threshold (within operating regime, training split only).
CONST_STD_THRESHOLD = 1e-6
NEAR_CONST_CV_THRESHOLD = 1e-4

# Reproducible train/test split parameters (held-out engines, NEVER random rows).
SPLIT_TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Task 1 — Engine Failure Risk Detection Policy (tunable prototype thresholds)
# --------------------------------------------------------------------------
RUL_CRITICAL_THRESHOLD = 30.0     # Critical if predicted RUL <= 30 cycles
RUL_WARNING_THRESHOLD = 70.0      # Warning if 30 < predicted RUL <= 70 cycles

SENSOR_Z_WARN = 3.0               # |robust z| >= 3.0 -> abnormal sensor (Warning)
SENSOR_Z_SEVERE = 4.5             # |robust z| >= 4.5 -> severe sensor anomaly
MIN_SEVERE_SENSORS_FOR_CRITICAL = 1  # Any severe sensor anomaly escalates to Critical

PERSIST_WINDOW = 5                # Cycles checked for persistent anomalies
PERSIST_MIN_ANOMALOUS_CYCLES = 3  # >= 3 anomalous cycles within last 5 cycles

RISK_COLORS: Dict[str, str] = {
    "Normal": "#159654",
    "Warning": "#d97706",
    "Critical": "#dc2626",
}

RISK_BG_COLORS: Dict[str, str] = {
    "Normal": "#e8f9ee",
    "Warning": "#fff4e0",
    "Critical": "#fdecec",
}

RISK_BORDER_COLORS: Dict[str, str] = {
    "Normal": "#a7e3be",
    "Warning": "#ffd58a",
    "Critical": "#f5b5b5",
}

PROTOTYPE_DISCLAIMER = (
    "Prototype decision-support output generated on historical NASA C-MAPSS data. "
    "Thresholds are research policies, NOT certified aviation safety or airworthiness limits."
)
