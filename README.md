# AeroGuard 🛩️ — Aircraft Engine Intelligence & Predictive Maintenance

> **ElevanceSkills Internship Project — All 6/6 Tasks Completed & Integrated**  
> Built on the public **NASA C-MAPSS** turbofan engine degradation descriptive datasets
> (`data/test_FD001..FD004_descriptive.csv`, 104,897 rows across 707 engines).

- **Live Dashboard (Public, No Login):** https://aeroguard-engine-intelligence.streamlit.app/
- **GitHub Repository (Public):** https://github.com/priyanshikanwar93-eng/AeroGuard
- **Automated Test Suite:** **87 / 87 passing** (`pytest -v`)
- **Dataset Credit:** NASA Ames Prognostics Data Repository (C-MAPSS Turbofan Engine Degradation Simulation Dataset)

> [!NOTE]
> Prototype decision-support system for educational/research demonstration on historical NASA C-MAPSS
> turbofan sensor data. All thresholds, health weights, and maintenance actions are engineered
> prototype policies — **NOT** certified aviation maintenance or airworthiness advice.

---

## Completed Tasks (6 / 6 Integrated)

| # | Internship Task | Status | Key Module(s) |
|---|---|---|---|
| **0** | Data Validation & Leakage-Free Baseline (`°R` units, `GroupShuffleSplit`, `sklearn 1.9.0`) | ✅ Done | `src/data_loader.py`, `src/config.py`, `scripts/train_baseline.py` |
| **1** | **Engine Failure Risk Detection** (`Normal / Warning / Critical`, alerts, reasons, fleet table) | ✅ Done | `src/risk.py`, `src/sensor_monitor.py` |
| **2** | **Sensor Anomaly Detection** (Regime-aware Isolation Forest + per-sensor attribution + 3-mode sandbox) | ✅ Done | `src/anomaly.py`, `scripts/train_anomaly.py` |
| **3** | **RUL Prediction Improvement** (96–103 causal features, PCA Health Index, 5-model benchmark) | ✅ Done | `src/features.py`, `src/rul_model.py`, `scripts/train_models.py` |
| **4** | **Engine Health Score** (0–100 weighted composite score, 4 bands, gauge & cycle trend) | ✅ Done | `src/health.py` |
| **5** | **Real-Time Engine Monitoring** (Simulated cycle-by-cycle replay, Start/Pause/Step/Reset) | ✅ Done | `src/replay.py` |
| **6** | **Predictive Maintenance System** (4 explainable actions, conflicting-signal logic, alert history, CSV export) | ✅ Done | `src/maintenance.py`, `src/pipeline.py`, `app.py` |

---

## Unified Architecture

```mermaid
flowchart LR
    CSV["data/test_FD001..FD004_descriptive.csv"] --> DL["src/data_loader.py<br/>Validated headers & sorting"]
    DL --> RPL["src/replay.py (Task 5)<br/>Simulated Cycle Cursor"]
    RPL --> PIPE["src/pipeline.py<br/>Single EngineSnapshot"]
    PIPE --> FE["src/features.py<br/>Causal rolling/lag/PCA features"]
    FE --> RUL["src/rul_model.py (Task 3)<br/>Improved vs Baseline RUL"]
    PIPE --> ANO["src/anomaly.py (Task 2)<br/>Isolation Forest + MAD z-score"]
    RUL --> RSK["src/risk.py (Task 1)<br/>Normal / Warning / Critical"]
    ANO --> RSK
    RUL --> HLT["src/health.py (Task 4)<br/>0-100 Health Score"]
    ANO --> HLT
    RSK --> MNT["src/maintenance.py (Task 6)<br/>4 Actions + Conflict Logic"]
    HLT --> MNT
    ANO --> MNT
    MNT --> UI["app.py — 8-Page Streamlit Dashboard"]
```

**Single-snapshot invariant:** Every KPI card, chart, gauge, badge, sensor table, and maintenance decision renders from one immutable `EngineSnapshot` for the exact same `(dataset, engine_id, current_cycle)`.

---

## Real Measured Results (Zero Fabricated Numbers)

### Task 3 — RUL Prediction Improvement (`reports/model_evaluation.json`)
All models evaluated on the **exact same held-out engine IDs** (`GroupShuffleSplit(test_size=0.2, random_state=42)` — zero engine leakage). Target is uncapped raw RUL for strictly apples-to-apples comparison against `baseline-gbr-v1.0` (6 original temperature features):

| Subset | Train / Test Engines | Regimes | Engineered Features | Winning Algorithm | Bundle Size | Baseline RMSE → Improved RMSE | Baseline MAE → Improved MAE | Baseline R² → Improved R² |
|---|---:|---:|---:|---|---:|---|---|---|
| `FD001` | 80 / 20 | 1 | 96 | `random_forest` | 1.1 MB | `36.99` → **`32.79` (-11.4%)** | `29.18` → **`23.59` (-19.1%)** | `0.5811` → **`0.6708`** |
| `FD002` | 207 / 52 | 6 | 96 | `random_forest` | 2.0 MB | `40.60` → **`37.27` (-8.2%)** | `32.77` → **`28.95` (-11.7%)** | `0.5684` → **`0.6364`** |
| `FD003` | 80 / 20 | 1 | 103 | `hist_gbr` | 439 KB | `86.45` → **`72.35` (-16.3%)** | `66.21` → **`51.04` (-22.9%)** | `0.2581` → **`0.4805`** |
| `FD004` | 198 / 50 | 6 | 103 | `random_forest` | 2.1 MB | `87.99` → **`71.33` (-18.9%)** | `67.43` → **`51.79` (-23.2%)** | `0.2853` → **`0.5303`** |

> *Leakage audit note:* Naive random row-splitting (tracked as an audit-only comparison) artificially lowered `FD003` baseline MAE from `66.21` to `49.19` and `FD004` from `67.43` to `58.31` by leaking rows of the same engine across train and test. All deployed models use strict held-out engine IDs (`GroupShuffleSplit`).

### Task 2 — Sensor Anomaly Detection (`reports/anomaly_evaluation.json`)
Regime-aware `IsolationForest(n_estimators=200, contamination=0.02)` + per-sensor robust median/MAD attribution fitted strictly on healthy-reference training rows (constant, near-constant, and ultra-discrete step-quantized channels excluded):

| Subset | Active Sensors | Healthy Test Global FP % | Healthy Test Any FP % | Healthy Test Severe FP % | Late-Life (`RUL <= 30`) Global Detect % | Late-Life (`RUL <= 30`) Any Detect % |
|---|---:|---:|---:|---:|---:|---:|
| `FD001` | 12 | 2.94% | 4.87% | **0.00%** | **100.0%** (`n=73`) | **100.0%** |
| `FD002` | 12 | 2.74% | 3.91% | **0.00%** | 91.67% (`n=216`) | **92.59%** |
| `FD003` | 13 | **0.00%** | 0.64% | **0.00%** | **100.0%** (`n=51`) | **100.0%** |
| `FD004` | 13 | 1.14% | 2.04% | **0.00%** | 96.31% (`n=217`) | **98.16%** |

---

## Policy Specifications

- **Task 1 — Failure Risk (`src/config.py`, `src/risk.py`)**: `Critical` if `RUL <= 30` or any severe sensor anomaly (`|z| >= 4.5σ`); `Warning` if `30 < RUL <= 70`, warning sensor (`|z| >= 3.0σ`), or persistent streak (`>= 3` of last `5` cycles); otherwise `Normal`.
- **Task 4 — Engine Health Score (`src/health.py`)**: Bounded `[0, 100]` composite score: **45%** RUL remaining (`cap = 150 cyc`) + **30%** sensor stability + **15%** anomaly score + **10%** cycle exposure (`subset p95 training lifecycle`). Bands: `Healthy (80–100)`, `Monitor (60–79)`, `Warning (35–59)`, `Critical (0–34)`.
- **Task 5 — Simulated Replay (`src/replay.py`)**: Clearly labeled historical dataset replay in ascending cycle order (`Start / Pause / Step / Reset`, speed `0.25–2.0s`, step `1/5/10` cycles). Switching dataset/engine resets playback cleanly; end-of-stream auto-pauses.
- **Task 6 — Predictive Maintenance (`src/maintenance.py`)**: Four deterministic actions (`Routine monitoring`, `Schedule inspection`, `Urgent maintenance`, `Immediate engineering review`). Explicitly detects **conflicting signals**:
  - High RUL (`> 70`) + severe/multivariate anomaly → **Immediate engineering review**
  - Low RUL (`<= 30`) + calm sensors (`max |z| < 2.0σ`) → **Urgent maintenance** with explicit wear-driven explanation

---

## Key Engineering Safeguards
1. All model bundles are trained reproducibly under pinned `scikit-learn==1.9.0` with zero silent fallback to synthetic data or heuristic RUL formulas.
2. Explicit 27-header CSV validation, numeric/null/duplicate checks, deterministic `(unit, cycle)` sorting, and strict target (`RUL`) separation from input features `X`.
3. Strict named feature-column order validation at inference time (no positional slicing or padding).
4. Physical units displayed accurately as **`°R` (Rankine)**, **`psia`**, and **`rpm`**, with live deviation-driven sensor status pills and color-coded risk/maintenance banners.
5. Styled both BaseWeb (`Streamlit 1.37–1.5x`) and React Aria (`Streamlit 1.6x+`) sidebar selectboxes for crisp dark-navy contrast in local and cloud deployments.

---

## Dashboard Pages (8 Integrated Views)
1. **🏠 Dashboard** — 5-KPI strip, Task 1 risk banner, normalized sensor trends, Engine Overview, live sensor status pills, RUL & Health Score gauges, health trend, subsystem variability, Fleet Risk bar, Risk Brief.
2. **📡 Real-Time Monitor** — Simulated cycle-by-cycle replay console with Start/Pause/Step/Reset, progress bar, synchronized KPIs, dual live RUL & Health charts, and active abnormal sensors.
3. **🚨 Failure Risk** — RUL-only vs Sensor-only vs Combined breakdown, risk trajectory, per-sensor deviation table, filterable fleet-wide risk table (all 707 engines).
4. **🔍 Anomaly Detection** — Global multivariate IF score timeline, per-sensor robust z-score bar chart, explicit attribution type (`None` / `Sensor-Specific` / `Global Multivariate` / `Both`), validation metrics table.
5. **📈 Engine Monitoring** — Single-sensor inspection with healthy reference band & anomaly markers + multi-sensor normalized overlay.
6. **📊 Model Evaluation** — Winning model KPIs, active vs baseline vs actual RUL plot, 5-model benchmark table & chart, top feature importances, per-engine test metrics, FD001–FD004 summary.
7. **🔧 Maintenance** — Task 6 decision card with conflicting-signal callout, trigger rules, cumulative alert history log, downloadable CSV maintenance report.
8. **🗄️ Sensor Data** — Validated raw readings table, CSV download, descriptive statistics, dataset integrity audit & excluded channels.

---

## Project Structure

```text
AeroGuard/
├── app.py                              # Unified 8-page Streamlit dashboard
├── requirements.txt                    # Pinned compatible dependencies (sklearn 1.9.0)
├── runtime.txt                         # Python 3.12 runtime pin
├── .streamlit/config.toml              # Light-theme contrast config
├── data/                               # Original NASA C-MAPSS test_FD001..FD004 CSVs
├── models/
│   ├── FD001..FD004/                   # baseline_bundle, anomaly_detector, improved_bundle
│   ├── baseline_metadata.json
│   └── improved_metadata.json
├── notebooks/
│   └── aeroguard_evaluation.ipynb      # Reproducible end-to-end evaluation notebook
├── reports/                            # Real measured evaluation JSON & CSV reports
├── screenshots/                        # Verified dashboard screenshots
├── scripts/
│   ├── train_baseline.py               # Reproducible baseline training CLI
│   ├── train_anomaly.py                # Reproducible Isolation Forest training CLI
│   └── train_models.py                 # Reproducible Task 3 multi-model benchmark CLI
├── src/
│   ├── config.py                       # Schema, units (°R/psia/rpm) & policy thresholds
│   ├── data_loader.py                  # Strict validation, sorting & target separation
│   ├── features.py                     # Baseline 6-feat + causal 96-103 feat PCA builder
│   ├── sensor_monitor.py               # Regime-aware median/MAD baselines
│   ├── anomaly.py                      # Task 2 Isolation Forest + attribution + sandbox
│   ├── rul_model.py                    # Strict-schema baseline & improved model loaders
│   ├── risk.py                         # Task 1 risk classification & fleet summary
│   ├── health.py                       # Task 4 0-100 health score & trend
│   ├── replay.py                       # Task 5 simulated replay state machine
│   ├── maintenance.py                  # Task 6 explainable rules & alert history
│   └── pipeline.py                     # Single EngineSnapshot orchestrator
└── tests/                              # 9 pytest modules (87 passing tests)
```

---

## Quick Start (Local Setup & Reproducibility)

```bash
git clone https://github.com/priyanshikanwar93-eng/AeroGuard.git
cd AeroGuard
pip install -r requirements.txt

# Verify saved bundles (or run scripts to retrain deterministically)
python scripts/train_baseline.py --verify-only
# python scripts/train_baseline.py
# python scripts/train_anomaly.py
# python scripts/train_models.py

# Run complete test suite (85 tests)
pytest -v

# Launch dashboard
streamlit run app.py
```

---

## Screenshots (Captured Live on Streamlit Cloud)

| View | Screenshot |
|---|---|
| Unified Dashboard (All 6 Tasks, 5-KPI Strip, Dark-Navy Sidebar) | ![Live Dashboard](screenshots/live_01_dashboard_all6.png) |
| Engine Health Score Gauge (`97.1/100`) | ![Health Gauge](screenshots/live_02_health_gauge.png) |
| Simulated Real-Time Monitor (`Reset → Step → Step`: Cycle `11 / 31`) | ![Real-Time Monitor](screenshots/live_03_realtime_monitor.png) |
| Sensor Anomaly Detection (Isolation Forest + Robust z-scores) | ![Anomaly Detection](screenshots/live_04_anomaly_detection.png) |
| Model Evaluation Benchmark (`random_forest`, RMSE `-11.4%`) | ![Model Evaluation](screenshots/live_05_model_evaluation.png) |
| Predictive Maintenance — Conflicting Signals (`Immediate engineering review`) | ![Maintenance Conflict](screenshots/live_06_maintenance_conflict.png) |
| Predictive Maintenance — Nominal (`Routine monitoring`) | ![Maintenance Nominal](screenshots/live_07_maintenance_nominal.png) |

---

## Known Limitations
- The shipped dataset (`data/test_FD001..FD004_descriptive.csv`) contains truncated NASA C-MAPSS test trajectories (minimum `RUL` is 6–7 cycles, not `0`). Adding companion `train_FD001..FD004` run-to-failure files would further improve late-life (`RUL < 20`) accuracy.
- Real-Time Monitoring replays historical CSV rows — it is **not** connected to live aircraft telemetry.
- Anomaly Simulation Sandbox injects faults strictly in memory for testing/demonstration; source CSVs are never modified.
- `FD003` and `FD004` contain two simultaneous fault modes and long lifecycles (up to 486 cycles), explaining why their absolute RMSE (~71–72 cycles) remains higher than single-fault `FD001`/`FD002` (~33–37 cycles).
