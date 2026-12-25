"""AeroGuard — Aircraft Engine Intelligence Dashboard.

Integrated NASA C-MAPSS turbofan monitoring & predictive maintenance platform with:
- Validated CSV loading (strict headers, explicit sorting, RUL separated from X)
- Reproducible baseline Gradient Boosting models trained on held-out engine IDs
- Task 1: Engine Failure Risk Detection (Normal / Warning / Critical, predicted
  RUL, operating-regime-aware sensor anomaly indicators, alerts & explanations)
"""

from __future__ import annotations

import datetime as dt
import html
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.anomaly import load_anomaly_detector
from src.config import (
    CATEGORY_MAP,
    PROTOTYPE_DISCLAIMER,
    REPORTS_DIR,
    RISK_BG_COLORS,
    RISK_BORDER_COLORS,
    RISK_COLORS,
    RUL_CRITICAL_THRESHOLD,
    RUL_WARNING_THRESHOLD,
    SENSOR_LABELS,
    SENSOR_UNITS,
    SUBSYSTEM_COLORS,
    SUPPORTED_DATASETS,
)
from src.data_loader import SchemaValidationError, load_dataset
from src.pipeline import EngineSnapshot, evaluate_snapshot
from src.replay import ReplayState
from src.risk import evaluate_fleet_latest_risk
from src.rul_model import ModelArtifactError, load_baseline_bundle, load_improved_bundle

TEXT_DARK = "#10182c"
RISK_ICONS = {"Normal": "🟢", "Warning": "🟡", "Critical": "🔴"}


def styled_layout(**overrides):
    layout = {
        "plot_bgcolor": "white",
        "paper_bgcolor": "white",
        "font": dict(color=TEXT_DARK),
        "xaxis": dict(color=TEXT_DARK, gridcolor="#e5e9f2", title_font=dict(color=TEXT_DARK)),
        "yaxis": dict(color=TEXT_DARK, gridcolor="#e5e9f2", title_font=dict(color=TEXT_DARK)),
        "legend": dict(font=dict(color=TEXT_DARK)),
    }
    layout.update(overrides)
    return layout


st.set_page_config(
    page_title="AeroGuard | Aircraft Engine Intelligence",
    page_icon="🛩️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# CUSTOM CSS (explicit dark text on light cards for OS dark-mode resilience)
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stApp { background-color: #f4f6fb; color: #10182c; }
    section[data-testid="stSidebar"] { background-color: #0b1730; }
    section[data-testid="stSidebar"] * { color: #e7ecf7 !important; }
    /* Force dark navy surface on every selectbox/combobox layer:
       both legacy BaseWeb (Streamlit 1.37–1.5x) and React Aria (Streamlit 1.6x+). */
    section[data-testid="stSidebar"] [data-baseweb="select"] > div,
    section[data-testid="stSidebar"] [data-baseweb="select"] > div > div,
    section[data-testid="stSidebar"] [data-baseweb="select"] input,
    section[data-testid="stSidebar"] [data-baseweb="base-input"],
    section[data-testid="stSidebar"] .react-aria-ComboBox,
    section[data-testid="stSidebar"] .react-aria-ComboBox div[role="group"],
    section[data-testid="stSidebar"] div[role="group"][data-rac],
    section[data-testid="stSidebar"] input[role="combobox"],
    section[data-testid="stSidebar"] input[data-rac],
    section[data-testid="stSidebar"] .stSelectbox [role="combobox"],
    section[data-testid="stSidebar"] .stMultiSelect [role="combobox"] {
        background-color: #16233f !important;
        background: #16233f !important;
        color: #e7ecf7 !important;
        -webkit-text-fill-color: #e7ecf7 !important;
        border-color: #2c416e !important;
    }
    section[data-testid="stSidebar"] .react-aria-ComboBox button,
    section[data-testid="stSidebar"] div[role="group"][data-rac] button {
        background-color: #16233f !important;
        color: #e7ecf7 !important;
        border-color: #2c416e !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] svg,
    section[data-testid="stSidebar"] .react-aria-ComboBox svg,
    section[data-testid="stSidebar"] div[role="group"][data-rac] svg {
        fill: #e7ecf7 !important;
        color: #e7ecf7 !important;
    }
    div[data-baseweb="popover"] ul[role="listbox"],
    div[data-baseweb="popover"] li[role="option"],
    div.react-aria-Popover [role="listbox"],
    div.react-aria-Popover [role="option"],
    div[data-rac][role="listbox"],
    div[data-rac][role="option"] {
        background-color: #16233f !important;
        color: #e7ecf7 !important;
    }
    div[data-baseweb="popover"] li[role="option"]:hover,
    div[data-baseweb="popover"] li[aria-selected="true"],
    div.react-aria-Popover [role="option"][data-focused="true"],
    div.react-aria-Popover [role="option"][aria-selected="true"],
    div[data-rac][role="option"][data-focused="true"],
    div[data-rac][role="option"][aria-selected="true"] {
        background-color: #254078 !important;
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] button {
        background-color: #16233f !important; border: 1px solid #355087 !important;
        color: #e7ecf7 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] details,
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
        background-color: #101f3d !important;
        border-color: #2c416e !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCheckbox"] label span {
        border-color: #93a8cf !important;
    }
    .hero-banner {
        background: linear-gradient(120deg, #0d2c66 0%, #123a86 55%, #1b4fb8 100%);
        border-radius: 16px; padding: 24px 30px; color: white !important; margin-bottom: 18px;
    }
    .hero-banner * { color: white !important; }
    .hero-title { font-size: 27px; font-weight: 800; margin: 0; }
    .hero-sub { opacity: 0.9; margin-top: 4px; font-size: 14px; }
    .kpi-card, .panel-card {
        background: #ffffff !important; color: #10182c !important;
        border-radius: 14px; padding: 16px 18px;
        box-shadow: 0 1px 3px rgba(20,30,60,0.08); border: 1px solid #e6ebf5;
        margin-bottom: 14px;
    }
    .kpi-card table, .panel-card table { color: #10182c !important; width: 100%; border-collapse: collapse; }
    .kpi-card td, .panel-card td, .kpi-card th, .panel-card th {
        color: #10182c !important; padding: 6px 2px; border-bottom: 1px solid #f0f3fa;
    }
    .kpi-label { color: #5b6577 !important; font-size: 12.5px; font-weight: 700; letter-spacing: 0.2px; }
    .kpi-value { font-size: 25px; font-weight: 800; color: #10182c !important; margin: 4px 0 2px 0; }
    .kpi-sub { color: #6c7689 !important; font-size: 12px; }
    .kpi-up { color: #159654 !important; font-weight: 700; font-size: 12px; }
    .kpi-down { color: #dc2626 !important; font-weight: 700; font-size: 12px; }
    .panel-title { font-size: 16px; font-weight: 800; color: #10182c !important; margin-bottom: 2px; }
    .panel-sub { color: #6c7689 !important; font-size: 12.5px; margin-bottom: 6px; }
    .status-pill {
        display:inline-block; padding:3px 10px; border-radius:20px;
        font-size:12px; font-weight:700;
    }
    .cat-box {
        border-radius: 10px; padding: 12px 14px; color: white !important; font-weight: 700;
        margin-bottom: 10px; font-size: 13px;
    }
    .cat-box * { color: white !important; }
    .risk-banner {
        border-radius: 12px; padding: 15px 18px; margin-bottom: 14px; border-width: 1px; border-style: solid;
    }
    .sim-banner {
        background: #fff3e0 !important; color: #9a3412 !important;
        border: 2px dashed #ea580c; border-radius: 12px; padding: 12px 16px; margin-bottom: 14px;
        font-size: 13.5px; font-weight: 600;
    }
    .info-box {
        background:#eaf3ff !important; color:#0b3d8a !important; border:1px solid #cfe4ff;
        border-radius:12px; padding:12px 16px; font-size:13px; margin-top: 8px;
    }
    .ai-box {
        background:#0b1730 !important; color:#e7ecf7 !important; border-radius:14px;
        padding:18px 22px; margin-top:6px;
    }
    .ai-box * { color:#e7ecf7 !important; }
    .ai-box b { color:#7dd3fc !important; }
    .ai-box li { margin-bottom: 5px; }
    .disclaimer {
        color: #64748b !important; font-size: 11.5px; margin-top: 8px; font-style: italic;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# CACHED LOADERS (explicit errors — no silent synthetic/heuristic fallback)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_dataset(fd_choice: str):
    return load_dataset(fd_choice)


@st.cache_resource(show_spinner=False)
def get_model_bundle(fd_choice: str):
    return load_baseline_bundle(fd_choice)


@st.cache_resource(show_spinner=False)
def get_anomaly_detector(fd_choice: str):
    return load_anomaly_detector(fd_choice)


@st.cache_resource(show_spinner=False)
def get_improved_bundle(fd_choice: str):
    return load_improved_bundle(fd_choice)


@st.cache_data(show_spinner=False)
def get_model_eval_report() -> Dict[str, object]:
    path = os.path.join(REPORTS_DIR, "model_evaluation.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def get_anomaly_report() -> Dict[str, object]:
    path = os.path.join(REPORTS_DIR, "anomaly_evaluation.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def get_fleet_summary(fd_choice: str) -> pd.DataFrame:
    data = get_dataset(fd_choice)
    bundle = get_model_bundle(fd_choice)
    return evaluate_fleet_latest_risk(data.df, bundle)


def compute_subsystem_shares(engine_df: pd.DataFrame) -> Dict[str, float]:
    """Compute relative normalized variability across NASA C-MAPSS subsystems."""
    scores: Dict[str, float] = {}
    for cat, sensors in CATEGORY_MAP.items():
        cols = [c for c in sensors if c in engine_df.columns]
        cvs = []
        for c in cols:
            series = engine_df[c]
            mean_abs = max(abs(float(series.mean())), 1e-6)
            cvs.append(float(series.std(ddof=0)) / mean_abs)
        scores[cat] = max(float(np.mean(cvs)) if cvs else 0.0, 1e-6)
    total = sum(scores.values())
    return {cat: round(v / total * 100.0, 1) for cat, v in scores.items()}


def render_risk_banner(snap: EngineSnapshot) -> None:
    r = snap.risk
    esc_tag = (
        f" &nbsp;<span class='status-pill' style='background:#fdecec;color:#b91c1c;'>"
        f"Escalated from {html.escape(r.rul_only_level)} by sensor anomaly</span>"
        if r.escalated_by_sensors
        else ""
    )
    reasons_html = "".join(f"<li>{html.escape(line)}</li>" for line in r.reasons)
    st.markdown(
        f'<div class="risk-banner" style="background:{r.bg_color};border-color:{r.border_color};color:{TEXT_DARK};">'
        f'<div style="font-size:16px;font-weight:800;color:{r.color};">'
        f'{RISK_ICONS[r.risk_level]} {html.escape(r.risk_level.upper())} RISK — {html.escape(r.maintenance_alert)}{esc_tag}</div>'
        f'<div style="margin:6px 0 8px 0;font-size:13.5px;color:{TEXT_DARK};">'
        f'<b>Engine #{r.engine_id:02d}</b> &middot; Cycle <b>{r.cycle}</b> &middot; '
        f'Predicted RUL: <b>{r.predicted_rul:.1f} cycles</b> &middot; '
        f'Primary Driver: <b>{html.escape(r.primary_driver)}</b></div>'
        f'<div style="font-size:13px;color:{TEXT_DARK};"><b>Recommended action:</b> {html.escape(r.alert_action)}</div>'
        f'<ul style="font-size:12.5px;color:{TEXT_DARK};margin:8px 0 4px 18px;">{reasons_html}</ul>'
        f'<div class="disclaimer">{html.escape(r.disclaimer)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_maintenance_card(snap: EngineSnapshot) -> None:
    m = snap.maintenance
    conflict_html = (
        f"<div style='background:#fef3c7;border:1px solid #f59e0b;border-radius:8px;"
        f"padding:8px 12px;margin:8px 0;font-size:12.5px;color:#78350f;'>"
        f"<b>⚡ {html.escape(m.conflict_note)}</b></div>"
        if m.conflicting_signal
        else ""
    )
    triggers_html = "".join(f"<li>{html.escape(t)}</li>" for t in m.trigger_rules)
    sensors_txt = ", ".join(html.escape(s) for s in m.affected_sensors[:5]) or "None"
    # Keep HTML free of blank lines and leading indentation so Markdown never treats <ul> as a code block.
    card_html = (
        f'<div class="risk-banner" style="background:{m.bg_color};border-color:{m.border_color};color:{TEXT_DARK};">'
        f'<div style="font-size:16px;font-weight:800;color:{m.color};">'
        f'{m.icon} Predictive Maintenance Decision (Task 6): {html.escape(m.action)}'
        f' &nbsp;<span class="status-pill" style="background:white;color:{m.color};border:1px solid {m.border_color};">Urgency: {html.escape(m.urgency)}</span>'
        f'</div>'
        f'<div style="margin:6px 0;font-size:13px;color:{TEXT_DARK};">'
        f'<b>Engine #{m.engine_id:02d}</b> &middot; Cycle <b>{m.cycle}</b> &middot; '
        f'Window: <b>{html.escape(m.inspection_window)}</b> &middot; '
        f'Affected sensors: <b>{sensors_txt}</b></div>'
        f'{conflict_html}'
        f'<ul style="font-size:12.5px;margin:6px 0 4px 18px;color:{TEXT_DARK};">{triggers_html}</ul>'
        f'<div class="disclaimer">{html.escape(m.disclaimer)}</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_recommendation_box(snap: EngineSnapshot) -> None:
    r = snap.risk
    ind = snap.sensor_indicators
    tips = [html.escape(r.alert_action)]
    if ind.abnormal_sensors:
        top_names = ", ".join(
            f"{html.escape(d.label)} ({d.z_score:+.1f}σ {html.escape(d.direction)})"
            for d in ind.abnormal_sensors[:3]
        )
        tips.append(f"Inspect abnormal sensor channel(s) first: <b>{top_names}</b>.")
    else:
        tips.append(
            f"All {ind.active_sensor_count} active sensors sit within normal operating-regime reference bounds "
            f"(regime {ind.regime_id})."
        )
    tips.append(
        f"Risk thresholds: Critical &le; {RUL_CRITICAL_THRESHOLD:.0f} cyc &middot; "
        f"Warning &le; {RUL_WARNING_THRESHOLD:.0f} cyc &middot; "
        f"Sensor |z| &ge; 3.0σ (Warning) / &ge; 4.5σ (Severe)."
    )
    bullets = "".join(f"<li>{t}</li>" for t in tips)
    st.markdown(
        f'<div class="ai-box">'
        f'<div style="font-size:16.5px;font-weight:800;">🤖 Engine Failure Risk Brief (Task 1)</div>'
        f'<div style="margin:5px 0 10px 0;opacity:.85;font-size:13px;">'
        f'Engine #{snap.engine_id:02d} &middot; {html.escape(snap.subset)} &middot; Cycle {snap.current_cycle}/{snap.max_cycle}'
        f' &middot; Status: <b>{html.escape(r.risk_level)}</b></div>'
        f'<ul style="font-size:13.5px;margin:0;padding-left:18px;">{bullets}</ul>'
        f'</div>',
        unsafe_allow_html=True,
    )


def make_rul_trajectory_chart(snap: EngineSnapshot, show_actual: bool = False) -> go.Figure:
    traj = snap.trajectory_df
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=traj["cycle"],
            y=traj["predicted_rul"],
            mode="lines",
            name=f"Active RUL ({snap.active_model_version})",
            line=dict(color="#1d4ed8", width=2.4),
        )
    )
    if "baseline_rul" in traj.columns and snap.active_model_version != "baseline-gbr-v1.0":
        fig.add_trace(
            go.Scatter(
                x=traj["cycle"],
                y=traj["baseline_rul"],
                mode="lines",
                name="Baseline GBR (6 features)",
                line=dict(color="#64748b", width=1.6, dash="dot"),
            )
        )
    # Highlight Warning and Critical cycles directly on the trajectory.
    crit_pts = traj[traj["risk_level"] == "Critical"]
    warn_pts = traj[traj["risk_level"] == "Warning"]
    if not warn_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=warn_pts["cycle"],
                y=warn_pts["predicted_rul"],
                mode="markers",
                name="Warning risk cycle",
                marker=dict(color="#d97706", size=6, symbol="circle"),
            )
        )
    if not crit_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=crit_pts["cycle"],
                y=crit_pts["predicted_rul"],
                mode="markers",
                name="Critical risk cycle",
                marker=dict(color="#dc2626", size=7, symbol="x"),
            )
        )
    if show_actual and "actual_rul" in traj.columns:
        fig.add_trace(
            go.Scatter(
                x=traj["cycle"],
                y=traj["actual_rul"],
                mode="lines",
                name="Actual RUL (Ground Truth)",
                line=dict(color="#159654", width=2, dash="dash"),
            )
        )
    fig.add_hline(
        y=RUL_CRITICAL_THRESHOLD,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Critical ({RUL_CRITICAL_THRESHOLD:.0f})",
        annotation_position="bottom left",
    )
    fig.add_hline(
        y=RUL_WARNING_THRESHOLD,
        line_dash="dot",
        line_color="#d97706",
        annotation_text=f"Warning ({RUL_WARNING_THRESHOLD:.0f})",
        annotation_position="top left",
    )
    fig.update_layout(
        **styled_layout(
            height=330,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_title="Engine Cycle",
            yaxis_title="Remaining Useful Life (cycles)",
            legend=dict(
                font=dict(color=TEXT_DARK),
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
        )
    )
    return fig


def make_health_gauge(snap: EngineSnapshot) -> go.Figure:
    h = snap.health
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=h.score,
            number={"suffix": "/100", "font": {"size": 24, "color": TEXT_DARK}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": TEXT_DARK},
                "bar": {"color": h.color},
                "bgcolor": "#eef1f8",
                "steps": [
                    {"range": [0, 35], "color": "#fdecec"},
                    {"range": [35, 60], "color": "#fff4e0"},
                    {"range": [60, 80], "color": "#eaf3ff"},
                    {"range": [80, 100], "color": "#e8f9ee"},
                ],
                "threshold": {"line": {"color": "#10182c", "width": 3}, "thickness": 0.75, "value": h.score},
            },
            domain={"x": [0, 1], "y": [0, 1]},
        )
    )
    fig.update_layout(height=225, margin=dict(l=26, r=26, t=28, b=8), paper_bgcolor="white", font=dict(color=TEXT_DARK))
    return fig


def make_health_trend_chart(snap: EngineSnapshot) -> go.Figure:
    traj = snap.trajectory_df
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=traj["cycle"],
            y=traj["health_score"],
            mode="lines",
            name="Health Score (0–100)",
            line=dict(color="#159654", width=2.4),
            fill="tozeroy",
            fillcolor="rgba(21,150,84,0.08)",
        )
    )
    fig.add_hline(y=80, line_dash="dot", line_color="#159654", annotation_text="Healthy (80)", annotation_position="top left")
    fig.add_hline(y=60, line_dash="dot", line_color="#2563eb", annotation_text="Monitor (60)", annotation_position="top left")
    fig.add_hline(y=35, line_dash="dash", line_color="#dc2626", annotation_text="Critical (35)", annotation_position="bottom left")
    fig.update_layout(
        **styled_layout(
            height=265,
            margin=dict(l=10, r=10, t=18, b=10),
            xaxis_title="Engine Cycle",
            yaxis=dict(range=[0, 105], color=TEXT_DARK, gridcolor="#e5e9f2", title="Health Score", title_font=dict(color=TEXT_DARK)),
        )
    )
    return fig


def make_rul_gauge(snap: EngineSnapshot) -> go.Figure:
    r = snap.risk
    axis_max = max(200.0, snap.predicted_rul * 1.25, 100.0)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=snap.predicted_rul,
            number={"suffix": " cyc", "font": {"size": 24, "color": TEXT_DARK}},
            gauge={
                "axis": {"range": [0, axis_max], "tickcolor": TEXT_DARK},
                "bar": {"color": r.color},
                "bgcolor": "#eef1f8",
                "steps": [
                    {"range": [0, RUL_CRITICAL_THRESHOLD], "color": "#fdecec"},
                    {"range": [RUL_CRITICAL_THRESHOLD, RUL_WARNING_THRESHOLD], "color": "#fff4e0"},
                    {"range": [RUL_WARNING_THRESHOLD, axis_max], "color": "#e8f9ee"},
                ],
                "threshold": {
                    "line": {"color": "#10182c", "width": 3},
                    "thickness": 0.75,
                    "value": snap.predicted_rul,
                },
            },
            domain={"x": [0, 1], "y": [0, 1]},
        )
    )
    fig.update_layout(
        height=215,
        margin=dict(l=16, r=16, t=24, b=6),
        paper_bgcolor="white",
        font=dict(color=TEXT_DARK),
    )
    return fig


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div style='display:flex;align-items:center;gap:10px;padding:4px 0 14px 0;'>"
        "<span style='font-size:26px;'>🛩️</span>"
        "<div><div style='font-size:20px;font-weight:800;'>AeroGuard</div>"
        "<div style='font-size:11px;opacity:.75;'>Aircraft Engine Intelligence</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "📡 Real-Time Monitor",
            "🚨 Failure Risk",
            "🔍 Anomaly Detection",
            "📈 Engine Monitoring",
            "📊 Model Evaluation",
            "🔧 Maintenance",
            "🗄️ Sensor Data",
        ],
        label_visibility="collapsed",
        key="nav_page",
    )

    st.markdown("---")
    st.markdown("**Dataset & Engine Selection**")
    fd_choice = st.selectbox(
        "Dataset", list(SUPPORTED_DATASETS), key="fd_choice"
    )

    try:
        dataset_bundle = get_dataset(fd_choice)
        model_bundle = get_model_bundle(fd_choice)
        improved_bundle = get_improved_bundle(fd_choice)
        anomaly_detector = get_anomaly_detector(fd_choice)
        fleet_df = get_fleet_summary(fd_choice)
    except (SchemaValidationError, ModelArtifactError, RuntimeError) as err:
        st.error(f"AeroGuard startup validation failed: {err}")
        st.stop()

    model_mode = st.radio(
        "RUL Model Version",
        ["Improved (Task 3)", "Baseline (6-feat)"],
        horizontal=True,
        key="model_mode",
    )
    use_improved = model_mode.startswith("Improved")

    fleet_risk_map = dict(zip(fleet_df["unit"].astype(int), fleet_df["risk_level"]))
    unit_ids = sorted(dataset_bundle.df["unit"].unique().astype(int).tolist())
    engine_id = st.selectbox(
        "Engine ID",
        unit_ids,
        format_func=lambda u: f"{RISK_ICONS.get(fleet_risk_map.get(u, 'Normal'), '⚪')} Engine #{int(u):02d} ({fleet_risk_map.get(u, '-')})",
        key="engine_id",
    )

    eng_cycles = (
        dataset_bundle.df.loc[dataset_bundle.df["unit"] == int(engine_id), "cycle"]
        .sort_values()
        .astype(int)
        .tolist()
    )

    if "replay_state" not in st.session_state:
        st.session_state["replay_state"] = ReplayState(speed_sec=0.5, step_size=5)
    replay_state: ReplayState = st.session_state["replay_state"]
    replay_state.sync_selection(fd_choice, int(engine_id), len(eng_cycles), start_at_end=True)

    min_c, max_c = eng_cycles[0], eng_cycles[-1]
    slider_key = f"cycle_slider_{fd_choice}_{engine_id}"

    # Sidebar playback buttons (also mirrored prominently on Real-Time Monitor page).
    st.markdown("**Playback Controls (Simulated)**")
    pb1, pb2, pb3 = st.columns(3)
    with pb1:
        if replay_state.is_playing:
            if st.button("⏸ Pause", key="sb_pause", use_container_width=True):
                replay_state.pause()
        else:
            if st.button("▶ Play", key="sb_play", use_container_width=True):
                replay_state.play()
                st.session_state[slider_key] = replay_state.current_cycle(eng_cycles) or max_c
    with pb2:
        if st.button("⏭ Step", key="sb_step", use_container_width=True):
            replay_state.pause()
            replay_state.step_forward()
            st.session_state[slider_key] = replay_state.current_cycle(eng_cycles) or max_c
    with pb3:
        if st.button("↺ Reset", key="sb_reset", use_container_width=True):
            replay_state.reset()
            st.session_state[slider_key] = replay_state.current_cycle(eng_cycles) or min_c

    cur_c = replay_state.current_cycle(eng_cycles) or max_c
    if min_c == max_c:
        selected_cycle = max_c
        st.caption(f"Single cycle available: {max_c}")
    else:
        # Apply any pending slider sync requested by Real-Time Monitor buttons/ticks
        # BEFORE st.slider instantiates (avoids StreamlitWidgetAlreadyInstantiatedError).
        pending_sync = st.session_state.pop("_pending_slider_sync", None)
        if pending_sync and pending_sync[0] == slider_key:
            st.session_state[slider_key] = int(pending_sync[1])
        elif slider_key not in st.session_state or replay_state.is_playing:
            st.session_state[slider_key] = cur_c
        chosen_cycle = st.slider(
            "Operating Cycle (inspect / scrub)",
            min_value=min_c,
            max_value=max_c,
            key=slider_key,
        )
        if chosen_cycle != cur_c and not replay_state.is_playing:
            replay_state.seek_cycle(eng_cycles, int(chosen_cycle))
        selected_cycle = replay_state.current_cycle(eng_cycles) or max_c
    st.caption(f"Stream status: **{replay_state.status_label}**")

    show_actual_rul = st.checkbox(
        "Overlay actual RUL (ground truth)",
        value=False,
        help="Visualization only — actual RUL is NEVER passed as a model feature.",
        key="show_actual_rul",
    )

    st.markdown("---")
    with st.expander("🧪 Anomaly Simulation (Optional)", expanded=False):
        st.caption("In-memory test only — never modifies source CSVs.")
        sim_mode = st.selectbox(
            "Fault pattern",
            ["spike", "gradual_drift", "multi_sensor"],
            format_func=lambda m: {
                "spike": "Single-Sensor Spike",
                "gradual_drift": "Gradual Drift (15 cyc)",
                "multi_sensor": "Multi-Sensor Fault",
            }[m],
            key="sim_mode",
        )
        sim_options = ["Off"] + list(model_bundle.sensor_reference.active_sensors_)
        sim_choice = st.selectbox(
            "Inject into sensor",
            sim_options,
            format_func=lambda c: "Off (Real Data)" if c == "Off" else f"{c} — {SENSOR_LABELS.get(c, c)}",
            key="sim_sensor_choice",
        )
        sim_sigma = st.slider("Fault magnitude (σ)", 2.0, 8.0, 6.0, 0.5, key="sim_sigma")

    active_metrics = improved_bundle.metrics if use_improved else model_bundle.metrics
    active_ver_lbl = improved_bundle.model_version if use_improved else model_bundle.model_version
    st.markdown("---")
    st.markdown("**Model Status**")
    st.markdown(f"🟢 **{active_ver_lbl}**")
    st.caption(
        f"sklearn {model_bundle.sklearn_version} · Held-out MAE {active_metrics['mae']:.1f} · "
        f"RMSE {active_metrics['rmse']:.1f} · R² {active_metrics['r2']:.3f}"
    )
    st.caption(f"Last refreshed: {dt.datetime.now().strftime('%H:%M:%S')}")

# --------------------------------------------------------------------------
# UNIFIED SNAPSHOT (single source of truth across all pages)
# --------------------------------------------------------------------------
sim_sensor: Optional[str] = None if sim_choice == "Off" else sim_choice
snap = evaluate_snapshot(
    bundle_data=dataset_bundle,
    model_bundle=model_bundle,
    engine_id=int(engine_id),
    current_cycle=int(selected_cycle),
    simulate_spike_sensor=sim_sensor,
    simulate_spike_sigma=float(sim_sigma),
    anomaly_detector=anomaly_detector,
    simulate_scenario=sim_mode,
    improved_bundle=improved_bundle,
    use_improved_model=use_improved,
)

latest = snap.latest_row
prev = snap.prev_row
hpc_temp = float(latest["sensor_3"])
lpc_temp = float(latest["sensor_2"])
pressure = float(latest["sensor_7"])
rpm = float(latest["sensor_9"])
hpc_change = (hpc_temp - float(prev["sensor_3"])) / max(abs(float(prev["sensor_3"])), 1e-6) * 100.0
dev_by_sensor = {d.sensor: d for d in snap.sensor_indicators.all_deviations}

# --------------------------------------------------------------------------
# HERO BANNER
# --------------------------------------------------------------------------
page_titles = {
    "🏠 Dashboard": ("Aircraft Engine Monitoring Center", "All 6 Tasks integrated: Risk, Anomaly, Improved RUL, Health Score, Replay & Predictive Maintenance"),
    "📡 Real-Time Monitor": ("Simulated Real-Time Engine Monitoring", "Cycle-by-cycle historical dataset replay — NOT live aircraft telemetry"),
    "🚨 Failure Risk": ("Engine Failure Risk Detection", "Fleet-wide Normal / Warning / Critical classification, threshold logic & sensor escalation"),
    "🔍 Anomaly Detection": ("Sensor Anomaly Detection", "Regime-aware Isolation Forest (global multivariate) + robust median/MAD per-sensor attribution"),
    "📈 Engine Monitoring": ("Engine Monitoring", "Deep-dive sensor trends with operating-regime reference bands and anomaly markers"),
    "📊 Model Evaluation": ("RUL Prediction Improvement & Benchmark", "Baseline vs causal multi-sensor models on identical held-out engine IDs"),
    "🔧 Maintenance": ("Predictive Maintenance Center", "Explainable Task 6 decision rules, conflicting-signal handling & cumulative alert history"),
    "🗄️ Sensor Data": ("Sensor Data & Schema Audit", "Validated raw readings, descriptive statistics and dataset integrity report"),
}
title_text, sub_text = page_titles[page]
split_badge = "Held-out Test Engine" if snap.is_held_out_test_engine else "Training Split Engine"

st.markdown(
    f"""
    <div class="hero-banner">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
            <div>
                <p class="hero-title">{title_text}</p>
                <p class="hero-sub">{sub_text}</p>
            </div>
            <div style="text-align:right;font-size:13px;">
                {RISK_ICONS[snap.risk.risk_level]} <b>{snap.risk.risk_level}</b> &nbsp;|&nbsp;
                Engine #{snap.engine_id:02d} &middot; {snap.subset} &middot; Cycle {snap.current_cycle}/{snap.max_cycle}
                <br/>{split_badge} &middot; Regime #{snap.sensor_indicators.regime_id} &middot; Model: {html.escape(snap.active_model_version)}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if snap.is_simulated_spike:
    desc_txt = snap.simulation_description or f"Synthetic +{sim_sigma:.1f}σ fault"
    st.markdown(
        f"""<div class="sim-banner">
        🧪 SIMULATION MODE ACTIVE — {html.escape(desc_txt)}.
        Raw CSV files are untouched. Switch "Inject into sensor" back to Off for real sensor data.
        </div>""",
        unsafe_allow_html=True,
    )

# ==========================================================================
# PAGE 1 — DASHBOARD
# ==========================================================================
if page == "🏠 Dashboard":
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">⚙️ Engine Cycle</div>
            <div class="kpi-value">{snap.current_cycle} <span style="font-size:14px;color:#6c7689;">/ {snap.max_cycle}</span></div>
            <div class="kpi-sub">Regime #{snap.sensor_indicators.regime_id} · {split_badge}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k2:
        gt_note = f"Act: {snap.actual_rul:.0f} · Base: {snap.baseline_predicted_rul:.0f}" if (show_actual_rul and snap.actual_rul is not None) else f"{snap.active_model_version}"
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">📊 Predicted RUL</div>
            <div class="kpi-value">{snap.predicted_rul:,.1f} <span style="font-size:14px;">cyc</span></div>
            <div class="kpi-sub">{html.escape(gt_note)}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""<div class="kpi-card" style="border-left:5px solid {snap.risk.color};">
            <div class="kpi-label">🚨 Failure Risk</div>
            <div class="kpi-value" style="color:{snap.risk.color};">{RISK_ICONS[snap.risk.risk_level]} {snap.risk.risk_level}</div>
            <div class="kpi-sub">Driver: {html.escape(snap.risk.primary_driver)}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""<div class="kpi-card" style="border-left:5px solid {snap.health.color};">
            <div class="kpi-label">❤️ Health Score</div>
            <div class="kpi-value" style="color:{snap.health.color};">{snap.health.score:.1f}<span style="font-size:14px;">/100</span></div>
            <div class="kpi-sub">{html.escape(snap.health.category)}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k5:
        n_abn = len(snap.sensor_indicators.abnormal_sensors)
        n_sev = len(snap.sensor_indicators.severe_sensors)
        abn_color = "#dc2626" if n_sev > 0 else ("#d97706" if n_abn > 0 else "#159654")
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">📡 Abnormal Sensors</div>
            <div class="kpi-value" style="color:{abn_color};">{n_abn} <span style="font-size:14px;color:#6c7689;">/ {snap.sensor_indicators.active_sensor_count}</span></div>
            <div class="kpi-sub">{n_sev} severe · max {snap.sensor_indicators.max_abs_z:.2f}σ</div>
            </div>""",
            unsafe_allow_html=True,
        )

    render_risk_banner(snap)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(
            """<div class="panel-card">
            <div class="panel-title">📈 Key Sensor Trends (Up to Selected Cycle)</div>
            <div class="panel-sub">Normalized 0–1 for scale comparability; hover for true physical readings (°R, psia, rpm).</div>
            </div>""",
            unsafe_allow_html=True,
        )
        trend_specs = [
            ("sensor_3", "HPC Outlet Temp", "#2563eb", "°R"),
            ("sensor_2", "LPC Outlet Temp", "#16a34a", "°R"),
            ("sensor_7", "HPC Outlet Pressure", "#f59e0b", "psia"),
            ("sensor_9", "Physical Core Speed", "#7c3aed", "rpm"),
        ]
        fig = go.Figure()
        for col, label, color, unit_ in trend_specs:
            raw = snap.history_df[col]
            span = float(raw.max() - raw.min())
            norm = (raw - raw.min()) / span if span > 1e-9 else raw * 0.0 + 0.5
            fig.add_trace(
                go.Scatter(
                    x=snap.history_df["cycle"],
                    y=norm,
                    name=label,
                    line=dict(color=color, width=2),
                    customdata=raw,
                    hovertemplate=f"{label}: %{{customdata:,.2f}} {unit_}<br>Cycle: %{{x}}<extra></extra>",
                )
            )
        fig.update_layout(
            **styled_layout(
                height=340,
                margin=dict(l=10, r=10, t=10, b=10),
                legend=dict(
                    font=dict(color=TEXT_DARK),
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                ),
                xaxis_title="Engine Cycle",
                yaxis_title="Normalized reading (0–1)",
            )
        )
        st.plotly_chart(fig, use_container_width=True, key="dash_trend_chart")

    with c2:
        arrow, cls = ("↑", "kpi-up") if hpc_change >= 0 else ("↓", "kpi-down")
        st.markdown(
            f"""<div class="panel-card">
            <div class="panel-title">🖼️ Engine Overview</div>
            <div style="text-align:center;font-size:48px;margin:2px 0 6px 0;">🛩️</div>
            <table style="font-size:12.8px;">
                <tr><td style="white-space:nowrap;">⚙️ Cycle</td><td style="text-align:right;font-weight:700;white-space:nowrap;">{snap.current_cycle}</td></tr>
                <tr><td style="white-space:nowrap;">🌡️ HPC Temp</td><td style="text-align:right;font-weight:700;white-space:nowrap;">{hpc_temp:,.1f} °R <span class="{cls}">{arrow}{abs(hpc_change):.2f}%</span></td></tr>
                <tr><td style="white-space:nowrap;">🌡️ LPC Temp</td><td style="text-align:right;font-weight:700;white-space:nowrap;">{lpc_temp:,.1f} °R</td></tr>
                <tr><td style="white-space:nowrap;">📟 Pressure</td><td style="text-align:right;font-weight:700;white-space:nowrap;">{pressure:,.2f} psia</td></tr>
                <tr><td style="white-space:nowrap;">🔄 Core RPM</td><td style="text-align:right;font-weight:700;white-space:nowrap;">{rpm:,.0f} rpm</td></tr>
                <tr><td style="white-space:nowrap;">🧮 Persist (5c)</td><td style="text-align:right;font-weight:700;white-space:nowrap;">{snap.sensor_indicators.persistence_count} / {snap.sensor_indicators.persistence_window}</td></tr>
            </table>
            </div>""",
            unsafe_allow_html=True,
        )

    c3, c4 = st.columns([2, 1])
    with c3:
        st.markdown(
            """<div class="panel-card">
            <div class="panel-title">🩺 Live Sensor Status (Regime-Normalized)</div>
            <div class="panel-sub">Badges reflect actual robust median/MAD deviations vs healthy training engines.</div>
            </div>""",
            unsafe_allow_html=True,
        )
        cards = [
            ("sensor_3", "HPC Outlet Temp", hpc_temp, "°R"),
            ("sensor_2", "LPC Outlet Temp", lpc_temp, "°R"),
            ("sensor_7", "HPC Pressure", pressure, "psia"),
            ("sensor_9", "Core Speed", rpm, "rpm"),
        ]
        cols_s = st.columns(4)
        for col_ui, (scol, label, val, unit_) in zip(cols_s, cards):
            dev = dev_by_sensor.get(scol)
            if dev is None:
                pill_txt, pill_bg, pill_fg, z_txt = "Excluded", "#eef1f8", "#475569", "constant"
            elif dev.status == "Severe":
                pill_txt, pill_bg, pill_fg, z_txt = "Severe", "#fdecec", "#b91c1c", f"z = {dev.z_score:+.2f}σ"
            elif dev.status == "Warning":
                pill_txt, pill_bg, pill_fg, z_txt = "Warning", "#fff4e0", "#b45309", f"z = {dev.z_score:+.2f}σ"
            else:
                pill_txt, pill_bg, pill_fg, z_txt = "Normal", "#e8f9ee", "#159654", f"z = {dev.z_score:+.2f}σ"
            with col_ui:
                st.markdown(
                    f"""<div class="panel-card" style="text-align:center;">
                    <div style="font-size:12.5px;color:#5b6577;font-weight:700;">{label}</div>
                    <div style="font-size:20px;font-weight:800;margin:5px 0;">{val:,.1f} {unit_}</div>
                    <span class="status-pill" style="background:{pill_bg};color:{pill_fg};">{pill_txt}</span>
                    <div style="font-size:11.5px;color:#6c7689;margin-top:4px;">{z_txt}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

    with c4:
        st.markdown('<div class="panel-card"><div class="panel-title">🎯 RUL Risk Gauge</div></div>', unsafe_allow_html=True)
        st.plotly_chart(make_rul_gauge(snap), use_container_width=True, key="dash_gauge_chart")

    c5, c6 = st.columns([1.4, 1.6])
    with c5:
        st.markdown(
            """<div class="panel-card">
            <div class="panel-title">🧩 NASA C-MAPSS Subsystem Variability</div>
            <div class="panel-sub">Share of coefficient of variation across engine subsystems.</div>
            </div>""",
            unsafe_allow_html=True,
        )
        shares = compute_subsystem_shares(snap.history_df)
        sc_cols = st.columns(2)
        for i, (name, pct) in enumerate(shares.items()):
            with sc_cols[i % 2]:
                st.markdown(
                    f"""<div class="cat-box" style="background:{SUBSYSTEM_COLORS.get(name, '#64748b')};">
                    {html.escape(name)}<br/><span style="font-size:19px;">{pct}%</span>
                    </div>""",
                    unsafe_allow_html=True,
                )
    with c6:
        counts = fleet_df["risk_level"].value_counts().to_dict()
        n_norm = int(counts.get("Normal", 0))
        n_warn = int(counts.get("Warning", 0))
        n_crit = int(counts.get("Critical", 0))
        n_esc = int(fleet_df["escalated"].sum())
        st.markdown(
            f"""<div class="panel-card">
            <div class="panel-title"> fleet Summary — {snap.subset} ({len(fleet_df)} Engines, Latest Cycle)</div>
            <div class="panel-sub">Across all engines · {n_esc} escalated above RUL-only tier by abnormal sensors.</div>
            </div>""".replace(" fleet Summary", "🛩️ Fleet Risk Summary"),
            unsafe_allow_html=True,
        )
        bar = go.Figure(
            go.Bar(
                x=["Normal", "Warning", "Critical"],
                y=[n_norm, n_warn, n_crit],
                marker_color=[RISK_COLORS["Normal"], RISK_COLORS["Warning"], RISK_COLORS["Critical"]],
                text=[n_norm, n_warn, n_crit],
                textposition="outside",
                cliponaxis=False,
            )
        )
        bar.update_layout(
            **styled_layout(
                height=255,
                margin=dict(l=10, r=10, t=28, b=10),
                yaxis=dict(
                    color=TEXT_DARK,
                    gridcolor="#e5e9f2",
                    title="Engine count",
                    title_font=dict(color=TEXT_DARK),
                    range=[0, max(n_norm, n_warn, n_crit, 1) * 1.2],
                ),
                showlegend=False,
            )
        )
        st.plotly_chart(bar, use_container_width=True, key="dash_fleet_bar")

    hc1, hc2 = st.columns([1.0, 1.5])
    with hc1:
        st.markdown(
            f"""<div class="panel-card">
            <div class="panel-title">❤️ Engine Health Score Gauge (Task 4)</div>
            <div class="panel-sub">{html.escape(snap.health.explanation)}</div>
            </div>""",
            unsafe_allow_html=True,
        )
        st.plotly_chart(make_health_gauge(snap), use_container_width=True, key="dash_health_gauge")
        comp_df = pd.DataFrame(
            [
                {
                    "Component": f"{c.name} ({int(c.weight*100)}%)",
                    "Score /100": c.raw_score,
                    "Pts": c.weighted_points,
                }
                for c in snap.health.components
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
    with hc2:
        st.markdown(
            """<div class="panel-card">
            <div class="panel-title">📉 Engine Health Trend Across Cycles</div>
            <div class="panel-sub">Healthy (80–100) · Monitor (60–79) · Warning (35–59) · Critical (0–34).</div>
            </div>""",
            unsafe_allow_html=True,
        )
        st.plotly_chart(make_health_trend_chart(snap), use_container_width=True, key="dash_health_trend")

    render_recommendation_box(snap)

# ==========================================================================
# PAGE 2 — REAL-TIME MONITOR (TASK 5 — SIMULATED REPLAY)
# ==========================================================================
elif page == "📡 Real-Time Monitor":
    st.markdown(
        """<div class="info-box" style="margin-bottom:12px;">
        <b>📡 Simulated Real-Time Telemetry Replay:</b> Replays historical NASA C-MAPSS rows strictly in ascending cycle order for the selected engine.
        This is <b>NOT</b> live aircraft telemetry. Switching dataset or engine resets playback cleanly to prevent mixed engine histories.
        </div>""",
        unsafe_allow_html=True,
    )
    rc1, rc2, rc3, rc4, rc5 = st.columns([0.95, 0.95, 0.95, 1.15, 1.15])
    with rc1:
        if replay_state.is_playing:
            if st.button("⏸ Pause", key="rt_pause", use_container_width=True):
                replay_state.pause()
                st.rerun()
        else:
            if st.button("▶ Start", key="rt_play", use_container_width=True):
                replay_state.play()
                st.session_state["_pending_slider_sync"] = (slider_key, replay_state.current_cycle(eng_cycles) or max_c)
                st.rerun()
    with rc2:
        if st.button("⏭ Step", key="rt_step", use_container_width=True):
            replay_state.pause()
            replay_state.step_forward()
            st.session_state["_pending_slider_sync"] = (slider_key, replay_state.current_cycle(eng_cycles) or max_c)
            st.rerun()
    with rc3:
        if st.button("↺ Reset", key="rt_reset", use_container_width=True):
            replay_state.reset()
            st.session_state["_pending_slider_sync"] = (slider_key, replay_state.current_cycle(eng_cycles) or min_c)
            st.rerun()
    with rc4:
        replay_state.speed_sec = st.selectbox(
            "Refresh interval",
            [0.25, 0.5, 1.0, 2.0],
            index=[0.25, 0.5, 1.0, 2.0].index(replay_state.speed_sec) if replay_state.speed_sec in [0.25, 0.5, 1.0, 2.0] else 1,
            format_func=lambda s: f"{s:.2f}s / step",
            key="rt_speed",
        )
    with rc5:
        replay_state.step_size = st.selectbox(
            "Cycles per step",
            [1, 5, 10],
            index=[1, 5, 10].index(replay_state.step_size) if replay_state.step_size in [1, 5, 10] else 1,
            format_func=lambda n: f"+{n} cycle(s)",
            key="rt_step_sz",
        )

    prog = float(snap.current_cycle) / max(float(snap.max_cycle), 1.0)
    st.progress(min(1.0, max(0.0, prog)), text=f"{replay_state.status_label} — Cycle {snap.current_cycle} / {snap.max_cycle} ({prog*100:.0f}%)")

    rk1, rk2, rk3, rk4, rk5 = st.columns(5)
    with rk1:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Cycle</div><div class="kpi-value">{snap.current_cycle}</div><div class="kpi-sub">of {snap.max_cycle}</div></div>""", unsafe_allow_html=True)
    with rk2:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Predicted RUL</div><div class="kpi-value">{snap.predicted_rul:.1f}</div><div class="kpi-sub">cycles ({snap.active_model_version})</div></div>""", unsafe_allow_html=True)
    with rk3:
        st.markdown(f"""<div class="kpi-card" style="border-left:5px solid {snap.risk.color};"><div class="kpi-label">Failure Risk</div><div class="kpi-value" style="color:{snap.risk.color};">{RISK_ICONS[snap.risk.risk_level]} {snap.risk.risk_level}</div><div class="kpi-sub">{html.escape(snap.risk.primary_driver)}</div></div>""", unsafe_allow_html=True)
    with rk4:
        st.markdown(f"""<div class="kpi-card" style="border-left:5px solid {snap.health.color};"><div class="kpi-label">Health Score</div><div class="kpi-value" style="color:{snap.health.color};">{snap.health.score:.1f}</div><div class="kpi-sub">{snap.health.category}</div></div>""", unsafe_allow_html=True)
    with rk5:
        n_abn = len(snap.sensor_indicators.abnormal_sensors)
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Anomalies</div><div class="kpi-value">{n_abn}</div><div class="kpi-sub">Persist {snap.sensor_indicators.persistence_count}/5</div></div>""", unsafe_allow_html=True)

    render_maintenance_card(snap)

    rt_c1, rt_c2 = st.columns(2)
    with rt_c1:
        st.markdown('<div class="panel-card"><div class="panel-title">📉 Live RUL Trajectory</div></div>', unsafe_allow_html=True)
        st.plotly_chart(make_rul_trajectory_chart(snap, show_actual=show_actual_rul), use_container_width=True, key="rt_rul_chart")
    with rt_c2:
        st.markdown('<div class="panel-card"><div class="panel-title">❤️ Live Health Score Trend</div></div>', unsafe_allow_html=True)
        st.plotly_chart(make_health_trend_chart(snap), use_container_width=True, key="rt_health_chart")

    st.markdown(
        f"""<div class="panel-card">
        <div class="panel-title">🔔 Active Abnormal Sensors at Cycle {snap.current_cycle}</div>
        <div class="panel-sub">All panels above update strictly together from the same engine cycle snapshot.</div>
        </div>""",
        unsafe_allow_html=True,
    )
    if snap.sensor_indicators.abnormal_sensors:
        abn_rows = [
            {"Sensor": d.sensor, "Name": d.label, "Value": round(d.value, 2), "Unit": d.unit, "z (σ)": round(d.z_score, 2), "Status": d.status}
            for d in snap.sensor_indicators.abnormal_sensors
        ]
        st.dataframe(pd.DataFrame(abn_rows), use_container_width=True, hide_index=True)
    else:
        st.success(f"No abnormal sensors at Cycle {snap.current_cycle} — all {snap.sensor_indicators.active_sensor_count} active channels within reference bounds.")

# ==========================================================================
# PAGE 3 — FAILURE RISK (TASK 1 DEEP-DIVE)
# ==========================================================================
elif page == "🚨 Failure Risk":
    render_risk_banner(snap)

    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">RUL-Only Classification</div>
            <div class="kpi-value" style="color:{RISK_COLORS[snap.risk.rul_only_level]};">{RISK_ICONS[snap.risk.rul_only_level]} {snap.risk.rul_only_level}</div>
            <div class="kpi-sub">Thresholds: &le;{RUL_CRITICAL_THRESHOLD:.0f} / &le;{RUL_WARNING_THRESHOLD:.0f} cycles</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">Sensor-Only Classification</div>
            <div class="kpi-value" style="color:{RISK_COLORS[snap.risk.sensor_only_level]};">{RISK_ICONS[snap.risk.sensor_only_level]} {snap.risk.sensor_only_level}</div>
            <div class="kpi-sub">{len(snap.sensor_indicators.severe_sensors)} severe · {len(snap.sensor_indicators.warning_sensors)} warn · {snap.sensor_indicators.persistence_count}/5 persist</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with t3:
        st.markdown(
            f"""<div class="kpi-card" style="border-left:5px solid {snap.risk.color};">
            <div class="kpi-label">Final Combined Risk</div>
            <div class="kpi-value" style="color:{snap.risk.color};">{RISK_ICONS[snap.risk.risk_level]} {snap.risk.risk_level}</div>
            <div class="kpi-sub">{'Escalated by sensors' if snap.risk.escalated_by_sensors else 'No escalation needed'}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown(
        """<div class="panel-card">
        <div class="panel-title">📉 RUL & Risk Trajectory Across Cycles</div>
        <div class="panel-sub">Red X = Critical risk cycle · Amber dot = Warning risk cycle · Horizontal lines mark exact policy boundaries.</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.plotly_chart(make_rul_trajectory_chart(snap, show_actual=show_actual_rul), use_container_width=True, key="risk_traj_chart")

    st.markdown(
        f"""<div class="panel-card">
        <div class="panel-title">📡 Per-Sensor Deviation Check (Regime #{snap.sensor_indicators.regime_id})</div>
        <div class="panel-sub">Robust median/MAD z-scores computed against healthy training engines. Constant channels excluded: {len(snap.sensor_indicators.excluded_sensors)}.</div>
        </div>""",
        unsafe_allow_html=True,
    )
    dev_rows = [
        {
            "Sensor": d.sensor,
            "Name": d.label,
            "Value": round(d.value, 2),
            "Unit": d.unit,
            "Median": round(d.median, 2),
            "Ref Low": round(d.ref_low, 2),
            "Ref High": round(d.ref_high, 2),
            "z (σ)": round(d.z_score, 2),
            "Status": d.status,
        }
        for d in snap.sensor_indicators.all_deviations
    ]
    st.dataframe(pd.DataFrame(dev_rows), use_container_width=True, hide_index=True, height=340)

    st.markdown(
        f"""<div class="panel-card">
        <div class="panel-title">🛩️ Fleet-Wide Engine Risk Table ({snap.subset})</div>
        <div class="panel-sub">Latest cycle status for every engine ID in {snap.subset}. Use sidebar Engine ID selector to inspect any row in detail.</div>
        </div>""",
        unsafe_allow_html=True,
    )
    fcol1, fcol2 = st.columns(2)
    with fcol1:
        risk_filter = st.multiselect(
            "Filter by Risk Level",
            ["Critical", "Warning", "Normal"],
            default=["Critical", "Warning", "Normal"],
            key="fleet_risk_filter",
        )
    with fcol2:
        split_filter = st.multiselect(
            "Filter by Evaluation Split",
            ["Held-out Test", "Train"],
            default=["Held-out Test", "Train"],
            key="fleet_split_filter",
        )
    filtered_fleet = fleet_df[
        fleet_df["risk_level"].isin(risk_filter) & fleet_df["split"].isin(split_filter)
    ].sort_values(["risk_level", "predicted_rul"], key=lambda s: s.map({"Critical": 0, "Warning": 1, "Normal": 2}) if s.name == "risk_level" else s)
    st.dataframe(filtered_fleet, use_container_width=True, hide_index=True, height=340)

# ==========================================================================
# PAGE 3 — ANOMALY DETECTION (TASK 2)
# ==========================================================================
elif page == "🔍 Anomaly Detection":
    anom = snap.anomaly
    assert anom is not None
    sev_color = "#dc2626" if anom.severity == "Severe" else ("#d97706" if anom.severity == "Moderate" else "#159654")
    sev_bg = "#fdecec" if anom.severity == "Severe" else ("#fff4e0" if anom.severity == "Moderate" else "#e8f9ee")
    sev_bd = "#f5b5b5" if anom.severity == "Severe" else ("#ffd58a" if anom.severity == "Moderate" else "#a7e3be")

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.markdown(
            f"""<div class="kpi-card" style="border-left:5px solid {sev_color};">
            <div class="kpi-label">🔍 Anomaly Status</div>
            <div class="kpi-value" style="color:{sev_color};">{'Detected' if anom.anomaly_detected else 'Normal'}</div>
            <div class="kpi-sub">Severity: {anom.severity}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">🧩 Attribution Type</div>
            <div class="kpi-value" style="font-size:17px;line-height:1.3;">{html.escape(anom.anomaly_type)}</div>
            <div class="kpi-sub">Global IF: {'FLAG' if anom.global_multivariate_flag else 'OK'} · Sensors: {len(anom.abnormal_sensors)}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">🌐 Isolation Forest Score</div>
            <div class="kpi-value">{anom.multivariate_score:.3f}</div>
            <div class="kpi-sub">Threshold: {anom.multivariate_threshold:.3f} ({anom.multivariate_severity})</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with a4:
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">🔁 Persistence (5 cyc)</div>
            <div class="kpi-value">{anom.persistence_count} / {anom.persistence_window}</div>
            <div class="kpi-sub">{'Persistent anomaly' if anom.is_persistent else 'Not persistent'}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""<div class="risk-banner" style="background:{sev_bg};border-color:{sev_bd};color:{TEXT_DARK};">
        <div style="font-size:15px;font-weight:800;color:{sev_color};">Task 2 Engine Condition Summary</div>
        <div style="font-size:13.5px;margin-top:4px;">{html.escape(anom.condition_summary)}</div>
        </div>""",
        unsafe_allow_html=True,
    )

    col_a1, col_a2 = st.columns([1.25, 1])
    with col_a1:
        st.markdown(
            """<div class="panel-card">
            <div class="panel-title">🌐 Global Multivariate Anomaly Score Timeline</div>
            <div class="panel-sub">Isolation Forest score (−decision_function). Higher = more unusual cross-sensor combination.</div>
            </div>""",
            unsafe_allow_html=True,
        )
        traj = snap.trajectory_df
        fig_if = go.Figure()
        fig_if.add_trace(
            go.Scatter(
                x=traj["cycle"],
                y=traj["if_score"],
                mode="lines",
                name="IF Anomaly Score",
                line=dict(color="#1d4ed8", width=2.2),
            )
        )
        mv_pts = traj[traj["is_global_anomaly"]]
        if not mv_pts.empty:
            fig_if.add_trace(
                go.Scatter(
                    x=mv_pts["cycle"],
                    y=mv_pts["if_score"],
                    mode="markers",
                    name="Global Multivariate Flag",
                    marker=dict(color="#dc2626", size=7, symbol="x"),
                )
            )
        fig_if.add_hline(
            y=anom.multivariate_threshold,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"Threshold ({anom.multivariate_threshold:.3f})",
            annotation_position="top left",
        )
        fig_if.update_layout(
            **styled_layout(
                height=330,
                margin=dict(l=10, r=10, t=22, b=10),
                xaxis_title="Engine Cycle",
                yaxis_title="IF Score (higher = anomalous)",
            )
        )
        st.plotly_chart(fig_if, use_container_width=True, key="anom_if_timeline")

    with col_a2:
        st.markdown(
            """<div class="panel-card">
            <div class="panel-title">📡 Per-Sensor Robust Deviation (Latest Cycle)</div>
            <div class="panel-sub">Signed z-score (σ) vs healthy training baseline in matching regime.</div>
            </div>""",
            unsafe_allow_html=True,
        )
        sorted_devs = sorted(anom.all_deviations, key=lambda d: d.abs_z, reverse=False)
        bar_colors = [
            "#dc2626" if d.status == "Severe" else ("#d97706" if d.status == "Warning" else "#2563eb")
            for d in sorted_devs
        ]
        fig_z = go.Figure(
            go.Bar(
                y=[d.label for d in sorted_devs],
                x=[d.z_score for d in sorted_devs],
                orientation="h",
                marker_color=bar_colors,
            )
        )
        fig_z.add_vline(x=3.0, line_dash="dot", line_color="#d97706")
        fig_z.add_vline(x=-3.0, line_dash="dot", line_color="#d97706")
        fig_z.add_vline(x=4.5, line_dash="dash", line_color="#dc2626")
        fig_z.add_vline(x=-4.5, line_dash="dash", line_color="#dc2626")
        fig_z.update_layout(
            **styled_layout(
                height=330,
                margin=dict(l=10, r=10, t=12, b=10),
                xaxis_title="Robust z-score (σ)",
                showlegend=False,
            )
        )
        st.plotly_chart(fig_z, use_container_width=True, key="anom_z_bar")

    anom_rep = get_anomaly_report().get(snap.subset, {})
    if anom_rep:
        st.markdown(
            f"""<div class="panel-card">
            <div class="panel-title">📏 Detector Validation Summary ({snap.subset})</div>
            <div class="panel-sub">Evaluated on unseen held-out test engines (zero leakage).</div>
            <table style="font-size:13.5px;">
                <tr><th>Metric</th><th style="text-align:right;">Global IF Only</th><th style="text-align:right;">Combined (Global + Sensor)</th></tr>
                <tr><td>Healthy Test False-Positive Rate (n={anom_rep.get('healthy_test_rows', '-')})</td><td style="text-align:right;font-weight:700;">{anom_rep.get('healthy_test_global_fp_pct', '-')}%</td><td style="text-align:right;font-weight:700;">{anom_rep.get('healthy_test_any_fp_pct', '-')}%</td></tr>
                <tr><td>Late-Life Detection Rate, RUL &le; 30 (n={anom_rep.get('late_test_rows_rul_le_30', '-')})</td><td style="text-align:right;font-weight:700;">{anom_rep.get('late_test_global_detect_pct', '-')}%</td><td style="text-align:right;font-weight:700;">{anom_rep.get('late_test_any_detect_pct', '-')}%</td></tr>
            </table>
            </div>""",
            unsafe_allow_html=True,
        )

    dev_rows = [
        {
            "Sensor": d.sensor,
            "Name": d.label,
            "Value": round(d.value, 2),
            "Unit": d.unit,
            "Median": round(d.median, 2),
            "Ref Low": round(d.ref_low, 2),
            "Ref High": round(d.ref_high, 2),
            "z (σ)": round(d.z_score, 2),
            "Direction": d.direction,
            "Status": d.status,
        }
        for d in anom.all_deviations
    ]
    st.dataframe(pd.DataFrame(dev_rows), use_container_width=True, hide_index=True, height=340)

# ==========================================================================
# PAGE 4 — ENGINE MONITORING
# ==========================================================================
elif page == "📈 Engine Monitoring":
    sensor_options = [f"sensor_{i}" for i in range(1, 22)]
    chosen_sensor = st.selectbox(
        "Choose a sensor to inspect",
        sensor_options,
        format_func=lambda c: f"{c} — {SENSOR_LABELS.get(c, c)} ({SENSOR_UNITS.get(c, '')})",
        index=2,
    )
    series = snap.history_df[chosen_sensor]
    unit_lbl = SENSOR_UNITS.get(chosen_sensor, "")
    dev = dev_by_sensor.get(chosen_sensor)

    m1, m2, m3, m4 = st.columns(4)
    for col_ui, label, val in [
        (m1, f"Current ({unit_lbl})", series.iloc[-1]),
        (m2, "Mean (to cycle)", series.mean()),
        (m3, "Min (to cycle)", series.min()),
        (m4, "Max (to cycle)", series.max()),
    ]:
        with col_ui:
            st.markdown(
                f"""<div class="kpi-card"><div class="kpi-label">{label}</div>
                <div class="kpi-value">{val:,.2f}</div></div>""",
                unsafe_allow_html=True,
            )

    fig1 = go.Figure()
    fig1.add_trace(
        go.Scatter(
            x=snap.history_df["cycle"],
            y=series,
            mode="lines",
            name=SENSOR_LABELS.get(chosen_sensor, chosen_sensor),
            line=dict(color="#2563eb", width=2),
            fill="tozeroy" if dev is None else None,
            fillcolor="rgba(37,99,235,0.08)",
        )
    )
    if dev is not None:
        # Overlay reference band for single-regime subsets directly on raw plot.
        if model_bundle.sensor_reference.n_regimes == 1:
            fig1.add_hrect(
                y0=dev.ref_low,
                y1=dev.ref_high,
                fillcolor="rgba(22,163,74,0.10)",
                line_width=0,
                annotation_text="Healthy ref band (±3σ)",
            )
        z_hist, _ = model_bundle.sensor_reference.score_frame(snap.history_df)
        if chosen_sensor in z_hist.columns:
            abn_mask = z_hist[chosen_sensor].abs() >= model_bundle.sensor_reference.z_warn
            if bool(abn_mask.any()):
                fig1.add_trace(
                    go.Scatter(
                        x=snap.history_df.loc[abn_mask, "cycle"],
                        y=series.loc[abn_mask],
                        mode="markers",
                        name="Abnormal reading (|z| >= 3σ)",
                        marker=dict(color="#dc2626", size=7, symbol="x"),
                    )
                )
    else:
        st.info(f"{SENSOR_LABELS.get(chosen_sensor, chosen_sensor)} is constant/near-constant in {snap.subset} and excluded from deviation scoring.")

    fig1.update_layout(
        **styled_layout(
            height=350,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_title="Engine Cycle",
            yaxis_title=f"{SENSOR_LABELS.get(chosen_sensor, chosen_sensor)} ({unit_lbl})",
        )
    )
    st.plotly_chart(fig1, use_container_width=True, key="mon_single_sensor_chart")

    st.markdown(
        """<div class="panel-card">
        <div class="panel-title">🔬 Multi-sensor comparison</div>
        <div class="panel-sub">Normalized 0–1 overlay to compare degradation trends across different physical units.</div>
        </div>""",
        unsafe_allow_html=True,
    )
    multi_sensors = st.multiselect(
        "Sensors to compare",
        sensor_options,
        default=["sensor_3", "sensor_2", "sensor_7", "sensor_9"],
        format_func=lambda c: f"{c} — {SENSOR_LABELS.get(c, c)}",
    )
    if multi_sensors:
        fig2 = go.Figure()
        for s in multi_sensors:
            vals = snap.history_df[s]
            span = max(float(vals.max() - vals.min()), 1e-9)
            fig2.add_trace(go.Scatter(x=snap.history_df["cycle"], y=(vals - vals.min()) / span, name=SENSOR_LABELS.get(s, s)))
        fig2.update_layout(
            **styled_layout(
                height=340,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="Engine Cycle",
                yaxis_title="Normalized value (0–1)",
                legend=dict(font=dict(color=TEXT_DARK), orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
        )
        st.plotly_chart(fig2, use_container_width=True, key="mon_multi_sensor_chart")

# ==========================================================================
# PAGE 5 — MODEL EVALUATION (TASK 3)
# ==========================================================================
elif page == "📊 Model Evaluation":
    eval_rep = get_model_eval_report().get("subsets", {}).get(snap.subset, {})  # type: ignore[union-attr]
    bm = improved_bundle.baseline_metrics
    wm = improved_bundle.metrics
    rmse_pct = (wm["rmse"] - bm["rmse"]) / max(bm["rmse"], 1e-6) * 100.0
    mae_pct = (wm["mae"] - bm["mae"]) / max(bm["mae"], 1e-6) * 100.0

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">🏆 Winning Model ({snap.subset})</div><div class="kpi-value" style="font-size:17px;white-space:nowrap;">{html.escape(improved_bundle.algorithm)}</div><div class="kpi-sub">{len(improved_bundle.feature_columns)} causal features</div></div>""", unsafe_allow_html=True)
    with e2:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">RMSE (Held-Out Engines)</div><div class="kpi-value">{wm['rmse']:.2f}</div><div class="kpi-sub">Baseline: {bm['rmse']:.2f} ({rmse_pct:+.1f}%)</div></div>""", unsafe_allow_html=True)
    with e3:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">MAE (Held-Out Engines)</div><div class="kpi-value">{wm['mae']:.2f}</div><div class="kpi-sub">Baseline: {bm['mae']:.2f} ({mae_pct:+.1f}%)</div></div>""", unsafe_allow_html=True)
    with e4:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">R² Score</div><div class="kpi-value">{wm['r2']:.4f}</div><div class="kpi-sub">Baseline: {bm['r2']:.4f}</div></div>""", unsafe_allow_html=True)

    st.markdown(
        f"""<div class="panel-card">
        <div class="panel-title">📈 Active vs Baseline RUL Trend — Engine #{snap.engine_id:02d}</div>
        <div class="panel-sub">Toggle "Overlay actual RUL (ground truth)" in sidebar to compare against true remaining useful life.</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.plotly_chart(make_rul_trajectory_chart(snap, show_actual=show_actual_rul), use_container_width=True, key="eval_rul_chart")

    cand_rows = []
    for name, m in improved_bundle.all_candidates.items():
        cand_rows.append(
            {
                "Model": name,
                "Features": len(model_bundle.feature_columns) if name == "baseline_gbr" else len(improved_bundle.feature_columns),
                "MAE": m["mae"],
                "RMSE": m["rmse"],
                "R²": m["r2"],
                "NASA Score": m["nasa_score"],
                "Selected": "🏆 Winner" if name == improved_bundle.algorithm else "",
            }
        )
    cand_df = pd.DataFrame(cand_rows).sort_values("RMSE")
    st.markdown(f"""<div class="panel-card"><div class="panel-title">🧪 Candidate Model Benchmark ({snap.subset}, Identical Held-Out Engine Split)</div><div class="panel-sub">{len(improved_bundle.train_engine_ids)} train engines / {len(improved_bundle.test_engine_ids)} unseen test engines · zero leakage.</div></div>""", unsafe_allow_html=True)
    st.dataframe(cand_df, use_container_width=True, hide_index=True)

    ec1, ec2 = st.columns(2)
    with ec1:
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(x=cand_df["Model"], y=cand_df["RMSE"], name="RMSE", marker_color="#1d4ed8"))
        fig_cmp.add_trace(go.Bar(x=cand_df["Model"], y=cand_df["MAE"], name="MAE", marker_color="#0d9488"))
        fig_cmp.update_layout(**styled_layout(height=320, barmode="group", yaxis_title="Error (cycles)", margin=dict(l=10, r=10, t=20, b=10)))
        st.plotly_chart(fig_cmp, use_container_width=True, key="eval_bar_cmp")
    with ec2:
        if improved_bundle.top_features:
            tf = pd.DataFrame(improved_bundle.top_features).iloc[::-1]
            fig_fi = go.Figure(go.Bar(y=tf["feature"], x=tf["importance"], orientation="h", marker_color="#2563eb"))
            fig_fi.update_layout(**styled_layout(height=320, xaxis_title="Relative importance", margin=dict(l=10, r=10, t=20, b=10)))
            st.plotly_chart(fig_fi, use_container_width=True, key="eval_feat_imp")

    per_eng = eval_rep.get("per_engine_test_metrics", [])
    if per_eng:
        st.markdown(f"""<div class="panel-card"><div class="panel-title">🧾 Per-Engine Held-Out Test Performance ({snap.subset})</div></div>""", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(per_eng), use_container_width=True, hide_index=True, height=280)

    # Full cross-subset overview.
    all_sub_rows = []
    for sub_k, sub_v in get_model_eval_report().get("subsets", {}).items():  # type: ignore[union-attr]
        all_sub_rows.append(
            {
                "Subset": sub_k,
                "Winner": sub_v["winner"],
                "Base RMSE": sub_v["baseline_metrics"]["rmse"],
                "Imp RMSE": sub_v["winner_metrics"]["rmse"],
                "RMSE Δ%": f"{sub_v['rmse_pct_change']:+.1f}%",
                "Base MAE": sub_v["baseline_metrics"]["mae"],
                "Imp MAE": sub_v["winner_metrics"]["mae"],
                "MAE Δ%": f"{sub_v['mae_pct_change']:+.1f}%",
                "Base R²": sub_v["baseline_metrics"]["r2"],
                "Imp R²": sub_v["winner_metrics"]["r2"],
            }
        )
    if all_sub_rows:
        st.markdown('<div class="panel-card"><div class="panel-title">🌍 All Subsets Summary (FD001–FD004)</div></div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(all_sub_rows), use_container_width=True, hide_index=True)

# ==========================================================================
# PAGE 6 — MAINTENANCE (TASK 6 — PREDICTIVE MAINTENANCE SYSTEM)
# ==========================================================================
elif page == "🔧 Maintenance":
    render_maintenance_card(snap)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"""<div class="kpi-card"><div class="kpi-label">📊 Predicted RUL</div>
            <div class="kpi-value">{snap.predicted_rul:,.1f} cyc</div>
            <div class="kpi-sub">{html.escape(snap.active_model_version)}</div></div>""",
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""<div class="kpi-card" style="border-left:5px solid {snap.health.color};"><div class="kpi-label">❤️ Health Score</div>
            <div class="kpi-value" style="color:{snap.health.color};">{snap.health.score:.1f}/100</div>
            <div class="kpi-sub">{html.escape(snap.health.category)}</div></div>""",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""<div class="kpi-card"><div class="kpi-label">🚨 Risk Level</div>
            <div class="kpi-value" style="color:{snap.risk.color};">{RISK_ICONS[snap.risk.risk_level]} {snap.risk.risk_level}</div>
            <div class="kpi-sub">Driver: {html.escape(snap.risk.primary_driver)}</div></div>""",
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""<div class="kpi-card"><div class="kpi-label">🔧 Urgency</div>
            <div class="kpi-value" style="color:{snap.maintenance.color};">{html.escape(snap.maintenance.urgency)}</div>
            <div class="kpi-sub">{'Conflicting signals!' if snap.maintenance.conflicting_signal else 'Signals aligned'}</div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown(
        """<div class="panel-card">
        <div class="panel-title">📉 RUL Trend Across Cycles</div>
        <div class="panel-sub">Active model vs baseline predictions up to selected cycle. Optional green dashed curve shows ground-truth RUL (never used as a feature).</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.plotly_chart(make_rul_trajectory_chart(snap, show_actual=show_actual_rul), use_container_width=True, key="maint_rul_trend_chart")

    st.markdown(
        f"""<div class="panel-card">
        <div class="panel-title">📜 Cumulative Alert History — Engine #{snap.engine_id:02d} (Up to Cycle {snap.current_cycle})</div>
        <div class="panel-sub">Logs every risk transition and anomaly burst recorded causally through the selected cycle.</div>
        </div>""",
        unsafe_allow_html=True,
    )
    if not snap.alert_history.empty:
        st.dataframe(snap.alert_history, use_container_width=True, hide_index=True, height=260)
    else:
        st.success(f"No alert transitions triggered for Engine #{snap.engine_id:02d} through Cycle {snap.current_cycle}.")

    # Downloadable maintenance snapshot + alert log CSV report.
    report_df = pd.DataFrame(
        [
            {
                "dataset": snap.subset,
                "engine_id": snap.engine_id,
                "cycle": snap.current_cycle,
                "model_version": snap.active_model_version,
                "predicted_rul": round(snap.predicted_rul, 2),
                "risk_level": snap.risk.risk_level,
                "health_score": snap.health.score,
                "health_category": snap.health.category,
                "anomaly_type": snap.anomaly.anomaly_type if snap.anomaly else "N/A",
                "maintenance_action": snap.maintenance.action,
                "urgency": snap.maintenance.urgency,
                "conflicting_signal": snap.maintenance.conflicting_signal,
                "inspection_window": snap.maintenance.inspection_window,
                "trigger_rules": " | ".join(snap.maintenance.trigger_rules),
                "affected_sensors": " | ".join(snap.maintenance.affected_sensors),
                "disclaimer": snap.maintenance.disclaimer,
            }
        ]
    )
    st.download_button(
        "⬇️ Download Maintenance Decision Report (CSV)",
        data=report_df.to_csv(index=False).encode("utf-8"),
        file_name=f"aeroguard_maintenance_{snap.subset}_engine_{snap.engine_id:02d}_cyc_{snap.current_cycle}.csv",
        mime="text/csv",
    )

    hc1, hc2 = st.columns([1.0, 1.5])
    with hc1:
        st.markdown(
            f"""<div class="panel-card">
            <div class="panel-title">❤️ Engine Health Score Gauge (Task 4)</div>
            <div class="panel-sub">{html.escape(snap.health.explanation)}</div>
            </div>""",
            unsafe_allow_html=True,
        )
        st.plotly_chart(make_health_gauge(snap), use_container_width=True, key="dash_health_gauge")
        comp_df = pd.DataFrame(
            [
                {
                    "Component": f"{c.name} ({int(c.weight*100)}%)",
                    "Score /100": c.raw_score,
                    "Pts": c.weighted_points,
                }
                for c in snap.health.components
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
    with hc2:
        st.markdown(
            """<div class="panel-card">
            <div class="panel-title">📉 Engine Health Trend Across Cycles</div>
            <div class="panel-sub">Healthy (80–100) · Monitor (60–79) · Warning (35–59) · Critical (0–34).</div>
            </div>""",
            unsafe_allow_html=True,
        )
        st.plotly_chart(make_health_trend_chart(snap), use_container_width=True, key="dash_health_trend")

    render_recommendation_box(snap)

    st.markdown(
        f"""<div class="panel-card" style="margin-top:14px;">
        <div class="panel-title">📏 Baseline Model Evaluation & Audit ({snap.subset})</div>
        <div class="panel-sub">Strict held-out engine split (GroupShuffleSplit 80/20, seed=42) — zero engine leakage between train and test.</div>
        <table style="font-size:13.5px;">
            <tr><th>Metric</th><th style="text-align:right;">Held-Out Engine Split</th><th style="text-align:right;">Naive Random Row-Split (Audit Only)</th></tr>
            <tr><td>MAE (cycles)</td><td style="text-align:right;font-weight:700;">{model_bundle.metrics['mae']:.2f}</td><td style="text-align:right;">{model_bundle.leakage_audit_random_split['mae']:.2f}</td></tr>
            <tr><td>RMSE (cycles)</td><td style="text-align:right;font-weight:700;">{model_bundle.metrics['rmse']:.2f}</td><td style="text-align:right;">{model_bundle.leakage_audit_random_split['rmse']:.2f}</td></tr>
            <tr><td>R² Score</td><td style="text-align:right;font-weight:700;">{model_bundle.metrics['r2']:.4f}</td><td style="text-align:right;">{model_bundle.leakage_audit_random_split['r2']:.4f}</td></tr>
            <tr><td>NASA Asymmetric Score</td><td style="text-align:right;font-weight:700;">{model_bundle.metrics['nasa_score']:,.1f}</td><td style="text-align:right;">{model_bundle.leakage_audit_random_split['nasa_score']:,.1f}</td></tr>
        </table>
        <div class="info-box"><b>Feature schema ({len(model_bundle.feature_columns)} causal features):</b> {', '.join(html.escape(c) for c in model_bundle.feature_columns)}.<br/>
        <b>Excluded from X:</b> <code>unit</code> (engine ID) and <code>RUL</code> (target only). Note: <code>baseline-gbr-v1.0</code> uses temperature features only — Task 3 will engineer full regime-normalized multi-sensor features to improve RMSE/MAE.</div>
        </div>""",
        unsafe_allow_html=True,
    )

# ==========================================================================
# PAGE 5 — SENSOR DATA
# ==========================================================================
elif page == "🗄️ Sensor Data":
    diag = dataset_bundle.diagnostics
    st.markdown(
        f"""<div class="panel-card">
        <div class="panel-title">🗄️ Validated Sensor Data — Engine #{snap.engine_id:02d} ({snap.subset})</div>
        <div class="panel-sub">Rows: {diag['rows']:,} · Engines: {diag['engines']} · Nulls: {diag['nulls']} · Duplicates: {diag['duplicates']} · Contiguous cycles: {diag['cycles_contiguous']} · RUL step −1: {diag['rul_decrements_by_1']}</div>
        </div>""",
        unsafe_allow_html=True,
    )
    show_cols = st.multiselect(
        "Columns to show",
        list(snap.history_df.columns),
        default=["unit", "cycle", "op1", "op2", "op3", "sensor_2", "sensor_3", "sensor_4", "sensor_7", "RUL"],
    )
    st.dataframe(snap.history_df[show_cols] if show_cols else snap.history_df, use_container_width=True, height=360)

    csv_bytes = snap.history_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download this engine's data (up to selected cycle) as CSV",
        data=csv_bytes,
        file_name=f"{snap.subset}_engine_{snap.engine_id:02d}_upto_{snap.current_cycle}.csv",
        mime="text/csv",
    )

    st.markdown('<div class="panel-title" style="margin-top:16px;">📊 Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(snap.history_df.describe().T, use_container_width=True)

    st.caption(
        f"Excluded constant/near-constant channels for {snap.subset} anomaly scoring: "
        f"{', '.join(model_bundle.sensor_reference.excluded_sensors_) or 'None (all 21 sensors active across 6 regimes)'}"
    )

st.caption(
    f"AeroGuard · Safer Skies, Smarter Engines · Dataset: {snap.subset} · "
    f"Model: {snap.active_model_version} (sklearn {model_bundle.sklearn_version}) · "
    f"{PROTOTYPE_DISCLAIMER}"
)

# Controlled Task 5 replay tick: runs ONLY while is_playing is True and stops at End of Stream.
if replay_state.tick():
    st.session_state["_pending_slider_sync"] = (slider_key, replay_state.current_cycle(eng_cycles) or max_c)
    time.sleep(float(replay_state.speed_sec))
    st.rerun()
