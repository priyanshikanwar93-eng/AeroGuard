"""Streamlit AppTest smoke test ensuring all 5 pages render with zero exceptions."""

import os
import sys

import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

APP_PATH = os.path.join(ROOT, "app.py")


@pytest.mark.parametrize(
    "page_name",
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
)
def test_app_renders_every_page_cleanly(page_name):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception, f"Initial load exception: {at.exception}"

    at.sidebar.radio[0].set_value(page_name).run()
    assert not at.exception, f"Exception on {page_name}: {at.exception}"


def test_app_dataset_switching_fd002_and_spike_simulation():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Switch dataset to FD002 (6 operating regimes).
    at.sidebar.selectbox[0].set_value("FD002").run()
    assert not at.exception

    # Selectbox index: 0=Dataset, 1=Engine ID, 2=Fault pattern, 3=Inject into sensor.
    sim_box = at.sidebar.selectbox[3]
    assert len(sim_box.options) > 2
    sim_box.set_value("sensor_2").run()
    assert not at.exception
    # Confirm simulation warning banner rendered.
    joined_md = " ".join(m.value for m in at.markdown)
    assert "SIMULATION MODE ACTIVE" in joined_md
    assert "CRITICAL RISK" in joined_md


def test_realtime_monitor_reset_and_step_no_widget_error():
    """Regression test: clicking Reset and Step on Real-Time Monitor must never
    raise StreamlitWidgetAlreadyInstantiatedError."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("📡 Real-Time Monitor").run()
    assert not at.exception

    reset_btn = [b for b in at.button if b.key == "rt_reset"][0]
    reset_btn.click().run()
    assert not at.exception, f"Reset error: {at.exception}"
    assert at.sidebar.slider[0].value == 1

    step_btn = [b for b in at.button if b.key == "rt_step"][0]
    step_btn.click().run()
    assert not at.exception, f"Step error: {at.exception}"
    assert at.sidebar.slider[0].value == 6


def test_maintenance_nominal_card_has_no_raw_indented_ul():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("🔧 Maintenance").run()
    assert not at.exception
    for md in at.markdown:
        assert "\n        <ul" not in md.value
        assert "\n        <div class=\"disclaimer\"" not in md.value
