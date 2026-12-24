"""NeuroSense — Intelligent Bearing Fault Diagnosis Streamlit Application."""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "app"
# When Streamlit executes app/app.py directly, its own directory is placed on
# sys.path and the running script can shadow the ``app`` package.
if str(APP_DIR) in sys.path:
    sys.path.remove(str(APP_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if "app" in sys.modules and not hasattr(sys.modules["app"], "__path__"):
    del sys.modules["app"]

from app.components.data_views import (
    render_dataset_explorer,
    render_home_page,
    render_signal_analysis,
)
from app.components.diagnosis_view import render_diagnosis_page
from app.components.performance_view import render_about_page, render_performance_page
from app.components.styles import apply_custom_styles


def main() -> None:
    st.set_page_config(
        page_title="NeuroSense | Bearing Fault Diagnosis",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_styles()

    st.sidebar.title("NeuroSense")
    st.sidebar.caption("Intelligent Bearing Fault Diagnosis")
    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Home / Dashboard",
            "Dataset Explorer",
            "Signal Analysis",
            "Bearing Diagnosis",
            "Model Performance",
            "About Project",
        ],
    )
    st.sidebar.divider()
    st.sidebar.caption("Dataset: CWRU (40 MAT files)\nChannel: Drive End (12 kHz)")

    if page == "Home / Dashboard":
        render_home_page()
    elif page == "Dataset Explorer":
        render_dataset_explorer()
    elif page == "Signal Analysis":
        render_signal_analysis()
    elif page == "Bearing Diagnosis":
        render_diagnosis_page()
    elif page == "Model Performance":
        render_performance_page()
    elif page == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()
