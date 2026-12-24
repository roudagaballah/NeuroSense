"""NeuroSense — Intelligent Bearing Fault Diagnosis Streamlit Application."""

import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "app"


def _normalized(path: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(path)))


def _ensure_package_import() -> None:
    app_dir_norm = _normalized(str(APP_DIR))
    root_norm = _normalized(str(PROJECT_ROOT))
    cleaned = []
    for entry in sys.path:
        try:
            candidate = os.getcwd() if not entry else entry
            if _normalized(candidate) == app_dir_norm:
                continue
        except (OSError, ValueError):
            pass
        cleaned.append(entry)
    sys.path[:] = cleaned
    if not sys.path or _normalized(sys.path[0]) != root_norm:
        sys.path.insert(0, str(PROJECT_ROOT))

    app_module = sys.modules.get("app")
    if app_module is not None and (
        not hasattr(app_module, "__path__")
        or Path(getattr(app_module, "__file__", "") or "").name == "app.py"
    ):
        del sys.modules["app"]


if __name__ == "app":
    raise RuntimeError(
        "app/app.py must be run as a Streamlit script from the project root, "
        "not imported as top-level module 'app'."
    )

_ensure_package_import()

from app.components.about_view import render_about_page
from app.components.dataset_view import render_dataset_explorer_page
from app.components.diagnosis_view import render_diagnosis_page
from app.components.home_view import render_home_page
from app.components.performance_view import render_performance_page
from app.components.signal_analysis_view import render_signal_analysis_page
from app.components.signal_state import (
    NAV_KEY,
    NAV_REQUEST_KEY,
    get_active_signal,
    load_checkpoint_info_cached,
)
from app.components.styles import apply_custom_styles

PAGES = {
    "Home / Dashboard": ("◈", render_home_page),
    "Signal Upload & Diagnosis": ("▶", render_diagnosis_page),
    "Signal Analysis": ("∿", render_signal_analysis_page),
    "Dataset Explorer": ("▦", render_dataset_explorer_page),
    "Model Performance": ("◉", render_performance_page),
    "About Project": ("ⓘ", render_about_page),
}


def main() -> None:
    st.set_page_config(
        page_title="NeuroSense | Bearing Fault Diagnosis",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_styles()

    st.sidebar.markdown(
        '<div style="font-size:1.45rem;font-weight:700;color:#F5F1E8;letter-spacing:0.04em;">◈ NeuroSense</div>'
        '<div style="font-size:0.82rem;color:#D8C5A5;margin-top:0.15rem;">Intelligent Bearing Fault Diagnosis</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.divider()
    pending_page = st.session_state.pop(NAV_REQUEST_KEY, None)
    if pending_page in PAGES:
        st.session_state[NAV_KEY] = pending_page
    page = st.sidebar.radio(
        "Navigation",
        options=list(PAGES.keys()),
        format_func=lambda p: f"{PAGES[p][0]}  {p}",
        key=NAV_KEY,
    )
    st.sidebar.divider()
    ckpt = load_checkpoint_info_cached()
    st.sidebar.caption(
        f"Model: {ckpt['meta']['model_name'].upper() if ckpt['available'] else 'MISSING'} · "
        f"Dataset: CWRU (40 MAT files) · 12 kHz DE"
    )
    active = get_active_signal()
    if active is not None:
        st.sidebar.caption(f"Active signal: {active['label']} ({active['sampling_rate']:,} Hz)")
    else:
        st.sidebar.caption("Active signal: none selected")

    PAGES[page][1]()


if __name__ == "__main__":
    main()
