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

from app.components import ns_pages as P
from app.components.signal_state import NAV_KEY, NAV_REQUEST_KEY, request_page
from app.components.styles import apply_custom_styles

PAGES = {"Home": P.home, "Upload signal": P.upload, "Signal visualization": P.signal,
         "Diagnosis": P.diagnosis, "Model comparison": P.comparison,
         "Performance": P.performance, "Reports": P.reports}


def main() -> None:
    st.set_page_config(page_title="NeuroSense", page_icon="⚙️", layout="wide")
    apply_custom_styles()
    pending = st.session_state.pop(NAV_REQUEST_KEY, None)
    if pending in PAGES:
        st.session_state[NAV_KEY] = pending
    current = st.session_state.setdefault(NAV_KEY, "Home")
    with st.container(key="topnav"):
        cols = st.columns([1.6, 1, 1, 1, 1.2, 1.1, 1.2, 1.1], vertical_alignment="center")
        cols[0].markdown('<span class="brand">◎ NeuroSense</span>', unsafe_allow_html=True)
        for col, (name, label) in zip(cols[1:], zip(PAGES, LABELS)):
            col.button(label, key=f"nav_{label}", on_click=request_page, args=(name,),
                       type="primary" if name == current else "secondary", width="stretch")
    PAGES[current]()
    st.markdown('<div class="foot">NeuroSense bearing fault diagnosis. Decision support only; confirm findings by physical inspection.</div>', unsafe_allow_html=True)


LABELS = ["Home", "Upload", "Signal", "Diagnosis", "Models", "Evaluation", "Reports"]

if __name__ == "__main__":
    main()
