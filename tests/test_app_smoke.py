"""Automated Streamlit application verification tests using AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_ENTRYPOINT = Path(__file__).resolve().parents[1] / "app" / "app.py"


def test_streamlit_app_renders_all_pages_and_diagnosis():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=30)
    at.run()
    assert not at.exception

    pages = [
        "Home / Dashboard",
        "Dataset Explorer",
        "Signal Analysis",
        "Bearing Diagnosis",
        "Model Performance",
        "About Project",
    ]
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on page '{page}': {at.exception}"

    # Verify interactive Bearing Diagnosis execution using an actual trained checkpoint
    at.sidebar.radio[0].set_value("Bearing Diagnosis").run()
    assert not at.exception
    if at.button:
        at.button[0].click().run()
        assert not at.exception
        assert len(at.metric) >= 3
