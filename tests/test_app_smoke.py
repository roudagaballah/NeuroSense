"""Automated Streamlit application verification tests using AppTest."""

import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_ENTRYPOINT = Path(__file__).resolve().parents[1] / "app" / "app.py"

LABELS = ["Home", "Upload", "Signal", "Diagnosis", "Models", "Evaluation", "Reports"]


def test_streamlit_app_renders_all_pages_and_diagnosis():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=30)
    at.run()
    assert not at.exception

    pages = ["Home", "Upload signal", "Signal visualization", "Diagnosis", "Model comparison", "Performance", "Reports"]
    for page in pages:
        next(b for b in at.button if b.key == "nav_" + LABELS[pages.index(page)]).click().run()
        assert not at.exception, f"Exception on page '{page}': {at.exception}"

    next(b for b in at.button if b.key == "nav_Upload").click().run()
    load_btn = next(b for b in at.button if b.key == "ns_load_cwru")
    load_btn.click().run()
    assert not at.exception, f"Exception loading CWRU recording: {at.exception}"

    run_btn = next(b for b in at.button if b.key == "ns_run_diagnosis")
    run_btn.click().run()
    assert not at.exception, f"Exception running diagnosis: {at.exception}"
    labels = [m.label for m in at.metric]
    assert any("Class scores" == h.value for h in at.subheader), labels


def test_streamlit_entrypoint_survives_shadowed_sys_path():
    root = APP_ENTRYPOINT.parent.parent
    script = (
        "import os, runpy, sys\n"
        f"app_dir = {str(APP_ENTRYPOINT.parent)!r}\n"
        f"root = {str(root)!r}\n"
        "sys.path[:0] = [app_dir + os.sep, app_dir, root]\n"
        f"ns = runpy.run_path({str(APP_ENTRYPOINT)!r}, run_name='__main__')\n"
        "assert callable(ns['main'])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
