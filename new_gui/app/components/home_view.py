"""Home / Dashboard view summarizing real NeuroSense artifacts and workflow."""

import pandas as pd
import streamlit as st

from config.params import CLASS_NAMES, METRICS_DIR, TARGET_SAMPLING_RATE, WINDOW_SIZE

from app.components.charts import plot_class_counts
from app.components.signal_state import (
    load_checkpoint_info_cached,
    load_metadata_cached,
    request_page,
)
from app.components.styles import (
    CLASS_COLORS,
    CLASS_DESCRIPTIONS,
    CLASS_LABELS,
    NAVY,
    TEAL,
    class_badge,
    render_hero,
    render_section,
    render_status,
)
from src.utils.io import load_json


def render_home_page() -> None:
    """Render a real, artifact-backed system overview with a diagnosis entry point."""
    render_hero(
        "NeuroSense — Intelligent Bearing Fault Diagnosis",
        "A leakage-free deep learning condition-monitoring system for the CWRU bearing dataset. "
        "Upload a vibration signal or select a real recording, then run the frozen GRU model.",
        eyebrow="PROJECT OVERVIEW · INDUSTRIAL AI CONDITION MONITORING",
    )

    meta = load_metadata_cached()
    ckpt = load_checkpoint_info_cached()
    best_info_path = ckpt.get("best_info_path")
    best_info = load_json(best_info_path) if best_info_path and best_info_path.exists() else None
    holdout_path = METRICS_DIR / "final_holdout_metrics.json"
    holdout = load_json(holdout_path) if holdout_path.exists() else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", "CWRU", f"{len(meta)} MAT recordings")
    c2.metric("Target Sampling Rate", f"{TARGET_SAMPLING_RATE:,} Hz", "DE channel")
    c3.metric("Selected Model", (ckpt["meta"]["model_name"].upper() if ckpt["available"] else "MISSING"), "2-layer BiGRU")
    c4.metric("Final Checkpoint", "READY" if ckpt["available"] else "MISSING", "models/final/best_model.pt")

    st.markdown("")
    start_col, status_col = st.columns([1.2, 1])
    with start_col:
        if st.button("Start New Diagnosis", type="primary", key="ns_start_diagnosis"):
            request_page("Signal Upload & Diagnosis")
            st.rerun()
    with status_col:
        render_status("FROZEN GRU CHECKPOINT READY" if ckpt["available"] else "CHECKPOINT MISSING", "ready" if ckpt["available"] else "error")

    st.divider()
    render_section(
        "Bearing Condition Distribution",
        "Actual recording counts from the validated CWRU metadata (4 diagnostic classes).",
    )
    dist_left, dist_right = st.columns([1.1, 1])
    with dist_left:
        plot_class_counts(meta, CLASS_NAMES)
    with dist_right:
        counts = meta["class_label"].value_counts().to_dict()
        for cls in CLASS_NAMES:
            st.markdown(
                f"""
                <div class="ns-card" style="border-left: 5px solid {CLASS_COLORS[cls]};">
                    <h4>{CLASS_LABELS[cls]} · {int(counts.get(cls, 0))} recordings</h4>
                    <p>{CLASS_DESCRIPTIONS[cls]}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    render_section("Model Evaluation Summary", "Loaded directly from saved canonical evaluation artifacts.")
    if best_info is not None:
        m = best_info["metrics"]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Selection-Pool CV Rec Macro-F1", f"{float(m['cv_rec_macro_f1_mean']):.4f}", f"±{float(m['cv_rec_macro_f1_std']):.4f} (3 seeds)")
        e2.metric("CV 95% Bootstrap CI", f"[{float(m['cv_rec_ensemble_ci_low']):.3f}, {float(m['cv_rec_ensemble_ci_high']):.3f}]")
        e3.metric("CV Detection Balanced Acc", f"{float(m['cv_detection_balanced_accuracy']):.4f}")
        if holdout is not None:
            rec_level = holdout["recording_level"]
            det = holdout.get("recording_level_detection", {})
            e4.metric("Untouched Holdout Rec Macro-F1", f"{rec_level['macro_f1']:.4f}", f"det bAcc {det.get('balanced_accuracy', 0.0):.4f}")
        st.caption(
            "Primary endpoint: recording-level Macro-F1 with 95% cluster-bootstrap CIs. "
            "The 13-recording 0.021\" + Normal 100 holdout was evaluated exactly once on the frozen model."
        )
    else:
        st.warning("Saved model selection artifact `models/final/best_model_info.json` is missing.")

    st.divider()
    render_section("Interactive Pipeline", "All steps run through the existing backend and checkpoint metadata.")
    steps = pd.DataFrame([
        {"Step": "1. Input", "Description": "Upload .mat / .npy / .csv or select one of 40 real CWRU recordings"},
        {"Step": "2. Validation", "Description": "Extension, content, channel, length, and sampling-rate checks"},
        {"Step": "3. Preprocessing", "Description": "clean_signal + polyphase resampling to 12 kHz + checkpoint normalization"},
        {"Step": "4. Windowing", "Description": f"non-overlapping {WINDOW_SIZE}-sample windows (stride 1024)"},
        {"Step": "5. GRU Inference", "Description": "2-layer Bidirectional GRU loaded from models/final/best_model.pt"},
        {"Step": "6. Aggregation", "Description": "mean-probability pooling across all windows → recording-level diagnosis"},
    ])
    st.dataframe(steps, width="stretch", hide_index=True)
