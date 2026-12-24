"""About Project view describing the actual NeuroSense implementation."""

import pandas as pd
import streamlit as st

from app.components.styles import CLASS_COLORS, CLASS_DESCRIPTIONS, CLASS_LABELS, render_hero, render_section


def render_about_page() -> None:
    """Render accurate project documentation matching the implemented backend."""
    render_hero(
        "About NeuroSense",
        "Architecture, leakage-controlled signal processing, checkpoint-driven inference, "
        "and scientific evaluation methodology of the implemented system.",
        eyebrow="PROJECT DOCUMENTATION · IMPLEMENTATION REFERENCE",
    )

    render_section("Project Objective & Bearing Fault Diagnosis Problem")
    st.markdown(
        "Rolling-element bearings are critical rotating-machine components. Localized defects on "
        "the inner race, rolling elements (balls), or outer race generate characteristic vibration "
        "impulses. NeuroSense performs **4-class bearing health diagnosis** from raw vibration "
        "signals using a deep learning classifier trained entirely from scratch on the "
        "**Case Western Reserve University (CWRU) Bearing Dataset** (40 original Drive-End .mat recordings)."
    )

    st.markdown("### Diagnostic Classes")
    for cls in ("Normal", "Inner_Race", "Ball", "Outer_Race"):
        st.markdown(
            f"""
            <div class="ns-card" style="border-left: 5px solid {CLASS_COLORS[cls]};">
                <h4>{CLASS_LABELS[cls]}</h4>
                <p>{CLASS_DESCRIPTIONS[cls]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    render_section("CWRU Dataset & Splitting Methodology")
    st.markdown(
        "- **40 real recordings:** 4 Normal (48 kHz, resampled to 12 kHz), 36 faulty (12 kHz), "
        "Drive-End (DE) channel as primary model input; FE/BA available for exploratory inspection.\n"
        "- **Physical condition groups:** All 4 operating loads (0–3 HP) of a `(fault class, fault diameter)` "
        "condition stay together in one split or fold, preventing same-diameter sibling leakage.\n"
        "- **Untouched holdout:** All 0.021\" diameter fault recordings (12) plus Normal 100 form a "
        "13-recording holdout evaluated **once** on the single frozen final model.\n"
        "- **Selection pool:** The remaining 27 recordings drive protocol decisions and 2-fold "
        "condition-grouped CV (3 seeds); the holdout never influences any selection decision."
    )

    st.divider()
    render_section("Signal Preprocessing, Windowing & Features")
    st.markdown(
        "- **Cleaning:** `clean_signal` verifies finiteness and interpolates isolated invalid samples.\n"
        "- **Resampling:** `resample_to_rate` applies polyphase anti-alias filtering to convert "
        "48 kHz Normal recordings to the 12 kHz target rate.\n"
        "- **Normalization:** The frozen checkpoint uses `per_window_zscore` (zero mean / unit variance "
        "per window), removing amplitude/DC-offset shortcuts without using test statistics.\n"
        "- **Windowing:** Fixed **1,024-sample windows** (~85.3 ms at 12 kHz) with non-overlapping "
        "evaluation stride **1,024** (50% overlap used during training only).\n"
        "- **Feature extraction:** Used only by the ANN model (12 time-domain + 6 frequency-domain "
        "features, with mean/DC feature excluded under the frozen protocol). The GRU consumes raw "
        "normalized 1D windows directly."
    )

    st.divider()
    render_section("Selected Model: Two-Layer Bidirectional GRU & Inference")
    st.markdown(
        "Six custom PyTorch architectures (ANN, 1D-CNN, Simple RNN, LSTM, GRU, CNN-LSTM) were "
        "compared under the identical frozen protocol. The **2-layer Bidirectional GRU** "
        "(patch size 16, hidden size 64, dropout 0.3; 114,756 trainable parameters) was selected "
        "from the 27-recording selection pool and saved to `models/final/best_model.pt` with "
        "self-contained preprocessing metadata in `models/final/best_model_info.json`.\n\n"
        "**Live inference** (`src/inference.py`) is checkpoint-driven: sampling rate, channel, "
        "normalization protocol, window size, evaluation stride, and class order are read from the "
        "checkpoint itself. Every input follows "
        "Validation → Cleaning → Resampling → Normalization → Windowing → GRU Forward Pass → "
        "Mean Softmax Probability Pooling → Recording-Level Diagnosis."
    )

    st.divider()
    render_section("Evaluation Methodology")
    st.markdown(
        "The authoritative endpoint is **recording-level Macro-F1** with 95% cluster-bootstrap "
        "confidence intervals over independent physical recordings, accompanied by balanced "
        "accuracy, healthy-vs-fault detection metrics, and 4×4 confusion matrices. Window-level "
        "scores are diagnostic only. The GUI's live prediction score is an uncalibrated averaged "
        "softmax probability and is never presented as evaluation accuracy."
    )

    st.divider()
    render_section("Technologies Used")
    tech = [
        {"Layer": "Frontend / GUI", "Technology": "Streamlit (AppTest-verified), custom Navy + Beige CSS theme"},
        {"Layer": "Deep Learning", "Technology": "PyTorch (CPU-compatible, custom models trained from scratch)"},
        {"Layer": "Signal Processing", "Technology": "NumPy, SciPy (resample_poly, Welch PSD, Butterworth filtering)"},
        {"Layer": "Data & Features", "Technology": "pandas, scikit-learn (StandardScaler), MATLAB .mat via scipy.io"},
        {"Layer": "Visualization", "Technology": "Matplotlib (theme-consistent scientific charts)"},
    ]
    st.dataframe(pd.DataFrame(tech), width="stretch", hide_index=True)

    st.caption("All descriptions above reflect the actual implemented pipeline and verified artifacts.")
