"""Model Performance and About Project views for NeuroSense."""

import pandas as pd
import streamlit as st

from config.params import COMPARISONS_DIR, FIGURES_DIR, FINAL_MODELS_DIR, METRICS_DIR, MODEL_NAMES
from src.utils.io import load_json
from app.components.styles import render_hero


def render_performance_page() -> None:
    render_hero(
        "Model Performance & Scientific Evaluation",
        "All metrics displayed below are loaded directly from saved experimental artifacts (no hardcoded values).",
    )

    comp_csv = COMPARISONS_DIR / "model_comparison_test.csv"
    if not comp_csv.exists():
        st.warning("No saved comparison results found. Run `python main.py compare` after training.")
        return

    comp_df = pd.read_csv(comp_csv)
    best_info_path = FINAL_MODELS_DIR / "best_model_info.json"
    if best_info_path.exists():
        best_info = load_json(best_info_path)
        m = best_info["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected Best Model", best_info["best_model"].upper())
        c2.metric("Test Window Macro-F1", f"{m['test_win_macro_f1']:.4f}")
        c3.metric("Test Window Balanced Acc", f"{m['test_win_balanced_accuracy']:.4f}")
        c4.metric("Test Recording Macro-F1", f"{m['test_rec_macro_f1']:.4f}")
        st.caption(f"Selection Criterion: {best_info['selection_criterion']}")

    st.subheader("All Six Models — Holdout Comparison Table")
    st.dataframe(comp_df, width="stretch", hide_index=True)

    comp_fig = FIGURES_DIR / "all_models_comparison_test.png"
    if comp_fig.exists():
        st.image(str(comp_fig), caption="Window-level vs Recording-level Macro-F1 and Training Time", width="stretch")

    cv_csv = METRICS_DIR / "cv_4fold_summary.csv"
    if cv_csv.exists():
        st.subheader("4-Fold Stratified Group Cross-Validation (All 40 Recordings Out-of-Fold)")
        st.dataframe(pd.read_csv(cv_csv), width="stretch", hide_index=True)

    st.subheader("Inspect Individual Model Diagnostics")
    avail_models = [m for m in MODEL_NAMES if (METRICS_DIR / f"{m}_test_metrics.json").exists()]
    if not avail_models:
        return
    chosen = st.selectbox("Select Model to Inspect", avail_models, format_func=lambda x: x.upper())
    test_metrics = load_json(METRICS_DIR / f"{chosen}_test_metrics.json")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Test Window-Level Classification Report**")
        st.code(test_metrics["window_level"]["classification_report"])
    with col2:
        st.markdown("**Test Recording-Level Predictions**")
        rec_df = pd.DataFrame(test_metrics["recording_level"]["per_recording"])
        st.dataframe(rec_df, width="stretch", hide_index=True)

    f1, f2, f3 = st.columns(3)
    curves_png = FIGURES_DIR / f"{chosen}_training_curves.png"
    cm_win_png = FIGURES_DIR / f"{chosen}_test_cm_window.png"
    cm_rec_png = FIGURES_DIR / f"{chosen}_test_cm_recording.png"
    if curves_png.exists():
        f1.image(str(curves_png), caption="Training & Validation Curves", width="stretch")
    if cm_win_png.exists():
        f2.image(str(cm_win_png), caption="Test Window Confusion Matrix", width="stretch")
    if cm_rec_png.exists():
        f3.image(str(cm_rec_png), caption="Test Recording Confusion Matrix", width="stretch")


def render_about_page() -> None:
    render_hero(
        "About NeuroSense",
        "Architecture, Signal Processing Methodology, Six Custom Deep Learning Models, and Known Limitations.",
    )

    st.markdown(
        """
        ### Project Objective
        NeuroSense diagnoses rolling-element bearing health across **4 final classes** (`Normal`, `Inner_Race`, `Ball`, `Outer_Race`)
        using Drive-End (DE) accelerometer recordings from the **Case Western Reserve University (CWRU) Bearing Dataset** (40 original `.mat` recordings).

        ### Scientific & Anti-Leakage Methodology
        1. **Dataset Validation:** Every `.mat` file is verified for channel presence (`DE` 40/40, `FE` 40/40, `BA` 36/40), RPM metadata (38/40), sampling rate (Normal 48 kHz; Faults 12 kHz), and finite values.
        2. **Anti-Aliased Resampling:** Normal 48 kHz recordings are resampled to 12,000 Hz using `scipy.signal.resample_poly`.
        3. **Recording-Level Splitting:** Recordings are split into Train (28), Validation (6), and Test (6) **before** windowing, plus 4-fold `StratifiedGroupKFold` cross-validation, guaranteeing zero window overlap across splits.
        4. **Train-Only Normalization & Scaling:** Z-score parameters and ANN feature scalers are fitted exclusively on training recordings.
        5. **Windowing:** 1,024-sample windows (~85.3 ms at 12 kHz) with 50% overlap (stride 512).

        ### Six Custom PyTorch Architectures (Trained From Scratch)
        - **ANN:** Multi-layer perceptron over 18 handcrafted time-domain and FFT spectral features.
        - **CNN1D:** 4-block 1D convolutional network with BatchNorm, pooling, and global average pooling.
        - **Simple RNN:** 2-layer `nn.RNN` over 16-sample temporal patches (64 steps) with temporal mean pooling.
        - **LSTM:** 2-layer bidirectional `nn.LSTM` over temporal patches.
        - **GRU:** 2-layer bidirectional `nn.GRU` over temporal patches.
        - **CNN-LSTM:** Hybrid 3-block 1D-CNN feature extractor feeding an LSTM sequence head.

        ### Known Limitations
        - Only **4 independent Normal recordings** exist in the 40-file CWRU subset (10% of recordings), making minority-class generalization sensitive to recording-level split composition; recording-level Macro-F1 and 4-fold CV must be interpreted alongside window-level scores.
        - CWRU laboratory vibration recordings exhibit high signal-to-noise ratio compared to field industrial machinery.
        """
    )
