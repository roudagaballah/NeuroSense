"""Model Performance and About Project views for NeuroSense."""

import pandas as pd
import streamlit as st

from config.params import COMPARISONS_DIR, FIGURES_DIR, FINAL_MODELS_DIR, METRICS_DIR, MODEL_NAMES
from src.utils.io import load_json
from app.components.styles import render_hero


def _fmt_ci(row: dict, key: str) -> str:
    lo, hi = row.get(f"{key}_ci_low"), row.get(f"{key}_ci_high")
    if lo is None or hi is None:
        return ""
    return f"[{float(lo):.3f}, {float(hi):.3f}]"


def render_performance_page() -> None:
    render_hero(
        "Model Performance & Scientific Evaluation",
        "Primary endpoint: recording-level Macro-F1 with 95% cluster-bootstrap CIs. "
        "Six-model comparison uses 2-fold condition-grouped CV strictly inside the 27-recording selection pool; "
        "the 13-recording holdout is evaluated exactly once on the frozen final model. "
        "All values are loaded from saved artifacts (no hardcoded metrics).",
    )

    comp_csv = COMPARISONS_DIR / "model_comparison_selection_cv.csv"
    if not comp_csv.exists():
        st.warning("No saved comparison results found. Run the corrected experiment pipeline first.")
        return

    comp_df = pd.read_csv(comp_csv)
    best_info_path = FINAL_MODELS_DIR / "best_model_info.json"
    holdout_path = METRICS_DIR / "final_holdout_metrics.json"
    if best_info_path.exists():
        best_info = load_json(best_info_path)
        selected = str(best_info["selected_model"])
        m = best_info["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frozen Final Model (Selection-Pool CV Only)", selected.upper())
        c2.metric(
            "Selection-Pool CV OOF Rec Macro-F1",
            f"{float(m['cv_rec_macro_f1_mean']):.4f}",
            f"±{float(m['cv_rec_macro_f1_std']):.4f} (3 seeds)",
        )
        c3.metric("CV OOF 95% Bootstrap CI", _fmt_ci(m, "cv_rec_ensemble"))
        c4.metric("CV Detection Balanced Acc", f"{float(m['cv_detection_balanced_accuracy']):.4f}")
        st.caption(f"Selection criterion: {best_info['selection_criterion']}")

    st.subheader("All Six Models — Selection-Pool Condition-Grouped CV (27 Recordings, 3 Seeds)")
    st.dataframe(comp_df, width="stretch", hide_index=True)

    comp_fig = FIGURES_DIR / "all_models_comparison_cv.png"
    if comp_fig.exists():
        st.image(str(comp_fig), caption="Six-Model Selection-Pool CV Macro-F1 and Training Duration", width="stretch")

    cv_csv = METRICS_DIR / "cv_condition_group_summary.csv"
    if cv_csv.exists():
        with st.expander("2-Fold Condition-Grouped Nested CV (27-recording selection pool, 3 seeds)", expanded=False):
            st.markdown(
                "Each outer fold withholds one fault diameter per fault class (0.007\" vs 0.014\"), "
                "so validation tests generalization to an unseen physical fault condition. "
                "Epoch budgets are selected on a condition-grouped inner split of the selection pool "
                "before outer folds are trained; no outer evaluation partition is used for early stopping "
                "or checkpoint selection. The 13-recording 0.021\" + Normal 100 holdout is excluded from "
                "every fold, budget, ablation, and selection decision (enforced by assertions)."
            )
            st.dataframe(pd.read_csv(cv_csv), width="stretch", hide_index=True)

    abl_path = METRICS_DIR / "ablations_corrected_summary.json"
    diag_path = METRICS_DIR / "amplitude_diagnostics.json"
    if abl_path.exists():
        with st.expander("Controlled Ablations — Amplitude Shortcut & Recording Imbalance", expanded=True):
            st.markdown(
                "Run on the 27-recording selection pool (2-fold condition-grouped CV; 0.021\" holdout never used). "
                "The amplitude-shortcut protocols remove the Normal-vs-fault RMS/DC offset shortcut; "
                "imbalance strategies are compared without ever combining a weighted loss with a weighted sampler."
            )
            st.dataframe(pd.DataFrame(load_json(abl_path)), width="stretch", hide_index=True)
            if diag_path.exists():
                diag = load_json(diag_path)
                rows = [
                    {"protocol": p, **v}
                    for p, v in diag.get("protocols", {}).items()
                ]
                st.caption(
                    "Train-only amplitude threshold applied to validation windows: RMS-only AUC/accuracy "
                    "quantifies how easily Normal vs fault is separated by amplitude alone."
                )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if holdout_path.exists():
        st.divider()
        st.subheader("Untouched 0.021\" + Normal 100 Holdout — Single Frozen Model (Evaluated Once)")
        hm = load_json(holdout_path)
        rec_level = hm["recording_level"]
        det = hm.get("recording_level_detection", {})
        win_level = hm.get("window_level", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Holdout Model", str(hm["model_name"]).upper())
        c2.metric("Recording Macro-F1 (Primary)", f"{rec_level['macro_f1']:.4f}", _fmt_ci(rec_level, "macro_f1"))
        c3.metric("Normal False Alarms", int(det.get("normal_false_alarms", 0)))
        c4.metric("Missed Faults", int(det.get("missed_faults", 0)))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Recording Accuracy", f"{rec_level['accuracy']:.4f}")
        m2.metric("Recording Balanced Accuracy", f"{rec_level['balanced_accuracy']:.4f}")
        m3.metric("Detection Balanced Accuracy", f"{det.get('balanced_accuracy', 0.0):.4f}")
        m4.metric("Window Macro-F1 (Diagnostic)", f"{win_level.get('macro_f1', 0.0):.4f}", f"{rec_level.get('num_windows', 0)} windows")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Holdout Recording-Level Classification Report**")
            st.code(rec_level["classification_report"])
        with col2:
            st.markdown("**Holdout Recording-Level Predictions**")
            st.dataframe(pd.DataFrame(rec_level["per_recording"]), width="stretch", hide_index=True)

        st.caption(
            "Fault-only conditional metrics are supplementary: "
            f"balanced accuracy = {hm.get('recording_level_fault_only_supplementary', {}).get('balanced_accuracy', float('nan')):.4f}."
        )

        f1, f2, f3 = st.columns(3)
        for col, path, caption in [
            (f1, FIGURES_DIR / "final_model_training_curves.png", "Final Model Training & Monitor Curves"),
            (f2, FIGURES_DIR / "final_holdout_cm_window.png", "Holdout Window Confusion Matrix (diagnostic)"),
            (f3, FIGURES_DIR / "final_holdout_cm_recording.png", "Holdout Recording Confusion Matrix (primary)"),
        ]:
            if path.exists():
                col.image(str(path), caption=caption, width="stretch")

        for name in MODEL_NAMES:
            cv_cm = FIGURES_DIR / f"{name}_cv_condition_cm_recording.png"
            if cv_cm.exists() and name == str(hm["model_name"]):
                st.image(str(cv_cm), caption=f"{name.upper()} Selection-Pool CV OOF Recording Confusion Matrix", width=340)


def render_about_page() -> None:
    render_hero(
        "About NeuroSense",
        "Architecture, Leakage-Controlled Signal Processing Methodology, Six Custom Models, and Known Limitations.",
    )

    st.markdown(
        """
        ### Project Objective
        NeuroSense diagnoses rolling-element bearing health across **4 classes** (`Normal`, `Inner_Race`, `Ball`, `Outer_Race`)
        from the **Case Western Reserve University (CWRU) Bearing Dataset** (40 original `.mat` Drive-End recordings).

        ### Anti-Leakage Methodology
        1. **Physical Condition Definition:** A fault condition is `(class_label, fault_diameter)` × load.
           All 4 loads of the same fault type and diameter are kept together in the same split/fold so no
           same-diameter sibling recording crosses a split boundary.
        2. **Untouched Holdout:** All 0.021" fault recordings (3 fault classes × 4 loads = 12) plus Normal 100
           form a 13-recording unseen-diameter holdout evaluated **once** on the single frozen final model.
           Selection/ablations use only the remaining 27 recordings (0.007"/0.014" + Normal 97–99).
        3. **Selection-Pool Condition-Grouped CV:** 2-fold nested CV strictly inside the 27-recording selection pool
           withholds one fault diameter per fault class per fold. Epoch budgets come from a condition-grouped inner
           split of the selection pool and are fixed for both outer folds; no outer evaluation partition selects
           checkpoints or early stopping. Complementary leave-one-load-out CV measures load generalization only.
        4. **Consistent Acquisition:** Normal recordings (48 kHz) are anti-alias resampled to 12 kHz; per-recording
           DE/RPM consistency is verified. Frozen normalization/gain-augmentation protocol is selected from
           selection-pool validation ablations only.
        5. **Windowing:** 1,024-sample windows (~85.3 ms at 12 kHz) with 50% overlap for training;
           **non-overlapping** evaluation windows to avoid inflated window-level confidence intervals.
        6. **Recording-Balanced Evaluation:** Primary endpoint is recording-level Macro-F1 with 95% cluster
           bootstrap CIs, together with healthy-vs-fault detection and 4×4 confusion matrices. Fault-only
           conditional accuracy is reported as supplementary (never as a headline generalization result).
        7. **Amplitude-Shortcut Control:** Controlled normalization/gain-ablation protocols test whether
           the model relies on the Normal-vs-fault amplitude/DC offset rather than fault signatures.

        ### Six Custom PyTorch Architectures (Trained From Scratch)
        - **ANN:** MLP over 17 handcrafted time-domain and FFT spectral features (mean DC feature removed).
        - **CNN1D:** 4-block 1D convolutional network with BatchNorm, pooling, and global average pooling.
        - **Simple RNN:** 2-layer `nn.RNN` over 16-sample temporal patches with temporal mean pooling.
        - **LSTM:** 2-layer bidirectional `nn.LSTM` over temporal patches.
        - **GRU:** 2-layer bidirectional `nn.GRU` over temporal patches.
        - **CNN-LSTM:** Hybrid 3-block 1D-CNN feature extractor feeding an LSTM sequence head.

        ### Known Limitations
        - **All four Normal recordings come from one healthy bearing** (loads 0–3 HP, no fault diameter).
          They cannot be assigned a fault diameter; Normal is therefore grouped per recording so every fold
          retains Normal. "Unseen condition" strictly means unseen *fault* condition; Normal generalization is
          to unseen operating load of the same healthy bearing, not an independent healthy bearing.
        - Only 13 recordings are in the untouched holdout and 40 independent recordings in total, so
          recording-level confidence intervals are wide; small differences between architectures are not
          statistically decisive. The 2-fold CV outer-training partitions contain only one fault condition
          per class, so epoch budgets must be derived from an inner split of the selection pool.
        - CWRU laboratory vibration signals have a much higher signal-to-noise ratio than field machinery.
        - Window-level scores are diagnostic only; recording-level endpoints are authoritative.
        """
    )
