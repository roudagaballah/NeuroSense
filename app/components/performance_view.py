"""Model Performance view backed exclusively by saved canonical evaluation artifacts."""

import pandas as pd
import streamlit as st

from config.params import CLASS_NAMES, COMPARISONS_DIR, FIGURES_DIR, FINAL_MODELS_DIR, METRICS_DIR
from src.utils.io import load_json

from app.components.styles import (
    CLASS_LABELS,
    render_hero,
    render_section,
    render_status,
)


def _per_class_table(per_class: dict) -> pd.DataFrame:
    rows = []
    for cls, vals in per_class.items():
        rows.append({
            "Class": CLASS_LABELS.get(cls, cls),
            "Precision": round(float(vals["precision"]), 4),
            "Recall": round(float(vals["recall"]), 4),
            "F1-score": round(float(vals["f1_score"]), 4),
            "Support": int(vals["support"]),
        })
    return pd.DataFrame(rows)


def render_performance_page() -> None:
    """Display verified final GRU and six-model comparison results from saved files."""
    render_hero(
        "Model Performance & Scientific Evaluation",
        "All values below are loaded directly from saved evaluation artifacts. "
        "Primary endpoint: recording-level Macro-F1 with 95% cluster-bootstrap CIs on the "
        "untouched 13-recording holdout (evaluated once). No metrics are recomputed or fabricated.",
        eyebrow="EVALUATION · SAVED CANONICAL ARTIFACTS",
    )

    holdout_path = METRICS_DIR / "final_holdout_metrics.json"
    best_info_path = FINAL_MODELS_DIR / "best_model_info.json"
    comp_csv = COMPARISONS_DIR / "model_comparison_selection_cv.csv"

    if not holdout_path.exists():
        render_status("HOLDOUT ARTIFACT MISSING", "error")
        st.error(
            "`results/metrics/final_holdout_metrics.json` is missing. "
            "It is required to display the authoritative final GRU evaluation results."
        )
        return

    hm = load_json(holdout_path)
    rec = hm["recording_level"]
    win = hm["window_level"]
    det = hm.get("recording_level_detection", {})
    boot = rec.get("bootstrap", {})
    render_status(f"SAVED FINAL EVALUATION · {str(hm['model_name']).upper()}", "ready")

    st.markdown("### Untouched Holdout — Recording-Level Primary Endpoint")
    e1, e2, e3, e4 = st.columns(4)
    f1_boot = boot.get("macro_f1", {})
    e1.metric(
        "Recording Macro-F1",
        f"{rec['macro_f1']:.4f}",
        f"95% CI [{f1_boot['ci_lower']:.3f}, {f1_boot['ci_upper']:.3f}]" if "ci_lower" in f1_boot else "",
    )
    e2.metric("Recording Balanced Accuracy", f"{rec['balanced_accuracy']:.4f}")
    e3.metric("Detection Balanced Accuracy", f"{det.get('balanced_accuracy', 0.0):.4f}", f"{det.get('normal_false_alarms', 0)} false alarms · {det.get('missed_faults', 0)} missed faults")
    e4.metric("Recording Accuracy", f"{rec['accuracy']:.4f}", f"{rec['num_samples']} recordings")

    c1, c2 = st.columns(2)
    with c1:
        render_section("Per-Class Precision / Recall / F1 (Recording-Level Primary)")
        st.dataframe(_per_class_table(rec["per_class"]), width="stretch", hide_index=True)
    with c2:
        render_section("Per-Class Precision / Recall / F1 (Window-Level Diagnostic)")
        st.dataframe(_per_class_table(win["per_class"]), width="stretch", hide_index=True)

    c3, c4 = st.columns(2)
    with c3:
        render_section("Recording-Level Confusion Matrix")
        cm_rec = pd.DataFrame(
            rec["confusion_matrix"],
            index=[CLASS_LABELS.get(c, c) for c in CLASS_NAMES],
            columns=[CLASS_LABELS.get(c, c) for c in CLASS_NAMES],
        )
        st.dataframe(cm_rec, width="stretch")
    with c4:
        render_section("Window-Level Confusion Matrix (Diagnostic)")
        cm_win = pd.DataFrame(
            win["confusion_matrix"],
            index=[CLASS_LABELS.get(c, c) for c in CLASS_NAMES],
            columns=[CLASS_LABELS.get(c, c) for c in CLASS_NAMES],
        )
        st.dataframe(cm_win, width="stretch")

    fig_rec = FIGURES_DIR / "final_holdout_cm_recording.png"
    fig_win = FIGURES_DIR / "final_holdout_cm_window.png"
    if fig_rec.exists() or fig_win.exists():
        f1, f2 = st.columns(2)
        if fig_rec.exists():
            with f1:
                st.image(str(fig_rec), caption="Saved Holdout Recording Confusion Matrix (primary)", width="stretch")
        if fig_win.exists():
            with f2:
                st.image(str(fig_win), caption="Saved Holdout Window Confusion Matrix (diagnostic)", width="stretch")

    st.divider()
    render_section("Six-Model Selection-Pool Comparison (27 Recordings, 3 Seeds)")
    if best_info_path.exists():
        best_info = load_json(best_info_path)
        st.caption(
            f"Selected model: **{best_info['selected_model'].upper()}** · "
            f"criterion: mean 3-seed OOF recording-level Macro-F1 from 2-fold condition-grouped CV "
            f"strictly inside the selection pool."
        )
    if comp_csv.exists():
        comp_df = pd.read_csv(comp_csv)
        st.dataframe(comp_df, width="stretch", hide_index=True)
    else:
        st.warning("`results/comparisons/model_comparison_selection_cv.csv` is missing.")
    comp_fig = FIGURES_DIR / "all_models_comparison_cv.png"
    if comp_fig.exists():
        st.image(str(comp_fig), caption="Saved Six-Model CV Comparison", width="stretch")

    with st.expander("Holdout Recording-Level Predictions (13 Recordings)", expanded=False):
        st.dataframe(pd.DataFrame(rec["per_recording"]), width="stretch", hide_index=True)

    with st.expander("Saved Training & CV Visualizations", expanded=False):
        v1, v2 = st.columns(2)
        for col, fname, caption in [
            (v1, "final_model_training_curves.png", "Final GRU Training & Monitor Curves"),
            (v2, "gru_cv_condition_cm_recording.png", "GRU Selection-Pool CV OOF Confusion Matrix"),
        ]:
            path = FIGURES_DIR / fname
            if path.exists():
                with col:
                    st.image(str(path), caption=caption, width="stretch")

    ablation_path = METRICS_DIR / "ablations_corrected_summary.json"
    if ablation_path.exists():
        with st.expander("Controlled Ablations (Selection Pool Only)", expanded=False):
            st.dataframe(pd.DataFrame(load_json(ablation_path)), width="stretch", hide_index=True)
