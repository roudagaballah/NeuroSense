"""Bearing Diagnosis (live inference) view for NeuroSense."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config.params import CLASS_NAMES, RAW_DATA_DIR, SIGNAL_CHANNEL, SPLITS_DIR, TARGET_SAMPLING_RATE
from src.inference import (
    get_available_checkpoints,
    parse_uploaded_signal,
    predict_cwru_recording,
    predict_signal,
    validate_checkpoint_metadata,
)
from src.training import load_checkpoint
from app.components.data_views import load_metadata_cached
from app.components.styles import CLASS_COLORS, CLASS_DESCRIPTIONS, render_hero


def render_diagnosis_page() -> None:
    render_hero(
        "Bearing Fault Diagnosis",
        "Run the frozen final NeuroSense checkpoint with strictly checkpoint-driven preprocessing "
        "(12 kHz resampling, protocol-specific normalization, fixed window/stride, and mean-softmax-score pooling).",
    )

    ckpts = get_available_checkpoints()
    if not ckpts:
        st.warning(
            "No final model checkpoint was found in `models/final/`. "
            "Run `python -m scripts.run_corrected_pipeline --stage all` first."
        )
        return

    col1, col2 = st.columns([1, 1])
    with col1:
        model_choice = st.selectbox(
            "Frozen Final Checkpoint",
            options=list(ckpts.keys()),
            format_func=lambda m: m.upper(),
        )
    with col2:
        source_mode = st.radio(
            "Input Source",
            options=["Existing CWRU Recording", "Upload Signal File (.mat / .npy / .csv)"],
            horizontal=True,
        )

    ckpt_path = ckpts[model_choice]
    try:
        ckpt_meta = validate_checkpoint_metadata(load_checkpoint(ckpt_path)[0])
    except (ValueError, FileNotFoundError) as exc:
        st.error(f"Checkpoint metadata validation failed: {exc}")
        return
    st.caption(
        f"Checkpoint: `{ckpt_meta['model_name'].upper()}` · protocol `{ckpt_meta['protocol']}` · "
        f"window `{ckpt_meta['window_size']}` / stride `{ckpt_meta['evaluation_stride']}` · "
        f"target rate `{ckpt_meta['target_sampling_rate']:,}` Hz"
    )

    result = None
    if source_mode == "Existing CWRU Recording":
        meta = load_metadata_cached()
        split_lookup = {}
        splits_path = SPLITS_DIR / "condition_group_holdout.csv"
        if splits_path.exists():
            sdf = pd.read_csv(splits_path)
            split_lookup = sdf.set_index("recording_id")["split"].to_dict()

        options = {
            f"Rec {int(r.recording_id)} | True: {r.class_label} | Split: {split_lookup.get(int(r.recording_id), 'unknown').upper()} | {int(r.original_sampling_frequency)} Hz": int(r.recording_id)
            for r in meta.itertuples()
        }
        chosen = st.selectbox("Select Recording", list(options.keys()))
        rec_id = options[chosen]

        if st.button("Run Bearing Diagnosis", type="primary"):
            with st.spinner(f"Running {model_choice.upper()} inference on recording {rec_id}..."):
                result = predict_cwru_recording(rec_id, checkpoint_path=ckpt_path, data_dir=RAW_DATA_DIR)

    else:
        st.info(
            "Supported formats: CWRU-style `.mat` (containing `*_DE_time`), 1D `.npy` float array, "
            "or `.csv` with numeric vibration samples. For `.mat` files the acquisition sampling rate is "
            "inferred from MAT variables or CWRU recording naming; for `.npy`/`.csv` you must supply the "
            "true acquisition sampling rate."
        )
        uploaded = st.file_uploader("Upload vibration file", type=["mat", "npy", "csv"])
        orig_fs = st.number_input(
            "Input Signal Sampling Rate (Hz) — used for .npy/.csv or to override .mat inference",
            min_value=1000,
            max_value=100000,
            value=TARGET_SAMPLING_RATE,
            step=1000,
        )
        if uploaded is not None:
            try:
                raw_sig, info = parse_uploaded_signal(uploaded.getvalue(), uploaded.name, channel=SIGNAL_CHANNEL)
                st.caption(
                    f"Detected format `{info['format']}` · sampling rate: "
                    f"{info['sampling_rate'] if info['sampling_rate'] else 'not detected'} "
                    f"(source: {info['sampling_rate_source']})"
                )
            except Exception as exc:
                st.error(f"Input validation failed: {exc}")
                raw_sig, info = None, None
            if raw_sig is not None and st.button("Analyze Uploaded Signal", type="primary"):
                rate = info["sampling_rate"]
                if rate is None:
                    rate = int(orig_fs)
                    st.warning(
                        f"Sampling rate could not be inferred from the file; using user-specified {rate:,} Hz. "
                        "Verify this matches the true acquisition rate before interpreting the result."
                    )
                elif int(orig_fs) != int(rate):
                    st.info(f"Using inferred rate {int(rate):,} Hz (user override {int(orig_fs):,} Hz ignored).")
                try:
                    with st.spinner(f"Preprocessing and running {model_choice.upper()}..."):
                        result = predict_signal(
                            raw_signal=raw_sig,
                            original_sampling_rate=int(rate),
                            checkpoint_path=ckpt_path,
                        )
                    result["upload_info"] = info
                except Exception as exc:
                    st.error(f"Inference failed: {exc}")

    if result is None:
        return

    st.divider()
    pred_cls = result["predicted_class"]
    color = CLASS_COLORS.get(pred_cls, "#1d4ed8")

    top_left, top_right = st.columns([1.2, 1])
    with top_left:
        st.markdown(
            f"""
            <div class="ns-card" style="border-left: 6px solid {color};">
                <h4>Predicted Bearing Condition: <span class="ns-badge" style="background:{color};">{pred_cls}</span></h4>
                <p>{CLASS_DESCRIPTIONS.get(pred_cls, '')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        k1, k2, k3 = st.columns(3)
        k1.metric("Mean Softmax Prediction Score", f"{result['prediction_score'] * 100:.2f}%")
        k2.metric("Window Agreement", f"{result['window_agreement'] * 100:.1f}%", f"{result['num_windows']} windows")
        k3.metric("Top-2 Margin", f"{result['probability_margin'] * 100:.2f}%")

        if "true_class" in result:
            match_txt = "Match" if result["true_class"] == pred_cls else "Mismatch"
            st.caption(f"Ground-truth label: **{result['true_class']}** ({match_txt})")

        st.markdown(
            f"**Score Interpretation:** The model evaluated **{result['num_windows']}** "
            f"{result['window_size']}-sample windows (stride {result['stride']}) at "
            f"{result['target_sampling_rate']:,} Hz using the **{result['normalization_protocol']}** "
            f"normalization protocol stored in the checkpoint, and averaged window softmax "
            f"probabilities via mean-probability pooling. The displayed score is the selected class's "
            f"**mean softmax probability**, not a calibrated confidence or deployment probability. "
            f"**{result['window_agreement'] * 100:.1f}%** of individual windows voted for **{pred_cls}**, "
            f"with a **{result['probability_margin'] * 100:.2f}%** margin over the runner-up class."
        )

    with top_right:
        probs_dict = result["class_probabilities"]
        prob_df = pd.DataFrame({
            "Class": list(probs_dict.keys()),
            "Probability": [probs_dict[k] for k in probs_dict],
        })
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        bar_colors = [CLASS_COLORS.get(c, "#64748b") for c in prob_df["Class"]]
        bars = ax.barh(prob_df["Class"], prob_df["Probability"], color=bar_colors)
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Aggregated Mean Probability")
        ax.set_title(f"{result['model_name'].upper()} Class Probabilities")
        ax.grid(axis="x", alpha=0.25)
        for b in bars:
            w = b.get_width()
            ax.text(w + 0.02, b.get_y() + b.get_height() / 2, f"{w * 100:.1f}%", va="center")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Diagnostic Visualizations")
    v1, v2 = st.columns(2)
    with v1:
        sig = result["resampled_signal"]
        preview = sig[: min(len(sig), 4096)]
        fig, ax = plt.subplots(figsize=(6.0, 3.4))
        ax.plot(np.arange(len(preview)) / result["target_sampling_rate"], preview, linewidth=0.75, color="#0f172a")
        ax.set_title("Normalized 12 kHz DE Input Signal (First 4,096 Samples)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Z-Score Amplitude")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with v2:
        win_probs = result["window_probabilities"]
        fig, ax = plt.subplots(figsize=(6.0, 3.4))
        for i, cls_name in enumerate(CLASS_NAMES):
            ax.plot(win_probs[:, i], label=cls_name, color=CLASS_COLORS[cls_name], linewidth=1.2)
        ax.set_title("Per-Window Probability Trajectory")
        ax.set_xlabel("Window Index")
        ax.set_ylabel("Softmax Probability")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
