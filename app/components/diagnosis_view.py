"""Interactive Signal Upload & Diagnosis view backed by the real inference pipeline."""

from io import BytesIO

import pandas as pd
import streamlit as st

from config.params import CHANNELS, CLASS_NAMES, SIGNAL_CHANNEL
from src.inference import parse_uploaded_signal, predict_cwru_recording, predict_signal

from app.components.charts import (
    plot_class_probabilities,
    plot_waveform,
    plot_window_predictions,
    render_signal_preview,
)
from app.components.signal_state import (
    get_active_signal,
    get_diagnosis_result,
    load_checkpoint_info_cached,
    load_metadata_cached,
    select_cwru_recording,
    select_uploaded_signal,
    set_diagnosis_result,
)
from app.components.styles import (
    GOLD,
    NAVY,
    TEAL,
    class_badge,
    render_hero,
    render_section,
    render_status,
)


def _render_upload_tab(ckpt_meta: dict) -> None:
    st.markdown(
        "Upload a CWRU-style `.mat` recording, a 1D `.npy` vibration array, or a `.csv` "
        "with a numeric vibration column. Files are validated before preview or inference."
    )
    uploaded = st.file_uploader(
        "Choose vibration signal file",
        type=["mat", "npy", "csv"],
        key="ns_uploader",
    )
    if uploaded is None:
        st.info("No file uploaded. Select a supported file to validate and preview it.")
        return

    try:
        file_bytes = uploaded.getvalue()
        probe_sig, probe_info = parse_uploaded_signal(
            file_bytes=file_bytes,
            filename=uploaded.name,
            channel=SIGNAL_CHANNEL,
            sampling_rate=None,
        )
    except Exception as exc:
        st.error(f"File validation failed: {exc}")
        return

    c1, c2 = st.columns(2)
    with c1:
        if probe_info["format"] == ".mat":
            mat_keys = probe_info.get("mat_keys", [])
            available_channels = [ch for ch in CHANNELS if any(k.endswith(f"_{ch}_time") for k in mat_keys)]
            channel = st.selectbox(
                "MAT channel",
                options=available_channels or [SIGNAL_CHANNEL],
                index=available_channels.index(SIGNAL_CHANNEL) if SIGNAL_CHANNEL in available_channels else 0,
                key="ns_upload_channel",
            )
        elif probe_info["format"] == ".csv":
            cols = probe_info.get("columns", [])
            channel = st.selectbox("CSV numeric column", options=cols, key="ns_csv_column")
        else:
            channel = SIGNAL_CHANNEL
            st.caption("NPY arrays must be 1D numeric vibration samples.")
    with c2:
        inferred = probe_info.get("sampling_rate")
        default_rate = int(inferred) if inferred else 12000
        sampling_rate = st.number_input(
            "Acquisition Sampling Rate (Hz)",
            min_value=1000,
            max_value=100000,
            value=default_rate,
            step=1000,
            key="ns_upload_fs",
            help="Used for .npy/.csv or to override the rate inferred from a .mat file.",
        )

    st.caption(
        f"Validation passed · format `{probe_info['format']}` · {probe_sig.size:,} samples · "
        f"rate source: {probe_info['sampling_rate_source']}"
    )

    if st.button("Load & Preview Uploaded Signal", type="primary", key="ns_load_upload"):
        try:
            state = select_uploaded_signal(
                file_bytes=file_bytes,
                filename=uploaded.name,
                channel=channel,
                sampling_rate=int(sampling_rate),
            )
            st.success(f"Loaded `{state['label']}` ({state['sampling_rate']:,} Hz, {state['channel']} channel).")
        except Exception as exc:
            st.error(f"Could not load signal: {exc}")


def _render_cwru_tab(ckpt_meta: dict) -> None:
    meta = load_metadata_cached()
    if meta.empty:
        st.error("No CWRU metadata available. Check `data/raw/CWRU`.")
        return

    st.markdown("Select any of the 40 real CWRU recordings to inspect its metadata, waveform, and run diagnosis.")
    c1, c2 = st.columns(2)
    with c1:
        id_query = st.number_input(
            "Search by Recording ID (0 = all)",
            min_value=0,
            max_value=999,
            value=0,
            step=1,
            key="ns_rec_search",
        )
    with c2:
        class_filter = st.selectbox(
            "Filter by Bearing Class",
            options=["All"] + list(CLASS_NAMES),
            key="ns_rec_class",
        )

    filtered = meta.copy()
    if id_query > 0:
        filtered = filtered[filtered["recording_id"] == int(id_query)]
    if class_filter != "All":
        filtered = filtered[filtered["class_label"] == class_filter]
    if filtered.empty:
        st.warning("No recordings match the current search/filter.")
        return

    options = {
        f"Rec {int(r.recording_id)} | {r.class_label} | {int(r.original_sampling_frequency):,} Hz | Load {int(r.load_hp)} HP": int(r.recording_id)
        for r in filtered.itertuples()
    }
    chosen = st.selectbox("Select CWRU Recording", list(options.keys()), key="ns_rec_select")
    rid = options[chosen]
    row = meta[meta["recording_id"] == rid].iloc[0]
    available_channels = [ch.strip() for ch in str(row["available_channels"]).split(",") if ch.strip()]
    channel = st.selectbox(
        "Channel",
        options=available_channels or [SIGNAL_CHANNEL],
        index=available_channels.index(SIGNAL_CHANNEL) if SIGNAL_CHANNEL in available_channels else 0,
        key="ns_cwru_channel",
    )
    if channel != ckpt_meta["signal_channel"]:
        st.warning(
            f"The frozen checkpoint was trained on the `{ckpt_meta['signal_channel']}` channel. "
            f"Running inference on `{channel}` is exploratory and may be out-of-distribution."
        )

    with st.expander("Selected Recording Metadata", expanded=False):
        display_cols = [
            "recording_id", "file_name", "class_label", "fault_type", "fault_diameter",
            "load_hp", "rpm", "original_sampling_frequency", "signal_length",
            "duration_seconds", "available_channels", "selected_channel",
        ]
        present = [c for c in display_cols if c in row.index]
        st.dataframe(pd.DataFrame([row[present].to_dict()]), width="stretch", hide_index=True)

    if st.button("Load & Preview Recording", type="primary", key="ns_load_cwru"):
        try:
            state = select_cwru_recording(rid, channel=channel)
            st.success(f"Loaded Recording {rid} ({state['true_class']}, {state['sampling_rate']:,} Hz).")
        except Exception as exc:
            st.error(f"Could not load recording {rid}: {exc}")


def _render_result(result: dict, ckpt_path) -> None:
    st.divider()
    render_section("Diagnosis Result", "Computed live from the loaded checkpoint and selected signal.")
    render_status("DIAGNOSIS COMPLETE", "ready")

    pred_cls = result["predicted_class"]
    st.markdown(
        f"#### Predicted Bearing Condition: {class_badge(pred_cls)}",
        unsafe_allow_html=True,
    )
    if "true_class" in result:
        matches = result["true_class"] == pred_cls
        render_status(
            f"Ground truth: {result['true_class']} — {'MATCH' if matches else 'MISMATCH'}",
            "ready" if matches else "warn",
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model", result["model_name"].upper())
    k2.metric("Processed Windows", f"{result['num_windows']:,}")
    k3.metric("Mean Softmax Score", f"{result['prediction_score'] * 100:.2f}%")
    k4.metric("Window Agreement", f"{result['window_agreement'] * 100:.1f}%", f"top-2 margin {result['probability_margin'] * 100:.2f}%")

    st.caption(
        f"The reported score is the selected class's **mean softmax probability** across "
        f"{result['num_windows']} non-overlapping {result['window_size']}-sample windows "
        f"(stride {result['stride']}) at {result['target_sampling_rate']:,} Hz using the "
        f"checkpoint's `{result['normalization_protocol']}` normalization protocol. "
        "It is an uncalibrated model score, not a calibrated confidence or evaluation accuracy."
    )

    p1, p2 = st.columns(2)
    with p1:
        render_section("Class Probability Distribution")
        plot_class_probabilities(result["class_probabilities"], pred_cls)
    with p2:
        render_section("Per-Window Predictions")
        plot_window_predictions(result["window_probabilities"], tuple(result["class_probabilities"].keys()), pred_cls)

    render_section(
        "Preprocessed Input Signal",
        "The actual normalized 12 kHz signal produced by the inference pipeline before windowing.",
    )
    plot_waveform(
        result["resampled_signal"],
        result["target_sampling_rate"],
        title=f"Checkpoint-Preprocessed Signal (protocol: {result['normalization_protocol']})",
        source=f"Model: {result['model_name'].upper()} · {ckpt_path.name}",
        color=TEAL,
        ylabel="Normalized Amplitude",
    )

    with st.expander("Pipeline Trace", expanded=False):
        st.dataframe(
            pd.DataFrame([
                {"Step": "Input Validation", "Value": f"{result['original_sampling_rate']:,} Hz input signal"},
                {"Step": "Cleaning & Resampling", "Value": f"→ {result['target_sampling_rate']:,} Hz (polyphase)"},
                {"Step": "Normalization", "Value": result["normalization_protocol"]},
                {"Step": "Windowing", "Value": f"{result['window_size']} samples, stride {result['stride']} → {result['num_windows']} windows"},
                {"Step": "Model Inference", "Value": f"{result['model_name'].upper()} checkpoint ({ckpt_path.name})"},
                {"Step": "Aggregation", "Value": f"mean probability pooling → {pred_cls}"},
            ]),
            width="stretch",
            hide_index=True,
        )


def render_diagnosis_page() -> None:
    """Render the interactive Signal Upload & Diagnosis workflow."""
    render_hero(
        "Signal Upload & Diagnosis",
        "Upload a vibration file or select a real CWRU recording, preview the actual signal, "
        "and run the frozen GRU checkpoint through the project's complete inference pipeline.",
        eyebrow="INTERACTIVE DIAGNOSIS · REAL INFERENCE",
    )

    ckpt = load_checkpoint_info_cached()
    if not ckpt["available"]:
        render_status("CHECKPOINT MISSING", "error")
        st.error(ckpt["error"])
        return

    meta = ckpt["meta"]
    render_status("FROZEN CHECKPOINT READY", "ready")
    st.caption(
        f"Active model: **{meta['model_name'].upper()}** · protocol `{meta['protocol']}` · "
        f"window `{meta['window_size']}` / stride `{meta['evaluation_stride']}` · "
        f"target rate `{meta['target_sampling_rate']:,}` Hz · channel `{meta['signal_channel']}`"
    )

    tab_upload, tab_cwru = st.tabs(["Upload New Signal", "Existing CWRU Recording"])
    with tab_upload:
        _render_upload_tab(meta)
    with tab_cwru:
        _render_cwru_tab(meta)

    st.divider()
    render_section("Active Signal Preview", "The waveform below comes from the currently selected or uploaded input.")
    state = get_active_signal()
    if state is None:
        render_status("NO SIGNAL SELECTED", "info")
        st.info("Upload a supported signal file or select an existing CWRU recording above to begin.")
        return

    render_status("SIGNAL READY", "ready")
    render_signal_preview(state, meta)

    st.markdown("")
    if st.button("Run Diagnosis", type="primary", key="ns_run_diagnosis"):
        with st.spinner(f"Running {meta['model_name'].upper()} preprocessing, windowing, and inference..."):
            try:
                if state["source"] == "cwru":
                    result = predict_cwru_recording(
                        int(state["recording_id"]),
                        checkpoint_path=ckpt["path"],
                        channel=state["channel"],
                    )
                else:
                    result = predict_signal(
                        raw_signal=state["signal"],
                        original_sampling_rate=int(state["sampling_rate"]),
                        checkpoint_path=ckpt["path"],
                    )
                set_diagnosis_result(result)
            except Exception as exc:
                st.error(f"Diagnosis failed: {exc}")

    result = get_diagnosis_result()
    if result is not None:
        _render_result(result, ckpt["path"])
