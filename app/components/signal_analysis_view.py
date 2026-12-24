"""Signal Analysis view operating on the actual selected or uploaded signal."""

import pandas as pd
import streamlit as st

from config.params import CLASS_NAMES, SIGNAL_CHANNEL

from app.components.charts import (
    plot_spectrum,
    plot_waveform,
    plot_window_segmentation,
)
from app.components.signal_state import (
    NAV_KEY,
    get_active_signal,
    load_checkpoint_info_cached,
    load_metadata_cached,
    preprocess_preview,
    select_cwru_recording,
    signal_stats,
)
from app.components.styles import (
    CLASS_COLORS,
    CLASS_LABELS,
    NAVY,
    TEAL,
    class_badge,
    render_hero,
    render_section,
    render_status,
)


def render_signal_analysis_page() -> None:
    """Render 5 signal analyses for the active real input."""
    render_hero(
        "Signal Analysis",
        "Inspect the raw and checkpoint-preprocessed waveform, frequency spectrum, "
        "window segmentation, and statistics of the actual selected or uploaded signal.",
        eyebrow="SIGNAL INSPECTION · BACKEND PREPROCESSING",
    )

    ckpt = load_checkpoint_info_cached()
    if not ckpt["available"]:
        render_status("CHECKPOINT MISSING", "error")
        st.error(ckpt["error"])
        return
    ckpt_meta = ckpt["meta"]

    source_mode = st.radio(
        "Signal Source",
        options=["Active Signal (Upload / Selected)", "Browse CWRU Recordings"],
        horizontal=True,
        key="ns_analysis_source",
    )
    state = get_active_signal()

    if source_mode == "Browse CWRU Recordings":
        meta = load_metadata_cached()
        c1, c2 = st.columns(2)
        with c1:
            cls_filter = st.selectbox("Filter by Class", ["All"] + list(CLASS_NAMES), key="ns_analysis_class")
        filtered = meta if cls_filter == "All" else meta[meta["class_label"] == cls_filter]
        options = {
            f"Rec {int(r.recording_id)} | {r.class_label} | {int(r.original_sampling_frequency):,} Hz": int(r.recording_id)
            for r in filtered.itertuples()
        }
        with c2:
            chosen = st.selectbox("CWRU Recording", list(options.keys()), key="ns_analysis_rec")
        if st.button("Load Recording for Analysis", type="primary", key="ns_analysis_load"):
            try:
                state = select_cwru_recording(options[chosen], channel=SIGNAL_CHANNEL)
                st.success(f"Loaded Recording {state['recording_id']} for analysis.")
            except Exception as exc:
                st.error(f"Could not load recording: {exc}")

    if state is None:
        render_status("NO SIGNAL SELECTED", "info")
        st.info(
            "No signal is currently loaded. Go to **Signal Upload & Diagnosis** to upload a "
            "vibration file or select a CWRU recording, or use **Browse CWRU Recordings** above."
        )
        if st.button("Go to Signal Upload & Diagnosis", key="ns_analysis_nav"):
            st.session_state[NAV_KEY] = "Signal Upload & Diagnosis"
            st.rerun()
        return

    source_txt = (
        f"CWRU Recording {state['recording_id']} · {state['true_class']}"
        if state["source"] == "cwru"
        else f"Uploaded file: {state['label']}"
    )
    color = CLASS_COLORS.get(state.get("true_class", ""), TEAL)
    render_status("ANALYZING REAL SIGNAL", "ready")
    if state["source"] == "cwru":
        st.markdown(f"**Source:** {source_txt} &nbsp; {class_badge(state['true_class'])}", unsafe_allow_html=True)
    else:
        st.markdown(f"**Source:** {source_txt}")
    st.caption(f"Channel: `{state['channel']}` · Original rate: {state['sampling_rate']:,} Hz · Rate source: {state['rate_source']}")

    try:
        preview = preprocess_preview(state["signal"], state["sampling_rate"], ckpt_meta)
    except Exception as exc:
        render_status("PREPROCESSING FAILED", "error")
        st.error(f"Backend preprocessing failed: {exc}")
        return

    proc_stats = signal_stats(preview["normalized_signal"], preview["target_rate"])
    num_windows = int(preview["windows"].shape[0])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original Rate", f"{state['sampling_rate']:,} Hz")
    m2.metric("Target Rate", f"{preview['target_rate']:,} Hz")
    m3.metric("Samples (raw → resampled)", f"{state['stats']['num_samples']:,} → {proc_stats['num_samples']:,}")
    m4.metric("Inference Windows", f"{num_windows:,}", f"size {preview['window_size']} / stride {preview['stride']}")

    st.divider()
    render_section(
        "1. Raw Signal — Time Domain",
        "Original vibration measurements from the selected input before any preprocessing.",
    )
    plot_waveform(
        state["signal"],
        state["sampling_rate"],
        title=f"Raw Vibration Waveform ({state['label']})",
        source=source_txt,
        color=color,
    )

    st.divider()
    render_section(
        "2. Preprocessed Signal — Time Domain",
        "Signal after the project's backend cleaning, polyphase resampling, and checkpoint normalization.",
    )
    st.caption(
        f"Checkpoint protocol: `{preview['protocol']}` · target rate {preview['target_rate']:,} Hz. "
        + (
            "Per-window z-score normalization is applied to each window after segmentation; "
            "the signal-level pass-through is shown here."
            if preview["protocol"] == "per_window_zscore"
            else "Signal-level normalization from saved checkpoint statistics is applied."
        )
    )
    plot_waveform(
        preview["normalized_signal"],
        preview["target_rate"],
        title="Preprocessed Signal at Target Rate",
        source=f"{source_txt} · protocol {preview['protocol']}",
        color=TEAL,
        ylabel="Normalized Amplitude",
    )

    st.divider()
    render_section(
        "3. Frequency Spectrum",
        "Welch power spectral density showing dominant vibration frequencies before and after resampling.",
    )
    f1, f2 = st.columns(2)
    with f1:
        plot_spectrum(
            state["signal"],
            state["sampling_rate"],
            title="Raw Signal Spectrum",
            source=source_txt,
            color=NAVY,
        )
    with f2:
        plot_spectrum(
            preview["normalized_signal"],
            preview["target_rate"],
            title="Preprocessed Signal Spectrum",
            source=f"{source_txt} · target {preview['target_rate']:,} Hz",
            color=TEAL,
        )

    st.divider()
    render_section(
        "4. Window Segmentation Visualization",
        "How the preprocessed signal is divided into fixed-length segments before GRU inference.",
    )
    plot_window_segmentation(
        preview["normalized_signal"],
        preview["target_rate"],
        preview["window_size"],
        preview["stride"],
        title="Inference Window Segmentation",
        source=source_txt,
    )

    st.divider()
    render_section("5. Signal Statistics", "Computed from the actual raw signal and its checkpoint-preprocessed version.")
    stat_rows = [
        {"Statistic": "Number of samples", "Raw Signal": f"{state['stats']['num_samples']:,}", "Preprocessed Signal": f"{proc_stats['num_samples']:,}"},
        {"Statistic": "Sampling rate (Hz)", "Raw Signal": f"{state['sampling_rate']:,}", "Preprocessed Signal": f"{preview['target_rate']:,}"},
        {"Statistic": "Duration (s)", "Raw Signal": f"{state['stats']['duration_seconds']:.4f}", "Preprocessed Signal": f"{proc_stats['duration_seconds']:.4f}"},
        {"Statistic": "Mean", "Raw Signal": f"{state['stats']['mean']:.5f}", "Preprocessed Signal": f"{proc_stats['mean']:.5f}"},
        {"Statistic": "Standard deviation", "Raw Signal": f"{state['stats']['std']:.5f}", "Preprocessed Signal": f"{proc_stats['std']:.5f}"},
        {"Statistic": "RMS", "Raw Signal": f"{state['stats']['rms']:.5f}", "Preprocessed Signal": f"{proc_stats['rms']:.5f}"},
        {"Statistic": "Peak", "Raw Signal": f"{state['stats']['peak']:.5f}", "Preprocessed Signal": f"{proc_stats['peak']:.5f}"},
        {"Statistic": "Kurtosis", "Raw Signal": f"{state['stats']['kurtosis']:.4f}", "Preprocessed Signal": f"{proc_stats['kurtosis']:.4f}"},
        {"Statistic": "Crest factor", "Raw Signal": f"{state['stats']['crest_factor']:.4f}", "Preprocessed Signal": f"{proc_stats['crest_factor']:.4f}"},
    ]
    st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)
