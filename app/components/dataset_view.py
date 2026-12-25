"""Dataset Explorer view connected to validated CWRU metadata and real recordings."""

import pandas as pd
import streamlit as st

from config.params import CLASS_NAMES, SIGNAL_CHANNEL

from app.components.charts import plot_spectrum, plot_waveform, plot_class_counts
from app.components.signal_state import (
    load_metadata_cached,
    request_page,
    select_cwru_recording,
)
from app.components.styles import (
    CLASS_COLORS,
    class_badge,
    render_hero,
    render_section,
    render_status,
)


def render_dataset_explorer_page() -> None:
    """Explore actual CWRU recordings and preview their vibration signals."""
    render_hero(
        "Dataset Explorer",
        "Browse all 40 validated Case Western Reserve University bearing recordings, "
        "filter by recording ID or fault class, and inspect the real vibration signal.",
        eyebrow="CWRU DATASET · METADATA & SIGNAL INSPECTION",
    )

    meta = load_metadata_cached()
    if meta.empty:
        render_status("METADATA UNAVAILABLE", "error")
        st.error("No CWRU metadata available. Check `data/raw/CWRU`.")
        return

    render_status("VALIDATED CWRU METADATA", "ready")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Recordings", f"{len(meta)}", "CWRU .mat files")
    c2.metric("Bearing Classes", f"{meta['class_label'].nunique()}", "4-class diagnostic scope")
    c3.metric("Target Rate", "12,000 Hz", "DE channel primary")
    c4.metric("Fault Diameters", "0.007 / 0.014 / 0.021 in", "condition-grouped splits")

    st.divider()
    render_section("Recording Distribution by Bearing Condition", "Counts derived from the validated CWRU metadata table.")
    plot_class_counts(meta, CLASS_NAMES)

    render_section("Search & Filter Recordings")
    f1, f2 = st.columns(2)
    with f1:
        id_query = st.number_input(
            "Search by Recording ID (0 = all)",
            min_value=0,
            max_value=999,
            value=0,
            step=1,
            key="ns_dataset_id",
        )
    with f2:
        class_filter = st.selectbox(
            "Filter by Fault Class",
            options=["All"] + list(CLASS_NAMES),
            key="ns_dataset_class",
        )

    filtered = meta.copy()
    if id_query > 0:
        filtered = filtered[filtered["recording_id"] == int(id_query)]
    if class_filter != "All":
        filtered = filtered[filtered["class_label"] == class_filter]
    if filtered.empty:
        st.warning("No recordings match this search/filter.")
        return

    options = {
        f"Rec {int(r.recording_id)} | {r.class_label} | {int(r.original_sampling_frequency):,} Hz | Load {int(r.load_hp)} HP": int(r.recording_id)
        for r in filtered.itertuples()
    }
    selected = st.selectbox("Select Recording", list(options.keys()), key="ns_dataset_rec")
    rid = options[selected]
    row = meta[meta["recording_id"] == rid].iloc[0]

    st.divider()
    render_section("Selected Recording Metadata")
    display_cols = [
        "recording_id", "file_name", "class_label", "fault_type", "fault_diameter",
        "load_hp", "rpm", "original_sampling_frequency", "signal_length",
        "duration_seconds", "available_channels", "selected_channel",
        "nan_count", "inf_count", "signal_rms",
    ]
    present = [c for c in display_cols if c in row.index]
    meta_table = pd.DataFrame([row[present].to_dict()])
    st.dataframe(meta_table, width="stretch", hide_index=True)

    color = CLASS_COLORS.get(str(row["class_label"]))
    if st.button("Preview Actual Signal", type="primary", key="ns_dataset_preview"):
        try:
            state = select_cwru_recording(rid, channel=SIGNAL_CHANNEL)
            w1, w2 = st.columns(2)
            with w1:
                plot_waveform(
                    state["signal"],
                    state["sampling_rate"],
                    title=f"Recording {rid} — Raw DE Waveform",
                    source=f"CWRU Recording {rid} · {state['true_class']}",
                    color=color or "#7257D6",
                )
            with w2:
                plot_spectrum(
                    state["signal"],
                    state["sampling_rate"],
                    title=f"Recording {rid} — Welch Spectrum",
                    source=f"CWRU Recording {rid} · {state['true_class']}",
                )
            st.success(f"Loaded actual signal for Recording {rid} into the shared session.")
            st.markdown(f"Bearing condition: {class_badge(state['true_class'])}", unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Could not load Recording {rid}: {exc}")

    if st.button("Send to Signal Upload & Diagnosis", key="ns_dataset_send"):
        try:
            select_cwru_recording(rid, channel=SIGNAL_CHANNEL)
            request_page("Signal Upload & Diagnosis")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not load Recording {rid}: {exc}")

    with st.expander("Complete Recording Metadata Table (40 Recordings)", expanded=False):
        st.dataframe(meta, width="stretch", hide_index=True)
