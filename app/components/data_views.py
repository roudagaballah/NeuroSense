"""Home, Dataset Explorer, and Signal Analysis views for NeuroSense."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch
import streamlit as st

from config.params import (
    CLASS_NAMES,
    COMPARISONS_DIR,
    METADATA_DIR,
    RAW_DATA_DIR,
    SAMPLING_RATES,
    SIGNAL_CHANNEL,
    SPLITS_DIR,
    TARGET_SAMPLING_RATE,
    WINDOW_OVERLAP,
    WINDOW_SIZE,
    WINDOW_STRIDE,
)
from src.data.data import validate_all_recordings
from src.data_loader import get_channel_signal, get_recording_info
from src.features_extraction import extract_time_features
from src.inference import get_available_checkpoints
from src.preprocessing import clean_signal, resample_to_rate
from app.components.styles import CLASS_COLORS, CLASS_DESCRIPTIONS, render_hero


@st.cache_data(show_spinner=False)
def load_metadata_cached() -> pd.DataFrame:
    csv_path = METADATA_DIR / "cwru_metadata.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    df, _ = validate_all_recordings(data_dir=RAW_DATA_DIR, save_csv=False)
    return df


@st.cache_data(show_spinner=False)
def load_signal_cached(recording_id: int, channel: str) -> np.ndarray:
    return get_channel_signal(recording_id, channel=channel, data_dir=RAW_DATA_DIR)


def render_home_page() -> None:
    render_hero(
        "NeuroSense — Intelligent Bearing Fault Diagnosis",
        "Scientifically validated, leakage-free Deep Learning system for rolling-element bearing health monitoring on the CWRU dataset.",
    )

    meta = load_metadata_cached()
    ckpts = get_available_checkpoints()
    comp_path = COMPARISONS_DIR / "model_comparison_selection_cv.csv"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Original Recordings", f"{len(meta)}", "CWRU .mat files")
    c2.metric("Target Sample Rate", f"{TARGET_SAMPLING_RATE:,} Hz", "DE channel primary")
    c3.metric("Window Config", f"{WINDOW_SIZE} / {int(WINDOW_OVERLAP * 100)}%", f"Stride {WINDOW_STRIDE}")
    c4.metric("Frozen Final Checkpoint", "READY" if ckpts else "MISSING", "Single selected model")

    st.subheader("Bearing Condition Classes (4-Class Diagnostic Scope)")
    cols = st.columns(4)
    counts = meta["class_label"].value_counts().to_dict() if not meta.empty else {}
    for col, cls_name in zip(cols, CLASS_NAMES):
        color = CLASS_COLORS[cls_name]
        n_rec = counts.get(cls_name, 0)
        with col:
            st.markdown(
                f"""
                <div class="ns-card" style="border-top: 4px solid {color};">
                    <h4>{cls_name} ({n_rec} recordings)</h4>
                    <p>{CLASS_DESCRIPTIONS[cls_name]}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("System Capabilities & Scientific Safeguards")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown(
            """
            - **Condition-Grouped Splitting:** All 4 loads of a `(fault type, diameter)` condition stay together in one split/fold, preventing same-diameter sibling leakage; the 0.021" diameter + Normal 100 is a single untouched holdout.
            - **Physically Consistent Resampling:** Normal 48 kHz recordings are anti-aliased and downsampled via polyphase filtering (`resample_poly`) to 12 kHz to match fault recordings.
            - **Leakage-Free Normalization:** Normalization statistics and ANN `StandardScaler` are fitted strictly on training recordings; evaluation windows are non-overlapping.
            """
        )
    with s2:
        st.markdown(
            """
            - **Six Custom PyTorch Models (From Scratch):** ANN, 1D-CNN, Simple RNN, LSTM, GRU, and Hybrid CNN-LSTM evaluated on identical splits.
            - **Recording-Primary Evaluation:** Recording-level Macro-F1 with 95% bootstrap CIs on independent physical recordings is authoritative; window-level scores and fault-only accuracy are diagnostic/supplementary.
            - **Live Diagnostic Inference:** Run trained checkpoints on existing recordings or uploaded `.mat`, `.npy`, and `.csv` vibration files.
            """
        )

    if comp_path.exists():
        st.subheader("Saved Selection-Pool CV Benchmark Snapshot (27 Recordings)")
        comp_df = pd.read_csv(comp_path)
        st.dataframe(comp_df, width="stretch", hide_index=True)


def render_dataset_explorer() -> None:
    render_hero(
        "Dataset Explorer",
        "Inspect all 40 CWRU MATLAB recordings, channel availability, sampling rates, and operating conditions.",
    )
    meta = load_metadata_cached()
    if meta.empty:
        st.error("No metadata available. Check that CWRU .mat files exist in `data/raw/CWRU`.")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Recording Distribution by Class**")
        cls_counts = meta["class_label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        bars = ax.bar(cls_counts.index, cls_counts.values, color=[CLASS_COLORS[c] for c in cls_counts.index])
        ax.set_ylabel("Number of Recordings")
        ax.set_title("CWRU Original Recording Counts (Total = 40)")
        ax.grid(axis="y", alpha=0.25)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{int(b.get_height())}", ha="center")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.markdown("**Channel & Sampling Rate Summary**")
        ch_df = pd.DataFrame({
            "Channel": ["DE (Drive End)", "FE (Fan End)", "BA (Base)", "RPM Metadata"],
            "Available Recordings": [
                int(meta["has_de"].sum()) if "has_de" in meta else 40,
                int(meta["has_fe"].sum()) if "has_fe" in meta else 40,
                int(meta["has_ba"].sum()) if "has_ba" in meta else 36,
                int(meta["rpm"].notna().sum()),
            ],
            "Role in NeuroSense": [
                "Primary model input (100% available)",
                "Optional exploratory reference",
                "Excluded (missing in Normal 97-100)",
                "Operating condition metadata (missing in 98, 99)",
            ],
        })
        st.dataframe(ch_df, width="stretch", hide_index=True)
        st.info(
            f"Original sampling rates: Normal = {SAMPLING_RATES['normal']:,} Hz (resampled to {TARGET_SAMPLING_RATE:,} Hz); "
            f"Faulty = {SAMPLING_RATES['fault']:,} Hz."
        )

    st.markdown("**Complete Recording Metadata Table**")
    selected_classes = st.multiselect("Filter by class", options=list(CLASS_NAMES), default=list(CLASS_NAMES))
    filtered = meta[meta["class_label"].isin(selected_classes)]
    st.dataframe(filtered, width="stretch", hide_index=True)

    splits_path = SPLITS_DIR / "condition_group_holdout.csv"
    if splits_path.exists():
        st.markdown("**Recording-Level Holdout Split Assignment**")
        splits_df = pd.read_csv(splits_path)
        ctab = pd.crosstab(splits_df["class_label"], splits_df["split"]).reindex(index=CLASS_NAMES, columns=["train", "val", "test"], fill_value=0)
        st.dataframe(ctab, width="stretch")


def render_signal_analysis() -> None:
    render_hero(
        "Signal Analysis",
        "Inspect time-domain waveforms, segment zoom, power spectral density, and vibration statistics.",
    )
    meta = load_metadata_cached()
    if meta.empty:
        st.error("Metadata not loaded.")
        return

    options = {
        f"Recording {int(r.recording_id)} — {r.class_label} (Load {int(r.load_hp)} HP, {int(r.original_sampling_frequency)} Hz)": int(r.recording_id)
        for r in meta.itertuples()
    }
    col_sel1, col_sel2, col_sel3 = st.columns([2, 1, 1])
    with col_sel1:
        label = st.selectbox("Select CWRU Recording", list(options.keys()))
        rec_id = options[label]
    rec_row = meta[meta["recording_id"] == rec_id].iloc[0]
    rec_info = get_recording_info(rec_id, data_dir=RAW_DATA_DIR)
    avail_chs = [ch for ch, ok in rec_info["channels"].items() if ok]

    with col_sel2:
        default_idx = avail_chs.index(SIGNAL_CHANNEL) if SIGNAL_CHANNEL in avail_chs else 0
        channel = st.selectbox("Channel", avail_chs, index=default_idx)
    with col_sel3:
        resample_view = st.checkbox(f"Resample to {TARGET_SAMPLING_RATE} Hz", value=True)

    sig_raw = clean_signal(load_signal_cached(rec_id, channel))
    orig_fs = int(rec_row["original_sampling_frequency"])
    if resample_view and orig_fs != TARGET_SAMPLING_RATE:
        sig = resample_to_rate(sig_raw, original_rate=orig_fs, target_rate=TARGET_SAMPLING_RATE)
        fs = TARGET_SAMPLING_RATE
    else:
        sig = sig_raw
        fs = orig_fs

    start_idx, end_idx = st.slider(
        "Inspect Sample Segment",
        min_value=0,
        max_value=int(len(sig)),
        value=(0, min(int(len(sig)), 4096)),
        step=256,
    )
    segment = sig[start_idx:max(start_idx + 1, end_idx)]
    stats = extract_time_features(segment)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Samples (view)", f"{len(segment):,}", f"{fs:,} Hz")
    m2.metric("RMS", f"{stats['rms']:.4f}")
    m3.metric("Peak", f"{stats['peak']:.4f}")
    m4.metric("Kurtosis", f"{stats['kurtosis']:.3f}")
    m5.metric("Crest Factor", f"{stats['crest_factor']:.3f}")

    p1, p2 = st.columns(2)
    with p1:
        t_axis = np.arange(start_idx, start_idx + len(segment)) / fs
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.plot(t_axis, segment, linewidth=0.75, color="#7257D6")
        ax.set_title(f"Time-Domain Waveform (Rec {rec_id}, {channel})")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Acceleration")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with p2:
        freqs, psd = welch(segment, fs=fs, nperseg=min(1024, len(segment)))
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.semilogy(freqs, psd + 1e-12, linewidth=0.9, color="#2563EB")
        ax.set_title(f"Welch Power Spectral Density ({fs:,} Hz)")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
