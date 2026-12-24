"""Shared signal selection state and backend-backed signal helpers for NeuroSense."""

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from config.params import METADATA_DIR, RAW_DATA_DIR, SIGNAL_CHANNEL
from src.data.data import validate_all_recordings
from src.data_loader import get_channel_signal
from src.features_extraction import extract_time_features
from src.inference import (
    get_available_checkpoints,
    parse_uploaded_signal,
    validate_checkpoint_metadata,
)
from src.normalization import is_per_window_protocol, normalize_signal, normalize_windows
from src.preprocessing import clean_signal, resample_to_rate
from src.training import load_checkpoint
from src.windowing import generate_signal_windows

STATE_KEY = "ns_active_signal"
RESULT_KEY = "ns_diagnosis_result"
NAV_KEY = "ns_navigation"
NAV_REQUEST_KEY = "ns_nav_request"


def request_page(page: str) -> None:
    """Request a navigation change processed before the sidebar radio is created."""
    st.session_state[NAV_REQUEST_KEY] = page


@st.cache_data(show_spinner=False)
def load_metadata_cached() -> pd.DataFrame:
    """Load validated CWRU recording metadata from processed artifacts."""
    csv_path = METADATA_DIR / "cwru_metadata.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    df, _ = validate_all_recordings(data_dir=RAW_DATA_DIR, save_csv=False)
    return df


@st.cache_data(show_spinner=False)
def load_checkpoint_info_cached() -> dict[str, Any]:
    """Return the active final checkpoint path and validated preprocessing metadata."""
    ckpts = get_available_checkpoints()
    if not ckpts:
        return {"available": False, "path": None, "meta": None, "error": (
            "No final checkpoint found in models/final/. "
            "Run `python -m scripts.run_corrected_pipeline --stage all` first."
        )}
    ckpt_path = ckpts["final_selected"]
    ckpt, _ = load_checkpoint(ckpt_path)
    meta = validate_checkpoint_metadata(ckpt)
    return {
        "available": True,
        "path": ckpt_path,
        "meta": meta,
        "best_info_path": ckpt_path.parent / "best_model_info.json",
        "error": None,
    }


def get_active_signal() -> dict[str, Any] | None:
    """Return the currently selected or uploaded signal, if any."""
    return st.session_state.get(STATE_KEY)


def set_active_signal(state: dict[str, Any]) -> None:
    """Store the active signal and clear any stale diagnosis result."""
    st.session_state[STATE_KEY] = state
    st.session_state[RESULT_KEY] = None


def get_diagnosis_result() -> dict[str, Any] | None:
    """Return the most recent diagnosis result for the active signal."""
    return st.session_state.get(RESULT_KEY)


def set_diagnosis_result(result: dict[str, Any]) -> None:
    st.session_state[RESULT_KEY] = result


def signal_stats(signal: np.ndarray, sampling_rate: int) -> dict[str, float]:
    """Compute descriptive statistics for a 1D vibration signal using backend features."""
    sig = clean_signal(signal)
    feats = extract_time_features(sig)
    return {
        "num_samples": int(sig.size),
        "sampling_rate": int(sampling_rate),
        "duration_seconds": float(sig.size / int(sampling_rate)),
        "mean": float(feats["mean"]),
        "std": float(feats["std"]),
        "rms": float(feats["rms"]),
        "peak": float(feats["peak"]),
        "kurtosis": float(feats["kurtosis"]),
        "crest_factor": float(feats["crest_factor"]),
    }


def select_cwru_recording(recording_id: int, channel: str = SIGNAL_CHANNEL) -> dict[str, Any]:
    """Load a real CWRU recording into shared session state."""
    meta_df = load_metadata_cached()
    row = meta_df[meta_df["recording_id"] == int(recording_id)]
    if row.empty:
        raise KeyError(f"Unknown CWRU recording ID: {recording_id}")
    rec_row = row.iloc[0]
    signal = clean_signal(get_channel_signal(int(recording_id), channel=channel, data_dir=RAW_DATA_DIR))
    fs = int(rec_row["original_sampling_frequency"])
    stats = signal_stats(signal, fs)
    state = {
        "source": "cwru",
        "label": f"Recording {int(recording_id)} — {rec_row['class_label']}",
        "recording_id": int(recording_id),
        "true_class": str(rec_row["class_label"]),
        "signal": signal,
        "channel": channel,
        "sampling_rate": fs,
        "rate_source": "CWRU acquisition metadata",
        "metadata": rec_row.to_dict(),
        "stats": stats,
    }
    set_active_signal(state)
    return state


def select_uploaded_signal(
    file_bytes: bytes,
    filename: str,
    channel: str = SIGNAL_CHANNEL,
    sampling_rate: int | None = None,
) -> dict[str, Any]:
    """Parse, validate, and activate a user-uploaded signal via the backend parser."""
    signal, info = parse_uploaded_signal(
        file_bytes=file_bytes,
        filename=filename,
        channel=channel,
        sampling_rate=sampling_rate,
    )
    if info.get("requires_sampling_rate") or not info.get("sampling_rate"):
        raise ValueError(
            "Sampling rate could not be determined from this file. "
            "Enter the true acquisition sampling rate in Hz before proceeding."
        )
    sig = clean_signal(np.asarray(signal, dtype=np.float64))
    fs = int(info["sampling_rate"])
    stats = signal_stats(sig, fs)
    state = {
        "source": "upload",
        "label": filename,
        "signal": sig,
        "channel": info.get("channel", channel),
        "sampling_rate": fs,
        "rate_source": info.get("sampling_rate_source", "unknown"),
        "metadata": info,
        "stats": stats,
    }
    set_active_signal(state)
    return state


def preprocess_preview(
    signal: np.ndarray,
    original_sampling_rate: int,
    ckpt_meta: dict[str, Any],
) -> dict[str, Any]:
    """Reproduce checkpoint-driven preprocessing for visualization using backend functions."""
    protocol = ckpt_meta["protocol"]
    target_rate = int(ckpt_meta["target_sampling_rate"])
    win_size = int(ckpt_meta["window_size"])
    stride = int(ckpt_meta["evaluation_stride"])

    cleaned = clean_signal(signal)
    resampled = resample_to_rate(cleaned, original_rate=int(original_sampling_rate), target_rate=target_rate)
    if ckpt_meta["apply_filtering"]:
        from src.preprocessing import apply_consistent_bandlimit
        cutoff = float(ckpt_meta["anti_alias_cutoff_hz"])
        resampled = apply_consistent_bandlimit(resampled, target_rate=target_rate, cutoff_fraction=cutoff / target_rate)
    norm_signal = normalize_signal(
        resampled,
        protocol=protocol,
        mean=ckpt_meta["normalization_mean"],
        std=ckpt_meta["normalization_std"],
    )
    windows = generate_signal_windows(norm_signal, window_size=win_size, stride=stride)
    normalized_windows = normalize_windows(windows) if is_per_window_protocol(protocol) else windows
    return {
        "cleaned": cleaned,
        "resampled": resampled,
        "normalized_signal": norm_signal,
        "windows": normalized_windows,
        "window_size": win_size,
        "stride": stride,
        "target_rate": target_rate,
        "protocol": protocol,
    }
