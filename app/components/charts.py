"""Theme-consistent scientific charts for NeuroSense views."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from app.components.styles import (
    CLASS_COLORS,
    CLASS_LABELS,
    CREAM,
    GOLD,
    NAVY,
    TEAL,
    configure_chart_axes,
    new_chart_figure,
    render_figure,
)
import streamlit as st


def plot_waveform(
    signal: np.ndarray,
    sampling_rate: int,
    title: str,
    source: str,
    color: str = TEAL,
    max_samples: int = 8192,
    ylabel: str = "Acceleration (g)",
) -> None:
    """Plot an actual time-domain waveform from the selected signal."""
    sig = np.asarray(signal, dtype=np.float64)
    preview = sig[: min(sig.size, max_samples)]
    t_axis = np.arange(preview.size) / float(sampling_rate)
    fig, ax = new_chart_figure()
    ax.plot(t_axis, preview, linewidth=0.8, color=color)
    configure_chart_axes(
        ax,
        title=title,
        xlabel="Time (s)",
        ylabel=ylabel,
        source=source,
        fs=sampling_rate,
    )
    render_figure(fig)


def plot_spectrum(
    signal: np.ndarray,
    sampling_rate: int,
    title: str,
    source: str,
    color: str = NAVY,
    max_samples: int = 32768,
) -> None:
    """Plot the Welch power spectral density of the selected signal."""
    sig = np.asarray(signal, dtype=np.float64)[: min(np.asarray(signal).size, max_samples)]
    nperseg = min(1024, sig.size)
    freqs, psd = welch(sig, fs=float(sampling_rate), nperseg=nperseg)
    fig, ax = new_chart_figure()
    ax.semilogy(freqs, psd + 1e-14, linewidth=0.9, color=color)
    configure_chart_axes(
        ax,
        title=title,
        xlabel="Frequency (Hz)",
        ylabel="Power Spectral Density",
        source=source,
        fs=sampling_rate,
    )
    render_figure(fig)


def plot_window_segmentation(
    signal: np.ndarray,
    sampling_rate: int,
    window_size: int,
    stride: int,
    title: str,
    source: str,
    num_windows: int = 3,
) -> None:
    """Show how the signal is split into fixed-length inference windows."""
    sig = np.asarray(signal, dtype=np.float64)
    shown = min(num_windows, max(1, (sig.size - window_size) // stride + 1))
    span_samples = min(sig.size, window_size + (shown - 1) * stride)
    preview = sig[:span_samples]
    t_axis = np.arange(preview.size) / float(sampling_rate)
    fig, ax = new_chart_figure()
    ax.plot(t_axis, preview, linewidth=0.75, color=NAVY, alpha=0.85)
    for idx in range(shown):
        start = idx * stride
        end = start + window_size
        shade = GOLD if idx % 2 == 0 else TEAL
        ax.axvspan(start / sampling_rate, end / sampling_rate, color=shade, alpha=0.18)
        ax.axvline(start / sampling_rate, color=shade, linestyle="--", linewidth=0.9)
        ax.text(
            (start + window_size / 2) / sampling_rate,
            ax.get_ylim()[1] * 0.9,
            f"W{idx + 1}",
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
            color=NAVY,
        )
    configure_chart_axes(
        ax,
        title=f"{title} ({window_size} samples · stride {stride})",
        xlabel="Time (s)",
        ylabel="Z-Score Amplitude",
        source=source,
        fs=sampling_rate,
    )
    render_figure(fig)


def plot_class_counts(meta: pd.DataFrame, class_names: tuple[str, ...]) -> None:
    """Bar chart of actual CWRU recording counts per class."""
    counts = meta["class_label"].value_counts().reindex(class_names, fill_value=0)
    labels = [CLASS_LABELS.get(c, c) for c in counts.index]
    fig, ax = new_chart_figure((6.6, 3.2))
    bars = ax.bar(labels, counts.values, color=[CLASS_COLORS[c] for c in counts.index], edgecolor=NAVY, linewidth=0.6)
    ax.set_title("CWRU Recordings per Bearing Condition", color=NAVY, fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel("Number of Recordings", color=NAVY, fontsize=9)
    ax.tick_params(colors=NAVY, labelsize=9)
    ax.set_facecolor("#FFFFFF")
    for spine in ax.spines.values():
        spine.set_color(GOLD)
    ax.grid(axis="y", alpha=0.25, color=GOLD, linewidth=0.7)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.12,
            f"{int(bar.get_height())}",
            ha="center",
            color=NAVY,
            fontsize=9,
            fontweight="bold",
        )
    render_figure(fig)


def plot_class_probabilities(class_probs: dict[str, float], predicted_class: str) -> None:
    """Horizontal bar chart of aggregated mean softmax scores."""
    names = list(class_probs.keys())
    values = [class_probs[c] for c in names]
    labels = [CLASS_LABELS.get(c, c) for c in names]
    colors = [CLASS_COLORS.get(c, NAVY) for c in names]
    fig, ax = new_chart_figure((6.0, 3.0))
    bars = ax.barh(labels, values, color=colors, edgecolor=NAVY, linewidth=0.5)
    ax.set_xlim(0, max(1.05, max(values) * 1.18))
    ax.set_xlabel("Aggregated Mean Softmax Probability", color=NAVY, fontsize=9)
    ax.set_title("Predicted Class Probability Distribution", color=NAVY, fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors=NAVY, labelsize=9)
    ax.set_facecolor("#FFFFFF")
    for spine in ax.spines.values():
        spine.set_color(GOLD)
    ax.grid(axis="x", alpha=0.25, color=GOLD, linewidth=0.7)
    for bar, name in zip(bars, names):
        w = bar.get_width()
        weight = "bold" if name == predicted_class else "normal"
        ax.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w * 100:.1f}%", va="center", color=NAVY, fontsize=8.5, fontweight=weight)
    render_figure(fig)


def plot_window_predictions(window_probs: np.ndarray, class_names: tuple[str, ...], predicted_class: str) -> None:
    """Per-window probability trajectory and class vote distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
    fig.patch.set_facecolor(CREAM)
    for idx, cls in enumerate(class_names):
        lw = 2.0 if cls == predicted_class else 1.0
        ax1.plot(window_probs[:, idx], label=CLASS_LABELS.get(cls, cls), color=CLASS_COLORS[cls], linewidth=lw)
    ax1.set_title("Per-Window Softmax Probability Trajectory", color=NAVY, fontsize=10, fontweight="bold")
    ax1.set_xlabel("Window Index", color=NAVY, fontsize=9)
    ax1.set_ylabel("Probability", color=NAVY, fontsize=9)
    ax1.set_ylim(-0.02, 1.05)
    ax1.tick_params(colors=NAVY, labelsize=8)
    ax1.set_facecolor("#FFFFFF")
    for spine in ax1.spines.values():
        spine.set_color(GOLD)
    ax1.grid(alpha=0.25, color=GOLD, linewidth=0.6)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True)

    window_preds = np.argmax(window_probs, axis=1)
    counts = [int(np.sum(window_preds == i)) for i in range(len(class_names))]
    ax2.barh(
        [CLASS_LABELS.get(c, c) for c in class_names],
        counts,
        color=[CLASS_COLORS[c] for c in class_names],
        edgecolor=NAVY,
        linewidth=0.5,
    )
    ax2.set_title("Window Vote Distribution", color=NAVY, fontsize=10, fontweight="bold")
    ax2.set_xlabel("Number of Windows", color=NAVY, fontsize=9)
    ax2.tick_params(colors=NAVY, labelsize=8)
    ax2.set_facecolor("#FFFFFF")
    for spine in ax2.spines.values():
        spine.set_color(GOLD)
    ax2.grid(axis="x", alpha=0.25, color=GOLD, linewidth=0.6)
    for i, cnt in enumerate(counts):
        ax2.text(cnt + 0.5, i, str(cnt), va="center", color=NAVY, fontsize=8)
    fig.tight_layout()
    render_figure(fig)


def render_signal_preview(state: dict, ckpt_meta: dict | None = None) -> None:
    """Render source, metadata, statistics, and raw waveform for the active signal."""
    stats = state["stats"]
    source_txt = (
        f"CWRU Recording {state['recording_id']} · {state['true_class']}"
        if state["source"] == "cwru"
        else f"Uploaded file: {state['label']}"
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Source", "CWRU" if state["source"] == "cwru" else "Upload")
    m2.metric("Channel", state["channel"])
    m3.metric("Sampling Rate", f"{state['sampling_rate']:,} Hz")
    m4.metric("Samples", f"{stats['num_samples']:,}")
    m5.metric("Duration", f"{stats['duration_seconds']:.3f} s")

    st.caption(f"**Signal source:** {source_txt} · Rate source: {state['rate_source']}")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("RMS", f"{stats['rms']:.4f}")
    s2.metric("Peak", f"{stats['peak']:.4f}")
    s3.metric("Std", f"{stats['std']:.4f}")
    s4.metric("Kurtosis", f"{stats['kurtosis']:.3f}")
    s5.metric("Crest Factor", f"{stats['crest_factor']:.3f}")

    plot_waveform(
        state["signal"],
        state["sampling_rate"],
        title=f"Raw Signal — Time Domain ({state['label']})",
        source=source_txt,
    )
