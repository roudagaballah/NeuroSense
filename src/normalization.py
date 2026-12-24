"""Controlled signal normalization protocols for amplitude-shortcut experiments.

All protocols are leakage-free:
  * ``global_zscore`` uses mean/std fitted strictly on the active training partition.
  * ``centered_global_zscore`` removes each signal's DC mean (self-supervised,
    no cross-split statistics) and then applies the train-fitted global z-score.
  * ``per_recording_zscore`` uses only statistics of that individual recording.
  * ``per_window_zscore`` uses only statistics of the individual window and is
    applied after windowing (see ``src.windowing.normalize_windows``).
  * ``global_zscore_gain_aug`` equals ``global_zscore`` with realistic random
    sensor-gain augmentation applied to training windows only.
"""

import numpy as np

from config.params import NORMALIZATION_EPS, NORMALIZATION_PROTOCOL, NORMALIZATION_PROTOCOLS


def validate_protocol(protocol: str) -> str:
    if protocol not in NORMALIZATION_PROTOCOLS:
        raise ValueError(
            f"Unknown normalization protocol '{protocol}'. Expected one of {NORMALIZATION_PROTOCOLS}."
        )
    return protocol


def is_per_window_protocol(protocol: str = NORMALIZATION_PROTOCOL) -> bool:
    return validate_protocol(protocol) == "per_window_zscore"


def fit_global_zscore(signals_dict: dict[int, np.ndarray]) -> tuple[float, float]:
    """Fit global mean/std over a training-partition dictionary of signals."""
    if not signals_dict:
        raise ValueError("Cannot fit normalization parameters on an empty signal dict.")
    samples = np.concatenate([np.asarray(s, dtype=np.float64).ravel() for s in signals_dict.values()])
    mean = float(np.mean(samples))
    std = float(np.std(samples))
    if not np.isfinite(mean):
        raise ValueError("Invalid training mean.")
    if not np.isfinite(std) or std < NORMALIZATION_EPS:
        raise ValueError("Training standard deviation is too small.")
    return mean, std


def normalize_signal(
    signal: np.ndarray,
    protocol: str = NORMALIZATION_PROTOCOL,
    mean: float | None = None,
    std: float | None = None,
) -> np.ndarray:
    """Apply a signal-level normalization protocol using only permitted statistics."""
    validate_protocol(protocol)
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size == 0:
        raise ValueError("Cannot normalize an empty signal.")

    if protocol == "per_recording_zscore":
        mu = float(np.mean(sig))
        sd = float(np.std(sig))
        if sd < NORMALIZATION_EPS:
            raise ValueError("Signal standard deviation is too small for z-score normalization.")
        return (sig - mu) / sd

    if protocol == "per_window_zscore":
        # Signal-level pass-through; per-window normalization is applied after windowing.
        return sig

    if mean is None or std is None:
        raise ValueError(f"Protocol '{protocol}' requires train-fitted mean and std.")
    if std < NORMALIZATION_EPS:
        raise ValueError("Normalization standard deviation is too small.")

    if protocol == "centered_global_zscore":
        # Remove DC offset using only this signal's own mean; keep amplitude info.
        return (sig - float(np.mean(sig)) - float(mean)) / float(std)

    # global_zscore and global_zscore_gain_aug (gain augmentation is training-only
    # and applied at the window/augmentation stage, never here).
    return (sig - float(mean)) / float(std)


def normalize_signals_by_protocol(
    resampled_signals: dict[int, np.ndarray],
    train_metadata,
    val_metadata,
    test_metadata,
    protocol: str = NORMALIZATION_PROTOCOL,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], float, float]:
    """Normalize all split signals according to ``protocol``.

    Global statistics are always fitted on ``train_metadata`` recordings only.
    Returns ``(normalized_train, normalized_val, normalized_test, mean, std)``.
    """
    validate_protocol(protocol)
    train_subset = {
        int(rid): resampled_signals[int(rid)] for rid in train_metadata["recording_id"]
    }
    mean, std = fit_global_zscore(train_subset)

    if protocol == "per_window_zscore":
        # Window-level normalization happens after windowing (see normalize_windows).
        return (
            {int(rid): resampled_signals[int(rid)] for rid in train_metadata["recording_id"]},
            {int(rid): resampled_signals[int(rid)] for rid in val_metadata["recording_id"]},
            {int(rid): resampled_signals[int(rid)] for rid in test_metadata["recording_id"]},
            mean, std,
        )

    def apply_to(subset_metadata):
        return {
            int(rid): normalize_signal(
                resampled_signals[int(rid)], protocol=protocol, mean=mean, std=std
            )
            for rid in subset_metadata["recording_id"]
        }

    return (
        apply_to(train_metadata),
        apply_to(val_metadata),
        apply_to(test_metadata),
        mean,
        std,
    )


def normalize_windows(windows: np.ndarray) -> np.ndarray:
    """Per-window zero-mean/unit-variance normalization (removes gain and DC)."""
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D windows, got shape {arr.shape}.")
    mu = np.mean(arr, axis=1, keepdims=True)
    sd = np.std(arr, axis=1, keepdims=True)
    if np.any(sd < NORMALIZATION_EPS):
        raise ValueError("One or more windows have near-zero variance.")
    return ((arr - mu) / sd).astype(np.float32)
