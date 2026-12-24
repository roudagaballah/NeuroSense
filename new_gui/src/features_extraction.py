"""Handcrafted time-domain and frequency-domain feature extraction for ANN."""

from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler

from config.params import (
    FEATURE_EXCLUDE_MEAN,
    FEATURE_NAMES,
    FEATURES_DIR,
    TARGET_SAMPLING_RATE,
    WINDOWED_DATASET_DIR,
)

EPS = 1e-8


def get_active_feature_names(exclude_mean: bool = FEATURE_EXCLUDE_MEAN) -> tuple[str, ...]:
    """Return ordered feature names, optionally removing the DC-offset ``mean``."""
    if exclude_mean:
        return tuple(name for name in FEATURE_NAMES if name != "mean")
    return tuple(FEATURE_NAMES)


def extract_time_features(window: np.ndarray) -> dict[str, float]:
    """Extract 12 statistical and impulse time-domain features from a 1D window."""
    w = np.asarray(window, dtype=np.float64).squeeze()
    if w.ndim != 1 or w.size == 0:
        raise ValueError("Window must be a non-empty 1D array.")

    mean_val = float(np.mean(w))
    std_val = float(np.std(w))
    var_val = float(np.var(w))
    rms_val = float(np.sqrt(np.mean(w ** 2)))
    peak_val = float(np.max(np.abs(w)))
    ptp_val = float(np.max(w) - np.min(w))

    if std_val < 1e-12:
        skew_val = 0.0
        kurt_val = 0.0
    else:
        skew_val = float(skew(w))
        kurt_val = float(kurtosis(w))

    abs_mean = float(np.mean(np.abs(w))) + EPS
    sqrt_abs_mean_sq = float(np.mean(np.sqrt(np.abs(w))) ** 2) + EPS

    crest_factor = peak_val / (rms_val + EPS)
    shape_factor = rms_val / abs_mean
    impulse_factor = peak_val / abs_mean
    clearance_factor = peak_val / sqrt_abs_mean_sq

    return {
        "mean": mean_val,
        "std": std_val,
        "var": var_val,
        "rms": rms_val,
        "peak": peak_val,
        "ptp": ptp_val,
        "skewness": skew_val,
        "kurtosis": kurt_val,
        "crest_factor": crest_factor,
        "shape_factor": shape_factor,
        "impulse_factor": impulse_factor,
        "clearance_factor": clearance_factor,
    }


def compute_spectral_entropy(window: np.ndarray) -> float:
    """Compute normalized Shannon spectral entropy of the rFFT power spectrum."""
    w = np.asarray(window, dtype=np.float64).squeeze()
    power = np.abs(rfft(w)) ** 2
    total_power = float(np.sum(power))
    if total_power <= 1e-12:
        return 0.0
    psd_norm = power / total_power
    psd_norm = psd_norm[psd_norm > 0]
    entropy = -float(np.sum(psd_norm * np.log2(psd_norm)))
    max_entropy = float(np.log2(len(power))) if len(power) > 1 else 1.0
    return entropy / max_entropy if max_entropy > 0 else 0.0


def extract_frequency_features(
    window: np.ndarray,
    fs: int = TARGET_SAMPLING_RATE,
) -> dict[str, float]:
    """Extract 6 spectral features from a 1D window using rFFT."""
    w = np.asarray(window, dtype=np.float64).squeeze()
    fft_vals = np.abs(rfft(w))
    fft_freqs = rfftfreq(w.size, 1.0 / fs)
    fft_sum = float(np.sum(fft_vals))

    spectral_energy = float(np.sum(fft_vals ** 2) / fft_vals.size)
    if fft_sum < 1e-12:
        return {
            "spectral_energy": spectral_energy,
            "peak_freq": 0.0,
            "spectral_centroid": 0.0,
            "spectral_std": 0.0,
            "spectral_skew": 0.0,
            "spectral_kurt": 0.0,
        }

    peak_freq = float(fft_freqs[int(np.argmax(fft_vals))])
    spectral_centroid = float(np.sum(fft_freqs * fft_vals) / fft_sum)
    diff = fft_freqs - spectral_centroid
    spectral_std = float(np.sqrt(np.sum((diff ** 2) * fft_vals) / fft_sum))

    if spectral_std < 1e-12:
        spectral_skew = 0.0
        spectral_kurt = 0.0
    else:
        spectral_skew = float(np.sum((diff ** 3) * fft_vals) / (fft_sum * (spectral_std ** 3)))
        spectral_kurt = float(np.sum((diff ** 4) * fft_vals) / (fft_sum * (spectral_std ** 4)))

    return {
        "spectral_energy": spectral_energy,
        "peak_freq": peak_freq,
        "spectral_centroid": spectral_centroid,
        "spectral_std": spectral_std,
        "spectral_skew": spectral_skew,
        "spectral_kurt": spectral_kurt,
    }


def extract_window_features(
    window: np.ndarray,
    fs: int = TARGET_SAMPLING_RATE,
    exclude_mean: bool = FEATURE_EXCLUDE_MEAN,
) -> np.ndarray:
    """Extract ordered feature vector matching ``get_active_feature_names``."""
    feats = {}
    feats.update(extract_time_features(window))
    feats.update(extract_frequency_features(window, fs=fs))
    names = get_active_feature_names(exclude_mean=exclude_mean)
    return np.array([feats[name] for name in names], dtype=np.float32)


def extract_features_batch(
    windows: np.ndarray,
    fs: int = TARGET_SAMPLING_RATE,
    exclude_mean: bool = FEATURE_EXCLUDE_MEAN,
) -> np.ndarray:
    """Extract feature matrix ``(N, num_features)`` from ``(N, window_size)`` windows."""
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D windows array, got shape {arr.shape}.")
    return np.stack([
        extract_window_features(w, fs=fs, exclude_mean=exclude_mean) for w in arr
    ]).astype(np.float32)


def fit_and_transform_features(
    X_train_feat: np.ndarray,
    X_val_feat: np.ndarray,
    X_test_feat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, StandardScaler]:
    """Fit StandardScaler on training features ONLY and transform splits."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_feat).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_feat).astype(np.float32)
    X_test_scaled = (
        scaler.transform(X_test_feat).astype(np.float32)
        if X_test_feat is not None
        else None
    )
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def build_and_save_features(
    windowed_dir: Path | str = WINDOWED_DATASET_DIR,
    output_dir: Path | str = FEATURES_DIR,
    fs: int = TARGET_SAMPLING_RATE,
) -> dict[str, Any]:
    """Extract features from saved windowed dataset, scale on Train only, and persist."""
    from src.windowing import load_windowed_dataset

    ds = load_windowed_dataset(windowed_dir)
    X_train_raw = extract_features_batch(ds["X_train"], fs=fs)
    X_val_raw = extract_features_batch(ds["X_val"], fs=fs)
    X_test_raw = extract_features_batch(ds["X_test"], fs=fs)

    X_train_scaled, X_val_scaled, X_test_scaled, scaler = fit_and_transform_features(
        X_train_raw, X_val_raw, X_test_raw
    )

    for arr_name, arr in [
        ("X_train_raw", X_train_raw),
        ("X_val_raw", X_val_raw),
        ("X_test_raw", X_test_raw),
        ("X_train_scaled", X_train_scaled),
        ("X_val_scaled", X_val_scaled),
        ("X_test_scaled", X_test_scaled),
    ]:
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in {arr_name}.")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "X_train_features_raw.npy", X_train_raw)
    np.save(out / "X_val_features_raw.npy", X_val_raw)
    np.save(out / "X_test_features_raw.npy", X_test_raw)
    np.save(out / "X_train_features_scaled.npy", X_train_scaled)
    np.save(out / "X_val_features_scaled.npy", X_val_scaled)
    np.save(out / "X_test_features_scaled.npy", X_test_scaled)

    with open(out / "feature_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f, protocol=pickle.HIGHEST_PROTOCOL)

    dfs = []
    active_names = get_active_feature_names()
    for split, X_raw, meta in [
        ("Train", X_train_raw, ds["meta_train"]),
        ("Validation", X_val_raw, ds["meta_val"]),
        ("Test", X_test_raw, ds["meta_test"]),
    ]:
        df = pd.DataFrame(X_raw, columns=list(active_names))
        df["recording_id"] = meta["recording_id"].values
        df["window_index"] = meta["window_index"].values
        df["class_label"] = meta["class_label"].values
        df["split"] = split
        dfs.append(df)

    features_df = pd.concat(dfs, ignore_index=True)
    features_df.to_csv(out / "cwru_engineered_features.csv", index=False)
    from src.utils.io import save_json
    save_json({"feature_names": list(active_names)}, out / "feature_names.json")

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": ds["y_train"],
        "y_val": ds["y_val"],
        "y_test": ds["y_test"],
        "scaler": scaler,
        "features_df": features_df,
        "output_dir": out,
    }


if __name__ == "__main__":
    res = build_and_save_features()
    print(
        "Features saved to:", res["output_dir"],
        "| Train:", res["X_train"].shape,
        "| Val:", res["X_val"].shape,
        "| Test:", res["X_test"].shape,
    )
