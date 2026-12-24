"""Checkpoint-driven end-to-end inference pipeline for NeuroSense classifiers.

Every preprocessing choice (sampling rate, channel, anti-alias filtering,
normalization protocol and statistics, window size, evaluation stride, ANN
feature names and scaler) is read from the selected checkpoint. Missing or
incompatible metadata raises an explicit error instead of silently falling back
to global configuration defaults.
"""

from io import BytesIO
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch

from config.params import (
    CHECKPOINTS_DIR,
    FINAL_MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SIGNAL_CHANNEL,
    TARGET_SAMPLING_RATE,
)
from src.data_loader import extract_channel_from_mat, get_channel_signal
from src.features_extraction import extract_features_batch, get_active_feature_names
from src.models.registry import build_model
from src.normalization import is_per_window_protocol, normalize_windows
from src.preprocessing import apply_consistent_bandlimit, clean_signal, resample_to_rate
from src.training import load_checkpoint
from src.utils.device import get_device
from src.windowing import generate_signal_windows

CORE_CHECKPOINT_FIELDS = (
    "model_name",
    "model_state_dict",
    "model_config",
    "class_names",
    "window_size",
    "evaluation_stride",
    "target_sampling_rate",
    "normalization_protocol",
    "apply_filtering",
    "signal_channel",
)


def get_available_checkpoints(
    final_dir: Path | str = FINAL_MODELS_DIR,
    checkpoint_dir: Path | str = CHECKPOINTS_DIR,
) -> dict[str, Path]:
    """Return the active final checkpoint(s) available for inference."""
    found: dict[str, Path] = {}
    primary = Path(final_dir) / "best_model.pt"
    if primary.exists():
        found["final_selected"] = primary
    final_ckpt = Path(checkpoint_dir) / "final_best.pt"
    if final_ckpt.exists() and "final_selected" not in found:
        found["final_selected"] = final_ckpt
    return found


def load_preprocessing_stats(
    processed_dir: Path | str = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Load saved split configuration for reference/diagnostics (never a fallback)."""
    cfg_path = Path(processed_dir) / "preprocessing_config.json"
    if cfg_path.exists():
        import json
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise FileNotFoundError(f"Preprocessing config not found at {cfg_path}.")


def load_feature_scaler(features_dir: Path | str = PROCESSED_DATA_DIR / "features"):
    """Load training-fitted StandardScaler for ANN inference (diagnostic only)."""
    import pickle
    scaler_path = Path(features_dir) / "feature_scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Feature scaler not found at {scaler_path}.")
    with open(scaler_path, "rb") as f:
        return pickle.load(f)


def validate_checkpoint_metadata(ckpt: dict[str, Any]) -> dict[str, Any]:
    """Validate that a checkpoint carries complete, self-contained preprocessing metadata."""
    missing = [k for k in CORE_CHECKPOINT_FIELDS if k not in ckpt or ckpt[k] is None]
    if missing:
        raise ValueError(
            f"Incomplete checkpoint metadata: missing {missing}. No silent fallback to global config is allowed."
        )
    protocol = str(ckpt["normalization_protocol"])
    from src.normalization import validate_protocol
    validate_protocol(protocol)

    target_rate = int(ckpt["target_sampling_rate"])
    win_size = int(ckpt["window_size"])
    eval_stride = int(ckpt["evaluation_stride"])
    if target_rate <= 0 or win_size <= 0 or eval_stride <= 0:
        raise ValueError("Checkpoint sampling rate, window size, and evaluation stride must be positive.")

    if protocol in ("global_zscore", "centered_global_zscore", "global_zscore_gain_aug"):
        if ckpt.get("normalization_mean") is None or ckpt.get("normalization_std") is None:
            raise ValueError(f"Checkpoint with protocol '{protocol}' requires normalization_mean and normalization_std.")
        if float(ckpt["normalization_std"]) <= 0:
            raise ValueError("Checkpoint normalization_std must be positive.")

    if bool(ckpt["apply_filtering"]) and ckpt.get("anti_alias_cutoff_hz") is None:
        raise ValueError("Filtered checkpoint requires anti_alias_cutoff_hz metadata.")

    class_names = tuple(str(c) for c in ckpt["class_names"])
    if not class_names or len(class_names) < 2:
        raise ValueError("Checkpoint class_names must contain at least two class labels.")

    if str(ckpt["model_name"]) == "ann":
        ann_required = ("exclude_mean", "feature_names", "feature_scaler_mean", "feature_scaler_scale")
        ann_missing = [k for k in ann_required if ckpt.get(k) is None]
        if ann_missing:
            raise ValueError(f"ANN checkpoint missing required feature configuration: {ann_missing}.")

    return {
        "model_name": str(ckpt["model_name"]),
        "model_config": dict(ckpt["model_config"]),
        "class_names": class_names,
        "window_size": win_size,
        "evaluation_stride": eval_stride,
        "target_sampling_rate": target_rate,
        "protocol": protocol,
        "apply_filtering": bool(ckpt["apply_filtering"]),
        "normalization_mean": ckpt.get("normalization_mean"),
        "normalization_std": ckpt.get("normalization_std"),
        "signal_channel": str(ckpt["signal_channel"]),
        "anti_alias_cutoff_hz": ckpt.get("anti_alias_cutoff_hz"),
        "exclude_mean": ckpt.get("exclude_mean"),
        "feature_names": ckpt.get("feature_names"),
        "feature_scaler_mean": ckpt.get("feature_scaler_mean"),
        "feature_scaler_scale": ckpt.get("feature_scaler_scale"),
    }


def infer_mat_sampling_rate(mat_data: dict[str, Any], filename: str) -> tuple[int | None, str]:
    """Infer sampling rate from explicit MAT variables or CWRU recording naming."""
    for key in ("fs", "sampling_rate", "sampling_frequency", "Fs", "sample_rate"):
        if key in mat_data:
            val = np.asarray(mat_data[key]).ravel()
            if val.size > 0 and np.isfinite(val[0]) and float(val[0]) > 0:
                return int(round(float(val[0]))), f"MAT variable '{key}'"
    match = re.search(r"(?:X|_)(\d{3})_", Path(filename).name)
    if match:
        rid = int(match.group(1))
        if 97 <= rid <= 100:
            return 48000, f"CWRU Normal recording {rid} (48 kHz)"
        if 100 < rid <= 250:
            return 12000, f"CWRU fault recording {rid} (12 kHz)"
    return None, "unknown"


def parse_uploaded_signal(
    file_bytes: bytes,
    filename: str,
    channel: str = SIGNAL_CHANNEL,
    sampling_rate: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Parse and validate a user-uploaded signal file (.mat, .npy, or .csv)."""
    ext = Path(filename).suffix.lower()
    info: dict[str, Any] = {"filename": filename, "format": ext}

    if ext == ".mat":
        mat_data = loadmat(BytesIO(file_bytes))
        signal = extract_channel_from_mat(mat_data, channel=channel)
        inferred_rate, rate_source = infer_mat_sampling_rate(mat_data, filename)
        rate = sampling_rate or inferred_rate
        info.update({
            "channel": channel,
            "sampling_rate": rate,
            "sampling_rate_source": rate_source,
            "requires_sampling_rate": rate is None,
            "mat_keys": [k for k in mat_data.keys() if not k.startswith("__")],
        })
        if np.asarray(signal).size < 1024:
            raise ValueError("MAT signal is too short to analyze (minimum 1024 samples).")
        return signal, info

    if ext == ".npy":
        arr = np.load(BytesIO(file_bytes), allow_pickle=False)
        sig = np.asarray(arr, dtype=np.float64).squeeze()
        if sig.ndim != 1 or sig.size == 0:
            raise ValueError(f"Expected 1D array in .npy file, got shape {arr.shape}.")
        if sig.size < 1024:
            raise ValueError("NPY signal is too short to analyze (minimum 1024 samples).")
        info.update({
            "sampling_rate": int(sampling_rate) if sampling_rate is not None else None,
            "sampling_rate_source": "user_supplied" if sampling_rate is not None else "unknown",
            "requires_sampling_rate": sampling_rate is None,
            "num_samples": int(sig.size),
        })
        return sig, info

    if ext == ".csv":
        df = pd.read_csv(BytesIO(file_bytes))
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            raise ValueError("CSV file contains no numeric columns.")
        preferred = next((c for c in numeric_cols if channel.lower() in c.lower()), numeric_cols[0])
        sig = df[preferred].to_numpy(dtype=np.float64).squeeze()
        if sig.ndim != 1 or sig.size == 0:
            raise ValueError(f"Expected 1D numeric column in CSV, got shape {sig.shape}.")
        if sig.size < 1024:
            raise ValueError("CSV signal is too short to analyze (minimum 1024 samples).")
        info.update({
            "csv_column": preferred,
            "sampling_rate": int(sampling_rate) if sampling_rate is not None else None,
            "sampling_rate_source": "user_supplied" if sampling_rate is not None else "unknown",
            "requires_sampling_rate": sampling_rate is None,
            "num_samples": int(sig.size),
            "columns": numeric_cols,
        })
        return sig, info

    raise ValueError(f"Unsupported file format '{ext}'. Supported formats: .mat, .npy, .csv")


def predict_signal(
    raw_signal: np.ndarray,
    original_sampling_rate: int,
    checkpoint_path: Path | str,
    preprocessing_stats: dict[str, Any] | None = None,
    feature_scaler: Any | None = None,
    window_size: int | None = None,
    stride: int | None = None,
    batch_size: int = 64,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run checkpoint-matched preprocessing + windowing + inference on a 1D signal.

    ``preprocessing_stats`` and ``feature_scaler`` are accepted for API
    compatibility but are never used as fallbacks: all preprocessing settings
    must come from the checkpoint itself.
    """
    target_device = device or get_device()
    ckpt, _ = load_checkpoint(checkpoint_path, device=target_device)
    meta = validate_checkpoint_metadata(ckpt)

    if original_sampling_rate is None or int(original_sampling_rate) <= 0:
        raise ValueError("A positive original_sampling_rate is required for inference.")
    original_sampling_rate = int(original_sampling_rate)

    win_size = int(window_size) if window_size is not None else meta["window_size"]
    if win_size != meta["window_size"]:
        raise ValueError(
            f"Requested window_size={win_size} is incompatible with checkpoint window_size={meta['window_size']}."
        )
    effective_stride = int(stride) if stride is not None else meta["evaluation_stride"]
    if effective_stride != meta["evaluation_stride"]:
        raise ValueError(
            f"Requested stride={effective_stride} is incompatible with checkpoint evaluation_stride={meta['evaluation_stride']}."
        )

    cleaned = clean_signal(raw_signal)
    resampled = resample_to_rate(
        cleaned, original_rate=original_sampling_rate, target_rate=meta["target_sampling_rate"]
    )
    if meta["apply_filtering"]:
        cutoff_hz = float(meta["anti_alias_cutoff_hz"])
        resampled = apply_consistent_bandlimit(
            resampled, target_rate=meta["target_sampling_rate"], cutoff_fraction=cutoff_hz / meta["target_sampling_rate"]
        )

    from src.normalization import normalize_signal
    norm_signal = normalize_signal(
        resampled, protocol=meta["protocol"],
        mean=meta["normalization_mean"], std=meta["normalization_std"],
    )
    if norm_signal.size < win_size:
        raise ValueError(
            f"After resampling to {meta['target_sampling_rate']} Hz, signal has {norm_signal.size} samples, "
            f"which is shorter than required window size ({win_size})."
        )

    windows = generate_signal_windows(norm_signal, window_size=win_size, stride=effective_stride)
    if is_per_window_protocol(meta["protocol"]):
        windows = normalize_windows(windows)

    model_kwargs = dict(meta["model_config"])
    model_kwargs["num_classes"] = len(meta["class_names"])
    if meta["model_name"] == "ann":
        model_kwargs["input_dim"] = len(meta["feature_names"])
    model = build_model(meta["model_name"], **model_kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(target_device)
    model.eval()

    if meta["model_name"] == "ann":
        from sklearn.preprocessing import StandardScaler
        exclude_mean = bool(meta["exclude_mean"])
        expected_features = tuple(str(f) for f in meta["feature_names"])
        active_features = get_active_feature_names(exclude_mean=exclude_mean)
        if expected_features != active_features:
            raise ValueError(
                f"Checkpoint ANN feature names {expected_features} do not match configured "
                f"exclude_mean={exclude_mean} features {active_features}."
            )
        features = extract_features_batch(windows, fs=meta["target_sampling_rate"], exclude_mean=exclude_mean)
        if features.shape[1] != len(expected_features):
            raise ValueError(
                f"Extracted feature count {features.shape[1]} != checkpoint feature count {len(expected_features)}."
            )
        scaler = StandardScaler()
        scaler.mean_ = np.asarray(meta["feature_scaler_mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(meta["feature_scaler_scale"], dtype=np.float64)
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = len(scaler.mean_)
        inputs = torch.tensor(scaler.transform(features), dtype=torch.float32)
    else:
        exclude_mean = None
        inputs = torch.tensor(windows, dtype=torch.float32).unsqueeze(1)

    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size].to(target_device)
            logits = model(batch)
            probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())

    window_probs = np.concatenate(probs_list, axis=0)
    mean_probs = np.mean(window_probs, axis=0)
    pred_idx = int(np.argmax(mean_probs))
    pred_class = meta["class_names"][pred_idx]
    prediction_score = float(mean_probs[pred_idx])  # uncalibrated averaged softmax score

    window_preds = np.argmax(window_probs, axis=1)
    window_agreement = float(np.mean(window_preds == pred_idx))
    sorted_probs = np.sort(mean_probs)[::-1]
    margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else prediction_score

    return {
        "model_name": meta["model_name"],
        "predicted_class": pred_class,
        "predicted_index": pred_idx,
        "prediction_score": prediction_score,
        "probability_margin": margin,
        "window_agreement": window_agreement,
        "num_windows": int(len(windows)),
        "class_probabilities": {
            name: float(mean_probs[i]) for i, name in enumerate(meta["class_names"])
        },
        "window_probabilities": window_probs,
        "resampled_signal": norm_signal,
        "original_sampling_rate": original_sampling_rate,
        "target_sampling_rate": meta["target_sampling_rate"],
        "normalization_protocol": meta["protocol"],
        "normalization_mean": meta["normalization_mean"],
        "normalization_std": meta["normalization_std"],
        "apply_filtering": meta["apply_filtering"],
        "anti_alias_cutoff_hz": meta["anti_alias_cutoff_hz"],
        "signal_channel": meta["signal_channel"],
        "window_size": win_size,
        "stride": effective_stride,
        "exclude_mean": exclude_mean,
    }


def predict_cwru_recording(
    recording_id: int,
    checkpoint_path: Path | str,
    channel: str | None = None,
    data_dir: Path | str = RAW_DATA_DIR,
) -> dict[str, Any]:
    """Convenience wrapper to run inference on one of the 40 CWRU recordings."""
    from src.data.labeling import build_recording_label_map

    ckpt, _ = load_checkpoint(checkpoint_path)
    meta = validate_checkpoint_metadata(ckpt)
    selected_channel = channel or meta["signal_channel"]

    label_map = build_recording_label_map()
    if int(recording_id) not in label_map:
        raise KeyError(f"Unknown CWRU recording ID: {recording_id}")

    rec_meta = label_map[int(recording_id)]
    raw_sig = get_channel_signal(recording_id, channel=selected_channel, data_dir=data_dir)
    result = predict_signal(
        raw_signal=raw_sig,
        original_sampling_rate=rec_meta["original_sampling_frequency"],
        checkpoint_path=checkpoint_path,
    )
    result["recording_id"] = int(recording_id)
    result["true_class"] = rec_meta["class_label"]
    result["original_sampling_frequency"] = rec_meta["original_sampling_frequency"]
    return result
