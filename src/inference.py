"""End-to-end inference pipeline for trained NeuroSense bearing classifiers."""

from io import BytesIO
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch

from config.params import (
    CHECKPOINTS_DIR,
    CLASS_NAMES,
    FEATURES_DIR,
    FINAL_MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SIGNAL_CHANNEL,
    TARGET_SAMPLING_RATE,
    WINDOW_SIZE,
    WINDOW_STRIDE,
)
from src.data_loader import extract_channel_from_mat, get_channel_signal
from src.features_extraction import extract_features_batch
from src.models.registry import build_model
from src.preprocessing import preprocess_single_signal
from src.training import load_checkpoint
from src.utils.device import get_device
from src.windowing import generate_signal_windows


def get_available_checkpoints(
    final_dir: Path | str = FINAL_MODELS_DIR,
    checkpoint_dir: Path | str = CHECKPOINTS_DIR,
) -> dict[str, Path]:
    """Return mapping of model_name -> checkpoint Path for trained models."""
    found: dict[str, Path] = {}
    for directory in (Path(final_dir), Path(checkpoint_dir)):
        if not directory.exists():
            continue
        for pt in sorted(directory.glob("*_best.pt")):
            name = pt.stem.replace("_best", "")
            if name not in found:
                found[name] = pt
    return found


def load_preprocessing_stats(
    processed_dir: Path | str = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Load saved training normalization mean/std and sampling configuration."""
    cfg_path = Path(processed_dir) / "preprocessing_config.json"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)

    bundle_path = Path(processed_dir) / "preprocessing_bundle.pkl"
    if bundle_path.exists():
        with open(bundle_path, "rb") as f:
            bundle = pickle.load(f)
        return {
            "normalization_mean": float(bundle["normalization_mean"]),
            "normalization_std": float(bundle["normalization_std"]),
            "target_sampling_rate": int(bundle["target_sampling_rate"]),
            "signal_channel": bundle.get("signal_channel", SIGNAL_CHANNEL),
        }

    raise FileNotFoundError(
        "Preprocessing statistics not found. Run `python -m src.preprocessing` first."
    )


def load_feature_scaler(features_dir: Path | str = FEATURES_DIR):
    """Load training-fitted StandardScaler for ANN inference."""
    scaler_path = Path(features_dir) / "feature_scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Feature scaler not found at {scaler_path}. Run `python -m src.features_extraction`."
        )
    with open(scaler_path, "rb") as f:
        return pickle.load(f)


def parse_uploaded_signal(
    file_bytes: bytes,
    filename: str,
    channel: str = SIGNAL_CHANNEL,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Parse and validate a user-uploaded signal file (.mat, .npy, or .csv)."""
    ext = Path(filename).suffix.lower()
    info: dict[str, Any] = {"filename": filename, "format": ext}

    if ext == ".mat":
        mat_data = loadmat(BytesIO(file_bytes))
        signal = extract_channel_from_mat(mat_data, channel=channel)
        info["channel"] = channel
        return signal, info

    if ext == ".npy":
        arr = np.load(BytesIO(file_bytes), allow_pickle=False)
        sig = np.asarray(arr, dtype=np.float64).squeeze()
        if sig.ndim != 1 or sig.size == 0:
            raise ValueError(f"Expected 1D array in .npy file, got shape {arr.shape}.")
        return sig, info

    if ext == ".csv":
        df = pd.read_csv(BytesIO(file_bytes))
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            raise ValueError("CSV file contains no numeric columns.")
        preferred = next((c for c in numeric_cols if channel.lower() in c.lower()), numeric_cols[0])
        sig = df[preferred].to_numpy(dtype=np.float64).squeeze()
        info["csv_column"] = preferred
        return sig, info

    raise ValueError(f"Unsupported file format '{ext}'. Supported formats: .mat, .npy, .csv")


def predict_signal(
    raw_signal: np.ndarray,
    original_sampling_rate: int,
    checkpoint_path: Path | str,
    preprocessing_stats: dict[str, Any] | None = None,
    feature_scaler: Any | None = None,
    window_size: int = WINDOW_SIZE,
    stride: int = WINDOW_STRIDE,
    batch_size: int = 64,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run exact preprocessing + windowing + model inference on a 1D vibration signal."""
    stats = preprocessing_stats or load_preprocessing_stats()
    target_device = device or get_device()

    ckpt, _ = load_checkpoint(checkpoint_path, device=target_device)
    model_name = str(ckpt["model_name"])
    model_config = dict(ckpt.get("model_config", {}))
    model_config.pop("num_classes", None)
    class_names = tuple(ckpt.get("class_names", CLASS_NAMES))
    ckpt_win_size = int(ckpt.get("window_size", window_size))
    target_rate = int(ckpt.get("target_sampling_rate", stats.get("target_sampling_rate", TARGET_SAMPLING_RATE)))

    norm_signal = preprocess_single_signal(
        raw_signal,
        original_rate=int(original_sampling_rate),
        mean=float(stats["normalization_mean"]),
        std=float(stats["normalization_std"]),
        target_rate=target_rate,
    )

    if norm_signal.size < ckpt_win_size:
        raise ValueError(
            f"After resampling to {target_rate} Hz, signal has {norm_signal.size} samples, "
            f"which is shorter than required window size ({ckpt_win_size})."
        )

    windows = generate_signal_windows(norm_signal, window_size=ckpt_win_size, stride=stride)

    model = build_model(model_name, num_classes=len(class_names), **model_config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(target_device)
    model.eval()

    if model_name == "ann":
        scaler = feature_scaler or load_feature_scaler()
        features = extract_features_batch(windows, fs=target_rate)
        inputs = torch.tensor(scaler.transform(features), dtype=torch.float32)
    else:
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
    pred_class = class_names[pred_idx]
    confidence = float(mean_probs[pred_idx])

    window_preds = np.argmax(window_probs, axis=1)
    window_agreement = float(np.mean(window_preds == pred_idx))
    sorted_probs = np.sort(mean_probs)[::-1]
    margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else confidence

    return {
        "model_name": model_name,
        "predicted_class": pred_class,
        "predicted_index": pred_idx,
        "confidence": confidence,
        "probability_margin": margin,
        "window_agreement": window_agreement,
        "num_windows": int(len(windows)),
        "class_probabilities": {
            name: float(mean_probs[i]) for i, name in enumerate(class_names)
        },
        "window_probabilities": window_probs,
        "resampled_signal": norm_signal,
        "target_sampling_rate": target_rate,
    }


def predict_cwru_recording(
    recording_id: int,
    checkpoint_path: Path | str,
    channel: str = SIGNAL_CHANNEL,
    data_dir: Path | str = RAW_DATA_DIR,
) -> dict[str, Any]:
    """Convenience wrapper to run inference on one of the 40 CWRU recordings."""
    from src.data.labeling import build_recording_label_map

    label_map = build_recording_label_map()
    if int(recording_id) not in label_map:
        raise KeyError(f"Unknown CWRU recording ID: {recording_id}")

    rec_meta = label_map[int(recording_id)]
    raw_sig = get_channel_signal(recording_id, channel=channel, data_dir=data_dir)
    result = predict_signal(
        raw_signal=raw_sig,
        original_sampling_rate=rec_meta["original_sampling_frequency"],
        checkpoint_path=checkpoint_path,
    )
    result["recording_id"] = int(recording_id)
    result["true_class"] = rec_meta["class_label"]
    result["original_sampling_frequency"] = rec_meta["original_sampling_frequency"]
    return result
