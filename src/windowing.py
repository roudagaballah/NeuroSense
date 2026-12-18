"""Configurable signal windowing and windowed dataset generation."""

from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from config.params import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    PROCESSED_DATA_DIR,
    TARGET_SAMPLING_RATE,
    WINDOWED_DATASET_DIR,
    WINDOW_OVERLAP,
    WINDOW_SIZE,
    WINDOW_STRIDE,
)
from src.data.splitting import verify_no_recording_leakage


def generate_signal_windows(
    signal: np.ndarray,
    window_size: int = WINDOW_SIZE,
    stride: int = WINDOW_STRIDE,
) -> np.ndarray:
    """Slice a 1D signal into fixed-length overlapping windows.

    Incomplete trailing samples shorter than ``window_size`` are dropped.
    """
    sig = np.asarray(signal, dtype=np.float32).squeeze()
    if sig.ndim != 1:
        raise ValueError(f"Expected 1D signal, got shape {sig.shape}.")
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive integers.")
    if sig.size < window_size:
        raise ValueError(
            f"Signal length ({sig.size}) is shorter than window_size ({window_size})."
        )

    starts = range(0, sig.size - window_size + 1, stride)
    windows = np.stack([sig[s : s + window_size] for s in starts]).astype(np.float32)
    return windows


def create_windows_for_split(
    signals_dict: dict[int, np.ndarray],
    metadata_df: pd.DataFrame,
    split_name: str,
    window_size: int = WINDOW_SIZE,
    stride: int = WINDOW_STRIDE,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Generate windows, integer labels, and traceable metadata for one split."""
    label_map = metadata_df.set_index("recording_id")["class_label"]
    if not label_map.index.is_unique:
        raise ValueError("Recording IDs in metadata_df must be unique.")

    all_windows: list[np.ndarray] = []
    records: list[dict[str, Any]] = []

    for recording_id in sorted(signals_dict.keys()):
        if recording_id not in label_map.index:
            raise KeyError(f"Recording {recording_id} missing from {split_name} metadata.")

        class_label = str(label_map.loc[recording_id])
        if class_label not in CLASS_TO_INDEX:
            raise ValueError(f"Unexpected class label '{class_label}' for recording {recording_id}.")

        windows = generate_signal_windows(
            signals_dict[recording_id],
            window_size=window_size,
            stride=stride,
        )
        all_windows.append(windows)

        for win_idx in range(windows.shape[0]):
            start_sample = win_idx * stride
            records.append({
                "recording_id": int(recording_id),
                "window_index": int(win_idx),
                "start_sample": int(start_sample),
                "end_sample": int(start_sample + window_size),
                "split": split_name,
                "class_label": class_label,
                "class_id": int(CLASS_TO_INDEX[class_label]),
            })

    if not all_windows:
        raise ValueError(f"No windows generated for split '{split_name}'.")

    X = np.concatenate(all_windows, axis=0).astype(np.float32)
    meta_df = pd.DataFrame(records)
    y = meta_df["class_id"].to_numpy(dtype=np.int64)
    return X, y, meta_df


def verify_windowed_splits(
    X_train: np.ndarray,
    y_train: np.ndarray,
    meta_train: pd.DataFrame,
    X_val: np.ndarray,
    y_val: np.ndarray,
    meta_val: pd.DataFrame,
    X_test: np.ndarray,
    y_test: np.ndarray,
    meta_test: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    stride: int = WINDOW_STRIDE,
) -> None:
    """Validate array shapes, finiteness, label alignment, and zero leakage."""
    for name, X, y, meta in [
        ("Train", X_train, y_train, meta_train),
        ("Validation", X_val, y_val, meta_val),
        ("Test", X_test, y_test, meta_test),
    ]:
        if X.ndim != 2 or X.shape[1] != window_size:
            raise AssertionError(f"{name} X shape mismatch: {X.shape}, expected (*, {window_size})")
        if not np.isfinite(X).all():
            raise AssertionError(f"Non-finite values in {name} windows.")
        if len(X) != len(y) or len(X) != len(meta):
            raise AssertionError(f"Length mismatch in {name}: X={len(X)}, y={len(y)}, meta={len(meta)}")
        if not (meta["end_sample"] - meta["start_sample"]).eq(window_size).all():
            raise AssertionError(f"Invalid window span in {name} metadata.")
        if not (meta["start_sample"] % stride == 0).all():
            raise AssertionError(f"Invalid window stride alignment in {name} metadata.")
        if set(meta["class_label"]) != set(CLASS_NAMES):
            raise AssertionError(f"Missing classes in {name}: {set(CLASS_NAMES) - set(meta['class_label'])}")

    verify_no_recording_leakage(
        train_ids=meta_train["recording_id"].unique().tolist(),
        val_ids=meta_val["recording_id"].unique().tolist(),
        test_ids=meta_test["recording_id"].unique().tolist(),
    )


def build_and_save_windowed_dataset(
    bundle_path: Path | str = PROCESSED_DATA_DIR / "preprocessing_bundle.pkl",
    output_dir: Path | str = WINDOWED_DATASET_DIR,
    window_size: int = WINDOW_SIZE,
    overlap: float = WINDOW_OVERLAP,
) -> dict[str, Any]:
    """Generate windowed train/val/test arrays from the preprocessing bundle and save."""
    stride = int(round(window_size * (1.0 - overlap)))
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    X_train, y_train, meta_train = create_windows_for_split(
        bundle["normalized_train_signals"],
        bundle["train_metadata"],
        "Train",
        window_size=window_size,
        stride=stride,
    )
    X_val, y_val, meta_val = create_windows_for_split(
        bundle["normalized_val_signals"],
        bundle["val_metadata"],
        "Validation",
        window_size=window_size,
        stride=stride,
    )
    X_test, y_test, meta_test = create_windows_for_split(
        bundle["normalized_test_signals"],
        bundle["test_metadata"],
        "Test",
        window_size=window_size,
        stride=stride,
    )

    verify_windowed_splits(
        X_train, y_train, meta_train,
        X_val, y_val, meta_val,
        X_test, y_test, meta_test,
        window_size=window_size,
        stride=stride,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "X_val.npy", X_val)
    np.save(out_dir / "X_test.npy", X_test)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "y_val.npy", y_val)
    np.save(out_dir / "y_test.npy", y_test)

    meta_train.to_csv(out_dir / "train_window_metadata.csv", index=False)
    meta_val.to_csv(out_dir / "val_window_metadata.csv", index=False)
    meta_test.to_csv(out_dir / "test_window_metadata.csv", index=False)

    all_meta = pd.concat([meta_train, meta_val, meta_test], ignore_index=True)
    all_meta.to_csv(out_dir / "all_window_metadata.csv", index=False)

    from src.utils.io import save_json
    save_json(
        {
            "sampling_rate": int(bundle.get("target_sampling_rate", TARGET_SAMPLING_RATE)),
            "window_size": int(window_size),
            "overlap": float(overlap),
            "stride": int(stride),
            "train_shape": list(X_train.shape),
            "val_shape": list(X_val.shape),
            "test_shape": list(X_test.shape),
            "output_dir": str(out_dir.resolve()),
        },
        out_dir / "windowing_config.json",
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "meta_train": meta_train,
        "X_val": X_val,
        "y_val": y_val,
        "meta_val": meta_val,
        "X_test": X_test,
        "y_test": y_test,
        "meta_test": meta_test,
        "output_dir": out_dir,
    }


def load_windowed_dataset(
    dataset_dir: Path | str = WINDOWED_DATASET_DIR,
) -> dict[str, Any]:
    """Load saved windowed arrays and metadata from ``dataset_dir``."""
    d = Path(dataset_dir)
    result: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        X = np.load(d / f"X_{split}.npy").astype(np.float32)
        meta = pd.read_csv(d / f"{split}_window_metadata.csv")
        y_path = d / f"y_{split}.npy"
        if y_path.exists():
            y = np.load(y_path).astype(np.int64)
        else:
            y = meta["class_label"].map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
        result[f"X_{split}"] = X
        result[f"y_{split}"] = y
        result[f"meta_{split}"] = meta
    return result


if __name__ == "__main__":
    data = build_and_save_windowed_dataset()
    print(
        "Saved windowed dataset to:", data["output_dir"],
        "| Train:", data["X_train"].shape,
        "| Val:", data["X_val"].shape,
        "| Test:", data["X_test"].shape,
    )
