
from math import gcd
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from config.params import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    METADATA_DIR,
    SPLITS_DIR,
    SIGNAL_CHANNEL,
    SAMPLING_RATES,
    TARGET_SAMPLING_RATE,
    RANDOM_SEED,
    SPLIT_COUNTS,
    CV_N_SPLITS,
    NORMALIZATION_METHOD,
    NORMALIZATION_EPS,
    EXPECTED_RECORDINGS,
)

from src.data.splitting import create_stratified_group_folds, save_split_assignments
from src.data_loader import get_channel_signal
from src.metadata import build_metadata


# ============================================================
# 1. Signal Cleaning
# ============================================================

def clean_signal(signal):
    """Clean invalid values while preserving signal length."""

    signal = np.asarray(signal, dtype=np.float64).squeeze()

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Signal must be a non-empty 1D array.")

    valid_mask = np.isfinite(signal)

    if not np.any(valid_mask):
        raise ValueError("Signal contains no valid samples.")

    if not np.all(valid_mask):
        indices = np.arange(signal.size)

        signal = np.interp(
            indices,
            indices[valid_mask],
            signal[valid_mask]
        )

    if not np.all(np.isfinite(signal)):
        raise ValueError("Invalid values remain after cleaning.")

    return signal


# ============================================================
# 2. Signal Resampling
# ============================================================

def get_original_sampling_rate(class_name):
    """Return the original sampling rate for a recording class."""

    if class_name == "Normal":
        return SAMPLING_RATES["normal"]

    if class_name in {"Ball", "Inner_Race", "Outer_Race"}:
        return SAMPLING_RATES["fault"]

    raise ValueError(f"Unknown class name: {class_name}")


def resample_to_rate(signal, original_rate, target_rate=TARGET_SAMPLING_RATE):
    """Resample a 1D signal from ``original_rate`` to ``target_rate`` using polyphase filtering."""
    original_rate = int(original_rate)
    target_rate = int(target_rate)
    if original_rate <= 0 or target_rate <= 0:
        raise ValueError("Sampling rates must be positive integers.")

    if original_rate == target_rate:
        return np.asarray(signal, dtype=np.float64).copy()

    divisor = gcd(original_rate, target_rate)
    up = target_rate // divisor
    down = original_rate // divisor
    return resample_poly(np.asarray(signal, dtype=np.float64), up=up, down=down)


def resample_signal(signal, class_name):
    """Resample a signal to the target sampling rate."""
    original_rate = get_original_sampling_rate(class_name)
    return resample_to_rate(signal, original_rate=original_rate, target_rate=TARGET_SAMPLING_RATE)


# ============================================================
# 3. Recording-Level Data Split
# ============================================================

def split_metadata(metadata):
    """Split recordings by class using the configured counts."""

    rng = np.random.default_rng(RANDOM_SEED)

    train_ids = []
    val_ids = []
    test_ids = []

    for class_name, group in metadata.groupby("class_label"):

        if class_name not in SPLIT_COUNTS:
            raise ValueError(
                f"Missing split configuration for {class_name}"
            )

        recording_ids = group["recording_id"].to_numpy().copy()
        counts = SPLIT_COUNTS[class_name]

        if set(counts) != {"train", "val", "test"}:
            raise ValueError(
                f"Invalid split configuration for {class_name}"
            )

        if sum(counts.values()) != len(recording_ids):
            raise ValueError(
                f"Split counts do not match recordings in {class_name}"
            )

        rng.shuffle(recording_ids)

        train_end = counts["train"]
        val_end = train_end + counts["val"]

        train_ids.extend(recording_ids[:train_end])
        val_ids.extend(recording_ids[train_end:val_end])
        test_ids.extend(recording_ids[val_end:])

    all_ids = train_ids + val_ids + test_ids

    if len(all_ids) != len(metadata):
        raise ValueError("Incorrect number of assigned recordings.")

    if len(set(all_ids)) != len(metadata):
        raise ValueError("Recording overlap detected.")

    train_metadata = metadata[
        metadata["recording_id"].isin(train_ids)
    ].copy()

    val_metadata = metadata[
        metadata["recording_id"].isin(val_ids)
    ].copy()

    test_metadata = metadata[
        metadata["recording_id"].isin(test_ids)
    ].copy()

    return train_metadata, val_metadata, test_metadata


# ============================================================
# 4. Z-score Normalization
# ============================================================

def fit_zscore_parameters(signals_dict):
    """Fit z-score mean and standard deviation on training signals only."""
    if not signals_dict:
        raise ValueError("Cannot fit normalization parameters on an empty signal dict.")

    train_samples = np.concatenate([np.asarray(sig, dtype=np.float64) for sig in signals_dict.values()])
    mean = float(np.mean(train_samples))
    std = float(np.std(train_samples))

    if not np.isfinite(mean):
        raise ValueError("Invalid training mean.")
    if not np.isfinite(std) or std < NORMALIZATION_EPS:
        raise ValueError("Training standard deviation is too small.")
    return mean, std


def apply_zscore(signal, mean, std):
    """Apply previously fitted z-score normalization to a single signal."""
    if std < NORMALIZATION_EPS:
        raise ValueError("Normalization standard deviation must be >= NORMALIZATION_EPS.")
    return (np.asarray(signal, dtype=np.float64) - float(mean)) / float(std)


def preprocess_single_signal(signal, original_rate, mean, std, target_rate=TARGET_SAMPLING_RATE):
    """Apply the exact training preprocessing pipeline to a single inference signal."""
    cleaned = clean_signal(signal)
    resampled = resample_to_rate(cleaned, original_rate=original_rate, target_rate=target_rate)
    return apply_zscore(resampled, mean=mean, std=std)


def normalize_signals(
    resampled_signals,
    train_metadata,
    val_metadata,
    test_metadata
):
    """Fit normalization on Training recordings only."""

    if NORMALIZATION_METHOD != "zscore":
        raise ValueError("Unsupported normalization method.")

    train_subset = {
        recording_id: resampled_signals[recording_id]
        for recording_id in train_metadata["recording_id"]
    }
    normalization_mean, normalization_std = fit_zscore_parameters(train_subset)

    def normalize_subset(subset_metadata):
        return {
            recording_id: apply_zscore(
                resampled_signals[recording_id],
                normalization_mean,
                normalization_std,
            )
            for recording_id in subset_metadata["recording_id"]
        }

    normalized_train = normalize_subset(train_metadata)
    normalized_val = normalize_subset(val_metadata)
    normalized_test = normalize_subset(test_metadata)

    return (
        normalized_train,
        normalized_val,
        normalized_test,
        normalization_mean,
        normalization_std
    )


# ============================================================
# 5. Data Leakage and Quality Verification
# ============================================================

def verify_preprocessing(
    metadata,
    train_metadata,
    val_metadata,
    test_metadata,
    cleaned_signals,
    resampled_signals,
    normalized_train,
    normalized_val,
    normalized_test,
    normalization_mean,
    normalization_std
):
    """Verify splitting, resampling, and normalization."""

    # Recording split verification
    train_ids = set(train_metadata["recording_id"])
    val_ids = set(val_metadata["recording_id"])
    test_ids = set(test_metadata["recording_id"])

    assert not train_ids.intersection(val_ids)
    assert not train_ids.intersection(test_ids)
    assert not val_ids.intersection(test_ids)

    all_ids = train_ids | val_ids | test_ids

    assert all_ids == set(metadata["recording_id"])

    assert len(train_metadata) == 28
    assert len(val_metadata) == 6
    assert len(test_metadata) == 6

    # Per-class split verification
    for class_name, counts in SPLIT_COUNTS.items():

        assert (
            len(train_metadata[
                train_metadata["class_label"] == class_name
            ]) == counts["train"]
        )

        assert (
            len(val_metadata[
                val_metadata["class_label"] == class_name
            ]) == counts["val"]
        )

        assert (
            len(test_metadata[
                test_metadata["class_label"] == class_name
            ]) == counts["test"]
        )

    print("Recording Split Verification: Passed")

    # Cleaning verification
    assert len(cleaned_signals) == len(metadata)

    assert all(
        signal.ndim == 1 and
        signal.size > 0 and
        np.all(np.isfinite(signal))
        for signal in cleaned_signals.values()
    )

    print("Cleaning Verification: Passed")

    # Resampling verification
    assert len(resampled_signals) == len(metadata)

    for row in metadata.itertuples():

        recording_id = row.recording_id
        class_name = row.class_label

        original_length = cleaned_signals[recording_id].size
        resampled_length = resampled_signals[recording_id].size

        original_rate = get_original_sampling_rate(class_name)

        expected_length = int(
            np.ceil(
                original_length *
                TARGET_SAMPLING_RATE /
                original_rate
            )
        )

        assert resampled_length == expected_length

        assert np.all(
            np.isfinite(resampled_signals[recording_id])
        )

    print("Resampling Verification: Passed")

    # Normalization statistics verification
    train_samples = np.concatenate([
        resampled_signals[recording_id]
        for recording_id in train_metadata["recording_id"]
    ])

    assert np.isclose(
        np.mean(train_samples),
        normalization_mean
    )

    assert np.isclose(
        np.std(train_samples),
        normalization_std
    )

    normalized_train_samples = np.concatenate(
        list(normalized_train.values())
    )

    assert np.isclose(
        np.mean(normalized_train_samples),
        0.0,
        atol=1e-6
    )

    assert np.isclose(
        np.std(normalized_train_samples),
        1.0,
        atol=1e-6
    )

    print("Normalization Statistics Verification: Passed")

    # Normalization coverage verification
    assert len(normalized_train) == len(train_metadata)
    assert len(normalized_val) == len(val_metadata)
    assert len(normalized_test) == len(test_metadata)

    print("Normalization Coverage Verification: Passed")

    # Invalid values verification
    all_normalized = [
        *normalized_train.values(),
        *normalized_val.values(),
        *normalized_test.values()
    ]

    assert all(
        np.all(np.isfinite(signal))
        for signal in all_normalized
    )

    print("Invalid Values Verification: Passed")
    print("\nAll Preprocessing Verification Checks Passed.")


# ============================================================
# 6. Main Preprocessing Pipeline
# ============================================================

def run_preprocessing():
    """Run the complete preprocessing pipeline."""

    print("=" * 55)
    print("Starting NeuroSense Preprocessing Pipeline")
    print("=" * 55)

    if SIGNAL_CHANNEL != "DE":
        raise ValueError(
            "This pipeline currently expects the DE channel."
        )

    # Build metadata
    metadata = build_metadata(data_dir=RAW_DATA_DIR)

    if len(metadata) != EXPECTED_RECORDINGS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDINGS} recordings, "
            f"but found {len(metadata)}."
        )

    print(f"\nTotal Recordings: {len(metadata)}")

    # Load and clean signals
    cleaned_signals = {}

    for recording_id in metadata["recording_id"]:

        raw_signal = get_channel_signal(
            recording_id,
            SIGNAL_CHANNEL,
            RAW_DATA_DIR
        )

        cleaned_signals[recording_id] = clean_signal(raw_signal)

    print("Signal Cleaning: Completed")

    # Resample signals
    recording_classes = metadata.set_index(
        "recording_id"
    )["class_label"]

    resampled_signals = {}

    for recording_id, signal in cleaned_signals.items():

        class_name = recording_classes.loc[recording_id]

        resampled_signals[recording_id] = resample_signal(
            signal,
            class_name
        )

    print(
        f"Resampling: Completed ({TARGET_SAMPLING_RATE} Hz)"
    )

    # Split metadata
    (
        train_metadata,
        val_metadata,
        test_metadata
    ) = split_metadata(metadata)

    print("\nRecording Split:")
    print("Training:", len(train_metadata))
    print("Validation:", len(val_metadata))
    print("Testing:", len(test_metadata))

    # Normalize signals
    (
        normalized_train,
        normalized_val,
        normalized_test,
        normalization_mean,
        normalization_std
    ) = normalize_signals(
        resampled_signals,
        train_metadata,
        val_metadata,
        test_metadata
    )

    print("\nNormalization:", NORMALIZATION_METHOD)
    print("Training Mean:", normalization_mean)
    print("Training Std:", normalization_std)

    # Verify preprocessing
    verify_preprocessing(
        metadata,
        train_metadata,
        val_metadata,
        test_metadata,
        cleaned_signals,
        resampled_signals,
        normalized_train,
        normalized_val,
        normalized_test,
        normalization_mean,
        normalization_std
    )

    # Prepare output directory
    output_dir = Path(PROCESSED_DATA_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save bundle
    bundle = {
        "metadata": metadata,
        "train_metadata": train_metadata,
        "val_metadata": val_metadata,
        "test_metadata": test_metadata,
        "cleaned_signals": cleaned_signals,
        "resampled_signals": resampled_signals,
        "normalized_train_signals": normalized_train,
        "normalized_val_signals": normalized_val,
        "normalized_test_signals": normalized_test,
        "normalization_mean": normalization_mean,
        "normalization_std": normalization_std,
        "target_sampling_rate": TARGET_SAMPLING_RATE,
        "signal_channel": SIGNAL_CHANNEL,
        "random_seed": RANDOM_SEED
    }

    output_path = output_dir / "preprocessing_bundle.pkl"

    with open(output_path, "wb") as file:
        pickle.dump(
            bundle,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    # Save metadata CSV files
    metadata.to_csv(
        output_dir / "metadata.csv",
        index=False
    )

    train_metadata.to_csv(
        output_dir / "train_metadata.csv",
        index=False
    )

    val_metadata.to_csv(
        output_dir / "val_metadata.csv",
        index=False
    )

    test_metadata.to_csv(
        output_dir / "test_metadata.csv",
        index=False
    )

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(METADATA_DIR / "metadata.csv", index=False)

    folds_df = create_stratified_group_folds(metadata, n_splits=CV_N_SPLITS, seed=RANDOM_SEED)
    save_split_assignments(
        train_metadata,
        val_metadata,
        test_metadata,
        folds_df=folds_df,
        output_dir=SPLITS_DIR,
    )

    from src.utils.io import save_json
    save_json(
        {
            "normalization_method": NORMALIZATION_METHOD,
            "normalization_mean": float(normalization_mean),
            "normalization_std": float(normalization_std),
            "target_sampling_rate": int(TARGET_SAMPLING_RATE),
            "signal_channel": SIGNAL_CHANNEL,
            "apply_filtering": False,
            "random_seed": int(RANDOM_SEED),
            "cv_n_splits": int(CV_N_SPLITS),
            "train_recordings": sorted(int(x) for x in train_metadata["recording_id"]),
            "val_recordings": sorted(int(x) for x in val_metadata["recording_id"]),
            "test_recordings": sorted(int(x) for x in test_metadata["recording_id"]),
        },
        output_dir / "preprocessing_config.json",
    )

    print("\nSaved preprocessing bundle to:")
    print(output_path)

    print("\nPreprocessing Pipeline Completed Successfully.")

    return bundle


# ============================================================
# 7. Script Entry Point
# ============================================================

if __name__ == "__main__":
    run_preprocessing()

