
from math import gcd
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

from config.params import (
    APPLY_FILTERING,
    EXPECTED_RECORDINGS,
    EXPECTED_RPM_VALUES,
    HOLDOUT_FAULT_DIAMETER,
    HOLDOUT_NORMAL_RECORDING_ID,
    LOAD_LEVELS_HP,
    LOO_LOAD_FOLDS,
    METADATA_DIR,
    NORMALIZATION_EPS,
    NORMALIZATION_METHOD,
    NORMALIZATION_PROTOCOL,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SAMPLING_RATES,
    SELECTION_CV_N_SPLITS,
    SIGNAL_CHANNEL,
    SPLIT_COUNTS,
    SPLITS_DIR,
    TARGET_SAMPLING_RATE,
    CV_N_SPLITS,
)

from src.data.splitting import (
    create_condition_group_folds,
    create_condition_group_holdout_split,
    create_leave_one_load_out_folds,
    create_stratified_group_folds,
    save_condition_split_assignments,
)
from src.data_loader import get_channel_signal, get_rpm
from src.metadata import build_metadata
from src.normalization import (
    fit_global_zscore,
    normalize_signal,
    normalize_signals_by_protocol,
)
from src.utils.io import save_json

ANTI_ALIAS_CUTOFF_FRACTION = 0.45
EXPECTED_LOAD_RPMS = {0: 1796.0, 1: 1772.0, 2: 1749.0, 3: 1724.0}
RPM_TOLERANCE = 12.0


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


def apply_consistent_bandlimit(
    signal: np.ndarray,
    target_rate: int = TARGET_SAMPLING_RATE,
    cutoff_fraction: float = ANTI_ALIAS_CUTOFF_FRACTION,
) -> np.ndarray:
    """Apply the same zero-phase anti-alias low-pass filter to every recording.

    Resampling 48 kHz -> 12 kHz via ``resample_poly`` already applies an
    anti-alias FIR filter, while 12 kHz recordings bypass resampling. Applying
    one shared band-limit at ``cutoff_fraction * target_rate`` to all recordings
    removes that class-dependent acquisition-path difference.
    """
    cutoff_hz = float(cutoff_fraction) * float(target_rate)
    nyquist = float(target_rate) / 2.0
    if not (0 < cutoff_hz < nyquist):
        raise ValueError(f"Invalid anti-alias cutoff {cutoff_hz} Hz for fs={target_rate} Hz.")
    sos = butter(4, cutoff_hz / nyquist, btype="low", output="sos")
    return sosfiltfilt(sos, np.asarray(signal, dtype=np.float64))


def validate_recording_sampling_rates(
    metadata: pd.DataFrame,
    cleaned_signals: dict[int, np.ndarray],
    data_dir: Path | str = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Validate each recording's sampling rate, duration, and RPM/load consistency.

    CWRU MAT files do not store an explicit sampling-rate variable, so the
    expected rate per recording is cross-checked against its acquisition class,
    duration plausibility, and (when present) RPM-to-load correspondence.
    """
    rows: list[dict[str, Any]] = []
    for row in metadata.itertuples(index=False):
        rid = int(row.recording_id)
        class_name = str(row.class_label)
        expected_rate = get_original_sampling_rate(class_name)
        n_samples = int(cleaned_signals[rid].size)
        duration_s = n_samples / expected_rate
        rpm = get_rpm(rid, data_dir)
        expected_rpm = EXPECTED_LOAD_RPMS.get(int(row.load_hp))
        rpm_ok = bool(np.isnan(rpm)) or (
            expected_rpm is not None and abs(float(rpm) - expected_rpm) <= RPM_TOLERANCE
        )
        duration_ok = 4.0 <= duration_s <= 12.0
        rows.append({
            "recording_id": rid,
            "class_label": class_name,
            "original_sampling_frequency": expected_rate,
            "signal_length": n_samples,
            "duration_seconds": round(duration_s, 4),
            "rpm": float(rpm) if not np.isnan(rpm) else None,
            "load_hp": int(row.load_hp),
            "duration_ok": duration_ok,
            "rpm_load_consistent": rpm_ok,
        })
    report = pd.DataFrame(rows)
    bad = report[(~report["duration_ok"]) | (~report["rpm_load_consistent"])]
    if not bad.empty:
        raise ValueError(f"Per-recording sampling/RPM validation failed:\n{bad.to_string(index=False)}")
    if len(report) != EXPECTED_RECORDINGS:
        raise ValueError(f"Expected {EXPECTED_RECORDINGS} validated recordings, got {len(report)}.")
    return report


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


def preprocess_single_signal(
    signal,
    original_rate,
    mean,
    std,
    target_rate=TARGET_SAMPLING_RATE,
    protocol: str = "global_zscore",
    apply_filtering: bool = False,
):
    """Apply the exact training preprocessing pipeline to a single inference signal."""
    cleaned = clean_signal(signal)
    resampled = resample_to_rate(cleaned, original_rate=original_rate, target_rate=target_rate)
    if apply_filtering:
        resampled = apply_consistent_bandlimit(resampled, target_rate=target_rate)
    return normalize_signal(resampled, protocol=protocol, mean=mean, std=std)


def normalize_signals(
    resampled_signals,
    train_metadata,
    val_metadata,
    test_metadata,
    protocol: str = "global_zscore",
):
    """Fit global z-score on training recordings only and normalize all splits."""
    if NORMALIZATION_METHOD != "zscore":
        raise ValueError("Unsupported normalization method.")
    return normalize_signals_by_protocol(
        resampled_signals, train_metadata, val_metadata, test_metadata, protocol=protocol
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

    # Recording and physical-condition split verification
    from src.data.splitting import verify_no_condition_leakage, verify_split_class_representation
    train_ids = set(int(x) for x in train_metadata["recording_id"])
    val_ids = set(int(x) for x in val_metadata["recording_id"])
    test_ids = set(int(x) for x in test_metadata["recording_id"])
    verify_no_condition_leakage(train_ids, val_ids, test_ids, metadata=metadata)
    combined = pd.concat([
        train_metadata.assign(split="train"),
        val_metadata.assign(split="val"),
        test_metadata.assign(split="test"),
    ], ignore_index=True)
    assert set(train_ids | val_ids | test_ids) == set(int(x) for x in metadata["recording_id"])
    verify_split_class_representation(combined, "split")
    # Every split must retain all four classes (condition-grouped generalization protocol)
    for split_name in ("train", "val", "test"):
        assert set(combined.loc[combined["split"] == split_name, "class_label"]) == set(SPLIT_COUNTS.keys())

    print("Recording & Condition Split Verification: Passed")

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

def run_preprocessing(protocol: str = NORMALIZATION_PROTOCOL):
    """Run the corrected, condition-grouped preprocessing pipeline."""

    print("=" * 55)
    print("Starting NeuroSense Preprocessing Pipeline (corrected)")
    print("=" * 55)

    if SIGNAL_CHANNEL != "DE":
        raise ValueError("This pipeline currently expects the DE channel.")

    metadata = build_metadata(data_dir=RAW_DATA_DIR)
    if len(metadata) != EXPECTED_RECORDINGS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDINGS} recordings, but found {len(metadata)}."
        )
    print(f"\nTotal Recordings: {len(metadata)}")

    cleaned_signals: dict[int, np.ndarray] = {}
    for recording_id in metadata["recording_id"]:
        raw_signal = get_channel_signal(recording_id, SIGNAL_CHANNEL, RAW_DATA_DIR)
        cleaned_signals[int(recording_id)] = clean_signal(raw_signal)
    print("Signal Cleaning: Completed")

    rate_report = validate_recording_sampling_rates(metadata, cleaned_signals, RAW_DATA_DIR)
    rate_report.to_csv(METADATA_DIR / "sampling_rate_validation.csv", index=False)
    print("Per-Recording Sampling Rate / RPM Validation: Passed")

    recording_classes = metadata.set_index("recording_id")["class_label"]
    resampled_signals: dict[int, np.ndarray] = {}
    for recording_id, signal in cleaned_signals.items():
        class_name = recording_classes.loc[recording_id]
        resampled = resample_signal(signal, class_name)
        if APPLY_FILTERING:
            resampled = apply_consistent_bandlimit(resampled, target_rate=TARGET_SAMPLING_RATE)
        resampled_signals[int(recording_id)] = resampled
    print(f"Resampling + Consistent Band-limit ({APPLY_FILTERING}): Completed ({TARGET_SAMPLING_RATE} Hz)")

    train_metadata, val_metadata, test_metadata = create_condition_group_holdout_split(metadata)
    print("\nCondition-Grouped Holdout Split:")
    print("Training:", len(train_metadata), "| Validation:", len(val_metadata), "| Untouched Test:", len(test_metadata))
    print("Untouched Test Recordings:", sorted(int(x) for x in test_metadata["recording_id"]))

    (
        normalized_train,
        normalized_val,
        normalized_test,
        normalization_mean,
        normalization_std,
    ) = normalize_signals_by_protocol(
        resampled_signals, train_metadata, val_metadata, test_metadata, protocol=protocol
    )
    print(f"\nNormalization: {protocol} ({NORMALIZATION_METHOD})")
    print("Training Mean:", normalization_mean, "| Training Std:", normalization_std)

    verify_preprocessing(
        metadata, train_metadata, val_metadata, test_metadata,
        cleaned_signals, resampled_signals,
        normalized_train, normalized_val, normalized_test,
        normalization_mean, normalization_std,
    )

    output_dir = Path(PROCESSED_DATA_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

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
        "normalization_protocol": protocol,
        "apply_filtering": bool(APPLY_FILTERING),
        "anti_alias_cutoff_hz": ANTI_ALIAS_CUTOFF_FRACTION * TARGET_SAMPLING_RATE if APPLY_FILTERING else None,
        "target_sampling_rate": TARGET_SAMPLING_RATE,
        "signal_channel": SIGNAL_CHANNEL,
        "random_seed": RANDOM_SEED,
    }
    output_path = output_dir / "preprocessing_bundle.pkl"
    with open(output_path, "wb") as file:
        pickle.dump(bundle, file, protocol=pickle.HIGHEST_PROTOCOL)

    for name, df in [
        ("metadata.csv", metadata),
        ("train_metadata.csv", train_metadata),
        ("val_metadata.csv", val_metadata),
        ("test_metadata.csv", test_metadata),
    ]:
        df.to_csv(output_dir / name, index=False)

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(METADATA_DIR / "metadata.csv", index=False)

    # Primary CV folds are strictly inside the 27-recording selection pool.
    selection_pool = pd.concat([train_metadata, val_metadata], ignore_index=True)
    cv_folds_df = create_condition_group_folds(
        selection_pool, n_splits=SELECTION_CV_N_SPLITS, seed=RANDOM_SEED
    )
    # Complementary 3-fold all-40 grouping (never used for final model selection).
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    create_condition_group_folds(metadata, n_splits=CV_N_SPLITS, seed=RANDOM_SEED).to_csv(
        SPLITS_DIR / "condition_group_cv_folds_all40_complementary.csv", index=False
    )
    load_folds_df = create_leave_one_load_out_folds(metadata)
    save_condition_split_assignments(
        train_metadata, val_metadata, test_metadata,
        cv_folds_df=cv_folds_df,
        load_folds_df=load_folds_df,
        output_dir=SPLITS_DIR,
    )

    save_json(
        {
            "normalization_method": NORMALIZATION_METHOD,
            "normalization_protocol": protocol,
            "normalization_mean": float(normalization_mean),
            "normalization_std": float(normalization_std),
            "target_sampling_rate": int(TARGET_SAMPLING_RATE),
            "signal_channel": SIGNAL_CHANNEL,
            "apply_filtering": bool(APPLY_FILTERING),
            "anti_alias_cutoff_hz": bundle["anti_alias_cutoff_hz"],
            "random_seed": int(RANDOM_SEED),
            "cv_n_splits": int(CV_N_SPLITS),
            "selection_cv_n_splits": int(SELECTION_CV_N_SPLITS),
            "holdout_fault_diameter": float(HOLDOUT_FAULT_DIAMETER),
            "holdout_normal_recording_id": int(HOLDOUT_NORMAL_RECORDING_ID),
            "loo_load_folds": int(LOO_LOAD_FOLDS),
            "splitting_methodology": "condition_group_holdout_(class_label,fault_diameter); Normal per-recording group",
            "train_recordings": sorted(int(x) for x in train_metadata["recording_id"]),
            "val_recordings": sorted(int(x) for x in val_metadata["recording_id"]),
            "test_recordings": sorted(int(x) for x in test_metadata["recording_id"]),
        },
        output_dir / "preprocessing_config.json",
    )

    print("\nSaved preprocessing bundle to:", output_path)
    print("Preprocessing Pipeline Completed Successfully.")
    return bundle


# ============================================================
# 7. Script Entry Point
# ============================================================

if __name__ == "__main__":
    run_preprocessing()

