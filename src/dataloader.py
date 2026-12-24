"""DataLoader builders and class-imbalance helpers."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config.params import NUM_CLASSES, RANDOM_SEED, TRAINING_CONFIG


def compute_class_weights(
    labels: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights from training labels only."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    if np.any(counts == 0):
        raise ValueError(f"One or more classes have zero training samples: {counts.tolist()}")
    weights = counts.sum() / (num_classes * counts.astype(np.float64))
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(labels: np.ndarray) -> WeightedRandomSampler:
    """Create a per-sample WeightedRandomSampler for imbalanced training sets."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    class_weights = compute_class_weights(labels_arr).numpy()
    sample_weights = torch.as_tensor(class_weights[labels_arr], dtype=torch.double)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def compute_recording_balanced_weights(
    recording_ids: np.ndarray | pd.Series,
    labels: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Compute per-window weights so each class and each recording contributes equally.

    A recording with ``n_r`` windows belonging to class ``c`` (which has ``R_c``
    recordings in the training partition) receives per-window weight
    ``N_total / (num_classes * R_c * n_r)``. The total weight of every class is
    equal, and every recording within a class contributes equal total weight
    regardless of its duration. Weights sum to ``N_total`` (mean = 1).
    """
    rec_arr = np.asarray(recording_ids)
    y_arr = np.asarray(labels, dtype=np.int64)
    if len(rec_arr) != len(y_arr):
        raise ValueError("recording_ids and labels must have the same length.")
    if len(y_arr) == 0:
        raise ValueError("Cannot compute weights on an empty training partition.")

    unique_recs, rec_inv = np.unique(rec_arr, return_inverse=True)
    rec_label = np.full(len(unique_recs), -1, dtype=np.int64)
    np.maximum.at(rec_label, rec_inv, y_arr)
    if np.any(rec_label < 0):
        raise ValueError("Some recordings have inconsistent labels.")

    rec_counts = np.bincount(rec_inv).astype(np.float64)
    recordings_per_class = np.bincount(rec_label, minlength=num_classes).astype(np.float64)
    if np.any(recordings_per_class == 0):
        raise ValueError(f"Some classes have zero training recordings: {recordings_per_class.tolist()}")

    n_total = float(len(y_arr))
    weights = n_total / (num_classes * recordings_per_class[rec_label[rec_inv]] * rec_counts[rec_inv])
    return weights.astype(np.float32)


def make_recording_balanced_sampler(
    recording_ids: np.ndarray | pd.Series,
    labels: np.ndarray,
    num_samples: int | None = None,
) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler with recording-balanced per-window weights."""
    weights = compute_recording_balanced_weights(recording_ids, labels)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights) if num_samples is None else num_samples,
        replacement=True,
    )


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset | None = None,
    batch_size: int = int(TRAINING_CONFIG["batch_size"]),
    seed: int = RANDOM_SEED,
    use_weighted_sampler: bool = False,
    train_labels: np.ndarray | None = None,
    use_recording_balanced_sampler: bool = False,
    train_recording_ids: np.ndarray | pd.Series | None = None,
) -> dict[str, DataLoader]:
    """Build reproducible DataLoaders for train, val, and optional test splits."""
    generator = torch.Generator().manual_seed(seed)

    if use_recording_balanced_sampler:
        if train_labels is None or train_recording_ids is None:
            raise ValueError(
                "train_labels and train_recording_ids are required for recording-balanced sampling."
            )
        sampler = make_recording_balanced_sampler(train_recording_ids, train_labels)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=False,
        )
    elif use_weighted_sampler:
        if train_labels is None:
            raise ValueError("train_labels must be provided when use_weighted_sampler=True.")
        sampler = make_weighted_sampler(train_labels)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=False,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            drop_last=False,
        )

    loaders: dict[str, DataLoader] = {
        "train": train_loader,
        "val": DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False),
    }

    if test_dataset is not None:
        loaders["test"] = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, drop_last=False
        )

    return loaders
