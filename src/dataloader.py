"""DataLoader builders and class-imbalance helpers."""

import numpy as np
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


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset | None = None,
    batch_size: int = int(TRAINING_CONFIG["batch_size"]),
    seed: int = RANDOM_SEED,
    use_weighted_sampler: bool = False,
    train_labels: np.ndarray | None = None,
) -> dict[str, DataLoader]:
    """Build reproducible DataLoaders for train, val, and optional test splits."""
    generator = torch.Generator().manual_seed(seed)

    if use_weighted_sampler:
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
