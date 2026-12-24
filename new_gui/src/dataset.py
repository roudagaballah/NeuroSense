"""PyTorch Dataset definitions for raw vibration windows and tabular features."""

from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset


class BearingWindowDataset(Dataset):
    """Dataset of 1D vibration windows returning ``((1, window_size), label)``."""

    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        signals_arr = np.asarray(signals, dtype=np.float32)
        labels_arr = np.asarray(labels, dtype=np.int64)

        if signals_arr.ndim != 2:
            raise ValueError(f"Expected 2D signals array (N, L), got {signals_arr.shape}.")
        if len(signals_arr) != len(labels_arr):
            raise ValueError("Signals and labels must have the same number of samples.")

        self.signals = torch.as_tensor(signals_arr, dtype=torch.float32)
        self.labels = torch.as_tensor(labels_arr, dtype=torch.long)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.signals)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.signals[index].unsqueeze(0)
        if self.transform is not None:
            x = self.transform(x)
        return x, self.labels[index]


class FeatureDataset(Dataset):
    """Dataset of extracted tabular features returning ``((num_features,), label)``."""

    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        feat_arr = np.asarray(features, dtype=np.float32)
        labels_arr = np.asarray(labels, dtype=np.int64)

        if feat_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix (N, D), got {feat_arr.shape}.")
        if len(feat_arr) != len(labels_arr):
            raise ValueError("Features and labels must have the same number of samples.")

        self.features = torch.as_tensor(feat_arr, dtype=torch.float32)
        self.labels = torch.as_tensor(labels_arr, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]
