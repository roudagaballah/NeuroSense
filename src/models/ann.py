"""Custom Artificial Neural Network (ANN) for handcrafted vibration features."""

import torch
import torch.nn as nn

from config.params import FEATURE_NAMES, MODEL_CONFIGS, NUM_CLASSES
from src.models.base import BaseBearingModel


class BearingANN(BaseBearingModel):
    """Multi-layer perceptron for tabular time- and frequency-domain features.

    Input shape : ``(batch, num_features)``
    Output shape: ``(batch, num_classes)`` raw logits
    """

    def __init__(
        self,
        input_dim: int = len(FEATURE_NAMES),
        num_classes: int = NUM_CLASSES,
        hidden_dims: tuple[int, ...] = tuple(MODEL_CONFIGS["ann"]["hidden_dims"]),
        dropout: float = float(MODEL_CONFIGS["ann"]["dropout"]),
    ) -> None:
        super().__init__()
        self._config = {
            "input_dim": input_dim,
            "num_classes": num_classes,
            "hidden_dims": tuple(hidden_dims),
            "dropout": dropout,
        }

        layers: list[nn.Module] = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3 and x.shape[1] == 1:
            x = x.squeeze(1)
        return self.net(x)
