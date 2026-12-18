"""Custom LSTM classifier for 1D vibration windows."""

import torch
import torch.nn as nn

from config.params import MODEL_CONFIGS, NUM_CLASSES
from src.models.base import BaseBearingModel
from src.models.rnn import _window_to_patches


class LSTMClassifier(BaseBearingModel):
    """Custom multi-layer (optionally bidirectional) LSTM over signal patches."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        patch_size: int = int(MODEL_CONFIGS["lstm"]["patch_size"]),
        hidden_size: int = int(MODEL_CONFIGS["lstm"]["hidden_size"]),
        num_layers: int = int(MODEL_CONFIGS["lstm"]["num_layers"]),
        bidirectional: bool = bool(MODEL_CONFIGS["lstm"]["bidirectional"]),
        dropout: float = float(MODEL_CONFIGS["lstm"]["dropout"]),
    ) -> None:
        super().__init__()
        self._config = {
            "num_classes": num_classes,
            "patch_size": patch_size,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "bidirectional": bidirectional,
            "dropout": dropout,
        }
        self.patch_size = patch_size
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=patch_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        feat_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = _window_to_patches(x, self.patch_size)
        out, _ = self.lstm(seq)
        pooled = out.mean(dim=1)
        return self.head(pooled)
