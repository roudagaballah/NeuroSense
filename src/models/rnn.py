"""Custom Simple RNN classifier for 1D vibration windows."""

import torch
import torch.nn as nn

from config.params import MODEL_CONFIGS, NUM_CLASSES
from src.models.base import BaseBearingModel


def _window_to_patches(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert ``(B, 1, L)`` or ``(B, L)`` tensor into ``(B, T, patch_size)``."""
    if x.ndim == 3:
        if x.shape[1] != 1:
            raise ValueError(f"Expected 1 input channel, got shape {tuple(x.shape)}.")
        x = x.squeeze(1)
    elif x.ndim != 2:
        raise ValueError(f"Expected 2D or 3D input, got shape {tuple(x.shape)}.")

    batch_size, length = x.shape
    remainder = length % patch_size
    if remainder != 0:
        x = x[:, : length - remainder]
    seq_len = x.shape[1] // patch_size
    return x.view(batch_size, seq_len, patch_size)


class SimpleRNNClassifier(BaseBearingModel):
    """Custom Simple RNN operating over contiguous temporal patches.

    Patching converts a 1024-sample window into 64 tokens of 16 samples
    (~1.33 ms at 12 kHz) so vanilla RNN layers avoid severe gradient decay.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        patch_size: int = int(MODEL_CONFIGS["rnn"]["patch_size"]),
        hidden_size: int = int(MODEL_CONFIGS["rnn"]["hidden_size"]),
        num_layers: int = int(MODEL_CONFIGS["rnn"]["num_layers"]),
        bidirectional: bool = bool(MODEL_CONFIGS["rnn"]["bidirectional"]),
        dropout: float = float(MODEL_CONFIGS["rnn"]["dropout"]),
        nonlinearity: str = "tanh",
    ) -> None:
        super().__init__()
        self._config = {
            "num_classes": num_classes,
            "patch_size": patch_size,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "bidirectional": bidirectional,
            "dropout": dropout,
            "nonlinearity": nonlinearity,
        }
        self.patch_size = patch_size
        self.bidirectional = bidirectional

        self.rnn = nn.RNN(
            input_size=patch_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity=nonlinearity,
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
        out, _ = self.rnn(seq)
        pooled = out.mean(dim=1)
        return self.head(pooled)
