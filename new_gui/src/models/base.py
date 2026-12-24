"""Base class and inspection helpers for NeuroSense PyTorch models."""

from typing import Any

import torch
import torch.nn as nn


class BaseBearingModel(nn.Module):
    """Shared base class for custom NeuroSense bearing fault classifiers."""

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count total or trainable parameters in the model."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def model_size_kb(self) -> float:
        """Estimate serialized parameter + buffer memory footprint in KB."""
        total_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        total_bytes += sum(b.numel() * b.element_size() for b in self.buffers())
        return float(total_bytes / 1024.0)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Compute softmax class probabilities without gradient tracking."""
        self.eval()
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)

    def get_config(self) -> dict[str, Any]:
        """Return model hyperparameters if stored on the instance."""
        return getattr(self, "_config", {})
