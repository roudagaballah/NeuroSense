"""Unified model registry for all NeuroSense bearing fault classifiers."""

from typing import Any

import torch.nn as nn

from config.params import MODEL_CONFIGS, MODEL_NAMES, NUM_CLASSES
from src.models.ann import BearingANN
from src.models.cnn import MultiScaleCNN, ResNet1D, SimpleCNN, WDCNN, CNN1D
from src.models.cnn_lstm import CNNLSTM
from src.models.gru import GRUClassifier
from src.models.lstm import LSTMClassifier
from src.models.rnn import SimpleRNNClassifier

MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "ann": BearingANN,
    "cnn1d": CNN1D,
    "rnn": SimpleRNNClassifier,
    "lstm": LSTMClassifier,
    "gru": GRUClassifier,
    "cnn_lstm": CNNLSTM,
    "simple_cnn": SimpleCNN,
    "wdcnn": WDCNN,
    "multiscale_cnn": MultiScaleCNN,
    "resnet1d": ResNet1D,
}


def list_models(primary_only: bool = True) -> tuple[str, ...]:
    """Return available model names."""
    if primary_only:
        return MODEL_NAMES
    return tuple(MODEL_CLASSES.keys())


def build_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    **overrides: Any,
) -> nn.Module:
    """Instantiate a model by name using centralized defaults plus optional overrides."""
    key = model_name.lower().strip()
    if key not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: {list(MODEL_CLASSES.keys())}"
        )

    defaults = dict(MODEL_CONFIGS.get(key, {}))
    defaults.update(overrides)
    defaults["num_classes"] = num_classes
    return MODEL_CLASSES[key](**defaults)


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count for any PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
