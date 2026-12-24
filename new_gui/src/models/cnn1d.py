"""1D Convolutional Neural Network wrappers exporting custom CNN architectures."""

from src.models.cnn import (
    CNN1D,
    ConvBlock,
    Head,
    MODEL_REGISTRY as CNN_MODEL_REGISTRY,
    MultiScaleCNN,
    ResNet1D,
    ResidualBlock,
    SimpleCNN,
    WDCNN,
    count_parameters,
    get_cnn_model,
)

__all__ = [
    "CNN1D",
    "CNN_MODEL_REGISTRY",
    "ConvBlock",
    "Head",
    "MultiScaleCNN",
    "ResNet1D",
    "ResidualBlock",
    "SimpleCNN",
    "WDCNN",
    "count_parameters",
    "get_cnn_model",
]
