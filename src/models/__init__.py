"""Custom PyTorch models for NeuroSense bearing fault diagnosis."""

from src.models.ann import BearingANN
from src.models.base import BaseBearingModel
from src.models.cnn import CNN1D, MultiScaleCNN, ResNet1D, SimpleCNN, WDCNN, get_cnn_model
from src.models.cnn_lstm import CNNLSTM
from src.models.gru import GRUClassifier
from src.models.lstm import LSTMClassifier
from src.models.registry import MODEL_CLASSES, build_model, count_trainable_parameters, list_models
from src.models.rnn import SimpleRNNClassifier

__all__ = [
    "BaseBearingModel",
    "BearingANN",
    "CNN1D",
    "CNNLSTM",
    "GRUClassifier",
    "LSTMClassifier",
    "MODEL_CLASSES",
    "MultiScaleCNN",
    "ResNet1D",
    "SimpleCNN",
    "SimpleRNNClassifier",
    "WDCNN",
    "build_model",
    "count_trainable_parameters",
    "get_cnn_model",
    "list_models",
]
