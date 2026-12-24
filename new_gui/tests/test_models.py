"""Unit tests for all six NeuroSense PyTorch model architectures and registry."""

import pytest
import torch

from config.params import FEATURE_NAMES, MODEL_NAMES, NUM_CLASSES, WINDOW_SIZE
from src.models import (
    BearingANN,
    CNN1D,
    CNNLSTM,
    GRUClassifier,
    LSTMClassifier,
    SimpleRNNClassifier,
    build_model,
    count_trainable_parameters,
    list_models,
)


def test_registry_lists_all_six_models():
    assert set(list_models(primary_only=True)) == set(MODEL_NAMES)


@pytest.mark.parametrize("model_name", ["cnn1d", "rnn", "lstm", "gru", "cnn_lstm"])
def test_raw_signal_models_forward_shape_and_grads(model_name):
    model = build_model(model_name).train()
    x = torch.randn(4, 1, WINDOW_SIZE)
    logits = model(x)
    assert logits.shape == (4, NUM_CLASSES)
    assert torch.isfinite(logits).all()
    loss = logits.sum()
    loss.backward()
    assert count_trainable_parameters(model) > 0


def test_ann_forward_shape_and_grads():
    model = build_model("ann", input_dim=len(FEATURE_NAMES)).train()
    x = torch.randn(4, len(FEATURE_NAMES))
    logits = model(x)
    assert logits.shape == (4, NUM_CLASSES)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert count_trainable_parameters(model) > 0


def test_model_classes_direct_instantiation():
    assert BearingANN()(torch.randn(2, len(FEATURE_NAMES))).shape == (2, NUM_CLASSES)
    assert CNN1D()(torch.randn(2, 1, WINDOW_SIZE)).shape == (2, NUM_CLASSES)
    assert SimpleRNNClassifier()(torch.randn(2, 1, WINDOW_SIZE)).shape == (2, NUM_CLASSES)
    assert LSTMClassifier()(torch.randn(2, 1, WINDOW_SIZE)).shape == (2, NUM_CLASSES)
    assert GRUClassifier()(torch.randn(2, 1, WINDOW_SIZE)).shape == (2, NUM_CLASSES)
    assert CNNLSTM()(torch.randn(2, 1, WINDOW_SIZE)).shape == (2, NUM_CLASSES)
