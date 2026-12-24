"""Unit tests for signal windowing and split-boundary integrity."""

import numpy as np
import pandas as pd
import pytest

from src.windowing import create_windows_for_split, generate_signal_windows, verify_windowed_splits


def test_generate_signal_windows_shape_and_overlap():
    sig = np.arange(2048, dtype=np.float32)
    wins = generate_signal_windows(sig, window_size=1024, stride=512)
    assert wins.shape == (3, 1024)
    assert np.array_equal(wins[0], np.arange(0, 1024, dtype=np.float32))
    assert np.array_equal(wins[1], np.arange(512, 1536, dtype=np.float32))
    assert np.array_equal(wins[2], np.arange(1024, 2048, dtype=np.float32))


def test_generate_windows_short_signal_raises():
    with pytest.raises(ValueError):
        generate_signal_windows(np.zeros(100), window_size=1024, stride=512)


def test_verify_windowed_splits_catches_recording_leakage():
    X = np.random.randn(4, 1024).astype(np.float32)
    y = np.array([0, 1, 2, 3], dtype=np.int64)
    meta = pd.DataFrame({
        "recording_id": [97, 105, 118, 130],
        "window_index": [0, 0, 0, 0],
        "start_sample": [0, 0, 0, 0],
        "end_sample": [1024, 1024, 1024, 1024],
        "class_label": ["Normal", "Inner_Race", "Ball", "Outer_Race"],
    })
    verify_windowed_splits(
        X, y, meta,
        X, y, meta.assign(recording_id=[98, 106, 119, 131]),
        X, y, meta.assign(recording_id=[99, 107, 120, 132]),
        window_size=1024,
        stride=512,
    )
    with pytest.raises(AssertionError):
        verify_windowed_splits(
            X, y, meta,
            X, y, meta,  # duplicate recording IDs!
            X, y, meta.assign(recording_id=[99, 107, 120, 132]),
            window_size=1024,
            stride=512,
        )
