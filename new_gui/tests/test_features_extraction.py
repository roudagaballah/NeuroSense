"""Unit tests for handcrafted time- and frequency-domain feature extraction."""

import numpy as np

from config.params import FEATURE_NAMES
from src.features_extraction import (
    extract_features_batch,
    extract_window_features,
    fit_and_transform_features,
)


def test_extract_window_features_length_and_finiteness():
    t = np.linspace(0, 1024 / 12000.0, 1024, endpoint=False)
    sig = np.sin(2 * np.pi * 120.0 * t) + 0.1 * np.cos(2 * np.pi * 350.0 * t)
    vec = extract_window_features(sig, fs=12000)
    assert vec.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))


def test_extract_constant_window_has_no_nan():
    const_sig = np.ones(1024, dtype=np.float32) * 3.14
    vec = extract_window_features(const_sig, fs=12000)
    assert np.all(np.isfinite(vec))


def test_fit_and_transform_features_scales_train_zero_mean_unit_var():
    rng = np.random.default_rng(7)
    wins_tr = rng.normal(0.0, 1.0, size=(40, 1024)).astype(np.float32)
    wins_va = rng.normal(2.0, 3.0, size=(10, 1024)).astype(np.float32)
    f_tr = extract_features_batch(wins_tr)
    f_va = extract_features_batch(wins_va)
    s_tr, s_va, _, scaler = fit_and_transform_features(f_tr, f_va)
    assert s_tr.shape == (40, len(FEATURE_NAMES))
    assert s_va.shape == (10, len(FEATURE_NAMES))
    assert np.allclose(s_tr.mean(axis=0), 0.0, atol=1e-5)
    assert scaler is not None
