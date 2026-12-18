"""Unit tests for signal cleaning, resampling, and train-only z-score normalization."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    clean_signal,
    fit_zscore_parameters,
    normalize_signals,
    preprocess_single_signal,
    resample_to_rate,
)


def test_clean_signal_interpolates_nan_and_inf():
    sig = np.array([1.0, np.nan, 3.0, np.inf, 5.0])
    cleaned = clean_signal(sig)
    assert cleaned.shape == (5,)
    assert np.all(np.isfinite(cleaned))
    assert np.isclose(cleaned[1], 2.0)
    assert np.isclose(cleaned[3], 4.0)


def test_clean_signal_all_invalid_raises():
    with pytest.raises(ValueError):
        clean_signal(np.array([np.nan, np.inf]))


def test_resample_48k_to_12k_reduces_length_by_4x():
    sig = np.sin(np.linspace(0, 20 * np.pi, 4800))
    resampled = resample_to_rate(sig, original_rate=48000, target_rate=12000)
    assert len(resampled) == 1200
    assert np.all(np.isfinite(resampled))


def test_normalize_signals_uses_train_stats_only():
    train_meta = pd.DataFrame({"recording_id": [1]})
    val_meta = pd.DataFrame({"recording_id": [2]})
    test_meta = pd.DataFrame({"recording_id": [3]})

    signals = {
        1: np.array([0.0, 2.0, 4.0, 6.0]),
        2: np.array([100.0, 100.0, 100.0, 100.0]),
        3: np.array([-50.0, -50.0, -50.0, -50.0]),
    }
    n_tr, n_va, n_te, mean, std = normalize_signals(signals, train_meta, val_meta, test_meta)
    assert np.isclose(mean, 3.0)
    assert np.isclose(std, np.std(signals[1]))
    assert np.isclose(np.mean(n_tr[1]), 0.0, atol=1e-6)
    assert np.all(n_va[2] > 10.0)
    assert np.all(n_te[3] < -10.0)


def test_preprocess_single_signal_matches_pipeline():
    sig = np.sin(np.linspace(0, 10 * np.pi, 4096))
    out = preprocess_single_signal(sig, original_rate=48000, mean=0.0, std=0.5, target_rate=12000)
    assert len(out) == 1024
    assert np.all(np.isfinite(out))
