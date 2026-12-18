"""Unit tests for training-only vibration signal augmentations."""

import numpy as np
import torch

from src.augmentation import SignalAugmentor, add_gaussian_noise, scale_amplitude, time_shift


def test_augmentation_preserves_shape_and_finiteness():
    x = torch.randn(1, 1024)
    aug = SignalAugmentor(prob=1.0)
    out = aug(x.clone())
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_numpy_augmentations():
    rng = np.random.default_rng(42)
    sig = np.sin(np.linspace(0, 8 * np.pi, 1024)).astype(np.float32)
    noisy = add_gaussian_noise(sig, noise_std=0.01, rng=rng)
    scaled = scale_amplitude(sig, scale_range=(0.9, 1.1), rng=rng)
    shifted = time_shift(sig, max_shift=16, rng=rng)
    assert noisy.shape == sig.shape
    assert scaled.shape == sig.shape
    assert shifted.shape == sig.shape
