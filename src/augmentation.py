"""Training-only vibration signal augmentation utilities.

All transformations are physically plausible for 1D bearing vibration windows
and are strictly applied inside the training Dataset—never on validation or test.
"""

import numpy as np
import torch

from config.params import AUGMENTATION_CONFIG


def add_gaussian_noise(
    signal: np.ndarray | torch.Tensor,
    noise_std: float = 0.02,
    rng: np.random.Generator | None = None,
) -> np.ndarray | torch.Tensor:
    """Add zero-mean Gaussian sensor noise."""
    if isinstance(signal, torch.Tensor):
        noise = torch.randn_like(signal) * noise_std
        return signal + noise
    generator = rng or np.random.default_rng()
    return signal + generator.normal(0.0, noise_std, size=signal.shape).astype(signal.dtype)


def scale_amplitude(
    signal: np.ndarray | torch.Tensor,
    scale_range: tuple[float, float] = (0.9, 1.1),
    rng: np.random.Generator | None = None,
) -> np.ndarray | torch.Tensor:
    """Apply small random amplitude scaling."""
    low, high = scale_range
    if isinstance(signal, torch.Tensor):
        factor = torch.empty(1, dtype=signal.dtype, device=signal.device).uniform_(low, high)
        return signal * factor
    generator = rng or np.random.default_rng()
    return (signal * generator.uniform(low, high)).astype(signal.dtype)


def time_shift(
    signal: np.ndarray | torch.Tensor,
    max_shift: int = 64,
    rng: np.random.Generator | None = None,
) -> np.ndarray | torch.Tensor:
    """Apply a small circular shift (phase shift) along the time axis."""
    if max_shift <= 0:
        return signal
    if isinstance(signal, torch.Tensor):
        shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
        return torch.roll(signal, shifts=shift, dims=-1)
    generator = rng or np.random.default_rng()
    shift = int(generator.integers(-max_shift, max_shift + 1))
    return np.roll(signal, shift=shift, axis=-1)


class SignalAugmentor:
    """Composable training-only augmentation transform for 1D vibration tensors."""

    def __init__(
        self,
        prob: float = float(AUGMENTATION_CONFIG["prob"]),
        noise_std: float = float(AUGMENTATION_CONFIG["noise_std"]),
        scale_range: tuple[float, float] = tuple(AUGMENTATION_CONFIG["scale_range"]),
        max_shift: int = int(AUGMENTATION_CONFIG["max_shift"]),
        gain_range: tuple[float, float] | None = None,
        use_gain_augmentation: bool = False,
    ) -> None:
        self.prob = prob
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.max_shift = max_shift
        self.gain_range = tuple(gain_range) if gain_range is not None else None
        self.use_gain_augmentation = use_gain_augmentation

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.use_gain_augmentation and self.gain_range is not None:
            if torch.rand(1).item() < self.prob:
                tensor = scale_amplitude(tensor, self.gain_range)
        else:
            if torch.rand(1).item() < self.prob:
                tensor = scale_amplitude(tensor, self.scale_range)
        if torch.rand(1).item() < self.prob:
            tensor = time_shift(tensor, self.max_shift)
        if torch.rand(1).item() < self.prob:
            tensor = add_gaussian_noise(tensor, self.noise_std)
        return tensor
