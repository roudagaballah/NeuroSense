"""Compute device detection and memory helpers."""

import torch


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return CUDA device if available and preferred, otherwise CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_info() -> dict:
    """Return structured hardware and PyTorch device diagnostics."""
    cuda_available = torch.cuda.is_available()
    info = {
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "device": "cuda" if cuda_available else "cpu",
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU",
        "vram_mb": None,
    }
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        info["vram_mb"] = round(props.total_memory / (1024 ** 2), 1)
    return info
