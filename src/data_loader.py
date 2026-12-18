"""Robust MATLAB (.mat) recording loader for the CWRU Bearing Dataset."""

from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat, whosmat

from config.params import CHANNELS, RAW_DATA_DIR


def load_recording(recording_id: int | str, data_dir: Path | str = RAW_DATA_DIR) -> dict[str, Any]:
    """Load a CWRU ``.mat`` recording file by ID."""
    file_path = Path(data_dir) / f"{recording_id}.mat"

    if not file_path.exists():
        raise FileNotFoundError(f"Recording not found: {file_path}")

    return loadmat(file_path)


def extract_channel_from_mat(
    mat_data: dict[str, Any],
    channel: str = "DE",
    recording_id: int | str | None = None,
) -> np.ndarray:
    """Extract a 1D vibration signal for ``channel`` from a loaded MAT dictionary.

    Checks canonical ``X{id:03d}_{channel}_time`` first when ``recording_id``
    is provided, and falls back to suffix matching ``*_{channel}_time``.
    """
    if channel not in CHANNELS:
        raise ValueError(f"Unsupported channel: {channel}. Expected one of {CHANNELS}.")

    variable_name = None
    if recording_id is not None:
        try:
            matlab_id = f"{int(recording_id):03d}"
            candidate = f"X{matlab_id}_{channel}_time"
            if candidate in mat_data:
                variable_name = candidate
        except (TypeError, ValueError):
            pass

    if variable_name is None:
        suffix = f"_{channel}_time"
        matches = sorted(k for k in mat_data.keys() if k.endswith(suffix))
        if matches:
            variable_name = matches[0]

    if variable_name is None:
        raise KeyError(
            f"Channel {channel} is not available"
            + (f" in recording {recording_id}" if recording_id is not None else ".")
        )

    signal = np.asarray(mat_data[variable_name], dtype=np.float64).squeeze()
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError(
            f"Invalid signal shape ({signal.shape})"
            + (f" in recording {recording_id}" if recording_id is not None else ".")
        )
    return signal


def extract_rpm_from_mat(
    mat_data: dict[str, Any],
    recording_id: int | str | None = None,
) -> float:
    """Extract RPM scalar from a loaded MAT dictionary, or NaN if absent."""
    variable_name = None
    if recording_id is not None:
        try:
            candidate = f"X{int(recording_id):03d}RPM"
            if candidate in mat_data:
                variable_name = candidate
        except (TypeError, ValueError):
            pass

    if variable_name is None:
        matches = sorted(k for k in mat_data.keys() if k.endswith("RPM") and not k.startswith("__"))
        if matches:
            variable_name = matches[0]

    if variable_name is None:
        return float("nan")

    return float(np.asarray(mat_data[variable_name]).squeeze())


def get_channel_signal(
    recording_id: int | str,
    channel: str = "DE",
    data_dir: Path | str = RAW_DATA_DIR,
) -> np.ndarray:
    """Load a 1D channel signal (DE, FE, or BA) from a CWRU recording."""
    if channel not in CHANNELS:
        raise ValueError(f"Unsupported channel: {channel}")

    mat_data = load_recording(recording_id, data_dir)
    return extract_channel_from_mat(mat_data, channel=channel, recording_id=recording_id)


def get_recording_info(
    recording_id: int | str,
    data_dir: Path | str = RAW_DATA_DIR,
) -> dict[str, Any]:
    """Inspect MAT variable headers without loading full arrays."""
    file_path = Path(data_dir) / f"{recording_id}.mat"

    if not file_path.exists():
        raise FileNotFoundError(f"Recording not found: {file_path}")

    variables = whosmat(file_path)
    variable_names = {item[0] for item in variables}

    channels = {}
    for channel in CHANNELS:
        suffix = f"_{channel}_time"
        channels[channel] = any(name.endswith(suffix) for name in variable_names)

    rpm_available = any(name.endswith("RPM") for name in variable_names)

    return {
        "recording_id": recording_id,
        "file_name": file_path.name,
        "channels": channels,
        "rpm_available": rpm_available,
        "variables": variables,
    }


def get_rpm(recording_id: int | str, data_dir: Path | str = RAW_DATA_DIR) -> float:
    """Read RPM value for a recording, returning NaN when unavailable."""
    file_path = Path(data_dir) / f"{recording_id}.mat"

    if not file_path.exists():
        raise FileNotFoundError(f"Recording not found: {file_path}")

    variables = whosmat(file_path)
    rpm_names = [name for name, _, _ in variables if name.endswith("RPM")]
    if not rpm_names:
        return float(np.nan)

    mat_data = loadmat(file_path, variable_names=rpm_names)
    return float(np.asarray(mat_data[rpm_names[0]]).squeeze())
