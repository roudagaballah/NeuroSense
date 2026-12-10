from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat

from config.params import RAW_DATA_DIR


def load_recording(recording_id, data_dir=RAW_DATA_DIR):
    file_path = Path(data_dir) / f"{recording_id}.mat"

    if not file_path.exists():
        raise FileNotFoundError(f"Recording not found: {file_path}")

    return loadmat(file_path)


def get_channel_signal(recording_id, channel, data_dir=RAW_DATA_DIR):
    if channel not in {"DE", "FE", "BA"}:
        raise ValueError(f"Unsupported channel: {channel}")

    matlab_id = f"{recording_id:03d}"
    variable_name = f"X{matlab_id}_{channel}_time"

    mat_data = load_recording(recording_id, data_dir)

    if variable_name not in mat_data:
        raise KeyError(
            f"Channel {channel} is not available in recording {recording_id}"
        )

    signal = np.asarray(mat_data[variable_name]).squeeze()

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError(
            f"Invalid signal shape in recording {recording_id}: {signal.shape}"
        )

    return signal


def get_recording_info(recording_id, data_dir=RAW_DATA_DIR):
    file_path = Path(data_dir) / f"{recording_id}.mat"

    if not file_path.exists():
        raise FileNotFoundError(f"Recording not found: {file_path}")

    variables = whosmat(file_path)
    variable_names = {item[0] for item in variables}

    matlab_id = f"{recording_id:03d}"

    channels = {
        channel: f"X{matlab_id}_{channel}_time" in variable_names
        for channel in ("DE", "FE", "BA")
    }

    rpm_variable = f"X{matlab_id}RPM"

    return {
        "recording_id": recording_id,
        "file_name": file_path.name,
        "channels": channels,
        "rpm_available": rpm_variable in variable_names,
        "variables": variables,
    }


def get_rpm(recording_id, data_dir=RAW_DATA_DIR):
    file_path = Path(data_dir) / f"{recording_id}.mat"

    if not file_path.exists():
        raise FileNotFoundError(f"Recording not found: {file_path}")

    matlab_id = f"{recording_id:03d}"
    variable_name = f"X{matlab_id}RPM"

    mat_data = loadmat(
        file_path,
        variable_names=[variable_name],
    )

    if variable_name not in mat_data:
        return np.nan

    return float(np.asarray(mat_data[variable_name]).squeeze())
