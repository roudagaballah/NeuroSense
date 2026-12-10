import numpy as np
import pytest

from src.data_loader import (
    load_recording,
    get_channel_signal,
    get_recording_info,
    get_rpm,
)


def test_load_existing_recording():
    data = load_recording(105)
    assert "X105_DE_time" in data


def test_load_missing_recording():
    with pytest.raises(FileNotFoundError):
        load_recording(999)


def test_load_de_signal():
    signal = get_channel_signal(105, "DE")

    assert signal.ndim == 1
    assert len(signal) == 121265
    assert signal.dtype == np.float64


def test_load_available_channels():
    for channel in ("DE", "FE", "BA"):
        signal = get_channel_signal(105, channel)
        assert signal.ndim == 1
        assert len(signal) > 0


def test_missing_channel():
    with pytest.raises(KeyError):
        get_channel_signal(100, "BA")


def test_invalid_channel():
    with pytest.raises(ValueError):
        get_channel_signal(105, "INVALID")


def test_rpm_available():
    assert get_rpm(105) == 1797.0


def test_missing_rpm():
    assert np.isnan(get_rpm(98))


def test_recording_info():
    info = get_recording_info(105)

    assert info["recording_id"] == 105
    assert info["channels"] == {
        "DE": True,
        "FE": True,
        "BA": True,
    }
    assert info["rpm_available"] is True
