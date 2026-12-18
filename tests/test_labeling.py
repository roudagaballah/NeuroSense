"""Unit tests for CWRU class labeling and encoding."""

import numpy as np
import pytest

from config.params import CLASS_NAMES
from src.data.labeling import (
    build_recording_label_map,
    decode_class_indices,
    encode_class_labels,
    get_recording_class,
)


def test_label_map_covers_all_40_recordings():
    m = build_recording_label_map()
    assert len(m) == 40
    assert get_recording_class(97) == "Normal"
    assert get_recording_class(105) == "Inner_Race"
    assert get_recording_class(118) == "Ball"
    assert get_recording_class(130) == "Outer_Race"


def test_encode_and_decode_roundtrip():
    encoded = encode_class_labels(CLASS_NAMES)
    assert np.array_equal(encoded, np.array([0, 1, 2, 3]))
    assert decode_class_indices(encoded) == list(CLASS_NAMES)


def test_encode_unknown_class_raises():
    with pytest.raises(ValueError):
        encode_class_labels(["Normal", "Unknown_Fault"])
