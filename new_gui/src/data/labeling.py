"""Label mapping utilities for the four CWRU bearing condition classes."""

from typing import Iterable

import numpy as np
import pandas as pd

from config.params import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    FAULT_DIAMETERS,
    INDEX_TO_CLASS,
    RECORDING_IDS,
    SAMPLING_RATES,
)


def build_recording_label_map() -> dict[int, dict]:
    """Return mapping from recording_id to class, fault diameter, load, and rate."""
    mapping: dict[int, dict] = {}
    for class_name, rec_ids in RECORDING_IDS.items():
        for idx, rec_id in enumerate(rec_ids):
            load_hp = idx % 4
            if class_name == "Normal":
                fault_diameter = None
                orig_fs = SAMPLING_RATES["normal"]
            else:
                fault_diameter = FAULT_DIAMETERS[idx // 4]
                orig_fs = SAMPLING_RATES["fault"]
            mapping[int(rec_id)] = {
                "recording_id": int(rec_id),
                "class_label": class_name,
                "class_id": CLASS_TO_INDEX[class_name],
                "fault_diameter": fault_diameter,
                "load_hp": load_hp,
                "original_sampling_frequency": orig_fs,
            }
    return mapping


def get_recording_class(recording_id: int) -> str:
    """Return the class label string for a known CWRU recording ID."""
    mapping = build_recording_label_map()
    if int(recording_id) not in mapping:
        raise KeyError(f"Unknown CWRU recording_id: {recording_id}")
    return mapping[int(recording_id)]["class_label"]


def encode_class_labels(labels: Iterable[str]) -> np.ndarray:
    """Encode string class labels to integer indices using ``CLASS_TO_INDEX``."""
    series = pd.Series(list(labels))
    encoded = series.map(CLASS_TO_INDEX)
    if encoded.isna().any():
        unknown = sorted(set(series[encoded.isna()].tolist()))
        raise ValueError(f"Unknown class labels encountered: {unknown}")
    return encoded.to_numpy(dtype=np.int64)


def decode_class_indices(indices: Iterable[int]) -> list[str]:
    """Decode integer class indices back to canonical class names."""
    result = []
    for idx in indices:
        i = int(idx)
        if i not in INDEX_TO_CLASS:
            raise ValueError(f"Invalid class index {i}. Valid range: 0..{len(CLASS_NAMES) - 1}")
        result.append(INDEX_TO_CLASS[i])
    return result
