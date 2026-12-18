"""Data loading, labeling, validation, and recording-level splitting."""

from src.data.data import validate_all_recordings
from src.data.labeling import (
    build_recording_label_map,
    decode_class_indices,
    encode_class_labels,
    get_recording_class,
)
from src.data.splitting import (
    create_holdout_split,
    create_stratified_group_folds,
    save_split_assignments,
    verify_no_recording_leakage,
)

__all__ = [
    "build_recording_label_map",
    "create_holdout_split",
    "create_stratified_group_folds",
    "decode_class_indices",
    "encode_class_labels",
    "get_recording_class",
    "save_split_assignments",
    "validate_all_recordings",
    "verify_no_recording_leakage",
]
