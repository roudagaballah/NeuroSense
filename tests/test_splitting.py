"""Unit tests for recording-level splitting and data leakage prevention."""

import pandas as pd
import pytest

from config.params import CLASS_NAMES, RECORDING_IDS
from src.data.splitting import (
    create_holdout_split,
    create_stratified_group_folds,
    verify_no_recording_leakage,
)


@pytest.fixture
def synthetic_metadata():
    rows = []
    for cls_name, rec_ids in RECORDING_IDS.items():
        for rid in rec_ids:
            rows.append({"recording_id": rid, "class_label": cls_name})
    return pd.DataFrame(rows)


def test_holdout_split_disjoint_and_complete(synthetic_metadata):
    train_df, val_df, test_df = create_holdout_split(synthetic_metadata)
    assert len(train_df) == 28
    assert len(val_df) == 6
    assert len(test_df) == 6

    train_ids = set(train_df["recording_id"])
    val_ids = set(val_df["recording_id"])
    test_ids = set(test_df["recording_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert (train_ids | val_ids | test_ids) == set(synthetic_metadata["recording_id"])

    for df in (train_df, val_df, test_df):
        assert set(df["class_label"]) == set(CLASS_NAMES)


def test_4fold_stratified_group_cv_has_all_classes_per_fold(synthetic_metadata):
    folds_df = create_stratified_group_folds(synthetic_metadata, n_splits=4)
    assert len(folds_df) == 40
    assert folds_df["recording_id"].is_unique
    for f in range(4):
        sub = folds_df[folds_df["fold"] == f]
        assert len(sub) == 10
        assert set(sub["class_label"]) == set(CLASS_NAMES)


def test_verify_no_recording_leakage_catches_overlap():
    with pytest.raises(AssertionError):
        verify_no_recording_leakage([97, 105], [105, 118], [130])
