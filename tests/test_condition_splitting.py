"""Tests for physical-condition-grouped splitting and leakage verification."""

import numpy as np
import pandas as pd
import pytest

from config.params import CLASS_NAMES, FAULT_DIAMETERS, HOLDOUT_FAULT_DIAMETER
from src.data.splitting import (
    assign_condition_groups,
    create_condition_group_folds,
    create_condition_group_holdout_split,
    create_leave_one_load_out_folds,
    create_stratified_group_folds,
    save_condition_split_assignments,
    verify_no_condition_leakage,
    verify_split_class_representation,
)
from src.metadata import build_metadata


@pytest.fixture(scope="module")
def metadata():
    return build_metadata()


def test_condition_group_assignment(metadata):
    df = assign_condition_groups(metadata)
    assert df["condition_group"].is_unique is False  # 4 loads share a fault condition group
    fault = df[df["is_fault_condition"]]
    assert fault["condition_group"].nunique() == 9  # 3 fault classes x 3 diameters
    assert (fault.groupby("condition_group").size() == 4).all()
    assert set(df.loc[~df["is_fault_condition"], "condition_group"]) == {
        f"Normal|rec_{i}" for i in (97, 98, 99, 100)
    }


def test_condition_group_holdout_is_leak_free_and_balanced(metadata):
    train_df, val_df, test_df = create_condition_group_holdout_split(metadata)
    assert len(train_df) + len(val_df) + len(test_df) == 40
    checks = verify_no_condition_leakage(
        train_df["recording_id"], val_df["recording_id"], test_df["recording_id"], metadata
    )
    assert checks["fault_condition_overlap"] == 0
    assert set(test_df.loc[test_df["is_fault_condition"], "fault_diameter"]) == {HOLDOUT_FAULT_DIAMETER}
    assert int((test_df["class_label"] == "Normal").sum()) == 1
    for part in (train_df, val_df, test_df):
        assert set(part["class_label"]) == set(CLASS_NAMES)
    # No recording of a held-out test fault condition appears in train or val.
    test_groups = set(test_df.loc[test_df["is_fault_condition"], "condition_group"])
    active_groups = set(
        pd.concat([train_df, val_df]).loc[
            pd.concat([train_df, val_df])["is_fault_condition"], "condition_group"
        ]
    )
    assert test_groups.isdisjoint(active_groups)


def test_condition_group_folds_all_classes_and_no_condition_leakage(metadata):
    folds = create_condition_group_folds(metadata, n_splits=3)
    assert set(folds["fold"]) == {0, 1, 2}
    verify_split_class_representation(folds, "fold")
    for k in range(3):
        va = folds[folds["fold"] == k]
        tr = folds[folds["fold"] != k]
        assert set(va.loc[va["is_fault_condition"], "condition_group"]).isdisjoint(
            set(tr.loc[tr["is_fault_condition"], "condition_group"])
        )
        assert set(va["class_label"]) == set(CLASS_NAMES)
        assert set(tr["class_label"]) == set(CLASS_NAMES)


def test_selection_pool_folds_are_disjoint_from_holdout(metadata):
    _, _, test_df = create_condition_group_holdout_split(metadata)
    pool = metadata[~metadata["recording_id"].isin(test_df["recording_id"])]
    folds = create_condition_group_folds(pool, n_splits=2)
    verify_split_class_representation(folds, "fold")
    for k in range(2):
        va = folds[folds["fold"] == k]
        tr = folds[folds["fold"] != k]
        assert set(va.loc[va["is_fault_condition"], "condition_group"]).isdisjoint(
            set(tr.loc[tr["is_fault_condition"], "condition_group"])
        )
        assert set(va["class_label"]) == set(CLASS_NAMES)
        assert set(tr["class_label"]) == set(CLASS_NAMES)


def test_leave_one_load_out_folds(metadata):
    folds = create_leave_one_load_out_folds(metadata)
    assert set(folds["fold"]) == {0, 1, 2, 3}
    verify_split_class_representation(folds, "fold")
    for k in range(4):
        va = folds[folds["fold"] == k]
        tr = folds[folds["fold"] != k]
        assert set(va["load_hp"]) == {k}
        assert set(va["class_label"]) == set(CLASS_NAMES)
        assert set(tr["class_label"]) == set(CLASS_NAMES)


def test_verify_no_condition_leakage_catches_sibling_load(metadata):
    # 105 and 106 are different loads of the same Inner_Race 0.007 fault condition.
    train = metadata[metadata["recording_id"].isin([105, 106, 118, 130])]
    val = metadata[metadata["recording_id"] == 107]
    with pytest.raises(AssertionError, match="Physical fault condition leakage"):
        verify_no_condition_leakage(train["recording_id"], val["recording_id"], metadata=metadata)


def test_save_condition_split_assignments_writes_verified_files(metadata, tmp_path):
    tr, va, te = create_condition_group_holdout_split(metadata)
    paths = save_condition_split_assignments(
        tr, va, te,
        cv_folds_df=create_condition_group_folds(metadata, n_splits=3),
        load_folds_df=create_leave_one_load_out_folds(metadata),
        output_dir=tmp_path,
    )
    for key in ("condition_holdout", "condition_cv_folds", "leave_one_load_out_folds", "verification"):
        assert paths[key].exists()
    saved = pd.read_csv(paths["condition_holdout"])
    assert len(saved) == 40
    assert int((saved["split"] == "test").sum()) == 13


def test_legacy_splits_preserved_for_baseline(metadata):
    # Legacy random recording-ID folds intentionally allow sibling loads; kept for baseline only.
    folds = create_stratified_group_folds(metadata, n_splits=4)
    assert set(folds["fold"]) == {0, 1, 2, 3}
    assert np.isclose(folds["fault_diameter"].notna().mean(), 36 / 40)
