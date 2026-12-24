"""Protocol-compliance tests: holdout isolation, split consistency, frozen decisions."""

from pathlib import Path

import pandas as pd
import pytest

from config.params import CLASS_NAMES, RANDOM_SEED, SELECTION_CV_N_SPLITS, SPLITS_DIR
from scripts.run_corrected_pipeline import (
    CV_DIR,
    HOLDOUT_DIR,
    assert_holdout_isolated,
    holdout_ids,
    load_bundle,
)
from src.data.splitting import create_condition_group_folds, create_condition_group_holdout_split


def _bundle():
    return load_bundle()


def test_holdout_is_exactly_13_untouched_recordings():
    meta = _bundle()["metadata"]
    tr, va, te = create_condition_group_holdout_split(meta)
    ids = holdout_ids()
    assert sorted(te["recording_id"].tolist()) == ids
    assert len(ids) == 13
    assert set(tr["recording_id"]) | set(va["recording_id"]) == set(meta["recording_id"]) - set(ids)
    assert not (set(tr["recording_id"]) & set(va["recording_id"]))
    assert set(te["class_label"]) == set(CLASS_NAMES)
    assert te["class_label"].value_counts()["Normal"] == 1
    assert all(abs(float(d) - 0.021) < 1e-9 for d in te["fault_diameter"].dropna())


def test_isolation_assertions_reject_holdout_training_and_selection():
    ho = holdout_ids()
    pool = sorted(set(_bundle()["metadata"]["recording_id"]) - set(ho))
    assert_holdout_isolated(pool, pool, stage="selection")
    with pytest.raises(AssertionError, match="HOLDOUT LEAKAGE"):
        assert_holdout_isolated(pool + [ho[0]], pool, stage="bad_train")
    with pytest.raises(AssertionError, match="HOLDOUT LEAKAGE"):
        assert_holdout_isolated(pool, ho, stage="bad_eval")
    with pytest.raises(AssertionError, match="FINAL HOLDOUT MISMATCH"):
        assert_holdout_isolated(pool, ho[:5], stage="bad_final", allow_holdout_eval=True)
    assert_holdout_isolated(pool, ho, stage="final", allow_holdout_eval=True)


def test_selection_pool_cv_folds_are_condition_disjoint_and_holdout_free():
    meta = _bundle()["metadata"]
    tr, va, te = create_condition_group_holdout_split(meta)
    pool = pd.concat([tr, va], ignore_index=True)
    folds = create_condition_group_folds(pool, n_splits=SELECTION_CV_N_SPLITS, seed=RANDOM_SEED)
    assert set(folds["fold"]) == {0, 1}
    assert not (set(folds["recording_id"]) & set(te["recording_id"]))
    for f in (0, 1):
        val = folds[folds["fold"] == f]
        train = folds[folds["fold"] != f]
        assert set(val["class_label"]) == set(CLASS_NAMES)
        assert set(train["class_label"]) == set(CLASS_NAMES)
        val_faults = val[val["class_label"] != "Normal"]
        train_faults = train[train["class_label"] != "Normal"]
        val_conds = set(zip(val_faults["class_label"], val_faults["fault_diameter"]))
        train_conds = set(zip(train_faults["class_label"], train_faults["fault_diameter"]))
        assert not (val_conds & train_conds)


def test_saved_split_assignments_match_active_split():
    p = SPLITS_DIR / "condition_group_holdout.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    assert set(df[df["split"] == "test"]["recording_id"]) == set(holdout_ids())
    cv_p = SPLITS_DIR / "condition_group_cv_folds.csv"
    if cv_p.exists():
        cvf = pd.read_csv(cv_p)
        assert not (set(cvf["recording_id"]) & set(holdout_ids()))
        assert set(cvf["fold"]) == {0, 1}


def test_no_six_model_holdout_artifacts_remain():
    """Only the single frozen final model may be evaluated on the holdout."""
    forbidden = [
        HOLDOUT_DIR / f"holdout_{name}_ensemble.npz"
        for name in ("ann", "rnn", "lstm", "gru", "cnn_lstm")
    ]
    forbidden += [Path("results/metrics") / f"{name}_test_metrics.json"
                  for name in ("ann", "rnn", "lstm", "gru", "cnn_lstm")]
    assert not [p for p in forbidden if p.exists()]
