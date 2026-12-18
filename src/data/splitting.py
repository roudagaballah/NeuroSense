"""Recording-level data splitting utilities (holdout and StratifiedGroupKFold).

Every split operates strictly on ``recording_id`` so overlapping windows
from the same physical bearing recording never appear across splits.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config.params import (
    CLASS_NAMES,
    CV_N_SPLITS,
    RANDOM_SEED,
    SPLIT_COUNTS,
    SPLITS_DIR,
)


def create_holdout_split(
    metadata: pd.DataFrame,
    split_counts: dict[str, dict[str, int]] = SPLIT_COUNTS,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split recordings into Train, Val, and Test DataFrames at recording level."""
    rng = np.random.default_rng(seed)

    train_ids: list[int] = []
    val_ids: list[int] = []
    test_ids: list[int] = []

    for class_name, group in metadata.groupby("class_label"):
        if class_name not in split_counts:
            raise ValueError(f"Missing split configuration for class '{class_name}'.")

        counts = split_counts[class_name]
        if set(counts) != {"train", "val", "test"}:
            raise ValueError(f"Invalid split keys for '{class_name}': {counts}")

        recording_ids = np.sort(group["recording_id"].to_numpy().copy())
        if sum(counts.values()) != len(recording_ids):
            raise ValueError(
                f"Split counts sum ({sum(counts.values())}) != number of recordings "
                f"({len(recording_ids)}) for class '{class_name}'."
            )

        rng.shuffle(recording_ids)
        t_end = counts["train"]
        v_end = t_end + counts["val"]

        train_ids.extend(recording_ids[:t_end].tolist())
        val_ids.extend(recording_ids[t_end:v_end].tolist())
        test_ids.extend(recording_ids[v_end:].tolist())

    verify_no_recording_leakage(
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        expected_ids=metadata["recording_id"].tolist(),
    )

    train_df = metadata[metadata["recording_id"].isin(train_ids)].sort_values("recording_id").reset_index(drop=True)
    val_df = metadata[metadata["recording_id"].isin(val_ids)].sort_values("recording_id").reset_index(drop=True)
    test_df = metadata[metadata["recording_id"].isin(test_ids)].sort_values("recording_id").reset_index(drop=True)
    return train_df, val_df, test_df


def create_stratified_group_folds(
    metadata: pd.DataFrame,
    n_splits: int = CV_N_SPLITS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Assign each recording to one of ``n_splits`` stratified group folds.

    With 4 Normal recordings and 12 recordings per fault class, ``n_splits=4``
    places 1 Normal and 3 of each fault class (10 recordings total) in every fold.
    """
    if not metadata["recording_id"].is_unique:
        raise ValueError("Metadata must have unique recording_id rows for recording-level CV.")

    class_counts = metadata["class_label"].value_counts()
    min_class_recs = int(class_counts.min())
    if n_splits > min_class_recs:
        raise ValueError(
            f"Cannot form {n_splits} stratified recording folds when the smallest class "
            f"({class_counts.idxmin()}) has only {min_class_recs} recordings."
        )

    df = metadata.sort_values("recording_id").reset_index(drop=True).copy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df["fold"] = -1

    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(df, df["class_label"], groups=df["recording_id"])
    ):
        df.loc[val_idx, "fold"] = fold_idx

    if (df["fold"] < 0).any():
        raise RuntimeError("Some recordings were not assigned to a CV fold.")

    for fold_idx in range(n_splits):
        fold_classes = set(df.loc[df["fold"] == fold_idx, "class_label"])
        if fold_classes != set(CLASS_NAMES):
            raise RuntimeError(f"Fold {fold_idx} is missing classes: {set(CLASS_NAMES) - fold_classes}")

    return df


def verify_no_recording_leakage(
    train_ids: list[int] | set[int],
    val_ids: list[int] | set[int],
    test_ids: list[int] | set[int] | None = None,
    expected_ids: list[int] | set[int] | None = None,
) -> None:
    """Assert strict disjointness of recording IDs across splits."""
    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids) if test_ids is not None else set()

    if train_set & val_set:
        raise AssertionError(f"Train/Val recording leakage: {train_set & val_set}")
    if train_set & test_set:
        raise AssertionError(f"Train/Test recording leakage: {train_set & test_set}")
    if val_set & test_set:
        raise AssertionError(f"Val/Test recording leakage: {val_set & test_set}")

    if expected_ids is not None:
        expected_set = set(expected_ids)
        combined = train_set | val_set | test_set
        if combined != expected_set:
            raise AssertionError(
                f"Split coverage mismatch. Missing={expected_set - combined}, Extra={combined - expected_set}"
            )


def save_split_assignments(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    folds_df: pd.DataFrame | None = None,
    output_dir: Path | str = SPLITS_DIR,
) -> dict[str, Path]:
    """Persist recording-level holdout and CV fold assignments to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    holdout = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    ).sort_values("recording_id").reset_index(drop=True)

    paths: dict[str, Path] = {}
    paths["holdout"] = out / "holdout_splits.csv"
    holdout.to_csv(paths["holdout"], index=False)

    if folds_df is not None:
        paths["cv_folds"] = out / "cv_folds.csv"
        folds_df.to_csv(paths["cv_folds"], index=False)

    return paths
