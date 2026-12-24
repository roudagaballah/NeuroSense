"""Recording-level and physical-condition-level splitting utilities.

Legacy helpers (``create_holdout_split``, ``create_stratified_group_folds``) are
retained for reproducing the baseline in-distribution load-interpolation results.
The corrected generalization protocols group recordings by physical fault
condition ``(class_label, fault_diameter)`` so that different motor loads of the
same seeded bearing fault never cross splits.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config.params import (
    CLASS_NAMES,
    CV_N_SPLITS,
    HOLDOUT_FAULT_DIAMETER,
    HOLDOUT_NORMAL_RECORDING_ID,
    LOO_LOAD_FOLDS,
    NORMAL_GROUP_MODE,
    RANDOM_SEED,
    SELECTION_CV_N_SPLITS,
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


# ============================================================
# Corrected physical-condition-grouped splitting protocols
# ============================================================

def assign_condition_groups(
    metadata: pd.DataFrame,
    normal_group_mode: str = NORMAL_GROUP_MODE,
) -> pd.DataFrame:
    """Attach ``condition_group`` and ``is_fault_condition`` columns.

    A physical fault condition is ``(class_label, fault_diameter)``: the same
    seeded bearing fault measured under four motor loads (0..3 HP). Normal
    recordings (97-100) are four loads of one healthy bearing with no fault
    diameter. With ``normal_group_mode='per_recording'`` each healthy load is its
    own group so every training fold retains the Normal class; this is an
    explicit, documented limitation of the available healthy-bearing data.
    """
    if not metadata["recording_id"].is_unique:
        raise ValueError("Metadata must have unique recording_id rows.")

    df = metadata.copy()
    is_normal = df["class_label"] == "Normal"

    if normal_group_mode == "per_recording":
        normal_keys = "Normal|rec_" + df["recording_id"].astype(str)
    elif normal_group_mode == "all_healthy_bearing":
        normal_keys = pd.Series("Normal|healthy_bearing", index=df.index)
    else:
        raise ValueError(f"Unknown normal_group_mode: {normal_group_mode}")

    fault_keys = (
        df["class_label"].astype(str)
        + "|d="
        + df["fault_diameter"].map(lambda v: "none" if pd.isna(v) else f"{float(v):.3f}")
    )
    df["condition_group"] = np.where(is_normal, normal_keys, fault_keys)
    df["is_fault_condition"] = (~is_normal).astype(bool)
    return df


def verify_no_condition_leakage(
    train_ids: list[int] | set[int] | pd.Series,
    val_ids: list[int] | set[int] | pd.Series,
    test_ids: list[int] | set[int] | pd.Series | None = None,
    metadata: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Assert no recording ID and no physical fault condition crosses splits.

    Normal groups are checked as individual recordings (``per_recording`` mode);
    see ``assign_condition_groups`` for the healthy-bearing limitation.
    """
    train_set = set(int(x) for x in train_ids)
    val_set = set(int(x) for x in val_ids)
    test_set = set(int(x) for x in test_ids) if test_ids is not None else set()
    verify_no_recording_leakage(train_set, val_set, test_set)

    result: dict[str, Any] = {
        "recording_overlap": 0,
        "fault_condition_overlap": 0,
    }
    if metadata is None:
        return result

    groups = assign_condition_groups(metadata).set_index("recording_id")["condition_group"]
    fault_groups = assign_condition_groups(metadata)
    fault_only = dict(zip(
        fault_groups.loc[fault_groups["is_fault_condition"], "recording_id"],
        fault_groups.loc[fault_groups["is_fault_condition"], "condition_group"],
    ))

    def fault_condition_set(ids: set[int]) -> set[str]:
        return {fault_only[i] for i in ids if i in fault_only}

    tr_c, va_c, te_c = (
        fault_condition_set(train_set),
        fault_condition_set(val_set),
        fault_condition_set(test_set),
    )
    overlaps = tr_c & va_c, tr_c & te_c, va_c & te_c
    if any(overlaps):
        raise AssertionError(
            f"Physical fault condition leakage across splits: {overlaps}"
        )
    result["fault_condition_overlap"] = 0
    result["groups"] = {str(k): str(v) for k, v in groups.items()}
    return result


def verify_split_class_representation(
    df: pd.DataFrame,
    split_col: str,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, dict[str, int]]:
    """Verify every split/fold contains all required classes; return counts."""
    counts: dict[str, dict[str, int]] = {}
    for split_value, group in df.groupby(split_col):
        vc = group["class_label"].value_counts().to_dict()
        missing = set(class_names) - set(vc)
        if missing:
            raise AssertionError(
                f"Split '{split_col}={split_value}' is missing classes: {sorted(missing)}"
            )
        counts[str(split_value)] = {name: int(vc.get(name, 0)) for name in class_names}
    return counts


def create_condition_group_folds(
    metadata: pd.DataFrame,
    n_splits: int = CV_N_SPLITS,
    seed: int = RANDOM_SEED,
    require_all_classes: bool = True,
) -> pd.DataFrame:
    """Assign condition groups to ``n_splits`` folds with all classes represented.

    Fault condition groups ``(class_label, fault_diameter)`` are distributed
    across folds so that no physical fault condition appears in both a fold's
    validation and training partition. Normal recordings are distributed so
    that each fold and each fold complement retains at least one Normal
    recording whenever mathematically possible.
    """
    df = assign_condition_groups(metadata)
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    if n_splits > int(df["is_fault_condition"].sum()):
        raise ValueError(f"Too many folds ({n_splits}) for {int(df['is_fault_condition'].sum())} fault conditions.")

    rng = np.random.default_rng(seed)
    df["fold"] = -1

    # Assign condition groups per fault class so every fold gets at least one
    # condition of every fault class (9 conditions = 3 classes x 3 diameters).
    fault_df = df.loc[df["is_fault_condition"]]
    for class_name in sorted(f for f in CLASS_NAMES if f != "Normal"):
        class_groups = sorted(fault_df.loc[fault_df["class_label"] == class_name, "condition_group"].unique())
        if len(class_groups) < n_splits:
            raise ValueError(
                f"Class '{class_name}' has only {len(class_groups)} fault conditions, "
                f"fewer than {n_splits} folds."
            )
        shuffled = np.array(class_groups).copy()
        rng.shuffle(shuffled)
        for idx, group_id in enumerate(shuffled):
            df.loc[df["condition_group"] == group_id, "fold"] = idx % n_splits

    normal_ids = sorted(df.loc[~df["is_fault_condition"], "recording_id"].tolist())
    if not normal_ids:
        raise ValueError("No Normal recordings present; cannot form 4-class folds.")
    if len(normal_ids) < n_splits:
        raise ValueError(
            f"Only {len(normal_ids)} Normal recordings available; cannot place one in each of {n_splits} folds."
        )
    rng.shuffle(normal_ids)
    # First give each fold one Normal recording, then assign leftovers to the smallest fold.
    for fold_idx, rid in enumerate(normal_ids[:n_splits]):
        df.loc[df["recording_id"] == rid, "fold"] = fold_idx
    for rid in normal_ids[n_splits:]:
        sizes = [int((df["fold"] == k).sum()) for k in range(n_splits)]
        smallest = int(np.argmin(sizes))
        df.loc[df["recording_id"] == rid, "fold"] = smallest

    if (df["fold"] < 0).any():
        raise RuntimeError("Some recordings were not assigned to a CV fold.")

    for fold_idx in range(n_splits):
        va = df[df["fold"] == fold_idx]
        tr = df[df["fold"] != fold_idx]
        fault_groups_va = set(va.loc[va["is_fault_condition"], "condition_group"])
        fault_groups_tr = set(tr.loc[tr["is_fault_condition"], "condition_group"])
        if fault_groups_va & fault_groups_tr:
            raise AssertionError(f"Fault-condition leakage in fold {fold_idx}.")
        for name, part in (("validation", va), ("train", tr)):
            if require_all_classes and set(part["class_label"]) != set(CLASS_NAMES):
                raise AssertionError(
                    f"Fold {fold_idx} {name} missing classes: {set(CLASS_NAMES) - set(part['class_label'])}"
                )
    return df


def create_condition_group_holdout_split(
    metadata: pd.DataFrame,
    holdout_diameter: float = HOLDOUT_FAULT_DIAMETER,
    holdout_normal_id: int = HOLDOUT_NORMAL_RECORDING_ID,
    n_selection_folds: int = SELECTION_CV_N_SPLITS,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create the corrected 3-way split: train / selection-val / untouched test.

    Test holds out an entire fault diameter across all fault classes plus one
    healthy-load recording (13 recordings). Train and validation are themselves
    condition-disjoint within the remaining selection pool, so validation can be
    used for training early stopping and model selection without sharing any
    physical fault condition with either training or final test.
    """
    df = assign_condition_groups(metadata)
    test_mask = (
        (df["is_fault_condition"] & np.isclose(df["fault_diameter"], holdout_diameter))
        | (df["recording_id"] == holdout_normal_id)
    )
    test_df = df[test_mask].copy()
    pool_df = df[~test_mask].copy()

    if len(test_df) != 13:
        raise ValueError(f"Expected 13 untouched holdout recordings, got {len(test_df)}.")
    if test_df["class_label"].value_counts().get("Normal", 0) != 1:
        raise ValueError("Holdout must contain exactly one Normal recording.")
    if not set(test_df["class_label"]) == set(CLASS_NAMES):
        raise ValueError("Holdout is missing one or more required classes.")

    folds = create_condition_group_folds(pool_df, n_splits=n_selection_folds, seed=seed)
    val_df = folds[folds["fold"] == 0].drop(columns=["fold"]).copy()
    train_df = folds[folds["fold"] != 0].drop(columns=["fold"]).copy()

    verify_no_condition_leakage(
        train_df["recording_id"], val_df["recording_id"], test_df["recording_id"], df
    )
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    verify_split_class_representation(
        pd.concat([train_df, val_df, test_df], ignore_index=True), "split"
    )
    return train_df, val_df, test_df


def create_leave_one_load_out_folds(
    metadata: pd.DataFrame,
    load_levels: tuple[int, ...] = tuple(range(LOO_LOAD_FOLDS)),
) -> pd.DataFrame:
    """Assign each recording to a fold by its motor load (complementary protocol).

    Unlike condition-grouped folds, leave-one-load-out intentionally keeps
    sibling loads of a fault condition in training; it therefore measures
    generalization to an unseen operating load, NOT to an unseen physical fault.
    """
    df = assign_condition_groups(metadata)
    if df["load_hp"].isna().any() or not set(df["load_hp"]).issubset(set(load_levels)):
        raise ValueError("Unexpected or missing load_hp values for leave-one-load-out folds.")
    df["fold"] = df["load_hp"].astype(int)
    for fold_idx in load_levels:
        va = df[df["fold"] == fold_idx]
        tr = df[df["fold"] != fold_idx]
        if set(va["class_label"]) != set(CLASS_NAMES) or set(tr["class_label"]) != set(CLASS_NAMES):
            raise AssertionError(f"Leave-one-load-out fold {fold_idx} is missing classes.")
        verify_no_recording_leakage(tr["recording_id"], va["recording_id"])
    return df


def save_condition_split_assignments(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cv_folds_df: pd.DataFrame | None = None,
    load_folds_df: pd.DataFrame | None = None,
    output_dir: Path | str = SPLITS_DIR,
) -> dict[str, Path]:
    """Persist corrected condition-grouped splits and verification artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    holdout = pd.concat([
        train_df.assign(split="train"),
        val_df.assign(split="val"),
        test_df.assign(split="test"),
    ], ignore_index=True).sort_values("recording_id").reset_index(drop=True)
    paths["condition_holdout"] = out / "condition_group_holdout.csv"
    holdout.to_csv(paths["condition_holdout"], index=False)
    # Keep legacy filename pointing at the corrected active split for downstream tools.
    paths["holdout"] = out / "holdout_splits.csv"
    holdout.to_csv(paths["holdout"], index=False)

    if cv_folds_df is not None:
        paths["condition_cv_folds"] = out / "condition_group_cv_folds.csv"
        cv_folds_df.to_csv(paths["condition_cv_folds"], index=False)
        paths["cv_folds"] = out / "cv_folds.csv"
        cv_folds_df.to_csv(paths["cv_folds"], index=False)

    if load_folds_df is not None:
        paths["leave_one_load_out_folds"] = out / "leave_one_load_out_folds.csv"
        load_folds_df.to_csv(paths["leave_one_load_out_folds"], index=False)

    checks = {
        "holdout": {
            "train_val_test_recording_overlap": 0,
            "fault_condition_overlap": 0,
            "class_representation": verify_split_class_representation(holdout, "split"),
            "test_recordings": sorted(int(x) for x in test_df["recording_id"]),
            "train_recordings": sorted(int(x) for x in train_df["recording_id"]),
            "val_recordings": sorted(int(x) for x in val_df["recording_id"]),
        }
    }
    verify_no_condition_leakage(train_df["recording_id"], val_df["recording_id"], test_df["recording_id"], holdout)
    if cv_folds_df is not None:
        checks["condition_cv"] = {
            "folds": int(cv_folds_df["fold"].nunique()),
            "class_representation": verify_split_class_representation(cv_folds_df, "fold"),
        }
    if load_folds_df is not None:
        checks["leave_one_load_out"] = {
            "folds": int(load_folds_df["fold"].nunique()),
            "class_representation": verify_split_class_representation(load_folds_df, "fold"),
        }
    paths["verification"] = out / "split_verification.json"
    from src.utils.io import save_json
    save_json(checks, paths["verification"])
    return paths
