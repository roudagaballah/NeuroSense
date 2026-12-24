"""Leakage-free partition preparation, nested validation, and protocol evaluation.

Every partition fits its own normalization statistics, feature scaler, class
weights, and recording-balanced weights strictly on that partition's training
recordings. Outer evaluation partitions are never used for early stopping,
checkpoint selection, or hyperparameter choice.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config.params import (
    AUGMENTATION_CONFIG,
    CLASS_NAMES,
    EVALUATION_OVERLAP,
    FEATURE_EXCLUDE_MEAN,
    GAIN_AUGMENTATION_RANGE,
    NORMALIZATION_PROTOCOL,
    RANDOM_SEED,
    SIGNAL_CHANNEL,
    TARGET_SAMPLING_RATE,
    TRAINING_CONFIG,
    WINDOW_OVERLAP,
    WINDOW_SIZE,
)
from src.augmentation import SignalAugmentor
from src.dataloader import (
    compute_class_weights,
    compute_recording_balanced_weights,
    create_dataloaders,
)
from src.dataset import BearingWindowDataset, FeatureDataset
from src.evaluation import (
    aggregate_recording_predictions,
    bootstrap_recording_confidence_interval,
    compute_detection_metrics,
    compute_fault_only_metrics,
    evaluate_model_full,
)
from src.features_extraction import (
    extract_features_batch,
    fit_and_transform_features,
    get_active_feature_names,
)
from src.models.registry import build_model
from src.normalization import (
    fit_global_zscore,
    is_per_window_protocol,
    normalize_signal,
)
from src.preprocessing import ANTI_ALIAS_CUTOFF_FRACTION, apply_consistent_bandlimit
from src.training import train_model
from src.utils.device import get_device
from src.windowing import create_windows_for_split

IMBALANCE_STRATEGIES = (
    "none",
    "class_weighted_loss",
    "recording_balanced_sampler",
    "recording_balanced_loss",
)


@dataclass
class PartitionData:
    """Prepared windows/features and strictly train-derived statistics for one split."""

    X_train: np.ndarray  # normalized 1D windows for CNN/RNN/LSTM/GRU/CNN-LSTM
    y_train: np.ndarray
    meta_train: pd.DataFrame
    X_eval: np.ndarray   # non-overlapping normalized evaluation windows
    y_eval: np.ndarray
    meta_eval: pd.DataFrame
    F_train: np.ndarray  # train-only scaled handcrafted features for ANN
    F_eval: np.ndarray
    mean: float
    std: float
    class_weights: torch.Tensor | None
    sample_weights: np.ndarray | None
    use_recording_balanced_sampler: bool
    feature_names: tuple[str, ...]
    scaler: Any
    imbalance_strategy: str
    normalization_protocol: str
    recording_counts: dict[str, dict[str, int]]
    window_counts: dict[str, dict[str, int]]


def _normalize_recording(
    sig: np.ndarray,
    protocol: str,
    mean: float,
    std: float,
    apply_filtering: bool,
) -> np.ndarray:
    s = np.asarray(sig, dtype=np.float64)
    if apply_filtering:
        s = apply_consistent_bandlimit(s, target_rate=TARGET_SAMPLING_RATE)
    return normalize_signal(s, protocol=protocol, mean=mean, std=std)


def prepare_partition(
    resampled_signals: dict[int, np.ndarray],
    train_meta: pd.DataFrame,
    eval_meta: pd.DataFrame,
    protocol: str = NORMALIZATION_PROTOCOL,
    window_size: int = WINDOW_SIZE,
    train_overlap: float = WINDOW_OVERLAP,
    evaluation_overlap: float = EVALUATION_OVERLAP,
    imbalance_strategy: str = "recording_balanced_sampler",
    exclude_mean: bool = FEATURE_EXCLUDE_MEAN,
    apply_filtering: bool = False,
    allow_eval_overlap: bool = False,
    compute_features: bool = True,
) -> PartitionData:
    """Prepare overlapping training windows and non-overlapping evaluation windows."""
    if imbalance_strategy not in IMBALANCE_STRATEGIES:
        raise ValueError(f"Unknown imbalance strategy: {imbalance_strategy}")

    train_ids = sorted(int(x) for x in train_meta["recording_id"])
    eval_ids = sorted(int(x) for x in eval_meta["recording_id"])
    if set(train_ids) & set(eval_ids) and not allow_eval_overlap:
        raise ValueError("Training and evaluation recordings overlap.")
    missing = (set(train_ids) | set(eval_ids)) - set(int(k) for k in resampled_signals)
    if missing:
        raise KeyError(f"Resampled signals missing for recordings: {sorted(missing)}")

    train_raw = {rid: np.asarray(resampled_signals[rid], dtype=np.float64) for rid in train_ids}
    mean, std = fit_global_zscore(train_raw)  # strictly training recordings

    train_norm = {
        rid: _normalize_recording(train_raw[rid], protocol, mean, std, apply_filtering)
        for rid in train_ids
    }
    eval_norm = {
        rid: _normalize_recording(
            np.asarray(resampled_signals[rid], dtype=np.float64),
            protocol, mean, std, apply_filtering,
        )
        for rid in eval_ids
    }

    train_stride = int(round(window_size * (1.0 - train_overlap)))
    eval_stride = int(round(window_size * (1.0 - evaluation_overlap)))
    win_norm = is_per_window_protocol(protocol)

    X_tr, y_tr, meta_tr = create_windows_for_split(
        train_norm, train_meta, "Train", window_size=window_size,
        stride=train_stride, window_normalization=win_norm,
    )
    X_ev, y_ev, meta_ev = create_windows_for_split(
        eval_norm, eval_meta, "Evaluation", window_size=window_size,
        stride=eval_stride, window_normalization=win_norm,
    )

    feature_names = get_active_feature_names(exclude_mean=exclude_mean)
    if compute_features:
        f_tr = extract_features_batch(X_tr, exclude_mean=exclude_mean)
        f_ev = extract_features_batch(X_ev, exclude_mean=exclude_mean)
        F_tr, F_ev, _, scaler = fit_and_transform_features(f_tr, f_ev)
    else:
        F_tr = np.empty((0, 0), dtype=np.float32)
        F_ev = np.empty((0, 0), dtype=np.float32)
        scaler = None

    cw: torch.Tensor | None = None
    sw: np.ndarray | None = None
    use_rb_sampler = False
    if imbalance_strategy == "class_weighted_loss":
        cw = compute_class_weights(y_tr)
    elif imbalance_strategy == "recording_balanced_sampler":
        use_rb_sampler = True
    elif imbalance_strategy == "recording_balanced_loss":
        sw = compute_recording_balanced_weights(meta_tr["recording_id"], y_tr)

    rec_counts = {
        "train": {str(k): int(v) for k, v in train_meta.groupby("class_label")["recording_id"].nunique().to_dict().items()},
        "eval": {str(k): int(v) for k, v in eval_meta.groupby("class_label")["recording_id"].nunique().to_dict().items()},
    }
    win_counts = {
        "train": {CLASS_NAMES[int(k)]: int(v) for k, v in pd.Series(y_tr).value_counts().to_dict().items()},
        "eval": {CLASS_NAMES[int(k)]: int(v) for k, v in pd.Series(y_ev).value_counts().to_dict().items()},
    }
    return PartitionData(
        X_train=X_tr, y_train=y_tr, meta_train=meta_tr,
        X_eval=X_ev, y_eval=y_ev, meta_eval=meta_ev,
        F_train=F_tr, F_eval=F_ev,
        mean=mean, std=std,
        class_weights=cw, sample_weights=sw,
        use_recording_balanced_sampler=use_rb_sampler,
        feature_names=feature_names, scaler=scaler,
        imbalance_strategy=imbalance_strategy,
        normalization_protocol=protocol,
        recording_counts=rec_counts, window_counts=win_counts,
    )


def _make_dataset(data: PartitionData, split: str, transform=None):
    if split == "train":
        return (
            FeatureDataset(data.F_train, data.y_train)
            if transform is None else BearingWindowDataset(data.X_train, data.y_train, transform=transform)
        )
    return FeatureDataset(data.F_eval, data.y_eval) if transform is None else BearingWindowDataset(data.X_eval, data.y_eval)


def build_model_and_loaders(
    model_name: str,
    data: PartitionData,
    batch_size: int = int(TRAINING_CONFIG["batch_size"]),
    seed: int = RANDOM_SEED,
    use_augmentation: bool = bool(AUGMENTATION_CONFIG["enabled"]),
    gain_augmentation: bool = False,
) -> tuple[torch.nn.Module, DataLoader, DataLoader]:
    """Construct model and train/eval loaders using augmentation on train only."""
    if model_name == "ann":
        train_ds = FeatureDataset(data.F_train, data.y_train)
        eval_ds = FeatureDataset(data.F_eval, data.y_eval)
        model = build_model("ann", input_dim=data.F_train.shape[1])
    else:
        transform = None
        if use_augmentation:
            transform = SignalAugmentor(
                gain_range=GAIN_AUGMENTATION_RANGE if gain_augmentation else None,
                use_gain_augmentation=gain_augmentation,
            )
        train_ds = BearingWindowDataset(data.X_train, data.y_train, transform=transform)
        eval_ds = BearingWindowDataset(data.X_eval, data.y_eval)
        model = build_model(model_name)

    loaders = create_dataloaders(
        train_ds, eval_ds,
        batch_size=batch_size, seed=seed,
        use_recording_balanced_sampler=data.use_recording_balanced_sampler,
        train_labels=data.y_train,
        train_recording_ids=data.meta_train["recording_id"],
    )
    return model, loaders["train"], loaders["val"]


def evaluate_partition(
    model_name: str,
    model: torch.nn.Module,
    data: PartitionData,
    device: torch.device,
    batch_size: int = int(TRAINING_CONFIG["batch_size"]),
) -> dict[str, Any]:
    """Evaluate a trained model once on non-overlapping evaluation windows."""
    eval_ds = FeatureDataset(data.F_eval, data.y_eval) if model_name == "ann" else BearingWindowDataset(data.X_eval, data.y_eval)
    loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    return evaluate_model_full(
        model, loader, data.meta_eval, device=device, criterion=torch.nn.CrossEntropyLoss()
    )


def inner_validation_best_epoch(
    model_name: str,
    resampled_signals: dict[int, np.ndarray],
    outer_train_meta: pd.DataFrame,
    protocol: str,
    window_size: int,
    train_overlap: float,
    evaluation_overlap: float,
    imbalance_strategy: str,
    exclude_mean: bool,
    apply_filtering: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    use_augmentation: bool,
    gain_augmentation: bool,
    patience: int,
    checkpoint_dir: Path | str,
    tag: str,
) -> tuple[int, dict[str, Any]]:
    """Carve a condition-grouped inner split out of outer_train for early stopping."""
    from src.data.splitting import create_condition_group_folds

    inner_folds = create_condition_group_folds(outer_train_meta, n_splits=2, seed=seed)
    inner_tr = inner_folds[inner_folds["fold"] == 0].drop(columns=["fold"])
    inner_va = inner_folds[inner_folds["fold"] == 1].drop(columns=["fold"])
    inner_data = prepare_partition(
        resampled_signals, inner_tr, inner_va,
        protocol=protocol, window_size=window_size,
        train_overlap=train_overlap, evaluation_overlap=evaluation_overlap,
        imbalance_strategy=imbalance_strategy, exclude_mean=exclude_mean,
        apply_filtering=apply_filtering,
        compute_features=(model_name == "ann"),
    )
    model, tr_loader, va_loader = build_model_and_loaders(
        model_name, inner_data, batch_size=batch_size, seed=seed,
        use_augmentation=use_augmentation, gain_augmentation=gain_augmentation,
    )
    _, _, summary = train_model(
        model=model,
        train_loader=tr_loader,
        val_loader=va_loader,
        model_name=tag,
        class_weights=inner_data.class_weights,
        sample_weights=inner_data.sample_weights,
        epochs=epochs,
        learning_rate=lr,
        patience=patience,
        checkpoint_dir=checkpoint_dir,
        seed=seed,
        device=device,
        verbose=False,
    )
    best_epoch = max(1, int(summary["best_epoch"]))
    return best_epoch, {
        "inner_train_recordings": sorted(int(x) for x in inner_tr["recording_id"]),
        "inner_val_recordings": sorted(int(x) for x in inner_va["recording_id"]),
        "inner_best_epoch": best_epoch,
        "inner_best_val_macro_f1": summary["best_val_macro_f1"],
        "inner_epochs_run": summary["epochs_run"],
        "inner_class_weights": (
            inner_data.class_weights.tolist() if inner_data.class_weights is not None else None
        ),
        "inner_recording_counts": inner_data.recording_counts,
        "inner_window_counts": inner_data.window_counts,
    }


def train_on_partition_with_inner_epoch_budget(
    model_name: str,
    resampled_signals: dict[int, np.ndarray],
    train_meta: pd.DataFrame,
    eval_meta: pd.DataFrame,
    protocol: str = NORMALIZATION_PROTOCOL,
    window_size: int = WINDOW_SIZE,
    train_overlap: float = WINDOW_OVERLAP,
    evaluation_overlap: float = EVALUATION_OVERLAP,
    imbalance_strategy: str = TRAINING_CONFIG["imbalance_strategy"],
    exclude_mean: bool = FEATURE_EXCLUDE_MEAN,
    apply_filtering: bool = False,
    max_epochs: int = int(TRAINING_CONFIG["epochs"]),
    batch_size: int = int(TRAINING_CONFIG["batch_size"]),
    lr: float = float(TRAINING_CONFIG["learning_rate"]),
    seed: int = RANDOM_SEED,
    device: torch.device | None = None,
    use_augmentation: bool = bool(AUGMENTATION_CONFIG["enabled"]),
    gain_augmentation: bool = False,
    checkpoint_dir: Path | str | None = None,
    tag: str = "model",
    outer_eval_meta: pd.DataFrame | None = None,
    epoch_budget: int | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Nested training: inner validation picks the epoch budget; outer eval is untouched.

    ``epoch_budget`` may be supplied when an outer training partition contains
    too few fault conditions for its own condition-grouped inner split (e.g. the
    13-recording train fold of the 2-fold selection-pool CV). In that case the
    budget is derived from a condition-grouped inner split of the full selection
    pool before any outer evaluation takes place.
    """
    target_device = device or get_device()
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else Path("results/metrics/tmp_checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if epoch_budget is not None:
        inner_epoch = max(1, int(epoch_budget))
        inner_info = {
            "inner_best_epoch": inner_epoch,
            "inner_budget_source": "precomputed_condition_grouped_selection_pool_inner_split",
        }
    else:
        inner_epoch, inner_info = inner_validation_best_epoch(
            model_name=model_name,
            resampled_signals=resampled_signals,
            outer_train_meta=train_meta,
            protocol=protocol,
            window_size=window_size,
            train_overlap=train_overlap,
            evaluation_overlap=evaluation_overlap,
            imbalance_strategy=imbalance_strategy,
            exclude_mean=exclude_mean,
            apply_filtering=apply_filtering,
            epochs=max_epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            device=target_device,
            use_augmentation=use_augmentation,
            gain_augmentation=gain_augmentation,
            patience=int(TRAINING_CONFIG["early_stopping_patience"]),
            checkpoint_dir=ckpt_dir,
            tag=f"{tag}_inner",
        )

    # Fixed epoch budget determined strictly on the inner split of outer_train.
    # All outer_train recordings are used for the final fit; the final-epoch
    # weights are saved so no outer evaluation partition is ever consulted for
    # checkpoint selection or early stopping (overlapping monitor is diagnostic only).
    data = prepare_partition(
        resampled_signals, train_meta, train_meta,
        protocol=protocol, window_size=window_size,
        train_overlap=train_overlap, evaluation_overlap=evaluation_overlap,
        imbalance_strategy=imbalance_strategy, exclude_mean=exclude_mean,
        apply_filtering=apply_filtering,
        allow_eval_overlap=True,
        compute_features=(model_name == "ann"),
    )
    model, tr_loader, monitor_loader = build_model_and_loaders(
        model_name, data, batch_size=batch_size, seed=seed,
        use_augmentation=use_augmentation, gain_augmentation=gain_augmentation,
    )
    trained, history, summary = train_model(
        model=model,
        train_loader=tr_loader,
        val_loader=monitor_loader,
        model_name=tag,
        class_weights=data.class_weights,
        sample_weights=data.sample_weights,
        epochs=inner_epoch,
        learning_rate=lr,
        select_best=False,  # fixed epoch budget from inner validation; no outer early stopping
        patience=10 ** 6,
        checkpoint_dir=ckpt_dir,
        extra_metadata={
            "model_name": model_name,
            "checkpoint_selection": "final_epoch_after_inner_validation_budget",
            "normalization_protocol": protocol,
            "normalization_mean": data.mean,
            "normalization_std": data.std,
            "apply_filtering": apply_filtering,
            "anti_alias_cutoff_hz": ANTI_ALIAS_CUTOFF_FRACTION * TARGET_SAMPLING_RATE if apply_filtering else None,
            "signal_channel": SIGNAL_CHANNEL,
            "target_sampling_rate": TARGET_SAMPLING_RATE,
            "window_size": int(window_size),
            "window_stride": int(round(window_size * (1.0 - train_overlap))),
            "evaluation_stride": int(round(window_size * (1.0 - evaluation_overlap))),
            "imbalance_strategy": imbalance_strategy,
            "class_weights": data.class_weights.tolist() if data.class_weights is not None else None,
            "use_augmentation": use_augmentation,
            "gain_augmentation": gain_augmentation,
            "exclude_mean": exclude_mean,
            "feature_names": list(data.feature_names),
            "feature_scaler_mean": data.scaler.mean_.tolist() if data.scaler is not None else None,
            "feature_scaler_scale": data.scaler.scale_.tolist() if data.scaler is not None else None,
            "train_recordings": sorted(int(x) for x in train_meta["recording_id"]),
        },
        seed=seed,
        device=target_device,
        verbose=verbose,
    )

    final_eval_meta = outer_eval_meta if outer_eval_meta is not None else eval_meta
    eval_data = prepare_partition(
        resampled_signals, train_meta, final_eval_meta,
        protocol=protocol, window_size=window_size,
        train_overlap=train_overlap, evaluation_overlap=evaluation_overlap,
        imbalance_strategy="none", exclude_mean=exclude_mean,
        apply_filtering=apply_filtering,
        compute_features=(model_name == "ann"),
    )
    ev = evaluate_partition(model_name, trained, eval_data, target_device, batch_size=batch_size)

    return {
        "model": trained,
        "history": history,
        "summary": summary,
        "inner_info": inner_info,
        "eval_result": ev,
        "eval_data": eval_data,
        "train_data": data,
        "class_weights_used": data.class_weights.tolist() if data.class_weights is not None else None,
        "recording_counts": data.recording_counts,
        "window_counts": data.window_counts,
        "checkpoint_path": summary["checkpoint_path"],
    }


def summarize_oof_predictions(
    probs: np.ndarray,
    labels: np.ndarray,
    recording_ids: np.ndarray,
) -> dict[str, Any]:
    """Aggregate out-of-fold window predictions to recording level with bootstrap CIs."""
    rec = aggregate_recording_predictions(probs, labels, recording_ids)
    rec_true = np.array([CLASS_NAMES.index(r["true_class"]) for r in rec["per_recording"]], dtype=np.int64)
    rec_pred = np.array([CLASS_NAMES.index(r["predicted_class"]) for r in rec["per_recording"]], dtype=np.int64)
    rec["detection"] = compute_detection_metrics(rec_true, rec_pred)
    rec["fault_only_supplementary"] = compute_fault_only_metrics(rec_true, rec_pred)
    rec["bootstrap"] = {
        "macro_f1": bootstrap_recording_confidence_interval(rec_true, rec_pred, "macro_f1"),
        "balanced_accuracy": bootstrap_recording_confidence_interval(rec_true, rec_pred, "balanced_accuracy"),
    }
    return rec
