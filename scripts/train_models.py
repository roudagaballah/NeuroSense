"""CLI script to train all six NeuroSense bearing fault classification models."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config.params import (
    CHECKPOINTS_DIR,
    CV_N_SPLITS,
    FEATURES_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_NAMES,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TRAINING_CONFIG,
    WINDOWED_DATASET_DIR,
)
from src.augmentation import SignalAugmentor
from src.data.splitting import create_stratified_group_folds
from src.dataloader import compute_class_weights, create_dataloaders
from src.dataset import BearingWindowDataset, FeatureDataset
from src.evaluation import compute_classification_metrics, evaluate_model_full, save_evaluation_artifacts
from src.features_extraction import extract_features_batch, fit_and_transform_features
from src.models.registry import build_model
from src.preprocessing import apply_zscore, fit_zscore_parameters
from src.training import train_model
from src.utils.device import get_device, get_device_info
from src.utils.io import save_json
from src.utils.seed import set_seed
from src.windowing import create_windows_for_split, load_windowed_dataset


def train_single_model(
    model_name: str,
    windowed_data: dict[str, Any],
    epochs: int,
    batch_size: int,
    lr: float,
    use_class_weights: bool = True,
    use_weighted_sampler: bool = False,
    use_augmentation: bool = False,
    seed: int = RANDOM_SEED,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train and evaluate a single model on the recording-level holdout splits."""
    set_seed(seed)
    device = get_device()

    y_train = windowed_data["y_train"]
    y_val = windowed_data["y_val"]
    y_test = windowed_data["y_test"]

    if model_name == "ann":
        X_train_f = np.load(FEATURES_DIR / "X_train_features_scaled.npy")
        X_val_f = np.load(FEATURES_DIR / "X_val_features_scaled.npy")
        X_test_f = np.load(FEATURES_DIR / "X_test_features_scaled.npy")

        train_ds = FeatureDataset(X_train_f, y_train)
        val_ds = FeatureDataset(X_val_f, y_val)
        test_ds = FeatureDataset(X_test_f, y_test)
        model = build_model("ann", input_dim=X_train_f.shape[1])
    else:
        transform = SignalAugmentor() if use_augmentation else None
        train_ds = BearingWindowDataset(windowed_data["X_train"], y_train, transform=transform)
        val_ds = BearingWindowDataset(windowed_data["X_val"], y_val, transform=None)
        test_ds = BearingWindowDataset(windowed_data["X_test"], y_test, transform=None)
        model = build_model(model_name)

    loaders = create_dataloaders(
        train_ds,
        val_ds,
        test_ds,
        batch_size=batch_size,
        seed=seed,
        use_weighted_sampler=use_weighted_sampler,
        train_labels=y_train,
    )

    cw = compute_class_weights(y_train) if (use_class_weights and not use_weighted_sampler) else None

    trained_model, history, summary = train_model(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        model_name=model_name,
        class_weights=cw,
        epochs=epochs,
        learning_rate=lr,
        weight_decay=float(TRAINING_CONFIG["weight_decay"]),
        patience=int(TRAINING_CONFIG["early_stopping_patience"]),
        grad_clip_norm=float(TRAINING_CONFIG["grad_clip_norm"]),
        checkpoint_dir=CHECKPOINTS_DIR,
        extra_metadata={
            "use_class_weights": use_class_weights,
            "use_weighted_sampler": use_weighted_sampler,
            "use_augmentation": use_augmentation,
        },
        seed=seed,
        device=device,
        verbose=verbose,
    )

    criterion = torch.nn.CrossEntropyLoss(weight=cw.to(device) if cw is not None else None)
    val_eval = evaluate_model_full(
        trained_model, loaders["val"], windowed_data["meta_val"], device=device, criterion=criterion
    )
    test_eval = evaluate_model_full(
        trained_model, loaders["test"], windowed_data["meta_test"], device=device, criterion=criterion
    )

    save_evaluation_artifacts(
        model_name=model_name,
        split_label="val",
        eval_result=val_eval,
        history=history,
        metrics_dir=METRICS_DIR,
        figures_dir=FIGURES_DIR,
    )
    save_evaluation_artifacts(
        model_name=model_name,
        split_label="test",
        eval_result=test_eval,
        history=None,
        metrics_dir=METRICS_DIR,
        figures_dir=FIGURES_DIR,
    )

    return {
        "model_name": model_name,
        "summary": summary,
        "val_eval": val_eval,
        "test_eval": test_eval,
    }


def run_recording_level_cv(
    model_names: tuple[str, ...],
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    n_splits: int = CV_N_SPLITS,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run 4-fold StratifiedGroupKFold cross-validation at the recording level."""
    import pickle
    import pandas as pd

    bundle_path = PROCESSED_DATA_DIR / "preprocessing_bundle.pkl"
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    metadata = bundle["metadata"]
    resampled = bundle["resampled_signals"]
    folds_df = create_stratified_group_folds(metadata, n_splits=n_splits, seed=seed)
    device = get_device()

    cv_results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []

    for m_name in model_names:
        fold_rows: list[dict[str, Any]] = []
        oof_probs: list[np.ndarray] = []
        oof_labels: list[np.ndarray] = []
        oof_rec_ids: list[np.ndarray] = []

        for fold_idx in range(n_splits):
            val_meta = folds_df[folds_df["fold"] == fold_idx].copy()
            train_meta = folds_df[folds_df["fold"] != fold_idx].copy()

            train_raw = {rid: resampled[rid] for rid in train_meta["recording_id"]}
            val_raw = {rid: resampled[rid] for rid in val_meta["recording_id"]}
            mean, std = fit_zscore_parameters(train_raw)

            train_norm = {rid: apply_zscore(sig, mean, std) for rid, sig in train_raw.items()}
            val_norm = {rid: apply_zscore(sig, mean, std) for rid, sig in val_raw.items()}

            X_tr, y_tr, _ = create_windows_for_split(train_norm, train_meta, f"Fold{fold_idx}_Train")
            X_va, y_va, meta_va = create_windows_for_split(val_norm, val_meta, f"Fold{fold_idx}_Val")

            if m_name == "ann":
                f_tr = extract_features_batch(X_tr)
                f_va = extract_features_batch(X_va)
                f_tr_s, f_va_s, _, _ = fit_and_transform_features(f_tr, f_va)
                tr_ds = FeatureDataset(f_tr_s, y_tr)
                va_ds = FeatureDataset(f_va_s, y_va)
                model = build_model("ann", input_dim=f_tr_s.shape[1])
            else:
                tr_ds = BearingWindowDataset(X_tr, y_tr)
                va_ds = BearingWindowDataset(X_va, y_va)
                model = build_model(m_name)

            loaders = create_dataloaders(tr_ds, va_ds, batch_size=batch_size, seed=seed + fold_idx)
            cw = compute_class_weights(y_tr)
            cv_ckpt_dir = CHECKPOINTS_DIR / "cv" / f"fold_{fold_idx}"

            trained, _, _ = train_model(
                model=model,
                train_loader=loaders["train"],
                val_loader=loaders["val"],
                model_name=f"{m_name}_fold{fold_idx}",
                class_weights=cw,
                epochs=epochs,
                learning_rate=lr,
                patience=6,
                checkpoint_dir=cv_ckpt_dir,
                seed=seed + fold_idx,
                device=device,
                verbose=False,
            )
            ev = evaluate_model_full(trained, loaders["val"], meta_va, device=device)

            oof_probs.append(ev["probs"])
            oof_labels.append(ev["labels"])
            oof_rec_ids.append(meta_va["recording_id"].to_numpy())

            fold_rows.append({
                "fold": fold_idx,
                "win_accuracy": ev["window_level"]["accuracy"],
                "win_balanced_accuracy": ev["window_level"]["balanced_accuracy"],
                "win_macro_f1": ev["window_level"]["macro_f1"],
                "rec_accuracy": ev["recording_level"]["accuracy"],
                "rec_balanced_accuracy": ev["recording_level"]["balanced_accuracy"],
                "rec_macro_f1": ev["recording_level"]["macro_f1"],
            })

        fold_df = pd.DataFrame(fold_rows)
        from src.evaluation import aggregate_recording_predictions
        oof_rec = aggregate_recording_predictions(
            probs=np.concatenate(oof_probs, axis=0),
            labels=np.concatenate(oof_labels, axis=0),
            recording_ids=np.concatenate(oof_rec_ids, axis=0),
        )
        oof_win = compute_classification_metrics(
            np.concatenate(oof_labels, axis=0),
            np.argmax(np.concatenate(oof_probs, axis=0), axis=1),
        )

        cv_results[m_name] = {
            "folds": fold_rows,
            "win_macro_f1_mean": float(fold_df["win_macro_f1"].mean()),
            "win_macro_f1_std": float(fold_df["win_macro_f1"].std(ddof=1)),
            "win_accuracy_mean": float(fold_df["win_accuracy"].mean()),
            "win_accuracy_std": float(fold_df["win_accuracy"].std(ddof=1)),
            "rec_macro_f1_mean": float(fold_df["rec_macro_f1"].mean()),
            "rec_macro_f1_std": float(fold_df["rec_macro_f1"].std(ddof=1)),
            "oof_window_metrics": oof_win,
            "oof_recording_metrics": oof_rec,
        }
        summary_rows.append({
            "model": m_name,
            "cv_win_acc_mean": round(cv_results[m_name]["win_accuracy_mean"], 4),
            "cv_win_acc_std": round(cv_results[m_name]["win_accuracy_std"], 4),
            "cv_win_f1_mean": round(cv_results[m_name]["win_macro_f1_mean"], 4),
            "cv_win_f1_std": round(cv_results[m_name]["win_macro_f1_std"], 4),
            "cv_rec_f1_mean": round(cv_results[m_name]["rec_macro_f1_mean"], 4),
            "cv_rec_f1_std": round(cv_results[m_name]["rec_macro_f1_std"], 4),
            "oof_rec_accuracy": round(float(oof_rec["accuracy"]), 4),
            "oof_rec_macro_f1": round(float(oof_rec["macro_f1"]), 4),
        })
        print(
            f"[CV {m_name.upper()}] Win F1: {cv_results[m_name]['win_macro_f1_mean']:.4f} +/- "
            f"{cv_results[m_name]['win_macro_f1_std']:.4f} | OOF Rec F1: {oof_rec['macro_f1']:.4f}"
        )

    cv_df = pd.DataFrame(summary_rows)
    cv_df.to_csv(METRICS_DIR / "cv_4fold_summary.csv", index=False)
    save_json(cv_results, METRICS_DIR / "cv_4fold_detailed.json")
    return cv_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NeuroSense models.")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
    parser.add_argument("--epochs", type=int, default=int(TRAINING_CONFIG["epochs"]))
    parser.add_argument("--batch-size", type=int, default=int(TRAINING_CONFIG["batch_size"]))
    parser.add_argument("--lr", type=float, default=float(TRAINING_CONFIG["learning_rate"]))
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--cv", action="store_true", help="Also run 4-fold recording-level CV")
    parser.add_argument("--cv-epochs", type=int, default=20)
    args = parser.parse_args()

    print("Device info:", get_device_info())
    epochs = 2 if args.smoke_test else args.epochs
    windowed_data = load_windowed_dataset(WINDOWED_DATASET_DIR)

    for m_name in args.models:
        if m_name not in MODEL_NAMES:
            raise ValueError(f"Unsupported model '{m_name}'. Choose from {MODEL_NAMES}.")
        res = train_single_model(
            model_name=m_name,
            windowed_data=windowed_data,
            epochs=epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            use_class_weights=not args.no_class_weights,
            use_weighted_sampler=args.weighted_sampler,
            use_augmentation=args.augment,
        )
        val_f1 = res["val_eval"]["window_level"]["macro_f1"]
        test_f1 = res["test_eval"]["window_level"]["macro_f1"]
        rec_f1 = res["test_eval"]["recording_level"]["macro_f1"]
        print(
            f"Completed {m_name.upper():8s} | Val Win F1={val_f1:.4f} | "
            f"Test Win F1={test_f1:.4f} | Test Rec F1={rec_f1:.4f} | "
            f"Time={res['summary']['training_time_s']:.1f}s"
        )

    if args.cv and not args.smoke_test:
        run_recording_level_cv(
            model_names=tuple(args.models),
            epochs=args.cv_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )


if __name__ == "__main__":
    main()
