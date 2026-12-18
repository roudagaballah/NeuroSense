"""Run controlled ablations on window size and class-imbalance / augmentation."""

import pickle
import numpy as np
import torch

from config.params import METRICS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED
from src.augmentation import SignalAugmentor
from src.dataloader import compute_class_weights, create_dataloaders
from src.dataset import BearingWindowDataset, FeatureDataset
from src.evaluation import evaluate_model_full
from src.features_extraction import extract_features_batch, fit_and_transform_features
from src.models import build_model
from src.training import train_model
from src.utils.device import get_device
from src.utils.io import save_json
from src.utils.seed import set_seed
from src.windowing import create_windows_for_split, load_windowed_dataset


def run_window_size_ablation(tmp_ckpt_dir):
    bundle_path = PROCESSED_DATA_DIR / "preprocessing_bundle.pkl"
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    device = get_device()
    results = []
    for win_size in (1024, 2048):
        stride = win_size // 2
        X_tr, y_tr, _ = create_windows_for_split(
            bundle["normalized_train_signals"], bundle["train_metadata"], "Train", win_size, stride
        )
        X_va, y_va, meta_va = create_windows_for_split(
            bundle["normalized_val_signals"], bundle["val_metadata"], "Validation", win_size, stride
        )
        f_tr = extract_features_batch(X_tr)
        f_va = extract_features_batch(X_va)
        f_tr_s, f_va_s, _, _ = fit_and_transform_features(f_tr, f_va)

        loaders = create_dataloaders(
            FeatureDataset(f_tr_s, y_tr),
            FeatureDataset(f_va_s, y_va),
            batch_size=64,
            seed=RANDOM_SEED,
        )
        cw = compute_class_weights(y_tr)
        model = build_model("ann", input_dim=f_tr_s.shape[1])
        trained, _, summary = train_model(
            model,
            loaders["train"],
            loaders["val"],
            model_name=f"ablation_ann_w{win_size}",
            class_weights=cw,
            epochs=15,
            patience=6,
            checkpoint_dir=tmp_ckpt_dir,
            device=device,
            verbose=False,
        )
        ev = evaluate_model_full(trained, loaders["val"], meta_va, device=device)
        results.append({
            "window_size": win_size,
            "stride": stride,
            "train_windows": int(len(X_tr)),
            "val_windows": int(len(X_va)),
            "val_win_acc": round(ev["window_level"]["accuracy"], 4),
            "val_win_macro_f1": round(ev["window_level"]["macro_f1"], 4),
            "val_rec_macro_f1": round(ev["recording_level"]["macro_f1"], 4),
            "train_time_s": round(summary["training_time_s"], 2),
        })
    return results


def run_imbalance_ablation(tmp_ckpt_dir):
    ds = load_windowed_dataset()
    device = get_device()
    results = []

    configs = [
        ("baseline_unweighted", False, False, False),
        ("class_weighted_loss", True, False, False),
        ("weighted_loss_plus_aug", True, False, True),
        ("weighted_sampler", False, True, False),
    ]
    for label, use_cw, use_sampler, use_aug in configs:
        set_seed(RANDOM_SEED)
        transform = SignalAugmentor() if use_aug else None
        tr_ds = BearingWindowDataset(ds["X_train"], ds["y_train"], transform=transform)
        va_ds = BearingWindowDataset(ds["X_val"], ds["y_val"], transform=None)
        loaders = create_dataloaders(
            tr_ds,
            va_ds,
            batch_size=64,
            use_weighted_sampler=use_sampler,
            train_labels=ds["y_train"],
        )
        cw = compute_class_weights(ds["y_train"]) if use_cw else None
        model = build_model("rnn")
        trained, _, summary = train_model(
            model,
            loaders["train"],
            loaders["val"],
            model_name=f"ablation_rnn_{label}",
            class_weights=cw,
            epochs=10,
            patience=5,
            checkpoint_dir=tmp_ckpt_dir,
            device=device,
            verbose=False,
        )
        ev = evaluate_model_full(trained, loaders["val"], ds["meta_val"], device=device)
        results.append({
            "strategy": label,
            "val_win_acc": round(ev["window_level"]["accuracy"], 4),
            "val_win_balanced_acc": round(ev["window_level"]["balanced_accuracy"], 4),
            "val_win_macro_f1": round(ev["window_level"]["macro_f1"], 4),
            "val_rec_macro_f1": round(ev["recording_level"]["macro_f1"], 4),
            "normal_recall": round(ev["window_level"]["per_class"]["Normal"]["recall"], 4),
            "train_time_s": round(summary["training_time_s"], 2),
        })
    return results


def main():
    tmp_dir = METRICS_DIR / "ablation_tmp"
    win_res = run_window_size_ablation(tmp_dir)
    imb_res = run_imbalance_ablation(tmp_dir)
    payload = {"window_size_ablation": win_res, "imbalance_ablation": imb_res}
    save_json(payload, METRICS_DIR / "ablations_summary.json")
    print("Window ablation:", win_res)
    print("Imbalance ablation:", imb_res)


if __name__ == "__main__":
    main()
