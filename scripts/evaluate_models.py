"""CLI script to evaluate all saved checkpoints on validation and test splits."""

import argparse

import numpy as np

from config.params import (
    CHECKPOINTS_DIR,
    FEATURES_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_NAMES,
    TRAINING_CONFIG,
    WINDOWED_DATASET_DIR,
)
from src.dataloader import create_dataloaders
from src.dataset import BearingWindowDataset, FeatureDataset
from src.evaluation import evaluate_model_full, save_evaluation_artifacts
from src.models.registry import build_model
from src.training import load_checkpoint
from src.utils.device import get_device
from src.windowing import load_windowed_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved NeuroSense checkpoints.")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
    args = parser.parse_args()

    device = get_device()
    ds = load_windowed_dataset(WINDOWED_DATASET_DIR)

    for m_name in args.models:
        ckpt_path = CHECKPOINTS_DIR / f"{m_name}_best.pt"
        if not ckpt_path.exists():
            print(f"[SKIP] No checkpoint found for {m_name} at {ckpt_path}")
            continue

        ckpt, _ = load_checkpoint(ckpt_path, device=device)
        cfg = dict(ckpt.get("model_config", {}))
        cfg.pop("num_classes", None)

        if m_name == "ann":
            X_tr = np.load(FEATURES_DIR / "X_train_features_scaled.npy")
            X_va = np.load(FEATURES_DIR / "X_val_features_scaled.npy")
            X_te = np.load(FEATURES_DIR / "X_test_features_scaled.npy")
            loaders = create_dataloaders(
                FeatureDataset(X_tr, ds["y_train"]),
                FeatureDataset(X_va, ds["y_val"]),
                FeatureDataset(X_te, ds["y_test"]),
                batch_size=int(TRAINING_CONFIG["batch_size"]),
            )
            model = build_model("ann", **cfg)
        else:
            loaders = create_dataloaders(
                BearingWindowDataset(ds["X_train"], ds["y_train"]),
                BearingWindowDataset(ds["X_val"], ds["y_val"]),
                BearingWindowDataset(ds["X_test"], ds["y_test"]),
                batch_size=int(TRAINING_CONFIG["batch_size"]),
            )
            model = build_model(m_name, **cfg)

        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()

        val_eval = evaluate_model_full(model, loaders["val"], ds["meta_val"], device=device)
        test_eval = evaluate_model_full(model, loaders["test"], ds["meta_test"], device=device)

        save_evaluation_artifacts(m_name, "val", val_eval, metrics_dir=METRICS_DIR, figures_dir=FIGURES_DIR)
        save_evaluation_artifacts(m_name, "test", test_eval, metrics_dir=METRICS_DIR, figures_dir=FIGURES_DIR)

        print(
            f"[EVAL] {m_name.upper():8s} | Val Win F1={val_eval['window_level']['macro_f1']:.4f} | "
            f"Test Win F1={test_eval['window_level']['macro_f1']:.4f} | "
            f"Test Rec F1={test_eval['recording_level']['macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
