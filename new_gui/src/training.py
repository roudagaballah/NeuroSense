"""Reusable PyTorch training pipeline with early stopping and checkpointing."""

import copy
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.params import (
    CHECKPOINTS_DIR,
    CLASS_NAMES,
    LOGS_DIR,
    NORMALIZATION_PROTOCOL,
    RANDOM_SEED,
    SIGNAL_CHANNEL,
    TARGET_SAMPLING_RATE,
    TRAINING_CONFIG,
    WINDOW_SIZE,
    WINDOW_STRIDE,
)
from src.evaluation import compute_classification_metrics, predict_loader
from src.utils.device import get_device
from src.utils.io import save_json
from src.utils.seed import set_seed


def _build_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(f"neurosense.{name}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


def save_checkpoint(
    model: nn.Module,
    save_path: Path | str,
    model_name: str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model weights and reproducible inference metadata to disk."""
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    from src.models.registry import MODEL_CLASSES

    arch_name = str(model_name)
    if arch_name not in MODEL_CLASSES:
        for key, cls in MODEL_CLASSES.items():
            if type(model) is cls:
                arch_name = key
                break
        else:
            for key, cls in MODEL_CLASSES.items():
                if isinstance(model, cls):
                    arch_name = key
                    break

    payload: dict[str, Any] = {
        "model_name": arch_name,
        "model_state_dict": model.state_dict(),
        "model_config": model.get_config() if hasattr(model, "get_config") else {},
        "class_names": list(CLASS_NAMES),
        "window_size": WINDOW_SIZE,
        "window_stride": WINDOW_STRIDE,
        "target_sampling_rate": TARGET_SAMPLING_RATE,
        "normalization_protocol": NORMALIZATION_PROTOCOL,
        "apply_filtering": False,
        "signal_channel": SIGNAL_CHANNEL,
        "anti_alias_cutoff_hz": None,
    }
    if metadata:
        # Preserve experiment run identifiers separately; ``model_name`` must
        # always be a canonical registry key so checkpoints are loadable by
        # inference, evaluation, and the GUI.
        meta_copy = dict(metadata)
        tag = meta_copy.pop("model_name", None)
        if tag is not None and str(tag) != arch_name and "run_tag" not in meta_copy:
            meta_copy["run_tag"] = str(tag)
        payload.update(meta_copy)
    payload["model_name"] = arch_name

    torch.save(payload, p)
    return p


def load_checkpoint(
    checkpoint_path: Path | str,
    model: nn.Module | None = None,
    device: torch.device | None = None,
) -> tuple[dict[str, Any], nn.Module | None]:
    """Load a saved checkpoint dictionary and optionally restore model weights."""
    target_device = device or get_device()
    ckpt = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
    if model is not None:
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(target_device)
        model.eval()
    return ckpt, model


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str,
    class_weights: torch.Tensor | None = None,
    epochs: int = int(TRAINING_CONFIG["epochs"]),
    learning_rate: float = float(TRAINING_CONFIG["learning_rate"]),
    weight_decay: float = float(TRAINING_CONFIG["weight_decay"]),
    patience: int = int(TRAINING_CONFIG["early_stopping_patience"]),
    grad_clip_norm: float = float(TRAINING_CONFIG["grad_clip_norm"]),
    scheduler_factor: float = float(TRAINING_CONFIG["scheduler_factor"]),
    scheduler_patience: int = int(TRAINING_CONFIG["scheduler_patience"]),
    checkpoint_dir: Path | str = CHECKPOINTS_DIR,
    extra_metadata: dict[str, Any] | None = None,
    sample_weights: np.ndarray | torch.Tensor | None = None,
    select_best: bool = True,
    seed: int = RANDOM_SEED,
    device: torch.device | None = None,
    verbose: bool = True,
) -> tuple[nn.Module, dict[str, list[float]], dict[str, Any]]:
    """Train a PyTorch model using inner-validation Macro-F1 for checkpoint selection.

    ``sample_weights`` (if provided) implements per-window recording-balanced
    weighted loss; it must never be combined with a weighted DataLoader sampler.
    Reported validation loss is always unweighted for comparability.
    When ``select_best=False``, training runs for exactly ``epochs`` and the final
    epoch weights are saved (used for nested-CV fixed epoch budgets so an outer
    evaluation partition is never consulted for checkpoint selection).
    """
    set_seed(seed)
    target_device = device or get_device()
    logger = _build_logger(model_name, LOGS_DIR / f"{model_name}_train.log")

    try:
        model = model.to(target_device)
        criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(target_device) if class_weights is not None else None,
            reduction="none" if sample_weights is not None else "mean",
        )
        eval_criterion = nn.CrossEntropyLoss()  # unweighted reported loss
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and target_device.type == "cuda":
            logger.warning("CUDA OOM during setup; falling back to CPU.")
            torch.cuda.empty_cache()
            target_device = torch.device("cpu")
            model = model.to(target_device)
            criterion = nn.CrossEntropyLoss(
                weight=class_weights.to(target_device) if class_weights is not None else None,
                reduction="none" if sample_weights is not None else "mean",
            )
            eval_criterion = nn.CrossEntropyLoss()
        else:
            raise

    sw_tensor = (
        torch.as_tensor(sample_weights, dtype=torch.float32, device=target_device)
        if sample_weights is not None else None
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=scheduler_factor, patience=scheduler_patience
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "val_balanced_acc": [],
        "lr": [],
    }

    best_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    no_improve = 0
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        batch_offset = 0
        for xb, yb in train_loader:
            xb = xb.to(target_device)
            yb = yb.to(target_device)
            optimizer.zero_grad()
            logits = model(xb)
            if sw_tensor is not None:
                per_sample = criterion(logits, yb)
                w = sw_tensor[batch_offset : batch_offset + len(yb)]
                loss = (per_sample * w).sum() / w.sum().clamp_min(1e-8)
                batch_offset += len(yb)
            else:
                loss = criterion(logits, yb)
            loss.backward()
            if grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            running_loss += float(loss.item()) * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += len(yb)

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        val_out = predict_loader(model, val_loader, device=target_device, criterion=eval_criterion)
        val_metrics = compute_classification_metrics(val_out["labels"], val_out["preds"])
        val_loss = float(val_out["loss"])
        val_acc = float(val_metrics["accuracy"])
        val_f1 = float(val_metrics["macro_f1"])
        val_bal_acc = float(val_metrics["balanced_accuracy"])

        scheduler.step(val_f1)
        current_lr = float(optimizer.param_groups[0]["lr"])

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["val_balanced_acc"].append(val_bal_acc)
        history["lr"].append(current_lr)

        if select_best:
            improved = (val_f1 > best_f1 + 1e-5) or (
                abs(val_f1 - best_f1) <= 1e-5 and val_loss < best_val_loss
            )
            if improved:
                best_f1 = val_f1
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
        else:
            best_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0

        if verbose:
            logger.info(
                f"[{model_name}] Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} "
                f"lr={current_lr:.2e}"
            )

        if select_best and no_improve >= patience:
            logger.info(f"[{model_name}] Early stopping triggered at epoch {epoch}.")
            break

    train_time_s = float(time.perf_counter() - start_time)

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path = Path(checkpoint_dir) / f"{model_name}_best.pt"
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ckpt_meta = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_loss": best_val_loss,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_val_macro_f1": history["val_f1"][-1],
        "epochs_run": len(history["train_loss"]),
        "training_time_s": train_time_s,
        "trainable_params": trainable_params,
        "model_config": model.get_config() if hasattr(model, "get_config") else {},
        "device": str(target_device),
        "seed": seed,
    }
    if extra_metadata:
        ckpt_meta.update(extra_metadata)

    save_checkpoint(model, ckpt_path, model_name=model_name, metadata=ckpt_meta)
    save_json(history, Path(checkpoint_dir) / f"{model_name}_history.json")
    save_json(ckpt_meta, Path(checkpoint_dir) / f"{model_name}_train_summary.json")

    summary = {
        **ckpt_meta,
        "checkpoint_path": str(ckpt_path),
    }
    return model, history, summary
