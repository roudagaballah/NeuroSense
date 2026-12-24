"""Window-level and recording-level evaluation utilities."""

from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.params import (
    CLASS_NAMES,
    EVALUATION_CONFIG,
    FIGURES_DIR,
    METRICS_DIR,
    RANDOM_SEED,
)
from src.utils.io import save_json

FAULT_CLASS_NAMES = tuple(name for name in CLASS_NAMES if name != "Normal")


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    """Run forward inference over a DataLoader and record latency and probabilities."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    start = time.perf_counter()
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        if criterion is not None:
            total_loss += float(criterion(logits, yb).item()) * len(yb)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(yb.cpu().numpy())
        total_samples += len(yb)
    elapsed_s = time.perf_counter() - start

    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    preds_arr = np.argmax(probs_arr, axis=1)

    return {
        "loss": (total_loss / total_samples) if (criterion is not None and total_samples > 0) else None,
        "probs": probs_arr,
        "preds": preds_arr,
        "labels": labels_arr,
        "inference_time_s": float(elapsed_s),
        "ms_per_window": float((elapsed_s * 1000.0) / max(1, total_samples)),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute comprehensive multi-class classification metrics."""
    labels_idx = list(range(len(class_names)))
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels_idx, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels_idx, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels_idx, average=None, zero_division=0
    )

    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1_score": float(f1_cls[i]),
            "support": int(sup_cls[i]),
        }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels_idx)
    report_txt = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels_idx,
        target_names=list(class_names),
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "macro_f1": float(f1_macro),
        "weighted_f1": float(f1_weighted),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_txt,
        "num_samples": int(len(y_true_arr)),
    }


def compute_fault_only_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute conditional fault-only evaluation over Inner_Race, Ball, and Outer_Race.

    Ground-truth Normal samples are excluded from this conditional evaluation so they
    are never counted as fault-classification errors. Any true fault samples predicted
    as Normal are tracked explicitly in ``fault_misclassified_as_normal``.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    normal_idx = class_names.index("Normal") if "Normal" in class_names else None
    fault_indices = [i for i, name in enumerate(class_names) if name != "Normal"]
    fault_names = [class_names[i] for i in fault_indices]

    fault_mask = np.isin(y_true_arr, fault_indices)
    y_true_f = y_true_arr[fault_mask]
    y_pred_f = y_pred_arr[fault_mask]

    if y_true_f.size == 0:
        raise ValueError("Cannot compute fault-only metrics: no fault samples present in y_true.")

    fault_to_normal = int(np.sum(y_pred_f == normal_idx)) if normal_idx is not None else 0
    normal_to_fault = int(
        np.sum((y_true_arr == normal_idx) & np.isin(y_pred_arr, fault_indices))
    ) if normal_idx is not None else 0

    acc = float(accuracy_score(y_true_f, y_pred_f))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_f, y_pred_f, labels=fault_indices, average="macro", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true_f, y_pred_f, labels=fault_indices, average=None, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(p_cls[idx]),
            "recall": float(r_cls[idx]),
            "f1_score": float(f1_cls[idx]),
            "support": int(sup_cls[idx]),
        }
        for idx, name in enumerate(fault_names)
    }
    cm_fault = confusion_matrix(y_true_f, y_pred_f, labels=fault_indices)

    return {
        "evaluated_classes": fault_names,
        "excluded_ground_truth_class": "Normal",
        "num_fault_samples": int(len(y_true_f)),
        "num_ground_truth_normal_excluded": int(np.sum(y_true_arr == normal_idx)) if normal_idx is not None else 0,
        "fault_misclassified_as_normal": fault_to_normal,
        "normal_misclassified_as_fault": normal_to_fault,
        "accuracy": acc,
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "macro_f1": float(f1_macro),
        "per_class": per_class,
        "confusion_matrix": cm_fault.tolist(),
    }


def compute_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute healthy-vs-fault binary detection metrics (independent physical recordings)."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    normal_idx = class_names.index("Normal")
    y_true_bin = (y_true_arr != normal_idx).astype(np.int64)  # 1 = Fault
    y_pred_bin = (y_pred_arr != normal_idx).astype(np.int64)
    p, r, f1, support = precision_recall_fscore_support(
        y_true_bin, y_pred_bin, labels=[0, 1], average=None, zero_division=0
    )
    return {
        "task": "Normal vs Fault binary detection",
        "num_samples": int(len(y_true_bin)),
        "num_normal": int(np.sum(y_true_bin == 0)),
        "num_fault": int(np.sum(y_true_bin == 1)),
        "accuracy": float(accuracy_score(y_true_bin, y_pred_bin)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_bin, y_pred_bin)),
        "normal_precision": float(p[0]),
        "normal_recall": float(r[0]),
        "fault_precision": float(p[1]),
        "fault_recall": float(r[1]),
        "fault_f1": float(f1[1]),
        "normal_false_alarms": int(np.sum((y_true_bin == 0) & (y_pred_bin == 1))),
        "missed_faults": int(np.sum((y_true_bin == 1) & (y_pred_bin == 0))),
    }


def bootstrap_recording_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str = "macro_f1",
    n_iterations: int = int(EVALUATION_CONFIG["bootstrap_iterations"]),
    confidence_level: float = float(EVALUATION_CONFIG["confidence_level"]),
    seed: int = RANDOM_SEED,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Bootstrap confidence interval resampling independent physical recordings."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    n = len(y_true_arr)
    if n < 2:
        raise ValueError("At least 2 recordings are required for bootstrap confidence intervals.")

    k = len(class_names)
    if metric not in ("macro_f1", "accuracy", "balanced_accuracy"):
        raise ValueError(f"Unsupported bootstrap metric: {metric}")

    def score_from_confusion(cm: np.ndarray) -> np.ndarray:
        # cm has shape (B, k, k); rows = ground truth, columns = predictions.
        tp = np.diagonal(cm, axis1=1, axis2=2).astype(np.float64)
        row_sum = cm.sum(axis=2).astype(np.float64)
        col_sum = cm.sum(axis=1).astype(np.float64)
        recall = np.divide(tp, row_sum, out=np.zeros_like(tp), where=row_sum > 0)
        precision = np.divide(tp, col_sum, out=np.zeros_like(tp), where=col_sum > 0)
        denom = precision + recall
        f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
        if metric == "macro_f1":
            return f1.mean(axis=1)
        if metric == "balanced_accuracy":
            return recall.mean(axis=1)
        return tp.sum(axis=1) / float(n)

    rng = np.random.default_rng(seed)
    full_cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(k)))[None, :, :]
    point = float(score_from_confusion(full_cm)[0])
    idx = rng.integers(0, n, size=(int(n_iterations), n))
    flat = (y_true_arr[idx] * k + y_pred_arr[idx]).ravel()
    batch_offsets = np.repeat(np.arange(int(n_iterations)) * (k * k), n)
    counts = np.bincount(flat + batch_offsets, minlength=int(n_iterations) * k * k)
    cms = counts.reshape(int(n_iterations), k, k)
    samples = score_from_confusion(cms)
    alpha = (1.0 - confidence_level) / 2.0
    lower = float(np.quantile(samples, alpha))
    upper = float(np.quantile(samples, 1.0 - alpha))
    return {
        "metric": metric,
        "point_estimate": point,
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence_level": confidence_level,
        "n_recordings": int(n),
        "n_bootstrap": int(n_iterations),
        "small_sample_warning": (
            f"Only {n} independent physical recordings; interval is very wide and "
            "cannot establish strong statistical generalization."
            if n < 20 else None
        ),
    }


def aggregate_recording_predictions(
    probs: np.ndarray,
    labels: np.ndarray,
    recording_ids: np.ndarray | pd.Series,
    method: str = "mean_probability",
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Aggregate window-level probabilities into one prediction per recording."""
    rec_ids = np.asarray(recording_ids)
    probs_arr = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)

    if len(rec_ids) != len(probs_arr) or len(rec_ids) != len(labels_arr):
        raise ValueError("recording_ids, probs, and labels must have matching length.")

    unique_recs = np.unique(rec_ids)
    rec_true: list[int] = []
    rec_pred: list[int] = []
    rec_rows: list[dict[str, Any]] = []

    for rid in sorted(unique_recs):
        mask = rec_ids == rid
        true_set = np.unique(labels_arr[mask])
        if len(true_set) != 1:
            raise ValueError(f"Recording {rid} has inconsistent window labels: {true_set}")
        y_t = int(true_set[0])
        win_probs = probs_arr[mask]

        if method == "mean_probability":
            agg_prob = np.mean(win_probs, axis=0)
            y_p = int(np.argmax(agg_prob))
        elif method == "majority_vote":
            votes = np.bincount(np.argmax(win_probs, axis=1), minlength=len(class_names))
            agg_prob = votes / votes.sum()
            y_p = int(np.argmax(votes))
        else:
            raise ValueError(f"Unsupported recording aggregation method: {method}")

        win_preds = np.argmax(win_probs, axis=1)
        win_agreement = float(np.mean(win_preds == y_p))

        rec_true.append(y_t)
        rec_pred.append(y_p)
        row = {
            "recording_id": int(rid),
            "true_class": class_names[y_t],
            "predicted_class": class_names[y_p],
            "correct": bool(y_t == y_p),
            "num_windows": int(mask.sum()),
            "confidence": float(agg_prob[y_p]),
            "window_agreement": win_agreement,
        }
        for c_idx, c_name in enumerate(class_names):
            row[f"prob_{c_name}"] = float(agg_prob[c_idx])
        rec_rows.append(row)

    metrics = compute_classification_metrics(
        np.array(rec_true), np.array(rec_pred), class_names=class_names
    )
    metrics["aggregation_method"] = method
    metrics["per_recording"] = rec_rows
    return metrics


def evaluate_model_full(
    model: nn.Module,
    loader: DataLoader,
    meta_df: pd.DataFrame,
    device: torch.device,
    criterion: nn.Module | None = None,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Evaluate a trained model at both window level and recording level."""
    raw_out = predict_loader(model, loader, device=device, criterion=criterion)
    window_metrics = compute_classification_metrics(
        raw_out["labels"], raw_out["preds"], class_names=class_names
    )
    window_metrics["loss"] = raw_out["loss"]
    window_fault_only = compute_fault_only_metrics(
        raw_out["labels"], raw_out["preds"], class_names=class_names
    )

    recording_metrics = aggregate_recording_predictions(
        probs=raw_out["probs"],
        labels=raw_out["labels"],
        recording_ids=meta_df["recording_id"].to_numpy(),
        method="mean_probability",
        class_names=class_names,
    )
    rec_true_idx = np.array([class_names.index(r["true_class"]) for r in recording_metrics["per_recording"]])
    rec_pred_idx = np.array([class_names.index(r["predicted_class"]) for r in recording_metrics["per_recording"]])
    recording_fault_only = compute_fault_only_metrics(
        rec_true_idx, rec_pred_idx, class_names=class_names
    )
    recording_detection = compute_detection_metrics(
        rec_true_idx, rec_pred_idx, class_names=class_names
    )
    window_detection = compute_detection_metrics(
        raw_out["labels"], raw_out["preds"], class_names=class_names
    )
    recording_metrics["num_recordings"] = int(len(rec_true_idx))
    recording_metrics["num_windows"] = int(len(raw_out["labels"]))
    recording_metrics["bootstrap"] = {
        "macro_f1": bootstrap_recording_confidence_interval(
            rec_true_idx, rec_pred_idx, metric="macro_f1", class_names=class_names
        ),
        "accuracy": bootstrap_recording_confidence_interval(
            rec_true_idx, rec_pred_idx, metric="accuracy", class_names=class_names
        ),
        "balanced_accuracy": bootstrap_recording_confidence_interval(
            rec_true_idx, rec_pred_idx, metric="balanced_accuracy", class_names=class_names
        ),
    }

    return {
        "window_level": window_metrics,
        "window_level_fault_only": window_fault_only,
        "window_level_detection": window_detection,
        "recording_level": recording_metrics,
        "recording_level_fault_only": recording_fault_only,
        "recording_level_detection": recording_detection,
        "inference_time_s": raw_out["inference_time_s"],
        "ms_per_window": raw_out["ms_per_window"],
        "probs": raw_out["probs"],
        "preds": raw_out["preds"],
        "labels": raw_out["labels"],
    }


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    title: str,
    save_path: Path | str,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> Path:
    """Save a formatted confusion matrix heatmap."""
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_training_curves(
    history: dict[str, list[float]],
    title: str,
    save_path: Path | str,
) -> Path:
    """Save loss and validation Macro-F1 / Accuracy learning curves."""
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc", marker="o", markersize=3)
    axes[1].plot(epochs, history["val_acc"], label="Val Acc", marker="s", markersize=3)
    axes[1].plot(epochs, history["val_f1"], label="Val Macro-F1", marker="^", markersize=3)
    axes[1].set_title(f"{title} — Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def save_evaluation_artifacts(
    model_name: str,
    split_label: str,
    eval_result: dict[str, Any],
    history: dict[str, list[float]] | None = None,
    metrics_dir: Path | str = METRICS_DIR,
    figures_dir: Path | str = FIGURES_DIR,
) -> dict[str, Path]:
    """Persist evaluation metrics JSON, per-recording CSV, and diagnostic plots."""
    m_dir = Path(metrics_dir)
    f_dir = Path(figures_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_name": model_name,
        "split": split_label,
        "inference_time_s": eval_result["inference_time_s"],
        "ms_per_window": eval_result["ms_per_window"],
        "window_level": eval_result["window_level"],
        "window_level_detection": eval_result.get("window_level_detection"),
        "window_level_fault_only_supplementary": eval_result.get("window_level_fault_only"),
        "recording_level": eval_result["recording_level"],
        "recording_level_detection": eval_result.get("recording_level_detection"),
        "recording_level_fault_only_supplementary": eval_result.get("recording_level_fault_only"),
    }
    json_path = save_json(payload, m_dir / f"{model_name}_{split_label}_metrics.json")

    rec_df = pd.DataFrame(eval_result["recording_level"]["per_recording"])
    csv_path = m_dir / f"{model_name}_{split_label}_recording_predictions.csv"
    rec_df.to_csv(csv_path, index=False)

    cm_win_path = plot_confusion_matrix(
        eval_result["window_level"]["confusion_matrix"],
        title=f"{model_name.upper()} — {split_label.capitalize()} Window Confusion Matrix",
        save_path=f_dir / f"{model_name}_{split_label}_cm_window.png",
    )
    cm_rec_path = plot_confusion_matrix(
        eval_result["recording_level"]["confusion_matrix"],
        title=f"{model_name.upper()} — {split_label.capitalize()} Recording Confusion Matrix",
        save_path=f_dir / f"{model_name}_{split_label}_cm_recording.png",
    )

    out_paths = {
        "metrics_json": json_path,
        "recording_csv": csv_path,
        "cm_window_png": cm_win_path,
        "cm_recording_png": cm_rec_path,
    }

    if history is not None:
        out_paths["curves_png"] = plot_training_curves(
            history,
            title=model_name.upper(),
            save_path=f_dir / f"{model_name}_training_curves.png",
        )

    return out_paths
