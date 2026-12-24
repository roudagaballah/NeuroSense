"""Cross-model comparison, visualization, and best-model selection."""

from pathlib import Path
import shutil
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config.params import (
    CHECKPOINTS_DIR,
    COMPARISONS_DIR,
    FIGURES_DIR,
    FINAL_MODELS_DIR,
    METRICS_DIR,
    MODEL_NAMES,
)
from src.utils.io import load_json, save_json


def build_comparison_table(
    model_names: tuple[str, ...] = MODEL_NAMES,
    split_label: str = "test",
    metrics_dir: Path | str = METRICS_DIR,
    checkpoint_dir: Path | str = CHECKPOINTS_DIR,
    output_dir: Path | str = COMPARISONS_DIR,
) -> pd.DataFrame:
    """Aggregate actual saved metrics across all trained models into a comparison table."""
    m_dir = Path(metrics_dir)
    c_dir = Path(checkpoint_dir)
    rows: list[dict[str, Any]] = []

    for name in model_names:
        m_path = m_dir / f"{name}_{split_label}_metrics.json"
        if not m_path.exists():
            continue
        metrics = load_json(m_path)

        val_path = m_dir / f"{name}_val_metrics.json"
        val_metrics = load_json(val_path) if val_path.exists() else {}

        summary_path = c_dir / f"{name}_train_summary.json"
        summary = load_json(summary_path) if summary_path.exists() else {}

        ckpt_path = c_dir / f"{name}_best.pt"
        ckpt_kb = round(ckpt_path.stat().st_size / 1024.0, 2) if ckpt_path.exists() else None

        win = metrics["window_level"]
        rec = metrics["recording_level"]
        val_win = val_metrics.get("window_level", {})
        val_rec = val_metrics.get("recording_level", {})
        val_det = val_metrics.get("recording_level_detection", {})
        det = metrics.get("recording_level_detection", {})
        boot = rec.get("bootstrap", {}).get("macro_f1", {})

        rows.append({
            "model": name,
            "parameters": summary.get("trainable_params"),
            "checkpoint_kb": ckpt_kb,
            "epochs_run": summary.get("epochs_run"),
            "best_epoch": summary.get("best_epoch"),
            "training_time_s": round(float(summary.get("training_time_s", 0.0)), 2),
            "ms_per_window": round(float(metrics.get("ms_per_window", 0.0)), 4),
            "val_win_macro_f1": round(float(val_win.get("macro_f1", 0.0)), 4),
            "val_rec_macro_f1": round(float(val_rec.get("macro_f1", 0.0)), 4),
            "val_rec_balanced_accuracy": round(float(val_rec.get("balanced_accuracy", 0.0)), 4),
            "val_detection_balanced_accuracy": round(float(val_det.get("balanced_accuracy", 0.0)), 4),
            f"{split_label}_win_accuracy": round(float(win["accuracy"]), 4),
            f"{split_label}_win_balanced_accuracy": round(float(win["balanced_accuracy"]), 4),
            f"{split_label}_win_macro_precision": round(float(win["macro_precision"]), 4),
            f"{split_label}_win_macro_recall": round(float(win["macro_recall"]), 4),
            f"{split_label}_win_macro_f1": round(float(win["macro_f1"]), 4),
            f"{split_label}_win_normal_precision": round(float(win["per_class"]["Normal"]["precision"]), 4),
            f"{split_label}_win_normal_recall": round(float(win["per_class"]["Normal"]["recall"]), 4),
            f"{split_label}_rec_accuracy": round(float(rec["accuracy"]), 4),
            f"{split_label}_rec_balanced_accuracy": round(float(rec["balanced_accuracy"]), 4),
            f"{split_label}_rec_macro_f1": round(float(rec["macro_f1"]), 4),
            f"{split_label}_rec_macro_f1_ci_low": round(float(boot.get("ci_lower", float("nan"))), 4),
            f"{split_label}_rec_macro_f1_ci_high": round(float(boot.get("ci_upper", float("nan"))), 4),
            f"{split_label}_rec_normal_precision": round(float(rec["per_class"]["Normal"]["precision"]), 4),
            f"{split_label}_rec_normal_recall": round(float(rec["per_class"]["Normal"]["recall"]), 4),
            f"{split_label}_detection_balanced_accuracy": round(float(det.get("balanced_accuracy", 0.0)), 4),
            f"{split_label}_normal_false_alarms": int(det.get("normal_false_alarms", 0)),
            f"{split_label}_missed_faults": int(det.get("missed_faults", 0)),
            f"{split_label}_num_recordings": int(rec.get("num_recordings", 0)),
            f"{split_label}_num_windows": int(rec.get("num_windows", 0)),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        # Display order matches the documented model-selection criterion exactly.
        df = df.sort_values(
            by=["val_rec_macro_f1", "val_rec_balanced_accuracy", "val_win_macro_f1", "parameters"],
            ascending=[False, False, False, True],
        ).reset_index(drop=True)

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"model_comparison_{split_label}.csv", index=False)
        save_json(df.to_dict(orient="records"), out / f"model_comparison_{split_label}.json")

    return df


def plot_model_comparison(
    df: pd.DataFrame,
    split_label: str = "test",
    figures_dir: Path | str = FIGURES_DIR,
) -> Path | None:
    """Create bar comparison plots for window-level and recording-level Macro-F1."""
    if df.empty:
        return None

    f_dir = Path(figures_dir)
    f_dir.mkdir(parents=True, exist_ok=True)
    save_path = f_dir / f"all_models_comparison_{split_label}.png"

    win_col = f"{split_label}_win_macro_f1"
    rec_col = f"{split_label}_rec_macro_f1"
    if rec_col not in df.columns:
        for candidate in (f"{split_label}_rec_ensemble_macro_f1", f"{split_label}_rec_macro_f1_mean"):
            if candidate in df.columns:
                rec_col = candidate
                break
    ci_low_col = f"{split_label}_rec_ensemble_ci_low"
    ci_high_col = f"{split_label}_rec_ensemble_ci_high"
    has_ci = ci_low_col in df.columns and ci_high_col in df.columns

    ordered = df.sort_values(rec_col, ascending=True)
    x = np.arange(len(ordered))
    width = 0.36
    rec_vals = ordered[rec_col].to_numpy(dtype=float)
    rec_err = None
    if has_ci:
        low = rec_vals - ordered[ci_low_col].to_numpy(dtype=float)
        high = ordered[ci_high_col].to_numpy(dtype=float) - rec_vals
        rec_err = np.vstack([np.clip(low, 0.0, None), np.clip(high, 0.0, None)])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh(x - width / 2, ordered[win_col], height=width, label="Window Macro-F1", color="#2563eb")
    axes[0].barh(x + width / 2, rec_vals, height=width, xerr=rec_err,
                 label="Recording Macro-F1", color="#10b981", error_kw={"ecolor": "#065f46", "capsize": 3})
    axes[0].set_yticks(x)
    axes[0].set_yticklabels([m.upper() for m in ordered["model"]])
    axes[0].set_xlim(0.0, 1.08)
    axes[0].set_xlabel("Macro-F1 Score")
    axes[0].set_title(f"Model Comparison ({split_label.capitalize()} Macro-F1)")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].legend()

    axes[1].barh(x, ordered["training_time_s"], color="#f59e0b")
    axes[1].set_yticks(x)
    axes[1].set_yticklabels([m.upper() for m in ordered["model"]])
    axes[1].set_xlabel("Training Time (s)")
    axes[1].set_title("Training Duration by Model")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def select_and_export_best_model(
    comparison_df: pd.DataFrame,
    checkpoint_dir: Path | str = CHECKPOINTS_DIR,
    final_dir: Path | str = FINAL_MODELS_DIR,
) -> dict[str, Any] | None:
    """Select the best model using validation metrics only and copy to ``models/final``."""
    if comparison_df.empty:
        return None

    # Rank strictly by validation (never test) recording-level metrics, then size.
    ranked = comparison_df.sort_values(
        by=["val_rec_macro_f1", "val_rec_balanced_accuracy", "val_win_macro_f1", "parameters"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    winner = ranked.iloc[0].to_dict()
    best_name = str(winner["model"])

    f_dir = Path(final_dir)
    f_dir.mkdir(parents=True, exist_ok=True)
    c_dir = Path(checkpoint_dir)

    # Copy all final trained checkpoints into models/final for app access, plus highlight best
    for name in comparison_df["model"]:
        src_ckpt = c_dir / f"{name}_best.pt"
        if src_ckpt.exists():
            shutil.copy2(src_ckpt, f_dir / f"{name}_best.pt")

    best_src = c_dir / f"{best_name}_best.pt"
    if best_src.exists():
        shutil.copy2(best_src, f_dir / "best_model.pt")

    selection_info = {
        "best_model": best_name,
        "selection_criterion": (
            "Highest validation/out-of-fold recording-level Macro-F1, then validation "
            "recording-level balanced accuracy, then validation window-level Macro-F1, "
            "then fewest trainable parameters. Final untouched holdout test is NEVER used."
        ),
        "metrics": winner,
    }
    save_json(selection_info, f_dir / "best_model_info.json")
    return selection_info
