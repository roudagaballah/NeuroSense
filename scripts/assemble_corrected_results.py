"""Assemble corrected experiment artifacts into active app/README-facing outputs.

All six architectures are compared strictly on 2-fold condition-grouped CV
within the 27-recording selection pool. Architecture, protocol, imbalance, and
epoch budgets are frozen before the 13-recording holdout is touched. The final
holdout metrics are reported for the single frozen model only.
"""

import hashlib
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd

from config.params import (
    CHECKPOINTS_DIR,
    CLASS_NAMES,
    COMPARISONS_DIR,
    FIGURES_DIR,
    FINAL_MODELS_DIR,
    METRICS_DIR,
    MODEL_NAMES,
)
from src.comparison import plot_model_comparison
from src.evaluation import (
    compute_classification_metrics,
    compute_detection_metrics,
    compute_fault_only_metrics,
    plot_training_curves,
)
from src.utils.io import load_json, save_json
from scripts.run_corrected_pipeline import (
    ABLATIONS_DIR,
    CORRECTED_DIR,
    CV_DIR,
    DECISION_PATH,
    HOLDOUT_DIR,
    SELECTION_DIR,
    UNIT_CKPT_DIR,
    summarize_oof,
)

PURGE_DIRS = (METRICS_DIR, COMPARISONS_DIR, FIGURES_DIR, CHECKPOINTS_DIR)
KEEP_IN_FINAL = {"best_model.pt", "best_model_info.json"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def purge_baseline_duplicates() -> list[str]:
    """Remove active files that are byte-identical copies of archived baseline outputs."""
    removed: list[str] = []
    for active_dir in PURGE_DIRS:
        archive_dir = active_dir.parent / "baseline_archive" / active_dir.name
        if not archive_dir.exists():
            continue
        archive_hashes = {
            p.name: _sha256(p) for p in archive_dir.rglob("*") if p.is_file()
        }
        for p in sorted(active_dir.rglob("*")):
            if not p.is_file() or p.name == ".gitkeep":
                continue
            if archive_hashes.get(p.name) == _sha256(p):
                p.unlink()
                removed.append(str(p))
    final_archive = FINAL_MODELS_DIR.parent / "baseline_archive" / FINAL_MODELS_DIR.name
    if final_archive.exists():
        archive_hashes = {p.name: _sha256(p) for p in final_archive.iterdir() if p.is_file()}
        for p in sorted(FINAL_MODELS_DIR.glob("*")):
            if p.is_file() and p.name not in KEEP_IN_FINAL and archive_hashes.get(p.name) == _sha256(p):
                p.unlink()
                removed.append(str(p))
    return removed


def assemble() -> None:
    """Regenerate active comparison, holdout, checkpoint, and README artifacts."""
    removed = purge_baseline_duplicates()
    if removed:
        print(f"[ASSEMBLE] Removed {len(removed)} stale baseline-duplicate active artifacts.", flush=True)

    decision = load_json(DECISION_PATH)
    cv_detail = load_json(METRICS_DIR / "cv_condition_group_detailed.json")
    cv_summary = pd.read_csv(METRICS_DIR / "cv_condition_group_summary.csv")
    selection_rows = load_json(SELECTION_DIR / "selection_val_summary.json")
    abl_rows = load_json(ABLATIONS_DIR / "ablations_summary.json")
    amp_diag = load_json(ABLATIONS_DIR / "amplitude_diagnostics.json")
    selection_info = load_json(FINAL_MODELS_DIR / "best_model_info.json")
    holdout_payload = load_json(HOLDOUT_DIR / "final_holdout_metrics.json")
    best_name = str(selection_info["selected_model"])
    if holdout_payload["model_name"] != best_name:
        raise AssertionError("Final holdout model does not match frozen selection decision.")

    save_json(decision, METRICS_DIR / "protocol_decision.json")
    save_json(abl_rows, METRICS_DIR / "ablations_corrected_summary.json")
    save_json(amp_diag, METRICS_DIR / "amplitude_diagnostics.json")
    save_json(holdout_payload, METRICS_DIR / "final_holdout_metrics.json")
    save_json(selection_rows, METRICS_DIR / "selection_val_summary.json")

    for name in MODEL_NAMES:
        oof_path = CV_DIR / f"oof_{name}_ensemble.npz"
        if not oof_path.exists():
            raise FileNotFoundError(f"Missing selection-pool CV OOF artifact: {oof_path}")
        arr = np.load(oof_path)
        probs, labels, rec_ids = arr["probs"], arr["labels"], arr["recording_ids"]
        del arr
        rec = summarize_oof(probs, labels, rec_ids)
        win = compute_classification_metrics(labels, np.argmax(probs, axis=1))
        true_idx = np.array(
            [CLASS_NAMES.index(r["true_class"]) for r in rec["per_recording"]],
            dtype=np.int64,
        )
        pred_idx = np.array(
            [CLASS_NAMES.index(r["predicted_class"]) for r in rec["per_recording"]],
            dtype=np.int64,
        )
        save_json({
            "model_name": name,
            "split": "val",
            "scope": "2-fold condition-grouped OOF on 27-recording selection pool (3-seed ensemble)",
            "window_level": win,
            "window_level_detection": compute_detection_metrics(labels, np.argmax(probs, axis=1)),
            "window_level_fault_only_supplementary": compute_fault_only_metrics(labels, np.argmax(probs, axis=1)),
            "recording_level": rec,
            "recording_level_detection": compute_detection_metrics(true_idx, pred_idx),
            "recording_level_fault_only_supplementary": compute_fault_only_metrics(true_idx, pred_idx),
        }, METRICS_DIR / f"{name}_val_metrics.json")

    first_seed = int(decision["seeds"][0])
    sel_by_model: dict[str, list[dict[str, Any]]] = {}
    for r in selection_rows:
        sel_by_model.setdefault(r["model"], []).append(r)

    rows = []
    for cv_row in cv_summary.to_dict(orient="records"):
        name = str(cv_row["model"])
        sel = sel_by_model.get(name, [])
        tag = f"cv_{name}_s{first_seed}_f0"
        train_summary_path = UNIT_CKPT_DIR / tag / f"{tag}_train_summary.json"
        train_summary = load_json(train_summary_path) if train_summary_path.exists() else {}
        ckpt_path = UNIT_CKPT_DIR / tag / f"{tag}_best.pt"
        ckpt_kb = round(ckpt_path.stat().st_size / 1024.0, 2) if ckpt_path.exists() else None
        rows.append({
            "model": name,
            "selected_final_model": name == best_name,
            "parameters": train_summary.get("trainable_params"),
            "checkpoint_kb": ckpt_kb,
            "epochs_run": train_summary.get("epochs_run"),
            "training_time_s": round(float(train_summary.get("training_time_s", 0.0)), 2),
            "cv_rec_macro_f1_mean": cv_row["cv_rec_macro_f1_mean"],
            "cv_rec_macro_f1_std": cv_row["cv_rec_macro_f1_std"],
            "cv_rec_ensemble_macro_f1": cv_row["cv_rec_ensemble_macro_f1"],
            "cv_rec_ensemble_ci_low": cv_row["cv_rec_ensemble_ci_low"],
            "cv_rec_ensemble_ci_high": cv_row["cv_rec_ensemble_ci_high"],
            "cv_rec_balanced_accuracy": cv_row["cv_rec_ensemble_balanced_accuracy"],
            "cv_detection_balanced_accuracy": cv_row["cv_detection_balanced_accuracy"],
            "cv_win_macro_f1": cv_row["cv_win_macro_f1"],
            "cv_win_balanced_accuracy": cv_row["cv_win_balanced_accuracy"],
            "cv_normal_false_alarms": cv_row["cv_normal_false_alarms"],
            "cv_missed_faults": cv_row["cv_missed_faults"],
            "cv_normal_recall": cv_row["cv_normal_recall"],
            "cv_normal_precision": cv_row["cv_normal_precision"],
            "cv_num_recordings": cv_row["cv_num_recordings"],
            "val_rec_macro_f1": round(float(np.mean([r["val_rec_macro_f1"] for r in sel])), 4) if sel else None,
            "val_rec_balanced_accuracy": round(float(np.mean([r["val_rec_balanced_accuracy"] for r in sel])), 4) if sel else None,
            "val_win_macro_f1": round(float(np.mean([r["val_win_macro_f1"] for r in sel])), 4) if sel else None,
        })

    comp_df = pd.DataFrame(rows).sort_values(
        by=["cv_rec_macro_f1_mean", "cv_rec_balanced_accuracy", "cv_win_macro_f1", "parameters"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    comp_df["training_time_s"] = comp_df["training_time_s"].fillna(0.0)
    COMPARISONS_DIR.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(COMPARISONS_DIR / "model_comparison_selection_cv.csv", index=False)
    save_json(comp_df.to_dict(orient="records"), COMPARISONS_DIR / "model_comparison_selection_cv.json")
    plot_model_comparison(comp_df, split_label="cv", figures_dir=FIGURES_DIR)

    # Final model checkpoint and curves are taken from the frozen final training unit.
    final_tag = f"final_{best_name}_s{first_seed}"
    final_src = UNIT_CKPT_DIR / final_tag / f"{final_tag}_best.pt"
    if not final_src.exists():
        raise FileNotFoundError(f"Missing final checkpoint: {final_src}")
    FINAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_src, FINAL_MODELS_DIR / "best_model.pt")
    shutil.copy2(final_src, CHECKPOINTS_DIR / "final_best.pt")
    curves_path = UNIT_CKPT_DIR / final_tag / f"{final_tag}_history.json"
    if curves_path.exists():
        plot_training_curves(
            load_json(curves_path), title=f"{best_name.upper()} Final Model",
            save_path=FIGURES_DIR / "final_model_training_curves.png",
        )
    sel_history = UNIT_CKPT_DIR / f"cv_{best_name}_s{first_seed}_f0" / f"cv_{best_name}_s{first_seed}_f0_history.json"
    if sel_history.exists():
        plot_training_curves(
            load_json(sel_history), title=f"{best_name.upper()} Selection-Pool CV Fold 0",
            save_path=FIGURES_DIR / f"{best_name}_training_curves.png",
        )

    manifest = {
        "status": "corrected_leak_free_experiments",
        "baseline_archive": "results/baseline_archive/BASELINE_ARCHIVE_INFO.json",
        "splitting": "physical condition (class_label, fault_diameter) grouped; Normal per-recording group",
        "primary_metric": "recording-level Macro-F1 with 95% cluster bootstrap CI",
        "secondary_metrics": ["healthy-vs-fault detection", "window-level (diagnostic)", "fault-only conditional (supplementary)"],
        "protocol": decision,
        "cv_scope": "2-fold condition-grouped CV strictly within the 27-recording selection pool; 3 seeds",
        "final_holdout_scope": "single final evaluation of the frozen selected model on 13 untouched recordings",
        "cv_summary": cv_summary.to_dict(orient="records"),
        "selection": "results/corrected/selection/selection_val_summary.json",
        "ablations": "results/corrected/ablations/ablations_summary.json",
        "final_holdout": "results/corrected/holdout/final_holdout_metrics.json",
        "best_model": best_name,
        "frozen_protocol_decision": "results/corrected/protocol_decision.json",
        "selected_model_info": "models/final/best_model_info.json",
    }
    save_json(manifest, CORRECTED_DIR / "experiment_manifest.json")
    from scripts.update_readme_results import update_readme
    update_readme()
    print(f"[ASSEMBLE] Active results regenerated; frozen final model (selection-pool CV only): {best_name.upper()}")


if __name__ == "__main__":
    assemble()
