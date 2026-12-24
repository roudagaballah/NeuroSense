"""Verify all corrected experiment artifacts and absence of silent skipped units."""

import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.params import COMPARISONS_DIR, FIGURES_DIR, FINAL_MODELS_DIR, METRICS_DIR, MODEL_NAMES, SPLITS_DIR
from src.utils.io import load_json
from scripts.run_corrected_pipeline import (
    ABLATIONS_DIR,
    CV_DIR,
    FINAL_MODELS_DIR as CORRECTED_FINAL_DIR,
    HOLDOUT_DIR,
    holdout_ids,
)

REQUIRED = [
    SPLITS_DIR / "condition_group_holdout.csv",
    SPLITS_DIR / "condition_group_cv_folds.csv",
    SPLITS_DIR / "leave_one_load_out_folds.csv",
    SPLITS_DIR / "split_verification.json",
    METRICS_DIR / "protocol_decision.json",
    METRICS_DIR / "ablations_corrected_summary.json",
    METRICS_DIR / "amplitude_diagnostics.json",
    METRICS_DIR / "cv_condition_group_summary.csv",
    METRICS_DIR / "cv_condition_group_detailed.json",
    METRICS_DIR / "final_holdout_metrics.json",
    METRICS_DIR / "selection_val_summary.json",
    COMPARISONS_DIR / "model_comparison_selection_cv.csv",
    COMPARISONS_DIR / "model_comparison_selection_cv.json",
    FIGURES_DIR / "all_models_comparison_cv.png",
    FIGURES_DIR / "final_holdout_cm_recording.png",
    FIGURES_DIR / "final_holdout_cm_window.png",
    FINAL_MODELS_DIR / "best_model.pt",
    FINAL_MODELS_DIR / "best_model_info.json",
    HOLDOUT_DIR / "final_holdout_metrics.json",
    HOLDOUT_DIR / "final_holdout_recording_predictions.csv",
    HOLDOUT_DIR / "holdout_final_ensemble.npz",
    CORRECTED_FINAL_DIR / "best_model_info.json",
    Path("results/corrected/experiment_manifest.json"),
]
for name in MODEL_NAMES:
    REQUIRED += [
        METRICS_DIR / f"{name}_val_metrics.json",
        FIGURES_DIR / f"{name}_cv_condition_cm_recording.png",
    ]


def main() -> None:
    missing = [str(p) for p in REQUIRED if not p.exists()]
    if missing:
        raise SystemExit("MISSING ARTIFACTS:\n" + "\n".join(missing))

    # Verify no failed or missing training-unit result artifacts.
    bad_units = []
    unit_dirs = (ABLATIONS_DIR, CV_DIR, HOLDOUT_DIR)
    for unit_dir in unit_dirs:
        for p in sorted(unit_dir.glob("*.json")):
            data = load_json(p)
            if isinstance(data, dict) and data.get("status") == "error":
                bad_units.append(str(p))
            is_budget = bool(re.fullmatch(r"final_budget_s\d+\.json", p.name)) or p.name.endswith("_budget.json")
            is_unit = (
                (unit_dir == ABLATIONS_DIR and p.name.startswith("abl_"))
                or (unit_dir == CV_DIR and re.search(r"(?:_s\d+_f\d+|_s\d+_budget)\.json$", p.name))
                or (unit_dir == HOLDOUT_DIR and re.fullmatch(r"final_[a-z_]+_s\d+\.json", p.name))
            )
            if is_unit:
                if not isinstance(data, dict) or data.get("status") != "ok":
                    bad_units.append(str(p))
                if not is_budget and not p.with_suffix(".npz").exists():
                    bad_units.append(f"missing {p.with_suffix('.npz')}")
    if bad_units:
        raise SystemExit("FAILED/MISSING UNITS:\n" + "\n".join(bad_units))

    comp = pd.read_csv(COMPARISONS_DIR / "model_comparison_selection_cv.csv")
    decision = load_json(METRICS_DIR / "protocol_decision.json")
    best = load_json(FINAL_MODELS_DIR / "best_model_info.json")
    cv = pd.read_csv(METRICS_DIR / "cv_condition_group_summary.csv")
    abl = pd.DataFrame(load_json(METRICS_DIR / "ablations_corrected_summary.json"))
    holdout = load_json(METRICS_DIR / "final_holdout_metrics.json")
    ho_ids = holdout_ids()

    assert len(comp) == 6 and set(comp["model"]) == set(MODEL_NAMES)
    assert len(cv) == 6 and set(cv["model"]) == set(MODEL_NAMES)
    assert int(comp["cv_num_recordings"].unique().tolist()[0]) == 27
    assert comp["cv_rec_macro_f1_mean"].notna().all()
    assert int(comp["selected_final_model"].sum()) == 1
    assert str(comp.loc[comp["selected_final_model"], "model"].iloc[0]) == best["selected_model"]
    assert best["selected_model"] == holdout["model_name"]
    assert "test_rec_macro_f1" not in comp.columns
    assert holdout["evaluation"] == "single final evaluation on untouched 13-recording holdout"
    assert holdout["recording_level"]["num_recordings"] == 13
    assert "bootstrap" in holdout["recording_level"]
    assert "recording_level_detection" in holdout
    assert "recording_level_fault_only_supplementary" in holdout
    assert len(holdout["per_seed"]) == 3
    assert len(abl) >= 20

    # Enforce holdout exclusion from every CV/selection/ablation unit.
    for p in sorted(ABLATIONS_DIR.glob("abl_*.json")):
        cfg = load_json(p).get("config", {})
        for key in ("train_recordings", "eval_recordings", "budget_recordings"):
            if key in cfg:
                assert not (set(cfg[key]) & set(ho_ids)), f"Holdout leaked into {p} ({key})"
    for p in sorted(CV_DIR.glob("cv_*.json")):
        cfg = load_json(p).get("config", {})
        for key in ("train_recordings", "eval_recordings", "budget_recordings"):
            if key in cfg:
                assert not (set(cfg[key]) & set(ho_ids)), f"Holdout leaked into {p} ({key})"
    for p in sorted(HOLDOUT_DIR.glob("final_*.json")):
        if not re.fullmatch(r"final_(?:[a-z_]+_)?s\d+\.json", p.name):
            continue
        cfg = load_json(p).get("config", {})
        assert not (set(cfg["train_recordings"]) & set(ho_ids)), f"Holdout leaked into training of {p}"
        if "final_budget_" not in p.name:
            assert set(cfg["eval_recordings"]) == set(ho_ids), f"Final holdout eval mismatch in {p}"
    ens = np.load(HOLDOUT_DIR / "holdout_final_ensemble.npz")
    assert sorted(int(x) for x in np.unique(ens["recording_ids"])) == ho_ids
    pred_df = pd.read_csv(HOLDOUT_DIR / "final_holdout_recording_predictions.csv")
    assert len(pred_df) == 13

    readme = Path("README.md").read_text(encoding="utf-8")
    assert "<!-- CORRECTED_RESULTS_START -->" in readme
    corrected_section = readme.split("<!-- CORRECTED_RESULTS_START -->")[1].split("<!-- CORRECTED_RESULTS_END -->")[0]
    assert "model_comparison_test.csv" not in corrected_section
    assert "Untouched 0.021\" + Normal 100 Holdout" in corrected_section
    assert "Single Frozen Model" in corrected_section

    print("ALL CORRECTED ARTIFACTS VERIFIED")
    print("Frozen protocol:", decision["protocol"], "| imbalance:", decision["imbalance_strategy"],
          "| gain_aug:", decision["gain_augmentation"], "| exclude_mean:", decision["exclude_mean"])
    print("Selected final model (27-recording selection-pool CV only):", best["selected_model"])
    print(comp[["model", "cv_rec_macro_f1_mean", "cv_rec_macro_f1_std", "cv_rec_ensemble_ci_low",
                "cv_rec_ensemble_ci_high", "cv_detection_balanced_accuracy",
                "cv_normal_false_alarms", "cv_missed_faults", "selected_final_model"]].to_string(index=False))
    h = holdout["ensemble_summary"]
    print(f"FINAL HOLDOUT (evaluated once): rec_F1={h['test_rec_macro_f1']:.4f} "
          f"[{h['test_rec_macro_f1_ci_low']:.3f}, {h['test_rec_macro_f1_ci_high']:.3f}] | "
          f"bAcc={h['test_rec_balanced_accuracy']:.4f} | "
          f"det_bAcc={h['test_detection_balanced_accuracy']:.4f} | "
          f"false_alarms={h['test_normal_false_alarms']} | missed_faults={h['test_missed_faults']}")


if __name__ == "__main__":
    main()
