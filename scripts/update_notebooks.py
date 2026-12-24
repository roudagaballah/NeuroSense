"""Synchronize all 8 notebooks with the corrected, leakage-controlled experiment artifacts."""

import json
from pathlib import Path
from typing import Any

NOTEBOOKS_DIR = Path("notebooks")


def _set_cell(cell: dict[str, Any], text: str) -> None:
    lines = text.rstrip("\n").split("\n")
    cell["source"] = [line + "\n" for line in lines[:-1]] + [lines[-1]]
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None


def _code_cell(text: str) -> dict[str, Any]:
    cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": []}
    _set_cell(cell, text)
    return cell


def _md_cell(text: str) -> dict[str, Any]:
    cell = {"cell_type": "markdown", "metadata": {}, "source": []}
    _set_cell(cell, text)
    return cell


def _notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _load(name: str) -> dict[str, Any]:
    return json.loads((NOTEBOOKS_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, nb: dict[str, Any]) -> None:
    (NOTEBOOKS_DIR / name).write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _refresh_existing(name: str, md: dict[int, str] | None = None, code: dict[int, str] | None = None) -> None:
    nb = _load(name)
    for idx, text in (md or {}).items():
        if idx >= len(nb["cells"]):
            raise IndexError(f"{name}: markdown cell {idx} out of range")
        _set_cell(nb["cells"][idx], text)
    for idx, text in (code or {}).items():
        if idx >= len(nb["cells"]):
            raise IndexError(f"{name}: code cell {idx} out of range")
        _set_cell(nb["cells"][idx], text)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    _save(name, nb)


def _artifact_loader() -> str:
    return """import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from config.params import COMPARISONS_DIR, FIGURES_DIR, FINAL_MODELS_DIR, METRICS_DIR
from src.utils.io import load_json

UNIT_CKPT_DIR = Path('results/corrected/checkpoints')
comp = pd.read_csv(COMPARISONS_DIR / 'model_comparison_selection_cv.csv')
cv = pd.read_csv(METRICS_DIR / 'cv_condition_group_summary.csv')
decision = load_json(METRICS_DIR / 'protocol_decision.json')
holdout = load_json(METRICS_DIR / 'final_holdout_metrics.json')
best_info = load_json(FINAL_MODELS_DIR / 'best_model_info.json')
"""


def _model_unit_report(names: tuple[str, ...]) -> str:
    rows_code = "\n".join(
        [
            "rows = []",
            "for m_name in ('" + "', '".join(names) + "'):",
            "    tag = f'cv_{m_name}_s42_f0'",
            "    unit_dir = UNIT_CKPT_DIR / tag",
            "    summ = load_json(unit_dir / f'{tag}_train_summary.json')",
            "    hist = load_json(unit_dir / f'{tag}_history.json')",
            "    val_m = load_json(METRICS_DIR / f'{m_name}_val_metrics.json')",
            "    rec = val_m['recording_level']",
            "    rows.append({",
            "        'model': m_name.upper(),",
            "        'params': summ['trainable_params'],",
            "        'epochs_run': summ['epochs_run'],",
            "        'cv_rec_macro_f1': rec['macro_f1'],",
            "        'cv_rec_balanced_accuracy': rec['balanced_accuracy'],",
            "        'cv_detection_balanced_accuracy': val_m['recording_level_detection']['balanced_accuracy'],",
            "        'cv_win_macro_f1': val_m['window_level']['macro_f1'],",
            "        'train_loss_final': round(hist['train_loss'][-1], 4),",
            "        'monitor_loss_final': round(hist['val_loss'][-1], 4),",
            "    })",
            "display(pd.DataFrame(rows))",
        ]
    )
    fig_code = "\n".join(
        [
            "for m_name in ('" + "', '".join(names) + "'):",
            "    p = FIGURES_DIR / f'{m_name}_cv_condition_cm_recording.png'",
            "    if p.exists():",
            "        from IPython.display import Image",
            "        print(f'=== {m_name.upper()} Selection-Pool CV OOF Recording Confusion Matrix ===')",
            "        display(Image(filename=str(p), width=380))",
        ]
    )
    return rows_code + "\n\n" + fig_code


def update_all() -> None:
    _refresh_existing(
        "02_preprocessing_and_splitting.ipynb",
        md={
            40: """**Observation:** Fault classes exhibit higher `>5 sigma` sample percentages than `Normal` because bearing fault impulses appear as sharp high-amplitude spikes. Clipping outliers would destroy fault signatures and is rejected.

Normal raw RMS (0.0643–0.0738) is strictly below all fault RMS (min 0.0936), so train-fitted global Z-score leaves a separable amplitude/DC gap. This is an **amplitude shortcut**, not a robust fault signature. Notebook 07 / `scripts/run_corrected_pipeline.py --stage ablations` quantifies it via five controlled normalization protocols and training-only gain augmentation; the final protocol is frozen on selection-pool validation only (`results/corrected/protocol_decision.json`, mirrored to `results/metrics/protocol_decision.json`).""",
            43: """**Key Scientific Constraint:**
- Only **4 Normal recordings** exist (`97`–`100`), all from one healthy bearing at loads 0–3 HP with no fault diameter. They cannot be assigned a `(class_label, fault_diameter)` condition.
- A physical fault condition is `(class_label, fault_diameter)` (9 conditions × 4 loads = 36 recordings). All four loads of one fault condition stay together in the same split/fold.
- **Untouched holdout (13 recordings):** all 0.021" faults (12) + Normal `100`, evaluated exactly once on the frozen final model. **Selection pool (27 recordings):** 0.007"/0.014" faults + Normal `97`–`99`.
- **Primary 2-fold condition-grouped CV:** strictly within the 27-recording selection pool; fold 0 train (13) / validation (14) matches `create_condition_group_holdout_split`, fold 1 swaps the two diameters. Normal is grouped per recording so every fold remains 4-class. The 3-fold all-40 grouping is retained only as a complementary diagnostic.""",
            47: """## 10. Final Preprocessing Decisions Summary
1. **Channel:** `DE` (Drive End), 100% present across all 40 recordings.
2. **Cleaning:** Non-finite check + linear interpolation fallback (0 invalid samples observed).
3. **Resampling:** Polyphase anti-aliasing resampling (`resample_poly`) converting 48 kHz Normal signals to 12,000 Hz, with per-recording rate/RPM validation.
4. **Filtering & Outliers:** No destructive bandpass/lowpass filtering (`APPLY_FILTERING = False`) and no amplitude clipping so transient fault spikes remain intact.
5. **Splitting:** 2-fold condition-grouped CV inside the 27-recording selection pool, 13-recording untouched holdout, and complementary leave-one-load-out CV saved to `results/splits/` with `split_verification.json`.
6. **Normalization:** Five controlled protocols implemented in `src/normalization.py`; global statistics fitted strictly on training recordings and the final protocol chosen on selection-pool validation only.""",
        },
    )

    _refresh_existing(
        "04_feature_engineering_and_ann.ipynb",
        md={
            8: """## 4. Custom PyTorch ANN Hyperparameter Experiments
Compare hidden layer configurations, dropout, learning rate, and feature sets on condition-grouped selection-pool validation folds with a train-only `StandardScaler`. The `mean` DC feature is excluded (`FEATURE_EXCLUDE_MEAN = True`, 17 active features) to remove the Normal-vs-fault amplitude shortcut.""",
            12: """## 6. Notebook 04 Conclusions
- The ANN uses **17** handcrafted time/FFT features (`mean` DC offset excluded); feature scaling is fitted inside each training partition and stored in the checkpoint.
- Corrected ANN 2-fold selection-pool CV metrics with 95% bootstrap CIs are loaded from `results/comparisons/model_comparison_selection_cv.csv` and `results/metrics/ann_val_metrics.json`. Never quote the archived leaky baseline (1.0000) as generalization performance.""",
        },
        code={
            11: _artifact_loader()
            + """
tag = 'cv_ann_s42_f0'
summ = load_json(UNIT_CKPT_DIR / tag / f'{tag}_train_summary.json')
val_m = load_json(METRICS_DIR / 'ann_val_metrics.json')
rec = val_m['recording_level']
print('Final BearingANN Summary:', {k: summ[k] for k in ('trainable_params', 'epochs_run', 'best_epoch', 'training_time_s')})
print(f"Selection-Pool CV OOF Recording Macro-F1: {rec['macro_f1']:.4f} | "
      f"Balanced Accuracy: {rec['balanced_accuracy']:.4f} | Window Macro-F1 (diagnostic): {val_m['window_level']['macro_f1']:.4f}")
print('\\nRecording-Level Classification Report:')
print(rec['classification_report'])
for fig_name in ('ann_cv_condition_cm_recording.png',):
    p = FIGURES_DIR / fig_name
    if p.exists():
        display(Image(filename=str(p)))"""
        },
    )

    _refresh_existing(
        "05_cnn_models.ipynb",
        md={
            10: """## 6. Notebook 05 Conclusions
- `CNN1D` and `RNN` are trained under the same 2-fold condition-grouped selection-pool CV, selection-pool inner epoch budget, and frozen normalization/imbalance protocol as all other models.
- Corrected unseen-diameter CV and final-holdout results are loaded from `results/metrics/cv_condition_group_summary.csv` and `results/metrics/final_holdout_metrics.json` in Notebook 07. The archived 1.0000 baseline came from same-diameter condition leakage.""",
        },
        code={9: _artifact_loader() + "\n\n" + _model_unit_report(("cnn1d", "rnn"))},
    )

    _refresh_existing(
        "06_recurrent_models.ipynb",
        md={
            9: """## 5. Notebook 06 Conclusions
- LSTM, GRU, Simple RNN, and CNN-LSTM share identical 2-fold condition-grouped selection-pool partitions, non-overlapping evaluation windows, and recording-level endpoints.
- Corrected multi-seed CV and single-frozen-model holdout metrics are loaded from `results/metrics/cv_condition_group_summary.csv` and `results/comparisons/model_comparison_selection_cv.csv`. The archived 1.0000 baseline is not a valid generalization estimate.""",
        },
        code={8: _artifact_loader() + "\n\n" + _model_unit_report(("lstm", "gru", "cnn_lstm"))},
    )

    nb07 = _notebook([
        _md_cell("""# 07. Corrected Training, Evaluation & Model Comparison

> The original leaky baseline (1.0000 validation/test, 0.9990 4-fold CV) is archived in `results/baseline_archive/` and `models/baseline_archive/`. It failed because same-diameter fault siblings appeared in multiple splits. This notebook reproduces the **corrected, leakage-controlled** evaluation directly from saved artifacts.

## 1. Protocol Summary
- **Condition grouping:** `(class_label, fault_diameter)`; Normal (`97`–`100`, one healthy bearing) grouped per recording.
- **Untouched holdout:** 0.021" faults (12) + Normal `100` (13 recordings), evaluated once after selection.
- **Primary CV:** 2-fold condition-grouped nested CV strictly within the 27-recording selection pool, 3 seeds (42, 123, 2024), epoch budget from a condition-grouped inner split of the selection pool fixed for both outer folds.
- **Primary endpoint:** recording-level Macro-F1 with 95% recording-cluster bootstrap CIs; healthy-vs-fault detection and 4×4 confusion matrices as secondary diagnostics.
- **Windowing:** 1024-sample windows, 50% overlap in training, **non-overlapping** evaluation windows."""),
        _code_cell(_artifact_loader() + """print('Frozen protocol (selection-pool validation only):', decision['protocol'], '/', decision['imbalance_strategy'])
print('Selected final model (selection-pool CV only):', best_info['selected_model'].upper())
display(comp[['model', 'cv_rec_macro_f1_mean', 'cv_rec_macro_f1_std',
              'cv_rec_ensemble_ci_low', 'cv_rec_ensemble_ci_high',
              'cv_detection_balanced_accuracy', 'cv_normal_false_alarms', 'cv_missed_faults',
              'cv_win_macro_f1', 'selected_final_model']])"""),
        _md_cell("""## 2. Condition-Grouped Nested CV (27-recording selection pool out-of-fold)
Each outer fold withholds one fault diameter per fault class (0.007" vs 0.014"); the epoch budget comes exclusively from an inner condition-grouped split of the selection pool and is held fixed for both outer folds."""),
        _code_cell("""display(cv)
if (FIGURES_DIR / 'all_models_comparison_cv.png').exists():
    from IPython.display import Image
    display(Image(filename=str(FIGURES_DIR / 'all_models_comparison_cv.png')))"""),
        _md_cell("""## 3. Controlled Amplitude-Shortcut & Imbalance Ablations
Run on the 27-recording selection pool (2-fold condition-grouped CV); the untouched 0.021" holdout is never used."""),
        _code_cell("""abl = pd.DataFrame(load_json(METRICS_DIR / 'ablations_corrected_summary.json'))
diag = load_json(METRICS_DIR / 'amplitude_diagnostics.json')
display(abl[['ablation', 'variant', 'model', 'protocol', 'val_rec_macro_f1',
             'val_rec_balanced_accuracy', 'val_detection_balanced_accuracy',
             'val_normal_false_alarms', 'val_missed_faults']])
display(pd.DataFrame([{'protocol': p, **v} for p, v in diag['protocols'].items()]))"""),
        _md_cell("""## 4. Untouched Holdout Diagnostics — Single Frozen Model (Evaluated Once)
The 13-recording holdout was evaluated once on the frozen final model (`best_info['selected_model']`) after protocol and architecture selection. No other architecture was evaluated on the holdout."""),
        _code_cell("""from IPython.display import Image

rec = holdout['recording_level']
det = holdout['recording_level_detection']
boot = rec['bootstrap']['macro_f1']
print(f"{holdout['model_name'].upper()} | rec Macro-F1={rec['macro_f1']:.4f} "
      f"[{boot['ci_lower']:.3f}, {boot['ci_upper']:.3f}] | "
      f"rec BalAcc={rec['balanced_accuracy']:.4f} | "
      f"detection BalAcc={det['balanced_accuracy']:.4f} | "
      f"Normal FA={det['normal_false_alarms']} | missed faults={det['missed_faults']}")
print(rec['classification_report'])
for fig_name in ('final_holdout_cm_recording.png', 'final_holdout_cm_window.png'):
    p = FIGURES_DIR / fig_name
    if p.exists():
        display(Image(filename=str(p), width=380))"""),
        _md_cell("""## 5. Conclusions
- Model selection is based on 2-fold condition-grouped selection-pool CV out-of-fold recording-level Macro-F1 (3-seed mean) and selection-pool validation only; the untouched holdout is reported separately and never used for selection.
- Wide recording-level bootstrap CIs reflect the small number of independent recordings (40 total, 13 holdout); small model differences are not statistically decisive.
- Window-level and fault-only conditional scores are diagnostic/supplementary, never headline generalization claims."""),
    ])
    _save("07_training_evaluation_and_comparison.ipynb", nb07)

    nb08 = _notebook([
        _md_cell("""# 08. Final Experimental Summary (Corrected, Leakage-Controlled)

All numbers in this notebook are read from active corrected artifacts produced by `python -m scripts.run_corrected_pipeline --stage all`. The earlier near-perfect baseline is archived under `results/baseline_archive/` for audit only."""),
        _code_cell(_artifact_loader() + """print('Frozen final model (selection-pool CV only):', best_info['selected_model'].upper())
print('Protocol:', decision['protocol'], '| imbalance:', decision['imbalance_strategy'],
      '| gain augmentation:', decision['gain_augmentation'], '| seeds:', decision['seeds'])
print('Selection criterion:', best_info['selection_criterion'])"""),
        _md_cell("""## 1. Physical Recording Independence & Split Verification
40 recordings = 9 fault conditions × 4 loads + 1 healthy bearing × 4 loads. All four loads of one fault condition share a split/fold; Normal is grouped per recording because it has no fault diameter."""),
        _code_cell("""from config.params import SPLITS_DIR

checks = load_json(SPLITS_DIR / 'split_verification.json')
print('Holdout checks:', checks['holdout']['train_val_test_recording_overlap'],
      'recording overlap,', checks['holdout']['fault_condition_overlap'], 'fault-condition overlap')
print('Test recordings:', checks['holdout']['test_recordings'])
display(pd.read_csv(SPLITS_DIR / 'condition_group_holdout.csv')[['recording_id', 'class_label', 'fault_diameter', 'load_hp', 'split']])"""),
        _md_cell("""## 2. Six-Model Comparison — Selection-Pool Condition-Grouped CV"""),
        _code_cell("""display(comp)
from IPython.display import Image
if (FIGURES_DIR / 'all_models_comparison_cv.png').exists():
    display(Image(filename=str(FIGURES_DIR / 'all_models_comparison_cv.png')))"""),
        _md_cell("""## 3. Controlled Ablations (Selection Pool Only)
Amplitude-shortcut normalization protocols and recording-imbalance strategies are compared on the 27-recording selection pool with 2-fold condition-grouped CV; the 0.021" holdout is untouched."""),
        _code_cell("""abl = pd.DataFrame(load_json(METRICS_DIR / 'ablations_corrected_summary.json'))
display(abl.groupby(['ablation', 'variant', 'model'])[['val_rec_macro_f1', 'val_rec_balanced_accuracy',
       'val_detection_balanced_accuracy']].mean().round(4))"""),
        _md_cell("""## 4. Single Frozen Final Holdout Evaluation"""),
        _code_cell("""rec = holdout['recording_level']
det = holdout['recording_level_detection']
boot = rec['bootstrap']['macro_f1']
print(f"Model: {holdout['model_name'].upper()} | Recording Macro-F1: {rec['macro_f1']:.4f} "
      f"[{boot['ci_lower']:.3f}, {boot['ci_upper']:.3f}] | Balanced Accuracy: {rec['balanced_accuracy']:.4f}")
print(f"Detection Balanced Accuracy: {det['balanced_accuracy']:.4f} | "
      f"Normal False Alarms: {det['normal_false_alarms']} | Missed Faults: {det['missed_faults']}")
display(pd.DataFrame(rec['per_recording']))"""),
        _md_cell("""## 5. Final Conclusions & Limitations
1. **Primary endpoint:** recording-level Macro-F1 with 95% recording-cluster bootstrap CIs on the 13-recording untouched 0.021" + Normal 100 holdout, supported by 2-fold condition-grouped nested CV strictly within the 27-recording selection pool (3 seeds).
2. **Model choice:** frozen on CV/validation only; holdout results are reported once for the single selected model after selection.
3. **Limitations:**
   - All 4 Normal recordings come from a single healthy bearing at loads 0–3 HP; Normal is grouped per recording, so unseen-condition generalization strictly applies to fault conditions.
   - Small sample size (40 recordings total, 13 holdout) yields wide CIs; small differences between architectures are not statistically decisive.
   - CWRU laboratory signals have much higher SNR than field industrial machinery.
   - Amplitude/DC differences between Normal and fault recordings are addressed via controlled normalization/gain ablations and recording-level endpoints, not eliminated.
"""),
    ])
    _save("08_final_experimental_summary.ipynb", nb08)
    for name in ("01_data_understanding_and_loading.ipynb", "03_windowing_and_dataset_preparation.ipynb"):
        nb = _load(name)
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
        _save(name, nb)
    print("Updated notebooks 01-08.")


if __name__ == "__main__":
    update_all()
