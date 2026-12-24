"""Synchronize the README results block with active corrected metrics artifacts."""

from pathlib import Path

import pandas as pd

from config.params import COMPARISONS_DIR, FINAL_MODELS_DIR, METRICS_DIR
from src.utils.io import load_json

START = "<!-- CORRECTED_RESULTS_START -->"
END = "<!-- CORRECTED_RESULTS_END -->"


def build_results_markdown() -> str:
    comp = pd.read_csv(COMPARISONS_DIR / "model_comparison_selection_cv.csv")
    decision = load_json(METRICS_DIR / "protocol_decision.json")
    selection_info = load_json(FINAL_MODELS_DIR / "best_model_info.json")
    holdout = load_json(METRICS_DIR / "final_holdout_metrics.json")
    h = holdout["ensemble_summary"]
    amp = pd.DataFrame(load_json(METRICS_DIR / "ablations_corrected_summary.json"))
    amp_cnn = amp[(amp["ablation"] == "amplitude_shortcut") & (amp["model"] == "cnn1d")]
    imba_cnn = amp[(amp["ablation"] == "imbalance_strategy") & (amp["model"] == "cnn1d")]

    lines = [
        START,
        "",
        f"**Frozen protocol (selection-pool validation only):** normalization = `{decision['protocol']}`, "
        f"imbalance = `{decision['imbalance_strategy']}`, gain augmentation = `{decision['gain_augmentation']}`, "
        f"ANN DC mean excluded = `{decision['exclude_mean']}`, seeds = `{decision['seeds']}`.",
        "",
        "### Six-Model Fair Comparison — 2-Fold Condition-Grouped CV on the 27-Recording Selection Pool (3 Seeds)",
        "",
        "| Model | OOF Rec Macro-F1 (3-seed mean ± std) | OOF Rec Macro-F1 95% CI | OOF Rec Bal Acc | Detection Bal Acc | Normal False Alarms / Missed Faults | Win Macro-F1 (supplementary) | Selected Final |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for _, r in comp.sort_values("cv_rec_macro_f1_mean", ascending=False).iterrows():
        lines.append(
            f"| `{r['model']}` | {r['cv_rec_macro_f1_mean']:.4f} ± {r['cv_rec_macro_f1_std']:.4f} "
            f"| [{r['cv_rec_ensemble_ci_low']:.3f}, {r['cv_rec_ensemble_ci_high']:.3f}] "
            f"| {r['cv_rec_balanced_accuracy']:.4f} "
            f"| {r['cv_detection_balanced_accuracy']:.4f} "
            f"| {int(r['cv_normal_false_alarms'])} / {int(r['cv_missed_faults'])} "
            f"| {r['cv_win_macro_f1']:.4f} "
            f"| {'**YES**' if bool(r['selected_final_model']) else ''} |"
        )

    lines += [
        "",
        f"Selection criterion: {selection_info['selection_criterion']}",
        "",
        f"### Untouched 0.021\" + Normal 100 Holdout — Single Frozen Model (`{holdout['model_name']}`, Evaluated Once)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Recording Macro-F1 (primary) | {h['test_rec_macro_f1']:.4f} [{h['test_rec_macro_f1_ci_low']:.3f}, {h['test_rec_macro_f1_ci_high']:.3f}] (95% bootstrap CI) |",
        f"| Recording Accuracy | {holdout['recording_level']['accuracy']:.4f} |",
        f"| Recording Balanced Accuracy | {h['test_rec_balanced_accuracy']:.4f} |",
        f"| Healthy-vs-Fault Detection Balanced Accuracy | {h['test_detection_balanced_accuracy']:.4f} |",
        f"| Normal False Alarms / Missed Faults | {int(h['test_normal_false_alarms'])} / {int(h['test_missed_faults'])} |",
        f"| Window Macro-F1 (diagnostic only) | {h['test_win_macro_f1']:.4f} |",
        "",
        "### Amplitude-Shortcut Controlled Ablation (CNN1D, 2-Fold Condition-Grouped Selection-Pool CV)",
        "",
        "| Protocol | Rec Macro-F1 | Rec Balanced Acc | Detection Balanced Acc | Normal False Alarms / Missed Faults |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in amp_cnn.iterrows():
        lines.append(
            f"| `{r['variant']}` | {r['val_rec_macro_f1']:.4f} | {r['val_rec_balanced_accuracy']:.4f} "
            f"| {r['val_detection_balanced_accuracy']:.4f} | {int(r['val_normal_false_alarms'])} / {int(r['val_missed_faults'])} |"
        )

    lines += [
        "",
        "### Recording-Imbalance Controlled Ablation (CNN1D, same CV)",
        "",
        "| Strategy | Rec Macro-F1 | Rec Balanced Acc | Detection Balanced Acc |",
        "|---|---:|---:|---:|",
    ]
    for _, r in imba_cnn.iterrows():
        lines.append(
            f"| `{r['variant']}` | {r['val_rec_macro_f1']:.4f} | {r['val_rec_balanced_accuracy']:.4f} "
            f"| {r['val_detection_balanced_accuracy']:.4f} |"
        )

    lines += [
        "",
        "All comparison and ablation scores come from saved prediction arrays on the 27-recording selection pool; "
        "the 13-recording 0.021\" + Normal 100 holdout was evaluated exactly once on the single frozen model "
        "after protocol and architecture selection. See `results/comparisons/model_comparison_selection_cv.csv` "
        "and `results/metrics/final_holdout_metrics.json` for full artifacts.",
        END,
    ]
    return "\n".join(lines)


def update_readme(readme_path: Path | str = Path("README.md")) -> None:
    path = Path(readme_path)
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        return
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    path.write_text(before + build_results_markdown() + after, encoding="utf-8")


if __name__ == "__main__":
    update_readme()
