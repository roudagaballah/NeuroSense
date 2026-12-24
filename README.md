# NeuroSense — Intelligent Bearing Fault Diagnosis Using Deep Learning

NeuroSense is an end-to-end deep-learning system for rolling-element bearing fault diagnosis using Drive-End (DE) vibration signals from the **Case Western Reserve University (CWRU) Bearing Data Center** dataset. The current evaluation protocol is leakage-controlled: fault conditions are never shared across splits or CV folds, and the final untouched holdout is evaluated once after all protocol and model choices are frozen.

> **Baseline archive:** the earlier near-perfect results (1.0000 holdout / 0.9990 CV) were caused by same-diameter fault-condition leakage across splits. Those artifacts are preserved unchanged under `results/baseline_archive/` and `models/baseline_archive/` for comparison only; they are **not** valid generalization estimates. See `results/baseline_archive/BASELINE_ARCHIVE_INFO.json`.

## 1. Project Overview & Problem Statement

Rolling-element bearing defects are a leading cause of rotating machinery failure. The primary diagnostic objective of NeuroSense is **3-class bearing fault classification** (`Inner_Race`, `Ball`, `Outer_Race`), while retaining `Normal` as a **healthy-state detection class** so the system recognizes healthy bearings instead of falsely assigning a fault label:

| Class ID | Class Label | Diagnostic Role | Original MAT Recordings |
|---:|---|---|---:|
| 0 | `Normal` | Healthy-state detection | 4 (`97`–`100`) |
| 1 | `Inner_Race` | Primary fault class (0.007", 0.014", 0.021") | 12 |
| 2 | `Ball` | Primary fault class (0.007", 0.014", 0.021") | 12 |
| 3 | `Outer_Race` | Primary fault class (0.007", 0.014", 0.021") | 12 |
| **Total** | **4 Classes** | **3 fault classes + 1 healthy class** | **40** |

Fault severity (0.007", 0.014", 0.021") and motor load (0–3 HP) are preserved as metadata. The 40 recordings represent **10 physical bearing conditions** (1 healthy bearing + 9 faulted bearings recorded at 4 loads). A physical *fault condition* is `(class_label, fault_diameter)`; all four loads of one fault condition are inseparable for unseen-fault generalization and must stay in the same split/fold.

## 2. Dataset Validation & Distribution

All 40 original `.mat` files in `data/raw/CWRU/` are validated by `src/data/data.py`:
- **Channel Availability:** `DE` (40/40, 100%), `FE` (40/40, 100%), `BA` (36/40, 90% — absent in Normal `97`–`100`), `RPM` (38/40, 95% — absent in Normal `98`, `99`).
- **Sampling Frequencies:** Normal recordings (`97`–`100`) were acquired at **48,000 Hz** (`97.mat` is 5.082 s; `98`–`100.mat` are ~10.1 s), while all 36 faulty recordings were acquired at **12,000 Hz** (~10.1–10.2 s).
- **Signal Integrity:** 0 `NaN` and 0 `Inf` samples across all 40 DE signals.
- **Acoustic shortcut:** raw Normal RMS (0.0643–0.0738) is strictly below all fault RMS (min 0.0936), so global z-score leaves a separable amplitude gap. Controlled normalization/gain-ablation protocols and recording-level endpoints are used to manage this shortcut.

## 3. Repository Architecture

```text
NeuroSense/
├── config/
│   └── params.py                        # Centralized paths, protocols, splits & hyperparameters
├── data/
│   ├── raw/CWRU/                        # 40 original .mat recordings
│   └── processed/
│       ├── metadata/                    # Validated cwru_metadata.csv & metadata.csv
│       ├── splits/                      # Condition-grouped holdout/CV/load-out splits + verification
│       ├── windowed_dataset/            # Train/Val/Test .npy arrays & window metadata
│       └── features/                    # 17 active handcrafted features (DC mean excluded) + scaler
├── notebooks/                           # 01–08 data, preprocessing, models, evaluation & summary
├── src/
│   ├── data/                            # data.py, labeling.py, splitting.py
│   ├── models/                          # base.py, ann.py, cnn.py, cnn1d.py, rnn.py, lstm.py, gru.py, cnn_lstm.py, registry.py
│   ├── utils/                           # device.py, io.py, seed.py
│   ├── normalization.py                 # Five controlled normalization protocols
│   ├── cv.py                            # Condition-grouped nested-CV partition & inner epoch budget
│   ├── data_loader.py, metadata.py, preprocessing.py, windowing.py, augmentation.py
│   ├── dataset.py, dataloader.py, features_extraction.py, training.py
│   ├── evaluation.py, comparison.py, inference.py
├── scripts/                             # prepare_data.py, build_features.py, run_corrected_pipeline.py,
│                                        # experiment_worker.py, assemble_corrected_results.py,
│                                        # train_models.py, evaluate_models.py, compare_models.py, run_ablations.py
├── models/
│   ├── baseline_archive/                # Untouched original checkpoints
│   ├── checkpoints/                     # Corrected checkpoints, histories & summaries
│   └── final/                           # Corrected best_model.pt + best_model_info.json
├── results/
│   ├── baseline_archive/                # Untouched original metrics
│   ├── corrected/                       # Ablations, CV, selection, holdout, isolated unit results
│   ├── metrics/                         # Active recording-primary metrics & diagnostics
│   ├── figures/                         # Confusion matrices, learning curves & comparison plots
│   ├── comparisons/                     # model_comparison_selection_cv.csv / .json
│   └── logs/                            # Training logs
├── app/                                 # Streamlit app & modular components
├── tests/                               # Pytest unit, leakage, e2e & Streamlit AppTest suite
├── main.py                              # Unified CLI entry point
├── requirements.txt
└── .gitignore
```

## 4. Scientific Methodology

### Signal Processing (`src/preprocessing.py`, `src/normalization.py`)
1. **Primary Channel:** Drive End (`DE`), 100% present across all 40 recordings.
2. **Consistency Checks:** finite values, per-recording sampling rate and RPM consistency with load; Normal 48 kHz signals are anti-aliased and resampled to **12,000 Hz** via `scipy.signal.resample_poly(up=1, down=4)`. `APPLY_FILTERING = False` by default (filters remove fault-impact energy).
3. **Controlled Normalization Protocols:** `global_zscore`, `centered_global_zscore`, `per_recording_zscore`, `per_window_zscore`, `global_zscore_gain_aug` (training-only random gain in `(0.5, 2.0)`). Global statistics are fitted **exclusively on training recordings**; the final protocol is chosen from validation-only ablations (`results/metrics/protocol_decision.json`). `config/params.py` centralizes all dynamic paths, split definitions, windowing, model architectures, and legacy exploratory defaults (`NORMALIZATION_PROTOCOL = "global_zscore"`); the **frozen corrected protocol** overrides those defaults at runtime (`per_window_zscore`, `exclude_mean=True`, `batch_size=64`, `max_epochs=15`, `recording_balanced_sampler`, gain augmentation) and is stored in both `protocol_decision.json` and every corrected checkpoint, which `src/inference.py` reads directly.

### Condition-Grouped Splitting (`src/data/splitting.py`)
- **Untouched Holdout (13 recordings):** all 0.021" fault recordings (3 fault classes × 4 loads = 12) + Normal `100`. This is an unseen fault diameter; it is evaluated **once** after protocol and model selection.
- **Selection Pool (27 recordings):** 0.007" and 0.014" faults + Normal `97`–`99`, split by 2-fold condition-grouped CV for validation-only selection/ablations.
- **Primary CV (2-fold condition-grouped, 27-recording selection pool only):** each outer fold withholds one fault diameter per fault class (0.007" vs 0.014"), measuring unseen-fault-condition generalization. Because each outer-training partition has only one fault condition per class, epoch budgets come from a **condition-grouped inner split of the selection pool** before any outer fold is trained, and are held fixed for both outer folds; no outer evaluation partition is used for checkpoint selection or early stopping. Explicit assertions exclude all 13 holdout recordings from every CV, ablation, budget, and selection unit.
- **Complementary 3-fold all-40 condition grouping:** saved for diagnostic coverage only (`condition_group_cv_folds_all40_complementary.csv`), never used for model selection.
- **Complementary 4-fold leave-one-load-out CV:** measures unseen-load generalization only; it intentionally keeps same-condition sibling loads in training and is **never** conflated with unseen-fault generalization.
- **Normal limitation:** Normal `97`–`100` are one healthy bearing at four loads with no diameter, so Normal is grouped per recording to keep every fold 4-class. Normal generalization is therefore to an unseen load of the same healthy bearing, not a new healthy bearing.

### Windowing, Imbalance & Evaluation (`src/windowing.py`, `src/dataloader.py`, `src/evaluation.py`)
- **Configuration:** `WINDOW_SIZE = 1024` (85.3 ms at 12 kHz), `50%` overlap (stride 512) for training; **non-overlapping** windows (`EVALUATION_OVERLAP = 0.0`) for evaluation.
- **Recording-Balanced Imbalance Handling:** four controlled strategies (`none`, `class_weighted_loss`, `recording_balanced_sampler`, `recording_balanced_loss`), never combining weighted loss with a weighted sampler.
- **Primary Endpoint:** **recording-level Macro-F1** (mean-probability pooling over a recording's non-overlapping windows) with 95% recording-cluster bootstrap CIs.
- **Secondary / Diagnostic:** healthy-vs-fault detection balanced accuracy, Normal false alarms, missed faults, 4×4 confusion matrices, window-level metrics (diagnostic only), and fault-only conditional accuracy (supplementary only).

## 5. Six Custom PyTorch Models (Trained From Scratch)

| Model | Input | Key Architecture | Trainable Params |
|---|---|---|---:|
| `ANN` (`BearingANN`) | 17 active handcrafted time + FFT features (DC mean excluded) | MLP (`17 -> 128 -> 64 -> 4`, BatchNorm, ReLU, Dropout 0.3) | 11,204 |
| `CNN1D` | `(B, 1, 1024)` raw window | 4 Conv1d blocks `(16, 32, 64, 128)`, kernels `(15, 9, 5, 3)`, GAP + MLP | 48,660 |
| `RNN` (`SimpleRNNClassifier`) | `(B, 64, 16)` patched window | 2-layer `nn.RNN(tanh, hidden=64)`, mean pool + LayerNorm + MLP | 18,116 |
| `LSTM` (`LSTMClassifier`) | `(B, 64, 16)` patched window | 2-layer Bi-LSTM (`hidden=64`), mean pool + LayerNorm + MLP | 150,084 |
| `GRU` (`GRUClassifier`) | `(B, 64, 16)` patched window | 2-layer Bi-GRU (`hidden=64`), mean pool + LayerNorm + MLP | 114,756 |
| `CNN-LSTM` (`CNNLSTM`) | `(B, 1, 1024)` raw window | 3 Conv1d blocks `(16, 32, 64)` -> `nn.LSTM(hidden=64)` -> MLP | 53,012 |

`src/models/registry.py` additionally registers four auxiliary CNN architectures from `src/models/cnn.py` — `simple_cnn` (`SimpleCNN`, 3,988 params), `wdcnn` (`WDCNN`, 40,664), `multiscale_cnn` (`MultiScaleCNN`, 97,748), and `resnet1d` (`ResNet1D`, 555,924). They are preserved and callable via `build_model(...)`, and `SimpleCNN`/`WDCNN` appear in the exploratory architecture checks in `notebooks/05_cnn_models.ipynb`, but they are **not** part of the six-model fair CV comparison or the frozen final selection.

## 6. Actual Experimental Results

All active metrics are generated by `scripts/run_corrected_pipeline.py` and assembled into `results/comparisons/model_comparison_selection_cv.csv`, `results/metrics/cv_condition_group_summary.csv`, `results/metrics/final_holdout_metrics.json`, and `results/corrected/experiment_manifest.json`. The complete corrected results are shown below (generated from saved artifacts):

<!-- CORRECTED_RESULTS_START -->

**Frozen protocol (selection-pool validation only):** normalization = `per_window_zscore`, imbalance = `recording_balanced_sampler`, gain augmentation = `True`, ANN DC mean excluded = `True`, seeds = `[42, 123, 2024]`.

### Six-Model Fair Comparison — 2-Fold Condition-Grouped CV on the 27-Recording Selection Pool (3 Seeds)

| Model | OOF Rec Macro-F1 (3-seed mean ± std) | OOF Rec Macro-F1 95% CI | OOF Rec Bal Acc | Detection Bal Acc | Normal False Alarms / Missed Faults | Win Macro-F1 (supplementary) | Selected Final |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `gru` | 0.7812 ± 0.0032 | [0.558, 0.896] | 0.7812 | 1.0000 | 0 / 0 | 0.7478 | **YES** |
| `cnn1d` | 0.7443 ± 0.0240 | [0.483, 0.854] | 0.7500 | 1.0000 | 0 / 0 | 0.7390 |  |
| `lstm` | 0.6793 ± 0.0387 | [0.422, 0.796] | 0.7188 | 1.0000 | 0 / 0 | 0.6782 |  |
| `cnn_lstm` | 0.5954 ± 0.0548 | [0.373, 0.680] | 0.6875 | 1.0000 | 0 / 0 | 0.6023 |  |
| `rnn` | 0.5805 ± 0.1332 | [0.369, 0.746] | 0.6562 | 1.0000 | 0 / 0 | 0.5875 |  |
| `ann` | 0.3579 ± 0.0319 | [0.194, 0.504] | 0.4479 | 0.7500 | 1 / 4 | 0.3239 |  |

Selection criterion: Primary: mean 3-seed OOF recording-level Macro-F1 from 2-fold condition-grouped CV strictly within the 27-recording selection pool. Models within 0.02 of the top score are statistically indistinguishable at n=27 recordings, so lower model complexity (fewest trainable parameters), then lower cross-seed std, breaks ties. Protocol/imbalance were frozen on selection-pool validation only; the 13-recording holdout was NEVER used for any selection decision and is evaluated exactly once afterwards.

### Untouched 0.021" + Normal 100 Holdout — Single Frozen Model (`gru`, Evaluated Once)

| Metric | Value |
|---|---:|
| Recording Macro-F1 (primary) | 0.7222 [0.300, 0.914] (95% bootstrap CI) |
| Recording Accuracy | 0.6923 |
| Recording Balanced Accuracy | 0.7500 |
| Healthy-vs-Fault Detection Balanced Accuracy | 1.0000 |
| Normal False Alarms / Missed Faults | 0 / 0 |
| Window Macro-F1 (diagnostic only) | 0.7439 |

### Amplitude-Shortcut Controlled Ablation (CNN1D, 2-Fold Condition-Grouped Selection-Pool CV)

| Protocol | Rec Macro-F1 | Rec Balanced Acc | Detection Balanced Acc | Normal False Alarms / Missed Faults |
|---|---:|---:|---:|---:|
| `A_global_zscore` | 0.4718 | 0.5938 | 0.9583 | 0 / 2 |
| `B_centered_global_zscore` | 0.4485 | 0.5938 | 0.8750 | 0 / 6 |
| `C_per_recording_zscore` | 0.5900 | 0.6562 | 1.0000 | 0 / 0 |
| `D_per_window_zscore` | 0.6146 | 0.6875 | 1.0000 | 0 / 0 |
| `E_global_zscore_gain_aug` | 0.5319 | 0.6562 | 0.9583 | 0 / 2 |

### Recording-Imbalance Controlled Ablation (CNN1D, same CV)

| Strategy | Rec Macro-F1 | Rec Balanced Acc | Detection Balanced Acc |
|---|---:|---:|---:|
| `none` | 0.6186 | 0.6562 | 1.0000 |
| `class_weighted_loss` | 0.6000 | 0.6875 | 1.0000 |
| `recording_balanced_sampler` | 0.7464 | 0.7812 | 1.0000 |
| `recording_balanced_loss` | 0.6648 | 0.7188 | 1.0000 |

All comparison and ablation scores come from saved prediction arrays on the 27-recording selection pool; the 13-recording 0.021" + Normal 100 holdout was evaluated exactly once on the single frozen model after protocol and architecture selection. See `results/comparisons/model_comparison_selection_cv.csv` and `results/metrics/final_holdout_metrics.json` for full artifacts.
<!-- CORRECTED_RESULTS_END -->

**Selection rule:** protocol and imbalance strategy are frozen on selection-pool validation ablations; the single final model is selected on 2-fold condition-grouped selection-pool CV out-of-fold recording-level Macro-F1 (3-seed mean, complexity tie-break), **never** on the untouched 0.021" holdout. The archived leaky baseline is documented separately in `results/baseline_archive/`.

## 7. Installation & Windows PowerShell Execution Commands

```powershell
# 1. Verify Python environment
python --version
pip install -r requirements.txt

# 2. End-to-end data smoke test (validate all 40 MAT files, clean/resample/split/window)
#    and build exploratory ANN features (legacy global_zscore artifacts)
python -m scripts.prepare_data
python -m scripts.build_features

# 3. Full corrected experiment suite: split assignments -> ablations -> validation-only decision ->
#    2-fold selection-pool CV (3 seeds) -> selection validation summary -> freeze architecture ->
#    single untouched-holdout evaluation -> active artifact assembly
python -m scripts.run_corrected_pipeline --stage all

# Individual stages (all training units run in isolated subprocesses with strict result checks):
python -m scripts.run_corrected_pipeline --stage ablations
python -m scripts.run_corrected_pipeline --stage decide
python -m scripts.run_corrected_pipeline --stage cv
python -m scripts.run_corrected_pipeline --stage selection
python -m scripts.run_corrected_pipeline --stage choose
python -m scripts.run_corrected_pipeline --stage holdout
python -m scripts.run_corrected_pipeline --stage assemble

# 4. Re-assemble active metrics/figures/README from saved corrected artifacts & verify integrity
python -m scripts.assemble_corrected_results
python -m scripts.verify_corrected_run

# 5. Execute/save notebooks 01-08 in dependency order (genuine outputs)
python -m scripts.run_notebooks

# 6. Checkpoint-driven inference on an actual CWRU recording
python -c "import sys; sys.path.insert(0, '.'); from src.inference import predict_cwru_recording; print(predict_cwru_recording(97, 'models/final/best_model.pt')['predicted_class'])"

# 7. Run full automated test suite (unit, leakage, e2e, Streamlit AppTest)
python -m pytest -q

# 8. Launch Streamlit application
streamlit run app/app.py
```

## 8. Streamlit Application Features

1. **Home / Dashboard:** project overview, class descriptions, dataset summary, and corrected benchmark snapshot.
2. **Dataset Explorer:** class distribution, channel/sampling-rate audit, recording metadata filters, and condition-grouped split assignments.
3. **Signal Analysis:** interactive time-domain segment zoom, Welch PSD plots, and vibration statistics (`RMS`, `Peak`, `Kurtosis`, `Crest Factor`).
4. **Signal Upload & Diagnosis:** strictly checkpoint-driven live inference on existing CWRU recordings or uploaded `.mat`, `.npy`, `.csv` signals (sampling rate, protocol, normalization statistics, window size/stride, and ANN feature scaler all read from the frozen final checkpoint; missing metadata fails explicitly instead of falling back to global config). The displayed score is the selected class's mean softmax probability, not a calibrated confidence.
5. **Model Performance:** recording-primary six-model selection-pool CV table with bootstrap CIs, controlled ablation diagnostics, plus single frozen-model holdout metrics, classification report, confusion matrices, and learning curves.
6. **About Project:** corrected leakage-control methodology, six architectures, and documented limitations.

## 9. Known Limitations

- **Single healthy bearing:** all 4 Normal recordings come from one healthy bearing at loads 0–3 HP with no fault diameter. Normal is grouped per recording so every fold is 4-class; "unseen condition" applies to fault conditions only.
- **Small recording count:** 40 independent recordings in total and 13 in the untouched holdout; recording-level bootstrap CIs are wide and small differences between architectures are not statistically decisive.
- **Amplitude shortcut:** CWRU Normal and fault recordings differ in raw amplitude; normalization/gain ablations and recording-level endpoints quantify and mitigate this, but laboratory SNR remains much higher than field machinery.
- **Environment:** Python 3.13.5 with `torch 2.14.1+cu130` and `cuda_available=True` (NVIDIA T1200 Laptop GPU, 4 GB VRAM).

## 10. References

- Case Western Reserve University Bearing Data Center: https://engineering.case.edu/bearingdatacenter
- Smith, W. A., & Randall, R. B. (2015). *Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study.* Mechanical Systems and Signal Processing, 64–65, 100–131.
