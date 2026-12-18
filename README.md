# NeuroSense — Intelligent Bearing Fault Diagnosis Using Deep Learning

NeuroSense is an end-to-end, scientifically validated Deep Learning system for rolling-element bearing fault diagnosis using Drive-End (DE) vibration signals from the **Case Western Reserve University (CWRU) Bearing Data Center** dataset.

## 1. Project Overview & Problem Statement

Rolling-element bearing defects are a leading cause of rotating machinery failure. The primary diagnostic objective of NeuroSense is **3-class bearing fault classification** (`Inner_Race`, `Ball`, `Outer_Race`), while retaining `Normal` as a **healthy-state detection class** so the system recognizes healthy bearings instead of falsely assigning a fault label:

| Class ID | Class Label | Diagnostic Role | Original MAT Recordings |
|---:|---|---|---:|
| 0 | `Normal` | Healthy-state detection | 4 (`97`–`100`) |
| 1 | `Inner_Race` | Primary fault class (0.007", 0.014", 0.021") | 12 |
| 2 | `Ball` | Primary fault class (0.007", 0.014", 0.021") | 12 |
| 3 | `Outer_Race` | Primary fault class (0.007", 0.014", 0.021") | 12 |
| **Total** | **4 Classes** | **3 fault classes + 1 healthy class** | **40** |

Fault severity (0.007", 0.014", 0.021") and motor load (0–3 HP) are preserved as metadata for analysis without altering the four-class target. Note that the 40 CWRU recordings represent **10 physical bearing conditions** (1 healthy bearing + 9 faulted bearings recorded at 4 motor loads 0–3 HP), and the 9,346 overlapping windows are non-independent segments.

## 2. Dataset Validation & Distribution

All 40 original `.mat` files in `data/raw/CWRU/` are validated by `src/data/data.py`:
- **Channel Availability:** `DE` (40/40, 100%), `FE` (40/40, 100%), `BA` (36/40, 90% — absent in Normal `97`–`100`), `RPM` (38/40, 95% — absent in Normal `98`, `99`).
- **Sampling Frequencies:** Normal recordings (`97`–`100`) were acquired at **48,000 Hz** (`97.mat` is 5.082 s; `98`–`100.mat` are ~10.1 s), while all 36 faulty recordings were acquired at **12,000 Hz** (~10.1–10.2 s).
- **Signal Integrity:** 0 `NaN` and 0 `Inf` samples across all 40 DE signals.

## 3. Repository Architecture

```text
NeuroSense/
├── config/
│   └── params.py                        # Centralized repository-relative paths & hyperparameters
├── data/
│   ├── raw/CWRU/                        # 40 original .mat recordings
│   └── processed/
│       ├── metadata/                    # Validated cwru_metadata.csv & metadata.csv
│       ├── splits/                      # holdout_splits.csv & cv_folds.csv
│       ├── windowed_dataset/            # Train/Val/Test .npy arrays & window metadata
│       └── features/                    # 18 handcrafted features + train-fitted StandardScaler
├── notebooks/
│   ├── 01_data_understanding_and_loading.ipynb
│   ├── 02_preprocessing_and_splitting.ipynb
│   ├── 03_windowing_and_dataset_preparation.ipynb
│   ├── 04_feature_engineering_and_ann.ipynb
│   ├── 05_cnn_models.ipynb
│   ├── 06_recurrent_models.ipynb
│   ├── 07_training_evaluation_and_comparison.ipynb
│   └── 08_final_experimental_summary.ipynb
├── src/
│   ├── data/                            # data.py, labeling.py, splitting.py
│   ├── models/                          # base.py, ann.py, cnn.py, cnn1d.py, rnn.py, lstm.py, gru.py, cnn_lstm.py, registry.py
│   ├── utils/                           # device.py, io.py, seed.py
│   ├── data_loader.py
│   ├── metadata.py
│   ├── preprocessing.py
│   ├── windowing.py
│   ├── augmentation.py
│   ├── dataset.py
│   ├── dataloader.py
│   ├── features_extraction.py
│   ├── training.py
│   ├── evaluation.py
│   ├── comparison.py
│   └── inference.py
├── scripts/                             # prepare_data.py, build_features.py, train_models.py, evaluate_models.py, compare_models.py, run_ablations.py
├── models/
│   ├── checkpoints/                     # Best validation checkpoints, histories & CV folds
│   └── final/                           # Final exported checkpoints + best_model.pt + best_model_info.json
├── results/
│   ├── metrics/                         # Window & recording-level JSON/CSV + 4-fold CV metrics
│   ├── figures/                         # Confusion matrices, learning curves & comparison plots
│   ├── comparisons/                     # model_comparison_test.csv / .json
│   └── logs/                            # Training logs
├── app/
│   ├── app.py                           # Streamlit main application
│   └── components/                      # Modular dashboard, explorer, analysis, diagnosis & performance views
├── tests/                               # Pytest unit, e2e, leakage & Streamlit AppTest suite
├── main.py                              # Unified CLI entry point
├── requirements.txt
└── .gitignore
```

## 4. Scientific Methodology

### Signal Processing (`src/preprocessing.py`)
1. **Primary Channel:** Drive End (`DE`), 100% present across all 40 recordings.
2. **Cleaning:** Finite-value validation with linear interpolation fallback (0 invalid samples observed).
3. **Anti-Aliased Resampling:** Normal 48,000 Hz recordings are downsampled using `scipy.signal.resample_poly(up=1, down=4)` to **12,000 Hz**.
4. **Filtering:** `APPLY_FILTERING = False` — filtering experiments in Notebook 02 showed low-pass and band-pass filters remove critical fault-impact energy.
5. **Normalization:** Global Z-score (`mean = 0.007265`, `std = 0.326872`) fitted **exclusively on training recordings**.

### Recording-Level Splitting (`src/data/splitting.py`)
- Overlapping windows from the same recording **never** cross splits.
- **Holdout Split:** 28 Train / 6 Validation / 6 Test recordings (Normal: 2 / 1 / 1; Inner_Race: 9 / 2 / 1; Ball: 8 / 2 / 2; Outer_Race: 9 / 1 / 2).
- **4-Fold StratifiedGroupKFold:** Places 10 recordings per fold (1 Normal + 3 per fault class) across all 40 recordings.

### Windowing & Class Imbalance (`src/windowing.py`, `src/dataloader.py`)
- **Configuration:** `WINDOW_SIZE = 1024` (85.3 ms at 12 kHz), `50%` overlap, `STRIDE = 512`.
- **Resulting Windows:** Train = 6,509 (`Normal`: 354), Validation = 1,419 (`Normal`: 235), Test = 1,418 (`Normal`: 235).
- **Imbalance Handling:** Balanced class-weighted `CrossEntropyLoss` computed from training labels only (validated against unweighted, `WeightedRandomSampler`, and training-only `SignalAugmentor`).

## 5. Six Custom PyTorch Models (Trained From Scratch)

| Model | Input | Key Architecture | Trainable Params |
|---|---|---|---:|
| `ANN` (`BearingANN`) | 18 handcrafted time + FFT features | MLP (`18 -> 128 -> 64 -> 4`, BatchNorm, ReLU, Dropout 0.3) | 11,332 |
| `CNN1D` | `(B, 1, 1024)` raw window | 4 Conv1d blocks `(16, 32, 64, 128)`, kernels `(15, 9, 5, 3)`, GAP + MLP | 48,660 |
| `RNN` (`SimpleRNNClassifier`) | `(B, 64, 16)` patched window | 2-layer `nn.RNN(tanh, hidden=64)`, mean pool + LayerNorm + MLP | 18,116 |
| `LSTM` (`LSTMClassifier`) | `(B, 64, 16)` patched window | 2-layer Bi-LSTM (`hidden=64`), mean pool + LayerNorm + MLP | 150,084 |
| `GRU` (`GRUClassifier`) | `(B, 64, 16)` patched window | 2-layer Bi-GRU (`hidden=64`), mean pool + LayerNorm + MLP | 114,756 |
| `CNN-LSTM` (`CNNLSTM`) | `(B, 1, 1024)` raw window | 3 Conv1d blocks `(16, 32, 64)` -> `nn.LSTM(hidden=64)` -> MLP | 53,012 |

## 6. Actual Experimental Results (Verified Directly from Saved Checkpoints)

Evaluation reports **overall 4-class metrics**, **Normal healthy-state Precision/Recall**, and a **conditional fault-only evaluation** (`Inner_Race`, `Ball`, `Outer_Race`, explicitly excluding ground-truth `Normal` samples) at both window and recording levels.

### Holdout Split Evaluation (6 Unseen Test Recordings: 235 Normal + 1,183 Fault Windows)

| Model | Val 4-Cls Win F1 | Test 4-Cls Win Acc | Test 4-Cls Win F1 | Normal Win Prec / Rec | Fault-Only Win Acc | Fault-Only Win F1 | Faults -> Normal (Win) | Test 4-Cls Rec F1 | Fault-Only Rec F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CNN1D`** | **1.0000** | **1.0000** | **1.0000** | **1.0000 / 1.0000** | **1.0000** | **1.0000** | **0** | **1.0000** | **1.0000** |
| `CNN-LSTM` | 1.0000 | 1.0000 | 1.0000 | 1.0000 / 1.0000 | 1.0000 | 1.0000 | 0 | 1.0000 | 1.0000 |
| `GRU` | 0.9989 | 0.9993 | 0.9992 | 1.0000 / 1.0000 | 0.9992 | 0.9989 | 0 | 1.0000 | 1.0000 |
| `LSTM` | 0.9966 | 0.9993 | 0.9992 | 1.0000 / 1.0000 | 0.9992 | 0.9989 | 0 | 1.0000 | 1.0000 |
| `ANN` | 0.9979 | 0.9894 | 0.9890 | 1.0000 / 1.0000 | 0.9873 | 0.9853 | 0 | 1.0000 | 1.0000 |
| `RNN` | 0.9984 | 0.8752 | 0.8727 | 0.5949 / 1.0000 | 0.8504 | 0.9150 | 160 | 0.8333 | 0.8889 |

### 4-Fold StratifiedGroupKFold CV (All 40 Recordings Out-of-Fold: 824 Normal + 8,522 Fault Windows)

| Model | CV 4-Cls Win F1 (Mean ± Std) | OOF 4-Cls Win Acc | OOF Normal Win Prec / Rec | OOF Fault-Only Win Acc | OOF Fault-Only Win F1 | Faults -> Normal (Win) | OOF 4-Cls Rec F1 | OOF Fault-Only Rec F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CNN1D`** | **0.9990 ± 0.0015** | **0.9988** | **1.0000 / 1.0000** | **0.9987** | **0.9987** | **0** | **1.0000** | **1.0000** |
| `LSTM` | 0.9952 ± 0.0074 | 0.9941 | 1.0000 / 1.0000 | 0.9935 | 0.9935 | 0 | 1.0000 | 1.0000 |
| `CNN-LSTM` | 0.9838 ± 0.0280 | 0.9803 | 1.0000 / 1.0000 | 0.9784 | 0.9784 | 0 | 1.0000 | 1.0000 |
| `GRU` | 0.9778 ± 0.0358 | 0.9823 | 0.8803 / 1.0000 | 0.9806 | 0.9871 | 112 | 1.0000 | 1.0000 |
| `ANN` | 0.9482 ± 0.0582 | 0.9525 | 0.9104 / 0.9745 | 0.9504 | 0.9549 | 79 | 0.9791 | 0.9722 |
| `RNN` | 0.8592 ± 0.1151 | 0.8518 | 0.8443 / 1.0000 | 0.8375 | 0.8441 | 152 | 0.8565 | 0.8457 |

**Selected Best Model:** `CNN1D` (48,660 parameters, exported as `models/final/best_model.pt` and `models/final/best_model_info.json`) — tied for highest validation Macro-F1 (`1.0000`), requires fewer parameters than `CNN-LSTM`, achieves the highest and lowest-variance 4-fold CV Macro-F1 (`0.9990 ± 0.0015`), and commits **0** fault-to-Normal or Normal-to-fault errors at both window and recording levels on CV out-of-fold recordings.

## 7. Installation & Windows PowerShell Execution Commands

```powershell
# 1. Verify Python environment (reusing existing Python 3.13 environment)
python --version
pip install -r requirements.txt

# 2. Prepare data (validate 40 MAT files, preprocess, split, window) & build ANN features
python main.py prepare
python main.py features

# 3. Train, evaluate, and compare all six models
python main.py train --epochs 20 --batch-size 64
python main.py evaluate
python main.py compare

# Optional: Run 4-fold StratifiedGroupKFold cross-validation
python main.py train --cv --cv-epochs 12 --batch-size 64

# 4. Run full automated test suite (unit, leakage, e2e, Streamlit AppTest)
pytest -v

# 5. Launch Streamlit application
streamlit run app/app.py
```

## 8. Streamlit Application Features

1. **Home / Dashboard:** Project overview, class descriptions, dataset summary, and saved benchmark snapshot.
2. **Dataset Explorer:** Class distribution, channel/sampling-rate audit, recording metadata filters, and split assignments.
3. **Signal Analysis:** Interactive time-domain segment zoom, Welch PSD plots, and vibration statistics (`RMS`, `Peak`, `Kurtosis`, `Crest Factor`).
4. **Bearing Diagnosis:** Live inference using any trained checkpoint on existing CWRU recordings or uploaded `.mat`, `.npy`, and `.csv` signals with exact 12 kHz resampling and train-fitted z-score preprocessing.
5. **Model Performance:** Saved holdout comparison tables, 4-fold CV metrics, classification reports, confusion matrices, and learning curves.
6. **About Project:** Full methodology, six architectures, and documented limitations.

## 9. Known Limitations

- **Limited Normal Recordings:** Only 4 Normal recordings exist (`97`–`100`), so holdout splits have 1 Normal recording in Validation and 1 in Test; recording-level 4-fold CV should always be consulted alongside holdout numbers.
- **Controlled Laboratory Data:** CWRU seeded-fault test-rig vibration signals differ from variable-speed, noisy field industrial machinery.
- **CPU Execution:** The active Python 3.13 interpreter uses `torch 2.14.1+cpu` (`cuda_available=False`), so all training/inference ran on CPU with automatic GPU detection and CPU fallback enabled.

## 10. References

- Case Western Reserve University Bearing Data Center: https://engineering.case.edu/bearingdatacenter
- Smith, W. A., & Randall, R. B. (2015). *Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study.* Mechanical Systems and Signal Processing, 64–65, 100–131.
