# NeuroSense
### Intelligent Bearing Fault Diagnosis Using Deep Learning

NeuroSense is a deep-learning system for detecting and classifying rolling-element bearing faults using vibration signals from the **Case Western Reserve University (CWRU) Bearing Data Center**.

The system uses Drive-End (DE) vibration signals and six custom PyTorch architectures to distinguish healthy bearings from three fault types.

---

## Project Overview

< Add project screenshot or demo GIF here >

**NeuroSense** follows an end-to-end diagnostic workflow:

`Signal Input → Preprocessing → Deep Learning → Fault Diagnosis`

### Diagnostic Classes

| Class | Description |
|---|---|
| Normal | Healthy bearing detection |
| Inner Race | Inner-race defect |
| Ball | Rolling-element defect |
| Outer Race | Outer-race defect |

The primary task is three-class fault classification, with Normal retained as a healthy-state detection class.

---

## Dataset

The project uses **40 original CWRU recordings**:

| Category | Recordings |
|---|---:|
| Normal | 4 |
| Inner Race | 12 |
| Ball | 12 |
| Outer Race | 12 |
| **Total** | **40** |

Key dataset characteristics:

- DE channel available in all 40 recordings.
- FE channel available in all 40 recordings.
- Original sampling rates: 12 kHz and 48 kHz.
- Normal recordings are resampled to 12 kHz.
- Fault diameters: 0.007", 0.014", and 0.021".
- Motor loads: 0–3 HP.

---

## Methodology

### Signal Processing
- Drive-End vibration signal selection.
- Sampling-rate consistency and resampling.
- Controlled normalization protocols.
- Windowing with 1,024 samples and 50% training overlap.
- Training-only gain augmentation.
- Recording-balanced sampling to address imbalance.

### Leakage-Controlled Evaluation

The evaluation protocol separates physical fault conditions across training, validation, and test partitions.

- **Selection pool:** 27 recordings.
- **Final holdout:** 13 recordings, containing unseen 0.021" fault conditions and Normal recording 100.
- **Model selection:** 2-fold condition-grouped cross-validation with 3 seeds.
- **Primary metric:** recording-level Macro-F1.
- The final holdout is evaluated only once after model selection.

This protocol is designed to evaluate generalization to unseen fault conditions rather than memorization of recordings from the same condition.

---

## Deep Learning Models

All six primary models were implemented using PyTorch and trained from scratch.

| Model | Architecture |
|---|---|
| ANN | Fully Connected Neural Network |
| CNN1D | 1D Convolutional Neural Network |
| RNN | Recurrent Neural Network |
| LSTM | Long Short-Term Memory |
| GRU | Gated Recurrent Unit |
| CNN-LSTM | Hybrid CNN and LSTM |

**Selected model: GRU**

The GRU achieved the highest mean recording-level Macro-F1 in the condition-grouped model-selection evaluation.

---

## Experimental Results

### Model Comparison

2-fold condition-grouped CV on the 27-recording selection pool, averaged over 3 seeds.

| Model | Recording Macro-F1 |
|---|---:|
| **GRU** | **0.7812 ± 0.0032** |
| CNN1D | 0.7443 ± 0.0240 |
| LSTM | 0.6793 ± 0.0387 |
| CNN-LSTM | 0.5954 ± 0.0548 |
| RNN | 0.5805 ± 0.1332 |
| ANN | 0.3579 ± 0.0319 |

### Final Holdout — GRU

< Add final confusion matrix here >

| Metric | Result |
|---|---:|
| Recording Macro-F1 | **0.7222** |
| Recording Accuracy | 0.6923 |
| Recording Balanced Accuracy | 0.7500 |
| Healthy-vs-Fault Detection Balanced Accuracy | 1.0000 |

The holdout contains 13 recordings. The binary detection score and four-class classification metrics measure different tasks and should not be interpreted interchangeably.

**Important:** Earlier near-perfect results were affected by same-diameter fault-condition leakage. They are archived for reference only and are not valid generalization estimates.

---

## Application Features

The Streamlit application provides:

1. **Dashboard** — project overview and benchmark summary.
2. **Dataset Explorer** — recording metadata, class distribution, and split information.
3. **Signal Analysis** — interactive signal visualization, PSD, and vibration statistics.
4. **Signal Upload & Diagnosis** — checkpoint-driven inference on supported input files.
5. **Model Performance** — model comparison, evaluation metrics, and confusion matrices.
6. **About Project** — methodology, architectures, and limitations.

---

## Repository Structure

```text
NeuroSense/
├── app/                  # Streamlit application
├── config/               # Centralized configuration
├── data/
│   ├── raw/              # Original CWRU recordings
│   └── processed/        # Processed data and features
├── models/
│   ├── checkpoints/      # Corrected training checkpoints
│   ├── final/            # Selected final model
│   └── baseline_archive/ # Historical baseline checkpoints
├── notebooks/            # Experiments and analysis (01–08)
├── results/
│   ├── corrected/        # Corrected experiment results
│   ├── metrics/          # Evaluation metrics
│   ├── figures/          # Generated plots
│   └── baseline_archive/ # Historical baseline results
├── scripts/              # Data and experiment pipelines
├── src/                  # Core ML implementation
├── tests/                # Automated tests
├── config/
├── main.py
└── requirements.txt
```

---

## Installation & Usage

### 1. Clone the repository

```powershell
git clone <repository-url>
cd NeuroSense
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Run the application

```powershell
python -m streamlit run app/app.py
```

---

## Limitations

- The dataset contains only 40 original recordings.
- All healthy recordings come from one physical healthy bearing.
- The final holdout contains 13 recordings, resulting in uncertainty around recording-level estimates.
- Laboratory data may not fully represent real industrial operating conditions.
- The evaluation measures unseen fault-diameter generalization, not generalization to entirely new bearing types or machines.

---

## Technologies

- Python
- PyTorch
- NumPy & Pandas
- SciPy
- Scikit-learn
- Streamlit
- Plotly
- Matplotlib
- Pytest

---

## References

1. [Case Western Reserve University — Bearing Data Center](https://engineering.case.edu/bearingdatacenter)
2. Smith, W. A., & Randall, R. B. (2015). *Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study.* Mechanical Systems and Signal Processing, 64–65, 100–131.

---

**NeuroSense — Deep Learning for Intelligent Bearing Fault Diagnosis.**