# NeuroSense
## Bearing Fault Diagnosis Using Deep Learning

NeuroSense is a team-based project focused on analyzing vibration signals and classifying bearing conditions using signal processing, feature engineering, and deep learning.

The project uses the Case Western Reserve University (CWRU) Bearing Data Center dataset and focuses on Drive-End vibration signals.

## 1. Project Objectives

- Understand and explore bearing vibration signals.
- Prepare and preprocess the raw recordings.
- Generate signal windows for model training.
- Extract statistical and frequency-domain features.
- Build and compare classical and deep learning models.
- Evaluate model performance and select a suitable final model.
- Integrate the selected model into a graphical user interface.

## 2. Dataset

**Dataset:** CWRU Bearing Dataset  
**Signal:** Drive-End vibration signals.

The project considers four classification classes:

| Class | Description |
|---|---|
| Normal | Healthy bearing |
| Inner_Race | Inner race fault |
| Outer_Race | Outer race fault |
| Ball | Rolling element fault |

Raw MATLAB files (`.mat`) are stored in:

`data/raw/CWRU/`

Dataset-specific file mappings, sampling frequencies, and class labels must be verified against the actual recordings before processing.

## 3. Project Methodology

### Data Understanding and Loading
Inspect the original recordings, understand their structure, identify the required signals, and verify their labels and sampling information.

### Preprocessing and Splitting
Inspect signal quality and evaluate appropriate preprocessing methods, such as detrending, filtering, and normalization.

Split the original recordings into training, validation, and testing sets **before generating windows** to prevent data leakage.

Initial split target:

- Training: 70%
- Validation: 15%
- Testing: 15%

The final split must be performed at recording level, not randomly across windows from the same recording.

### Windowing and Dataset Preparation
Divide each recording into fixed-length windows.

Initial experimental settings:

- Window size: 2048 samples.
- Overlap: 50%.

These are initial settings and should be validated experimentally.

Prepare the datasets and DataLoaders for model development.

### Feature Engineering and ANN
Extract time-domain and frequency-domain features from the signal windows.

Use the engineered features as inputs to the Artificial Neural Network (ANN).

### CNN Models
Develop and compare:

- 1D Convolutional Neural Network (CNN1D).
- Hybrid CNN-LSTM.

These models use raw signal windows.

### Recurrent Models
Develop and compare:

- Recurrent Neural Network (RNN).
- Long Short-Term Memory (LSTM).
- Gated Recurrent Unit (GRU).

These models use raw signal windows.

### Training, Evaluation, and Comparison
Use a consistent training and evaluation strategy to compare the models.

Training augmentation, if selected, must be applied to training data only.

## 4. Evaluation Metrics

The project will consider:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Training Time
- Inference Time
- Model Size

Macro-averaged metrics should be considered when comparing performance across the four classes.

No experimental results are included until actual experiments have been performed.

## 5. Project Architecture

```text
NeuroSense/
├── data/
│   ├── raw/CWRU/
│   └── processed/
│       ├── splits/
│       ├── windows/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       ├── features/
│       └── metadata/
├── notebooks/
│   ├── 01_data_understanding_and_loading.ipynb
│   ├── 02_preprocessing_and_splitting.ipynb
│   ├── 03_windowing_and_dataset_preparation.ipynb
│   ├── 04_feature_engineering_and_ann.ipynb
│   ├── 05_cnn_models.ipynb
│   ├── 06_recurrent_models.ipynb
│   └── 07_training_evaluation_and_comparison.ipynb
├── config/
│   └── params.py
├── src/
│   ├── data/
│   │   ├── data.py
│   │   ├── labeling.py
│   │   └── splitting.py
│   ├── preprocessing.py
│   ├── windowing.py
│   ├── dataset.py
│   ├── dataloader.py
│   ├── augmentation.py
│   ├── features_extraction.py
│   ├── models/
│   │   ├── base.py
│   │   ├── ann.py
│   │   ├── cnn1d.py
│   │   ├── rnn.py
│   │   ├── lstm.py
│   │   ├── gru.py
│   │   ├── cnn_lstm.py
│   │   └── registry.py
│   ├── training.py
│   ├── evaluation.py
│   ├── comparison.py
│   └── inference.py
├── scripts/
│   ├── prepare_data.py
│   ├── build_features.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   └── compare_models.py
├── models/
│   ├── checkpoints/
│   └── best_model/
├── results/
│   ├── metrics/
│   ├── plots/
│   └── comparison/
├── tests/
├── app/
│   └── gui.py
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Team Responsibilities

| Member | Responsibility | Notebook |
|---|---|---|
| 1 | Data Understanding and Loading | 01 |
| 2 | Preprocessing and Splitting | 02 |
| 3 | Windowing and Dataset Preparation | 03 |
| 4 | Feature Engineering and ANN | 04 |
| 5 | CNN1D and CNN-LSTM | 05 |
| 6 | RNN, LSTM, and GRU | 06 |
| 7 | Training, Evaluation, Comparison, and Integration | 07 |

The GUI is a final integration task shared with the team and is not considered an additional team member.

## 7. Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU-enabled PyTorch, install the compatible build using the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

## 8. Future Workflow

The planned implementation workflow is:

1. Inspect and load the CWRU recordings.
2. Verify labels and sampling information.
3. Preprocess and split original recordings.
4. Generate windows and prepare datasets.
5. Extract features and develop the ANN.
6. Develop CNN and recurrent models.
7. Train, evaluate, and compare all models.
8. Integrate the selected model into the GUI.

## 9. Repository Status

This repository initially provides the project structure, documentation, and notebook organization.

The Python modules are placeholders for future implementation. No model training or experimental results are claimed at this stage.

## 10. Notes

- Verify all dataset-specific assumptions before implementation.
- Keep shared configuration values in `config/params.py`.
- Keep reusable implementation in `src/`.
- Use notebooks for exploration and experiments.
- Avoid data leakage by splitting at recording level before windowing.
- Keep generated model weights and large data artifacts out of version control.