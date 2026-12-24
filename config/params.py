"""Centralized configuration parameters for the NeuroSense project.

All paths are derived dynamically from ``PROJECT_ROOT`` so the repository
is portable across machines and operating systems.
"""

from pathlib import Path

# ==============================
# Project Paths
# ==============================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "CWRU"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = PROCESSED_DATA_DIR / "metadata"
SPLITS_DIR = PROCESSED_DATA_DIR / "splits"
WINDOWED_DATASET_DIR = PROCESSED_DATA_DIR / "windowed_dataset"
FEATURES_DIR = PROCESSED_DATA_DIR / "features"

MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
FINAL_MODELS_DIR = MODELS_DIR / "final"

RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
COMPARISONS_DIR = RESULTS_DIR / "comparisons"
LOGS_DIR = RESULTS_DIR / "logs"

# ==============================
# Dataset & Class Configuration
# ==============================

CLASS_NAMES = (
    "Normal",
    "Inner_Race",
    "Ball",
    "Outer_Race",
)
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

CHANNELS = ("DE", "FE", "BA")
PRIMARY_CHANNEL_CANDIDATE = "DE"
SECONDARY_CHANNEL_CANDIDATE = "FE"

SAMPLING_RATES = {
    "normal": 48000,
    "fault": 12000,
}

RECORDING_IDS = {
    "Normal": (97, 98, 99, 100),
    "Inner_Race": (
        105, 106, 107, 108,
        169, 170, 171, 172,
        209, 210, 211, 212,
    ),
    "Ball": (
        118, 119, 120, 121,
        185, 186, 187, 188,
        222, 223, 224, 225,
    ),
    "Outer_Race": (
        130, 131, 132, 133,
        197, 198, 199, 200,
        234, 235, 236, 237,
    ),
}

FAULT_DIAMETERS = (0.007, 0.014, 0.021)
LOAD_LEVELS_HP = (0, 1, 2, 3)

EXPECTED_RECORDINGS = 40
EXPECTED_RPM_VALUES = 38

# A physical fault condition is (fault class, fault diameter), recorded at 4 loads.
# Normal recordings (97-100) are one healthy bearing measured at 4 loads; they have
# no fault diameter and are therefore handled as separate healthy-load groups so
# that every training fold retains the Normal class (documented limitation).
CONDITION_GROUP_COLUMNS = ("class_label", "fault_diameter")
NORMAL_GROUP_MODE = "per_recording"

# ==============================
# Signal Preprocessing
# ==============================

SIGNAL_CHANNEL = "DE"
TARGET_SAMPLING_RATE = 12000
APPLY_FILTERING = False
NORMALIZATION_METHOD = "zscore"
NORMALIZATION_EPS = 1e-8

# Controlled amplitude-shortcut protocols (Stage Three):
#   global_zscore:              original baseline, train-only global mean/std
#   per_recording_zscore:       zero-mean/unit-std within each recording (scale-invariant)
#   per_window_zscore:          zero-mean/unit-std within each window (fully amplitude/DC-free)
#   global_zscore_gain_aug:     global_zscore + realistic random training-only gain
#   centered_global_zscore:     DC-centered signal + global_zscore (amplitude retained, DC removed)
NORMALIZATION_PROTOCOL = "global_zscore"
NORMALIZATION_PROTOCOLS = (
    "global_zscore",
    "per_recording_zscore",
    "per_window_zscore",
    "global_zscore_gain_aug",
    "centered_global_zscore",
)
GAIN_AUGMENTATION_RANGE = (0.5, 2.0)  # +/- 6 dB sensor-gain variation, training only
FEATURE_EXCLUDE_MEAN = False  # True removes DC-offset feature from ANN inputs

# ==============================
# Recording-Level Splitting
# ==============================

RANDOM_SEED = 42

# Legacy in-distribution recording-ID random split counts (kept for baseline comparison only).
SPLIT_COUNTS = {
    "Normal": {"train": 2, "val": 1, "test": 1},
    "Ball": {"train": 8, "val": 2, "test": 2},
    "Inner_Race": {"train": 9, "val": 2, "test": 1},
    "Outer_Race": {"train": 9, "val": 1, "test": 2},
}

# Corrected physical-condition grouping protocols:
# 3-fold condition-grouped CV over all 40 recordings is retained ONLY as a
# complementary diagnostic grouping, never for final model selection.
CV_N_SPLITS = 3
# Final untouched holdout: entire 0.021" fault diameter (3 conditions, 12 recordings)
# plus one healthy-load recording, never used for training or model selection.
HOLDOUT_FAULT_DIAMETER = 0.021
HOLDOUT_NORMAL_RECORDING_ID = 100
# Primary 2-fold condition-grouped CV strictly inside the 27-recording selection
# pool (diameters 0.007 and 0.014); each outer fold withholds one unseen diameter
# per fault class. This drives all architecture/protocol decisions.
SELECTION_CV_N_SPLITS = 2
# Leave-one-load-out folds (4 folds, complementary operating-load protocol).
LOO_LOAD_FOLDS = 4

# ==============================
# Windowing Configuration
# ==============================

WINDOW_SIZE = 1024
WINDOW_OVERLAP = 0.50
WINDOW_STRIDE = int(WINDOW_SIZE * (1.0 - WINDOW_OVERLAP))
EVALUATION_OVERLAP = 0.0  # non-overlapping windows for evaluation (training keeps 0.50)

# ==============================
# Training-Only Augmentation
# ==============================

AUGMENTATION_CONFIG = {
    "enabled": True,
    "prob": 0.5,
    "noise_std": 0.02,
    "scale_range": (0.9, 1.1),
    "gain_range": GAIN_AUGMENTATION_RANGE,
    "max_shift": 64,
}

# ==============================
# Feature Extraction (ANN)
# ==============================

TIME_FEATURE_NAMES = (
    "mean",
    "std",
    "var",
    "rms",
    "peak",
    "ptp",
    "skewness",
    "kurtosis",
    "crest_factor",
    "shape_factor",
    "impulse_factor",
    "clearance_factor",
)

FREQ_FEATURE_NAMES = (
    "spectral_energy",
    "peak_freq",
    "spectral_centroid",
    "spectral_std",
    "spectral_skew",
    "spectral_kurt",
)

FEATURE_NAMES = TIME_FEATURE_NAMES + FREQ_FEATURE_NAMES

# ==============================
# Model Architectures
# ==============================

MODEL_NAMES = ("ann", "cnn1d", "rnn", "lstm", "gru", "cnn_lstm")

MODEL_CONFIGS = {
    "ann": {
        "hidden_dims": (128, 64),
        "dropout": 0.3,
    },
    "cnn1d": {
        "channels": (16, 32, 64, 128),
        "kernel_sizes": (15, 9, 5, 3),
        "fc_hidden": 64,
        "dropout": 0.5,
    },
    "rnn": {
        "patch_size": 16,
        "hidden_size": 64,
        "num_layers": 2,
        "bidirectional": False,
        "dropout": 0.3,
    },
    "lstm": {
        "patch_size": 16,
        "hidden_size": 64,
        "num_layers": 2,
        "bidirectional": True,
        "dropout": 0.3,
    },
    "gru": {
        "patch_size": 16,
        "hidden_size": 64,
        "num_layers": 2,
        "bidirectional": True,
        "dropout": 0.3,
    },
    "cnn_lstm": {
        "channels": (16, 32, 64),
        "kernel_sizes": (15, 9, 5),
        "lstm_hidden": 64,
        "lstm_layers": 1,
        "bidirectional": False,
        "fc_hidden": 64,
        "dropout": 0.5,
        "lstm_dropout": 0.2,
    },
}

# ==============================
# Training & Evaluation
# ==============================

TRAINING_CONFIG = {
    "batch_size": 32,
    "epochs": 25,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "early_stopping_patience": 8,
    "grad_clip_norm": 1.0,
    "use_class_weights": True,
    "imbalance_strategy": "recording_balanced_sampler",  # none | class_weighted_loss | recording_balanced_sampler | recording_balanced_loss
    "scheduler_factor": 0.5,
    "scheduler_patience": 3,
    "seeds": (42, 123, 2024),
}

EVALUATION_CONFIG = {
    "aggregation_method": "mean_probability",
    "average": "macro",
    "bootstrap_iterations": 2000,
    "confidence_level": 0.95,
}
