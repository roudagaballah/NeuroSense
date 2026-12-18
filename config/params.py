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

# ==============================
# Signal Preprocessing
# ==============================

SIGNAL_CHANNEL = "DE"
TARGET_SAMPLING_RATE = 12000
APPLY_FILTERING = False
NORMALIZATION_METHOD = "zscore"
NORMALIZATION_EPS = 1e-8

# ==============================
# Recording-Level Splitting
# ==============================

RANDOM_SEED = 42

SPLIT_COUNTS = {
    "Normal": {"train": 2, "val": 1, "test": 1},
    "Ball": {"train": 8, "val": 2, "test": 2},
    "Inner_Race": {"train": 9, "val": 2, "test": 1},
    "Outer_Race": {"train": 9, "val": 1, "test": 2},
}

CV_N_SPLITS = 4

# ==============================
# Windowing Configuration
# ==============================

WINDOW_SIZE = 1024
WINDOW_OVERLAP = 0.50
WINDOW_STRIDE = int(WINDOW_SIZE * (1.0 - WINDOW_OVERLAP))

# ==============================
# Training-Only Augmentation
# ==============================

AUGMENTATION_CONFIG = {
    "enabled": False,
    "prob": 0.5,
    "noise_std": 0.02,
    "scale_range": (0.9, 1.1),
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
    "epochs": 30,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "early_stopping_patience": 8,
    "grad_clip_norm": 1.0,
    "use_class_weights": True,
    "scheduler_factor": 0.5,
    "scheduler_patience": 3,
}

EVALUATION_CONFIG = {
    "aggregation_method": "mean_probability",
    "average": "macro",
}
