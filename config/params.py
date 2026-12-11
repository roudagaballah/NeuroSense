
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "CWRU"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

CLASS_NAMES = (
    "Normal",
    "Inner_Race",
    "Ball",
    "Outer_Race",
)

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
# Preprocessing Parameters
# ==============================

# Signal Selection
SIGNAL_CHANNEL = "DE"

# Sampling Rate
TARGET_SAMPLING_RATE = 12000

# Data Splitting
RANDOM_SEED = 42

SPLIT_COUNTS = {
    "Normal": {"train": 2, "val": 1, "test": 1},
    "Ball": {"train": 8, "val": 2, "test": 2},
    "Inner_Race": {"train": 9, "val": 2, "test": 1},
    "Outer_Race": {"train": 9, "val": 1, "test": 2}
}

# Normalization
NORMALIZATION_METHOD = "zscore"
NORMALIZATION_EPS = 1e-8

# Filtering
APPLY_FILTERING = False


