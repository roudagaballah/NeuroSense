import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import sys
from pathlib import Path
import json
import sys
import importlib
from pathlib import Path
from IPython.display import display




PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



from config.params import (
    CLASS_NAMES,
    TARGET_SAMPLING_RATE,
    PROCESSED_DATA_DIR,
)
WINDOW_SIZE = 1024
OVERLAP = 0.50
STRIDE = int(WINDOW_SIZE * (1 - OVERLAP))
SAMPLING_RATE = TARGET_SAMPLING_RATE

assert STRIDE == 512
assert SAMPLING_RATE == 12000

print("Window size:", WINDOW_SIZE)
print("Overlap:", f"{OVERLAP * 100:.0f}%")
print("Stride:", STRIDE)
print("Window duration:", f"{WINDOW_SIZE / SAMPLING_RATE:.4f} seconds")



PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "CWRU" / "CWRU"

# Correct the recording path at runtime without editing source files
data_loader_module = importlib.import_module("src.data_loader")

original_load_recording = data_loader_module.load_recording

def load_recording_corrected(recording_id, data_dir=None):
    return original_load_recording(recording_id, DATA_DIR)

data_loader_module.load_recording = load_recording_corrected


PROJECT_ROOT = Path(__file__).resolve().parent.parent

notebook_name = "02_preprocessing_and_splitting.ipynb"

found_notebooks = list(PROJECT_ROOT.rglob(notebook_name))

print("Project root:", PROJECT_ROOT)
print("Available notebooks:")

for file in found_notebooks:
    print(file)

if not found_notebooks:
    raise FileNotFoundError(
        f"{notebook_name} was not found inside {PROJECT_ROOT}"
    )

PREPROCESSING_NOTEBOOK_PATH = found_notebooks[0]
print("Selected notebook:", PREPROCESSING_NOTEBOOK_PATH)

print("Project root:", PROJECT_ROOT)
print("Notebook exists:", PREPROCESSING_NOTEBOOK_PATH.exists())

print("Available notebooks:")
for file in PROJECT_ROOT.rglob("02_preprocessing_and_splitting.ipynb"):
    print(file)

with open(PREPROCESSING_NOTEBOOK_PATH, "r", encoding="utf-8") as f:
    preprocessing_notebook = json.load(f)

required_cells = [4, 5, 7, 12, 14, 18, 19, 28, 31, 32, 33]

for cell_index in required_cells:
    source = "".join(
        preprocessing_notebook["cells"][cell_index]["source"]
    )

    if cell_index == 12:
        source = source.replace(
            "build_metadata()",
            "build_metadata(DATA_DIR)"
        )

    print(f"Running cell {cell_index}...")

    exec(
        compile(source, f"Preprocessing cell {cell_index}", "exec"),
        globals()
    )

print("\nPreprocessing loaded successfully!")
print("Train:", len(normalized_train_signals))
print("Validation:", len(normalized_val_signals))
print("Test:", len(normalized_test_signals))


WINDOW_SIZE = 1024
OVERLAP = 0.50
STRIDE = int(WINDOW_SIZE * (1 - OVERLAP))

print("Window Size:", WINDOW_SIZE)
print("Overlap:", OVERLAP * 100, "%")
print("Stride:", STRIDE)

def generate_signal_windows(signal, window_size=WINDOW_SIZE, stride=STRIDE):
    windows = []

    for start in range(0, len(signal) - window_size + 1, stride):
        window = signal[start:start + window_size]
        windows.append(window)

    return np.array(windows)
def create_windows_for_split(normalized_signals, split_name):
    all_windows = []
    window_records = []

    for recording_id, signal in normalized_signals.items():

        signal = np.asarray(signal).squeeze()

        if signal.ndim != 1:
            raise ValueError(
                f"Recording {recording_id} must be a 1D signal."
            )

        windows = generate_signal_windows(signal)

        for window_index, window in enumerate(windows):

            start_sample = window_index * STRIDE

            all_windows.append(window)

            window_records.append({
                "recording_id": recording_id,
                "window_index": window_index,
                "start_sample": start_sample,
                "end_sample": start_sample + WINDOW_SIZE,
                "split": split_name
            })

    if len(all_windows) == 0:
        raise ValueError(f"No windows were generated for {split_name}.")

    windows_array = np.stack(all_windows)
    records_df = pd.DataFrame(window_records)

    return windows_array, records_df


# Generate Train Windows
train_windows, train_window_records = create_windows_for_split(
    normalized_train_signals, "Train"
)

# Generate Validation Windows
val_windows, val_window_records = create_windows_for_split(
    normalized_val_signals, "Validation"
)

# Generate Test Windows
test_windows, test_window_records = create_windows_for_split(
    normalized_test_signals, "Test"
)


print("Train Windows:", train_windows.shape)
print("Validation Windows:", val_windows.shape)
print("Test Windows:", test_windows.shape)

print("\nTrain Window Records:")
print(train_window_records.head())
def assign_window_labels(window_records, metadata):
    recording_labels = metadata.set_index("recording_id")["class_label"]

    if not recording_labels.index.is_unique:
        raise ValueError("Recording IDs must be unique in split metadata.")

    labeled_records = window_records.copy()
    labeled_records["class_label"] = (
        labeled_records["recording_id"].map(recording_labels)
    )

    if labeled_records["class_label"].isna().any():
        raise ValueError("At least one window has no matching class label.")

    unknown_labels = set(labeled_records["class_label"]) - set(CLASS_NAMES)
    if unknown_labels:
        raise ValueError(f"Unexpected class labels: {unknown_labels}")

    return labeled_records


train_window_metadata = assign_window_labels(
    train_window_records, train_metadata
)
val_window_metadata = assign_window_labels(
    val_window_records, val_metadata
)
test_window_metadata = assign_window_labels(
    test_window_records, test_metadata
)

window_metadata = pd.concat(
    [
        train_window_metadata,
        val_window_metadata,
        test_window_metadata
    ],
    ignore_index=True
)

print(window_metadata.head())
# Count windows in each class
print("Window Distribution by Class:")
print(window_metadata["class_label"].value_counts())

# Count windows in each split
print("\nWindow Distribution by Split:")
print(window_metadata["split"].value_counts())

# Count windows by class and split
print("\nClass Distribution Across Splits:")
print(
    pd.crosstab(
        window_metadata["class_label"],
        window_metadata["split"]
    )
)

# Check for missing labels
print("\nMissing Labels:", window_metadata["class_label"].isna().sum())

# Check total windows
print("\nTotal Windows:", len(window_metadata))


X_train = train_windows
X_val = val_windows
X_test = test_windows

CLASS_TO_INDEX = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

def encode_labels(window_metadata):
    labels = window_metadata["class_label"].map(CLASS_TO_INDEX)

    if labels.isna().any():
        raise ValueError("Could not encode one or more class labels.")

    return labels.to_numpy(dtype=np.int64)


y_train = encode_labels(train_window_metadata)
y_val = encode_labels(val_window_metadata)
y_test = encode_labels(test_window_metadata)


class BearingDataset(Dataset):
    def __init__(self, signals, labels):
        if len(signals) != len(labels):
            raise ValueError("Signals and labels must have the same length.")

        if signals.ndim != 2 or signals.shape[1] != WINDOW_SIZE:
            raise ValueError(
                f"Signals must have shape (N, {WINDOW_SIZE})."
            )

        self.signals = torch.as_tensor(
            signals, dtype=torch.float32
        )
        self.labels = torch.as_tensor(
            labels, dtype=torch.long
        )

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, index):
        signal = self.signals[index].unsqueeze(0)
        label = self.labels[index]
        return signal, label


train_dataset = BearingDataset(X_train, y_train)
val_dataset = BearingDataset(X_val, y_val)
test_dataset = BearingDataset(X_test, y_test)

print("Class mapping:", CLASS_TO_INDEX)
print("Train dataset size:", len(train_dataset))
print("Validation dataset size:", len(val_dataset))
print("Test dataset size:", len(test_dataset))
BATCH_SIZE = 32

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)

signals_batch, labels_batch = next(iter(train_loader))

print("Batch signal shape:", tuple(signals_batch.shape))
print("Batch label shape:", tuple(labels_batch.shape))
print("Batch class indices:", labels_batch)
# 1. Window array dimensions and values
for split_name, X in [
    ("train", X_train),
    ("validation", X_val),
    ("test", X_test),
]:
    assert X.ndim == 2
    assert X.shape[1] == WINDOW_SIZE
    assert np.isfinite(X).all(), f"Invalid values in {split_name}."

# 2. Recording-level split separation
train_ids = set(train_metadata["recording_id"])
val_ids = set(val_metadata["recording_id"])
test_ids = set(test_metadata["recording_id"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

# 3. All configured classes must exist in each recording split
for split_name, metadata_df in [
    ("train", train_metadata),
    ("validation", val_metadata),
    ("test", test_metadata),
]:
    assert set(metadata_df["class_label"]) == set(CLASS_NAMES), (
        f"One or more classes are missing from {split_name}."
    )

# 4. Window labels must match source-recording labels
for window_df, source_df in [
    (train_window_metadata, train_metadata),
    (val_window_metadata, val_metadata),
    (test_window_metadata, test_metadata),
]:
    source_labels = source_df.set_index("recording_id")["class_label"]
    expected_labels = window_df["recording_id"].map(source_labels)
    assert expected_labels.equals(window_df["class_label"])

# 5. Window boundaries and stride
for window_df in [
    train_window_metadata,
    val_window_metadata,
    test_window_metadata,
]:
    assert (window_df["end_sample"] - window_df["start_sample"]).eq(
        WINDOW_SIZE
    ).all()
    assert (window_df["start_sample"] % STRIDE == 0).all()

# 6. Label alignment and DataLoader batch shapes
assert len(X_train) == len(y_train) == len(train_window_metadata)
assert len(X_val) == len(y_val) == len(val_window_metadata)
assert len(X_test) == len(y_test) == len(test_window_metadata)

assert signals_batch.ndim == 3
assert tuple(signals_batch.shape[1:]) == (1, WINDOW_SIZE)
assert labels_batch.ndim == 1

print("All dataset validation checks passed!")
window_counts = pd.crosstab(
    window_metadata["class_label"],
    window_metadata["split"]
).reindex(
    index=CLASS_NAMES,
    columns=["Train", "Validation", "Test"],
    fill_value=0
)

display(window_counts)

print("Total windows per split:")
display(window_metadata["split"].value_counts())

print("Total windows per class:")
display(
    window_metadata["class_label"]
    .value_counts()
    .reindex(CLASS_NAMES, fill_value=0)
)
output_dir = PROCESSED_DATA_DIR / "windowed_dataset"
output_dir.mkdir(parents=True, exist_ok=True)

np.save(output_dir / "X_train.npy", X_train)
np.save(output_dir / "X_val.npy", X_val)
np.save(output_dir / "X_test.npy", X_test)

train_window_metadata.to_csv(
    output_dir / "train_window_metadata.csv", index=False
)
val_window_metadata.to_csv(
    output_dir / "val_window_metadata.csv", index=False
)
test_window_metadata.to_csv(
    output_dir / "test_window_metadata.csv", index=False
)
window_metadata.to_csv(
    output_dir / "all_window_metadata.csv", index=False
)

print("Windowed dataset saved to:", output_dir)