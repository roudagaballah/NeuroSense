"""Metadata construction for the 40 CWRU bearing recordings."""

from pathlib import Path

import pandas as pd

from config.params import FAULT_DIAMETERS, RAW_DATA_DIR, RECORDING_IDS
from src.data.data import validate_all_recordings
from src.data_loader import get_rpm


def build_metadata(data_dir: Path | str | None = None) -> pd.DataFrame:
    """Build the core 6-column metadata table for all 40 CWRU recordings."""
    resolved_dir = Path(data_dir) if data_dir is not None else RAW_DATA_DIR
    records = []

    for class_name, recording_ids in RECORDING_IDS.items():
        for index, recording_id in enumerate(recording_ids):
            load_hp = index % 4

            if class_name == "Normal":
                fault_diameter = None
            else:
                diameter_index = index // 4
                fault_diameter = FAULT_DIAMETERS[diameter_index]

            rpm = get_rpm(recording_id, resolved_dir)

            records.append({
                "recording_id": recording_id,
                "file": f"{recording_id}.mat",
                "class_label": class_name,
                "fault_diameter": fault_diameter,
                "load_hp": load_hp,
                "rpm": rpm,
            })

    metadata_df = pd.DataFrame(records)
    return metadata_df.sort_values("recording_id").reset_index(drop=True)


def build_full_metadata(
    data_dir: Path | str = RAW_DATA_DIR,
    save_csv: bool = True,
) -> pd.DataFrame:
    """Build and validate the enriched metadata table across all 40 MAT files."""
    metadata_df, issues = validate_all_recordings(data_dir=data_dir, save_csv=save_csv)
    if issues:
        raise RuntimeError(f"Dataset validation reported issues: {issues}")
    return metadata_df
