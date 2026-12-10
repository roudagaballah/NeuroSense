import pandas as pd

from config.params import (
    RECORDING_IDS,
    FAULT_DIAMETERS,
)
from src.data_loader import get_rpm


def build_metadata(data_dir=None):
    records = []

    for class_name, recording_ids in RECORDING_IDS.items():

        for index, recording_id in enumerate(recording_ids):

            load_hp = index % 4

            if class_name == "Normal":
                fault_diameter = None
            else:
                diameter_index = index // 4
                fault_diameter = FAULT_DIAMETERS[diameter_index]

            rpm = get_rpm(recording_id, data_dir) if data_dir else get_rpm(recording_id)

            records.append({
                "recording_id": recording_id,
                "file": f"{recording_id}.mat",
                "class_label": class_name,
                "fault_diameter": fault_diameter,
                "load_hp": load_hp,
                "rpm": rpm,
            })

    metadata_df = pd.DataFrame(records)

    return metadata_df.sort_values(
        "recording_id"
    ).reset_index(drop=True)
