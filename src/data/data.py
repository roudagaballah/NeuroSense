"""Dataset loading and full 40-recording validation routines."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.params import (
    CHANNELS,
    EXPECTED_RECORDINGS,
    METADATA_DIR,
    RAW_DATA_DIR,
    SIGNAL_CHANNEL,
)
from src.data.labeling import build_recording_label_map
from src.data_loader import get_channel_signal, get_recording_info, get_rpm


def validate_all_recordings(
    data_dir: Path | str = RAW_DATA_DIR,
    selected_channel: str = SIGNAL_CHANNEL,
    save_csv: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Validate every CWRU MAT file and compile a full metadata table.

    Returns ``(metadata_df, issues)`` where ``issues`` lists any loading or
    integrity errors (expected to be empty for valid datasets).
    """
    data_dir = Path(data_dir)
    label_map = build_recording_label_map()
    records: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    for rec_id, info_meta in sorted(label_map.items()):
        file_name = f"{rec_id}.mat"
        file_path = data_dir / file_name
        if not file_path.exists():
            issues.append({"recording_id": rec_id, "file_name": file_name, "error": "File missing"})
            continue

        try:
            rec_info = get_recording_info(rec_id, data_dir=data_dir)
            avail_channels = [ch for ch in CHANNELS if rec_info["channels"].get(ch, False)]
            rpm = get_rpm(rec_id, data_dir=data_dir)
            signal = get_channel_signal(rec_id, selected_channel, data_dir=data_dir)
            n_nan = int(np.isnan(signal).sum())
            n_inf = int(np.isinf(signal).sum())
            orig_fs = info_meta["original_sampling_frequency"]
            sig_len = int(signal.size)
            duration_s = float(sig_len / orig_fs)
            rms = float(np.sqrt(np.mean(signal ** 2)))

            records.append({
                "recording_id": rec_id,
                "file_name": file_name,
                "class_label": info_meta["class_label"],
                "class_id": info_meta["class_id"],
                "fault_type": info_meta["class_label"],
                "fault_diameter": info_meta["fault_diameter"],
                "load_hp": info_meta["load_hp"],
                "rpm": rpm,
                "original_sampling_frequency": orig_fs,
                "signal_length": sig_len,
                "duration_seconds": round(duration_s, 4),
                "available_channels": ",".join(avail_channels),
                "has_de": bool(rec_info["channels"]["DE"]),
                "has_fe": bool(rec_info["channels"]["FE"]),
                "has_ba": bool(rec_info["channels"]["BA"]),
                "selected_channel": selected_channel,
                "nan_count": n_nan,
                "inf_count": n_inf,
                "signal_mean": float(np.mean(signal)),
                "signal_std": float(np.std(signal)),
                "signal_min": float(np.min(signal)),
                "signal_max": float(np.max(signal)),
                "signal_rms": rms,
            })
        except Exception as exc:
            issues.append({"recording_id": rec_id, "file_name": file_name, "error": str(exc)})

    metadata_df = pd.DataFrame(records).sort_values("recording_id").reset_index(drop=True)

    if save_csv and not metadata_df.empty:
        METADATA_DIR.mkdir(parents=True, exist_ok=True)
        metadata_df.to_csv(METADATA_DIR / "cwru_metadata.csv", index=False)

    if len(metadata_df) != EXPECTED_RECORDINGS and not issues:
        issues.append({
            "recording_id": None,
            "file_name": None,
            "error": f"Expected {EXPECTED_RECORDINGS} recordings, found {len(metadata_df)}.",
        })

    return metadata_df, issues
