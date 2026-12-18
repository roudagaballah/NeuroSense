"""CLI script to validate MAT files, preprocess, split, and generate windows."""

import argparse

from config.params import WINDOW_OVERLAP, WINDOW_SIZE
from src.data.data import validate_all_recordings
from src.preprocessing import run_preprocessing
from src.windowing import build_and_save_windowed_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CWRU dataset for NeuroSense.")
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--overlap", type=float, default=WINDOW_OVERLAP)
    args = parser.parse_args()

    meta_df, issues = validate_all_recordings(save_csv=True)
    if issues:
        raise RuntimeError(f"Dataset validation issues: {issues}")
    print(f"Validated {len(meta_df)} MAT recordings with 0 issues.")

    run_preprocessing()
    data = build_and_save_windowed_dataset(
        window_size=args.window_size,
        overlap=args.overlap,
    )
    print(
        f"Windowed dataset ready -> Train: {data['X_train'].shape}, "
        f"Val: {data['X_val'].shape}, Test: {data['X_test'].shape}"
    )


if __name__ == "__main__":
    main()
