"""Unified CLI entry point for the NeuroSense bearing fault diagnosis pipeline."""

import argparse
import sys

from scripts import build_features, compare_models, evaluate_models, prepare_data, train_models


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroSense End-to-End Pipeline")
    parser.add_argument(
        "stage",
        choices=["prepare", "features", "train", "evaluate", "compare", "all"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments passed to stage.")
    args = parser.parse_args()

    if args.stage == "prepare":
        sys.argv = ["prepare_data.py", *args.extra]
        prepare_data.main()
    elif args.stage == "features":
        sys.argv = ["build_features.py", *args.extra]
        build_features.main()
    elif args.stage == "train":
        sys.argv = ["train_models.py", *args.extra]
        train_models.main()
    elif args.stage == "evaluate":
        sys.argv = ["evaluate_models.py", *args.extra]
        evaluate_models.main()
    elif args.stage == "compare":
        sys.argv = ["compare_models.py", *args.extra]
        compare_models.main()
    elif args.stage == "all":
        sys.argv = ["prepare_data.py"]
        prepare_data.main()
        sys.argv = ["build_features.py"]
        build_features.main()
        sys.argv = ["train_models.py", *args.extra]
        train_models.main()
        sys.argv = ["evaluate_models.py"]
        evaluate_models.main()
        sys.argv = ["compare_models.py"]
        compare_models.main()


if __name__ == "__main__":
    main()
