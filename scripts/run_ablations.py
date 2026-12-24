"""CLI wrapper for the corrected controlled ablation suite (selection pool only)."""

import sys

from scripts import run_corrected_pipeline


def main() -> None:
    sys.argv = ["run_corrected_pipeline.py", "--stage", "ablations"]
    run_corrected_pipeline.main()


if __name__ == "__main__":
    main()
