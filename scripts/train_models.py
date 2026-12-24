"""CLI wrapper for the corrected leakage-free six-model training suite.

Runs controlled ablations (selection pool), freezes the protocol on validation,
then executes 2-fold condition-grouped nested CV (3 seeds), selection-pool
validation runs, single untouched-holdout evaluation, and artifact assembly.
"""

import sys

from scripts import run_corrected_pipeline


def main() -> None:
    extra = [a for a in sys.argv[1:] if a != "train_models.py"]
    sys.argv = ["run_corrected_pipeline.py", "--stage", "all", *extra]
    run_corrected_pipeline.main()


if __name__ == "__main__":
    main()
