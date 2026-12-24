"""CLI wrapper for corrected validation-only model selection and comparison."""

from pathlib import Path

import pandas as pd

from config.params import COMPARISONS_DIR
from scripts.assemble_corrected_results import assemble


def main() -> None:
    assemble()
    comp_path = COMPARISONS_DIR / "model_comparison_selection_cv.csv"
    if comp_path.exists():
        print(pd.read_csv(comp_path).to_string(index=False))


if __name__ == "__main__":
    main()
