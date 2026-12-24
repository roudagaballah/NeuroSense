"""Execute and save notebooks 01-08 in dependency order with genuine outputs.

Run from the repository root: ``python -m scripts.run_notebooks``.
Each notebook runs in its own kernel with the ``notebooks/`` directory as the
working directory, matching the relative ``PROJECT_ROOT = Path.cwd().parent``
convention used inside the notebooks.
"""

import argparse
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from config.params import PROJECT_ROOT

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
ORDER = [
    "01_data_understanding_and_loading.ipynb",
    "02_preprocessing_and_splitting.ipynb",
    "03_windowing_and_dataset_preparation.ipynb",
    "04_feature_engineering_and_ann.ipynb",
    "05_cnn_models.ipynb",
    "06_recurrent_models.ipynb",
    "07_training_evaluation_and_comparison.ipynb",
    "08_final_experimental_summary.ipynb",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute NeuroSense notebooks in order.")
    parser.add_argument(
        "--only", nargs="+", choices=ORDER, default=None,
        help="Optional subset of notebook filenames to execute.",
    )
    args = parser.parse_args()
    targets = args.only or ORDER

    for name in targets:
        path = NOTEBOOKS_DIR / name
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(
            nb,
            timeout=1800,
            kernel_name="python3",
            resources={"metadata": {"path": str(NOTEBOOKS_DIR)}},
            allow_errors=False,
        )
        t0 = time.perf_counter()
        client.execute()
        nbformat.write(nb, path)
        executed = sum(
            1 for cell in nb.cells
            if cell.cell_type == "code" and cell.execution_count is not None
        )
        errors = sum(
            1 for cell in nb.cells
            for out in cell.get("outputs", [])
            if out.get("output_type") == "error"
        )
        print(f"OK {name} | {time.perf_counter() - t0:.1f}s | executed={executed} | errors={errors}")


if __name__ == "__main__":
    main()
