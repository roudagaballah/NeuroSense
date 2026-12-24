"""Tests verifying centralized configuration and repository-local paths."""

from config import params


def test_project_root_and_paths_stay_inside_repo():
    root = params.PROJECT_ROOT.resolve()
    assert root.name == "NeuroSense"
    for p in (
        params.RAW_DATA_DIR,
        params.PROCESSED_DATA_DIR,
        params.METADATA_DIR,
        params.SPLITS_DIR,
        params.WINDOWED_DATASET_DIR,
        params.FEATURES_DIR,
        params.CHECKPOINTS_DIR,
        params.FINAL_MODELS_DIR,
        params.METRICS_DIR,
        params.FIGURES_DIR,
        params.COMPARISONS_DIR,
    ):
        resolved = p.resolve()
        assert root in resolved.parents or resolved == root
        assert "DELLL" not in str(resolved).upper()


def test_class_mappings_consistent():
    assert len(params.CLASS_NAMES) == 4
    assert set(params.CLASS_NAMES) == {"Normal", "Inner_Race", "Ball", "Outer_Race"}
    assert len(params.CLASS_TO_INDEX) == 4
    assert params.TARGET_SAMPLING_RATE == 12000
