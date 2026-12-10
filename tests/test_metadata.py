import pytest

from src.metadata import build_metadata


@pytest.fixture
def metadata():
    return build_metadata()


def test_metadata_shape(metadata):
    assert metadata.shape == (40, 6)


def test_recording_ids_are_unique(metadata):
    assert metadata["recording_id"].is_unique


def test_class_distribution(metadata):
    expected = {
        "Normal": 4,
        "Inner_Race": 12,
        "Outer_Race": 12,
        "Ball": 12,
    }

    assert metadata["class_label"].value_counts().to_dict() == expected


def test_load_distribution(metadata):
    expected = {
        "Normal": [1, 1, 1, 1],
        "Inner_Race": [3, 3, 3, 3],
        "Outer_Race": [3, 3, 3, 3],
        "Ball": [3, 3, 3, 3],
    }

    actual = (
        metadata.groupby(["class_label", "load_hp"])
        .size()
        .unstack(fill_value=0)
    )

    for class_name, counts in expected.items():
        assert actual.loc[class_name].tolist() == counts


def test_fault_diameters(metadata):
    faulty = metadata[metadata["class_label"] != "Normal"]

    assert set(faulty["fault_diameter"]) == {
        0.007, 0.014, 0.021
    }


def test_normal_has_no_fault_diameter(metadata):
    normal = metadata[metadata["class_label"] == "Normal"]

    assert normal["fault_diameter"].isna().all()


def test_rpm_availability(metadata):
    assert metadata["rpm"].notna().sum() == 38


def test_load_values(metadata):
    assert set(metadata["load_hp"]) == {0, 1, 2, 3}
