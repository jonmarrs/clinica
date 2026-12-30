import json

import pytest

from clinica.dataset import DatasetType


@pytest.mark.parametrize("dataset_type", ["raw", "derivative"])
def test_get_dataset_type(tmp_path, dataset_type: str):
    from clinica.dataset import get_dataset_type

    with open(tmp_path / "dataset_description.json", "w") as fp:
        json.dump(
            {"Name": "Test", "DatasetType": dataset_type, "BIDSVersion": "1.7.0"}, fp
        )

    assert get_dataset_type(tmp_path) == DatasetType(dataset_type)


@pytest.mark.parametrize(
    "metadata",
    [
        {"Name": "Test", "DatasetType": "foo", "BIDSVersion": "1.7.0"},
        {"Name": "Test", "DatasetType": "Raw", "BIDSVersion": "1.7.0"},
        {"Name": "Test", "DatasetType": 123, "BIDSVersion": "1.7.0"},
        {"Name": "Test", "DatasetType": None, "BIDSVersion": "1.7.0"},
        {"Name": "Test", "BIDSVersion": "1.7.0"},
        ["raw"],
        "raw",
        42,
    ],
)
def test_get_dataset_type_badly_formatted_description(tmp_path, metadata):
    from clinica.dataset import get_dataset_type
    from clinica.utils.exceptions import ClinicaDatasetError

    with open(tmp_path / "dataset_description.json", "w") as fp:
        json.dump(metadata, fp)

    with pytest.raises(
        ClinicaDatasetError,
        match="badly formatted dataset_description.json",
    ):
        get_dataset_type(tmp_path)


def test_get_dataset_type_description_is_a_directory(tmp_path):
    from clinica.dataset import get_dataset_type
    from clinica.utils.exceptions import ClinicaDatasetError

    (tmp_path / "dataset_description.json").mkdir()

    with pytest.raises(
        ClinicaDatasetError,
        match="missing a dataset_description.json file",
    ):
        get_dataset_type(tmp_path)
