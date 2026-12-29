import json
from pathlib import Path

import pandas as pd
import pytest


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def _write_description(folder: Path, dataset_type: str) -> None:
    folder.mkdir(parents=True)
    (folder / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "Test",
                "BIDSVersion": "1.7.0",
                "CAPSVersion": "1.0.0",
                "DatasetType": dataset_type,
            }
        )
    )


@pytest.fixture
def bids(tmp_path) -> Path:
    folder = tmp_path / "bids"
    _write_description(folder, "raw")
    for participant in ("sub-01", "sub-02"):
        prefix = f"{participant}_ses-M000"
        session = folder / participant / "ses-M000"
        _touch(session / "anat" / f"{prefix}_T1w.nii.gz")
        for tracer in ("18FFDG", "18FAV45"):
            _touch(session / "pet" / f"{prefix}_trc-{tracer}_pet.nii.gz")
    return folder


@pytest.fixture
def caps(tmp_path) -> Path:
    # The name of the parent folder should not be mistaken for the PVC label
    folder = tmp_path / "study_pvc" / "caps"
    _write_description(folder, "derivative")
    (folder / "groups" / "group-AD").mkdir(parents=True)
    for participant in ("sub-01", "sub-02"):
        (folder / "subjects" / participant / "ses-M000").mkdir(parents=True)
    return folder


def _run(bids: Path, caps: Path, output: Path) -> pd.DataFrame:
    from clinica.iotools.data_handling import compute_missing_processing

    compute_missing_processing(bids, caps, output)

    return pd.read_csv(output, sep="\t").set_index("participant_id")


@pytest.mark.parametrize(
    "folder,column", [("t1_linear", "t1-linear"), ("flair_linear", "flair_linear")]
)
def test_compute_missing_processing_anat_linear(tmp_path, bids, caps, folder, column):
    session = caps / "subjects" / "sub-01" / "ses-M000"
    _touch(session / folder / "sub-01_ses-M000_space-MNI152NLin2009cSym_T1w.nii.gz")

    result = _run(bids, caps, tmp_path / "output.tsv")

    assert result[column].to_dict() == {"sub-01": 1, "sub-02": 0}


def test_compute_missing_processing_pet_volume(tmp_path, bids, caps):
    folder = (
        caps / "subjects" / "sub-01" / "ses-M000" / "pet/preprocessing" / "group-AD"
    )
    prefix = "sub-01_ses-M000"
    suffix = "suvr-pons_pet.nii.gz"
    _touch(folder / f"{prefix}_trc-18FFDG_pet_space-Ixi549Space_{suffix}")
    _touch(folder / f"{prefix}_trc-18FAV45_pet_space-Ixi549Space_pvc-rbv_{suffix}")

    result = _run(bids, caps, tmp_path / "output.tsv")

    columns = [column for column in result.columns if column.startswith("pet-volume")]
    assert result.loc["sub-01", columns].to_dict() == {
        "pet-volume_trc-18FFDG_group-AD_pvc-True": 0,
        "pet-volume_trc-18FFDG_group-AD_pvc-False": 1,
        "pet-volume_trc-18FAV45_group-AD_pvc-True": 1,
        "pet-volume_trc-18FAV45_group-AD_pvc-False": 0,
    }
    assert not result.loc["sub-02", columns].any()
