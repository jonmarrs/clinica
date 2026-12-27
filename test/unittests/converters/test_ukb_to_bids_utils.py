from cmath import nan
from pathlib import Path

import pandas as pd
import pytest
from fsspec.implementations.local import LocalFileSystem


def test_read_imaging_data(tmp_path):
    import shutil

    from clinica.converters.ukb_to_bids._utils import read_imaging_data

    path_to_zip = tmp_path / "alt"
    shutil.make_archive(path_to_zip, "zip", tmp_path)
    with pytest.raises(
        ValueError,
        match=f"No imaging data were found in the provided folder: {path_to_zip}, "
        "or they are not handled by Clinica. Please check your data.",
    ):
        read_imaging_data(path_to_zip)


@pytest.mark.parametrize(
    "sidecars, expected", [([], {".nii.gz"}), (["truc.json"], {".nii.gz", ".json"})]
)
def test_get_extensions_from_sidecars_success(sidecars, expected):
    from clinica.converters.ukb_to_bids._utils import _get_extensions_from_sidecars

    assert expected == set(_get_extensions_from_sidecars(sidecars))


@pytest.mark.parametrize("sidecars", [["foo"], [".bar"]])
def test_get_extensions_from_sidecars_error(sidecars):
    from clinica.converters.ukb_to_bids._utils import _get_extensions_from_sidecars

    assert _get_extensions_from_sidecars(sidecars) == [".nii.gz"]


@pytest.mark.parametrize(
    "subject_id, source_session, age_2, age_3, expected",
    [
        ("sub1", "2", nan, nan, None),
        ("sub2", "2", 23, nan, 23),
        ("sub3", "3", nan, nan, None),
        ("sub4", "3", nan, 35, 35),
        ("sub5", "4", 0, 0, None),
    ],
)
def test_select_sessions(subject_id, source_session, age_2, age_3, expected):
    from clinica.converters.ukb_to_bids._utils import _select_sessions

    clinical_data = pd.Series(
        {
            "eid": subject_id,
            "source_sessions_number": source_session,
            "age_when_attended_assessment_centre_f21003_2_0": age_2,
            "age_when_attended_assessment_centre_f21003_3_0": age_3,
        }
    )

    assert expected == _select_sessions(clinical_data)


def test_write_description_and_participants(tmp_path):
    from clinica.converters.ukb_to_bids._utils import (
        _write_description_and_participants,
    )

    to = tmp_path / "BIDS"
    participants = pd.DataFrame(
        {
            "participants": ["1", "2", "2"],
            "sessions": ["ses-M000", "ses-M000", "ses-M001"],
            "modality": ["dwi", "dwi", "dwi"],
            "bids_filename": ["1-0-dwi", "2-0-dwi", "2-1-dwi"],
            "sex": ["F", "F", "F"],
        }
    )
    participants.set_index(
        ["participants", "sessions", "modality", "bids_filename"], inplace=True
    )
    _write_description_and_participants(
        participants, to, LocalFileSystem(auto_mkdir=True)
    )

    tsv_files = list(to.rglob("*tsv"))
    json_files = list(to.rglob("*json"))

    assert len(tsv_files) == 1
    assert len(json_files) == 1

    tsv = pd.read_csv(tsv_files[0], sep="\t")
    assert set(tsv.columns) == {"participants", "sex"}
    assert len(tsv) == 2


def test_write_sessions(tmp_path):
    from clinica.converters.ukb_to_bids._utils import _write_sessions

    to = tmp_path / "BIDS"

    sessions = pd.DataFrame(
        {
            "participant_id": ["1", "2", "2"],
            "sessions": ["ses-M000", "ses-M000", "ses-M001"],
            "modality": ["dwi", "dwi", "dwi"],
            "bids_filename": ["1-0-dwi", "2-0-dwi", "2-1-dwi"],
            "session_identifier": ["2", "2", "3"],
        }
    )
    sessions.set_index(
        ["participant_id", "sessions", "modality", "bids_filename"], inplace=True
    )

    _write_sessions(sessions, to, LocalFileSystem(auto_mkdir=True))
    tsv_files = list(to.rglob("*tsv"))

    assert len(tsv_files) == 2

    tsv = pd.read_csv(to / "2" / "2_sessions.tsv", sep="\t")
    assert len(tsv) == 2


def test_write_scans(tmp_path):
    from clinica.converters.ukb_to_bids._utils import _write_scans

    to = tmp_path / "BIDS"
    (to / "sub-001" / "ses-M000").mkdir(parents=True, exist_ok=True)
    scans = pd.DataFrame(
        pd.DataFrame(
            {
                "participant_id": ["sub-001"],
                "sessions": ["ses-M000"],
                "modality": ["T1w"],
                "bids_filename": ["sub-001_ses-M000_T1w"],
                "bids_full_path": [
                    to / "sub-001" / "ses-M000" / "sub-001_ses-M000_T1w"
                ],
                "sidecars": [["truc.json"]],
            }
        )
    )
    _write_scans(scans, to)
    tsv_files = list(to.rglob("*tsv"))
    assert len(tsv_files) == 1
    tsv = pd.read_csv(tsv_files[0], sep="\t")
    assert len(tsv) == 2


def _build_merged_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "eid": [1000001, 1000001],
            "sex_f31_0_0": [0, 0],
            "year_of_birth_f34_0_0": [1945, 1945],
            "age_at_recruitment_f21022_0_0": [63, 63],
            "age_when_attended_assessment_centre_f21003_2_0": [71.0, 71.0],
            "age_when_attended_assessment_centre_f21003_3_0": [74.0, 74.0],
            "source_zipfile": ["1000001_20252_2_0.zip", "1000001_20252_3_0.zip"],
            "source_filename": [Path("T1/T1.nii.gz"), Path("T1/T1.nii.gz")],
            "filename": ["T1.nii.gz", "T1.nii.gz"],
            "source_id": [1000001, 1000001],
            "modality_num": ["20252", "20252"],
            "source_sessions_number": ["2", "3"],
        }
    )


def test_prepare_dataset_to_bids_format_ages():
    from clinica.converters.ukb_to_bids._utils import prepare_dataset_to_bids_format

    result = prepare_dataset_to_bids_format(_build_merged_data())

    assert result["participants"]["age"].to_list() == [63, 63]
    sessions = result["sessions"].reset_index("sessions")
    assert sessions["sessions"].to_list() == ["ses-M000", "ses-M036"]
    assert sessions["age_at_session"].to_list() == [71, 74]


@pytest.mark.parametrize(
    "modality_num,task", [("20217", "facesshapesemotion"), ("20225", "rest")]
)
def test_write_images_task_name(tmp_path, mocker, modality_num, task):
    import json
    import zipfile

    from clinica.converters.ukb_to_bids._utils import _write_images

    def mock_dcm2niix(command, **kwargs):
        (Path(command[-1]) / "image.nii.gz").write_text("image")
        (Path(command[-1]) / "image.json").write_text(json.dumps({"EchoTime": 0.039}))

    mocker.patch("subprocess.run", side_effect=mock_dcm2niix)
    source = tmp_path / "source"
    source.mkdir()
    with zipfile.ZipFile(source / f"1_{modality_num}_2_0.zip", "w") as f:
        f.writestr("1.dcm", "")
    bids_path = f"sub-UKB1/ses-M000/func/sub-UKB1_ses-M000_task-{task}_bold"
    scans = pd.DataFrame(
        {
            "bids_full_path": [bids_path],
            "modality_num": [modality_num],
            "source_zipfile": [f"1_{modality_num}_2_0.zip"],
            "source_filename": ["fMRI.dcm"],
            "sidecars": [[]],
        }
    )

    _write_images(scans, tmp_path / "bids", source, fs=LocalFileSystem(auto_mkdir=True))

    metadata = json.loads((tmp_path / "bids" / f"{bids_path}.json").read_text())
    assert metadata == {"EchoTime": 0.039, "TaskName": task}
