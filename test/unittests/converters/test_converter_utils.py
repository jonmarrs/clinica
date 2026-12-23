from pathlib import Path
from string import Template
from typing import Optional, Union

import numpy as np
import pandas as pd
import pytest

from clinica.converters._utils import (
    _write_bids_validator_config,
    _write_bidsignore,
    _write_readme,
)
from clinica.converters.study_models import StudyName


def _create_participants_spec(tmp_path: Path) -> Path:
    spec_df = pd.DataFrame(
        {
            "BIDS CLINICA": [
                "participant_id",
                "alternative_id_1",
                "date_of_birth",
                "sex",
                "apoegen1",
            ],
            "ADNI": [np.nan, "PTID", np.nan, "PTGENDER", "APGEN1"],
            "ADNI location": [
                np.nan,
                "ADNIMERGE.csv",
                np.nan,
                "ADNIMERGE.csv",
                "APOERES.csv",
            ],
            "OASIS": [np.nan, "ID", np.nan, "M/F", np.nan],
            "OASIS location": [
                np.nan,
                "oasis_cross-sectional-5708aa0a98d82080.xlsx",
                np.nan,
                "oasis_cross-sectional-5708aa0a98d82080.xlsx",
                np.nan,
            ],
        }
    )
    spec_df.to_csv(tmp_path / "participant.tsv", sep="\t", index=False)

    return tmp_path


def _create_clinical_data(
    tmp_path: Path, study_name: StudyName, adni_genotype: Optional[bool] = False
) -> Path:
    clinical_path = tmp_path / "clinical_data"
    clinical_path.mkdir()

    if study_name == StudyName.ADNI:
        df_adnimerge = pd.DataFrame(
            {
                "RID": [1, 2, 3, 4, 5, 6],
                "PTID": [
                    "001_S_0001",
                    "001_S_0002",
                    "001_S_0003",
                    "001_S_0004",
                    "001_S_0005",
                    "001_S_0006",
                ],
                "PTGENDER": ["Male", "Female", "Male", "Female", "Female", None],
                "AGE": ["40", "50", "60", "70", "80", None],
            }
        )

        df_apoeres = pd.DataFrame(
            {
                "RID": [1, 2, 3, 4, 5, 6],
                "APGEN1": ["3", "3", "3", "3", None, "3"],
                "GEN2": ["2", "2", "2", "2", None, "2"],
            }
        )

        if adni_genotype:
            df_apoeres = pd.DataFrame(
                {
                    "RID": [1, 2, 3, 4, 5, 6],
                    "GENOTYPE": ["3/2", "3/2", "3/2", "3/2", None, "3/2"],
                    "GEN2": ["2", "2", "2", "2", None, "2"],
                }
            )

        df_adnimerge.to_csv(clinical_path / "ADNIMERGE.csv", index=False)
        df_apoeres.to_csv(clinical_path / "APOERES.csv", index=False)

    if study_name == StudyName.OASIS:
        df_oasis = pd.DataFrame(
            {
                "ID": [
                    "OAS1_0001_MR1",
                    "OAS1_0002_MR1",
                    "OAS1_0003_MR1",
                    "OAS1_0004_MR1",
                    "OAS1_0004_MR2",
                ],
                "M/F": ["F", "M", "F", "M", "M"],
                "Age": ["45", "50", "55", "60", "60"],
            }
        )
        df_oasis.to_excel(
            clinical_path / "oasis_cross-sectional-5708aa0a98d82080.xlsx", index=False
        )
    return clinical_path


@pytest.mark.parametrize(
    "study_name, bids_ids, expected, adni_genotype",
    [
        (
            StudyName.OASIS,
            ["sub-OASIS10001"],
            pd.DataFrame(
                {
                    "participant_id": ["sub-OASIS10001"],
                    "alternative_id_1": ["OAS1_0001_MR1"],
                    "sex": ["F"],
                }
            ),
            False,
        ),
        (
            StudyName.ADNI,
            ["sub-ADNI001S0001"],
            pd.DataFrame(
                {
                    "participant_id": ["sub-ADNI001S0001"],
                    "alternative_id_1": ["001_S_0001"],
                    "sex": ["Male"],
                    "apoegen1": ["3"],
                }
            ),
            True,
        ),
        (
            StudyName.OASIS,
            ["sub-OASIS10002", "sub-OASIS10004", "sub-OASIS10007"],
            pd.DataFrame(
                {
                    "participant_id": ["sub-OASIS10002", "sub-OASIS10004"],
                    "alternative_id_1": ["OAS1_0002_MR1", "OAS1_0004_MR1"],
                    "sex": ["M", "M"],
                }
            ),
            False,
        ),
        (
            StudyName.ADNI,
            ["sub-ADNI001S0005"],
            pd.DataFrame(
                {
                    "participant_id": ["sub-ADNI001S0005"],
                    "alternative_id_1": ["001_S_0005"],
                    "sex": ["Female"],
                    "apoegen1": ["n/a"],
                }
            ),
            False,
        ),
        (
            StudyName.ADNI,
            ["sub-ADNI001S0006"],
            pd.DataFrame(
                {
                    "participant_id": ["sub-ADNI001S0006"],
                    "alternative_id_1": ["001_S_0006"],
                    "sex": ["n/a"],
                    "apoegen1": [3.0],
                }
            ),
            False,
        ),
    ],
)
def test_create_participants_df(
    tmp_path, bids_ids, expected, study_name, adni_genotype
):
    from clinica.converters._utils import create_participants_df

    assert (
        create_participants_df(
            study_name,
            clinical_specifications_folder=_create_participants_spec(tmp_path),
            clinical_data_dir=_create_clinical_data(
                tmp_path, study_name, adni_genotype
            ),
            bids_ids=bids_ids,
        )
        .reset_index(drop=True)
        .equals(expected)
    )


@pytest.mark.parametrize("genotype_in_one_column", [True, False])
def test_create_participants_df_adni_genotypes_match_participants(
    tmp_path, genotype_in_one_column
):
    """ADNIMERGE has one row per visit while APOERES has one row per participant."""
    import clinica.converters.adni_to_bids as adni_to_bids
    from clinica.converters._utils import create_participants_df

    specifications = Path(adni_to_bids.__file__).parent / "specifications"
    df_specifications = pd.read_csv(specifications / "participant.tsv", sep="\t")
    columns = df_specifications.loc[
        df_specifications["ADNI location"] == "ADNIMERGE.csv", "ADNI"
    ]
    visits = pd.DataFrame(
        {
            "RID": [2, 2, 2, 3, 3, 5, 7],
            "PTID": ["011_S_0002"] * 3
            + ["022_S_0003"] * 2
            + ["011_S_0005"]
            + ["022_S_0007"],
            "APOE4": [0, 0, 0, 2, 2, 1, 1],
        }
    )
    visits.reindex(columns=columns).to_csv(tmp_path / "ADNIMERGE.csv", index=False)
    genotypes = pd.DataFrame(
        {"RID": [5, 3, 9, 2], "GENOTYPE": ["3/4", "4/4", "2/2", "2/3"]}
    )
    if not genotype_in_one_column:
        genotypes[["APGEN1", "APGEN2"]] = genotypes["GENOTYPE"].str.split(
            "/", expand=True
        )
        genotypes = genotypes.drop(columns="GENOTYPE")
    genotypes.to_csv(tmp_path / "APOERES.csv", index=False)

    result = create_participants_df(
        StudyName.ADNI,
        clinical_specifications_folder=specifications,
        clinical_data_dir=tmp_path,
        bids_ids=[
            "sub-ADNI011S0002",
            "sub-ADNI022S0003",
            "sub-ADNI011S0005",
            "sub-ADNI022S0007",
        ],
    ).set_index("participant_id")[["apoe4", "apoe_gen1", "apoe_gen2"]]

    known = result.drop(index="sub-ADNI022S0007").astype(int)
    assert known.loc["sub-ADNI011S0002"].to_list() == [0, 2, 3]
    assert known.loc["sub-ADNI022S0003"].to_list() == [2, 4, 4]
    assert known.loc["sub-ADNI011S0005"].to_list() == [1, 3, 4]
    assert result.loc["sub-ADNI022S0007"].to_list() == [1, "n/a", "n/a"]


def test_get_rows_of_participants():
    from clinica.converters._utils import get_rows_of_participants

    df = pd.DataFrame(
        {
            "RID": [4, 2, 2, 3, 3, 9],
            "APGEN1": [2, -4, 3, None, 4, 2],
            "APGEN2": [3, -4, 4, None, 4, 2],
        }
    )

    result = get_rows_of_participants(
        df, participants=pd.Series([2, 2, 3, 4, 5]), columns=["APGEN1", "APGEN2"]
    )

    assert result.index.to_list() == [0, 1, 2, 3, 4]
    assert result["RID"].to_list() == [2, 2, 3, 4, 5]
    assert result["APGEN1"].to_list()[:4] == [3, 3, 4, 2]
    assert result["APGEN2"].to_list()[:4] == [4, 4, 4, 3]
    assert result.loc[4, ["APGEN1", "APGEN2"]].isna().all()


@pytest.mark.parametrize(
    "asked, obtained, expected",
    [
        (
            ["sub-OASIS10001", "sub-OASIS10002"],
            ["sub-OASIS10002", "sub-OASIS10001"],
            set(),
        ),
        (["sub-OASIS10001"], ["sub-OASIS10002"], {"sub-OASIS10001"}),
        (["sub-OASIS10001"], [], {"sub-OASIS10001"}),
    ],
)
def test_comparing_expected_vs_obtained_bids_ids(asked, obtained, expected):
    from clinica.converters._utils import comparing_expected_vs_obtained_bids_ids
    from clinica.converters.study_models import OASISBIDSSubjectID

    assert (
        set(
            comparing_expected_vs_obtained_bids_ids(
                [OASISBIDSSubjectID(subject) for subject in asked],
                [OASISBIDSSubjectID(subject) for subject in obtained],
            )
        )
        == expected
    )


def test_install_nifti_from_directory(tmp_path):
    import gzip

    from clinica.converters._utils import install_nifti

    source_dir = tmp_path / "source_dir"
    source_dir.mkdir()

    nifti_file = source_dir / "test.nii.gz"
    nifti_file.write_bytes(b"NIfTI test data")

    output_path = tmp_path / "output.nii.gz"

    install_nifti(sourcedata_dir=source_dir, bids_filename=output_path)

    assert output_path.exists()

    with gzip.open(output_path, "rb") as f:
        content = f.read()
        assert content == b"NIfTI test data"


def test_install_nifti_from_zip(tmp_path):
    from zipfile import ZipFile

    from clinica.converters._utils import install_nifti

    source_dir = tmp_path / "source_zip"
    source_dir.mkdir()

    nifti_file = source_dir / "test.nii.gz"
    nifti_file.write_bytes(b"NIfTI test data")

    zip_path = tmp_path / "archive.zip"
    with ZipFile(zip_path, "w") as zipf:
        zipf.write(nifti_file, arcname="test.nii.gz")

    output_path = tmp_path / "output.nii.gz"

    install_nifti(
        sourcedata_dir=zip_path,
        bids_filename=output_path,
        source_filename="test.nii.gz",
    )

    assert output_path.exists()

    with open(output_path, "rb") as f:
        content = f.read()
        assert content == b"NIfTI test data"


@pytest.mark.parametrize("compress", [True, False])
@pytest.mark.parametrize("sidecar", [True, False])
def test_build_dcm2niix_command(tmp_path, compress: bool, sidecar: bool):
    from clinica.converters._utils import _build_dcm2niix_command

    compress_flag = "y" if compress else "n"
    sidecar_flag = "y" if sidecar else "n"
    expected = ["dcm2niix", "-w", "0", "-f", "fmt", "-o", str(tmp_path / "out")]
    if compress:
        expected += ["-9"]
    expected += ["-z", compress_flag, "-b", sidecar_flag]
    if sidecar:
        expected += ["-ba", "y"]
    expected += [str(tmp_path / "in")]

    assert (
        _build_dcm2niix_command(
            tmp_path / "in",
            tmp_path / "out",
            "fmt",
            compress=compress,
            bids_sidecar=sidecar,
        )
        == expected
    )


@pytest.fixture
def expected_content(name: str, study_name: StudyName) -> str:
    if name == "readme":
        return _get_expected_readme_content(study_name)
    elif name == "bids-validator":
        return _expected_validator_content()
    return "\n".join(["swi/", "conversion_info/"])


def _expected_validator_content() -> str:
    import json

    from clinica.converters._utils import BIDS_VALIDATOR_CONFIG

    return json.dumps(BIDS_VALIDATOR_CONFIG, indent=4)


def _validate_file_and_content(file: Path, expected_content: str) -> None:
    assert file.exists()
    assert file.read_text() == expected_content


EXPECTED_MODALITY_AGNOSTIC_FILES = {
    "description": "dataset_description.json",
    "readme": "README",
    "bids-validator": ".bids-validator-config.json",
    "bidsignore": ".bidsignore",
}


@pytest.fixture
def expected_description_content(
    study_name: StudyName,
    bids_version: Union[None, str],
) -> str:
    import json

    from clinica.dataset import BIDS_VERSION

    expected_version = BIDS_VERSION if bids_version is None else bids_version
    desc_dict = {
        "Name": study_name.value,
        "BIDSVersion": str(expected_version),
        "DatasetType": "raw",
    }
    return json.dumps(desc_dict, indent=4)


@pytest.mark.parametrize("study_name", StudyName)
@pytest.mark.parametrize("bids_version", [None, "1.6.0", "1.7.0"])
def test_write_bids_dataset_description(
    tmp_path,
    study_name: StudyName,
    bids_version: Optional[str],
    expected_description_content,
):
    """Test function `_write_bids_dataset_description`.

    .. note::
        Tested independently for convenience since it takes
        a different set of input parameters.

    """
    from clinica.converters._utils import _write_bids_dataset_description

    _write_bids_dataset_description(study_name, tmp_path, bids_version=bids_version)
    _validate_file_and_content(
        tmp_path / EXPECTED_MODALITY_AGNOSTIC_FILES["description"],
        expected_description_content,
    )


MODALITY_AGNOSTIC_FILE_WRITERS = {
    #    "readme": _write_readme,
    "bids-validator": _write_bids_validator_config,
    "bidsignore": _write_bidsignore,
}


@pytest.mark.parametrize("study_name", StudyName)
@pytest.mark.parametrize("name,writer", MODALITY_AGNOSTIC_FILE_WRITERS.items())
def test_modality_agnostic_file_writers(
    tmp_path, study_name, name, writer, expected_content
):
    """Test helper functions of the function `write_modality_agnostic_files`."""
    writer(tmp_path)
    _validate_file_and_content(
        tmp_path / EXPECTED_MODALITY_AGNOSTIC_FILES[name], expected_content
    )


def test_write_modality_agnostic_files(tmp_path):
    """Test function `write_modality_agnostic_files`."""
    import os

    from clinica.converters._utils import write_modality_agnostic_files

    data_dict = {"link": "", "desc": ""}
    assert len(os.listdir(tmp_path)) == 0
    write_modality_agnostic_files(StudyName.ADNI, data_dict, tmp_path)
    files = os.listdir(tmp_path)
    assert len(files) == 4
    for _, v in EXPECTED_MODALITY_AGNOSTIC_FILES.items():
        assert v in files


EXPECTED_README_CONTENT = Template(
    (
        "This BIDS directory was generated with Clinica v$version.\n"
        "More information on $website\n"
        "\n"
        "Study: $study\n"
        "\n"
        "description\n\n"
        "Find more about it and about the data user agreement: link"
    )
)


def _get_expected_readme_content(study_name: StudyName) -> str:
    import clinica

    return EXPECTED_README_CONTENT.safe_substitute(
        version=clinica.__version__,
        website="https://www.clinica.run",
        study=study_name.value,
    )


@pytest.mark.parametrize("study_name", StudyName)
@pytest.mark.parametrize("bids_version", ["1.7.0"])
def test_write_bids_readme(
    tmp_path,
    study_name: StudyName,
    bids_version,
):
    """Test function `_write_bids_readme`.

    .. note::
        Tested independently for convenience since it takes
        a different set of input parameters.

    """
    data_dict = {"link": "link", "desc": "description"}
    _write_readme(study_name=study_name, data_dict=data_dict, bids_dir=tmp_path)
    _validate_file_and_content(
        file=tmp_path / EXPECTED_MODALITY_AGNOSTIC_FILES["readme"],
        expected_content=_get_expected_readme_content(study_name),
    )


@pytest.mark.parametrize(
    "input,expected",
    [
        ("bl", "ses-M000"),
        ("m0", "ses-M000"),
        ("m3", "ses-M003"),
        ("m03", "ses-M003"),
        ("m003", "ses-M003"),
        ("m0003", "ses-M003"),
        ("m00", "ses-M000"),
        ("m0000000", "ses-M000"),
    ],
)
def test_viscode_to_session(input: str, expected: str):
    """Test function `viscode_to_session`."""
    from clinica.converters._utils import viscode_to_session

    assert viscode_to_session(input) == expected


@pytest.mark.parametrize(
    "viscode", ["c1", "A123", "foo", "foo-M1", "ses-M000", "None", ""]
)
def test_viscode_to_session_error(viscode: str):
    from clinica.converters._utils import viscode_to_session

    with pytest.raises(
        ValueError, match=f"The viscode {viscode} is not correctly formatted."
    ):
        viscode_to_session(viscode)


def test_viscode_to_session_with_custom_baseline_identifiers():
    from clinica.converters._utils import viscode_to_session

    assert (
        viscode_to_session("base", baseline_identifiers={"base", "foo"}) == "ses-M000"
    )
    assert viscode_to_session("foo", baseline_identifiers={"base", "foo"}) == "ses-M000"
    with pytest.raises(ValueError, match="The viscode bl is not correctly formatted."):
        viscode_to_session("bl", baseline_identifiers={"base", "foo"})


def test_get_subjects_list_from_file(tmp_path):
    from clinica.converters._utils import get_subjects_list_from_file

    with open(tmp_path / "subjects.txt", "w") as f:
        f.write("IXI123\nIXI001")

    assert get_subjects_list_from_file(tmp_path / "subjects.txt") == [
        "IXI123",
        "IXI001",
    ]
