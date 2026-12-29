import pandas as pd
import pytest

LONG_NAME = (
    "sub-01_ses-M000_T1w_segm-graymatter_space-Ixi549Space_modulated-{}_probability"
    "_space-AAL2_map-graymatter_statistics.tsv"
)
SHORT_NAME = "sub-01_ses-M000_T1w_space-AAL2_map-graymatter_statistics.tsv"


@pytest.mark.parametrize(
    "filenames,modulated,expected",
    [
        ([LONG_NAME.format("on")], "on", LONG_NAME.format("on")),
        (
            [LONG_NAME.format("on"), LONG_NAME.format("off")],
            "off",
            LONG_NAME.format("off"),
        ),
        ([SHORT_NAME], "on", SHORT_NAME),
        ([SHORT_NAME, LONG_NAME.format("on")], "on", LONG_NAME.format("on")),
    ],
)
def test_region_based_input_t1w_images(tmp_path, filenames, modulated, expected):
    """Check that the outputs of the t1-volume pipeline are found."""
    from clinica.pipelines.machine_learning.input import CAPSRegionBasedInput

    participants = pd.DataFrame(
        {"participant_id": ["sub-01"], "session_id": ["ses-M000"], "diagnosis": ["AD"]}
    )
    participants.to_csv(tmp_path / "diagnoses.tsv", sep="\t", index=False)
    participants.drop(columns="diagnosis").to_csv(
        tmp_path / "subjects.tsv", sep="\t", index=False
    )
    folder = tmp_path.joinpath(
        "subjects/sub-01/ses-M000/t1/spm/dartel/group-test/atlas_statistics"
    )
    folder.mkdir(parents=True)
    for filename in filenames:
        (folder / filename).touch()

    images = CAPSRegionBasedInput(
        {
            "caps_directory": tmp_path,
            "subjects_visits_tsv": tmp_path / "subjects.tsv",
            "diagnoses_tsv": tmp_path / "diagnoses.tsv",
            "group_label": "test",
            "image_type": "T1w",
            "atlas": "AAL2",
            "modulated": modulated,
        }
    ).get_images()

    assert images == [str(folder / expected)]
