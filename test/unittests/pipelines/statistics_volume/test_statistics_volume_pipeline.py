import json
from pathlib import Path

import pandas as pd
import pytest

from clinica.utils.exceptions import ClinicaException


def _build_pipeline(tmp_path: Path, subjects_with_images: tuple[str, ...]):
    from clinica.pipelines.statistics_volume.statistics_volume_pipeline import (
        StatisticsVolume,
    )

    caps = tmp_path / "caps"
    (caps / "groups").mkdir(parents=True)
    (caps / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "test",
                "BIDSVersion": "1.7.0",
                "CAPSVersion": "1.0.0",
                "DatasetType": "derivative",
                "Processing": [],
            }
        )
    )
    subjects = ("sub-01", "sub-02", "sub-03", "sub-04")
    for subject in subjects:
        folder = caps / "subjects" / subject / "ses-M000/pet/preprocessing/group-Dartel"
        folder.mkdir(parents=True)
        if subject in subjects_with_images:
            (
                folder / f"{subject}_ses-M000_trc-18FFDG_rec-coregiso_pet_"
                "space-Ixi549Space_suvr-pons_mask-brain_fwhm-8mm_pet.nii.gz"
            ).touch()
    pd.DataFrame(
        {
            "participant_id": subjects,
            "session_id": "ses-M000",
            "group": ["AD", "CN", "AD", "CN"],
            "age": [70, 71, 72, 73],
        }
    ).to_csv(tmp_path / "subjects.tsv", sep="\t", index=False)

    pipeline = StatisticsVolume(
        caps_directory=str(caps),
        tsv_file=str(tmp_path / "subjects.tsv"),
        base_dir=str(tmp_path / "wd"),
        parameters={
            "orig_input_data_volume": "pet-volume",
            "acq_label": "18FFDG",
            "suvr_reference_region": "pons",
            "contrast": "group",
        },
        name="statistics-volume",
        group_label="Test",
    )
    pipeline._check_pipeline_parameters()
    pipeline.determine_subject_and_session_to_process()

    return pipeline


@pytest.mark.parametrize(
    "subjects_with_images",
    [("sub-01", "sub-02", "sub-03", "sub-04"), ("sub-01", "sub-03", "sub-04")],
)
def test_rows_of_the_tsv_file_match_the_images(tmp_path, subjects_with_images):
    pipeline = _build_pipeline(tmp_path, subjects_with_images)

    pipeline._build_input_node()

    images = pipeline.get_node("LoadingCLIArguments").inputs.input_files
    assert [Path(f).name.split("_")[0] for f in images] == list(subjects_with_images)
    assert pd.read_csv(pipeline.tsv_file, sep="\t")["participant_id"].to_list() == list(
        subjects_with_images
    )


def test_no_image_found(tmp_path):
    pipeline = _build_pipeline(tmp_path, ())

    with pytest.raises(ClinicaException, match="No image was found"):
        pipeline._build_input_node()
