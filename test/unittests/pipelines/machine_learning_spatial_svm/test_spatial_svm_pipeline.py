import json

import pytest


@pytest.fixture
def caps(tmp_path):
    caps = tmp_path / "caps"
    template = caps / "groups" / "group-test" / "t1" / "group-test_template.nii.gz"
    session = caps / "subjects" / "sub-01" / "ses-M000"
    t1 = session / "t1" / "spm" / "dartel" / "group-test"
    pet = session / "pet" / "preprocessing" / "group-test"
    for file in (
        template,
        t1
        / "sub-01_ses-M000_T1w_segm-graymatter_space-Ixi549Space_modulated-on_probability.nii.gz",
        pet / "sub-01_ses-M000_trc-18FFDG_pet_space-Ixi549Space_suvr-pons_pet.nii.gz",
        pet
        / "sub-01_ses-M000_trc-18FFDG_pet_space-Ixi549Space_suvr-pons_mask-brain_pet.nii.gz",
    ):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    (caps / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "test",
                "BIDSVersion": "1.7.0",
                "CAPSVersion": "1.0.0",
                "DatasetType": "derivative",
            }
        )
    )
    return caps


@pytest.mark.parametrize(
    "parameters,expected",
    [
        (
            {"orig_input_data_ml": "t1-volume"},
            "sub-01_ses-M000_T1w_segm-graymatter_space-Ixi549Space_modulated-on_probability.nii.gz",
        ),
        (
            {
                "orig_input_data_ml": "pet-volume",
                "acq_label": "18FFDG",
                "suvr_reference_region": "pons",
            },
            "sub-01_ses-M000_trc-18FFDG_pet_space-Ixi549Space_suvr-pons_pet.nii.gz",
        ),
    ],
    ids=("t1-volume", "pet-volume"),
)
def test_spatial_svm_input_images(tmp_path, caps, parameters, expected):
    from pathlib import Path

    from clinica.pipelines.machine_learning_spatial_svm.spatial_svm_pipeline import (
        SpatialSVM,
    )

    pipeline = SpatialSVM(
        caps_directory=str(caps),
        base_dir=str(tmp_path / "working_directory"),
        parameters=parameters,
        group_label="test",
    )
    pipeline.build()

    images = pipeline.get_node("LoadingCLIArguments").inputs.input_image
    assert [Path(image).name for image in images] == [expected]


@pytest.mark.parametrize(
    "input_data,filename,expected",
    [
        (
            "t1-volume",
            "sub-01_ses-M000_T1w_segm-graymatter_space-Ixi549Space_modulated-on_probability.nii.gz",
            "sub-01_ses-M000_T1w_segm-graymatter_space-Ixi549Space_modulated-on_spatialregularization.nii.gz",
        ),
        (
            "pet-volume",
            "sub-01_ses-M000_trc-18FFDG_pet_space-Ixi549Space_suvr-pons_pet.nii.gz",
            "sub-01_ses-M000_trc-18FFDG_pet_space-Ixi549Space_suvr-pons_spatialregularization.nii.gz",
        ),
        (
            "pet-volume",
            "sub-01_ses-M000_trc-18FAV45_rec-coregavg_pet_space-Ixi549Space_pvc-rbv_suvr-cerebellumPons_pet.nii.gz",
            "sub-01_ses-M000_trc-18FAV45_rec-coregavg_pet_space-Ixi549Space_pvc-rbv_suvr-cerebellumPons_spatialregularization.nii.gz",
        ),
    ],
)
def test_spatial_svm_output_filename(tmp_path, caps, input_data, filename, expected):
    import re

    from clinica.pipelines.machine_learning_spatial_svm.spatial_svm_pipeline import (
        SpatialSVM,
    )

    pipeline = SpatialSVM(
        caps_directory=str(caps),
        base_dir=str(tmp_path / "working_directory"),
        parameters={
            "orig_input_data_ml": input_data,
            "acq_label": "18FFDG",
            "suvr_reference_region": "pons",
        },
        group_label="test",
    )
    pipeline.build()

    output = f"/caps/regularized_image/_heat_solver_equation0/regularized_{filename}"
    for pattern, replacement in pipeline.get_node("sinker").inputs.regexp_substitutions:
        output = re.sub(pattern, replacement, output)

    assert output == (
        "/caps/subjects/sub-01/ses-M000/machine_learning/input_spatial_svm/"
        f"group-test/{expected}"
    )
