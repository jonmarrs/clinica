import re

import pytest

from clinica.utils.testing_utils import build_caps_directory


@pytest.mark.parametrize("entities", ["", "_run-1", "_acq-MPRAGE_run-02"])
def test_spatial_svm_t1_volume_output_folder(tmp_path, entities):
    """Check that the regularized images are saved in the folder of the session."""
    from clinica.pipelines.machine_learning_spatial_svm.spatial_svm_pipeline import (
        SpatialSVM,
    )

    caps = build_caps_directory(
        tmp_path / "caps",
        {
            "pipelines": {"machinelearning-prepare-spatial-svm": {}},
            "subjects": {"sub-01": ["ses-M000"]},
        },
    )
    pipeline = SpatialSVM(
        caps_directory=str(caps),
        parameters={"orig_input_data_ml": "t1-volume"},
        group_label="test",
    )
    pipeline._check_pipeline_parameters()
    pipeline._build_core_nodes()
    prefix = f"sub-01_ses-M000{entities}_T1w_segm-graymatter_space-Ixi549Space"

    output = (
        "caps/regularized_image/_heat_solver_equation0/"
        f"regularized_{prefix}_modulated-on_probability.nii.gz"
    )
    for pattern, replacement in pipeline.get_node("sinker").inputs.regexp_substitutions:
        output = re.sub(pattern, replacement, output)

    assert output == (
        "caps/subjects/sub-01/ses-M000/machine_learning/input_spatial_svm/group-test/"
        f"{prefix}_modulated-on_spatialregularization.nii.gz"
    )
