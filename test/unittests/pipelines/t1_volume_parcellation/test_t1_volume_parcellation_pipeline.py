import re

import pytest

from clinica.utils.testing_utils import build_caps_directory


def test_t1_volume_parcellation_info_loading(tmp_path):
    from clinica.pipelines.t1_volume_parcellation.t1_volume_parcellation_pipeline import (
        T1VolumeParcellation,
    )

    caps = build_caps_directory(
        tmp_path / "caps",
        {
            "pipelines": {"t1-volume-parcellation": {}},
            "subjects": {"sub-01": ["ses-M000"]},
        },
    )
    pipeline = T1VolumeParcellation(caps_directory=str(caps), group_label="test")

    assert pipeline.info == {
        "id": "aramislab/t1-volume-parcellation",
        "author": "Simona Bottani",
        "version": "0.1.0",
        "space_caps": "760K",
        "space_wd": "520K",
        "dependencies": [],
    }


def test_t1_volume_parcellation_dependencies(tmp_path):
    from clinica.pipelines.t1_volume_parcellation.t1_volume_parcellation_pipeline import (
        T1VolumeParcellation,
    )

    caps = build_caps_directory(
        tmp_path / "caps",
        {
            "pipelines": {"t1-volume-parcellation": {}},
            "subjects": {"sub-01": ["ses-M000"]},
        },
    )
    pipeline = T1VolumeParcellation(caps_directory=str(caps), group_label="test")

    assert pipeline.dependencies == []


@pytest.mark.parametrize("entities", ["", "_run-1", "_acq-MPRAGE_run-02"])
def test_t1_volume_parcellation_output_folder(tmp_path, entities):
    """Check that the measures are saved in the folder of the session."""
    from clinica.pipelines.t1_volume_parcellation.t1_volume_parcellation_pipeline import (
        T1VolumeParcellation,
    )

    caps = build_caps_directory(
        tmp_path / "caps",
        {
            "pipelines": {"t1-volume-parcellation": {}},
            "subjects": {"sub-01": ["ses-M000"]},
        },
    )
    pipeline = T1VolumeParcellation(caps_directory=str(caps), group_label="test")
    pipeline._build_core_nodes()
    filename = (
        f"sub-01_ses-M000{entities}_T1w_segm-graymatter_space-Ixi549Space_"
        "modulated-on_probability_space-AAL2_map-graymatter_statistics.tsv"
    )

    ((pattern, replacement),) = pipeline.get_node(
        "datasink"
    ).inputs.regexp_substitutions
    output = re.sub(
        pattern, replacement, f"caps/atlas_statistics/_atlas_stats_node0/{filename}"
    )

    assert output == (
        "caps//subjects/sub-01/ses-M000/t1/spm/dartel/group-test/"
        f"atlas_statistics/{filename}"
    )
