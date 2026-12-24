import json

import pandas as pd
import pytest

from clinica.utils.group import GroupID, GroupLabel
from clinica.utils.pet import SUVRReferenceRegion, Tracer


@pytest.fixture
def tsv_file(tmp_path):
    tsv_file = tmp_path / "subjects.tsv"
    pd.DataFrame(
        {
            "participant_id": ["sub-01", "sub-02"],
            "session_id": ["ses-M000", "ses-M000"],
            "group": ["AD", "CN"],
            "age": [71.1, 81.3],
        }
    ).to_csv(tsv_file, sep="\t", index=False)
    return tsv_file


def _run_in_nipype(function, **inputs):
    """Run the function from its source code only, like in the pipeline."""
    from nipype.interfaces.utility import Function

    interface = Function(
        input_names=list(inputs), output_names=["output"], function=function
    )
    return interface.run(**inputs).outputs.output


@pytest.mark.parametrize(
    "acq_label,suvr_reference_region",
    [("18FFDG", "pons"), (Tracer.FDG, SUVRReferenceRegion.PONS)],
)
def test_get_pet_surface_custom_file(acq_label, suvr_reference_region):
    from clinica.pipelines.statistics_surface._utils import get_pet_surface_custom_file

    assert get_pet_surface_custom_file(acq_label, suvr_reference_region) == (
        "%(subject)s/%(session)s/pet/surface/%(subject)s_%(session)s_trc-18FFDG_pet"
        "_space-fsaverage_suvr-pons_pvc-iy_hemi-%(hemi)s_fwhm-%(fwhm)s_projection.mgh"
    )


@pytest.mark.parametrize("acq_label", ["18FFDG", Tracer.FDG])
def test_pet_measure_label(tmp_path, tsv_file, acq_label):
    from clinica.pipelines.statistics_surface.pipeline import StatisticsSurface
    from clinica.utils.testing_utils import build_caps_directory

    caps = build_caps_directory(
        tmp_path / "caps",
        {"pipelines": {}, "subjects": {"sub-01": ["ses-M000"]}},
    )
    pipeline = StatisticsSurface(
        caps_directory=str(caps),
        group_label="test",
        tsv_file=str(tsv_file),
        parameters={
            "orig_input_data": "pet-surface",
            "glm_type": "group_comparison",
            "contrast": "group",
            "acq_label": acq_label,
            "suvr_reference_region": SUVRReferenceRegion.PONS,
        },
        ignore_dependencies=["freesurfer"],
    )
    pipeline._check_pipeline_parameters()

    assert f"measure-{pipeline.parameters['measure_label']}" == "measure-18FFDG"


def test_init_input_node(tmp_path, tsv_file):
    from clinica.pipelines.statistics_surface._utils import init_input_node

    output_dir = _run_in_nipype(
        init_input_node,
        parameters={
            "glm_type": "group_comparison",
            "contrast": "group",
            "covariates": ("age",),
            "full_width_at_half_maximum": 20,
            "cluster_threshold": 0.001,
            "custom_file": "foo",
            "measure_label": "ct",
            "acq_label": None,
            "suvr_reference_region": None,
        },
        group_id=GroupID("group-ADvsCN"),
        base_dir=tmp_path / "wd",
        subjects_visits_tsv=tsv_file,
    )

    assert output_dir == tmp_path / "wd" / "group-ADvsCN"
    assert (
        output_dir / "group-ADvsCN_covariates.tsv"
    ).read_text() == tsv_file.read_text()
    glm = json.loads((output_dir / "group-ADvsCN_glm.json").read_text())
    assert glm["GroupLabel"] == "ADvsCN"
    assert glm["DesignMatrix"] == "1 + group + age"


def test_run_clinica_surfstat(tmp_path, tsv_file, mocker):
    from clinica.pipelines.statistics_surface._utils import run_clinica_surfstat

    mocked = mocker.patch(
        "clinica.pipelines.statistics_surface.surfstat.clinica_surfstat"
    )
    mocker.patch(
        "clinica.utils.check_dependency.get_freesurfer_home", return_value=tmp_path
    )

    output_dir = _run_in_nipype(
        run_clinica_surfstat,
        caps_dir=tmp_path / "caps",
        output_dir=tmp_path / "wd",
        subjects_visits_tsv=tsv_file,
        pipeline_parameters={
            "glm_type": "group_comparison",
            "contrast": "group",
            "covariates": ("age",),
            "full_width_at_half_maximum": 20,
            "cluster_threshold": 0.001,
            "custom_file": "foo",
            "measure_label": "ct",
        },
        group_label=GroupLabel("ADvsCN"),
    )

    assert output_dir == tmp_path / "wd"
    mocked.assert_called_once_with(
        tmp_path / "caps" / "subjects",
        tmp_path / "wd",
        tsv_file,
        "1 + group + age",
        "group",
        "group_comparison",
        "ADvsCN",
        tmp_path,
        "ct",
        surface_file="foo",
        fwhm=20,
        cluster_threshold=0.001,
    )


@pytest.mark.parametrize(
    "glm_type,expected",
    [
        ("group_comparison", "surfstat_group_comparison"),
        ("correlation", "surfstat_correlation_analysis"),
    ],
)
def test_save_to_caps(tmp_path, glm_type, expected):
    from clinica.pipelines.statistics_surface._utils import save_to_caps

    (tmp_path / "wd").mkdir()
    (tmp_path / "wd" / "group-ADvsCN_glm.json").touch()

    _run_in_nipype(
        save_to_caps,
        source_dir=tmp_path / "wd",
        caps_dir=tmp_path / "caps",
        overwrite_caps=False,
        group_id=GroupID("group-ADvsCN"),
        glm_type=glm_type,
    )

    statistics = tmp_path / "caps" / "groups" / "group-ADvsCN" / "statistics"
    assert [f.name for f in statistics.iterdir()] == [expected]
    assert (statistics / expected / "group-ADvsCN_glm.json").exists()
