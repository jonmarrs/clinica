from clinica.utils.testing_utils import build_caps_directory


def test_dwi_preprocessing_using_fmap_info_loading(tmp_path):
    from clinica.pipelines.dwi.preprocessing.fmap.pipeline import (
        DwiPreprocessingUsingPhaseDiffFMap,
    )

    caps = build_caps_directory(
        tmp_path / "caps",
        {
            "pipelines": {"dwi-preprocessing-using-phasediff-fmap": {}},
            "subjects": {"sub-01": ["ses-M000"]},
        },
    )
    pipeline = DwiPreprocessingUsingPhaseDiffFMap(caps_directory=str(caps))

    assert pipeline.info == {
        "id": "aramislab/dwi-preprocessing-using-phasediff-fmap",
        "author": ["Alexandre Routier"],
        "credits": ["Nipype"],
        "version": "0.2.0",
        "space_caps": "250M",
        "space_wd": "6G",
        "dependencies": [
            {"type": "software", "name": "fsl", "version": ">=6.0.1"},
            {"type": "software", "name": "ants", "version": ""},
            {"type": "software", "name": "mrtrix", "version": ""},
        ],
    }


def test_dwi_preprocessing_using_fmap_dependencies(tmp_path, mocker):
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    from clinica.pipelines.dwi.preprocessing.fmap.pipeline import (
        DwiPreprocessingUsingPhaseDiffFMap,
    )
    from clinica.utils.check_dependency import SoftwareDependency, ThirdPartySoftware

    mocker.patch(
        "clinica.utils.check_dependency._get_ants_version",
        return_value=Version("2.3.2"),
    )
    mocker.patch(
        "clinica.utils.check_dependency._get_fsl_version",
        return_value=Version("6.0.5.2"),
    )
    mocker.patch(
        "clinica.utils.check_dependency._get_mrtrix_version",
        return_value=Version("3.0.3"),
    )
    caps = build_caps_directory(
        tmp_path / "caps",
        {
            "pipelines": {"dwi-preprocessing-using-phasediff-fmap": {}},
            "subjects": {"sub-01": ["ses-M000"]},
        },
    )
    pipeline = DwiPreprocessingUsingPhaseDiffFMap(caps_directory=str(caps))

    assert pipeline.dependencies == [
        SoftwareDependency(
            ThirdPartySoftware.FSL, SpecifierSet(">=6.0.1"), Version("6.0.5.2")
        ),
        SoftwareDependency(
            ThirdPartySoftware.ANTS, SpecifierSet(">=0.0.0"), Version("2.3.2")
        ),
        SoftwareDependency(
            ThirdPartySoftware.MRTRIX, SpecifierSet(">=0.0.0"), Version("3.0.3")
        ),
    ]


def test_dwi_preprocessing_using_fmap_bias_correction_output(tmp_path):
    """Check that the bias corrected image is available for the next nodes."""
    from nipype.interfaces.base import isdefined

    from clinica.pipelines.dwi.preprocessing.fmap.pipeline import (
        DwiPreprocessingUsingPhaseDiffFMap,
    )

    caps = build_caps_directory(
        tmp_path / "caps",
        {
            "pipelines": {"dwi-preprocessing-using-phasediff-fmap": {}},
            "subjects": {"sub-01": ["ses-M000"]},
        },
    )
    pipeline = DwiPreprocessingUsingPhaseDiffFMap(
        caps_directory=str(caps),
        base_dir=str(tmp_path / "base_dir"),
        parameters={"low_bval": 5, "use_cuda": False, "initrand": False},
    )
    pipeline._build_core_nodes()

    outputs = pipeline.get_node("4-RemoveBias").interface._list_outputs()

    assert isdefined(outputs["out_file"])


def test_dwi_preprocessing_using_fmap_b0_threshold(tmp_path):
    """Check that the low_bval parameter is used to compute the average b0."""
    import nibabel as nib
    import numpy as np

    from clinica.pipelines.dwi.preprocessing.fmap.pipeline import (
        DwiPreprocessingUsingPhaseDiffFMap,
    )

    caps = build_caps_directory(
        tmp_path / "caps",
        {
            "pipelines": {"dwi-preprocessing-using-phasediff-fmap": {}},
            "subjects": {"sub-01": ["ses-M000"]},
        },
    )
    pipeline = DwiPreprocessingUsingPhaseDiffFMap(
        caps_directory=str(caps),
        base_dir=str(tmp_path / "base_dir"),
        parameters={"low_bval": 10, "use_cuda": False, "initrand": False},
    )
    pipeline._build_core_nodes()
    dwi = np.stack([np.full((2, 2, 2), value) for value in (1.0, 50.0, 3.0)], axis=-1)
    nib.Nifti1Image(dwi, np.eye(4)).to_filename(tmp_path / "dwi.nii.gz")
    (tmp_path / "dwi.bval").write_text("0 1000 10")

    for name in ("compute_reference_b0.reference_b0", "5a-ComputeB0Average"):
        interface = pipeline.get_node(name).interface
        interface.inputs.dwi_filename = str(tmp_path / "dwi.nii.gz")
        interface.inputs.b_value_filename = str(tmp_path / "dwi.bval")
        outputs = interface.run().outputs.get()
        (average,) = [nib.load(filename) for filename in outputs.values()]

        assert average.shape == (2, 2, 2, 1)
        assert np.all(average.get_fdata() == 2.0)
