from clinica.utils.testing_utils import build_caps_directory


def test_dwi_dti_info_loading(tmp_path):
    from clinica.pipelines.dwi.dti.pipeline import DwiDti

    caps = build_caps_directory(
        tmp_path / "caps",
        {"pipelines": {"dwi-dti": {}}, "subjects": {"sub-01": ["ses-M000"]}},
    )
    pipeline = DwiDti(caps_directory=str(caps))

    assert pipeline.info == {
        "id": "aramislab/dwi-dti",
        "author": ["Alexandre Routier", "Thomas Jacquemont"],
        "version": "0.1.1",
        "space_caps": "400M",
        "space_wd": "700M",
        "dependencies": [
            {"type": "software", "name": "fsl", "version": ">=5.0.9"},
            {"type": "software", "name": "ants", "version": ""},
            {"type": "software", "name": "mrtrix", "version": ""},
        ],
    }


def test_dwi_dti_dependencies(tmp_path, mocker):
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    from clinica.pipelines.dwi.dti.pipeline import DwiDti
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
        {"pipelines": {"dwi-dti": {}}, "subjects": {"sub-01": ["ses-M000"]}},
    )
    pipeline = DwiDti(caps_directory=str(caps))

    assert pipeline.dependencies == [
        SoftwareDependency(
            ThirdPartySoftware.FSL, SpecifierSet(">=5.0.9"), Version("6.0.5.2")
        ),
        SoftwareDependency(
            ThirdPartySoftware.ANTS, SpecifierSet(">=0.0.0"), Version("2.3.2")
        ),
        SoftwareDependency(
            ThirdPartySoftware.MRTRIX, SpecifierSet(">=0.0.0"), Version("3.0.3")
        ),
    ]


def test_dwi_dti_gradients_in_fsl_format(tmp_path, monkeypatch):
    """The b-vectors are relative to the image axes, only MRtrix can convert them."""
    from clinica.pipelines.dwi.dti.pipeline import DwiDti

    fsl_atlas = tmp_path / "fsl" / "data" / "atlases" / "JHU" / "JHU-ICBM-FA-1mm.nii.gz"
    fsl_atlas.parent.mkdir(parents=True)
    fsl_atlas.touch()
    monkeypatch.setenv("FSLDIR", str(tmp_path / "fsl"))
    caps = build_caps_directory(
        tmp_path / "caps",
        {"pipelines": {"dwi-dti": {}}, "subjects": {"sub-01": ["ses-M000"]}},
    )
    folder = caps / "subjects" / "sub-01" / "ses-M000" / "dwi" / "preprocessing"
    folder.mkdir(parents=True, exist_ok=True)
    files = {
        suffix: folder / f"sub-01_ses-M000_space-b0_{suffix}"
        for suffix in (
            "desc-preproc_dwi.nii.gz",
            "desc-preproc_dwi.bvec",
            "desc-preproc_dwi.bval",
            "brainmask.nii.gz",
        )
    }
    for file in files.values():
        file.touch()

    pipeline = DwiDti(
        caps_directory=str(caps),
        base_dir=str(tmp_path / "wd"),
        parameters={"random_seed": None},
    )
    pipeline.determine_subject_and_session_to_process()
    pipeline._build_input_node()
    pipeline._build_core_nodes()

    gradients = (
        str(files["desc-preproc_dwi.bvec"]),
        str(files["desc-preproc_dwi.bval"]),
    )
    assert dict(pipeline.get_node("LoadingCLIArguments").iterables)["grad_fsl"] == [
        gradients
    ]
    dti_node = pipeline.get_node("1-Compute_DTI")
    connections = pipeline._graph.get_edge_data(pipeline.input_node, dti_node)
    assert ("grad_fsl", "grad_fsl") in connections["connect"]
    dti_node.inputs.in_file = str(files["desc-preproc_dwi.nii.gz"])
    dti_node.inputs.grad_fsl = gradients
    assert f"-fslgrad {gradients[0]} {gradients[1]}" in dti_node.interface.cmdline
