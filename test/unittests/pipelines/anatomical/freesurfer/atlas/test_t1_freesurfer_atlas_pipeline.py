import pytest

from clinica.utils.testing_utils import build_caps_directory


def test_t1_freesurfer_atlas_info_loading(tmp_path):
    from clinica.pipelines.anatomical.freesurfer.atlas.pipeline import T1FreeSurferAtlas

    caps = build_caps_directory(
        tmp_path / "caps",
        {"pipelines": {"compute-atlas": {}}, "subjects": {"sub-01": ["ses-M000"]}},
    )
    pipeline = T1FreeSurferAtlas(caps_directory=str(caps))

    assert pipeline.info == {
        "id": "aramislab/compute-atlas",
        "author": ["Matthieu Joulot"],
        "version": "0.1",
        "space_caps": "1G",
        "space_wd": "1G",
        "dependencies": [
            {"type": "software", "name": "freesurfer", "version": ">=6.0.0"}
        ],
    }


def test_t1_freesurfer_atlas_dependencies(tmp_path, mocker):
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    from clinica.pipelines.anatomical.freesurfer.atlas.pipeline import T1FreeSurferAtlas
    from clinica.utils.check_dependency import SoftwareDependency, ThirdPartySoftware

    mocker.patch(
        "clinica.utils.check_dependency._get_freesurfer_version",
        return_value=Version("7.2.1"),
    )
    caps = build_caps_directory(
        tmp_path / "caps",
        {"pipelines": {"compute-atlas": {}}, "subjects": {"sub-01": ["ses-M000"]}},
    )
    pipeline = T1FreeSurferAtlas(caps_directory=str(caps))

    assert pipeline.dependencies == [
        SoftwareDependency(
            ThirdPartySoftware.FREESURFER, SpecifierSet(">=6.0.0"), Version("7.2.1")
        )
    ]


def _build_freesurfer_outputs(caps, with_atlas=()):
    """Create the outputs of one cross-sectional and of one longitudinal image."""
    session = caps / "subjects" / "sub-01" / "ses-M000"
    (session.parent / "long-M000M018").mkdir(parents=True, exist_ok=True)
    folders = {
        "sub-01_ses-M000": session
        / "t1"
        / "freesurfer_cross_sectional"
        / "sub-01_ses-M000",
        "sub-01_ses-M000_long-M000M018": session
        / "t1"
        / "long-M000M018"
        / "freesurfer_longitudinal"
        / "sub-01_ses-M000.long.sub-01_long-M000M018",
    }
    for image_id, folder in folders.items():
        for name in ("mri", "stats", "surf", "label"):
            (folder / name).mkdir(parents=True)
        for name in ("aparc+aseg.mgz", "aparc.a2009s+aseg.mgz"):
            (folder / "mri" / name).touch()
        for hemisphere in ("lh", "rh"):
            (folder / "surf" / f"{hemisphere}.sphere.reg").touch()
            if image_id in with_atlas:
                (folder / "stats" / f"{hemisphere}.foo.stats").touch()
    return folders


@pytest.fixture
def atlas_path(tmp_path):
    atlas_path = tmp_path / "atlas"
    atlas_path.mkdir()
    for hemisphere in ("lh", "rh"):
        (atlas_path / f"{hemisphere}.foo_6p0.gcs").touch()
    return atlas_path


@pytest.mark.parametrize(
    "with_atlas,expected",
    [
        (
            [],
            {("foo", "sub-01_ses-M000"), ("foo", "sub-01_ses-M000_long-M000M018")},
        ),
        (
            ["sub-01_ses-M000"],
            {("foo", "sub-01_ses-M000_long-M000M018")},
        ),
        (
            ["sub-01_ses-M000_long-M000M018"],
            {("foo", "sub-01_ses-M000")},
        ),
        (["sub-01_ses-M000", "sub-01_ses-M000_long-M000M018"], set()),
    ],
)
def test_get_to_process_with_atlases(tmp_path, atlas_path, with_atlas, expected):
    from clinica.pipelines.anatomical.freesurfer.atlas.pipeline import T1FreeSurferAtlas

    caps = build_caps_directory(
        tmp_path / "caps",
        {"pipelines": {}, "subjects": {"sub-01": ["ses-M000"]}},
    )
    _build_freesurfer_outputs(caps, with_atlas)

    assert (
        set(
            T1FreeSurferAtlas.get_to_process_with_atlases(
                caps, ["sub-01"], ["ses-M000"], atlas_path
            )
        )
        == expected
    )


@pytest.mark.parametrize(
    "image_id", ["sub-01_ses-M000", "sub-01_ses-M000_long-M000M018"]
)
def test_compute_atlas(tmp_path, atlas_path, mocker, image_id):
    from pathlib import Path

    from clinica.pipelines.anatomical.freesurfer.atlas.utils import compute_atlas

    folder = _build_freesurfer_outputs(tmp_path / "caps")[image_id]
    mocked = mocker.patch("subprocess.run")

    assert compute_atlas(tmp_path / "caps", ("foo", image_id), atlas_path) == (
        folder.parent,
        image_id,
        "foo",
    )
    commands = [call.args[0] for call in mocked.call_args_list]
    assert [command[0] for command in commands] == [
        "mris_ca_label",
        "mris_anatomical_stats",
    ] * 2
    for command in commands[::2]:
        # The subject is found in the folder given to FreeSurfer
        subject_folder = Path(command[2]) / command[3]
        assert subject_folder.name == folder.name
        assert subject_folder.resolve() == folder.resolve()


def test_t1_freesurfer_atlas_build(tmp_path, atlas_path):
    from clinica.pipelines.anatomical.freesurfer.atlas.pipeline import T1FreeSurferAtlas

    caps = build_caps_directory(
        tmp_path / "caps",
        {"pipelines": {}, "subjects": {"sub-01": ["ses-M000"]}},
    )
    _build_freesurfer_outputs(caps)
    pipeline = T1FreeSurferAtlas(caps_directory=str(caps), atlas_path=str(atlas_path))
    pipeline._build_input_node()
    pipeline._build_core_nodes()
    pipeline._build_output_node()

    assert "1-ComputeOtherAtlases" in pipeline.list_node_names()
