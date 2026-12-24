import pytest


def test_compute_atlas_statistics(tmp_path, mocker):
    from clinica.pipelines.pet.volume.utils import compute_atlas_statistics

    atlases = ["foo", "bar", "foobar"]

    mocker.patch("clinica.utils.statistics.statistics_on_atlas")
    result = compute_atlas_statistics(tmp_path, atlases)
    assert len(result) == len(atlases)


def test_compute_atlas_statistics_filenames(tmp_path, mocker):
    from clinica.pipelines.pet.volume.utils import compute_atlas_statistics
    from clinica.utils.atlas import T1AndPetVolumeAtlasName

    mocker.patch("clinica.utils.statistics.statistics_on_atlas")
    result = compute_atlas_statistics(tmp_path / "foo.nii.gz", T1AndPetVolumeAtlasName)

    assert [path.name for path in result] == [
        "foo_space-AAL2_statistics.tsv",
        "foo_space-AICHA_statistics.tsv",
        "foo_space-Hammers_statistics.tsv",
        "foo_space-LPBA40_statistics.tsv",
        "foo_space-Neuromorphometrics_statistics.tsv",
    ]
