def test_atlas_statistics_filenames(tmp_path, mocker):
    from clinica.pipelines.t1_volume_parcellation.t1_volume_parcellation_utils import (
        atlas_statistics,
    )
    from clinica.utils.atlas import T1AndPetVolumeAtlasName

    mocker.patch("clinica.utils.statistics.statistics_on_atlas")
    image = (
        tmp_path
        / "subjects"
        / "sub-01"
        / "ses-M000"
        / "sub-01_ses-M000_T1w_segm-graymatter_probability.nii.gz"
    )
    result = atlas_statistics(str(image), T1AndPetVolumeAtlasName)

    prefix = "sub-01_ses-M000_T1w_segm-graymatter_probability"
    assert [path.name for path in result] == [
        f"{prefix}_space-AAL2_map-graymatter_statistics.tsv",
        f"{prefix}_space-AICHA_map-graymatter_statistics.tsv",
        f"{prefix}_space-Hammers_map-graymatter_statistics.tsv",
        f"{prefix}_space-LPBA40_map-graymatter_statistics.tsv",
        f"{prefix}_space-Neuromorphometrics_map-graymatter_statistics.tsv",
    ]
