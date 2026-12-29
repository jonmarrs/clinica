import nibabel as nib
import numpy as np
import pytest


@pytest.mark.parametrize(
    "second_block,expected_size",
    [
        ((slice(4, 6), slice(2, 4), slice(2, 4)), 16),  # Blocks share a face
        ((slice(4, 6), slice(4, 6), slice(2, 4)), 16),  # Blocks share an edge
        ((slice(4, 6), slice(4, 6), slice(4, 6)), 0),  # Blocks share a corner only
    ],
)
def test_cluster_correction_neighbors(tmp_path, second_block, expected_size):
    """Two blocks of 8 voxels are a cluster of 16 voxels for SPM if they share a face or an edge."""
    from clinica.pipelines.statistics_volume_correction.statistics_volume_correction_utils import (
        cluster_correction,
    )

    data = np.zeros((8, 8, 8), dtype="float32")
    data[2:4, 2:4, 2:4] = 5
    data[second_block] = 5
    nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / "t_map.nii")

    output = cluster_correction(
        str(tmp_path / "t_map.nii"), 3.0, 10, str(tmp_path / "corrected.nii")
    )

    assert np.count_nonzero(nib.load(output).get_fdata()) == expected_size


def test_generate_output_replaces_figures_of_previous_run(tmp_path):
    from clinica.pipelines.statistics_volume_correction.statistics_volume_correction_utils import (
        generate_output,
    )

    figures = [tmp_path / f"figure_{i}.png" for i in range(4)]
    for content in ("first run", "second run"):
        for figure in figures:
            figure.write_text(content)
        generate_output(
            str(tmp_path / "group-UT_TStatistics.nii"),
            [str(figure) for figure in figures],
            "FWEc",
        )

    outputs = list((tmp_path / "group-UT_FWEc").iterdir())
    assert len(outputs) == 4
    assert {output.read_text() for output in outputs} == {"second run"}
