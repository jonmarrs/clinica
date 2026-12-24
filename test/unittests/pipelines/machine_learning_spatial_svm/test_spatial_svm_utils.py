import nibabel as nib
import numpy as np
import pytest


@pytest.mark.parametrize("trailing_pixdim", [0.0, 1.0])
def test_heat_solver_equation(tmp_path, monkeypatch, trailing_pixdim: float):
    """Check the width and the total intensity of a smoothed point.

    The template is uniform, so the regularization is a plain Gaussian smoothing.
    SPM sets the last elements of `pixdim` to 0 and nibabel sets them to 1.
    """
    from clinica.pipelines.machine_learning_spatial_svm.spatial_svm_utils import (
        heat_solver_equation,
        obtain_g_fisher_tensor,
        obtain_time_step_estimation,
    )

    monkeypatch.chdir(tmp_path)
    voxel_size, fwhm, size = 1.5, 6.0, 25
    affine = np.diag([voxel_size] * 3 + [1.0])
    template = np.full((size, size, size, 3), 1 / 3, dtype="float32")
    template[0, 0, 0] = [0.9, 0.05, 0.05]  # Must have different values to be rescaled
    nib.save(nib.Nifti1Image(template, affine), "template.nii")
    with open("template.nii", "r+b") as f:
        f.seek(76 + 4 * 4)  # Position of pixdim[4] in the NIfTI header
        f.write(np.full(4, trailing_pixdim, dtype="<f4").tobytes())
    point = np.zeros((size, size, size), dtype="float32")
    point[size // 2, size // 2, size // 2] = 1.0
    nib.save(nib.Nifti1Image(point, affine), "point.nii")

    tensor, _ = obtain_g_fisher_tensor("template.nii", fwhm)
    time_step, _ = obtain_time_step_estimation("template.nii", fwhm, tensor)
    smoothed = nib.load(
        heat_solver_equation("point.nii", tensor, fwhm, time_step, "template.nii")
    ).get_fdata()

    assert smoothed.sum() == pytest.approx(1.0, rel=0.01)
    distance = (np.arange(size) - size // 2) * voxel_size
    variance = (smoothed.sum(axis=(1, 2)) * distance**2).sum() / smoothed.sum()
    assert np.sqrt(8 * np.log(2) * variance) == pytest.approx(fwhm, rel=0.02)
