"""Regression tests for the pydra crop tasks.

Both tasks used to call ``crop_nifti(Path(input), Path(output_dir))``, but
``crop_nifti``'s second positional argument is the bounding box, so the
output directory was subscripted as a bounding-box tuple and the tasks
always raised ``TypeError: 'PosixPath' object is not subscriptable``.
Like the nipype pipelines, they must crop against the T1 MNI template
with the output directory passed by keyword.
"""
from pathlib import Path


def _record_crop_calls(monkeypatch):
    calls = []

    def fake_crop(input_image, output_dir=None):
        calls.append((input_image, output_dir))
        return Path(output_dir) / "cropped.nii.gz"

    import clinica.utils.image as image_utils

    monkeypatch.setattr(image_utils, "crop_nifti_using_t1_mni_template", fake_crop)
    return calls


def test_pet_linear_crop_nifti_task_passes_output_dir_by_keyword(
    tmp_path, monkeypatch
):
    from clinica.pydra.pet_linear.tasks import crop_nifti_task

    calls = _record_crop_calls(monkeypatch)
    result = crop_nifti_task.__wrapped__(tmp_path / "pet.nii.gz", tmp_path)

    assert calls == [(tmp_path / "pet.nii.gz", tmp_path)]
    assert result == tmp_path / "cropped.nii.gz"


def test_t1_linear_crop_image_task_passes_output_dir_by_keyword(
    tmp_path, monkeypatch
):
    from clinica.pydra.t1_linear.t1_linear import crop_image_task

    calls = _record_crop_calls(monkeypatch)
    result = crop_image_task.__wrapped__(tmp_path / "t1w.nii.gz", tmp_path)

    assert calls == [(tmp_path / "t1w.nii.gz", tmp_path)]
    assert result == tmp_path / "cropped.nii.gz"
