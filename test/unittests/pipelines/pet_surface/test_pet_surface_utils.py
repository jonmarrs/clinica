import os
from pathlib import Path
from unittest import mock

import pytest


def _padding_to_3(number: int) -> str:
    number_string = str(number)
    return "0" * (3 - len(number_string)) + number_string


def _running_mris_expand_with_subprocess_mock(cmd: str):
    cmd_parts = cmd.split(" ")
    # cmd line contains : number of files to write -1 (-4), base file name (-1)
    for n in range(0, int(cmd_parts[-4]) + 1):
        (Path(os.getcwd()) / (cmd_parts[-1] + _padding_to_3(n))).touch()


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_setting_mris_expand_cmd(tmp_path, platform):
    import sys

    from clinica.pipelines.pet_surface.pet_surface_utils import _setting_mris_expand_cmd

    in_surface = str(tmp_path / "lh.white")
    with mock.patch.object(sys, "platform", platform):
        result = _setting_mris_expand_cmd(in_surface)
        assert f"mris_expand -thickness -N 13 {in_surface} 0.65 lh.white_exp-" in result
        if platform == "darwin":
            assert "export" in result


def test_mris_expand(tmp_path):
    from clinica.pipelines.pet_surface.pet_surface_utils import mris_expand

    name = "lh.white"
    in_surface = tmp_path / name
    in_surface.touch()

    with mock.patch(
        "clinica.pipelines.pet_surface.pet_surface_utils._running_mris_expand_with_subprocess",
        wraps=_running_mris_expand_with_subprocess_mock,
    ) as mocked:
        mris_expand(str(in_surface))
        mocked.assert_called_once()

    outputs = list(Path(os.getcwd()).glob(rf"*{name}*"))
    assert len(outputs) == 7
    assert {_padding_to_3(x) for x in range(7, 14)} == set(
        map(lambda x: x.name.split("-")[-1], outputs)
    )


def test_merge_nifti_volumes(tmp_path):
    import nibabel as nib
    import numpy as np

    from clinica.pipelines.pet_surface.pet_surface_utils import merge_nifti_volumes

    image1 = nib.Nifti1Image(np.random.rand(3, 3, 3, 1), affine=np.eye(4))
    image2 = nib.Nifti1Image(np.random.rand(3, 3, 3, 1), affine=np.eye(4))
    nib.save(image1, tmp_path / "1.nii.gz")
    nib.save(image2, tmp_path / "2.nii.gz")

    merged_file_path = merge_nifti_volumes(
        [str(tmp_path / "1.nii.gz"), str(tmp_path / "2.nii.gz")]
    )
    merged_image = nib.load(merged_file_path)
    assert merged_image.shape == (3, 3, 3, 2)


FREESURFER_ID = "sub-01_ses-M000"


@pytest.fixture
def caps(tmp_path, monkeypatch) -> Path:
    """CAPS folder with a FreeSurfer segmentation and a file left by an interrupted run with another tracer."""
    caps = tmp_path / "caps"
    subject = _get_subjects_dir(caps) / FREESURFER_ID
    for folder in ("surf", "mri"):
        (subject / folder).mkdir(parents=True)
    for file in ("white", "pial", "sphere", "thickness", "white_exp-007"):
        (subject / "surf" / f"lh.{file}").write_text("caps")
    (subject / "surf" / "lh.averaged_projection_on_cortical_surface.mgh").write_text(
        "other tracer"
    )
    (tmp_path / "home" / "fsaverage").mkdir(parents=True)
    (tmp_path / "wd").mkdir()
    monkeypatch.setenv("SUBJECTS_DIR", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path / "wd")
    return caps


def _get_subjects_dir(caps: Path) -> Path:
    return caps.joinpath(
        "subjects", "sub-01", "ses-M000", "t1", "freesurfer_cross_sectional"
    )


def _get_content(folder: Path) -> dict:
    return {
        str(p.relative_to(folder)): p.read_text() if p.is_file() else None
        for p in folder.rglob("*")
    }


def _install_program(tmp_path: Path, monkeypatch, name: str, script: str):
    """Replace a FreeSurfer program by a script, which also lists the files of the CAPS while it is running."""
    program = tmp_path / "bin" / name
    program.parent.mkdir(exist_ok=True)
    program.write_text(
        f"#!/bin/sh\nset -e\nfind {tmp_path / 'caps'} > {tmp_path / 'during.txt'}\n{script}\n"
    )
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(program.parent), prepend=os.pathsep)


def _assert_caps_was_not_modified(tmp_path: Path, before: dict):
    caps = tmp_path / "caps"
    during = (tmp_path / "during.txt").read_text().splitlines()
    assert {str(Path(p).relative_to(caps)) for p in during} - {"."} == set(before)
    assert _get_content(caps) == before
    assert os.environ["SUBJECTS_DIR"] == str(tmp_path / "home")


@pytest.mark.parametrize("output_folder", ["$(dirname $4)", "."])
def test_mris_expand_does_not_modify_caps(tmp_path, monkeypatch, caps, output_folder):
    """Depending on its version, mris_expand writes next to the input surface or in the current folder."""
    from clinica.pipelines.pet_surface.pet_surface_utils import mris_expand

    before = _get_content(caps)
    _install_program(
        tmp_path,
        monkeypatch,
        "mris_expand",
        f"cat $4 $(dirname $4)/lh.pial\nfor i in $(seq 0 13); do echo new > {output_folder}/$6$(printf %03d $i); done",
    )

    surfaces = mris_expand(
        str(_get_subjects_dir(caps) / FREESURFER_ID / "surf" / "lh.white")
    )

    assert [Path(s).name for s in surfaces] == [
        f"lh.white_exp-{i:03d}" for i in range(7, 14)
    ]
    assert all(
        Path(s).parent == tmp_path / "wd" and Path(s).read_text() == "new\n"
        for s in surfaces
    )
    _assert_caps_was_not_modified(tmp_path, before)


def test_gtmseg_does_not_modify_caps(tmp_path, monkeypatch, caps):
    from clinica.pipelines.pet_surface.pet_surface_utils import perform_gtmseg

    before = _get_content(caps)
    mri = f"$SUBJECTS_DIR/{FREESURFER_ID}/mri"
    _install_program(tmp_path, monkeypatch, "gtmseg", f"echo seg > {mri}/gtmseg.mgz")

    segmentation = perform_gtmseg(str(caps), "sub-01", "ses-M000", False)

    assert segmentation == str(tmp_path / "wd" / "gtmseg.mgz")
    assert Path(segmentation).read_text() == "seg\n"
    _assert_caps_was_not_modified(tmp_path, before)


@pytest.mark.parametrize(
    "function,program,script",
    [
        ("surf2surf", "mri_surf2surf", "cat $surf/lh.white_exp-007 > ${11}"),
        (
            "vol2surf",
            "mri_vol2surf",
            "cat $surf/../mri/gtmseg.mgz\ncat $surf/lh.white_exp-007 > $4",
        ),
    ],
)
def test_surface_functions_do_not_modify_caps(
    tmp_path, monkeypatch, caps, function, program, script
):
    from clinica.pipelines.pet_surface import pet_surface_utils

    before = _get_content(caps)
    _install_program(
        tmp_path,
        monkeypatch,
        program,
        f"surf=$SUBJECTS_DIR/{FREESURFER_ID}/surf\n{script}",
    )
    for name in ("lh.white_exp-007", "gtmseg.mgz"):
        (tmp_path / "wd" / name).write_text("this run")
    surface, segmentation = "lh.white_exp-007", "gtmseg.mgz"
    first_arguments = (
        (surface, "register.dat", segmentation, "sub-01", "ses-M000", str(caps))
        if function == "surf2surf"
        else ("pet.nii", surface, "sub-01", "ses-M000", str(caps), segmentation)
    )

    output = getattr(pet_surface_utils, function)(*first_arguments, False)

    assert Path(output).read_text() == "this run"
    _assert_caps_was_not_modified(tmp_path, before)


def test_fsaverage_projection_uses_projection_of_this_run(tmp_path, monkeypatch, caps):
    from clinica.pipelines.pet_surface.pet_surface_utils import fsaverage_projection

    before = _get_content(caps)
    name = "averaged_projection_on_cortical_surface.mgh"
    _install_program(
        tmp_path,
        monkeypatch,
        "mris_preproc",
        f"ls $SUBJECTS_DIR/fsaverage/\ncat $SUBJECTS_DIR/{FREESURFER_ID}/surf/lh.{name} > fsaverage_fwhm-5_lh.{name}",
    )
    (tmp_path / "wd" / f"lh.{name}").write_text("this run")

    output = fsaverage_projection(
        str(tmp_path / "wd" / f"lh.{name}"), "sub-01", str(caps), "ses-M000", 5, False
    )

    assert Path(output).read_text() == "this run"
    _assert_caps_was_not_modified(tmp_path, before)


def test_fsaverage_projection_error(tmp_path, monkeypatch, caps):
    from clinica.pipelines.pet_surface.pet_surface_utils import fsaverage_projection

    before = _get_content(caps)
    _install_program(tmp_path, monkeypatch, "mris_preproc", "exit 1")
    projection = tmp_path / "wd" / "lh.averaged_projection_on_cortical_surface.mgh"
    projection.write_text("this run")

    with pytest.raises(ValueError, match="mris_preproc failed"):
        fsaverage_projection(str(projection), "sub-01", str(caps), "ses-M000", 5, False)

    _assert_caps_was_not_modified(tmp_path, before)
