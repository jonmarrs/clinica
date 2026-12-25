from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from click.testing import CliRunner


@pytest.fixture
def bids(tmp_path, monkeypatch) -> Path:
    """BIDS folder in which the second session of the second participant has no T1w image."""
    bids = tmp_path / "bids"
    for participant in ("sub-01", "sub-02"):
        for session in ("ses-M000", "ses-M012"):
            image = f"{participant}_{session}_T1w.nii.gz"
            folder = bids / participant / session
            (folder / "pet").mkdir(parents=True)
            if (participant, session) != ("sub-02", "ses-M012"):
                (folder / "anat").mkdir()
                (folder / "anat" / image).touch()
    (bids / "dataset_description.json").write_text(
        '{"Name": "Test", "BIDSVersion": "1.7.0", "DatasetType": "raw"}'
    )
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    return bids


def _write_tsv(filename: Path, sessions: list) -> Path:
    pd.DataFrame(sessions, columns=["participant_id", "session_id"]).to_csv(
        filename, sep="\t", index=False
    )
    return filename


@pytest.mark.parametrize(
    "sessions,expected",
    [
        (
            None,
            [("sub-01", "ses-M000"), ("sub-01", "ses-M012"), ("sub-02", "ses-M000")],
        ),
        (
            [("sub-02", "ses-M012"), ("sub-01", "ses-M012")],
            [("sub-01", "ses-M012")],
        ),
        (
            [("sub-02", "ses-M000"), ("sub-01", "ses-M000")],
            [("sub-02", "ses-M000"), ("sub-01", "ses-M000")],
        ),
    ],
)
def test_save_sessions_with_t1w_image(tmp_path, bids, sessions, expected):
    from clinica.pipelines.t1_volume.t1_volume_utils import save_sessions_with_t1w_image

    tsv = _write_tsv(tmp_path / "list.tsv", sessions) if sessions else None

    result = pd.read_csv(save_sessions_with_t1w_image(bids, tsv), sep="\t")

    assert list(result.itertuples(index=False, name=None)) == expected


@pytest.mark.parametrize(
    "command,second_part",
    [
        ("t1_volume", "t1_volume_create_dartel"),
        ("t1_volume_existing_template", "t1_volume_register_dartel"),
    ],
)
def test_all_parts_receive_the_sessions_with_t1w_image(
    tmp_path, bids, command, second_part
):
    from importlib import import_module

    parts = (
        "t1_volume_tissue_segmentation",
        second_part,
        "t1_volume_dartel2mni",
        "t1_volume_parcellation",
    )
    received = []
    patches = [
        mock.patch(
            f"clinica.pipelines.{part}.{part}_cli.cli",
            new=lambda **kwargs: received.append(
                len(pd.read_csv(kwargs["subjects_sessions_tsv"], sep="\t"))
            ),
        )
        for part in parts
    ]
    cli = import_module(f"clinica.pipelines.{command}.{command}_cli").cli
    for patch in patches:
        patch.start()
    try:
        result = CliRunner().invoke(
            cli, [str(bids), str(tmp_path / "caps"), "Group"], catch_exceptions=False
        )
    finally:
        mock.patch.stopall()

    assert result.exit_code == 0
    assert received == [3, 3, 3, 3]
