import pandas as pd
import pytest


def _create_t1_dataset(tmp_path, folders):
    for folder in folders:
        (tmp_path / "images" / folder).mkdir(parents=True)
    csv = tmp_path / "csv"
    csv.mkdir()
    df = pd.DataFrame({"RID": [3, 342, 557], "VISCODE": "bl", "EXAMDATE": "01/01/2010"})
    for name in ("mrimeta", "mri3meta"):
        df.to_csv(csv / f"aibl_{name}_01-Jun-2018.csv", index=False)
    return tmp_path / "images", csv


@pytest.mark.parametrize(
    "subject,expected", [("3", "ses-M000"), ("342", "ses-M054"), ("557", "ses-M054")]
)
def test_find_path_to_t1_undated_scan(tmp_path, subject, expected):
    from clinica.converters._utils import viscode_to_session
    from clinica.converters.aibl_to_bids.utils.bids import _find_path_to_t1

    scan = f"{subject}/MPRAGE_SAG_ISO_p2/2010-01-01_10_00_00.0/I2"
    images, csv = _create_t1_dataset(tmp_path, [scan])

    df = _find_path_to_t1(images, csv)

    assert df["Path_to_T1"].tolist() == [str(images / scan)]
    assert [viscode_to_session(session) for session in df["Session_ID"]] == [expected]


def test_find_path_to_t1_prefers_dated_scan(tmp_path):
    """There should be only one scan per session, and the dated one is more precise."""
    from clinica.converters.aibl_to_bids.utils.bids import _find_path_to_t1

    dated = "3/MPRAGE_ADNI_confirmed/2010-01-01_10_00_00.0/I1"
    undated = "3/MPRAGE_SAG_ISO_p2/2010-01-01_10_00_00.0/I2"
    images, csv = _create_t1_dataset(tmp_path, [dated, undated])

    with pytest.warns(UserWarning, match="Already a scan"):
        df = _find_path_to_t1(images, csv)

    assert df["Path_to_T1"].tolist() == [str(images / dated)]
