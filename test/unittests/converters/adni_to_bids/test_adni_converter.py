import pandas as pd
import pytest


@pytest.mark.parametrize(
    "subjects,expected",
    [
        (None, ["sub-ADNI002S0001", "sub-ADNI003S0002", "sub-ADNI010S0003"]),
        ("010_S_0003\n002_S_0001\n", ["sub-ADNI002S0001", "sub-ADNI010S0003"]),
        ("003_S_0002\n999_S_9999", ["sub-ADNI003S0002"]),
    ],
)
def test_get_bids_subjects_info(tmp_path, subjects, expected):
    from clinica.converters.adni_to_bids._converter import _get_bids_subjects_info

    pd.DataFrame(
        {"PTID": ["010_S_0003", "002_S_0001", "002_S_0001", "003_S_0002"]}
    ).to_csv(tmp_path / "ADNIMERGE.csv", index=False)
    subjects_file = None
    if subjects:
        subjects_file = tmp_path / "subjects.txt"
        subjects_file.write_text(subjects)

    bids_ids, bids_paths = _get_bids_subjects_info(
        clinical_data_dir=tmp_path, out_path=tmp_path / "bids", subjects=subjects_file
    )

    assert bids_ids == expected
    assert bids_paths == [tmp_path / "bids" / bids_id for bids_id in expected]
