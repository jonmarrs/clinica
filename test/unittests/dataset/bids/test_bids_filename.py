import pytest

from clinica.dataset.bids._filename import BIDSFileName


def test_bids_filename_round_trip():
    filename = "sub-01_ses-M00_acq-foo_t1w.nii.gz"
    assert BIDSFileName.from_name(filename).name == filename


@pytest.mark.parametrize(
    "filename",
    [
        "sub-01_sub-02_ses-M00_t1w.nii.gz",
        "sub-01_ses-M00_ses-M12_t1w.nii.gz",
        "sub-01_ses-M00_acq-foo_acq-bar_t1w.nii.gz",
    ],
)
def test_bids_filename_rejects_duplicate_entities(filename):
    with pytest.raises(ValueError, match="appears more than once"):
        BIDSFileName.from_name(filename)
