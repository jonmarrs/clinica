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


@pytest.mark.parametrize(
    "filename,missing",
    [
        ("ses-M00_acq-foo_t1w.nii.gz", "sub"),
        ("sub-01_acq-foo_t1w.nii.gz", "ses"),
        ("acq-foo_run-1_t1w.nii.gz", "sub, ses"),
    ],
)
def test_bids_filename_rejects_missing_subject_or_session(filename, missing):
    with pytest.raises(ValueError, match=f"missing the required entit.*: {missing}"):
        BIDSFileName.from_name(filename)


@pytest.mark.parametrize("entity_name", ["sub", "ses"])
def test_bids_filename_update_entity_rejects_subject_and_session(entity_name):
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    with pytest.raises(ValueError, match="cannot be updated or deleted"):
        filename.update_entity(entity_name, "02")
    # The name must be unchanged and still parseable.
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"
    assert BIDSFileName.from_name(filename.name).name == filename.name


@pytest.mark.parametrize("entity_name", ["sub", "ses"])
def test_bids_filename_delete_entity_rejects_subject_and_session(entity_name):
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    with pytest.raises(ValueError, match="cannot be updated or deleted"):
        filename.delete_entity(entity_name)
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"
