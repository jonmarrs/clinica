import pytest

from clinica.dataset.bids._filename import BIDSFileName, BIDSLabel, Extension, Suffix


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


@pytest.mark.parametrize(
    "filename",
    [
        "sub- 01_ses-M00_t1w.nii.gz",
        "sub-01_ses-M 00_t1w.nii.gz",
        "sub-01_ses-M00_acq-a b_t1w.nii.gz",
        "sub-01_ses-M00_acq-foo\t_t1w.nii.gz",
    ],
)
def test_bids_filename_rejects_whitespace_in_labels(filename):
    with pytest.raises(ValueError, match="contains whitespace"):
        BIDSFileName.from_name(filename)


@pytest.mark.parametrize("label", [" 01", "M 00", "a b", "foo\n"])
def test_bids_label_rejects_whitespace(label):
    with pytest.raises(ValueError, match="contains whitespace"):
        BIDSLabel(label)


@pytest.mark.parametrize("label", ["a/b", "a\\b", "/01", "M00\\"])
def test_bids_label_rejects_path_separators(label):
    with pytest.raises(ValueError, match="not a valid BIDS label"):
        BIDSLabel(label)


@pytest.mark.parametrize("value", ["x/y", "x\\y"])
def test_bids_filename_update_entity_rejects_path_separators(value):
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    with pytest.raises(ValueError, match="not a valid BIDS label"):
        filename.update_entity("acq", value)
    # The name must be unchanged and still parseable (a separator would
    # turn the file name into a path that no longer round-trips).
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"
    assert BIDSFileName.from_name(filename.name).name == filename.name


@pytest.mark.parametrize("value", ["a/b", "a\\b"])
def test_bids_filename_subject_setter_rejects_path_separators(value):
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    with pytest.raises(ValueError, match="not a valid BIDS label"):
        filename.subject = value
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"


@pytest.mark.parametrize(
    "filename",
    [
        "sub-01\x00_ses-M00_t1w.nii.gz",
        "sub-0\x011_ses-M00_t1w.nii.gz",
        "sub-01_ses-M00_acq-a\x7fb_t1w.nii.gz",
        "sub-01_ses-M00_acq-a\u200bb_t1w.nii.gz",
    ],
)
def test_bids_filename_rejects_non_printable_in_labels(filename):
    with pytest.raises(ValueError, match="non-printable"):
        BIDSFileName.from_name(filename)


@pytest.mark.parametrize("label", ["01\x00", "a\x1bb", "a\u202eb"])
def test_bids_label_rejects_non_printable(label):
    with pytest.raises(ValueError, match="non-printable"):
        BIDSLabel(label)


def test_bids_filename_update_entity_rejects_non_printable():
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    with pytest.raises(ValueError, match="non-printable"):
        filename.update_entity("acq", "a\x00b")
    # The name must be unchanged and still parseable (a NUL byte could
    # never be written to disk as part of a file name).
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"
    assert BIDSFileName.from_name(filename.name).name == filename.name


@pytest.mark.parametrize(
    "filename",
    [
        "sub-01_SUB-02_ses-M00_t1w.nii.gz",
        "sub-01_ses-M00_SES-M12_t1w.nii.gz",
        "sub-01_ses-M00_acq-foo_ACQ-bar_t1w.nii.gz",
    ],
)
def test_bids_filename_rejects_case_variant_duplicate_entities(filename):
    with pytest.raises(ValueError, match="appears more than once"):
        BIDSFileName.from_name(filename)


@pytest.mark.parametrize("entity_name", ["SUB", "Ses"])
def test_bids_filename_update_entity_rejects_case_variant_subject_and_session(
    entity_name,
):
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    with pytest.raises(ValueError, match="cannot be updated or deleted"):
        filename.update_entity(entity_name, "02")
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"
    assert BIDSFileName.from_name(filename.name).name == filename.name


@pytest.mark.parametrize("entity_name", ["SUB", "Ses"])
def test_bids_filename_delete_entity_rejects_case_variant_subject_and_session(
    entity_name,
):
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    with pytest.raises(ValueError, match="cannot be updated or deleted"):
        filename.delete_entity(entity_name)
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"


def test_bids_filename_update_entity_rejects_case_variant_of_existing():
    filename = BIDSFileName.from_name("sub-01_ses-M00_acq-foo_t1w.nii.gz")
    with pytest.raises(ValueError, match="differs only by case"):
        filename.update_entity("ACQ", "bar")
    assert filename.name == "sub-01_ses-M00_acq-foo_t1w.nii.gz"
    assert BIDSFileName.from_name(filename.name).name == filename.name
    # The exact spelling still updates in place.
    filename.update_entity("acq", "bar")
    assert filename.name == "sub-01_ses-M00_acq-bar_t1w.nii.gz"


def test_bids_filename_delete_entity_rejects_case_variant_of_existing():
    filename = BIDSFileName.from_name("sub-01_ses-M00_acq-foo_t1w.nii.gz")
    with pytest.raises(ValueError, match="differs only by case"):
        filename.delete_entity("ACQ")
    assert filename.name == "sub-01_ses-M00_acq-foo_t1w.nii.gz"
    filename.delete_entity("acq")
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"


@pytest.mark.parametrize(
    "label", [["acq"], ("acq",), {"acq": 1}, 123, None, b"acq", 1.5, True]
)
def test_bids_label_rejects_non_string(label):
    with pytest.raises(ValueError, match="not a string"):
        BIDSLabel(label)


def test_bids_filename_update_entity_rejects_non_string_name_and_value():
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    with pytest.raises(ValueError, match="not a string"):
        filename.update_entity(["acq"], "foo")
    with pytest.raises(ValueError, match="not a string"):
        filename.update_entity("acq", ["foo"])
    # The name must be unchanged and still parseable (a stringified list
    # would embed "['acq']" in the file name).
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"
    assert BIDSFileName.from_name(filename.name).name == filename.name


def test_bids_label_normalizes_str_enum_to_its_value():
    # Suffix is a str Enum: it validates as "t1w" but str() renders
    # "Suffix.T1W", which would embed a forbidden "." in the label.
    assert BIDSLabel(Suffix.T1W) == "t1w"
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    filename.update_entity("run", Suffix.T1W)
    assert filename.name == "sub-01_ses-M00_run-t1w_t1w.nii.gz"
    assert BIDSFileName.from_name(filename.name).name == filename.name
    with pytest.raises(ValueError, match="not a valid BIDS label"):
        BIDSLabel(Extension.NII)


class _LyingCasefold(str):
    """A str subclass whose casefold() lies about its value."""

    def casefold(self):
        return "xyz"


@pytest.mark.parametrize("entity_name", ["sub", "SUB", "ses", "Ses"])
def test_bids_filename_update_entity_rejects_lying_casefold_subject_and_session(
    entity_name,
):
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    with pytest.raises(ValueError, match="cannot be updated or deleted"):
        filename.update_entity(_LyingCasefold(entity_name), "02")
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"
    assert BIDSFileName.from_name(filename.name).name == filename.name


@pytest.mark.parametrize("entity_name", ["sub", "SUB", "ses", "Ses"])
def test_bids_filename_delete_entity_rejects_lying_casefold_subject_and_session(
    entity_name,
):
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    with pytest.raises(ValueError, match="cannot be updated or deleted"):
        filename.delete_entity(_LyingCasefold(entity_name))
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"


def test_bids_filename_update_entity_lying_casefold_normal_entity_still_works():
    # Normalization must not break ordinary entities passed as a str
    # subclass: the stored key is the plain underlying value.
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    filename.update_entity(_LyingCasefold("acq"), "foo")
    assert filename.name == "sub-01_ses-M00_acq-foo_t1w.nii.gz"
    assert BIDSFileName.from_name(filename.name).name == filename.name
    filename.delete_entity(_LyingCasefold("acq"))
    assert filename.name == "sub-01_ses-M00_t1w.nii.gz"


def test_bids_filename_case_variant_check_ignores_lying_casefold_existing_key():
    # Even a lying-casefold key planted directly in entities (bypassing
    # from_name/update_entity) must not let a case variant slip in.
    filename = BIDSFileName.from_name("sub-01_ses-M00_t1w.nii.gz")
    filename.entities[_LyingCasefold("acq")] = BIDSLabel("foo")
    with pytest.raises(ValueError, match="differs only by case"):
        filename.update_entity("ACQ", "bar")
    with pytest.raises(ValueError, match="differs only by case"):
        filename.delete_entity("ACQ")


@pytest.mark.parametrize(
    "filename",
    [
        ".nii.gz",
        ".nii",
        ".json",
        "..nii.gz",
        "sub-01_ses-M00_t1w.",
        "sub-01_ses-M00_t1w.nii.gz.",
    ],
)
def test_bids_filename_rejects_dotfile_and_trailing_dot_names(filename):
    # A dotfile name (".nii") or a trailing dot ("..._t1w.") has no
    # Path.suffix and an unchanged Path.stem, so splitting the extension
    # by looping while "." is in the name hung forever instead of
    # rejecting the name.
    with pytest.raises(ValueError):
        BIDSFileName.from_name(filename)


@pytest.mark.parametrize(
    "filename",
    [
        "sub-01_ses-M00_t1w.nii.gz",
        "sub-01_ses-M00_t1w.nii",
        "sub-01_ses-M00_t1w.json",
        "sub-01_ses-M00_dwi.bval",
    ],
)
def test_bids_filename_round_trip_extensions(filename):
    # Compound extensions (.nii.gz) must still split as one extension.
    assert BIDSFileName.from_name(filename).name == filename
