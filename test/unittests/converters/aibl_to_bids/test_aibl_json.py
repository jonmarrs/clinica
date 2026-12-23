import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from pydicom import dcmwrite
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.multival import MultiValue
from pydicom.uid import (
    ExplicitVRLittleEndian,
    PositronEmissionTomographyImageStorage,
    generate_uid,
)

from clinica.converters.aibl_to_bids.utils.bids import Modality
from clinica.converters.aibl_to_bids.utils.json import (
    _format_time,
    _get_dicom_tags_and_defaults_base,
    _get_dicom_tags_and_defaults_pet,
    _update_metadata_from_image_dicoms,
)


def test_write_json_leaves_out_missing_values(tmp_path):
    """NaN is not valid JSON, and BIDS accepts neither null nor "n/a" for numerical PET fields."""
    from clinica.converters.aibl_to_bids.utils.json import write_json

    metadata = pd.DataFrame(
        {
            "BIDSname": [
                "ScanStart",
                "InjectedRadioactivity",
                "Units",
                "Decay",
                "Foo",
                "Bar",
                "Baz",
            ],
            "Value": [0.0, np.nan, "n/a", None, [1, 2], np.float32("nan"), pd.NA],
        }
    )
    write_json(tmp_path / "pet.json", metadata)

    assert json.loads((tmp_path / "pet.json").read_text()) == {
        "ScanStart": 0.0,
        "Units": "n/a",
        "Foo": [1, 2],
    }


@pytest.mark.parametrize(
    "input, expected", [("112233", "11:22:33"), ("112233.00", "11:22:33")]
)
def test_format_time_success(input, expected):
    assert _format_time(input) == expected


@pytest.mark.parametrize("input", ["foo", "112233,0000", "12", 112233])
def test_format_time_error(input):
    with pytest.raises((ValueError, AttributeError)):
        _format_time(input)


@pytest.mark.parametrize(
    "reference, event, expected",
    [("01:00:00", "01:00:01", 1), ("01:00:01", "01:00:00", -1)],
)
def test_substract_formatted_times(reference, event, expected):
    from clinica.converters.aibl_to_bids.utils.json import _substract_formatted_times

    assert expected == _substract_formatted_times(reference, event)


@pytest.mark.parametrize(
    "input, expected", [("112233", "11:22:33"), (112233, "n/a"), ("112233,00", "n/a")]
)
def test_format_timezero(input, expected):
    from clinica.converters.aibl_to_bids.utils.json import _format_timezero

    metadata = pd.DataFrame(
        {"BIDSname": ["TimeZero"], "Value": [input]}, dtype=object
    ).set_index("BIDSname", drop=False)
    _format_timezero(metadata)
    assert expected == metadata.loc["TimeZero", "Value"]


@pytest.mark.parametrize(
    "input, expected", [("010001", 1), (112233, np.nan), ("112233,00", np.nan)]
)
def test_set_time_relative_to_zero(input, expected):
    from clinica.converters.aibl_to_bids.utils.json import _set_time_relative_to_zero

    metadata = pd.DataFrame(
        {"BIDSname": ["TimeZero", "Test"], "Value": ["01:00:00", input]}
    ).set_index("BIDSname", drop=False)
    _set_time_relative_to_zero(metadata, "Test")
    if not np.isnan(expected):
        assert expected == metadata.loc["Test", "Value"]
    else:
        assert np.isnan(metadata.loc["Test", "Value"])


@pytest.mark.parametrize(
    "input, expected",
    [("START", True), ("ADMIN", True), ("foo", False), ("NONE", False)],
)
def test_check_decay_correction(input, expected):
    from clinica.converters.aibl_to_bids.utils.json import _check_decay_correction

    metadata = pd.DataFrame(
        {"BIDSname": ["ImageDecayCorrected"], "Value": [input]}
    ).set_index("BIDSname", drop=False)
    _check_decay_correction(metadata)
    assert metadata.loc["ImageDecayCorrected", "Value"] == expected


@pytest.mark.parametrize(
    "input, expected",
    [("START", "scan"), ("ADMIN", "injection"), ("foo", None), ("NONE", None)],
)
def test_set_decay_time(input, expected):
    from clinica.converters.aibl_to_bids.utils.json import _set_decay_time

    metadata = pd.DataFrame(
        {
            "BIDSname": ["ImageDecayCorrectionTime", "ScanStart", "InjectionStart"],
            "Value": [input, "scan", "injection"],
        }
    ).set_index("BIDSname", drop=False)
    _set_decay_time(metadata)
    assert metadata.loc["ImageDecayCorrectionTime", "Value"] == expected


@pytest.mark.parametrize(
    "injected, specific, expected",
    [
        (5, "2", 2.5),
        (None, "2", "n/a"),
        (np.nan, "2", "n/a"),
        (12, "n/a", "n/a"),
        (5, np.nan, "n/a"),
        (5, None, "n/a"),
        (5, 0, "n/a"),
        ("n/a", "2", "n/a"),
    ],
)
def test_update_injected_mass(injected, specific, expected):
    from clinica.converters.aibl_to_bids.utils.json import _update_injected_mass

    metadata = pd.DataFrame(
        {
            "BIDSname": [
                "InjectedRadioactivity",
                "SpecificRadioactivity",
                "InjectedMass",
            ],
            "Value": [injected, specific, "n/a"],
        }
    ).set_index("BIDSname", drop=False)
    _update_injected_mass(metadata)

    assert metadata.loc["InjectedMass", "Value"] == expected


def test_postprocess_for_pet_radioactivity_units():
    """The DICOM header gives the injected dose in Bq and the specific activity in Bq/umol."""
    from clinica.converters.aibl_to_bids.utils.json import _postprocess_for_pet

    metadata = _get_dicom_tags_and_defaults_pet()
    metadata.loc["InjectedRadioactivity", "Value"] = 370000000.0
    metadata.loc["SpecificRadioactivity", "Value"] = 74000000000.0
    _postprocess_for_pet(metadata)

    assert metadata.loc["InjectedRadioactivity", "Value"] == 370
    assert metadata.loc["InjectedRadioactivityUnits", "Value"] == "MBq"
    assert metadata.loc["InjectedMass", "Value"] == 0.005
    assert metadata.loc["InjectedMassUnits", "Value"] == "umol"
    assert metadata.loc["SpecificRadioactivityUnits", "Value"] == "Bq/micromole"


def test_postprocess_for_pet_missing_radioactivity():
    from clinica.converters.aibl_to_bids.utils.json import _postprocess_for_pet

    metadata = _get_dicom_tags_and_defaults_pet()
    _postprocess_for_pet(metadata)

    assert np.isnan(metadata.loc["InjectedRadioactivity", "Value"])
    assert metadata.loc["InjectedMass", "Value"] == "n/a"
    assert metadata.loc["InjectedMassUnits", "Value"] == "n/a"


def test_postprocess_for_pet_missing_specific_radioactivity():
    """The dose is still converted to MBq when the mass cannot be derived."""
    from clinica.converters.aibl_to_bids.utils.json import _postprocess_for_pet

    metadata = _get_dicom_tags_and_defaults_pet()
    metadata.loc["InjectedRadioactivity", "Value"] = 370000000.0
    _postprocess_for_pet(metadata)

    assert metadata.loc["InjectedRadioactivity", "Value"] == 370
    assert metadata.loc["InjectedMass", "Value"] == "n/a"
    assert metadata.loc["InjectedMassUnits", "Value"] == "n/a"


@pytest.mark.parametrize(
    "injected, expected",
    [
        (370000000.0, 370),
        ("370000000", 370),
        (0, 0),
        ("n/a", "n/a"),
        (None, None),
        (pd.NA, pd.NA),
    ],
)
def test_set_injected_radioactivity_from_bq_to_mbq(injected, expected):
    from clinica.converters.aibl_to_bids.utils.json import (
        _set_injected_radioactivity_from_bq_to_mbq,
    )

    metadata = pd.DataFrame(
        {"BIDSname": ["InjectedRadioactivity"], "Value": [injected]}, dtype=object
    ).set_index("BIDSname", drop=False)
    _set_injected_radioactivity_from_bq_to_mbq(metadata)

    assert metadata.loc["InjectedRadioactivity", "Value"] is expected or (
        metadata.loc["InjectedRadioactivity", "Value"] == expected
    )


def build_dicom_header():
    header = Dataset()
    header.add_new("Time", "TM", "093015")
    header.add_new("SoftwareVersions", "LO", ["clinica", "0.9.4"])
    header.BeamSequence = [Dataset()]
    header.BeamSequence[0].Manufacturer = "foo"
    return header


@pytest.mark.parametrize(
    "keys, expected",
    [
        ((), None),
        (("Time",), "093015"),
        (("BeamSequence", "Manufacturer"), "foo"),
    ],
)
def test_fetch_dcm_data_from_header(keys, expected):
    from clinica.converters.aibl_to_bids.utils.json import _fetch_dcm_data_from_header

    assert expected == _fetch_dcm_data_from_header(build_dicom_header(), keys)


def test_get_dcm_value_from_header_multivalue():
    from clinica.converters.aibl_to_bids.utils.json import _get_dcm_value_from_header

    assert ["clinica", "0.9.4"] == _get_dcm_value_from_header(
        ("SoftwareVersions",), build_dicom_header()
    )


@pytest.mark.parametrize(
    "element, expected",
    [
        (None, None),
        ("093015", "093015"),
        (2, 2),
        (MultiValue(int, [1, 2]), [1, 2]),
    ],
)
def test_check_dcm_value(element, expected):
    from clinica.converters.aibl_to_bids.utils.json import _check_dcm_value

    assert expected == _check_dcm_value(element)


@pytest.mark.parametrize(
    "get_default, length, tag",
    [
        (_get_dicom_tags_and_defaults_pet, 33, "AttenuationCorrection"),
        (_get_dicom_tags_and_defaults_base, 8, "BodyPart"),
    ],
)
def test_get_dicom_tags_and_defaults_pet(get_default, length, tag):
    defaults = get_default()
    assert len(defaults) == length
    assert set(defaults.columns) == {"BIDSname", "DCMtag", "Value"}
    assert tag in defaults["BIDSname"]


@pytest.mark.parametrize(
    "modality, length",
    [
        (Modality.AV45, 33),
        (Modality.FLUTE, 33),
        (Modality.PIB, 33),
        ("foo", 8),
    ],
)
def test_get_default_for_modality(modality, length):
    from clinica.converters.aibl_to_bids.utils.json import _get_dicom_tags_and_defaults

    assert len(_get_dicom_tags_and_defaults(modality)) == length


def write_pet_dicoms(folder, frames, slice_positions=(0, 2)):
    """Write a PET series starting at 10:50:00, from the acquisition time and the duration in ms of its frames."""
    for i, (acquisition_time, duration) in enumerate(frames):
        for position in slice_positions:
            image = Dataset()
            image.file_meta = FileMetaDataset()
            image.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            image.file_meta.MediaStorageSOPClassUID = (
                PositronEmissionTomographyImageStorage
            )
            image.file_meta.MediaStorageSOPInstanceUID = generate_uid()
            image.SeriesTime = "105000"
            image.AcquisitionTime = acquisition_time
            image.ActualFrameDuration = duration
            # Mid-point of the frame, as set by many scanners
            image.FrameReferenceTime = duration / 2
            image.ImagePositionPatient = [0, 0, position]
            image.DecayCorrection = "START"
            image.SOPClassUID = image.file_meta.MediaStorageSOPClassUID
            image.SOPInstanceUID = image.file_meta.MediaStorageSOPInstanceUID
            dcmwrite(folder / f"{i}_{position}.dcm", image, enforce_file_format=True)


@pytest.mark.parametrize(
    "frames, expected_starts, expected_durations",
    [
        ([("105000", 1200000)], [0], [1200]),
        ([("105100", 1200000)], [60], [1200]),
        (
            [("105000", 60000), ("105100", 120000), ("105300", 300000)],
            [0, 60, 180],
            [60, 120, 300],
        ),
        (
            [("105300", 300000), ("105100", 120000), ("105000", 60000)],
            [0, 60, 180],
            [60, 120, 300],
        ),
    ],
    ids=["static", "static with delay", "dynamic", "dynamic with unordered files"],
)
def test_get_json_data_frame_times(
    tmp_path, frames, expected_starts, expected_durations
):
    from clinica.converters.aibl_to_bids.utils.json import get_json_data

    write_pet_dicoms(tmp_path, frames)
    metadata = get_json_data(tmp_path, Modality.PIB)

    assert metadata.loc["FrameTimesStart", "Value"] == expected_starts
    assert metadata.loc["FrameDuration", "Value"] == expected_durations
    assert metadata.loc["ScanStart", "Value"] == expected_starts[0]
    assert metadata.loc["ImageDecayCorrectionTime", "Value"] == expected_starts[0]


def test_get_json_data_frame_times_several_bed_positions(tmp_path):
    """Slices acquired one after the other belong to the same frame."""
    from clinica.converters.aibl_to_bids.utils.json import get_json_data

    write_pet_dicoms(tmp_path, [("105200", 120000)], slice_positions=(4, 6))
    write_pet_dicoms(tmp_path, [("105000", 120000)], slice_positions=(0, 2))
    metadata = get_json_data(tmp_path, Modality.PIB)

    assert metadata.loc["FrameTimesStart", "Value"] == [0]
    assert metadata.loc["FrameDuration", "Value"] == [120]


def test_get_json_data_frame_times_missing_acquisition_time(tmp_path):
    from clinica.converters.aibl_to_bids.utils.json import get_json_data

    write_pet_dicoms(tmp_path, [("", 1200000)])
    metadata = get_json_data(tmp_path, Modality.PIB)

    assert metadata.loc["FrameTimesStart", "Value"] == []


@pytest.mark.parametrize(
    "zero, starts, expected",
    [
        ("10:50:00", ["105000", "105100"], [0, 60]),
        ("n/a", ["105000", "105100"], []),
        ("10:50:00", ["105000", "105100,00"], []),
        ("10:50:00", [], []),
    ],
)
def test_set_frame_times_relative_to_zero(zero, starts, expected):
    from clinica.converters.aibl_to_bids.utils.json import (
        _set_frame_times_relative_to_zero,
    )

    metadata = pd.DataFrame(
        {"BIDSname": ["TimeZero", "FrameTimesStart"], "Value": [zero, starts]}
    ).set_index("BIDSname", drop=False)
    _set_frame_times_relative_to_zero(metadata)

    assert metadata.loc["FrameTimesStart", "Value"] == expected



def test_get_json_data_frame_times_incomplete_slice_position(tmp_path):
    """A slice position missing its last frame must not truncate the series."""
    from clinica.converters.aibl_to_bids.utils.json import get_json_data

    frames = [("105000", 60000), ("105100", 120000), ("105300", 300000)]
    write_pet_dicoms(tmp_path, frames, slice_positions=(0,))
    write_pet_dicoms(tmp_path, frames[:2], slice_positions=(2,))
    metadata = get_json_data(tmp_path, Modality.PIB)

    assert metadata.loc["FrameTimesStart", "Value"] == [0, 60, 180]
    assert metadata.loc["FrameDuration", "Value"] == [60, 120, 300]


def test_get_json_data_frame_times_duplicate_images(tmp_path):
    """Duplicate images of a frame (same position, time and duration) count once."""
    from clinica.converters.aibl_to_bids.utils.json import get_json_data

    write_pet_dicoms(tmp_path, [("105000", 120000)])
    # Same frame again under different file names
    for path in list(tmp_path.glob("*.dcm")):
        (tmp_path / f"copy_{path.name}").write_bytes(path.read_bytes())
    metadata = get_json_data(tmp_path, Modality.PIB)

    assert metadata.loc["FrameTimesStart", "Value"] == [0]
    assert metadata.loc["FrameDuration", "Value"] == [120]


@patch("clinica.converters.aibl_to_bids.utils.json.cprint")
def test_update_metadata_from_image_dicoms_error(mock_cprint, tmp_path):
    _update_metadata_from_image_dicoms(pd.DataFrame(), tmp_path)
    mock_cprint.assert_called_once_with(
        msg=f"No DICOM found at {tmp_path}, the image json will be filled with default values",
        lvl="warning",
    )


def test_update_metadata_from_image_dicoms_success(tmp_path, mocker):
    metadata = pd.DataFrame(
        {"BIDSname": ["BodyPart"], "DCMtag": ["Body"], "Value": ["n/a"]}
    ).set_index("BIDSname", drop=False)

    mocker.patch("clinica.converters.aibl_to_bids.utils.json.next", return_value=[])
    mocker.patch(
        "clinica.converters.aibl_to_bids.utils.json.dcmread",
        return_value=build_dicom_header(),
    )
    mocker.patch(
        "clinica.converters.aibl_to_bids.utils.json._get_dcm_value_from_header",
        return_value=1,
    )
    _update_metadata_from_image_dicoms(metadata, tmp_path)
    assert metadata.loc["BodyPart", "Value"] == 1
