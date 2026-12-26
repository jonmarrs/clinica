import pandas as pd


def test_convert_dicom_keeps_the_other_scans_of_the_session(tmp_path, monkeypatch):
    from clinica.converters.nifd_to_bids._utils import _convert_dicom

    def write_image(output_dir, output_fmt, **kwargs):
        (output_dir / f"{output_fmt}.nii.gz").touch()

    monkeypatch.setattr("clinica.converters._utils.run_dcm2niix", write_image)
    anat = tmp_path / "sub-NIFD1S0001" / "ses-M000" / "anat"
    filenames = [f"sub-NIFD1S0001_ses-M000_{s}.nii.gz" for s in ("FLAIR", "T1w")]

    for filename in filenames:
        _convert_dicom(sourcedata_dir=tmp_path, bids_filename=anat / filename)

    assert sorted(f.name for f in anat.iterdir()) == filenames


def test_dataset_to_bids_session_with_scans_from_two_dates():
    from clinica.converters.nifd_to_bids._utils import dataset_to_bids

    imaging_data = pd.DataFrame(
        {
            "subject": "1_S_0001",
            "group": "Patient",
            "sex": "F",
            "age": 60,
            "visit": "M0",
            "modality": ["PET", "MRI"],
            "description": ["3D:FDG:IR", "t1_mprage"],
            "acq_date": pd.to_datetime(["2010-01-12", "2010-01-10"]),
            "source_dir": ["pet", "mri"],
            "format": "DCM",
        },
        index=["I100001", "I100002"],
    )
    ids = pd.MultiIndex.from_tuples(
        [("sub-NIFD1S0001", "ses-M000")], names=["participant_id", "session_id"]
    )
    clinical_data = pd.DataFrame(
        {
            "diagnosis": "BV",
            "site": "UCSF",
            "education": 16,
            "race": 1,
            "cdr": 4.0,
            "mmse": 24.0,
        },
        index=ids,
    )

    _, sessions, scans = dataset_to_bids(imaging_data, clinical_data)

    assert len(scans) == 2
    assert sessions.index.to_list() == ids.to_list()
    assert sessions["date"].to_list() == [pd.Timestamp("2010-01-10")]
