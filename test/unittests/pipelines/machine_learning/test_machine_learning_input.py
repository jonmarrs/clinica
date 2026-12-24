from pathlib import Path

import pandas as pd
import pytest

from clinica.utils.atlas import T1AndPetVolumeAtlasName
from clinica.utils.pet import SUVRReferenceRegion, Tracer


@pytest.mark.parametrize("atlas", ["AAL2", T1AndPetVolumeAtlasName.AAL2])
@pytest.mark.parametrize(
    "image_type,folder,filename",
    [
        (
            "T1w",
            "t1/spm/dartel/group-test/atlas_statistics",
            "sub-01_ses-M000_T1w_space-AAL2_map-graymatter_statistics.tsv",
        ),
        (
            "PET",
            "pet/preprocessing/group-test/atlas_statistics",
            "sub-01_ses-M000_trc-18FFDG_pet_space-AAL2_suvr-pons_statistics.tsv",
        ),
    ],
)
def test_caps_region_based_input_get_images(
    tmp_path, atlas, image_type, folder, filename
):
    from clinica.pipelines.machine_learning.input import CAPSRegionBasedInput

    subjects = pd.DataFrame({"participant_id": ["sub-01"], "session_id": ["ses-M000"]})
    subjects.to_csv(tmp_path / "subjects.tsv", sep="\t", index=False)
    subjects.assign(diagnosis=["AD"]).to_csv(
        tmp_path / "diagnoses.tsv", sep="\t", index=False
    )
    image = tmp_path / "subjects" / "sub-01" / "ses-M000" / Path(folder) / filename
    image.parent.mkdir(parents=True)
    image.touch()

    images = CAPSRegionBasedInput(
        {
            "caps_directory": tmp_path,
            "subjects_visits_tsv": tmp_path / "subjects.tsv",
            "diagnoses_tsv": tmp_path / "diagnoses.tsv",
            "group_label": "test",
            "image_type": image_type,
            "atlas": atlas,
            "use_pvc_data": False,
            "acq_label": Tracer.FDG,
            "suvr_reference_region": SUVRReferenceRegion.PONS,
        }
    ).get_images()

    assert images == [str(image)]
