"""BIDS PET import helpers (no Slicer): python -m pytest Testing."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "DICOMGatedDynamicPET"))
from DICOMGatedDynamicPETLib import bidspet  # noqa: E402
from DICOMGatedDynamicPETLib import petseries  # noqa: E402

SIDECAR = {"FrameTimesStart": [0, 120, 240], "FrameDuration": [120, 120, 300], "Units": "Bq/mL",
           "TracerName": "UCB-J", "TracerRadionuclide": "C11", "RadionuclideHalfLife": 1220.04,
           "InjectedRadioactivity": 555000000.0, "InjectedRadioactivityUnits": "MBq", "ScanStart": 0,
           "InjectionStart": 0, "DecayCorrection": "START", "ImageDecayCorrected": True,
           "FrameReferenceTime": [59.66, 179.66, 389.0], "DecayFactor": [1.03, 1.1, 1.2]}


def test_names():
    path = "/data/sub-01/ses-01/pet/sub-01_ses-01_trc-UCBJ_pet.nii.gz"
    assert bidspet.splitImageName(path) == ("sub-01_ses-01_trc-UCBJ_pet", ".nii.gz")
    assert bidspet.parseBidsName(path) == {"sub": "01", "ses": "01", "trc": "UCBJ", "suffix": "pet"}
    assert bidspet.parseBidsName("/data/pet.nii") == {}
    assert bidspet.seriesName(path, "Bq/ml") == "sub-01_ses-01_trc-UCBJ_pet dynamic Bq/ml"


def test_timing_rows():
    rows = bidspet.frameTimingRows(SIDECAR, 3)
    assert [r["Frame"] for r in rows] == [1, 2, 3]
    assert [r["StartFromStudyStartS"] for r in rows] == [0.0, 120.0, 240.0]
    assert [r["MidFromScanStartS"] for r in rows] == [60.0, 180.0, 390.0]
    assert rows[2]["EndFromInjectionS"] == 540.0
    assert rows[0]["FrameReferenceTimeMs"] == 59660.0 and rows[1]["DecayFactor"] == 1.1
    assert set(rows[0]) == {key for key, _ in petseries.FRAME_TIMING_COLUMNS}
    # injection 30 s before the scan start; the study start is the first frame
    late = dict(SIDECAR, FrameTimesStart=[10, 130, 250], InjectionStart=-30)
    rows = bidspet.frameTimingRows(late)
    assert rows[0]["StartFromStudyStartS"] == 0.0 and rows[0]["StartFromScanStartS"] == 10.0
    assert rows[0]["StartFromInjectionS"] == 40.0
    with pytest.raises(ValueError):
        bidspet.frameTimingRows(SIDECAR, 4)
    with pytest.raises(ValueError):
        bidspet.frameTimingRows(dict(SIDECAR, FrameDuration=[120, 120]))
    with pytest.raises(ValueError):
        bidspet.frameTimingRows({"FrameDuration": [1]})


def test_attributes(tmp_path):
    folder = tmp_path / "sub-01" / "ses-01" / "pet"
    folder.mkdir(parents=True)
    image = folder / "sub-01_ses-01_trc-UCBJ_pet.nii.gz"
    image.write_bytes(b"")
    (folder / "sub-01_ses-01_trc-UCBJ_pet.json").write_text(json.dumps(SIDECAR))
    (tmp_path / "participants.tsv").write_text("participant_id\tage\tdiagnosis\tgender\nsub-01\t72.3\tControl\tMale\n")
    assert bidspet.sidecarPath(str(image)).endswith("_pet.json")
    participant = bidspet.readParticipant(bidspet.findParticipants(str(image)), "01")
    out = bidspet.seriesAttributes(str(image), SIDECAR, participant, 3)
    assert out["Kind"] == "dynamic" and out["Units"] == "Bq/ml" and out["Frames"] == "3"
    assert out["Radiopharmaceutical"] == "UCB-J" and out["Radionuclide"] == "C11"
    assert out["RadionuclideHalfLifeS"] == "1220.04"
    assert out["InjectedDoseMBq"] == "555" and "read as Bq" in out["InjectedDoseNote"]
    assert out["PatientAge"] == "72.3" and out["PatientSex"] == "M" and out["PatientID"] == "sub-01"
    assert out["ParticipantGroup"] == "Control" and out["InjectionToScanStartS"] == "0"


def test_half_life_and_dose():
    assert bidspet.halfLifeS({"TracerRadionuclide": "11C"}) == 1220.04
    assert bidspet.halfLifeS({"TracerRadionuclide": "F18"}) == 6586.2
    assert bidspet.halfLifeS({}) is None
    assert bidspet.injectedDoseMBq({"InjectedRadioactivity": 370, "InjectedRadioactivityUnits": "MBq"}) == (370, "")
    assert bidspet.injectedDoseMBq({"InjectedRadioactivity": 10, "InjectedRadioactivityUnits": "mCi"})[0] == 370
    assert not bidspet.isDecayCorrected({"ImageDecayCorrected": False})
    assert bidspet.isDecayCorrected({"DecayCorrection": "START"})
    assert not bidspet.isDecayCorrected({"DecayCorrection": "NONE"})
