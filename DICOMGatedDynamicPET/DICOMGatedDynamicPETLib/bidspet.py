"""Dynamic (and static) PET from a BIDS dataset: a NIfTI image with its .json sidecar (BIDS PET: FrameTimesStart,
FrameDuration, Units, TracerName, TracerRadionuclide, InjectedRadioactivity, ...) and the dataset's participants.tsv
(age, sex). Turns them into the frame timing rows and the attributes the DICOM loader gives a dynamic series
(petseries.frameTiming / acquisitionInfo), so Review/Edit, Motion Correction, Registration and Modeling read an
imported series like one loaded from DICOM. No Slicer dependency (the loader is loadBidsPet in DICOMGatedDynamicPET.py).

Times in a BIDS PET sidecar are seconds from TimeZero (a clock time, usually the scan start): FrameTimesStart,
ScanStart and InjectionStart. The study start of the series is the start of the first frame (as the DICOM loader).
"""

import csv
import math
import os

IMAGE_EXTENSIONS = (".nii.gz", ".nii")

# half lives (s) when the sidecar has no RadionuclideHalfLife
HALF_LIVES_S = {"C11": 1220.04, "F18": 6586.2, "O15": 122.24, "N13": 597.9, "GA68": 4057.74, "CU64": 45720.0,
                "ZR89": 282276.0, "RB82": 75.45, "I124": 360806.4}


def splitImageName(path):
    """(stem, extension) of an image file name ('sub-01_pet', '.nii.gz')."""
    name = os.path.basename(path)
    for extension in IMAGE_EXTENSIONS:
        if name.lower().endswith(extension):
            return name[:-len(extension)], extension
    return os.path.splitext(name)


def parseBidsName(path):
    """BIDS entities of a file name: {"sub": "01", "ses": "01", "trc": "UCBJ", "suffix": "pet"}; {} when the name is
    not BIDS-like (no 'sub-')."""
    entities = {}
    for part in splitImageName(path)[0].split("_"):
        if "-" in part:
            key, value = part.split("-", 1)
            if key and value:
                entities[key.lower()] = value
        else:
            entities["suffix"] = part.lower()
    return entities if "sub" in entities else {}


def sidecarPath(path):
    """The .json next to an image (same stem), None when there is none."""
    candidate = os.path.join(os.path.dirname(path), splitImageName(path)[0] + ".json")
    return candidate if os.path.isfile(candidate) else None


def findParticipants(path, levels=4):
    """participants.tsv of the BIDS dataset the image lies in (searched up to levels folders up), None if absent."""
    folder = os.path.dirname(os.path.abspath(path))
    for _ in range(levels + 1):
        candidate = os.path.join(folder, "participants.tsv")
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    return None


def readParticipant(tsvPath, subject):
    """The participants.tsv row of a subject ('sub-<id>' or '<id>') as {column: value}, {} when not found."""
    if not tsvPath or not subject:
        return {}
    wanted = {str(subject).lower(), ("sub-" + str(subject)).lower()}
    with open(tsvPath, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if str(row.get("participant_id", "")).strip().lower() in wanted:
                return {k: (v or "").strip() for k, v in row.items() if k}
    return {}


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _list(sidecar, key):
    value = sidecar.get(key)
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _round(value, digits=3):
    return None if value is None else round(float(value), digits)


def units(sidecar):
    """Units of the image ('Bq/ml', 'kBq/ml', 'SUVbw', ...) from the sidecar; '' when not given."""
    text = str(sidecar.get("Units", "") or "").strip()
    return {"bq/ml": "Bq/ml", "kbq/ml": "kBq/ml", "mbq/ml": "MBq/ml", "suv": "SUVbw", "g/ml": "SUVbw"}.get(
        text.lower(), text)


def halfLifeS(sidecar):
    """Half life of the radionuclide (s): the sidecar's RadionuclideHalfLife, else from TracerRadionuclide."""
    value = _number(sidecar.get("RadionuclideHalfLife"))
    if value and value > 0:
        return value
    nuclide = "".join(c for c in str(sidecar.get("TracerRadionuclide", "") or "").upper() if c.isalnum())
    nuclide = nuclide.replace("CARBON", "C").replace("FLUORINE", "F").replace("OXYGEN", "O")
    # '11C' -> 'C11'
    digits = "".join(c for c in nuclide if c.isdigit())
    letters = "".join(c for c in nuclide if c.isalpha())
    return HALF_LIVES_S.get(letters + digits)


def injectedDoseMBq(sidecar):
    """(injected activity in MBq or None, note). BIDS gives InjectedRadioactivity in InjectedRadioactivityUnits
    (MBq by the standard); a value above 100000 'MBq' is taken as Bq (seen in converted datasets)."""
    value = _number(sidecar.get("InjectedRadioactivity"))
    if value is None or value <= 0:
        return None, ""
    unit = str(sidecar.get("InjectedRadioactivityUnits", "MBq") or "MBq").strip().lower()
    factor = {"bq": 1e-6, "kbq": 1e-3, "mbq": 1.0, "gbq": 1e3, "mci": 37.0, "uci": 0.037}.get(unit, 1.0)
    dose = value * factor
    if unit == "mbq" and value > 1e5:
        return value * 1e-6, f"InjectedRadioactivity {value:g} given in MBq read as Bq"
    return dose, ""


def frameTimingRows(sidecar, frameCount=None):
    """Timing rows of the frames, keyed like petseries.FRAME_TIMING_COLUMNS, from FrameTimesStart and FrameDuration
    (seconds from TimeZero), ScanStart and InjectionStart. Raises ValueError when the timing is missing or does not
    match frameCount."""
    starts = [_number(v) for v in _list(sidecar, "FrameTimesStart")]
    durations = [_number(v) for v in _list(sidecar, "FrameDuration")]
    if not starts or any(s is None for s in starts):
        raise ValueError("The sidecar has no FrameTimesStart")
    if len(durations) != len(starts) or any(d is None or d <= 0 for d in durations):
        raise ValueError("FrameDuration does not give a positive duration for every frame")
    if frameCount is not None and len(starts) != frameCount:
        raise ValueError(f"The sidecar times {len(starts)} frames, the image has {frameCount}")
    references = [_number(v) for v in _list(sidecar, "FrameReferenceTime")]
    decays = [_number(v) for v in _list(sidecar, "DecayFactor")]
    scan = _number(sidecar.get("ScanStart"))
    injection = _number(sidecar.get("InjectionStart"))
    scan = 0.0 if scan is None else scan
    first = starts[0]
    rows = []
    for f, (start, duration) in enumerate(zip(starts, durations)):
        middle, end = start + duration / 2.0, start + duration

        def fromInjection(t):
            return _round(t - injection) if injection is not None else None

        rows.append({
            "Frame": f + 1,
            "StartDateTime": None,
            "StartFromInjectionS": fromInjection(start),
            "StartFromStudyStartS": _round(start - first),
            "StartFromScanStartS": _round(start - scan),
            "DurationS": _round(duration),
            "DurationMs": _round(duration * 1000.0, 1),
            "MidFromInjectionS": fromInjection(middle),
            "MidFromScanStartS": _round(middle - scan),
            "EndFromInjectionS": fromInjection(end),
            "FrameReferenceTimeMs": _round(references[f] * 1000.0, 1)
            if f < len(references) and references[f] is not None else None,
            "DecayFactor": _round(decays[f], 6) if f < len(decays) and decays[f] is not None else None,
            "StartSource": "BIDS FrameTimesStart",
            "LoaderDecayFactor": None,
        })
    return rows


def isDecayCorrected(sidecar):
    """False only when the sidecar says the images are not decay corrected."""
    corrected = sidecar.get("ImageDecayCorrected")
    if isinstance(corrected, bool):
        return corrected
    if str(corrected).strip().lower() in ("false", "0", "no"):
        return False
    return str(sidecar.get("DecayCorrection", "") or "").strip().upper() not in ("NONE",)


def seriesAttributes(path, sidecar, participant=None, frameCount=None):
    """Attributes (without the DynamicPET. prefix, {key: text}) of an imported dynamic series and its frames, like
    petseries.acquisitionInfo of a DICOM series: kind, units, tracer, nuclide, half life, injected activity, the
    injection before the scan start, scanner, reconstruction, decay correction, and the BIDS subject, session, age and
    sex."""
    entities = parseBidsName(path)
    participant = participant or {}
    out = {"Kind": "dynamic", "Units": units(sidecar) or "Bq/ml", "Scale": "1",
           "ImportedFrom": os.path.abspath(path), "UnitsSource": "BIDS sidecar" if units(sidecar) else "assumed"}
    if frameCount:
        out["Frames"] = str(frameCount)
    for key, attribute in (("TracerName", "Radiopharmaceutical"), ("TracerRadionuclide", "Radionuclide"),
                           ("Manufacturer", "Manufacturer"), ("ManufacturersModelName", "ScannerModel"),
                           ("InstitutionName", "InstitutionName"), ("ReconMethodName", "ReconstructionMethod"),
                           ("SeriesDescription", "SeriesDescription"), ("TimeZero", "TimeZero")):
        value = sidecar.get(key)
        if value not in (None, "", "n/a"):
            out[attribute] = str(value)
    if not out.get("Radiopharmaceutical") and entities.get("trc"):
        out["Radiopharmaceutical"] = entities["trc"]
    life = halfLifeS(sidecar)
    if life:
        out["RadionuclideHalfLifeS"] = f"{life:g}"
    dose, note = injectedDoseMBq(sidecar)
    if dose:
        out["InjectedDoseMBq"] = f"{dose:.6g}"
    if note:
        out["InjectedDoseNote"] = note
    scan, injection = _number(sidecar.get("ScanStart")), _number(sidecar.get("InjectionStart"))
    if injection is not None:
        out["InjectionToScanStartS"] = f"{(scan or 0.0) - injection:g}"
    correction = str(sidecar.get("DecayCorrection", "") or "").strip().upper()
    if correction:
        out["DecayCorrection"] = correction
    if not isDecayCorrected(sidecar):
        out["DecayCorrection"] = "NONE"
    if entities.get("sub"):
        out["SubjectID"] = entities["sub"]
        out["PatientID"] = "sub-" + entities["sub"]
    if entities.get("ses"):
        out["Session"] = entities["ses"]
    age = participant.get("age") or participant.get("Age")
    if age not in (None, "", "n/a"):
        out["PatientAge"] = str(age)
    sex = participant.get("sex") or participant.get("Sex") or participant.get("gender") or participant.get("Gender")
    if sex not in (None, "", "n/a"):
        out["PatientSex"] = str(sex)[:1].upper()
    group = participant.get("diagnosis") or participant.get("group")
    if group not in (None, "", "n/a"):
        out["ParticipantGroup"] = str(group)
    return out


def seriesName(path, unitsText):
    """Node name of an imported series: '<file stem> dynamic <units>' (the DICOM loader's '<series> dynamic Bq/ml')."""
    return f"{splitImageName(path)[0]} dynamic {unitsText}"
