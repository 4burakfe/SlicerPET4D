"""User settings of the DICOM Gated / Dynamic PET extension, kept in the Slicer application settings under
DICOMGatedDynamicPET/ (edited in the Gated / Dynamic PET Settings module, read by the DICOM plugin).

    SUVMethod               bw | lbm | bsa   SUV normalisation of the SUV loadable (default bw)
    PreferredUnits/<KIND>   SUV | Bq/ml      loadable selected first (default SUV, Bq/ml for DYNAMIC)
    SummedVolume/<KIND>     true | false     also make the static image of a gated / dynamic series
                                             (default true)
    SummedWeighting         duration | counts  how the frames of a dynamic series are summed: by their durations
                                             (time average, default) or by the counts of a static acquisition
                                             over the same time (simulated static scan)
    CompressSequences       true | false     gzip the volume sequences when the scene is saved (default false:
                                             a dynamic series of a few GB saves in seconds instead of minutes,
                                             the files are about 2-3 times larger)
"""

import qt

from . import petseries

GROUP = "DICOMGatedDynamicPET"
SUV, ACTIVITY = "SUV", "Bq/ml"
DEFAULTS = {
    "SUVMethod": "bw",
    f"PreferredUnits/{petseries.STATIC}": SUV,
    f"PreferredUnits/{petseries.GATED}": SUV,
    f"PreferredUnits/{petseries.DYNAMIC}": ACTIVITY,
    f"SummedVolume/{petseries.GATED}": True,
    f"SummedVolume/{petseries.DYNAMIC}": True,
    "SummedWeighting": petseries.SUM_DURATION,
    "CompressSequences": False,
}


def _value(key):
    value = qt.QSettings().value(f"{GROUP}/{key}")
    return DEFAULTS[key] if value is None or value == "" else value


def setValue(key, value):
    if key not in DEFAULTS:
        raise KeyError(key)
    qt.QSettings().setValue(f"{GROUP}/{key}", value)


def resetDefaults():
    settings = qt.QSettings()
    for key in DEFAULTS:
        settings.remove(f"{GROUP}/{key}")


def suvMethod():
    method = str(_value("SUVMethod")).lower()
    return method if method in petseries.SUV_METHODS else DEFAULTS["SUVMethod"]


def preferredUnits(kind):
    """SUV or Bq/ml: which loadable of a series of this kind is selected first."""
    value = str(_value(f"PreferredUnits/{kind}"))
    return value if value in (SUV, ACTIVITY) else DEFAULTS[f"PreferredUnits/{kind}"]


def summedVolume(kind):
    """Whether loading a gated / dynamic series also makes its static image."""
    value = _value(f"SummedVolume/{kind}")
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def summedWeighting():
    """petseries.SUM_DURATION or SUM_COUNTS: how the frames of a dynamic series are summed."""
    value = str(_value("SummedWeighting")).strip().lower()
    return value if value in petseries.SUM_WEIGHTINGS else DEFAULTS["SummedWeighting"]


def compressSequences():
    """Whether the volume sequences are gzip compressed when the scene is saved."""
    value = _value("CompressSequences")
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def applySequenceCompression():
    """Compression of the volume sequences saved from the scene, by the setting: the default storage node of the
    scene (sequences saved for the first time) and the storage nodes already there (sequences loaded from files).
    Writing a dynamic series of a few GB with gzip takes minutes; without it seconds. The Save dialog of Slicer can
    still change it per file (its Compress box)."""
    try:
        import slicer
        storageClass = getattr(slicer, "vtkMRMLVolumeSequenceStorageNode", None)
        if storageClass is None or slicer.mrmlScene is None:
            return
        compress = 1 if compressSequences() else 0
        default = storageClass()
        default.SetUseCompression(compress)
        slicer.mrmlScene.AddDefaultNode(default)
        for node in slicer.util.getNodesByClass("vtkMRMLVolumeSequenceStorageNode"):
            node.SetUseCompression(compress)
    except Exception:       # noqa: BLE001 - saving still works, compressed as Slicer does by default
        import logging
        logging.warning("PET4D: could not set the compression of the saved sequences", exc_info=True)
