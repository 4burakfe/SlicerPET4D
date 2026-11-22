"""
Dynamic PET Modeling (3D Slicer module)

Kinetic modelling of a dynamic PET series (as loaded by the DICOM Gated / Dynamic PET plugin) on the segments of a
segmentation: compartment models (1TC, 2TC reversible / irreversible) and the graphical Patlak and Logan plots with a
plasma input (an image-derived blood pool segment, or a plasma curve from a CSV file), and the reference region
methods SRTM, Logan (reference) and SUVR. Pick a target segment for the preview and a reference segment (the blood
pool for the plasma input models, a region without specific binding such as the cerebellum for the reference
methods). Preview fits the target only; Fit all segments fits every segment into the results table (also a table
node in the scene, and a CSV export). Voxel-wise parametric maps are made for 1TC (basis functions), Patlak, Logan,
Logan (reference), SRTM (basis functions) and SUVR.

Layout:
    upper half    the summed image (or the middle frame) with the target and reference segments on the left (1/3),
                  a near-square grid of the frames on the right (2/3), as in Review/Edit
    lower half    a dock: the time-activity curves of the segments and the fitted model on the left (the target and
                  the reference thick, the other segments faint), the results on the right

The modelling itself is in DICOMGatedDynamicPETLib.kinetics (numpy only) and DynamicPETModelingLogic can be used
without the widget, e.g. from another module or the Python console:

    import DynamicPETModeling
    logic = DynamicPETModeling.DynamicPETModelingLogic()
    analysis = logic.prepare(sequenceNode, segmentationNode)                      # TACs of every segment
    results = logic.fitSegments(analysis, "SRTM", referenceId="Cerebellum")       # {segment ID: result}
    results["Striatum"]["values"]["BPnd"]
    logic.exportCsv("/tmp/srtm.csv", analysis, results, "SRTM")
    maps = logic.parametricMaps(analysis, "SRTM", referenceId="Cerebellum")     # {name: volume node}
"""

import json
import logging
import math
import os
import sys

import ctk
import numpy as np
import qt
import vtk
import slicer
from slicer.ScriptedLoadableModule import (ScriptedLoadableModule, ScriptedLoadableModuleWidget,
                                           ScriptedLoadableModuleLogic, ScriptedLoadableModuleTest)
from slicer.util import VTKObservationMixin

_MODULE_DIR = os.path.dirname(os.path.abspath(globals().get("__file__", "") or "."))
if globals().get("__file__") and _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from DICOMGatedDynamicPETLib import colormaps, dynamicviews  # noqa: E402
from DICOMGatedDynamicPETLib import kinetics as kin  # noqa: E402
from DICOMGatedDynamicPETLib.tacplot import TacPlot  # noqa: E402
from DICOMGatedDynamicPETLib.banner import addBanner  # noqa: E402
from DynamicPETEditor import guardViewVolumes  # noqa: E402

LAYOUT_ID = 7805
MAIN_VIEW = "DynKMMain"
FRAME_VIEW_PREFIX = "DynKMF"
EMPTY_VIEW_PREFIX = "DynKMEmpty"
VIEW_GROUP = 80
MAIN_SHARE = 34                 # % of the width of the summed image view (the frames get the rest)
PREFIX = "DynamicPET."
KM_PREFIX = "DynamicPET.Modeling."
HELPER_ATTRIBUTE = "DynamicPETModeling.Helper"
DEFAULT_ORIENTATION = "Axial"
FRAME_COLORMAP = "PET-DICOM"
SUMMED_COLORMAP = "Inverted grey"
MAP_COLORMAP = "PET-Rainbow2"
MARKER_SECONDS = 5            # the marker shown where a segment picked in the table is
SEGMENT_FILL_OPACITY = 0.0    # segments in the large view: outline only (the uptake under them stays visible)
AUTO_PERCENTILE = 99.9
TIME_FIRST_FRAME, TIME_INJECTION, TIME_MANUAL = "first", "injection", "manual"
TIME_ZEROS = ((TIME_FIRST_FRAME, "Start of the first frame"), (TIME_INJECTION, "Injection time (from the PET)"),
              (TIME_MANUAL, "Injection at (s from the first frame):"))
INPUT_SEGMENT, INPUT_FILE = "segment", "file"
# % of the 99.9th percentile of the summed activity; 0 by default (user 2026-11-07): with a high-uptake region (e.g.
# the striatum with [18F]fallypride) a percentage of the maximum also drops the low-uptake cortex
DEFAULT_MAP_THRESHOLD = 0.0
MAP_CHUNK = 200000              # voxels per step of the parametric maps
# the last fit kept in the parameter node (saved with the scene): its settings (JSON), series, segmentation, tables and
# shown map; a loaded scene fits again with them (the curves, the results and the plot back, the tables in place)
FIT_STATE_PARAMETER = KM_PREFIX + "Fit"


class DynamicPETModeling(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        parent.title = "Dynamic PET Modeling"
        parent.categories = ["Nuclear Medicine.PET4D"]
        parent.dependencies = []
        parent.contributors = ["Burak Demir"]
        parent.helpText = (
            "Kinetic modelling of a dynamic PET series on the segments of a segmentation: 1TC, 2TC (reversible or "
            "irreversible), Patlak and Logan with a plasma input (image-derived blood pool segment or a plasma curve "
            "file), and SRTM, SRTM2 (the reference's k2' fixed), Logan (reference) and SUVR with a reference region. Preview fits the target segment, "
            "Fit all segments fills the results table; export the results and the curves as CSV, or make voxel-wise "
            "parametric maps. The functions can be called from Python through DynamicPETModelingLogic.")
        parent.acknowledgementText = (
            "Part of the PET4D extension. SRTM: Lammertsma AA, Hume SP, NeuroImage 1996; SRTM2: Wu Y, Carson RE, J "
            "Cereb Blood Flow Metab 2002; basis "
            "functions: Gunn RN et al., NeuroImage 1997; Patlak CS et al., J Cereb Blood Flow Metab 1983; Logan J et "
            "al., J Cereb Blood Flow Metab 1990 and 1996.")


# ---------------------------------------------------------------------------
# Logic (no widgets: usable from other modules and scripts)
# ---------------------------------------------------------------------------
class CurvesStopped(Exception):
    """The time-activity curves were stopped before the last frame (nothing is kept)."""


class Analysis:
    """A dynamic series, its frame timing relative to time zero and the TACs of the segments of a segmentation:
        sequence, segmentation       the nodes
        intervals                    dynamicviews.frameIntervals (s on the study time axis)
        timeZeroS                    time zero on that axis; frames: kinetics.Frames relative to it
        units                        units of the frames (Bq/ml, SUVbw, ...)
        segments                     {segment ID: {"name", "color" ('#rrggbb'), "values" (frame means), "voxels"}}
        indexes                      {segment ID: flat voxel indexes on the grid of the first frame} or None
    """

    def __init__(self, sequence, segmentation, intervals, timeZeroS, frames, units, segments, indexes=None):
        self.sequence, self.segmentation = sequence, segmentation
        self.intervals, self.timeZeroS, self.frames = intervals, timeZeroS, frames
        self.units, self.segments = units, segments
        self.indexes = indexes

    def curve(self, segmentId):
        try:
            return self.segments[segmentId]["values"]
        except KeyError:
            raise ValueError(f"Segment {segmentId!r} is not in the segmentation") from None

    def name(self, segmentId):
        return self.segments[segmentId]["name"] if segmentId in self.segments else str(segmentId)


class DynamicPETModelingLogic(ScriptedLoadableModuleLogic):
    """Kinetic modelling of the segments of a dynamic series. Options of the fits are those of
    kinetics.defaultOptions (weighting, parameters, tStar, autoTStar, maxError, k2ref, window). SRTM2 without a
    k2ref takes the median k2' of the segments' SRTM fits (srtm2K2ref; lastK2ref keeps the value used)."""

    lastK2ref = None        # (k2', number of SRTM fits it came from) of the last SRTM2 with an automatic k2'

    # --- series --------------------------------------------------------------------------------
    @staticmethod
    def isDynamicSequence(sequence):
        from DynamicPETEditor import DynamicPETEditorLogic
        return DynamicPETEditorLogic.isDynamicSequence(sequence) and sequence.GetNumberOfDataNodes() >= 2

    @staticmethod
    def intervals(sequence):
        from DynamicPETEditor import DynamicPETEditorLogic
        return DynamicPETEditorLogic.frameIntervals(sequence)

    @staticmethod
    def units(sequence):
        node = sequence.GetNthDataNode(0) if sequence.GetNumberOfDataNodes() else None
        return (sequence.GetAttribute(PREFIX + "Units") or (node.GetAttribute(PREFIX + "Units") if node else None)
                or "")

    @staticmethod
    def injectionTimeS(intervals):
        """Injection on the study time axis (s), None when the series does not say."""
        return intervals[0].get("injectionAt") if intervals else None

    @classmethod
    def timeZeroS(cls, intervals, mode=TIME_FIRST_FRAME, injectionOffsetS=0.0):
        """Time zero on the study time axis (s): the first frame's start, the injection time of the PET, or the
        first frame's start + injectionOffsetS (negative: the injection was before the first frame)."""
        first = intervals[0]["start"]
        if mode == TIME_INJECTION:
            injection = cls.injectionTimeS(intervals)
            if injection is None:
                raise ValueError("The series has no injection time; pick another time zero")
            return float(injection)
        if mode == TIME_MANUAL:
            return first + float(injectionOffsetS or 0.0)
        return first

    @staticmethod
    def summedVolume(sequence):
        nodeID = sequence.GetAttribute(PREFIX + "SummedVolumeID")
        node = slicer.mrmlScene.GetNodeByID(nodeID) if nodeID else None
        return node if node is not None and node.IsA("vtkMRMLScalarVolumeNode") else None

    @staticmethod
    def frameArray(sequence, index):
        return slicer.util.arrayFromVolume(sequence.GetNthDataNode(index))

    @staticmethod
    def _geometryKey(node):
        matrix = vtk.vtkMatrix4x4()
        node.GetIJKToRASMatrix(matrix)
        return (tuple(node.GetImageData().GetDimensions()),
                tuple(round(matrix.GetElement(r, c), 6) for r in range(3) for c in range(4)))

    @staticmethod
    def helperVolume(name, source):
        """A hidden volume (not saved with the scene) sharing the voxels and geometry of source."""
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", name)
        node.SetHideFromEditors(True)
        node.SetSaveWithScene(False)
        node.SetAttribute(HELPER_ATTRIBUTE, "1")
        node.SetAndObserveImageData(source.GetImageData())
        matrix = vtk.vtkMatrix4x4()
        source.GetIJKToRASMatrix(matrix)
        node.SetIJKToRASMatrix(matrix)
        return node

    # --- segments ------------------------------------------------------------------------------
    @staticmethod
    def segmentIds(segmentation):
        ids = vtk.vtkStringArray()
        segmentation.GetSegmentation().GetSegmentIDs(ids)
        return [ids.GetValue(i) for i in range(ids.GetNumberOfValues())]

    @classmethod
    def segmentInfo(cls, segmentation):
        """[(segment ID, name, '#rrggbb')] of a segmentation."""
        out = []
        for segmentId in cls.segmentIds(segmentation):
            segment = segmentation.GetSegmentation().GetSegment(segmentId)
            color = "#" + "".join(f"{int(round(max(0.0, min(1.0, c)) * 255)):02x}" for c in segment.GetColor())
            out.append((segmentId, segment.GetName(), color))
        return out

    def segmentIndexes(self, segmentation, referenceVolume, segmentIds=None):
        """{segment ID: flat voxel indexes} of the segments on the grid of referenceVolume."""
        out = {}
        labelNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "DynamicPETModeling mask")
        labelNode.SetHideFromEditors(True)
        try:
            segmentationsLogic = slicer.modules.segmentations.logic()
            for segmentId in segmentIds or self.segmentIds(segmentation):
                ids = vtk.vtkStringArray()
                ids.InsertNextValue(segmentId)
                if not segmentationsLogic.ExportSegmentsToLabelmapNode(segmentation, ids, labelNode, referenceVolume):
                    raise RuntimeError(f"Could not get segment {segmentId} on the PET grid")
                mask = slicer.util.arrayFromVolume(labelNode)
                out[segmentId] = np.flatnonzero(mask.ravel() > 0) if mask is not None else np.array([], int)
        finally:
            slicer.mrmlScene.RemoveNode(labelNode)
        return out

    def segmentCurves(self, sequence, segmentation, segmentIds=None, progress=None):
        """{segment ID: frame means} (NaN where a segment has no voxel) and {segment ID: voxel count}. Frames with
        another grid get the segments again on their own grid. progress(frames done, frames) returning False stops
        it: CurvesStopped (curves missing their last frames are not returned)."""
        count = sequence.GetNumberOfDataNodes()
        segmentIds = list(segmentIds or self.segmentIds(segmentation))
        self.lastIndexes = None         # the segments on the first frame's grid (the summed image's: mouse names)
        curves = {s: np.full(count, np.nan) for s in segmentIds}
        voxels = {s: 0 for s in segmentIds}
        cache = {}
        for f in range(count):
            node = sequence.GetNthDataNode(f)
            key = self._geometryKey(node)
            if key not in cache:
                helper = self.helperVolume("DynamicPETModeling geometry", node)
                try:
                    cache[key] = self.segmentIndexes(segmentation, helper, segmentIds)
                finally:
                    slicer.mrmlScene.RemoveNode(helper)
                if f == 0:
                    self.lastIndexes = cache[key]
            flat = slicer.util.arrayFromVolume(node).ravel()
            for segmentId, indexes in cache[key].items():
                if indexes.size:
                    curves[segmentId][f] = float(np.mean(flat[indexes]))
                    voxels[segmentId] = max(voxels[segmentId], int(indexes.size))
            if progress is not None and progress(f + 1, count) is False and f + 1 < count:
                raise CurvesStopped(f"Stopped after {f + 1} of {count} frames")
        return curves, voxels

    def prepare(self, sequence, segmentation, timeZero=TIME_FIRST_FRAME, injectionOffsetS=0.0, segmentIds=None,
                progress=None, curves=None):
        """Analysis of a series and a segmentation (TACs of its segments; pass curves {ID: frame means} to skip
        reading them again)."""
        if not self.isDynamicSequence(sequence):
            raise ValueError("Pick a dynamic PET sequence with at least two frames")
        if segmentation is None:
            raise ValueError("Pick a segmentation")
        intervals = self.intervals(sequence)
        zero = self.timeZeroS(intervals, timeZero, injectionOffsetS)
        frames = kin.Frames.fromIntervals(intervals, zero)
        voxels, indexes = {}, None
        if curves is None:
            curves, voxels = self.segmentCurves(sequence, segmentation, segmentIds, progress)
            indexes = self.lastIndexes
        segments = {}
        for segmentId, name, color in self.segmentInfo(segmentation):
            if segmentId in curves:
                segments[segmentId] = {"name": name, "color": color, "values": np.asarray(curves[segmentId]),
                                       "voxels": voxels.get(segmentId)}
        return Analysis(sequence, segmentation, intervals, zero, frames, self.units(sequence), segments, indexes)

    def withTimeZero(self, analysis, timeZero=TIME_FIRST_FRAME, injectionOffsetS=0.0):
        """The same analysis with another time zero (the TACs are kept)."""
        zero = self.timeZeroS(analysis.intervals, timeZero, injectionOffsetS)
        return Analysis(analysis.sequence, analysis.segmentation, analysis.intervals, zero,
                        kin.Frames.fromIntervals(analysis.intervals, zero), analysis.units, analysis.segments,
                        analysis.indexes)

    # --- inputs --------------------------------------------------------------------------------
    @staticmethod
    def readPlasmaCsv(path, timeUnit="s"):
        """(times in minutes from time zero, values) of a plasma curve file (time, value columns)."""
        with open(path, encoding="utf-8-sig") as stream:
            return kin.readCurveCsv(stream.read(), timeUnit)

    @staticmethod
    def inputs(analysis, modelKey, referenceId=None, plasma=None):
        """(inputFunction, reference, blood) for kinetics.fit: plasma models take the plasma curve ((times min,
        values), from readPlasmaCsv) when given, else the reference segment as an image-derived input; the blood
        segment, when there is one, is also the whole blood of vB. Reference models take the reference segment."""
        spec = kin.model(modelKey)
        frames = analysis.frames
        segment = None
        if referenceId is not None:
            values = analysis.curve(referenceId)
            if not np.all(np.isfinite(values[frames.valid])):
                raise ValueError(f"Segment '{analysis.name(referenceId)}' is empty (no voxel on the PET grid)")
            segment = kin.FrameInput(frames, values)
        if spec.inputKind == "plasma":
            if plasma is not None:
                times, values = plasma
                return kin.SampledInput(frames, times, values), None, (segment.values if segment else None)
            if segment is None:
                raise ValueError(f"{spec.title} needs a blood pool segment or a plasma curve")
            return segment, None, None
        if segment is None:
            raise ValueError(f"{spec.title} needs a reference segment")
        return None, segment, None

    # --- fits ----------------------------------------------------------------------------------
    def srtm2K2ref(self, analysis, referenceId, options=None, segmentIds=None):
        """(k2', count): the reference's k2' for SRTM2, the median (weighted by the voxels) of the SRTM fits of the
        segments (but the reference) that fit well and are not at a bound (kinetics.srtm2K2ref). Raises when no
        fit qualifies."""
        opts = dict(options or {})
        opts["parameters"] = None
        opts["k2ref"] = None
        key = (id(analysis), referenceId, opts.get("weighting"), tuple(segmentIds or ()))
        cached = getattr(self, "_k2refCache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        results = self.fitSegments(analysis, "SRTM", referenceId, opts, segmentIds=segmentIds, autoK2ref=False)
        ids = list(results)
        voxels = [float(analysis.segments.get(s, {}).get("voxels") or 1) for s in ids]
        value, used = kin.srtm2K2ref([results[s] for s in ids], voxels, withCount=True)
        if value is None:
            raise ValueError("No segment has a good SRTM fit to take the reference's k2' from: give k2' by hand")
        self._k2refCache = (key, (value, used))
        return value, used

    def _withK2ref(self, analysis, modelKey, referenceId, options):
        """The options, for SRTM2 without k2ref with the automatic k2' (srtm2K2ref)."""
        if modelKey != "SRTM2" or (options or {}).get("k2ref"):
            return options
        value, used = self.srtm2K2ref(analysis, referenceId, options)
        self.lastK2ref = (value, used)
        opts = dict(options or {})
        opts["k2ref"] = value
        return opts

    def fitSegment(self, analysis, modelKey, targetId, referenceId=None, options=None, plasma=None):
        """kinetics.fit of one segment (see kinetics.fit for the result)."""
        options = self._withK2ref(analysis, modelKey, referenceId, options)
        inputFunction, reference, blood = self.inputs(analysis, modelKey, referenceId, plasma)
        tissue = analysis.curve(targetId)
        if not np.any(np.isfinite(tissue)):
            raise ValueError(f"Segment '{analysis.name(targetId)}' is empty (no voxel on the PET grid)")
        return kin.fit(modelKey, analysis.frames, tissue, inputFunction, reference, blood, options)

    def fitSegments(self, analysis, modelKey, referenceId=None, options=None, plasma=None, segmentIds=None,
                    progress=None, autoK2ref=True):
        """{segment ID: result} of every segment (but the reference) or of segmentIds; a segment that cannot be
        fitted gets {"error": text}."""
        if autoK2ref:
            options = self._withK2ref(analysis, modelKey, referenceId, options)
        inputFunction, reference, blood = self.inputs(analysis, modelKey, referenceId, plasma)
        ids = [s for s in (segmentIds or analysis.segments) if s != referenceId]
        results = {}
        for i, segmentId in enumerate(ids):
            tissue = analysis.curve(segmentId)
            try:
                if not np.any(np.isfinite(tissue)):
                    raise ValueError("empty segment")
                results[segmentId] = kin.fit(modelKey, analysis.frames, tissue, inputFunction, reference, blood,
                                             options)
            except Exception as error:
                logging.warning(f"Dynamic PET Modeling: {analysis.name(segmentId)}: {error}")
                results[segmentId] = {"model": modelKey, "error": str(error), "values": {}, "metrics": {},
                                      "warnings": [str(error)]}
            if progress is not None and progress(i + 1, len(ids), analysis.name(segmentId)) is False:
                break
        return results

    # --- outputs -------------------------------------------------------------------------------
    @staticmethod
    def resultRows(analysis, results):
        return [(analysis.name(s), r, (analysis.segments.get(s, {}).get("voxels") or "",)) for s, r in results.items()]

    @staticmethod
    def tableBaseName(sequence):
        """Short name of a series' tables: the volume part of the sequence name ('dynamic Bq/ml'), without the series
        (case) name in front of it, so the saved file names stay short (Slicer cuts names over 50 characters and adds
        a code)."""
        name = sequence.GetName() if sequence is not None else ""
        index = name.find(" dynamic ")
        return name[index + 1:] if index >= 0 else name

    @staticmethod
    def seriesTable(sequence, name):
        """The table node named name made for this series, else None (a table of another series with the same short
        name is not it)."""
        for node in slicer.util.getNodesByClass("vtkMRMLTableNode"):
            if node.GetName() == name and node.GetAttribute(KM_PREFIX + "Sequence") == sequence.GetID():
                return node
        return None

    @staticmethod
    def _newTable(name):
        scene = slicer.mrmlScene
        return scene.AddNewNodeByClass("vtkMRMLTableNode",
                                       scene.GenerateUniqueName(name) if scene.GetFirstNodeByName(name) else name)

    def resultsTable(self, analysis, results, modelKey, name=None, tableNode=None):
        """A table node of the results (one row per segment): region, voxels, the model's values, the fit metrics.
        Named '<volume> <model>' ('dynamic Bq/ml SRTM2') by default."""
        name = name or f"{self.tableBaseName(analysis.sequence)} {modelKey}"
        if tableNode is None:
            tableNode = self._newTable(name)
        table = tableNode.GetTable()
        table.Initialize()
        columns = kin.resultColumns(modelKey)
        region = vtk.vtkStringArray()
        region.SetName("Region")
        voxelColumn = vtk.vtkIntArray()
        voxelColumn.SetName("Voxels")
        arrays = []
        for column in columns:
            array = vtk.vtkDoubleArray()
            array.SetName(kin.columnTitle(column))
            arrays.append(array)
        warnings = vtk.vtkStringArray()
        warnings.SetName("Warnings")
        for segmentId, result in results.items():
            region.InsertNextValue(analysis.name(segmentId))
            voxelColumn.InsertNextValue(int(analysis.segments.get(segmentId, {}).get("voxels") or 0))
            for array, value in zip(arrays, kin.resultRow(result)):
                array.InsertNextValue(float("nan") if value is None else float(value))
            warnings.InsertNextValue("; ".join(result.get("warnings") or []))
        for array in [region, voxelColumn] + arrays + [warnings]:
            table.AddColumn(array)
        tableNode.SetAttribute(KM_PREFIX + "Model", modelKey)
        tableNode.SetAttribute(KM_PREFIX + "Sequence", analysis.sequence.GetID())
        tableNode.SetAttribute(KM_PREFIX + "TimeZeroS", f"{analysis.timeZeroS:.6g}")
        tableNode.Modified()
        return tableNode

    def tacTable(self, analysis, results=None, modelKey=None, name=None, tableNode=None):
        """A table node of the TACs (one row per frame): start, end, middle (min from time zero), every segment's
        mean and, with results, the fitted curves (saved with the scene, as the CSV export's _TACs.csv)."""
        name = name or f"{self.tableBaseName(analysis.sequence)} {modelKey + ' ' if modelKey else ''}TACs"
        if tableNode is None:
            tableNode = self._newTable(name)
        table = tableNode.GetTable()
        table.Initialize()
        frames = analysis.frames
        suffix = f" ({analysis.units})" if analysis.units else ""
        columns = [("Start (min)", frames.rawStart), ("End (min)", frames.rawEnd), ("Mid (min)", frames.mid)]
        columns += [(seg["name"] + suffix, seg["values"]) for seg in analysis.segments.values()]
        for segmentId, result in (results or {}).items():
            if result.get("fitted") is not None:
                columns.append((f"{analysis.name(segmentId)} fit ({modelKey}){suffix}", result["fitted"]))
        for title, values in columns:
            array = vtk.vtkDoubleArray()
            array.SetName(title)
            for value in values:
                array.InsertNextValue(float(value))
            table.AddColumn(array)
        tableNode.SetAttribute(KM_PREFIX + "Sequence", analysis.sequence.GetID())
        tableNode.SetAttribute(KM_PREFIX + "TimeZeroS", f"{analysis.timeZeroS:.6g}")
        if modelKey:
            tableNode.SetAttribute(KM_PREFIX + "Model", modelKey)
        tableNode.Modified()
        return tableNode

    def exportCsv(self, path, analysis, results, modelKey, tacs=True):
        """Results as CSV at path; with tacs, the TACs (and the fitted curves) next to it as <name>_TACs.csv.
        Returns the paths written."""
        with open(path, "w", encoding="utf-8", newline="") as stream:
            stream.write(kin.resultsCsv(self.resultRows(analysis, results), modelKey, extraColumns=("Voxels",)))
        written = [path]
        if tacs:
            curves = {seg["name"]: seg["values"] for seg in analysis.segments.values()}
            for segmentId, result in results.items():
                if result.get("fitted") is not None:
                    curves[f"{analysis.name(segmentId)} fit ({modelKey})"] = result["fitted"]
            tacPath = os.path.splitext(path)[0] + "_TACs.csv"
            with open(tacPath, "w", encoding="utf-8", newline="") as stream:
                stream.write(kin.tacCsv(analysis.frames, curves, analysis.units))
            written.append(tacPath)
        return written

    # --- parametric maps -----------------------------------------------------------------------
    def mapMask(self, analysis, thresholdPercent=DEFAULT_MAP_THRESHOLD, insideSegments=False, brainMask=None):
        """Flat voxel indexes of the parametric maps: voxels whose duration weighted mean activity is at least
        thresholdPercent % of its 99.9th percentile (optionally only inside the segments, and only inside
        brainMask, a volume node that is non-zero in the brain, on any grid)."""
        sequence, frames = analysis.sequence, analysis.frames
        total = None
        for f in range(sequence.GetNumberOfDataNodes()):
            if not frames.valid[f]:
                continue
            array = self.frameArray(sequence, f).astype(np.float32).ravel()
            total = array * frames.duration[f] if total is None else total + array * frames.duration[f]
        mean = total / float(frames.duration.sum())
        sample = mean[::max(1, mean.size // 400000)]
        upper = float(np.percentile(sample[np.isfinite(sample)], AUTO_PERCENTILE)) if sample.size else 0.0
        keep = np.isfinite(mean) & (mean >= upper * float(thresholdPercent) / 100.0) & (mean > 0)
        if insideSegments:
            first = sequence.GetNthDataNode(0)
            helper = self.helperVolume("DynamicPETModeling geometry", first)
            try:
                inside = np.zeros(mean.size, dtype=bool)
                for indexes in self.segmentIndexes(analysis.segmentation, helper).values():
                    inside[indexes] = True
            finally:
                slicer.mrmlScene.RemoveNode(helper)
            keep &= inside
        if brainMask is not None:
            first = sequence.GetNthDataNode(0)
            shape = slicer.util.arrayFromVolume(first).shape
            keep &= kin.maskOnGrid(slicer.util.arrayFromVolume(brainMask), self._ijkToRas(brainMask), shape,
                                   self._ijkToRas(first)).ravel()
        return np.flatnonzero(keep)

    @staticmethod
    def _ijkToRas(volume):
        matrix = vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(matrix)
        return np.array([[matrix.GetElement(r, c) for c in range(4)] for r in range(4)])

    def parametricMaps(self, analysis, modelKey, referenceId=None, options=None, plasma=None,
                       thresholdPercent=DEFAULT_MAP_THRESHOLD, insideSegments=False, progress=None, names=None,
                       brainMask=None, settings=None):
        """Voxel-wise maps of a model (kinetics.VOXEL_MAPS) as new volumes on the grid of the first frame:
        {map name: volume node}. Every frame must have the grid of the first one. brainMask: voxels outside it
        are 0 (see mapMask). settings: the panel's fit settings (fitState), kept on the maps as JSON
        (DynamicPET.Modeling.FitState, with the mask settings and the t* used) so that another module can tell
        which settings made them (the Neuro workflow's Compare step); the segmentation and the reference's k2' used
        are kept too."""
        if modelKey not in kin.VOXEL_MAPS:
            raise ValueError(f"{kin.model(modelKey).title} has no voxel-wise version")
        options = self._withK2ref(analysis, modelKey, referenceId, options)
        sequence = analysis.sequence
        first = sequence.GetNthDataNode(0)
        key = self._geometryKey(first)
        if any(self._geometryKey(sequence.GetNthDataNode(f)) != key for f in range(sequence.GetNumberOfDataNodes())):
            raise ValueError("The frames do not share one grid; resample or harden them first")
        inputFunction, reference, blood = self.inputs(analysis, modelKey, referenceId, plasma)
        indexes = self.mapMask(analysis, thresholdPercent, insideSegments, brainMask)
        shape = slicer.util.arrayFromVolume(first).shape
        arrays = [self.frameArray(sequence, f).ravel() for f in range(sequence.GetNumberOfDataNodes())]
        outputs = {name: np.zeros(int(np.prod(shape)), dtype=np.float32) for name in kin.VOXEL_MAPS[modelKey]}
        chunks = max(1, int(math.ceil(indexes.size / float(MAP_CHUNK))))
        for c in range(chunks):
            part = indexes[c * MAP_CHUNK:(c + 1) * MAP_CHUNK]
            data = np.stack([a[part] for a in arrays]).astype(float)
            values = kin.parametricMaps(modelKey, analysis.frames, data, inputFunction, reference, blood, options)
            for name, array in values.items():
                outputs[name][part] = array
            if progress is not None and progress(c + 1, chunks) is False:
                return {}
        nodes = {}
        matrix = vtk.vtkMatrix4x4()
        first.GetIJKToRASMatrix(matrix)
        for name, flat in outputs.items():
            nodeName = (names or {}).get(name) or f"{sequence.GetName()} {modelKey} {name}"
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", slicer.mrmlScene.GenerateUniqueName(
                nodeName))
            slicer.util.updateVolumeFromArray(node, flat.reshape(shape))
            node.SetIJKToRASMatrix(matrix)
            node.SetAttribute(KM_PREFIX + "Model", modelKey)
            node.SetAttribute(KM_PREFIX + "Map", name)
            node.SetAttribute(KM_PREFIX + "Sequence", sequence.GetID())
            node.SetAttribute(KM_PREFIX + "TimeZeroS", f"{analysis.timeZeroS:.6g}")
            if referenceId is not None:
                node.SetAttribute(KM_PREFIX + "Reference", analysis.name(referenceId))
            opts = options or {}
            if kin.model(modelKey).method == "graphical":
                node.SetAttribute(KM_PREFIX + "TStarMin", f"{float(opts.get('tStar', kin.DEFAULT_TSTAR_MIN)):g}")
            if opts.get("k2ref"):
                node.SetAttribute(KM_PREFIX + "K2ref", f"{float(opts['k2ref']):.6g}")
            if analysis.segmentation is not None:
                node.SetAttribute(KM_PREFIX + "Segmentation", analysis.segmentation.GetID())
            if settings is not None:
                state = dict(settings, mapThreshold=float(thresholdPercent), inside=bool(insideSegments),
                             brainMask=brainMask is not None, clip=bool(opts.get("clipNegative", True)))
                if kin.model(modelKey).method == "graphical":
                    state["tStar"], state["autoTStar"] = float(opts.get("tStar", kin.DEFAULT_TSTAR_MIN)), False
                node.SetAttribute(KM_PREFIX + "FitState", json.dumps(state))
            node.CreateDefaultDisplayNodes()
            display = node.GetDisplayNode()
            display.SetAndObserveColorNodeID(colormaps.colorNodeForLabel(MAP_COLORMAP).GetID())
            values = flat[indexes] if indexes.size else flat
            low, high = (np.percentile(values, [1, 99]) if values.size else (0.0, 1.0))
            display.AutoWindowLevelOff()
            display.SetWindowLevelMinMax(float(min(0.0, low)), float(high if high > low else low + 1.0))
            nodes[name] = node
        return nodes


# ---------------------------------------------------------------------------
# Session: layout, views and the curve / results dock
# ---------------------------------------------------------------------------
def _percentile(array):
    sample = array.ravel()
    sample = sample[::4] if sample.size > 400000 else sample
    sample = sample[np.isfinite(sample)]
    return float(np.percentile(sample, AUTO_PERCENTILE)) if sample.size else 1.0


class ModelingSession:
    """The modelling layout of one series: the summed image (or the middle frame) with the target and reference
    segments in the large view, the frames in the grid, the TAC plot and the results table in a dock."""

    def __init__(self, sequence, maxViews=64, orientation=DEFAULT_ORIENTATION, frameColor=FRAME_COLORMAP,
                 summedColor=SUMMED_COLORMAP, frameWindows=False):
        self.sequence = sequence
        self.maxViews = maxViews
        self.orientation = orientation
        self.frameColor = frameColor
        self.summedColor = summedColor
        self.frameWindows = frameWindows
        self.intervals = []
        self.viewFrames = []
        self.frameVolumes = []
        self.mainVolume = None
        self.mainText = ""
        self.mapVolume = None
        self.overlays = {}
        self.observers = []
        self.annotatedViews = []
        self.previousLayout = None
        self.dock = None
        self.plot = None
        self.table = None
        self.graphicalRadio = None
        self.tacRadio = None
        self.onRowClicked = None
        self.segmentation = None
        self.segmentState = None        # (display node, view IDs, {segment ID: visible}, fill opacity, visibility)
        self.segmentsVisible = True
        self.hoverText = None           # callback(ras) -> text named at the mouse in the large view
        self.hoverActor = None          # (slice view, renderer, text actor) at the bottom of the large view
        self.hoverObserver = None       # (crosshair node, tag)
        self.uppers = []
        self.marker = None              # (crosshair node, its mode, its thickness) while the marker is shown
        self._markerClick = 0

    # --- open / close ----------------------------------------------------------------------------
    def open(self):
        from DynamicPETEditor import DynamicPETEditorLogic
        self.intervals = DynamicPETEditorLogic.frameIntervals(self.sequence)
        self.viewFrames = DynamicPETEditorLogic.shownFrames(len(self.intervals), self.maxViews)
        arrays = [slicer.util.arrayFromVolume(self.sequence.GetNthDataNode(i)) for i in self.viewFrames]
        self.uppers = [_percentile(a) for a in arrays]
        self._makeVolumes()
        self._setLayout()
        self._makeDock()
        self._setupViews()

    def close(self):
        self._removeMarker()
        self._stopHover()
        self.setSegmentation(None)
        for node, tag in self.observers:
            node.RemoveObserver(tag)
        self.observers = []
        for sliceView, renderer, actor in self.overlays.values():
            renderer.RemoveActor2D(actor)
            sliceView.scheduleRender()
        self.overlays = {}
        for sliceView in self.annotatedViews:
            sliceView.cornerAnnotation().SetVisibility(True)
            sliceView.scheduleRender()
        self.annotatedViews = []
        layoutManager = slicer.app.layoutManager()
        if layoutManager.layout == LAYOUT_ID:
            self._link(False)
        if self.dock is not None:
            slicer.util.mainWindow().removeDockWidget(self.dock)
            self.dock.deleteLater()
            self.dock = self.plot = self.table = None
        if self.previousLayout is not None and layoutManager.layout == LAYOUT_ID:
            layoutManager.setLayout(self.previousLayout)
        for node in self.frameVolumes + [self.mainVolume]:
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        self.frameVolumes, self.mainVolume = [], None

    # --- volumes --------------------------------------------------------------------------------
    def _makeVolumes(self):
        for index in self.viewFrames:
            volume = DynamicPETModelingLogic.helperVolume(f"{self.sequence.GetName()} KM view F{index + 1}",
                                                          self.sequence.GetNthDataNode(index))
            volume.CreateDefaultDisplayNodes()
            volume.GetDisplayNode().SetInterpolate(True)
            self.frameVolumes.append(volume)
        summed = DynamicPETModelingLogic.summedVolume(self.sequence)
        if summed is not None:
            source, self.mainText = summed, "Summed"
        else:
            middle = len(self.intervals) // 2
            source = self.sequence.GetNthDataNode(middle)
            self.mainText = f"Middle frame {dynamicviews.frameLabel(self.intervals[middle])}"
        self.mainVolume = DynamicPETModelingLogic.helperVolume(f"{self.sequence.GetName()} KM main", source)
        self.mainVolume.CreateDefaultDisplayNodes()
        display = self.mainVolume.GetDisplayNode()
        display.SetInterpolate(True)
        display.AutoWindowLevelOff()
        display.SetWindowLevelMinMax(0.0, _percentile(slicer.util.arrayFromVolume(self.mainVolume)))
        self.setColors(self.frameColor, self.summedColor)

    def setColors(self, frameColor=None, summedColor=None):
        if frameColor:
            self.frameColor = frameColor
        if summedColor:
            self.summedColor = summedColor
        frameID = colormaps.colorNodeForLabel(self.frameColor).GetID()
        for volume in self.frameVolumes:
            volume.GetDisplayNode().SetAndObserveColorNodeID(frameID)
        if self.mainVolume is not None:
            self.mainVolume.GetDisplayNode().SetAndObserveColorNodeID(
                colormaps.colorNodeForLabel(self.summedColor).GetID())
        self.applyFrameWindows()

    def setFrameWindows(self, perFrame):
        self.frameWindows = bool(perFrame)
        self.applyFrameWindows()

    def applyFrameWindows(self):
        common = max(self.uppers or [1.0])
        for volume, upper in zip(self.frameVolumes, self.uppers):
            display = volume.GetDisplayNode()
            display.AutoWindowLevelOff()
            display.SetWindowLevelMinMax(0.0, (upper if self.frameWindows else common) or 1.0)

    # --- layout and views -------------------------------------------------------------------------
    def _setLayout(self):
        layoutManager = slicer.app.layoutManager()
        layoutNode = layoutManager.layoutLogic().GetLayoutNode()
        xml = dynamicviews.layoutXml(len(self.viewFrames), mainShare=MAIN_SHARE, orientation=self.orientation,
                                     mainView=MAIN_VIEW, framePrefix=FRAME_VIEW_PREFIX, emptyPrefix=EMPTY_VIEW_PREFIX,
                                     viewGroup=VIEW_GROUP, mainLabel="S")
        current = layoutManager.layout
        if current != LAYOUT_ID:
            self.previousLayout = current
        if layoutNode.IsLayoutDescription(LAYOUT_ID):
            if current == LAYOUT_ID:
                layoutManager.setLayout(self.previousLayout or slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
            layoutNode.SetLayoutDescription(LAYOUT_ID, xml)
        else:
            layoutNode.AddLayoutDescription(LAYOUT_ID, xml)
        layoutManager.setLayout(LAYOUT_ID)
        slicer.app.processEvents()

    @staticmethod
    def _widget(name):
        return slicer.app.layoutManager().sliceWidget(name)

    def _frameWidgets(self):
        return [(self._widget(dynamicviews.frameViewName(v, FRAME_VIEW_PREFIX)), volume)
                for v, volume in enumerate(self.frameVolumes)]

    def _allWidgets(self):
        widgets = [self._widget(MAIN_VIEW)] + [w for w, _ in self._frameWidgets()]
        return [w for w in widgets if w is not None]

    def _link(self, linked):
        for widget in self._allWidgets():
            composite = widget.mrmlSliceCompositeNode()
            composite.SetLinkedControl(linked)
            composite.SetHotLinkedControl(linked)

    def mainSliceNodeID(self):
        widget = self._widget(MAIN_VIEW)
        return widget.mrmlSliceNode().GetID() if widget is not None else None

    def _setupViews(self):
        self._link(False)
        try:
            main = self._widget(MAIN_VIEW)
            if main is not None:
                self._addOverlay(MAIN_VIEW, main, 14)
                self.observers.append(guardViewVolumes(main, self._mainLayers))
            for v, (widget, volume) in enumerate(self._frameWidgets()):
                if widget is None:
                    continue
                widget.sliceController().setVisible(False)
                self._addOverlay(dynamicviews.frameViewName(v, FRAME_VIEW_PREFIX), widget, 10)
                self.observers.append(guardViewVolumes(widget, lambda volume=volume: (volume.GetID(), None, None)))
            for e in range(dynamicviews.emptyViewCount(len(self.frameVolumes))):
                widget = self._widget(dynamicviews.emptyViewName(e, EMPTY_VIEW_PREFIX))
                if widget is not None:
                    widget.sliceController().setVisible(False)
                    self.observers.append(guardViewVolumes(widget, lambda: (None, None, None)))
                    self.annotatedViews.append(widget.sliceView())
            self.annotatedViews += [w.sliceView() for w in self._allWidgets()]
            for sliceView in self.annotatedViews:
                sliceView.cornerAnnotation().SetVisibility(False)
            self.setOrientation(self.orientation, link=False)
        finally:
            self._link(True)
        self._updateOverlays()
        self._startHover()

    # --- the segment (and its values) at the mouse in the large view ----------------------------------------
    def _startHover(self):
        main = self._widget(MAIN_VIEW)
        crosshair = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
        if main is None or crosshair is None or self.hoverObserver is not None:
            return
        sliceView = main.sliceView()
        renderer = sliceView.renderWindow().GetRenderers().GetFirstRenderer()
        actor = vtk.vtkTextActor()
        prop = actor.GetTextProperty()
        prop.SetFontSize(13)
        prop.SetColor(1.0, 1.0, 0.6)
        prop.SetShadow(True)
        prop.SetJustificationToLeft()
        prop.SetVerticalJustificationToBottom()
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.GetPositionCoordinate().SetValue(0.03, 0.08)
        renderer.AddActor2D(actor)
        self.hoverActor = (sliceView, renderer, actor)
        tag = crosshair.AddObserver(slicer.vtkMRMLCrosshairNode.CursorPositionModifiedEvent, self._onCursorMoved)
        self.hoverObserver = (crosshair, tag)

    def _stopHover(self):
        if self.hoverObserver is not None:
            crosshair, tag = self.hoverObserver
            crosshair.RemoveObserver(tag)
            self.hoverObserver = None
        if self.hoverActor is not None:
            sliceView, renderer, actor = self.hoverActor
            renderer.RemoveActor2D(actor)
            sliceView.scheduleRender()
            self.hoverActor = None

    def _setHover(self, text):
        if self.hoverActor is None:
            return
        sliceView, _, actor = self.hoverActor
        if (actor.GetInput() or "") != text:
            actor.SetInput(text)
            sliceView.scheduleRender()

    def _onCursorMoved(self, crosshair, event=None):
        try:
            xyz = [0.0, 0.0, 0.0]
            sliceNode = crosshair.GetCursorPositionXYZ(xyz)
            if sliceNode is None or sliceNode.GetID() != self.mainSliceNodeID() or self.hoverText is None:
                self._setHover("")
                return
            ras = [0.0, 0.0, 0.0]
            crosshair.GetCursorPositionRAS(ras)
            self._setHover(self.hoverText(ras) or "")
        except Exception:
            logging.debug("Dynamic PET Modeling: mouse text failed", exc_info=True)

    def voxelAt(self, ras, volume=None):
        """(k, j, i) of the voxel of volume (default the summed image) at ras, None outside it."""
        volume = volume or self.mainVolume
        if volume is None:
            return None
        matrix = vtk.vtkMatrix4x4()
        volume.GetRASToIJKMatrix(matrix)
        i, j, k = (int(round(c)) for c in matrix.MultiplyPoint((ras[0], ras[1], ras[2], 1.0))[:3])
        dims = volume.GetImageData().GetDimensions() if volume.GetImageData() is not None else (0, 0, 0)
        if not (0 <= i < dims[0] and 0 <= j < dims[1] and 0 <= k < dims[2]):
            return None
        return k, j, i

    def _mainLayers(self):
        return (self.mainVolume.GetID() if self.mainVolume else None,
                self.mapVolume.GetID() if self.mapVolume is not None and slicer.mrmlScene.IsNodePresent(
                    self.mapVolume) else None, None)

    def setMapVolume(self, volume, opacity=1.0):
        """A parametric map over the summed image in the large view (None: none)."""
        self.mapVolume = volume
        main = self._widget(MAIN_VIEW)
        if main is not None:
            self._link(False)       # a linked view would pass the map on to the frame views
            try:
                composite = main.mrmlSliceCompositeNode()
                composite.SetForegroundVolumeID(volume.GetID() if volume is not None else None)
                composite.SetForegroundOpacity(opacity)
            finally:
                self._link(True)
        self._updateOverlays()

    def setOrientation(self, orientation, link=True):
        self.orientation = orientation
        if link:
            self._link(False)
        try:
            for widget in self._allWidgets():
                widget.mrmlSliceNode().SetOrientation(orientation)
                widget.sliceLogic().FitSliceToAll()
        finally:
            if link:
                self._link(True)

    def _addOverlay(self, name, widget, fontSize):
        sliceView = widget.sliceView()
        renderer = sliceView.renderWindow().GetRenderers().GetFirstRenderer()
        actor = vtk.vtkTextActor()
        prop = actor.GetTextProperty()
        prop.SetFontSize(fontSize)
        prop.SetColor(1.0, 1.0, 1.0)
        prop.SetShadow(True)
        prop.SetJustificationToLeft()
        prop.SetVerticalJustificationToTop()
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.GetPositionCoordinate().SetValue(0.03, 0.96)
        renderer.AddActor2D(actor)
        self.overlays[name] = (sliceView, renderer, actor)

    def _updateOverlays(self):
        for v, index in enumerate(self.viewFrames):
            overlay = self.overlays.get(dynamicviews.frameViewName(v, FRAME_VIEW_PREFIX))
            if overlay is not None:
                overlay[2].SetInput(dynamicviews.frameLabel(self.intervals[index]))
                overlay[0].scheduleRender()
        overlay = self.overlays.get(MAIN_VIEW)
        if overlay is not None:
            text = self.mainText
            if self.mapVolume is not None:
                text += f"\n{self.mapVolume.GetName()}"
            overlay[2].SetInput(text)
            overlay[0].scheduleRender()

    # --- segments in the large view -----------------------------------------------------------
    def setSegmentation(self, segmentation, shownIds=()):
        """Show the segments shownIds (target, reference) of the segmentation in the large view only; the
        segmentation's own view and segment visibility are restored on close or when another one is picked."""
        if self.segmentState is not None:
            display, viewIDs, visible, fill, wasVisible = self.segmentState
            if slicer.mrmlScene.IsNodePresent(display):
                display.RemoveAllViewNodeIDs()
                for viewID in viewIDs:
                    display.AddViewNodeID(viewID)
                for segmentId, shown in visible.items():
                    display.SetSegmentVisibility(segmentId, shown)
                display.SetOpacity2DFill(fill)
                display.SetVisibility(wasVisible)
            self.segmentState = None
        self.segmentation = segmentation
        if segmentation is None:
            return
        segmentation.CreateDefaultDisplayNodes()
        display = segmentation.GetDisplayNode()
        if display is None:
            return
        viewIDs = [display.GetNthViewNodeID(i) for i in range(display.GetNumberOfViewNodeIDs())]
        ids = DynamicPETModelingLogic.segmentIds(segmentation)
        self.segmentState = (display, viewIDs, {s: bool(display.GetSegmentVisibility(s)) for s in ids},
                             display.GetOpacity2DFill(), bool(display.GetVisibility()))
        display.SetVisibility(self.segmentsVisible)
        display.SetOpacity2DFill(SEGMENT_FILL_OPACITY)
        display.SetVisibility2DOutline(True)
        mainID = self.mainSliceNodeID()
        display.RemoveAllViewNodeIDs()
        if mainID:
            display.AddViewNodeID(mainID)
        self.showSegments(shownIds)

    def setSegmentsVisible(self, visible):
        """Show or hide the segments in the large view (the outlines; the names at the mouse stay)."""
        self.segmentsVisible = bool(visible)
        display = self.segmentation.GetDisplayNode() if self.segmentation is not None else None
        if display is not None:
            display.SetVisibility(self.segmentsVisible)

    def showSegments(self, shownIds):
        if self.segmentation is None or self.segmentation.GetDisplayNode() is None:
            return
        display = self.segmentation.GetDisplayNode()
        shown = {s for s in shownIds if s}
        for segmentId in DynamicPETModelingLogic.segmentIds(self.segmentation):
            display.SetSegmentVisibility(segmentId, segmentId in shown)

    def jumpToSegment(self, segmentId):
        """Move the views to the slice of the segment (its voxel nearest its centre of mass) and show a marker
        there for MARKER_SECONDS."""
        if not segmentId or self.segmentation is None or self.mainVolume is None:
            return
        mask = slicer.util.arrayFromSegmentBinaryLabelmap(self.segmentation, segmentId, self.mainVolume)
        voxel = dynamicviews.focusVoxel(mask) if mask is not None else None
        if voxel is None:
            return
        k, j, i = voxel
        ijkToRas = vtk.vtkMatrix4x4()
        self.mainVolume.GetIJKToRASMatrix(ijkToRas)
        ras = ijkToRas.MultiplyPoint((i, j, k, 1.0))[:3]
        self._link(False)
        try:
            for widget in self._allWidgets():
                widget.mrmlSliceNode().JumpSliceByOffsetting(*ras)
        finally:
            self._link(True)
        self._showMarker(ras)

    def _showMarker(self, ras):
        """Slicer's small crosshair (open in the middle, thin) at ras for MARKER_SECONDS, then the crosshair as it
        was."""
        crosshair = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
        if crosshair is None:
            return
        if self.marker is None:
            self.marker = (crosshair, crosshair.GetCrosshairMode(), crosshair.GetCrosshairThickness())
        crosshair.SetCrosshairThickness(slicer.vtkMRMLCrosshairNode.Fine)
        crosshair.SetCrosshairMode(slicer.vtkMRMLCrosshairNode.ShowSmallBasic)
        crosshair.SetCrosshairRAS(*ras)
        self._markerClick += 1
        click = self._markerClick
        qt.QTimer.singleShot(int(MARKER_SECONDS * 1000), lambda: self._removeMarker(click))

    def _removeMarker(self, click=None):
        """Put the crosshair back (only for the last click when given: a later click has its own MARKER_SECONDS)."""
        if self.marker is None or (click is not None and click != self._markerClick):
            return
        crosshair, mode, thickness = self.marker
        self.marker = None
        if slicer.mrmlScene.IsNodePresent(crosshair):
            crosshair.SetCrosshairMode(mode)
            crosshair.SetCrosshairThickness(thickness)

    # --- dock -------------------------------------------------------------------------------------
    def _makeDock(self):
        mainWindow = slicer.util.mainWindow()
        self.dock = qt.QDockWidget("Dynamic PET Modeling curves and results")
        self.dock.setObjectName("DynamicPETModelingDock")
        self.dock.setFeatures(qt.QDockWidget.DockWidgetMovable | qt.QDockWidget.DockWidgetFloatable)
        splitter = qt.QSplitter(qt.Qt.Horizontal)
        left = qt.QWidget()
        leftLayout = qt.QVBoxLayout(left)
        leftLayout.setContentsMargins(2, 2, 2, 2)
        toolbar = qt.QHBoxLayout()
        self.tacRadio = qt.QRadioButton("Time-activity curves")
        self.tacRadio.checked = True
        self.graphicalRadio = qt.QRadioButton("Patlak / Logan plot")
        self.graphicalRadio.enabled = False
        self.graphicalRadio.toolTip = "The linear plot of the target (Patlak / Logan methods, after a fit)"
        resetButton = qt.QToolButton()
        resetButton.text = "Reset zoom"
        resetButton.toolTip = "Wheel: zoom time, Ctrl + wheel: zoom values, double click: reset"
        toolbar.addWidget(self.tacRadio)
        toolbar.addWidget(self.graphicalRadio)
        toolbar.addStretch(1)
        toolbar.addWidget(resetButton)
        leftLayout.addLayout(toolbar)
        self.plot = TacPlot()
        leftLayout.addWidget(self.plot, 1)
        self.table = qt.QTableWidget()
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.table.toolTip = "Results of the fits; click a row to make that segment the target"
        self.table.verticalHeader().setVisible(False)
        self.sortTitle, self.sortDescending = None, False      # click a column header to sort, again to reverse
        self._tableData = None
        header = self.table.horizontalHeader()
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(False)
        header.toolTip = "Click a column to sort the rows by it (again for the reverse order)"
        header.connect("sectionClicked(int)", self._onHeaderClicked)
        splitter.addWidget(left)
        splitter.addWidget(self.table)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        self.dock.setWidget(splitter)
        self.tacRadio.connect("toggled(bool)", lambda checked: self.plot.showGraphical(not checked))
        resetButton.connect("clicked()", self.plot.resetZoom)
        self.table.connect("cellClicked(int,int)", self._onCellClicked)
        mainWindow.addDockWidget(qt.Qt.BottomDockWidgetArea, self.dock)
        height = max(220, int(mainWindow.height / 2))
        try:
            mainWindow.resizeDocks([self.dock], [height], qt.Qt.Vertical)
        except Exception:
            self.dock.setMinimumHeight(height)

    def _onCellClicked(self, row, column):
        item = self.table.item(row, 0)
        if item is None:
            return
        segmentId = item.data(qt.Qt.UserRole)
        if self.onRowClicked:
            self.onRowClicked(segmentId)
        try:
            self.jumpToSegment(segmentId)
        except Exception:
            logging.warning(f"Could not go to segment {segmentId}", exc_info=True)

    def _onHeaderClicked(self, column):
        if self._tableData is None:
            return
        header = self._tableData[0]
        if not 0 <= column < len(header):
            return
        if header[column] == self.sortTitle:
            self.sortDescending = not self.sortDescending
        else:
            self.sortTitle, self.sortDescending = header[column], False
        self.setTable(*self._tableData)

    def setTable(self, header, rows, boldRow=None):
        """rows: (segment ID, [texts], color, role). boldRow: segment ID of the target. The rows are shown in the
        order of the column picked in the header (by its title, so it holds when the model changes), else as given."""
        self._tableData = (header, rows, boldRow)
        sortColumn = header.index(self.sortTitle) if self.sortTitle in header else None
        if sortColumn is not None and rows:
            texts = [r[1][sortColumn] if sortColumn < len(r[1]) else "" for r in rows]
            rows = [rows[i] for i in kin.sortTexts(texts, self.sortDescending)]
        self.table.clear()
        self.table.setColumnCount(len(header))
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels(header)
        for r, (segmentId, texts, color, role) in enumerate(rows):
            for c, text in enumerate(texts):
                item = qt.QTableWidgetItem(text)
                if c == 0:
                    item.setData(qt.Qt.UserRole, segmentId)
                    pixmap = qt.QPixmap(10, 10)
                    pixmap.fill(qt.QColor(color))
                    item.setIcon(qt.QIcon(pixmap))
                else:
                    item.setTextAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
                if segmentId == boldRow or role:
                    font = item.font()
                    font.setBold(segmentId == boldRow)
                    font.setItalic(bool(role) and segmentId != boldRow)
                    item.setFont(font)
                self.table.setItem(r, c, item)
        horizontal = self.table.horizontalHeader()
        if sortColumn is not None:
            horizontal.setSortIndicatorShown(True)
            horizontal.setSortIndicator(sortColumn,
                                        qt.Qt.DescendingOrder if self.sortDescending else qt.Qt.AscendingOrder)
        else:
            horizontal.setSortIndicatorShown(False)
        self.table.resizeColumnsToContents()


# ---------------------------------------------------------------------------
# Widget
# ---------------------------------------------------------------------------
class DynamicPETModelingWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        addBanner(self)     # the PET4D banner at the top of the panel
        self.logic = DynamicPETModelingLogic()
        self.session = None
        self.analysis = None              # TACs of the segments (time zero applied)
        self.results = {}                 # {segment ID: result} of the current model and settings
        self.resultsModel = None
        self.observedSegmentation = None
        self.parameterRows = {}           # model key -> parameter list shown in the table
        self._updating = False
        self._computing = False           # reading the curves (the segmentation may convert representations)
        self._segmentsChanged = False
        self.segmentTimer = qt.QTimer()
        self.segmentTimer.setSingleShot(True)
        self.segmentTimer.setInterval(600)
        self.segmentTimer.connect("timeout()", self.onSegmentsEdited)

        # --- inputs
        inputBox = qt.QGroupBox("Inputs")
        form = qt.QFormLayout(inputBox)
        self.sequenceSelector = self._nodeSelector(["vtkMRMLSequenceNode"],
                                                   "Dynamic PET sequence (as loaded from DICOM: '<series> dynamic "
                                                   "Bq/ml')")
        form.addRow("Dynamic series:", self.sequenceSelector)
        self.segmentationSelector = self._nodeSelector(["vtkMRMLSegmentationNode"],
                                                       "Segmentation with the regions (target, reference / blood pool)")
        form.addRow("Segmentation:", self.segmentationSelector)
        self.targetCombo = qt.QComboBox()
        self.targetCombo.toolTip = "Segment shown and fitted by Preview (e.g. a region rich in receptors)"
        form.addRow("Target segment:", self.targetCombo)
        self.referenceLabel = qt.QLabel("Reference segment:")
        self.referenceCombo = qt.QComboBox()
        form.addRow(self.referenceLabel, self.referenceCombo)
        self.inputCombo = qt.QComboBox()
        self.inputCombo.addItem("Blood pool segment (image-derived)", INPUT_SEGMENT)
        self.inputCombo.addItem("Plasma curve from a file", INPUT_FILE)
        self.inputCombo.toolTip = ("Input function of the plasma input models: the mean of the blood pool segment "
                                   "(whole blood, no plasma correction), or a plasma curve read from a CSV file")
        self.inputLabel = qt.QLabel("Input function:")
        form.addRow(self.inputLabel, self.inputCombo)
        self.plasmaRow = qt.QWidget()
        plasmaLayout = qt.QHBoxLayout(self.plasmaRow)
        plasmaLayout.setContentsMargins(0, 0, 0, 0)
        self.plasmaPath = ctk.ctkPathLineEdit()
        self.plasmaPath.filters = ctk.ctkPathLineEdit.Files
        self.plasmaPath.nameFilters = ["CSV / text files (*.csv *.tsv *.txt)", "All files (*)"]
        self.plasmaPath.toolTip = ("Two columns: time, plasma activity (same units as the images); a header line is "
                                   "skipped. The times are from time zero (the time zero chosen below).")
        self.plasmaUnitCombo = qt.QComboBox()
        self.plasmaUnitCombo.addItem("s", "s")
        self.plasmaUnitCombo.addItem("min", "min")
        self.plasmaUnitCombo.toolTip = "Unit of the times in the file (a header naming min or s wins)"
        plasmaLayout.addWidget(self.plasmaPath, 1)
        plasmaLayout.addWidget(self.plasmaUnitCombo)
        self.plasmaFileLabel = qt.QLabel("Plasma file:")
        form.addRow(self.plasmaFileLabel, self.plasmaRow)
        timeRow = qt.QHBoxLayout()
        self.timeZeroCombo = qt.QComboBox()
        for key, title in TIME_ZEROS:
            self.timeZeroCombo.addItem(title, key)
        self.timeZeroCombo.toolTip = ("Time zero of the models (t = 0 of the curves): the start of the first frame "
                                      "(default), the injection time in the PET tags, or an injection time you enter "
                                      "in seconds from the start of the first frame (negative: before the image)")
        self.injectionSpin = qt.QDoubleSpinBox()
        self.injectionSpin.setRange(-36000.0, 36000.0)
        self.injectionSpin.decimals = 1
        self.injectionSpin.suffix = " s"
        self.injectionSpin.toolTip = "Injection time from the start of the first frame (negative: before the image)"
        timeRow.addWidget(self.timeZeroCombo, 1)
        timeRow.addWidget(self.injectionSpin)
        form.addRow("Time zero:", timeRow)
        self.infoLabel = qt.QLabel()
        self.infoLabel.wordWrap = True
        form.addRow(self.infoLabel)
        self.layout.addWidget(inputBox)

        # --- model
        modelBox = qt.QGroupBox("Model")
        modelForm = qt.QFormLayout(modelBox)
        self.modelCombo = qt.QComboBox()
        for key in kin.MODEL_ORDER:
            self.modelCombo.addItem(kin.MODELS[key].title, key)
        modelForm.addRow("Method:", self.modelCombo)
        self.modelDescription = qt.QLabel()
        self.modelDescription.wordWrap = True
        modelForm.addRow(self.modelDescription)
        self.weightingCombo = qt.QComboBox()
        for key, title in kin.WEIGHTINGS:
            self.weightingCombo.addItem(title, key)
        self.weightingCombo.toolTip = "Weights of the frames in the fit (default: the frame duration)"
        self.weightingLabel = qt.QLabel("Weighting:")
        modelForm.addRow(self.weightingLabel, self.weightingCombo)

        # parameters of the fitted models
        self.parameterTable = qt.QTableWidget()
        self.parameterTable.setColumnCount(5)
        self.parameterTable.setHorizontalHeaderLabels(["Parameter", "Initial", "Min", "Max", "Unit"])
        self.parameterTable.verticalHeader().setVisible(False)
        self.parameterTable.toolTip = ("Initial values and bounds of the fit. Untick a parameter to keep it fixed at "
                                       "its initial value (e.g. vB = 0, or the input delay, which is fixed at 0 "
                                       "unless ticked).")
        self.parameterTable.setMinimumHeight(150)
        self.parameterReset = qt.QPushButton("Default parameters")
        self.parameterBox = qt.QWidget()
        parameterLayout = qt.QVBoxLayout(self.parameterBox)
        parameterLayout.setContentsMargins(0, 0, 0, 0)
        parameterLayout.addWidget(self.parameterTable)
        parameterLayout.addWidget(self.parameterReset)
        modelForm.addRow(self.parameterBox)

        # graphical methods
        self.graphicalBox = qt.QWidget()
        graphicalForm = qt.QFormLayout(self.graphicalBox)
        graphicalForm.setContentsMargins(0, 0, 0, 0)
        tStarRow = qt.QHBoxLayout()
        self.tStarSpin = qt.QDoubleSpinBox()
        self.tStarSpin.setRange(0.0, 1000.0)
        self.tStarSpin.decimals = 1
        self.tStarSpin.suffix = " min"
        self.tStarSpin.value = kin.DEFAULT_TSTAR_MIN
        self.tStarSpin.toolTip = "The frames whose middle is at or after t* are used for the line"
        self.autoTStarCheck = qt.QCheckBox("Automatic")
        self.autoTStarCheck.toolTip = ("Earliest t* from which the line fits every point within the maximum error "
                                       "(the voxel-wise maps use the t* found for the target)")
        tStarRow.addWidget(self.tStarSpin, 1)
        tStarRow.addWidget(self.autoTStarCheck)
        graphicalForm.addRow("t*:", tStarRow)
        self.maxErrorSpin = qt.QDoubleSpinBox()
        self.maxErrorSpin.setRange(0.5, 50.0)
        self.maxErrorSpin.decimals = 1
        self.maxErrorSpin.suffix = " %"
        self.maxErrorSpin.value = kin.DEFAULT_MAX_ERROR
        graphicalForm.addRow("Max error (automatic t*):", self.maxErrorSpin)
        self.k2refSpin = qt.QDoubleSpinBox()
        self.k2refSpin.setRange(0.0, 5.0)
        self.k2refSpin.decimals = 4
        self.k2refSpin.singleStep = 0.01
        self.k2refSpin.suffix = " 1/min"
        self.k2refSpin.specialValueText = "not used"
        self.k2refSpin.toolTip = "k2' of the reference region (Logan 1996); 0: the term is left out"
        self.k2refLabel = qt.QLabel("Reference k2':")
        modelForm.addRow(self.graphicalBox)
        # the reference's k2' (Logan reference, SRTM2)
        self.k2refBox = qt.QWidget()
        k2refForm = qt.QFormLayout(self.k2refBox)
        k2refForm.setContentsMargins(0, 0, 0, 0)
        k2refForm.addRow(self.k2refLabel, self.k2refSpin)
        modelForm.addRow(self.k2refBox)

        # SUVR window
        self.windowBox = qt.QWidget()
        windowForm = qt.QHBoxLayout(self.windowBox)
        windowForm.setContentsMargins(0, 0, 0, 0)
        self.windowStartSpin = qt.QDoubleSpinBox()
        self.windowEndSpin = qt.QDoubleSpinBox()
        for spin in (self.windowStartSpin, self.windowEndSpin):
            spin.setRange(0.0, 10000.0)
            spin.decimals = 1
            spin.suffix = " min"
        windowForm.addWidget(qt.QLabel("Time window:"))
        windowForm.addWidget(self.windowStartSpin, 1)
        windowForm.addWidget(qt.QLabel("-"))
        windowForm.addWidget(self.windowEndSpin, 1)
        self.windowBox.toolTip = "Time window of the SUVR (min from time zero); default the last 30 min"
        modelForm.addRow(self.windowBox)

        buttons = qt.QHBoxLayout()
        self.previewButton = qt.QPushButton("Preview (target)")
        self.previewButton.toolTip = "Fit the target segment only and show its fitted curve"
        self.fitAllButton = qt.QPushButton("Fit all segments")
        self.fitAllButton.toolTip = "Fit every segment (but the reference) into the results table"
        buttons.addWidget(self.previewButton)
        buttons.addWidget(self.fitAllButton)
        modelForm.addRow(buttons)
        self.segmentsCheck = qt.QCheckBox("Show segments")
        self.segmentsCheck.checked = True
        self.segmentsCheck.toolTip = ("Segment outlines on the summed image (left). The segment under the mouse is "
                                      "named there with its results either way")
        self.showAllCheck = qt.QCheckBox("Show all fitted segments")
        self.showAllCheck.checked = False
        self.showAllCheck.toolTip = ("Show every segment that has a result (after Fit all segments) on the summed "
                                     "image, not only the target and the reference")
        segmentsRow = qt.QHBoxLayout()
        segmentsRow.addWidget(self.segmentsCheck)
        segmentsRow.addWidget(self.showAllCheck)
        segmentsRow.addStretch(1)
        modelForm.addRow(segmentsRow)
        self.allCurvesCheck = qt.QCheckBox("Show all segments in the curves")
        self.allCurvesCheck.checked = True
        self.allCurvesCheck.toolTip = ("Time-activity curves of every segment (faint) besides the target and the "
                                       "reference; off: only the target and the reference")
        modelForm.addRow(self.allCurvesCheck)
        exportRow = qt.QHBoxLayout()
        self.tableCheck = qt.QCheckBox("Results and TAC tables in the scene")
        self.tableCheck.checked = True
        self.tableCheck.toolTip = ("Fit all segments also makes (or updates) a table node of the results and one of "
                                   "the TACs with the fitted curves (saved with the scene), named by the volume and "
                                   "the model: 'dynamic Bq/ml SRTM2', 'dynamic Bq/ml SRTM2 TACs'")
        self.exportButton = qt.QPushButton("Export CSV...")
        self.exportButton.toolTip = "Save the results as CSV, and the curves next to it (<name>_TACs.csv)"
        exportRow.addWidget(self.tableCheck)
        exportRow.addStretch(1)
        exportRow.addWidget(self.exportButton)
        modelForm.addRow(exportRow)
        self.resultLabel = qt.QLabel()
        self.resultLabel.wordWrap = True
        modelForm.addRow(self.resultLabel)
        self.layout.addWidget(modelBox)

        # --- voxel-wise
        mapBox = ctk.ctkCollapsibleButton()
        mapBox.text = "Voxel-wise calculation"
        mapBox.collapsed = False
        mapForm = qt.QFormLayout(mapBox)
        self.mapThresholdSpin = qt.QDoubleSpinBox()
        self.mapThresholdSpin.setRange(0.0, 100.0)
        self.mapThresholdSpin.decimals = 1
        self.mapThresholdSpin.suffix = " %"
        self.mapThresholdSpin.value = DEFAULT_MAP_THRESHOLD
        self.mapThresholdSpin.toolTip = ("Voxels whose mean activity is below this % of the 99.9th percentile are "
                                         "left at 0. 0 % (default): every voxel with activity; a percentage of the "
                                         "maximum can drop low-uptake regions next to a hot one (cortex next to the "
                                         "striatum with fallypride)")
        mapForm.addRow("Background threshold:", self.mapThresholdSpin)
        self.insideCheck = qt.QCheckBox("Only inside the segments")
        mapForm.addRow(self.insideCheck)
        self.brainMaskCheck = qt.QCheckBox("Mask outside the brain")
        self.brainMaskCheck.checked = False     # follows the mask: on when one is picked, off without one
        self.brainMaskCheck.enabled = False
        self.brainMaskCheck.toolTip = ("Leave the voxels outside the brain mask at 0 (on when a brain mask is picked, "
                                       "e.g. the MNI template's)")
        self.brainMaskSelector = self._nodeSelector(["vtkMRMLScalarVolumeNode", "vtkMRMLLabelMapVolumeNode"],
                                                    "Volume that is non-zero in the brain (any grid in the same "
                                                    "space as the series, e.g. the MNI brain mask)")
        row = qt.QHBoxLayout()
        row.addWidget(self.brainMaskCheck)
        row.addWidget(self.brainMaskSelector, 1)
        mapForm.addRow(row)
        self.clipCheck = qt.QCheckBox("Clip negative values to 0")
        self.clipCheck.checked = True
        self.clipCheck.toolTip = ("Negative map values (noise in voxels with little uptake, e.g. BPnd < 0 or Ki < 0) "
                                  "are set to 0. The region fits are not changed.")
        mapForm.addRow(self.clipCheck)
        self.mapButton = qt.QPushButton("Compute parametric maps")
        mapForm.addRow(self.mapButton)
        self.mapLabel = qt.QLabel()
        self.mapLabel.wordWrap = True
        mapForm.addRow(self.mapLabel)
        self.layout.addWidget(mapBox)

        # --- view
        viewBox = ctk.ctkCollapsibleButton()
        viewBox.text = "View"
        viewBox.collapsed = True
        view = qt.QFormLayout(viewBox)
        self.orientationCombo = qt.QComboBox()
        for name in dynamicviews.ORIENTATIONS:
            self.orientationCombo.addItem(name)
        self.orientationCombo.setCurrentIndex(self.orientationCombo.findText(DEFAULT_ORIENTATION))
        view.addRow("Orientation:", self.orientationCombo)
        self.frameColorCombo = qt.QComboBox()
        self.summedColorCombo = qt.QComboBox()
        for combo, default in ((self.frameColorCombo, FRAME_COLORMAP), (self.summedColorCombo, SUMMED_COLORMAP)):
            for label in colormaps.LABELS:
                combo.addItem(label)
            combo.setCurrentIndex(max(0, combo.findText(default)))
        view.addRow("Frame colors:", self.frameColorCombo)
        view.addRow("Summed image colors:", self.summedColorCombo)
        self.frameWindowCheck = qt.QCheckBox("Each frame its own window (0 - 99.9th percentile)")
        view.addRow(self.frameWindowCheck)
        self.maxViewsSpin = qt.QSpinBox()
        self.maxViewsSpin.setRange(4, 100)
        self.maxViewsSpin.value = 64
        view.addRow("Frame views (max):", self.maxViewsSpin)
        closeRow = qt.QHBoxLayout()
        self.openButton = qt.QPushButton("Open layout")
        self.closeButton = qt.QPushButton("Close layout")
        closeRow.addWidget(self.openButton)
        closeRow.addWidget(self.closeButton)
        view.addRow(closeRow)
        self.layout.addWidget(viewBox)
        self.layout.addStretch(1)

        # --- connections
        self.sequenceSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onSequenceChanged)
        self.segmentationSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onSegmentationChanged)
        self.brainMaskSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onBrainMaskChanged)
        self.targetCombo.connect("currentIndexChanged(int)", self.onTargetChanged)
        self.referenceCombo.connect("currentIndexChanged(int)", self.onReferenceChanged)
        self.inputCombo.connect("currentIndexChanged(int)", self.onSettingsChanged)
        self.plasmaPath.connect("currentPathChanged(QString)", self.onSettingsChanged)
        self.plasmaUnitCombo.connect("currentIndexChanged(int)", self.onSettingsChanged)
        self.timeZeroCombo.connect("currentIndexChanged(int)", self.onTimeZeroChanged)
        self.injectionSpin.connect("valueChanged(double)", self.onTimeZeroChanged)
        self.modelCombo.connect("currentIndexChanged(int)", self.onModelChanged)
        self.weightingCombo.connect("currentIndexChanged(int)", self.onSettingsChanged)
        self.parameterTable.connect("itemChanged(QTableWidgetItem*)", self.onParameterEdited)
        self.parameterReset.connect("clicked()", self.onParameterReset)
        self.tStarSpin.connect("valueChanged(double)", self.onSettingsChanged)
        self.autoTStarCheck.connect("toggled(bool)", self.onSettingsChanged)
        self.maxErrorSpin.connect("valueChanged(double)", self.onSettingsChanged)
        self.k2refSpin.connect("valueChanged(double)", self.onSettingsChanged)
        self.windowStartSpin.connect("valueChanged(double)", self.onSettingsChanged)
        self.windowEndSpin.connect("valueChanged(double)", self.onSettingsChanged)
        self.previewButton.connect("clicked()", self.onPreview)
        self.fitAllButton.connect("clicked()", self.onFitAll)
        self.showAllCheck.connect("toggled(bool)", lambda on: self._showSegments())
        self.segmentsCheck.connect("toggled(bool)", self.onSegmentsVisibleToggled)
        self.allCurvesCheck.connect("toggled(bool)", lambda on: self._refreshPlot())
        self.exportButton.connect("clicked()", self.onExport)
        self.mapButton.connect("clicked()", self.onMaps)
        self.orientationCombo.connect("currentIndexChanged(int)", self.onOrientationChanged)
        self.frameColorCombo.connect("currentIndexChanged(int)", self.onColorsChanged)
        self.summedColorCombo.connect("currentIndexChanged(int)", self.onColorsChanged)
        self.frameWindowCheck.connect("toggled(bool)", self.onFrameWindowToggled)
        self.openButton.connect("clicked()", self.onOpen)
        self.closeButton.connect("clicked()", self.onClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.onSceneClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.NodeAboutToBeRemovedEvent, self.onNodeRemoved)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndImportEvent, self.onSceneImported)
        self.onModelChanged()
        self.onTimeZeroChanged()
        self._updateButtons()
        # a scene with a fit loaded before the panel was made: fitted again when the module (or a workflow) shows it
        self._restorePending = bool(self._savedFit()[0])

    @staticmethod
    def _nodeSelector(nodeTypes, toolTip):
        selector = slicer.qMRMLNodeComboBox()
        selector.nodeTypes = nodeTypes
        selector.noneEnabled = True
        selector.addEnabled = False
        selector.removeEnabled = False
        selector.renameEnabled = False
        selector.setMRMLScene(slicer.mrmlScene)
        selector.setCurrentNode(None)
        selector.toolTip = toolTip
        return selector

    # --- state ---------------------------------------------------------------------------------
    def modelKey(self):
        return self.modelCombo.currentData or kin.MODEL_ORDER[0]

    def onBrainMaskChanged(self, node=None):
        """'Mask outside the brain' is on when a mask is picked and off (greyed) without one."""
        picked = self.brainMaskSelector.currentNode() is not None
        self.brainMaskCheck.enabled = picked
        self.brainMaskCheck.checked = picked

    def brainMask(self):
        """The brain mask of the voxel-wise maps: the picked volume when 'Mask outside the brain' is on, else None."""
        return self.brainMaskSelector.currentNode() if self.brainMaskCheck.checked else None

    def targetId(self):
        return self.targetCombo.currentData

    def referenceId(self):
        return self.referenceCombo.currentData

    def usesPlasmaFile(self):
        return kin.model(self.modelKey()).inputKind == "plasma" and self.inputCombo.currentData == INPUT_FILE

    def options(self):
        key = self.modelKey()
        opts = kin.defaultOptions()
        opts["weighting"] = self.weightingCombo.currentData
        opts["parameters"] = self._parametersFromTable(key)
        opts["tStar"] = self.tStarSpin.value
        opts["autoTStar"] = self.autoTStarCheck.checked
        opts["maxError"] = self.maxErrorSpin.value
        opts["k2ref"] = self.k2refSpin.value or None
        if self.windowEndSpin.value > self.windowStartSpin.value:
            opts["window"] = (self.windowStartSpin.value, self.windowEndSpin.value)
        return opts

    def plasma(self):
        """(times min, values) of the plasma file, or None (blood pool segment). Raises on a bad file."""
        if not self.usesPlasmaFile():
            return None
        path = self.plasmaPath.currentPath
        if not path:
            raise ValueError("Pick the plasma curve file")
        return self.logic.readPlasmaCsv(path, self.plasmaUnitCombo.currentData)

    # --- inputs -----------------------------------------------------------------------------------
    def selectInputs(self):
        if self.sequenceSelector.currentNode() is None:
            nodes = [n for n in slicer.util.getNodesByClass("vtkMRMLSequenceNode")
                     if (n.GetAttribute(PREFIX + "Kind") == "dynamic" or n.GetAttribute(PREFIX + "FrameDurationS"))
                     and self.logic.isDynamicSequence(n)]
            if nodes:
                self.sequenceSelector.setCurrentNode(nodes[-1])
        if self.segmentationSelector.currentNode() is None:
            nodes = slicer.util.getNodesByClass("vtkMRMLSegmentationNode")
            if nodes:
                self.segmentationSelector.setCurrentNode(nodes[-1])

    def onSequenceChanged(self, node=None):
        self._invalidate(curves=True)
        sequence = self.sequenceSelector.currentNode()
        valid = sequence is not None and self.logic.isDynamicSequence(sequence)
        if valid:
            intervals = self.logic.intervals(sequence)
            injection = self.logic.injectionTimeS(intervals)
            try:
                self.timeZeroCombo.model().item(1).setEnabled(injection is not None)
            except Exception:
                pass
            if injection is None and self.timeZeroCombo.currentData == TIME_INJECTION:
                self.timeZeroCombo.setCurrentIndex(0)
            self._setDefaultWindow()
            self.onOpen()
        else:
            self.onClose()
        self._update()

    def onSegmentationChanged(self, node=None):
        if self.observedSegmentation is not None:
            for event, callback in self._segmentEvents():
                self.removeObserver(self.observedSegmentation.GetSegmentation(), event, callback)
            self.observedSegmentation = None
        segmentation = self.segmentationSelector.currentNode()
        if segmentation is not None:
            self.observedSegmentation = segmentation
            for event, callback in self._segmentEvents():
                self.addObserver(segmentation.GetSegmentation(), event, callback)
        self._fillSegmentCombos()
        self._invalidate(curves=True)
        if self.session is not None:
            self.session.setSegmentation(segmentation, self.shownSegmentIds())
        self._update()

    def _segmentEvents(self):
        """(event, callback): segment added / removed and painted (the source representation changed) need new
        curves; renamed / recolored (SegmentModified) only new names and colors."""
        out, seen = [], set()
        for name in ("SegmentAdded", "SegmentRemoved", "SourceRepresentationModified", "MasterRepresentationModified",
                     "SegmentModified"):
            event = getattr(slicer.vtkSegmentation, name, None)
            if event is None or event in seen:
                continue
            seen.add(event)
            out.append((event, self._onSegmentRenamed if name == "SegmentModified" else self._onSegmentEdited))
        return out

    def _onSegmentEdited(self, caller=None, event=None):
        if not self._computing:
            self._segmentsChanged = True
            self.segmentTimer.start()

    def _onSegmentRenamed(self, caller=None, event=None):
        if not self._computing:
            self.segmentTimer.start()

    def onSegmentsEdited(self):
        """Segments added, removed or painted: the combos and the curves are made again; renamed or recolored: the
        combos, the plot and the table."""
        self._fillSegmentCombos()
        if self._segmentsChanged or self.analysis is None:
            self._invalidate(curves=True)
        else:
            infos = {i: (n, c) for i, n, c in self.logic.segmentInfo(self.analysis.segmentation)}
            for segmentId, segment in self.analysis.segments.items():
                if segmentId in infos:
                    segment["name"], segment["color"] = infos[segmentId]
        self._segmentsChanged = False
        if self.session is not None:
            self._showSegments()
        self._update()

    def _fillSegmentCombos(self):
        segmentation = self.segmentationSelector.currentNode()
        target, reference = self.targetId(), self.referenceId()
        self._updating = True
        try:
            infos = self.logic.segmentInfo(segmentation) if segmentation is not None else []
            for combo in (self.targetCombo, self.referenceCombo):
                combo.clear()
                for segmentId, name, color in infos:
                    pixmap = qt.QPixmap(12, 12)
                    pixmap.fill(qt.QColor(color))
                    combo.addItem(qt.QIcon(pixmap), name, segmentId)
            ids = [i for i, _, _ in infos]
            names = {i: n.lower() for i, n, _ in infos}
            if target in ids:
                self.targetCombo.setCurrentIndex(ids.index(target))
            if reference in ids:
                self.referenceCombo.setCurrentIndex(ids.index(reference))
            elif len(ids) > 1:
                self.referenceCombo.setCurrentIndex(self._guessReference(ids, names))
            if self.targetCombo.currentData == self.referenceCombo.currentData and len(ids) > 1:
                self.targetCombo.setCurrentIndex(next(i for i, s in enumerate(ids)
                                                      if s != self.referenceCombo.currentData))
        finally:
            self._updating = False

    def _guessReference(self, ids, names):
        """The segment most likely to be the reference: by its name, for the kind of model."""
        plasma = kin.model(self.modelKey()).inputKind == "plasma"
        words = (("blood", "aort", "ventric", "lv", "carotid", "sinus", "atri", "heart")
                 if plasma else ("cerebell", "reference", "ref", "occipital", "pons", "white"))
        for i, segmentId in enumerate(ids):
            name = names[segmentId]
            if "except" not in name and any(word in name for word in words):     # not 'Brainstem (except pons)'
                return i
        return len(ids) - 1

    def onTargetChanged(self, index=None):
        if self._updating:
            return
        if self.session is not None:
            self._showSegments()
        self._refreshPlot()
        self._refreshTable()

    def onReferenceChanged(self, index=None):
        if self._updating:
            return
        self._invalidate()
        if self.session is not None:
            self._showSegments()
        self._update()

    def onTimeZeroChanged(self, *args):
        self.injectionSpin.enabled = self.timeZeroCombo.currentData == TIME_MANUAL
        if self.analysis is not None:
            try:
                self.analysis = self.logic.withTimeZero(self.analysis, self.timeZeroCombo.currentData,
                                                        self.injectionSpin.value)
            except ValueError as error:
                self.infoLabel.text = str(error)
        self._setDefaultWindow()
        self._invalidate()
        self._update()

    def onSettingsChanged(self, *args):
        self._invalidate()
        self._update()

    def onModelChanged(self, *args):
        key = self.modelKey()
        spec = kin.model(key)
        self.modelDescription.text = spec.description
        plasma = spec.inputKind == "plasma"
        self.referenceLabel.text = "Blood pool segment:" if plasma else "Reference segment:"
        self.referenceCombo.toolTip = (
            "Segment of the blood pool (image-derived input, e.g. the left ventricle, the aorta or a sinus); with "
            "a plasma file it is the whole blood of vB" if plasma else
            "Region without specific binding (e.g. the cerebellum for many receptor tracers)")
        self.inputLabel.visible = self.inputCombo.visible = plasma
        self.plasmaFileLabel.visible = self.plasmaRow.visible = plasma and self.inputCombo.currentData == INPUT_FILE
        fitted = spec.method in ("compartment", "srtm", "srtm2")
        self.parameterBox.visible = fitted
        self.weightingLabel.visible = self.weightingCombo.visible = spec.method != "ratio"
        self.graphicalBox.visible = spec.method == "graphical"
        self.k2refBox.visible = key in ("LoganRef", "SRTM2")
        self.k2refSpin.specialValueText = "automatic (median of SRTM fits)" if key == "SRTM2" else "not used"
        self.k2refSpin.toolTip = (
            "k2' of the reference region, the same for every segment; 0: automatic, the median k2' of the "
            "segments' SRTM fits that fit well and are not at a bound" if key == "SRTM2" else
            "k2' of the reference region (Logan 1996); 0: the term is left out")
        self.windowBox.visible = spec.method == "ratio"
        if fitted:
            self._fillParameterTable(key)
        # the reference guessed again only when the kind of input changes (a reference region <-> a blood pool):
        # SRTM2 -> SRTM keeps the reference picked
        kindChanged = getattr(self, "_referenceKind", None) != spec.inputKind
        self._referenceKind = spec.inputKind
        segmentation = self.segmentationSelector.currentNode()
        if segmentation is not None and not self._updating and (kindChanged or self.referenceId() is None):
            infos = self.logic.segmentInfo(segmentation)
            ids = [i for i, _, _ in infos]
            if len(ids) > 1:
                self._updating = True
                try:
                    guess = self._guessReference(ids, {i: n.lower() for i, n, _ in infos})
                    if ids[guess] != self.targetId():
                        self.referenceCombo.setCurrentIndex(guess)
                finally:
                    self._updating = False
                if self.session is not None:
                    self._showSegments()
        voxelwise = key in kin.VOXEL_MAPS
        self.mapButton.toolTip = ("Maps of " + ", ".join(kin.VOXEL_MAPS[key]) if voxelwise else
                                  f"{spec.title} has no voxel-wise version; use 1TC, Patlak, Logan, SRTM or SUVR")
        self._invalidate()
        self._update()

    def _setDefaultWindow(self):
        if self.analysis is None:
            sequence = self.sequenceSelector.currentNode()
            if sequence is None or not self.logic.isDynamicSequence(sequence):
                return
            try:
                zero = self.logic.timeZeroS(self.logic.intervals(sequence), self.timeZeroCombo.currentData,
                                            self.injectionSpin.value)
                frames = kin.Frames.fromIntervals(self.logic.intervals(sequence), zero)
            except ValueError:
                return
        else:
            frames = self.analysis.frames
        start, end = kin.defaultWindow(frames)
        for spin, value in ((self.windowStartSpin, start), (self.windowEndSpin, end)):
            spin.blockSignals(True)
            spin.value = round(value, 1)
            spin.blockSignals(False)

    # --- parameter table ------------------------------------------------------------------------
    def _fillParameterTable(self, key):
        params = self.parameterRows.get(key) or kin.model(key).defaultParameters()
        self.parameterRows[key] = params
        self._updating = True
        try:
            self.parameterTable.setRowCount(len(params))
            for r, p in enumerate(params):
                name = qt.QTableWidgetItem(p.name)
                name.setFlags(qt.Qt.ItemIsUserCheckable | qt.Qt.ItemIsEnabled)
                name.setCheckState(qt.Qt.Checked if p.fitted else qt.Qt.Unchecked)
                name.setToolTip(p.description + (" (ticked: fitted, else fixed at the initial value)"))
                self.parameterTable.setItem(r, 0, name)
                for c, value in enumerate((p.initial, p.lower, p.upper), start=1):
                    self.parameterTable.setItem(r, c, qt.QTableWidgetItem(f"{value:g}"))
                unit = qt.QTableWidgetItem(p.unit)
                unit.setFlags(qt.Qt.ItemIsEnabled)
                self.parameterTable.setItem(r, 4, unit)
            self.parameterTable.resizeColumnsToContents()
        finally:
            self._updating = False

    def _parametersFromTable(self, key):
        params = self.parameterRows.get(key)
        return [p.copy() for p in params] if params else None

    def onParameterEdited(self, item):
        if self._updating:
            return
        key = self.modelKey()
        params = self.parameterRows.get(key)
        if not params or item.row() >= len(params):
            return
        p = params[item.row()]
        if item.column() == 0:
            p.fitted = item.checkState() == qt.Qt.Checked
        elif item.column() in (1, 2, 3):
            try:
                value = float(item.text())
            except ValueError:
                self._fillParameterTable(key)
                return
            setattr(p, ("initial", "lower", "upper")[item.column() - 1], value)
        self._invalidate()
        self._update()

    def onParameterReset(self):
        key = self.modelKey()
        self.parameterRows[key] = kin.model(key).defaultParameters()
        self._fillParameterTable(key)
        self._invalidate()
        self._update()

    # --- curves -----------------------------------------------------------------------------------
    def shownSegmentIds(self):
        """Segments shown on the summed image: the target and the reference, and with Show all fitted segments every
        segment that has a result."""
        shown = [self.targetId(), self.referenceId()]
        if self.showAllCheck.checked:
            shown += [s for s, r in self.results.items() if not r.get("error")]
        return tuple(s for s in shown if s)

    def onSegmentsVisibleToggled(self, on):
        self.showAllCheck.enabled = bool(on)
        if self.session is not None:
            self.session.setSegmentsVisible(on)

    def _hoverLabels(self, analysis):
        """(label array on the first frame's grid (0: none, n: the n-th segment), segment IDs) of the analysis."""
        cached = getattr(self, "_hoverCache", None)
        if cached is not None and cached[0] is analysis.indexes:
            return cached[1]
        volume = self.session.mainVolume if self.session is not None else None
        shape = slicer.util.arrayFromVolume(volume).shape if volume is not None else None
        out = None
        if shape is not None and analysis.indexes:
            ids = list(analysis.indexes)
            labels = np.zeros(int(np.prod(shape)), dtype=np.int32)
            for n, segmentId in enumerate(ids, start=1):
                indexes = analysis.indexes[segmentId]
                if indexes.size and indexes.max() < labels.size:
                    labels[indexes] = n
            out = (labels.reshape(shape), ids)
        self._hoverCache = (analysis.indexes, out)
        return out

    def _hoverText(self, ras):
        """The segment at ras on the summed image with its results (fit of the shown model) and the value of the
        map shown; '' outside the segments."""
        analysis, session = self.analysis, self.session
        if analysis is None or session is None:
            return ""
        lines = []
        voxel = session.voxelAt(ras)
        labelled = self._hoverLabels(analysis) if voxel is not None else None
        if labelled is not None:
            labels, ids = labelled
            n = int(labels[voxel]) if all(0 <= v < d for v, d in zip(voxel, labels.shape)) else 0
            if n:
                segmentId = ids[n - 1]
                text = analysis.name(segmentId)
                if segmentId == self.referenceId():
                    text += " (reference)"
                result = self.results.get(segmentId) if self.resultsModel else None
                if result is not None and not result.get("error"):
                    values = result.get("values") or {}
                    shown = [f"{k} {kin.formatNumber(values[k])}" for k in kin.model(self.resultsModel).reports
                             if values.get(k) is not None and k not in ("delay", "intercept", "t*")]
                    r2 = (result.get("metrics") or {}).get("R2")
                    if r2 is not None:
                        shown.append(f"R2 {kin.formatNumber(r2)}")
                    text += "\n" + ", ".join(shown)
                    if result.get("warnings"):
                        text += "\n" + "; ".join(result["warnings"])
                lines.append(text)
        mapVolume = session.mapVolume
        if mapVolume is not None and slicer.mrmlScene.IsNodePresent(mapVolume):
            mapVoxel = session.voxelAt(ras, mapVolume)
            if mapVoxel is not None:
                value = float(slicer.util.arrayFromVolume(mapVolume)[mapVoxel])
                lines.append(f"{mapVolume.GetAttribute(KM_PREFIX + 'Map') or 'Map'} (voxel): "
                             f"{kin.formatNumber(value)}")
        return "\n".join(lines)

    def _showSegments(self):
        if self.session is not None:
            self.session.showSegments(self.shownSegmentIds())

    def _invalidate(self, curves=False):
        if curves:
            self.analysis = None
        hadResults = bool(self.results)
        self.results, self.resultsModel = {}, None
        self.resultLabel.text = ""
        if hadResults and self.showAllCheck.checked:
            self._showSegments()
        if curves and self.session is not None:
            self.session.plot.setGraphical(None)

    def ensureAnalysis(self):
        """TACs of every segment (read once per series / segmentation / segment edit)."""
        sequence = self.sequenceSelector.currentNode()
        segmentation = self.segmentationSelector.currentNode()
        if sequence is None or segmentation is None or not self.logic.isDynamicSequence(sequence):
            return None
        if self.analysis is None:
            count = sequence.GetNumberOfDataNodes()
            dialog = None
            if count * max(1, len(self.logic.segmentIds(segmentation))) > 200:
                dialog = slicer.util.createProgressDialog(windowTitle="Dynamic PET Modeling",
                                                          labelText="Time-activity curves of the segments...",
                                                          maximum=count)

            def progress(index, total):
                if dialog is not None:
                    dialog.setValue(index)
                    slicer.app.processEvents()
                    return not dialog.wasCanceled
                return True

            qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
            self._computing = True
            try:
                self.analysis = self.logic.prepare(sequence, segmentation, self.timeZeroCombo.currentData,
                                                   self.injectionSpin.value, progress=progress)
            except CurvesStopped:
                self.infoLabel.text = "Stopped: the time-activity curves were not read."
                self.analysis = None
            except Exception as error:
                logging.exception("Dynamic PET Modeling: time-activity curves")
                self.infoLabel.text = f"Could not read the curves: {error}"
                self.analysis = None
            finally:
                self._computing = False
                qt.QApplication.restoreOverrideCursor()
                if dialog is not None:
                    dialog.close()
                    dialog.deleteLater()
        return self.analysis

    def _update(self):
        self._updateInfo()
        self._refreshPlot()
        self._refreshTable()
        self._updateButtons()

    def _updateInfo(self):
        sequence = self.sequenceSelector.currentNode()
        if sequence is None or not self.logic.isDynamicSequence(sequence):
            self.infoLabel.text = "Pick a dynamic PET sequence." if sequence is None else \
                "Not a dynamic sequence of volumes with at least two frames."
            return
        intervals = self.logic.intervals(sequence)
        units = self.logic.units(sequence) or "unknown units"
        injection = self.logic.injectionTimeS(intervals)
        text = f"{len(intervals)} frames, {units}, {dynamicviews.formatTime(intervals[-1]['end'] - intervals[0]['start'])}."
        if injection is not None:
            text += f" Injection {dynamicviews.formatTime(intervals[0]['start'] - injection)} before the first frame."
        else:
            text += " No injection time in the series."
        if self.segmentationSelector.currentNode() is None:
            text += " Pick a segmentation."
        elif self.targetCombo.count == 0:
            text += " The segmentation has no segment."
        self.infoLabel.text = text

    def _updateButtons(self):
        ready = (self.sequenceSelector.currentNode() is not None and self.segmentationSelector.currentNode()
                 is not None and self.targetCombo.count > 0 and self.referenceCombo.count > 0)
        plasmaFile = self.usesPlasmaFile()
        self.plasmaFileLabel.visible = self.plasmaRow.visible = (
            kin.model(self.modelKey()).inputKind == "plasma" and self.inputCombo.currentData == INPUT_FILE)
        self.previewButton.enabled = ready and (self.targetId() != self.referenceId() or plasmaFile)
        self.fitAllButton.enabled = ready
        self.exportButton.enabled = bool(self.results)
        self.mapButton.enabled = ready and self.modelKey() in kin.VOXEL_MAPS
        self.closeButton.enabled = self.session is not None
        self.openButton.enabled = self.sequenceSelector.currentNode() is not None
        self.tStarSpin.enabled = not self.autoTStarCheck.checked
        self.maxErrorSpin.enabled = self.autoTStarCheck.checked

    def _refreshPlot(self):
        if self.session is None or self.session.plot is None:
            return
        plot = self.session.plot
        analysis = self.analysis if self.segmentationSelector.currentNode() is not None else None
        if analysis is None and self.segmentationSelector.currentNode() is not None:
            analysis = self.ensureAnalysis()
        if analysis is None:
            plot.setCurves([], message="Pick a segmentation to see the time-activity curves")
            plot.setMarkers()
            return
        frames = analysis.frames
        mids = np.where(frames.valid, frames.mid, np.nan)
        target, reference = self.targetId(), self.referenceId()
        plasmaFile = self.usesPlasmaFile()
        curves = []
        allCurves = self.allCurvesCheck.checked
        for segmentId, segment in analysis.segments.items():
            role = "target" if segmentId == target else ("reference" if segmentId == reference else "")
            if segmentId == reference and kin.model(self.modelKey()).inputKind == "plasma":
                role = "blood"
            if not role and not allCurves:
                continue
            curve = {"name": segment["name"], "color": segment["color"], "times": mids,
                     "values": np.where(frames.valid, segment["values"], np.nan), "emphasis": bool(role),
                     "role": role}
            result = self.results.get(segmentId)
            if result is not None and not result.get("error"):
                if result.get("curve") is not None:
                    curve["fitTimes"], curve["fitValues"] = result["curve"]
                elif result.get("fitted") is not None:
                    curve["fitTimes"], curve["fitValues"] = mids, result["fitted"]
            curves.append(curve)
        if plasmaFile:
            try:
                times, values = self.plasma()
                curves.append({"name": "Plasma (file)", "color": "#d02020", "times": times, "values": values,
                               "emphasis": True, "role": "input"})
            except Exception:
                pass
        plot.setCurves(curves, analysis.units)
        spec = kin.model(self.modelKey())
        targetResult = self.results.get(target)
        tStar = None
        if spec.method == "graphical":
            tStar = (targetResult["values"].get("t*") if targetResult and not targetResult.get("error")
                     else (None if self.autoTStarCheck.checked else self.tStarSpin.value))
        window = self.options().get("window") if spec.method == "ratio" else None
        plot.setMarkers(tStar=tStar, window=window)
        graphical = targetResult.get("graphical") if targetResult and not targetResult.get("error") else None
        if graphical:
            graphical = dict(graphical, name=analysis.name(target), color=analysis.segments[target]["color"])
        plot.setGraphical(graphical)
        self.session.graphicalRadio.enabled = bool(graphical)
        if graphical:
            plot.showGraphical(self.session.graphicalRadio.checked)
        else:
            self.session.tacRadio.checked = True

    def _refreshTable(self):
        if self.session is None or self.session.table is None:
            return
        analysis = self.analysis
        key = self.modelKey()
        columns = kin.resultColumns(key)
        header = ["Segment", "Voxels"] + [kin.columnTitle(c) for c in columns] + ["Notes"]
        rows = []
        if analysis is not None:
            reference = self.referenceId()
            plasma = kin.model(key).inputKind == "plasma"
            for segmentId, segment in analysis.segments.items():
                result = self.results.get(segmentId)
                role = ""
                if segmentId == reference and not self.usesPlasmaFile():
                    role = "blood pool (input)" if plasma else "reference"
                elif segmentId == reference:
                    role = "whole blood (vB)"
                if result is None:
                    values = [""] * len(columns)
                    notes = role
                elif result.get("error"):
                    values = [""] * len(columns)
                    notes = result["error"]
                else:
                    values = [kin.formatNumber(v) for v in kin.resultRow(result)]
                    notes = "; ".join(result.get("warnings") or [])
                rows.append((segmentId, [segment["name"], str(segment.get("voxels") or "")] + values + [notes],
                             segment["color"], role))
        self.session.setTable(header, rows, boldRow=self.targetId())

    # --- fits --------------------------------------------------------------------------------------
    def _guard(self, action, title):
        try:
            return action()
        except Exception as error:
            logging.exception(f"Dynamic PET Modeling: {title}")
            slicer.util.errorDisplay(f"{title}:\n{error}")
            return None

    def onPreview(self):
        analysis = self.ensureAnalysis()
        if analysis is None:
            return
        key = self.modelKey()
        target, reference = self.targetId(), self.referenceId()

        def run():
            qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
            try:
                return self.logic.fitSegment(analysis, key, target, reference, self.options(), self.plasma())
            finally:
                qt.QApplication.restoreOverrideCursor()

        result = self._guard(run, "Could not fit the target")
        if result is None:
            return
        if self.resultsModel != key:
            self.results = {}
        self.results[target] = result
        self.resultsModel = key
        self._saveFit("all" if len(self.results) > 1 else "preview")
        self.resultLabel.text = self._summary(analysis.name(target), result) + self._k2refNote(key)
        self._refreshPlot()
        self._refreshTable()
        self._updateButtons()

    def _k2refNote(self, key):
        """' Reference k2' automatic: ...' after an SRTM2 with the automatic k2'."""
        if key != "SRTM2" or self.k2refSpin.value or not self.logic.lastK2ref:
            return ""
        value, count = self.logic.lastK2ref
        return f" Reference k2' automatic: {kin.formatNumber(value)} 1/min (median of {count} SRTM fits)."

    @staticmethod
    def _summary(name, result):
        values = ", ".join(f"{k} {kin.formatNumber(v)}" for k, v in result["values"].items()
                           if v is not None and k != "delay")
        metrics = result.get("metrics") or {}
        fit = ", ".join(f"{k} {kin.formatNumber(metrics.get(k))}" for k in ("R2", "NRMSE") if metrics.get(k)
                        is not None)
        text = f"{name}: {values}" + (f" ({fit})" if fit else "")
        if result.get("warnings"):
            text += " - " + "; ".join(result["warnings"])
        return text

    def onFitAll(self):
        analysis = self.ensureAnalysis()
        if analysis is None:
            return
        key = self.modelKey()
        reference = self.referenceId()
        count = len(analysis.segments)
        dialog = slicer.util.createProgressDialog(windowTitle="Dynamic PET Modeling", labelText="Fitting...",
                                                  maximum=max(1, count))

        def progress(index, total, name):
            dialog.maximum = total
            dialog.setValue(index)
            dialog.setLabelText(f"Fitted {name}")
            slicer.app.processEvents()
            return not dialog.wasCanceled

        def run():
            qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
            try:
                return self.logic.fitSegments(analysis, key, reference, self.options(), self.plasma(),
                                              progress=progress)
            finally:
                qt.QApplication.restoreOverrideCursor()
                dialog.close()
                dialog.deleteLater()

        results = self._guard(run, "Could not fit the segments")
        if results is None:
            return
        self.results, self.resultsModel = results, key
        failed = [analysis.name(s) for s, r in results.items() if r.get("error")]
        self.resultLabel.text = f"{len(results) - len(failed)} segments fitted with {kin.model(key).title}."
        if failed:
            self.resultLabel.text += f" Not fitted: {', '.join(failed)}."
        self.resultLabel.text += self._k2refNote(key)
        if self.targetId() in results and not results[self.targetId()].get("error"):
            self.resultLabel.text += "\n" + self._summary(analysis.name(self.targetId()), results[self.targetId()])
        tables = {}
        if self.tableCheck.checked:
            base = self.logic.tableBaseName(analysis.sequence)       # 'dynamic Bq/ml': short file names
            name = f"{base} {key}"
            tables["ResultsTable"] = self.logic.resultsTable(analysis, results, key, name,
                                                             self._fitTable(analysis.sequence, name, "ResultsTable"))
            name = f"{base} {key} TACs"
            tables["TacTable"] = self.logic.tacTable(analysis, results, key, name,
                                                     self._fitTable(analysis.sequence, name, "TacTable"))
        self._saveFit("all", tables)
        self._showSegments()
        self._refreshPlot()
        self._refreshTable()
        self._updateButtons()

    def onExport(self):
        if not self.results or self.analysis is None:
            return
        key = self.resultsModel or self.modelKey()
        default = os.path.join(qt.QDir.homePath(), f"{self.analysis.sequence.GetName()} {key}.csv")
        path = qt.QFileDialog.getSaveFileName(slicer.util.mainWindow(), "Export the results as CSV", default,
                                              "CSV files (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        written = self._guard(lambda: self.logic.exportCsv(path, self.analysis, self.results, key), "Export failed")
        if written:
            self.resultLabel.text = "Saved " + " and ".join(os.path.basename(p) for p in written) + "."

    def onMaps(self):
        analysis = self.ensureAnalysis()
        if analysis is None:
            return
        key = self.modelKey()
        options = self.options()
        options["clipNegative"] = self.clipCheck.checked
        target = self.results.get(self.targetId())
        if kin.model(key).method == "graphical" and self.autoTStarCheck.checked:
            if target is None or target.get("error") or self.resultsModel != key:
                self.onPreview()
                target = self.results.get(self.targetId())
            if target is not None and target["values"].get("t*") is not None:
                options["tStar"] = target["values"]["t*"]
        dialog = slicer.util.createProgressDialog(windowTitle="Dynamic PET Modeling",
                                                  labelText="Computing the parametric maps...", maximum=1)

        def progress(index, total):
            dialog.maximum = total
            dialog.setValue(index)
            slicer.app.processEvents()
            return not dialog.wasCanceled

        def run():
            qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
            try:
                return self.logic.parametricMaps(analysis, key, self.referenceId(), options, self.plasma(),
                                                 self.mapThresholdSpin.value, self.insideCheck.checked, progress,
                                                 brainMask=self.brainMask(), settings=self.fitState("maps"))
            finally:
                qt.QApplication.restoreOverrideCursor()
                dialog.close()
                dialog.deleteLater()

        maps = self._guard(run, "Could not compute the parametric maps")
        if not maps:
            return
        names = ", ".join(node.GetName() for node in maps.values())
        tStar = f" (t* {options['tStar']:.1f} min)" if kin.model(key).method == "graphical" else ""
        shown = maps.get("BPnd") or next(iter(maps.values()))
        self.mapLabel.text = (f"Made {names}{tStar}. {shown.GetName()} is shown in the large view."
                              + self._k2refNote(key))
        try:        # shown again in the large view when the saved scene is loaded
            self.logic.getParameterNode().SetNodeReferenceID(KM_PREFIX + "Map", shown.GetID())
        except Exception:
            logging.debug("Dynamic PET Modeling: could not keep the map", exc_info=True)
        if self.session is not None:
            self.session.setMapVolume(shown)

    # --- layout --------------------------------------------------------------------------------
    def onOpen(self):
        sequence = self.sequenceSelector.currentNode()
        if sequence is None or not self.logic.isDynamicSequence(sequence):
            return
        if getattr(self, "_reviewEditKept", None):
            return              # entering the module: already asked, Review/Edit stays open
        if not self._closeOtherModules():
            if getattr(self, "_reviewEditKept", None) is not None:
                self._reviewEditKept = True
            return              # Review/Edit stays open with its unsaved edits
        self._closeSession()
        try:
            self.session = ModelingSession(sequence, self.maxViewsSpin.value, self.orientationCombo.currentText,
                                           self.frameColorCombo.currentText, self.summedColorCombo.currentText,
                                           self.frameWindowCheck.checked)
            self.session.onRowClicked = self._selectTarget
            self.session.hoverText = self._hoverText
            self.session.segmentsVisible = self.segmentsCheck.checked
            self.session.open()
            self.session.setSegmentation(self.segmentationSelector.currentNode(), self.shownSegmentIds())
        except Exception as error:
            logging.exception("Could not open Dynamic PET Modeling")
            slicer.util.errorDisplay(f"Could not open the modelling layout:\n{error}")
            self._closeSession()
        self._update()

    def _selectTarget(self, segmentId):
        index = self.targetCombo.findData(segmentId)
        if index >= 0:
            self.targetCombo.setCurrentIndex(index)

    def _closeSession(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def onClose(self):
        self._closeSession()
        if hasattr(self, "closeButton"):
            self._updateButtons()

    @staticmethod
    def _closeOtherModules():
        """The other PET4D modules take the main layout too: close them first. Review/Edit asks before unsaved
        edits of the frames are dropped; False when the user keeps it open (nothing is closed then)."""
        for name in ("DynamicPETEditorWidget", "DynamicPETMotionCorrectionWidget", "DynamicPETRegistrationWidget"):
            try:
                widget = getattr(slicer.modules, name, None)
                if widget is not None and getattr(widget, "session", None) is not None:
                    if name != "DynamicPETEditorWidget":
                        widget.onClose()
                    elif widget.onClose(confirm=True, opening="Modeling") is False:
                        return False
            except Exception:
                logging.warning(f"Could not close {name}", exc_info=True)
        return True

    def onOrientationChanged(self, *args):
        if self.session is not None:
            self.session.setOrientation(self.orientationCombo.currentText)

    def onColorsChanged(self, *args):
        if self.session is not None:
            self.session.setColors(self.frameColorCombo.currentText, self.summedColorCombo.currentText)

    def onFrameWindowToggled(self, checked):
        if self.session is not None:
            self.session.setFrameWindows(checked)

    # --- scene ---------------------------------------------------------------------------------
    def enter(self):
        # entering the module can ask to open the layout more than once: Review/Edit kept open is asked about once
        self._reviewEditKept = False
        try:
            self._selectSavedFitInputs()
            self.selectInputs()
            if self.session is None and self.sequenceSelector.currentNode() is not None:
                self.onOpen()
            self.restoreSavedFit()
        finally:
            self._reviewEditKept = None

    def exit(self):
        if self.session is not None:
            self.onClose()
            slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)

    def cleanup(self):
        self.onClose()
        self.removeObservers()
        ScriptedLoadableModuleWidget.cleanup(self)

    def onSceneClose(self, caller, event):
        self._restorePending = False
        self.onClose()
        self._invalidate(curves=True)

    # --- the fit saved with the scene ------------------------------------------------------------
    def _savedFit(self):
        """(settings, parameter node) of the fit kept in the scene; ({}, node or None) without one."""
        try:
            node = slicer.mrmlScene.GetSingletonNode(self.moduleName, "vtkMRMLScriptedModuleNode")
        except Exception:
            node = None
        text = node.GetParameter(FIT_STATE_PARAMETER) if node is not None else ""
        try:
            return (json.loads(text) if text else {}), node
        except ValueError:
            return {}, node

    def _fitTable(self, sequence, name, role):
        """The table node of this series' results / TACs to update: by name and series, else the one of the last fit
        (kept in the parameter node: a loaded scene's table, whatever its series' ID is now)."""
        table = self.logic.seriesTable(sequence, name)
        if table is None:
            node = self._savedFit()[1]
            saved = node.GetNodeReference(KM_PREFIX + role) if node is not None else None
            if saved is not None and saved.GetName() == name:
                table = saved
        return table

    def fitState(self, kind="all"):
        """The settings of the fit (JSON-able): model, input, time zero, weighting, parameters, options, segments."""
        key = self.modelKey()
        params = self.parameterRows.get(key)
        return {"kind": kind, "model": key, "input": self.inputCombo.currentData,
                "plasmaPath": self.plasmaPath.currentPath, "plasmaUnit": self.plasmaUnitCombo.currentData,
                "timeZero": self.timeZeroCombo.currentData, "injectionMin": self.injectionSpin.value,
                "weighting": self.weightingCombo.currentData,
                "parameters": [p.asDict() for p in params] if params else None,
                "tStar": self.tStarSpin.value, "autoTStar": self.autoTStarCheck.checked,
                "maxError": self.maxErrorSpin.value, "k2ref": self.k2refSpin.value,
                "window": [self.windowStartSpin.value, self.windowEndSpin.value],
                "target": self.targetId(), "reference": self.referenceId(),
                "showAll": self.showAllCheck.checked, "allCurves": self.allCurvesCheck.checked,
                "tables": self.tableCheck.checked, "mapThreshold": self.mapThresholdSpin.value,
                "inside": self.insideCheck.checked, "clip": self.clipCheck.checked}

    def _saveFit(self, kind, tables=None):
        """The fit kept in the parameter node with its series and segmentation (and tables): saved with the scene."""
        try:
            node = self.logic.getParameterNode()
            node.SetParameter(FIT_STATE_PARAMETER, json.dumps(self.fitState(kind)))
            sequence, segmentation = self.sequenceSelector.currentNode(), self.segmentationSelector.currentNode()
            node.SetNodeReferenceID(KM_PREFIX + "Sequence", sequence.GetID() if sequence is not None else None)
            node.SetNodeReferenceID(KM_PREFIX + "Segmentation",
                                    segmentation.GetID() if segmentation is not None else None)
            for role, table in (tables or {}).items():
                node.SetNodeReferenceID(KM_PREFIX + role, table.GetID() if table is not None else None)
        except Exception:
            logging.warning("Dynamic PET Modeling: could not keep the fit in the scene", exc_info=True)

    def applyFitState(self, state):
        """The settings of a saved fit (fitState) back in the panel."""
        def pick(combo, data):
            index = combo.findData(data) if data is not None else -1
            if index >= 0 and combo.currentIndex != index:
                combo.setCurrentIndex(index)

        pick(self.modelCombo, state.get("model"))
        pick(self.inputCombo, state.get("input"))
        if state.get("plasmaPath"):
            self.plasmaPath.currentPath = state["plasmaPath"]
        pick(self.plasmaUnitCombo, state.get("plasmaUnit"))
        pick(self.weightingCombo, state.get("weighting"))
        index = self.timeZeroCombo.findData(state.get("timeZero"))
        try:
            enabled = index >= 0 and self.timeZeroCombo.model().item(index).isEnabled()
        except Exception:
            enabled = index >= 0
        if enabled:
            self.timeZeroCombo.setCurrentIndex(index)
        if state.get("injectionMin") is not None:
            self.injectionSpin.value = float(state["injectionMin"])
        key = self.modelKey()
        saved = {p.get("name"): p for p in state.get("parameters") or []}
        if saved and key == state.get("model"):
            rows = kin.model(key).defaultParameters()
            for p in rows:
                values = saved.get(p.name)
                if values:
                    p.initial, p.lower, p.upper = (float(values[k]) for k in ("initial", "lower", "upper"))
                    p.fitted = bool(values.get("fitted", True))
            self.parameterRows[key] = rows
            self._fillParameterTable(key)
        for spin, name in ((self.tStarSpin, "tStar"), (self.maxErrorSpin, "maxError"), (self.k2refSpin, "k2ref"),
                           (self.mapThresholdSpin, "mapThreshold")):
            if state.get(name) is not None:
                spin.value = float(state[name])
        for check, name in ((self.autoTStarCheck, "autoTStar"), (self.showAllCheck, "showAll"),
                            (self.allCurvesCheck, "allCurves"), (self.tableCheck, "tables"),
                            (self.insideCheck, "inside"), (self.clipCheck, "clip")):
            if state.get(name) is not None:
                check.checked = bool(state[name])
        window = state.get("window") or []
        if len(window) == 2:
            for spin, value in zip((self.windowStartSpin, self.windowEndSpin), window):
                spin.blockSignals(True)
                spin.value = float(value)
                spin.blockSignals(False)
        pick(self.referenceCombo, state.get("reference"))
        pick(self.targetCombo, state.get("target"))
        self._invalidate()
        self._update()

    def _selectSavedFitInputs(self):
        """A scene with a fit loaded: its series and segmentation picked (when none is picked yet)."""
        if not getattr(self, "_restorePending", False):
            return
        state, node = self._savedFit()
        if not state or node is None:
            return
        for selector, role in ((self.sequenceSelector, "Sequence"), (self.segmentationSelector, "Segmentation")):
            saved = node.GetNodeReference(KM_PREFIX + role)
            if saved is not None and selector.currentNode() is None:
                selector.setCurrentNode(saved)

    def restoreSavedFit(self):
        """Once after a scene with a fit was loaded (or the panel made with one in the scene): when the panel shows
        the saved fit's series and segmentation, its settings back and the fit made again (the curves, results and
        plot, the scene's tables updated in place), the saved map in the large view. True when it was done."""
        if not getattr(self, "_restorePending", False):
            return False
        state, node = self._savedFit()
        sequence = node.GetNodeReference(KM_PREFIX + "Sequence") if node is not None else None
        segmentation = node.GetNodeReference(KM_PREFIX + "Segmentation") if node is not None else None
        if not state or sequence is None or segmentation is None:
            self._restorePending = False
            return False
        if self.sequenceSelector.currentNode() is not sequence or \
                self.segmentationSelector.currentNode() is not segmentation:
            return False            # not shown yet with these inputs: done when it is (a workflow's Modeling step)
        self._restorePending = False
        logging.info(f"Dynamic PET Modeling: the saved fit ({state.get('model')}) made again")
        try:
            self.applyFitState(state)
            if state.get("kind") == "preview":
                self.onPreview()
            else:
                self.onFitAll()
            shown = node.GetNodeReference(KM_PREFIX + "Map")
            if shown is not None and self.session is not None:
                self.session.setMapVolume(shown)
                self.mapLabel.text = f"{shown.GetName()} is shown in the large view."
        except Exception:
            logging.exception("Dynamic PET Modeling: could not make the saved fit again")
        return True

    def onSceneImported(self, caller=None, event=None):
        """A scene was loaded: its fit is made again when the panel shows its inputs (now, when the module is
        shown)."""
        self._restorePending = bool(self._savedFit()[0])
        if not self._restorePending:
            return

        tries = [0]

        def whenIdle():
            scene = slicer.mrmlScene
            if scene.IsImporting() or scene.IsClosing() or scene.IsBatchProcessing():
                tries[0] += 1
                if tries[0] < 6000:         # 10 minutes
                    qt.QTimer.singleShot(100, whenIdle)
                return
            if slicer.util.selectedModule() == self.moduleName:
                self.enter()

        qt.QTimer.singleShot(300, whenIdle)

    @vtk.calldata_type(vtk.VTK_OBJECT)
    def onNodeRemoved(self, caller, event, node):
        if self.session is not None and node in (self.session.sequence, self.segmentationSelector.currentNode()):
            qt.QTimer.singleShot(0, self.onClose)


def _testFolder(prefix="tmp"):
    """A temporary folder of a test, removed when Python (Slicer) exits."""
    import atexit
    import shutil
    import tempfile
    folder = tempfile.mkdtemp(prefix=prefix)
    atexit.register(shutil.rmtree, folder, True)
    return folder


# ---------------------------------------------------------------------------
# Test: a synthetic series with a target, a reference and a blood pool
# ---------------------------------------------------------------------------
class DynamicPETModelingTest(ScriptedLoadableModuleTest):
    DURATIONS = [10] * 6 + [30] * 4 + [60] * 5 + [120] * 5 + [300] * 8      # 58 min

    def setUp(self):
        slicer.mrmlScene.Clear(0)

    def runTest(self):
        self.setUp()
        self.test_Modeling()

    def makeSeries(self):
        """Three cubes: target (SRTM R1 1.2, BPnd 2), reference (1TC K1 0.1, k2 0.15), blood (the input)."""
        ends = np.cumsum(self.DURATIONS).astype(float)
        starts = ends - np.array(self.DURATIONS)
        frames = kin.Frames(starts, ends)
        grid = frames.grid()
        t = grid
        blood = (851.1 * t - 42.69) * np.exp(-4.134 * t) + 21.88 * np.exp(-0.1191 * t) + 20.81 * np.exp(-0.01043 * t)
        convolver = kin._Convolver(grid, blood)
        reference = 0.1 * convolver.exp(0.15)
        target = 0.12 * convolver.exp(0.06)
        curves = {"blood": frames.frameMeans(grid, blood), "reference": frames.frameMeans(grid, reference),
                  "target": frames.frameMeans(grid, target)}
        shape = (12, 12, 30)
        labels = np.zeros(shape, dtype=np.int16)
        labels[3:9, 3:9, 2:8] = 1
        labels[3:9, 3:9, 12:18] = 2
        labels[3:9, 3:9, 22:28] = 3
        sequence = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSequenceNode", "Synthetic dynamic Bq/ml")
        sequence.SetIndexName("Time")
        sequence.SetIndexUnit("s")
        sequence.SetAttribute(PREFIX + "Kind", "dynamic")
        sequence.SetAttribute(PREFIX + "Units", "Bq/ml")
        for f in range(len(frames)):
            array = np.zeros(shape, dtype=np.float32)
            array[labels == 1] = curves["target"][f]
            array[labels == 2] = curves["reference"][f]
            array[labels == 3] = curves["blood"][f]
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", f"F{f + 1}")
            slicer.util.updateVolumeFromArray(node, array)
            node.SetSpacing(2.0, 2.0, 2.0)
            node.SetAttribute(PREFIX + "Frame", str(f + 1))
            node.SetAttribute(PREFIX + "StartFromStudyStartS", f"{starts[f]:g}")
            node.SetAttribute(PREFIX + "DurationS", f"{self.DURATIONS[f]:g}")
            node.SetAttribute(PREFIX + "StartFromInjectionS", f"{starts[f] + 30.0:g}")
            sequence.SetDataNodeAtValue(node, f"{starts[f]:g}")
            slicer.mrmlScene.RemoveNode(node)
        labelNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "labels")
        slicer.util.updateVolumeFromArray(labelNode, labels)
        labelNode.SetSpacing(2.0, 2.0, 2.0)
        segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Regions")
        slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(labelNode, segmentation)
        names = ["Target", "Cerebellum", "Blood"]
        ids = DynamicPETModelingLogic.segmentIds(segmentation)
        for segmentId, name in zip(ids, names):
            segmentation.GetSegmentation().GetSegment(segmentId).SetName(name)
        return sequence, segmentation, dict(zip(names, ids)), curves

    def test_Modeling(self):
        sequence, segmentation, ids, curves = self.makeSeries()
        logic = DynamicPETModelingLogic()
        analysis = logic.prepare(sequence, segmentation)
        np.testing.assert_allclose(analysis.curve(ids["Target"]), curves["target"], rtol=1e-5)
        self.assertEqual(analysis.segments[ids["Target"]]["voxels"], 216)
        results = logic.fitSegments(analysis, "SRTM", referenceId=ids["Cerebellum"],
                                    segmentIds=[ids["Target"]])
        self.assertAlmostEqual(results[ids["Target"]]["values"]["BPnd"], 2.0, delta=0.1)
        result = logic.fitSegment(analysis, "1TC", ids["Cerebellum"], ids["Blood"])
        self.assertAlmostEqual(result["values"]["VT"], 0.1 / 0.15, delta=0.04)
        injected = logic.withTimeZero(analysis, TIME_INJECTION)
        self.assertAlmostEqual(injected.timeZeroS, -30.0)
        table = logic.resultsTable(analysis, results, "SRTM")
        self.assertEqual(table.GetNumberOfRows(), 1)
        tacs = logic.tacTable(analysis, results, "SRTM")
        self.assertEqual(tacs.GetNumberOfRows(), len(analysis.frames))
        folder = _testFolder()
        written = logic.exportCsv(os.path.join(folder, "srtm.csv"), analysis, results, "SRTM")
        self.assertTrue(all(os.path.exists(p) for p in written))
        maps = logic.parametricMaps(analysis, "SRTM", ids["Cerebellum"], thresholdPercent=1.0)
        bp = slicer.util.arrayFromVolume(maps["BPnd"])
        self.assertAlmostEqual(float(np.median(bp[3:9, 3:9, 2:8])), 2.0, delta=0.2)
        # SRTM2 with the automatic k2' (the median of the SRTM fits)
        results = logic.fitSegments(analysis, "SRTM2", referenceId=ids["Cerebellum"], segmentIds=[ids["Target"]])
        self.assertAlmostEqual(results[ids["Target"]]["values"]["BPnd"], 2.0, delta=0.1)
        self.assertIsNotNone(logic.lastK2ref)
        self.delayDisplay("Dynamic PET Modeling test passed")
