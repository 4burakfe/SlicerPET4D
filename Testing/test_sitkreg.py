"""The iterative engine (sitkreg, needs SimpleITK and scipy) on a synthetic pair: python -m pytest Testing."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "DICOMGatedDynamicPET"))
from DICOMGatedDynamicPETLib import registration as reg  # noqa: E402

SR = pytest.importorskip("DICOMGatedDynamicPETLib.sitkreg")
pytest.importorskip("SimpleITK")
pytest.importorskip("scipy")


def phantom(shape, spacing, centre):
    k, j, i = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    x, y, z = i * spacing, j * spacing, k * spacing
    image = np.zeros(shape, np.float32)
    for (cx, cy, cz), r, value in (((0, 0, 0), 40, 1.0), ((15, 5, 0), 12, 3.0), ((-12, -10, 8), 8, 2.0)):
        inside = (x - centre[0] - cx) ** 2 + (y - centre[1] - cy) ** 2 + (z - centre[2] - cz) ** 2 < r ** 2
        image[inside] = value
    return image


def test_rigid_then_deformable_chain():
    spacing = 2.0
    shape = (48, 56, 56)
    matrix = np.diag([spacing, spacing, spacing, 1.0])
    fixed = phantom(shape, spacing, (56, 56, 48))
    moving = phantom(shape, spacing, (62, 52, 48))            # moved 6 mm R, -4 mm A in its own grid
    result = SR.register(SR.ImageInput(fixed, matrix), SR.ImageInput(moving, matrix, SR.KIND_FUNCTIONAL), None,
                         SR.RIGID, 2.0, "Fast", None, "current", deformable=True, gridSpacingMm=50.0, passes=2,
                         fieldGeometry=(shape, matrix))
    m = result["matrix"]
    point = np.array([56.0, 56.0, 48.0, 1.0])                  # fixed centre: its PET point is 6 mm R, 4 mm P
    np.testing.assert_allclose((np.linalg.inv(m) @ point)[:3], (62.0, 52.0, 48.0), atol=1.5)
    if result.get("displacement") is not None:
        residual = reg.residualField(result["displacement"], result["fieldIjkToWorld"], m)
        assert residual.shape == result["displacement"].shape
        assert reg.fieldStats(residual)["max"] < 10.0


def test_registration_methods_are_released():
    """The iteration callback and the registration method hold each other through a C++ command; register() must
    break that cycle, or every run leaks its methods with their images."""
    import gc

    def live():
        gc.collect()
        return sum(1 for o in gc.get_objects() if type(o).__name__ == "ImageRegistrationMethod")

    spacing = 4.0
    shape = (24, 28, 28)
    matrix = np.diag([spacing, spacing, spacing, 1.0])
    fixed = phantom(shape, spacing, (56, 56, 48))
    moving = phantom(shape, spacing, (60, 54, 48))
    before = live()
    for _ in range(3):
        SR.register(SR.ImageInput(fixed, matrix), SR.ImageInput(moving, matrix, SR.KIND_FUNCTIONAL), None,
                    SR.RIGID, spacing, "Fast", None, "current", deformable=True, gridSpacingMm=50.0, passes=1,
                    fieldGeometry=(shape, matrix))
    assert live() == before


def test_pyramid_starts_at_coarsest():
    assert SR.pyramid(2.0, (64, 64, 64)) == [8, 4, 2, 1]
    assert SR.pyramid(2.0, (64, 64, 64), coarsestMm=8.0) == [4, 2, 1]
    assert SR.pyramid(4.0, (40, 48, 48), coarsestMm=8.0) == [2, 1]


def test_motion_correction_frame():
    """Motion Correction's use: two frames of one acquisition (same grid), both functional, starting where they are
    and a pyramid from 8 mm. A moved frame is moved back; a frame that did not move stays where it is."""
    from DICOMGatedDynamicPETLib import motioncorrection as mc
    spacing = 4.0
    shape = (40, 48, 48)
    matrix = np.diag([spacing, spacing, spacing, 1.0])
    reference = phantom(shape, spacing, (96, 96, 80))
    moved = phantom(shape, spacing, (104, 94, 80))             # 8 mm R, 2 mm P
    finalMm = mc.iterativeSpacing(mc.DEFAULT_ITERATIVE_SPACING_MM, (spacing,) * 3)

    def run(frame):
        return SR.register(SR.ImageInput(reference, matrix, SR.KIND_FUNCTIONAL),
                           SR.ImageInput(frame, matrix, SR.KIND_FUNCTIONAL), None, SR.RIGID, finalMm,
                           mc.DEFAULT_ITERATIVE_QUALITY, None, SR.INIT_CURRENT,
                           coarsestMm=mc.ITERATIVE_COARSEST_MM)

    result = run(moved)
    assert result["levels"] == [8.0, 4.0]
    # the matrix is the correction (frame -> reference, to parent); its inverse is the motion of the frame
    shift, angles = mc.rigidMotion(np.linalg.inv(result["matrix"]), (96.0, 96.0, 80.0))
    np.testing.assert_allclose(shift, (8.0, -2.0, 0.0), atol=1.0)
    assert max(abs(a) for a in angles) < 1.0
    still = run(reference.copy())
    shift, angles = mc.rigidMotion(np.linalg.inv(still["matrix"]), (96.0, 96.0, 80.0))
    assert max(abs(v) for v in shift) < 0.5 and max(abs(a) for a in angles) < 0.5
