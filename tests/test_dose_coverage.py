"""Regression test for TPS-008 — report ROIs truncated by a cropped dose grid.

A TOPAS scorer covers the cropped simulation CT while structures are drawn on
the full uncropped one, so an ROI can extend past the scored volume.  The mask
resample onto the dose grid silently drops whatever falls outside, and the DVH
then describes only the covered remainder.  ``utils.dose_grid_coverage``
measures that fraction so the panels can flag it.

Run directly (``python tests/test_dose_coverage.py``) or under pytest.
Needs numpy and vtk — no Qt, so it runs headless.
"""

import os
import sys

import numpy as np
import vtk
from vtk.util import numpy_support

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils  # noqa: E402

CT_DIMS = (40, 30, 20)            # (X, Y, Z)
CT_SPACING = (0.5, 0.5, 1.0)
CT_ORIGIN = (-10.0, -7.5, 3.0)


def _mask(x_range, y_range, z_range):
    """A box-shaped structure mask on the CT grid, given index ranges."""
    volume = np.zeros((CT_DIMS[2], CT_DIMS[1], CT_DIMS[0]), np.uint8)
    volume[z_range[0]:z_range[1], y_range[0]:y_range[1], x_range[0]:x_range[1]] = 1

    image = vtk.vtkImageData()
    image.SetDimensions(*CT_DIMS)
    image.SetSpacing(*CT_SPACING)
    image.SetOrigin(*CT_ORIGIN)
    image.GetPointData().SetScalars(numpy_support.numpy_to_vtk(
        np.ascontiguousarray(volume).ravel(), deep=True,
        array_type=vtk.VTK_UNSIGNED_CHAR,
    ))
    return image, int(volume.sum())


def _world(axis, index):
    return CT_ORIGIN[axis] + index * CT_SPACING[axis]


def test_structure_fully_inside_reports_full_coverage():
    mask, _ = _mask((10, 20), (8, 16), (5, 12))
    assert utils.dose_grid_coverage(mask, CT_ORIGIN, CT_SPACING, CT_DIMS) == 1.0


def test_cropping_on_the_slice_axis_is_detected():
    # The realistic TOPAS case: the scorer covers fewer slices than the CT.
    # Slices 8..11 of the structure's 4..11 survive, so half of it.
    mask, _ = _mask((10, 20), (8, 16), (4, 12))
    dose_origin = (CT_ORIGIN[0], CT_ORIGIN[1], _world(2, 8))
    fraction = utils.dose_grid_coverage(
        mask, dose_origin, CT_SPACING, (CT_DIMS[0], CT_DIMS[1], 10))
    assert abs(fraction - 0.5) < 1e-9
    assert fraction < utils.DOSE_COVERAGE_WARN_THRESHOLD


def test_empty_mask_is_not_a_division_error():
    mask, total = _mask((0, 0), (0, 0), (0, 0))
    assert total == 0
    assert utils.dose_grid_coverage(mask, CT_ORIGIN, CT_SPACING, CT_DIMS) == 0.0


def test_coarser_dose_grid_still_reports_full_coverage():
    # A dose grid 4x coarser but spanning the CT must not look like truncation
    # -- this is why coverage is a box test and not a resampled volume ratio.
    mask, _ = _mask((10, 20), (8, 16), (5, 12))
    coarse_spacing = tuple(v * 4 for v in CT_SPACING)
    coarse_dims = tuple(int(np.ceil(d / 4)) + 1 for d in CT_DIMS)
    fraction = utils.dose_grid_coverage(mask, CT_ORIGIN, coarse_spacing, coarse_dims)
    assert fraction == 1.0, f"coarse grid falsely reported truncation ({fraction})"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"pass  {name}")
