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
    mask, total = _mask((10, 20), (8, 16), (5, 12))
    # Dose grid spanning the whole CT.
    fraction, n_total, n_inside = utils.dose_grid_coverage(
        mask, CT_ORIGIN, CT_SPACING, CT_DIMS)
    assert n_total == total
    assert n_inside == total
    assert fraction == 1.0


def test_structure_half_outside_reports_half():
    # Structure spans x index 10..19; crop the dose grid to x index 10..14.
    mask, total = _mask((10, 20), (8, 16), (5, 12))
    dose_origin = (_world(0, 10), CT_ORIGIN[1], CT_ORIGIN[2])
    dose_dims = (5, CT_DIMS[1], CT_DIMS[2])
    fraction, n_total, n_inside = utils.dose_grid_coverage(
        mask, dose_origin, CT_SPACING, dose_dims)
    assert n_total == total
    assert n_inside == total // 2, f"expected half covered, got {n_inside}/{total}"
    assert abs(fraction - 0.5) < 1e-9
    assert fraction < utils.DOSE_COVERAGE_WARN_THRESHOLD


def test_structure_entirely_outside_reports_zero():
    mask, total = _mask((0, 5), (8, 16), (5, 12))
    # Dose grid starts well past the structure in x.
    dose_origin = (_world(0, 20), CT_ORIGIN[1], CT_ORIGIN[2])
    fraction, n_total, n_inside = utils.dose_grid_coverage(
        mask, dose_origin, CT_SPACING, (10, CT_DIMS[1], CT_DIMS[2]))
    assert n_total == total
    assert n_inside == 0
    assert fraction == 0.0


def test_cropping_on_the_slice_axis_is_detected():
    # The realistic TOPAS case: the scorer covers fewer slices than the CT.
    mask, total = _mask((10, 20), (8, 16), (4, 12))
    dose_origin = (CT_ORIGIN[0], CT_ORIGIN[1], _world(2, 8))
    fraction, n_total, n_inside = utils.dose_grid_coverage(
        mask, dose_origin, CT_SPACING, (CT_DIMS[0], CT_DIMS[1], 10))
    # Slices 8..11 of 4..11 survive: half the structure.
    assert n_inside == total // 2
    assert fraction < utils.DOSE_COVERAGE_WARN_THRESHOLD


def test_empty_mask_is_not_a_division_error():
    mask, total = _mask((0, 0), (0, 0), (0, 0))
    assert total == 0
    assert utils.dose_grid_coverage(mask, CT_ORIGIN, CT_SPACING, CT_DIMS) == (0.0, 0, 0)


def test_coarser_dose_grid_still_reports_full_coverage():
    # A dose grid 4x coarser but spanning the CT must not look like truncation.
    mask, total = _mask((10, 20), (8, 16), (5, 12))
    coarse_spacing = tuple(s * 4 for s in CT_SPACING)
    coarse_dims = tuple(int(np.ceil(d / 4)) + 1 for d in CT_DIMS)
    fraction, _, _ = utils.dose_grid_coverage(
        mask, CT_ORIGIN, coarse_spacing, coarse_dims)
    assert fraction == 1.0, f"coarse grid falsely reported truncation ({fraction})"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for fn in tests:
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {fn.__name__}: {exc}")
        else:
            print(f"pass  {fn.__name__}")
    print("\nall passed" if not failures else f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)
