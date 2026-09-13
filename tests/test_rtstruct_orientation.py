"""Regression test for TPS-010 — RTSTRUCT masks must land on the canonical CT.

``read_dicom_to_vtk()`` canonicalizes the CT with ``sitk.DICOMOrient(.., "LPS")``
while ``rt_utils`` rasterizes contours in raw DICOM index order.  Before the
fix, the raw mask was stamped straight onto the canonical geometry, which is
correct only for an already-LPS-aligned series — HFP and FFS came out mirrored.

Each case builds a synthetic non-square series carrying an asymmetric marker,
derives the mask ``rt_utils`` would have produced, and checks that the
reoriented mask lands exactly on the marker voxels of the canonicalized CT.

Run directly (``python tests/test_rtstruct_orientation.py``) or under pytest.
Needs numpy, pydicom, SimpleITK and vtk — no Qt, so it runs headless.
"""

import os
import shutil
import sys
import tempfile

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils  # noqa: E402

ROWS, COLS, NSLICES = 24, 17, 9          # non-square, like the mouse CT
ROW_SPACING, COL_SPACING, SLICE_SPACING = 0.7, 0.4, 0.6

# (ImageOrientationPatient, slice-order sign)
CASES = {
    "HFS (identity)": ([1, 0, 0, 0, 1, 0], +1),
    "HFP (X,Y flipped)": ([-1, 0, 0, 0, -1, 0], +1),
    "FFS (X flipped)": ([-1, 0, 0, 0, 1, 0], +1),
    "descending slice order": ([1, 0, 0, 0, 1, 0], -1),
    "coronal acquisition": ([1, 0, 0, 0, 0, 1], +1),
}


def _write_series(directory, iop, z_sign):
    """Write a synthetic CT series; return its raw (Z, Y, X) marker volume."""
    f = np.array(iop[0:3], float)
    g = np.array(iop[3:6], float)
    normal = np.cross(f, g) * z_sign

    volume = np.zeros((NSLICES, ROWS, COLS), np.uint8)
    volume[1:3, 2:9, 1:4] = 1          # asymmetric in all three axes

    study, series = generate_uid(), generate_uid()
    origin = np.array([13.0, -27.0, 5.0])
    for k in range(NSLICES):
        ds = FileDataset(None, Dataset(), file_meta=Dataset(), preamble=b"\0" * 128)
        ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study, series
        ds.Modality, ds.PatientID, ds.PatientName = "CT", "TEST", "TEST"
        ds.Rows, ds.Columns = ROWS, COLS
        ds.PixelSpacing = [ROW_SPACING, COL_SPACING]
        ds.SliceThickness = SLICE_SPACING
        ds.ImageOrientationPatient = [float(v) for v in iop]
        ds.ImagePositionPatient = [float(v) for v in origin + normal * (k * SLICE_SPACING)]
        ds.InstanceNumber = k + 1
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept, ds.RescaleSlope = 0.0, 1.0
        ds.PixelData = (volume[k].astype(np.int16) * 1000).tobytes()
        ds.save_as(os.path.join(directory, f"slice{k:03d}.dcm"), enforce_file_format=True)
    return volume


def _canonical_marker(vtk_image):
    """The marker as the canonicalized CT holds it, in (Z, Y, X)."""
    from vtk.util import numpy_support

    dims = vtk_image.GetDimensions()
    scalars = numpy_support.vtk_to_numpy(vtk_image.GetPointData().GetScalars())
    return (scalars.reshape(dims[2], dims[1], dims[0]) > 500).astype(np.uint8)


def _rtutils_mask(raw_volume, series_data):
    """The (Rows, Columns, Slices) array rt_utils would hand back."""
    order = [int(ds.InstanceNumber) - 1 for ds in series_data]
    return raw_volume[order].transpose(1, 2, 0)


def check_case(label, iop, z_sign):
    directory = tempfile.mkdtemp()
    try:
        raw_volume = _write_series(directory, iop, z_sign)
        vtk_image, _, _, _ = utils.read_dicom_to_vtk(directory)
        expected = _canonical_marker(vtk_image)

        files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(directory))
        series_data = [pydicom.dcmread(f) for f in files]
        mask = _rtutils_mask(raw_volume, series_data)

        got = utils.rtutils_mask_to_canonical(mask, series_data)
        assert got.shape == expected.shape, (
            f"{label}: mask grid {got.shape} != CT grid {expected.shape}"
        )
        assert np.array_equal(got, expected), f"{label}: mask misaligned with CT"

        # The pre-fix behaviour, kept so the test fails loudly if the
        # reorientation is ever quietly dropped again.
        naive = np.ascontiguousarray(mask.transpose(2, 0, 1))
        return naive.shape == expected.shape and np.array_equal(naive, expected)
    finally:
        shutil.rmtree(directory)


def test_rtstruct_masks_follow_ct_canonicalization():
    caught = 0
    for label, (iop, z_sign) in CASES.items():
        if not check_case(label, iop, z_sign):
            caught += 1
    assert caught, "expected at least one orientation where the old code was wrong"


if __name__ == "__main__":
    failures = 0
    for name, (orientation, sign) in CASES.items():
        try:
            old_ok = check_case(name, orientation, sign)
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {name}: {exc}")
        else:
            print(f"pass  {name:24s} (pre-fix code: {'ok' if old_ok else 'MIRRORED'})")
    print("\nall passed" if not failures else f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)
