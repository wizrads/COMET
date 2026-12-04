"""Regression test for TPS-010 — RTSTRUCT masks must land on the canonical CT.

Each case builds a synthetic non-square series carrying an asymmetric marker,
derives the mask ``rt_utils`` would have produced, and checks that the
reoriented mask lands exactly on the marker voxels of the canonicalized CT.
Without the reorientation, HFP comes out mirrored and coronal acquisition
comes out with permuted dimensions.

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
    # Pins the slice normal being derived from the first and last slice.
    "descending slice order": ([1, 0, 0, 0, 1, 0], -1),
    # Permutes the grid dimensions, not just their signs.
    "coronal acquisition": ([1, 0, 0, 0, 0, 1], +1),
}


def _save_as(ds, path):
    """Write a full-format Part-10 file on both pydicom 2.x and 3.x."""
    try:
        ds.save_as(path, enforce_file_format=True)      # pydicom >= 3.0
    except TypeError:
        ds.save_as(path, write_like_original=False)     # pydicom 2.x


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
        _save_as(ds, os.path.join(directory, f"slice{k:03d}.dcm"))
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
    finally:
        shutil.rmtree(directory)


def test_rtstruct_masks_follow_ct_canonicalization():
    for label, (iop, z_sign) in CASES.items():
        check_case(label, iop, z_sign)


def test_dicom_nifti_orientation_and_flip_rotate_roundtrip(tmp_path):
    """Verify save_nifti, save_dicom (fallback + metadata), NIfTI extract_orientation, and F/G/N flips/rotations."""
    import vtk

    src_dir = tmp_path / "hfp_series"
    src_dir.mkdir()
    _write_series(str(src_dir), [-1, 0, 0, 0, -1, 0], +1)

    src_sitk = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(src_dir)))
    src_lps = sitk.DICOMOrient(src_sitk, "LPS")

    def _assert_same_lps(expected_img, actual_img):
        assert all(abs(a - b) < 1e-3 for a, b in zip(expected_img.GetDirection(), actual_img.GetDirection()))
        assert all(abs(a - b) < 1e-3 for a, b in zip(expected_img.GetSpacing(), actual_img.GetSpacing()))
        assert all(abs(a - b) < 1e-2 for a, b in zip(expected_img.GetOrigin(), actual_img.GetOrigin()))
        assert np.array_equal(sitk.GetArrayFromImage(expected_img), sitk.GetArrayFromImage(actual_img))

    vtk_img, F, G, N = utils.read_dicom_to_vtk(str(src_dir))

    # 1. DICOM -> save_nifti -> NIfTI
    nii_out = tmp_path / "rt.nii.gz"
    utils.save_nifti(vtk_img, F, G, N, str(nii_out))
    _assert_same_lps(src_lps, sitk.DICOMOrient(sitk.ReadImage(str(nii_out)), "LPS"))

    # 2. DICOM -> save_dicom (fallback & metadata-preserving) -> DICOM
    dcm_fallback = tmp_path / "dcm_fallback"
    utils.save_dicom(vtk_img, F, G, N, str(dcm_fallback))
    _assert_same_lps(
        src_lps,
        sitk.DICOMOrient(sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(dcm_fallback))), "LPS"),
    )

    dcm_meta = tmp_path / "dcm_meta"
    utils.save_dicom(vtk_img, F, G, N, str(dcm_meta), dicom_series_path=str(src_dir))
    _assert_same_lps(
        src_lps,
        sitk.DICOMOrient(sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(dcm_meta))), "LPS"),
    )

    # 3. NIfTI via vtkNIFTIImageReader + extract_orientation -> save_nifti & save_dicom
    reader = vtk.vtkNIFTIImageReader()
    reader.SetFileName(str(nii_out))
    reader.Update()
    Fn, Gn, Nn = utils.extract_orientation(reader)
    nii_rt2 = tmp_path / "nii_rt2.nii.gz"
    utils.save_nifti(reader.GetOutput(), Fn, Gn, Nn, str(nii_rt2))
    _assert_same_lps(src_lps, sitk.DICOMOrient(sitk.ReadImage(str(nii_rt2)), "LPS"))

    # 4. Panel flip (X: F -> -F) and 90-deg rotation (Z: F, G = G, -F) round-trip cleanly
    src_arr = sitk.GetArrayFromImage(src_lps)
    flip_x_path = tmp_path / "flip_x.nii.gz"
    utils.save_nifti(vtk_img, [-v for v in F], G, N, str(flip_x_path))
    got_flip_x = sitk.GetArrayFromImage(sitk.DICOMOrient(sitk.ReadImage(str(flip_x_path)), "LPS"))
    assert np.array_equal(got_flip_x, np.flip(src_arr, axis=2))

    rot_z_path = tmp_path / "rot_z.nii.gz"
    Fr, Gr, Nr = list(G), [-v for v in F], list(N)
    utils.save_nifti(vtk_img, Fr, Gr, Nr, str(rot_z_path))
    expected_rot = sitk.GetArrayFromImage(sitk.DICOMOrient(utils._vtk_to_sitk(vtk_img, Fr, Gr, Nr), "LPS"))
    got_rot = sitk.GetArrayFromImage(sitk.DICOMOrient(sitk.ReadImage(str(rot_z_path)), "LPS"))
    assert np.array_equal(got_rot, expected_rot)


if __name__ == "__main__":
    for name, (orientation, sign) in CASES.items():
        check_case(name, orientation, sign)
        print(f"pass  {name}")
