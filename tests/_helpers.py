"""Headless shared constants and synthetic test data builders for pytest."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA_DIR = Path(REPO) / "data"

FORBIDDEN_UI_SUBSTRINGS = (
    "RTStruct",
    "RT Structs",
    "RTSTRUCT",
    "RTDose",
    "NIfTI Seg",
    "Color wash",
    "...",
    "->",
    "→",
    "(cc)",
)


def make_vtk_mask(dims, spacing, origin, x_sl, y_sl, z_sl):
    """Build a uint8 vtkImageData binary mask on the given grid."""
    import vtk
    from vtkmodules.util.numpy_support import numpy_to_vtk

    vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    vol[z_sl, y_sl, x_sl] = 1
    img = vtk.vtkImageData()
    img.SetDimensions(*dims)
    img.SetSpacing(*spacing)
    img.SetOrigin(*origin)
    img.GetPointData().SetScalars(
        numpy_to_vtk(
            np.ascontiguousarray(vol).ravel(),
            deep=True,
            array_type=vtk.VTK_UNSIGNED_CHAR,
        )
    )
    return img


def make_vtk_ct(dims=(16, 16, 10), spacing=(0.5, 0.5, 1.0), origin=(0.0, 0.0, 0.0), fill=None):
    """Build a synthetic vtkImageData CT volume."""
    import vtk
    from vtkmodules.util.numpy_support import numpy_to_vtk

    if fill is None:
        vol = np.linspace(-800, 600, dims[0] * dims[1] * dims[2], dtype=np.int16).reshape(
            dims[2], dims[1], dims[0]
        )
    else:
        vol = np.full((dims[2], dims[1], dims[0]), fill, dtype=np.int16)
    img = vtk.vtkImageData()
    img.SetDimensions(*dims)
    img.SetSpacing(*spacing)
    img.SetOrigin(*origin)
    img.GetPointData().SetScalars(
        numpy_to_vtk(
            np.ascontiguousarray(vol).ravel(),
            deep=True,
            array_type=vtk.VTK_SHORT,
        )
    )
    return img


def write_synthetic_nifti_ct(
    path: str | Path,
    shape_zyx: tuple[int, int, int] = (12, 20, 20),
    spacing_xyz: tuple[float, float, float] = (0.5, 0.5, 1.0),
    origin_lps: tuple[float, float, float] = (-5.0, -5.0, -6.0),
    *,
    body_hu: int = 45,
) -> Path:
    """Write a canonical LPS int16 NIfTI CT phantom with an interior soft-tissue box."""
    import SimpleITK as sitk

    nz, ny, nx = shape_zyx
    arr = np.full(shape_zyx, -900, dtype=np.int16)
    arr[max(1, nz // 5) : max(2, nz - nz // 5), max(1, ny // 5) : max(2, ny - ny // 5), max(1, nx // 5) : max(2, nx - nx // 5)] = body_hu
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing_xyz)
    img.SetOrigin(origin_lps)
    out = Path(path)
    sitk.WriteImage(img, str(out))
    return out


def write_synthetic_nifti_seg(
    path: str | Path,
    seg_zyx: np.ndarray,
    spacing_xyz: tuple[float, float, float] = (0.5, 0.5, 1.0),
    origin_lps: tuple[float, float, float] = (-5.0, -5.0, -6.0),
) -> Path:
    """Write a canonical LPS uint8 labelmap NIfTI."""
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(np.asarray(seg_zyx, dtype=np.uint8))
    img.SetSpacing(spacing_xyz)
    img.SetOrigin(origin_lps)
    out = Path(path)
    sitk.WriteImage(img, str(out))
    return out


def write_synthetic_dicom_ct(
    directory: str | Path,
    shape_zyx: tuple[int, int, int] = (10, 16, 16),
    spacing_xyz: tuple[float, float, float] = (0.5, 0.5, 1.0),
    origin_lps: tuple[float, float, float] = (-4.0, -4.0, 0.0),
) -> Path:
    """Write a small canonical LPS DICOM CT series readable by read_dicom_arrays/read_dicom_to_vtk."""
    import utils

    nz, ny, nx = shape_zyx
    hu = np.full(shape_zyx, -900, dtype=np.int16)
    hu[max(1, nz // 5) : max(2, nz - nz // 5), max(1, ny // 5) : max(2, ny - ny // 5), max(1, nx // 5) : max(2, nx - nx // 5)] = 45
    out_dir = Path(directory)
    utils.save_dicom(
        utils.arrays_to_vtk_image(hu, spacing_xyz, origin_lps),
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        str(out_dir),
    )
    return out_dir


def write_rtdose_dcm(
    path: str | Path,
    grid_zyx: np.ndarray,
    *,
    origin_lps: tuple[float, float, float] = (-5.0, -5.0, 0.0),
    spacing_xyz: tuple[float, float, float] = (0.5, 0.5, 1.0),
    bits: int = 32,
    two_d_if_single_slice: bool = False,
) -> Path:
    """Write a canonical LPS DICOM RT Dose file (32-bit or 16-bit) in Gy."""
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, RTDoseStorage, generate_uid

    arr = np.maximum(np.asarray(grid_zyx, dtype=np.float64), 0.0)
    nz, ny, nx = arr.shape
    sx, sy, sz = spacing_xyz

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = RTDoseStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    out = Path(path)
    ds = FileDataset(str(out), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.Modality = "RTDOSE"
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "PLAN"
    ds.Rows = int(ny)
    ds.Columns = int(nx)
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelRepresentation = 0
    ds.ImagePositionPatient = [float(v) for v in origin_lps]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [float(sy), float(sx)]
    if two_d_if_single_slice and nz == 1:
        ds.SliceThickness = float(sz)
    else:
        ds.NumberOfFrames = int(nz)
        ds.FrameIncrementPointer = (0x3004, 0x000C)
        ds.GridFrameOffsetVector = [float(i * sz) for i in range(nz)]

    peak = float(arr.max()) if arr.size else 0.0
    if bits == 16:
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        scale = (peak / 60000.0) if peak > 0.0 else 1.0e-6
        quant = np.clip(np.round(arr / scale), 0, 65535).astype(np.uint16)
    else:
        ds.BitsAllocated = 32
        ds.BitsStored = 32
        ds.HighBit = 31
        max_uint = float((1 << 31) - 1)
        scale = (peak / max_uint) if peak > 0.0 else 1.0e-12
        quant = (
            np.rint(arr / scale).clip(0.0, max_uint).astype(np.uint32)
            if peak > 0.0
            else np.zeros_like(arr, dtype=np.uint32)
        )
    if two_d_if_single_slice and nz == 1:
        quant = quant[0]

    ds.DoseGridScaling = float(scale)
    ds.PixelData = np.ascontiguousarray(quant).tobytes()
    try:
        pydicom.dcmwrite(str(out), ds, enforce_file_format=True)
    except TypeError:
        pydicom.dcmwrite(str(out), ds, write_like_original=False)
    return out


def write_sample_phsp(tmp_path: Path, stem: str = "sample_beam", orig_hist: int = 100) -> Path:
    """Write a minimal TOPAS ASCII phase space (.phsp + .header) pair."""
    phsp = tmp_path / f"{stem}.phsp"
    hdr = tmp_path / f"{stem}.header"
    phsp.write_text("0.0 0.0 57.4 0.0 0.0 13.8 1.0 11 0 1\n", encoding="utf-8")
    hdr.write_text(
        "TOPAS ASCII Phase Space\n\n"
        f"Number of Original Histories: {orig_hist}\n"
        f"Number of Original Histories that Reached Phase Space: {orig_hist}\n"
        f"Number of Scored Particles: {orig_hist + 11}\n"
        "Maximum Kinetic Energy of e-: 9.152 MeV\n",
        encoding="utf-8",
    )
    return phsp
