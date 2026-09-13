import copy
import datetime
import json
import math
import os
from pathlib import Path

import numpy as np
import pydicom
import vtk

# ---------------------------------------------------------------------------
# Recent files manager
# ---------------------------------------------------------------------------


class RecentFilesManager:
    """JSON-backed recent files tracker used by the FLASH TPS home page."""

    CATEGORIES = ("ct", "dose", "rtstruct")

    def __init__(self, max_items=5):
        self.max_items = max_items
        self._storage = Path.home() / ".ct_viewer" / "recent_files.json"
        self.data: dict[str, list[str]] = {c: [] for c in self.CATEGORIES}
        self._load()

    def _load(self):
        try:
            payload = json.loads(self._storage.read_text())
            for c in self.CATEGORIES:
                vals = payload.get(c, [])
                if isinstance(vals, list):
                    self.data[c] = [str(v) for v in vals if v]
        except Exception:
            pass

    def _save(self):
        try:
            self._storage.parent.mkdir(parents=True, exist_ok=True)
            self._storage.write_text(json.dumps(self.data, indent=2))
        except OSError:
            pass

    def add(self, category, path):
        if category not in self.data or not path:
            return
        path = str(path)
        entries = self.data[category]
        if path in entries:
            entries.remove(path)
        entries.insert(0, path)
        del entries[self.max_items:]
        self._save()

    def get(self, category):
        return list(self.data.get(category, []))


# ---------------------------------------------------------------------------
# Small VTK helpers
# ---------------------------------------------------------------------------


def make_lut(lo, hi):
    lut = vtk.vtkLookupTable()
    lut.SetRange(lo, hi)
    lut.SetValueRange(0.0, 1.0)
    lut.SetSaturationRange(0.0, 0.0)
    lut.SetRampToLinear()
    lut.Build()
    return lut


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def make_ruler_axis(color=(0.5, 1.0, 0.5)):
    axis = vtk.vtkAxisActor2D()
    axis.GetPoint1Coordinate().SetCoordinateSystemToWorld()
    axis.GetPoint2Coordinate().SetCoordinateSystemToWorld()
    axis.GetProperty().SetColor(*color)
    axis.GetLabelTextProperty().SetColor(*color)
    axis.GetTitleTextProperty().SetColor(*color)
    axis.SetTitle("mm")
    axis.SetLabelFormat("%.0f")
    axis.RulerModeOff()
    axis.SetTickLength(5)
    axis.SetFontFactor(0.6)
    axis.AdjustLabelsOff()
    return axis

# ---------------------------------------------------------------------------
# Volume load (SimpleITK-backed) — canonical LPS for DICOM, NIfTI, masks
# ---------------------------------------------------------------------------

def _sitk_to_vtk_image(sitk_img):
    """Convert a SimpleITK image (assumed LPS-canonical) to vtkImageData.

    sitk arrays are (z, y, x) C-contiguous, which matches vtkImageData's
    scalar indexing (i + j*nx + k*nx*ny), so a plain ravel is the right
    pixel buffer.
    """
    import SimpleITK as sitk
    from vtk.util import numpy_support

    arr = sitk.GetArrayFromImage(sitk_img)
    vtk_img = vtk.vtkImageData()
    vtk_img.SetDimensions(arr.shape[2], arr.shape[1], arr.shape[0])
    vtk_img.SetSpacing(*sitk_img.GetSpacing())
    vtk_img.SetOrigin(*sitk_img.GetOrigin())
    flat = np.ascontiguousarray(arr).ravel()
    vtk_arr = numpy_support.numpy_to_vtk(
        flat,
        deep=True,
        array_type=numpy_support.get_vtk_array_type(arr.dtype),
    )
    vtk_img.GetPointData().SetScalars(vtk_arr)
    return vtk_img


def _sitk_lps_fgn(sitk_img):
    """Extract (F, G, N) LPS direction columns from a sitk image already in LPS."""
    d = sitk_img.GetDirection()
    return [d[0], d[3], d[6]], [d[1], d[4], d[7]], [d[2], d[5], d[8]]


def read_dicom_to_vtk(path):
    """Read a DICOM series, return (vtkImageData, F, G, N) in canonical LPS.

    Uses SimpleITK's ImageSeriesReader (sorts by IPP-along-normal per the
    SITK docs) and reorients to LPS, so F, G, N are columns of the LPS
    direction matrix and voxel(0,0,0) sits at GetOrigin() in patient
    coordinates. Pixel values are in HU (rescale already applied by sitk).
    """
    import SimpleITK as sitk

    files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path)))
    if not files:
        raise FileNotFoundError(f"No DICOM series found in {path}")
    img = sitk.DICOMOrient(sitk.ReadImage(files), "LPS")
    return _sitk_to_vtk_image(img), *_sitk_lps_fgn(img)


def read_nifti_to_vtk(path):
    """Read a NIfTI file, return (vtkImageData, F, G, N) in canonical LPS.

    Symmetric with read_dicom_to_vtk so segmentation masks and CT/dose
    NIfTIs sit in the same LPS frame as the DICOM-loaded CT.
    vtkNIFTIImageReader leaves origin at (0,0,0) and skips reorientation;
    sitk handles both correctly.
    """
    import SimpleITK as sitk

    img = sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")
    return _sitk_to_vtk_image(img), *_sitk_lps_fgn(img)


# ---------------------------------------------------------------------------
# Orientation helpers
# ---------------------------------------------------------------------------

def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]

def normalize(v):
    n = (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5
    return [x / n for x in v] if n > 1e-9 else list(v)

def lps_to_label(v):
    """Dominant anatomical letter for a direction vector in DICOM LPS space.
    LPS: X+=Left, Y+=Posterior, Z+=Superior."""
    pos = ["L", "P", "S"]
    neg = ["R", "A", "I"]
    i = max(range(3), key=lambda k: abs(v[k]))
    return pos[i] if v[i] >= 0 else neg[i]

def extract_orientation(reader):
    """Return (F, G, N) LPS unit vectors from a vtkNIFTIImageReader.

    NIfTI sform/qform maps voxel IJK -> RAS; we negate X and Y to get LPS.
    The reader leaves vtkImageData origin at (0,0,0) and stashes the real
    origin in the sform translation column, so we push it onto the image
    here as a side-effect.

    DICOM is now handled by read_dicom_to_vtk(), not this function.
    """
    if not isinstance(reader, vtk.vtkNIFTIImageReader):
        return [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]

    mat = reader.GetSFormMatrix() or reader.GetQFormMatrix()
    if mat is None:
        return [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]

    F = normalize([-mat.GetElement(0, 0), -mat.GetElement(1, 0), mat.GetElement(2, 0)])
    G = normalize([-mat.GetElement(0, 1), -mat.GetElement(1, 1), mat.GetElement(2, 1)])
    N = normalize([-mat.GetElement(0, 2), -mat.GetElement(1, 2), mat.GetElement(2, 2)])
    out = reader.GetOutput()
    if out is not None:
        out.SetOrigin(
            -mat.GetElement(0, 3),
            -mat.GetElement(1, 3),
            mat.GetElement(2, 3),
        )

    return F, G, N

def edge_labels(dc_tuple, F, G, N):
    """Compute anatomical edge labels for an MPR view.

    dc_tuple:  reslice direction cosines in image space
               (right_x,y,z, up_x,y,z, normal_x,y,z)
    Image axes map to patient LPS via: image-X→F, image-Y→G, image-Z→N.
    Returns dict {'L', 'R', 'T', 'B'} — left/right/top/bottom of the display.
    """
    r_img = dc_tuple[0:3]
    u_img = dc_tuple[3:6]

    def to_lps(v):
        return [v[0] * F[k] + v[1] * G[k] + v[2] * N[k] for k in range(3)]

    r_lps = to_lps(r_img)
    u_lps = to_lps(u_img)
    return {
        "R": lps_to_label(r_lps),
        "L": lps_to_label([-x for x in r_lps]),
        "T": lps_to_label(u_lps),
        "B": lps_to_label([-x for x in u_lps]),
    }

# ---------------------------------------------------------------------------
# MPR and Ruler logic
# ---------------------------------------------------------------------------

def get_mpr_params(view_name, F, G, N, image):
    if view_name == "Axial":
        r_lps = np.array([1, 0, 0], dtype=float)
        u_lps = np.array([0, -1, 0], dtype=float)
        n_lps = np.array([0, 0, -1], dtype=float)
    elif view_name == "Coronal":
        r_lps = np.array([1, 0, 0], dtype=float)
        u_lps = np.array([0, 0, 1], dtype=float)
        n_lps = np.array([0, -1, 0], dtype=float)
    else:  # Sagittal
        r_lps = np.array([0, 1, 0], dtype=float)
        u_lps = np.array([0, 0, 1], dtype=float)
        n_lps = np.array([1, 0, 0], dtype=float)

    M = np.column_stack((F, G, N))
    try:
        M_inv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        M_inv = M.T

    r_img = M_inv @ r_lps
    u_img = M_inv @ u_lps

    r_img /= np.linalg.norm(r_img)
    u_img /= np.linalg.norm(u_img)

    n_img = np.cross(r_img, u_img)
    n_img /= np.linalg.norm(n_img)

    # Ensure perfect orthogonality
    u_img = np.cross(n_img, r_img)
    u_img /= np.linalg.norm(u_img)

    dc = tuple(r_img.tolist() + u_img.tolist() + n_img.tolist())
    axis = int(np.argmax(np.abs(n_img)))

    bounds = image.GetBounds()
    corners = np.array(
        [
            [bounds[0], bounds[2], bounds[4]],
            [bounds[1], bounds[2], bounds[4]],
            [bounds[0], bounds[3], bounds[4]],
            [bounds[1], bounds[3], bounds[4]],
            [bounds[0], bounds[2], bounds[5]],
            [bounds[1], bounds[2], bounds[5]],
            [bounds[0], bounds[3], bounds[5]],
            [bounds[1], bounds[3], bounds[5]],
        ]
    )

    projections = corners @ n_img
    bounds_min = float(np.min(projections))
    bounds_max = float(np.max(projections))

    spacing = image.GetSpacing()
    spacing_n = abs(spacing[axis])

    return {
        "dc": dc,
        "axis": axis,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "spacing_n": spacing_n,
        "n_img": n_img.tolist(),
    }

def update_rulers(bottom_axis, left_axis, bounds):
    xMin, xMax, yMin, yMax, zMin, zMax = bounds
    offset = max(xMax - xMin, yMax - yMin) * 0.05

    # Bottom axis (X-axis)
    half_w = (xMax - xMin) / 2.0
    cx = (xMin + xMax) / 2.0
    first_val_x = math.ceil(-half_w / 10.0) * 10
    last_val_x = math.floor(half_w / 10.0) * 10
    num_labels_x = int(round((last_val_x - first_val_x) / 10.0)) + 1
    if num_labels_x < 2:
        num_labels_x = 2

    bottom_axis.GetPoint1Coordinate().SetValue(cx + first_val_x, yMin - offset, zMin)
    bottom_axis.GetPoint2Coordinate().SetValue(cx + last_val_x, yMin - offset, zMin)
    bottom_axis.SetRange(first_val_x, last_val_x)
    bottom_axis.SetNumberOfLabels(num_labels_x)

    # Left axis (Y-axis)
    half_h = (yMax - yMin) / 2.0
    cy = (yMin + yMax) / 2.0
    first_val_y = math.ceil(-half_h / 10.0) * 10
    last_val_y = math.floor(half_h / 10.0) * 10
    num_labels_y = int(round((last_val_y - first_val_y) / 10.0)) + 1
    if num_labels_y < 2:
        num_labels_y = 2

    left_axis.GetPoint1Coordinate().SetValue(xMin - offset, cy + last_val_y, zMin)
    left_axis.GetPoint2Coordinate().SetValue(xMin - offset, cy + first_val_y, zMin)
    left_axis.SetRange(last_val_y, first_val_y)
    left_axis.SetNumberOfLabels(num_labels_y)

def _vtk_to_sitk(image, F, G, N):
    """vtkImageData → SimpleITK image (LPS-internal) with given direction cosines."""
    import SimpleITK as sitk

    dims = image.GetDimensions()
    vtk_arr = image.GetPointData().GetScalars()
    np_vol = np.frombuffer(
        memoryview(vtk_arr),
        dtype=_vtk_to_numpy_dtype(vtk_arr.GetDataType()),
    ).reshape(dims[2], dims[1], dims[0])

    img = sitk.GetImageFromArray(np_vol)
    img.SetSpacing(tuple(float(s) for s in image.GetSpacing()))
    img.SetOrigin(tuple(float(v) for v in image.GetOrigin()))
    img.SetDirection((
        float(F[0]), float(G[0]), float(N[0]),
        float(F[1]), float(G[1]), float(N[1]),
        float(F[2]), float(G[2]), float(N[2]),
    ))
    return img


def save_nifti(image, F, G, N, output_path):
    """Save vtkImageData as NIfTI in canonical LPS orientation.

    SimpleITK is LPS-internal and handles the LPS→RAS sform conversion
    automatically. We canonicalize to "LPS" (right-handed, +determinant)
    before writing so any reader — VTK, nibabel, ITK-SNAP, Slicer — reads
    back the same sform without qfac ambiguity.
    """
    import SimpleITK as sitk

    img = sitk.DICOMOrient(_vtk_to_sitk(image, F, G, N), "LPS")
    sitk.WriteImage(img, output_path)
    print(f"Saved NIfTI → {output_path}")


def save_dicom(image, F, G, N, output_dir, source_reader=None, dicom_series_path=None):
    """Save a DICOM series in the current orientation.

    If `dicom_series_path` is the original source folder, original tags are
    preserved per-slice (only IPP/IOP/UIDs/PixelData are updated). Otherwise
    a minimal CT series is built from the VTK pixel buffer.
    """
    os.makedirs(output_dir, exist_ok=True)
    if dicom_series_path and os.path.isdir(dicom_series_path):
        _save_dicom_with_metadata(image, F, G, N, dicom_series_path, output_dir)
    else:
        _save_dicom_from_vtk(image, F, G, N, output_dir)
    print(f"Saved DICOM series → {output_dir}/")


def _save_dicom_with_metadata(image, F, G, N, src_dir, output_dir):
    """Write DICOM at the new orientation while preserving per-slice tags.

    Builds a SimpleITK image from the (already-reoriented) VTK volume, then
    deep-copies tags from each original DICOM file, swapping in the new
    IPP/IOP/UIDs and pixel data.
    """
    import SimpleITK as sitk

    src_files = sorted(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(src_dir))
    if not src_files:
        raise RuntimeError(f"No DICOM series found in {src_dir}")

    img = _vtk_to_sitk(image, F, G, N)
    # Reorient so K-axis is along LPS+Z — produces standard axial slices.
    img = sitk.DICOMOrient(img, "LPS")
    vol = sitk.GetArrayViewFromImage(img)
    depth = img.GetDepth()
    d = img.GetDirection()
    iop = [d[0], d[3], d[6], d[1], d[4], d[7]]
    series_uid = pydicom.uid.generate_uid()

    template = pydicom.dcmread(src_files[0])
    for k in range(depth):
        ipp = img.TransformIndexToPhysicalPoint((0, 0, k))
        ds = copy.deepcopy(template)
        ds.file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.1"
        ds.file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        ds.is_implicit_VR, ds.is_little_endian = False, True
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = series_uid
        ds.InstanceNumber = str(k + 1)
        ds.ImagePositionPatient = [str(v) for v in ipp]
        ds.ImageOrientationPatient = [str(v) for v in iop]
        ds.SliceLocation = str(ipp[2])
        ds.Rows, ds.Columns = vol.shape[1], vol.shape[2]
        # vol is in HU (sitk applied RescaleSlope/Intercept on read). Write
        # HU directly as signed int16 and zero out the rescale tags so a
        # reader doesn't double-apply the original intercept.
        ds.RescaleIntercept = "0"
        ds.RescaleSlope = "1"
        ds.PixelRepresentation = 1
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelData = vol[k].astype(np.int16).tobytes()
        pydicom.dcmwrite(os.path.join(output_dir, f"CT.{k:04d}.dcm"), ds)


def _save_dicom_from_vtk(image, F, G, N, output_dir):
    """Build a minimal CT DICOM series from the VTK pixel buffer (no source tags)."""
    import SimpleITK as sitk

    img = sitk.DICOMOrient(_vtk_to_sitk(image, F, G, N), "LPS")
    vol = sitk.GetArrayFromImage(img).astype(np.int16)
    sp = img.GetSpacing()
    rows, cols = vol.shape[1], vol.shape[2]

    now = datetime.datetime.now()
    study_uid = pydicom.uid.generate_uid()
    series_uid = pydicom.uid.generate_uid()
    frame_uid = pydicom.uid.generate_uid()

    for k in range(img.GetDepth()):
        ipp = img.TransformIndexToPhysicalPoint((0, 0, k))

        file_meta = pydicom.dataset.FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.1"

        ds = pydicom.dataset.FileDataset(
            None, {}, file_meta=file_meta, preamble=b"\x00" * 128
        )
        ds.is_implicit_VR, ds.is_little_endian = False, True
        ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.StudyDate = now.strftime("%Y%m%d")
        ds.StudyTime = now.strftime("%H%M%S.%f")
        ds.SeriesDescription = "Exported from CT Viewer"
        ds.PatientName = "Anonymous"
        ds.PatientID = "ANON001"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.InstanceNumber = str(k + 1)
        ds.ImagePositionPatient = [str(v) for v in ipp]
        ds.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
        ds.SliceLocation = str(ipp[2])
        ds.SliceThickness = str(sp[2])
        ds.PixelSpacing = [str(sp[1]), str(sp[0])]
        ds.RescaleIntercept = "0.0"
        ds.RescaleSlope = "1.0"
        ds.RescaleType = "HU"
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.Rows, ds.Columns = rows, cols
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 1
        ds.PixelData = vol[k].tobytes()
        pydicom.dcmwrite(os.path.join(output_dir, f"CT.{k:04d}.dcm"), ds)


def _vtk_to_numpy_dtype(vtk_type):
    """Map VTK scalar type to numpy dtype."""
    mapping = {
        vtk.VTK_SIGNED_CHAR: np.int8,
        vtk.VTK_UNSIGNED_CHAR: np.uint8,
        vtk.VTK_SHORT: np.int16,
        vtk.VTK_UNSIGNED_SHORT: np.uint16,
        vtk.VTK_INT: np.int32,
        vtk.VTK_UNSIGNED_INT: np.uint32,
        vtk.VTK_FLOAT: np.float32,
        vtk.VTK_DOUBLE: np.float64,
    }
    return mapping.get(vtk_type, np.int16)


# ---------------------------------------------------------------------------
# RTSTRUCT mask reorientation
# ---------------------------------------------------------------------------


def rtutils_mask_to_canonical(mask, series_data):
    """Reorient an rt-utils ROI mask into the canonical LPS grid.

    ``rt_utils`` rasterizes contours in the raw DICOM series index space,
    while :func:`read_dicom_to_vtk` canonicalizes the CT with
    ``sitk.DICOMOrient(..., "LPS")``.  Those agree only when the series is
    already LPS-aligned.  For any other patient position (HFP, FFS, FFP, and
    non-axial acquisitions) the reorientation flips or permutes axes, so a
    raw mask stamped onto the canonical geometry comes out mirrored against
    the CT it is supposed to describe -- silently, and plausibly enough to
    survive a visual check on a roughly symmetric subject.

    Running the mask through the *same* sitk operation as the CT keeps the
    two consistent by construction.  Returns a contiguous ``(Z, Y, X)`` uint8
    array.  ``series_data`` is the sorted pydicom dataset list that rt-utils
    rasterized against.

    Because a wrong answer here is invisible, unusable geometry raises rather
    than falling back to raw index order -- the caller reports the ROI instead
    of drawing it.  Only an entirely absent ``series_data`` falls back, and
    the caller's shape check then has to stand behind it.
    """
    # rt-utils yields (Rows, Columns, Slices); sitk and VTK both want (Z, Y, X).
    vol = np.ascontiguousarray(mask.transpose(2, 0, 1).astype(np.uint8))
    if not series_data:
        return vol

    import SimpleITK as sitk

    first = series_data[0]
    iop = [float(v) for v in first.ImageOrientationPatient]
    f_raw, g_raw = iop[0:3], iop[3:6]
    origin = [float(v) for v in first.ImagePositionPatient]
    # DICOM PixelSpacing is [between rows, between columns] = (along G, along F).
    row_spacing, col_spacing = (float(v) for v in first.PixelSpacing)

    if len(series_data) > 1:
        last = [float(v) for v in series_data[-1].ImagePositionPatient]
        delta = [last[k] - origin[k] for k in range(3)]
        span = math.sqrt(sum(d * d for d in delta))
        if span <= 1e-9:
            raise ValueError("series first and last slice share a position")
        # Derived from the actual first/last slice, so this holds whichever
        # way rt-utils sorted the series.
        n_raw = [d / span for d in delta]
        slice_spacing = span / (len(series_data) - 1)
    else:
        n_raw = normalize(cross(f_raw, g_raw))
        slice_spacing = float(getattr(first, "SliceThickness", 1.0) or 1.0)

    img = sitk.GetImageFromArray(vol)
    img.SetSpacing((col_spacing, row_spacing, slice_spacing))
    img.SetOrigin(origin)
    # sitk direction is row-major over a matrix whose columns are the image
    # axis directions -- matching _sitk_lps_fgn above.
    img.SetDirection((
        f_raw[0], g_raw[0], n_raw[0],
        f_raw[1], g_raw[1], n_raw[1],
        f_raw[2], g_raw[2], n_raw[2],
    ))
    oriented = sitk.GetArrayFromImage(sitk.DICOMOrient(img, "LPS"))
    return np.ascontiguousarray(oriented.astype(np.uint8))


# ---------------------------------------------------------------------------
# Dose grid coverage
# ---------------------------------------------------------------------------

# Below this covered fraction a structure is reported as truncated.  Slack is
# for float edge effects only, not for genuinely missing anatomy.
DOSE_COVERAGE_WARN_THRESHOLD = 0.995


def dose_grid_coverage(mask_vtk, dose_origin, dose_spacing, dose_dims):
    """Fraction of a structure mask lying inside the dose grid's extent.

    A TOPAS scorer covers the cropped simulation CT while structures are drawn
    on the full uncropped one, so an ROI can extend past the scored volume.
    Resampling the mask onto the dose grid then silently discards the part
    that falls outside, and the DVH, the reported ROI volume, and any
    normalization anchored on that ROI describe only the covered remainder.

    Returns ``(fraction, n_total, n_inside)`` counted in *mask* voxels, where
    a fraction of 1.0 means the structure is wholly inside the dose grid.
    Both grids are axis-aligned in LPS, so this is an exact box test rather
    than an estimate.  An empty mask returns ``(0.0, 0, 0)``.
    """
    from vtk.util import numpy_support

    dims = mask_vtk.GetDimensions()
    arr = numpy_support.vtk_to_numpy(
        mask_vtk.GetPointData().GetScalars()
    ).reshape(dims[2], dims[1], dims[0]).astype(bool)
    n_total = int(arr.sum())
    if n_total == 0:
        return 0.0, 0, 0

    origin = mask_vtk.GetOrigin()
    spacing = mask_vtk.GetSpacing()
    index_ranges = []
    for axis in range(3):
        step = abs(float(dose_spacing[axis]))
        mask_step = float(spacing[axis])
        if step == 0.0 or mask_step == 0.0:
            return 0.0, n_total, 0
        # Dose samples are voxel centres; the grid reaches half a voxel past
        # the first and last of them.
        low = float(dose_origin[axis]) - 0.5 * step
        high = float(dose_origin[axis]) + (int(dose_dims[axis]) - 0.5) * step
        # Convert the world-space span into mask index space.
        a = (low - origin[axis]) / mask_step
        b = (high - origin[axis]) / mask_step
        if a > b:
            a, b = b, a
        lo = max(0, int(math.ceil(a - 1e-9)))
        hi = min(dims[axis] - 1, int(math.floor(b + 1e-9)))
        if lo > hi:
            return 0.0, n_total, 0
        index_ranges.append(slice(lo, hi + 1))

    # index_ranges is ordered (X, Y, Z); arr is (Z, Y, X).
    n_inside = int(arr[index_ranges[2], index_ranges[1], index_ranges[0]].sum())
    return n_inside / n_total, n_total, n_inside
