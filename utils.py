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
    lut.SetRange(float(lo), float(hi))
    lut.SetValueRange(0.0, 1.0)
    lut.SetSaturationRange(0.0, 0.0)
    lut.SetRampToLinear()
    lut.Build()
    return lut


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def make_ruler_axis(color=(0.72, 0.76, 0.82)):
    rgb = tuple(float(c) for c in color)
    axis = vtk.vtkAxisActor2D()
    axis.GetPoint1Coordinate().SetCoordinateSystemToWorld()
    axis.GetPoint2Coordinate().SetCoordinateSystemToWorld()
    axis.GetProperty().SetColor(*rgb)
    axis.GetProperty().SetLineWidth(1.0)
    for prop in (axis.GetLabelTextProperty(), axis.GetTitleTextProperty()):
        prop.SetColor(*rgb)
        prop.SetFontFamilyToArial()
        prop.BoldOff()
        prop.ItalicOff()
        prop.ShadowOff()
    axis.SetTitle("mm")
    axis.SetLabelFormat("%.0f")
    axis.RulerModeOff()
    axis.SetTickLength(4)
    axis.SetFontFactor(0.65)
    axis.AdjustLabelsOff()
    return axis


# ---------------------------------------------------------------------------
# Volume load (SimpleITK-backed) — canonical LPS for DICOM, NIfTI, masks
# ---------------------------------------------------------------------------


def arrays_to_vtk_image(arr, spacing, origin):
    """Wrap a (Z, Y, X) numpy array as vtkImageData.

    SimpleITK arrays are (Z, Y, X) C-contiguous, matching vtkImageData scalar
    indexing (i + j*nx + k*nx*ny), so a contiguous ravel maps directly.
    """
    from vtk.util import numpy_support

    contig = np.ascontiguousarray(arr)
    vtk_img = vtk.vtkImageData()
    vtk_img.SetDimensions(int(contig.shape[2]), int(contig.shape[1]), int(contig.shape[0]))
    vtk_img.SetSpacing(float(spacing[0]), float(spacing[1]), float(spacing[2]))
    vtk_img.SetOrigin(float(origin[0]), float(origin[1]), float(origin[2]))
    vtk_arr = numpy_support.numpy_to_vtk(
        contig.ravel(),
        deep=True,
        array_type=numpy_support.get_vtk_array_type(contig.dtype),
    )
    vtk_img.GetPointData().SetScalars(vtk_arr)
    return vtk_img


arrays_to_vtk = arrays_to_vtk_image


def _sitk_arrays(sitk_img):
    """Extract (arr, spacing, origin, F, G, N) from an LPS SimpleITK image (no VTK)."""
    import SimpleITK as sitk

    d = sitk_img.GetDirection()
    return (
        sitk.GetArrayFromImage(sitk_img),
        tuple(float(s) for s in sitk_img.GetSpacing()),
        tuple(float(o) for o in sitk_img.GetOrigin()),
        [float(d[0]), float(d[3]), float(d[6])],
        [float(d[1]), float(d[4]), float(d[7])],
        [float(d[2]), float(d[5]), float(d[8])],
    )


def read_dicom_arrays(path):
    """Read a DICOM series in canonical LPS as (arr, spacing, origin, F, G, N).

    Pure SimpleITK + NumPy (zero VTK calls) so it runs safely on worker threads.
    """
    import SimpleITK as sitk

    files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path)))
    if not files:
        raise FileNotFoundError(f"No DICOM series found in {path}")
    return _sitk_arrays(sitk.DICOMOrient(sitk.ReadImage(files), "LPS"))


def repair_nifti_unit_sform_if_needed(nii_or_path):
    """Detect and repair broken unit sform=eye(4) headers when qform/pixdim carries mm spacing.

    Accepts a nibabel image or a NIfTI file path and returns
    ``(repaired_affine_ras_4x4, was_repaired)``. When a nibabel image object is
    passed and repaired, its in-memory sform is updated as well.
    """
    import nibabel as nib

    is_obj = not isinstance(nii_or_path, (str, os.PathLike))
    img = nii_or_path if is_obj else nib.load(str(nii_or_path))
    affine = np.array(img.affine, dtype=np.float64)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if hasattr(img, "get_sform") and hasattr(img, "get_qform"):
        sform, scode = img.get_sform(coded=True)
        qform, qcode = img.get_qform(coded=True)
        off_diag = sform[:3, :3] - np.diag(np.diag(sform[:3, :3]))
        if (
            int(scode) > 0
            and np.allclose(np.abs(np.diag(sform)[:3]), 1.0, atol=1e-3)
            and np.allclose(off_diag, 0.0, atol=1e-3)
            and not np.allclose(zooms, 1.0, atol=1e-3)
        ):
            if int(qcode) > 0 and not np.allclose(np.linalg.norm(qform[:3, :3], axis=0), 1.0, atol=1e-3):
                repaired = np.array(qform, dtype=np.float64)
            else:
                repaired = np.diag([zooms[0], zooms[1], zooms[2], 1.0])
                repaired[:3, 3] = sform[:3, 3]
            if is_obj and hasattr(img, "set_sform"):
                img.set_sform(repaired, code=int(scode))
            return repaired, True
    return affine, False


def nifti_ras_affine_to_lps_geometry(affine_ras, dims_xyz=None, qfac=1.0):
    """Convert a 4x4 NIfTI RAS affine to LPS ``(spacing, origin, F, G, N)``.

    When ``qfac < 0`` and ``dims_xyz`` is supplied, adjusts the slice axis and
    origin to match ``vtkNIFTIImageReader``'s Z-reversed buffer.
    """
    A = np.array(affine_ras, dtype=np.float64)
    if float(qfac) < 0.0 and dims_xyz is not None and int(dims_xyz[2]) > 0:
        A[:3, 3] = A[:3, 3] + (int(dims_xyz[2]) - 1) * A[:3, 2]
        A[:3, 2] = -A[:3, 2]

    col0 = [-float(A[0, 0]), -float(A[1, 0]), float(A[2, 0])]
    col1 = [-float(A[0, 1]), -float(A[1, 1]), float(A[2, 1])]
    col2 = [-float(A[0, 2]), -float(A[1, 2]), float(A[2, 2])]
    spacing = (
        float(math.sqrt(sum(v * v for v in col0))),
        float(math.sqrt(sum(v * v for v in col1))),
        float(math.sqrt(sum(v * v for v in col2))),
    )
    F = normalize(col0)
    G = normalize(col1)
    N = normalize(col2)
    origin = (-float(A[0, 3]), -float(A[1, 3]), float(A[2, 3]))
    return spacing, origin, F, G, N


def lps_to_nifti_ras_affine(F, G, N, spacing_xyz, origin_xyz):
    """Build a 4x4 NIfTI RAS affine from LPS direction cosines, spacing, and origin."""
    sx, sy, sz = float(spacing_xyz[0]), float(spacing_xyz[1]), float(spacing_xyz[2])
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    aff = np.eye(4, dtype=np.float64)
    aff[0, 0], aff[1, 0], aff[2, 0] = -float(F[0]) * sx, -float(F[1]) * sx, float(F[2]) * sx
    aff[0, 1], aff[1, 1], aff[2, 1] = -float(G[0]) * sy, -float(G[1]) * sy, float(G[2]) * sy
    aff[0, 2], aff[1, 2], aff[2, 2] = -float(N[0]) * sz, -float(N[1]) * sz, float(N[2]) * sz
    aff[0, 3], aff[1, 3], aff[2, 3] = -ox, -oy, oz
    return aff


def read_nifti_arrays(path):
    """Read a NIfTI file in canonical LPS as (arr, spacing, origin, F, G, N).

    Pure SimpleITK + NumPy (zero VTK calls), matching read_dicom_arrays.
    Repairs broken unit sform headers when qform/pixdim stores physical mm spacing.
    """
    import SimpleITK as sitk

    sitk_img = sitk.ReadImage(str(path))
    repaired_affine, was_repaired = repair_nifti_unit_sform_if_needed(str(path))
    if was_repaired:
        spacing, origin, F, G, N = nifti_ras_affine_to_lps_geometry(repaired_affine)
        sitk_img.SetSpacing(spacing)
        sitk_img.SetOrigin(origin)
        sitk_img.SetDirection((
            float(F[0]), float(G[0]), float(N[0]),
            float(F[1]), float(G[1]), float(N[1]),
            float(F[2]), float(G[2]), float(N[2]),
        ))
    return _sitk_arrays(sitk.DICOMOrient(sitk_img, "LPS"))


def read_dicom_to_vtk(path):
    """Read a DICOM series in canonical LPS as (vtkImageData, F, G, N)."""
    arr, spacing, origin, F, G, N = read_dicom_arrays(path)
    return arrays_to_vtk_image(arr, spacing, origin), F, G, N


def read_nifti_to_vtk(path):
    """Read a NIfTI file in canonical LPS as (vtkImageData, F, G, N)."""
    arr, spacing, origin, F, G, N = read_nifti_arrays(path)
    return arrays_to_vtk_image(arr, spacing, origin), F, G, N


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
    Image axes map to patient LPS via: image-X to F, image-Y to G, image-Z to N.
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

_RULER_STEPS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)


def _axis_ticks(lo, hi):
    span = max(float(hi - lo), 1e-6)
    half = span / 2.0

    def _score(s):
        q = span / s
        band_dist = 0.0 if 4.0 <= q <= 8.0 else min(abs(q - 4.0), abs(q - 8.0))
        return (band_dist, abs(q - 6.0))

    step = min(_RULER_STEPS, key=_score)
    first = math.ceil(-half / step) * step
    last = math.floor(half / step) * step
    if last <= first:
        first, last, n_labels = -half, half, 2
    else:
        n_labels = max(2, int(round((last - first) / step)) + 1)
    return (lo + hi) / 2.0, first, last, n_labels, step


def update_rulers(bottom_axis, left_axis, bounds):
    xMin, xMax, yMin, yMax, zMin, _zMax = bounds
    offset = max(xMax - xMin, yMax - yMin) * 0.05

    cx, first_x, last_x, n_x, step_x = _axis_ticks(xMin, xMax)
    bottom_axis.GetPoint1Coordinate().SetValue(float(cx + first_x), float(yMin - offset), float(zMin))
    bottom_axis.GetPoint2Coordinate().SetValue(float(cx + last_x), float(yMin - offset), float(zMin))
    bottom_axis.SetRange(float(first_x), float(last_x))
    bottom_axis.SetNumberOfLabels(int(n_x))
    bottom_axis.SetLabelFormat("%.1f" if step_x < 1.0 else "%.0f")

    cy, first_y, last_y, n_y, step_y = _axis_ticks(yMin, yMax)
    left_axis.GetPoint1Coordinate().SetValue(float(xMin - offset), float(cy + last_y), float(zMin))
    left_axis.GetPoint2Coordinate().SetValue(float(xMin - offset), float(cy + first_y), float(zMin))
    left_axis.SetRange(float(last_y), float(first_y))
    left_axis.SetNumberOfLabels(int(n_y))
    left_axis.SetLabelFormat("%.1f" if step_y < 1.0 else "%.0f")

def _vtk_to_sitk(image, F, G, N):
    """vtkImageData to SimpleITK image (LPS-internal) with given direction cosines."""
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

    SimpleITK is LPS-internal and handles the LPS to RAS sform conversion
    automatically. We canonicalize to "LPS" (right-handed, +determinant)
    before writing so any reader — VTK, nibabel, ITK-SNAP, Slicer — reads
    back the same sform without qfac ambiguity.
    """
    import SimpleITK as sitk

    img = sitk.DICOMOrient(_vtk_to_sitk(image, F, G, N), "LPS")
    sitk.WriteImage(img, output_path)
    print(f"Saved NIfTI to {output_path}")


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
    print(f"Saved DICOM series to {output_dir}/")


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
    """Reorient an rt-utils ROI mask onto the CT's canonical LPS grid.

    rt-utils rasterizes in raw DICOM index order; read_dicom_to_vtk() ran the
    CT through sitk.DICOMOrient(.., "LPS").  Putting the mask through the same
    call keeps the two consistent.  Skipping it mirrors structures for HFP/FFS
    -- silently, since a mirrored ROI still looks plausible.
    """
    import SimpleITK as sitk

    # rt-utils yields (Rows, Columns, Slices); sitk and VTK want (Z, Y, X).
    vol = np.ascontiguousarray(mask.transpose(2, 0, 1).astype(np.uint8))
    first = series_data[0]
    iop = [float(v) for v in first.ImageOrientationPatient]
    f, g = iop[0:3], iop[3:6]
    if len(series_data) > 1:
        start = [float(v) for v in first.ImagePositionPatient]
        end = [float(v) for v in series_data[-1].ImagePositionPatient]
        # Taken from the actual first and last slice, so whichever way
        # rt-utils sorted the series is already accounted for.
        n = normalize([e - s for s, e in zip(start, end)])
    else:
        n = normalize(cross(f, g))

    img = sitk.GetImageFromArray(vol)
    # DICOMOrient keys off the direction matrix alone, so spacing and origin
    # do not matter here.  Columns are the image axis directions.
    img.SetDirection((f[0], g[0], n[0], f[1], g[1], n[1], f[2], g[2], n[2]))
    return sitk.GetArrayFromImage(sitk.DICOMOrient(img, "LPS"))


# ---------------------------------------------------------------------------
# Dose grid
# ---------------------------------------------------------------------------

# Below this covered fraction a structure is flagged as truncated.  Slack is
# for float edge effects, not for missing anatomy.
DOSE_COVERAGE_WARN_THRESHOLD = 0.995


def dose_grid_coverage(mask_vtk, dose_origin, dose_spacing, dose_dims):
    """Fraction of a structure mask inside the dose grid (1.0 = fully covered).

    A cropped TOPAS scorer truncates the mask when it is resampled, so the DVH
    would otherwise silently describe only part of the ROI.  Both grids are
    axis-aligned in LPS, so this is an exact box test -- a dose grid coarser
    than the CT must not read as truncation.
    """
    from vtk.util import numpy_support

    dims = mask_vtk.GetDimensions()
    arr = numpy_support.vtk_to_numpy(
        mask_vtk.GetPointData().GetScalars()
    ).reshape(dims[2], dims[1], dims[0])
    n_total = np.count_nonzero(arr)
    if n_total == 0:
        return 0.0

    origin, spacing = mask_vtk.GetOrigin(), mask_vtk.GetSpacing()
    box = []
    for axis in range(3):
        step = abs(float(dose_spacing[axis]))
        # Dose samples are voxel centres; the grid reaches half a voxel past
        # the first and the last one.
        lo = (dose_origin[axis] - 0.5 * step - origin[axis]) / spacing[axis]
        hi = (dose_origin[axis] + (dose_dims[axis] - 0.5) * step
              - origin[axis]) / spacing[axis]
        box.append(slice(max(0, math.ceil(lo)),
                         min(dims[axis], math.floor(hi) + 1)))

    # box is ordered (X, Y, Z); arr is (Z, Y, X).
    return np.count_nonzero(arr[box[2], box[1], box[0]]) / n_total


def resample_mask_to_dose(mask_vtk, dose_origin, dose_spacing, dose_dims):
    """Put a CT-grid structure mask on the dose grid (nearest neighbour).

    Returns (bool mask in (Z, Y, X), coverage fraction).
    """
    from vtk.util import numpy_support

    nx, ny, nz = int(dose_dims[0]), int(dose_dims[1]), int(dose_dims[2])
    reslicer = vtk.vtkImageReslice()
    reslicer.SetInputData(mask_vtk)
    reslicer.SetOutputOrigin(float(dose_origin[0]), float(dose_origin[1]), float(dose_origin[2]))
    reslicer.SetOutputSpacing(float(dose_spacing[0]), float(dose_spacing[1]), float(dose_spacing[2]))
    reslicer.SetOutputExtent(0, nx - 1, 0, ny - 1, 0, nz - 1)
    reslicer.SetInterpolationModeToNearestNeighbor()
    reslicer.Update()
    arr = numpy_support.vtk_to_numpy(
        reslicer.GetOutput().GetPointData().GetScalars()
    ).reshape(nz, ny, nx) > 0
    return arr, dose_grid_coverage(mask_vtk, dose_origin, dose_spacing, dose_dims)


def clip_vtk_image_to_mask(dose_vtk, mask_vtk, out_vtk=None, mask_cache=None):
    """Return a copy of ``dose_vtk`` zeroed outside ``mask_vtk`` without mutating ``dose_vtk``.

    ``mask_cache`` is an optional ``(mask_id, mask_mtime, dims, spacing, origin, mask_zyx)``
    tuple so repeated scale/display updates avoid re-reslicing the structure mask.
    """
    from vtk.util import numpy_support

    dims = tuple(int(d) for d in dose_vtk.GetDimensions())
    spacing = tuple(float(s) for s in dose_vtk.GetSpacing())
    origin = tuple(float(o) for o in dose_vtk.GetOrigin())
    mask_id = id(mask_vtk)
    mask_mtime = int(mask_vtk.GetMTime())

    if (
        mask_cache is not None
        and mask_cache[0] == mask_id
        and mask_cache[1] == mask_mtime
        and mask_cache[2] == dims
        and mask_cache[3] == spacing
        and mask_cache[4] == origin
    ):
        mask_zyx = mask_cache[5]
    else:
        mask_zyx, _ = resample_mask_to_dose(mask_vtk, origin, spacing, dims)
        mask_cache = (mask_id, mask_mtime, dims, spacing, origin, mask_zyx)

    src_scalars = dose_vtk.GetPointData().GetScalars()
    src_arr = numpy_support.vtk_to_numpy(src_scalars).reshape(dims[2], dims[1], dims[0])
    clipped = np.where(mask_zyx, src_arr, np.float32(0.0)).astype(np.float32, copy=False)

    reuse = (
        out_vtk is not None
        and out_vtk.GetDimensions() == dims
        and out_vtk.GetSpacing() == spacing
        and out_vtk.GetOrigin() == origin
    )
    if reuse:
        dst_scalars = out_vtk.GetPointData().GetScalars()
        if (
            dst_scalars is not None
            and dst_scalars.GetDataType() == vtk.VTK_FLOAT
            and dst_scalars.GetNumberOfTuples() == clipped.size
        ):
            dst = np.asarray(memoryview(dst_scalars)).reshape(clipped.shape)
            np.copyto(dst, clipped, casting="unsafe")
            dst_scalars.Modified()
        else:
            vtk_arr = numpy_support.numpy_to_vtk(
                np.ascontiguousarray(clipped).ravel(), deep=True, array_type=vtk.VTK_FLOAT
            )
            out_vtk.GetPointData().SetScalars(vtk_arr)
        out_vtk.Modified()
    else:
        vtk_arr = numpy_support.numpy_to_vtk(
            np.ascontiguousarray(clipped).ravel(), deep=True, array_type=vtk.VTK_FLOAT
        )
        out_vtk = vtk.vtkImageData()
        out_vtk.SetDimensions(*dims)
        out_vtk.SetSpacing(*spacing)
        out_vtk.SetOrigin(*origin)
        out_vtk.GetPointData().SetScalars(vtk_arr)

    return out_vtk, mask_cache


def make_2d_body_stencil(input_port, body_reslice):
    """Clip a 2D VTK image port to >= 0.5 of ``body_reslice``, zeroing exterior."""
    stencil_src = vtk.vtkImageToImageStencil()
    stencil_src.SetInputConnection(body_reslice.GetOutputPort())
    stencil_src.ThresholdByUpper(0.5)
    stencil = vtk.vtkImageStencil()
    stencil.SetInputConnection(input_port)
    stencil.SetStencilConnection(stencil_src.GetOutputPort())
    stencil.SetBackgroundValue(0.0)
    stencil.ReverseStencilOff()
    return stencil_src, stencil


def fmt_dose_legend(val):
    v = float(val)
    if v == 0.0:
        return "0"
    av = abs(v)
    if av >= 10.0:
        return f"{v:.1f}"
    return f"{v:.2f}" if av >= 0.01 else f"{v:.2e}"


def make_overlay_text_actor(text, nx, ny, size=10, color=(0.88, 0.90, 0.94)):
    actor = vtk.vtkTextActor()
    actor.SetInput(str(text))
    p = actor.GetTextProperty()
    p.SetFontFamilyToArial()
    p.SetFontSize(int(size))
    p.SetColor(*(float(c) for c in color))
    p.BoldOff()
    p.ItalicOff()
    p.ShadowOff()
    p.SetJustificationToRight()
    p.SetVerticalJustificationToTop()
    actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    actor.SetPosition(float(nx), float(ny))
    actor.PickableOff()
    return actor


def style_dose_scalar_bar(sb, lut, is_rate=False):
    hi = float(lut.GetRange()[1])
    sb.SetLookupTable(lut)
    sb.SetTitle("Gy/s" if is_rate else "Gy")
    sb.SetNumberOfLabels(5)
    fmt = "%.2g" if hi >= 1e4 else ("%.1f" if hi >= 10.0 else ("%.2f" if hi >= 0.05 else "%.2g"))
    sb.SetLabelFormat(fmt)
    sb.UnconstrainedFontSizeOn()
    sb.SetPosition(0.88, 0.58)
    sb.SetWidth(0.09)
    sb.SetHeight(0.35)
    sb.SetMaximumWidthInPixels(54)
    sb.SetBarRatio(0.26)
    sb.SetVerticalTitleSeparation(6)
    sb.SetTextPad(4)
    sb.DrawBackgroundOff()
    sb.DrawFrameOff()
    sb.PickableOff()
    for tp, sz in ((sb.GetTitleTextProperty(), 11), (sb.GetLabelTextProperty(), 10)):
        tp.SetFontFamilyToArial()
        tp.SetFontSize(sz)
        tp.BoldOff()
        tp.ItalicOff()
        tp.ShadowOff()
        tp.SetColor(0.88, 0.90, 0.94)
    return sb
