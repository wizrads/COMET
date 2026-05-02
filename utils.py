import datetime
import json
import math
import os
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian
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
    """Return (F, G, N) unit vectors in LPS patient coordinate space from reader."""
    if isinstance(reader, vtk.vtkDICOMImageReader):
        # GetImageOrientationPatient() → (F0,F1,F2, G0,G1,G2) in LPS
        iop = reader.GetImageOrientationPatient()
        F = normalize(list(iop[0:3]))
        G = normalize(list(iop[3:6]))
        N = normalize(cross(F, G))
    elif isinstance(reader, vtk.vtkNIFTIImageReader):
        # NIfTI form matrix maps voxel IJK → RAS; convert RAS→LPS (flip X, Y).
        mat = reader.GetSFormMatrix() or reader.GetQFormMatrix()
        if mat is not None:
            F_ras = [mat.GetElement(i, 0) for i in range(3)]
            G_ras = [mat.GetElement(i, 1) for i in range(3)]
            N_ras = [mat.GetElement(i, 2) for i in range(3)]
            F = normalize([-F_ras[0], -F_ras[1], F_ras[2]])
            G = normalize([-G_ras[0], -G_ras[1], G_ras[2]])
            N = normalize([-N_ras[0], -N_ras[1], N_ras[2]])
        else:
            F, G, N = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    else:
        F, G, N = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]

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

def save_nifti(image, F, G, N, output_path):
    """Save the current image with updated orientation parameters."""
    print(f"Saving NIfTI to {output_path}...")
    
    # Create the transform matrix mapping IJK to RAS.
    # Voxel space -> Patient LPS space is defined by F, G, N and spacing
    # Then LPS -> RAS means flipping X and Y axes
    
    spacing = image.GetSpacing()
    origin = image.GetOrigin()
    
    mat = vtk.vtkMatrix4x4()
    
    # Set the rotation/scaling parts
    # Column 0: x-axis (I) direction in RAS
    mat.SetElement(0, 0, -F[0] * spacing[0]) # R = -L
    mat.SetElement(1, 0, -F[1] * spacing[0]) # A = -P
    mat.SetElement(2, 0,  F[2] * spacing[0]) # S =  S
    
    # Column 1: y-axis (J) direction in RAS
    mat.SetElement(0, 1, -G[0] * spacing[1])
    mat.SetElement(1, 1, -G[1] * spacing[1])
    mat.SetElement(2, 1,  G[2] * spacing[1])
    
    # Column 2: z-axis (K) direction in RAS
    mat.SetElement(0, 2, -N[0] * spacing[2])
    mat.SetElement(1, 2, -N[1] * spacing[2])
    mat.SetElement(2, 2,  N[2] * spacing[2])
    
    # Set the origin part (Column 3)
    # The image origin is the LPS coordinate of the (0,0,0) voxel
    # Convert LPS origin to RAS origin
    mat.SetElement(0, 3, -origin[0])
    mat.SetElement(1, 3, -origin[1])
    mat.SetElement(2, 3,  origin[2])
    
    # Bottom row
    mat.SetElement(3, 0, 0.0)
    mat.SetElement(3, 1, 0.0)
    mat.SetElement(3, 2, 0.0)
    mat.SetElement(3, 3, 1.0)
    
    # --- Diagnostic: print the orientation we're about to write ---
    print("  SForm matrix (IJK -> RAS):")
    for row in range(4):
        vals = [mat.GetElement(row, col) for col in range(4)]
        print(f"    [{vals[0]:+10.4f} {vals[1]:+10.4f} {vals[2]:+10.4f} {vals[3]:+10.4f}]")

    # Derive 3-letter orientation code from the sform columns
    ras_labels_pos = ['R', 'A', 'S']
    ras_labels_neg = ['L', 'P', 'I']
    orient_code = ""
    for col in range(3):  # I, J, K columns
        vec = [mat.GetElement(row, col) for row in range(3)]
        dominant = max(range(3), key=lambda k: abs(vec[k]))
        letter = ras_labels_pos[dominant] if vec[dominant] > 0 else ras_labels_neg[dominant]
        orient_code += letter
    print(f"  Orientation code (IJK -> ?): {orient_code}")
    print(f"  This means: I-axis points {orient_code[0]}, J-axis points {orient_code[1]}, K-axis points {orient_code[2]}")
    print(f"  ITK-SNAP will report this as: {orient_code}")

    # Also print the LPS vectors for reference
    print(f"  F (LPS): {[round(v,4) for v in F]}")
    print(f"  G (LPS): {[round(v,4) for v in G]}")
    print(f"  N (LPS): {[round(v,4) for v in N]}")
    print(f"  Spacing: {spacing}")
    print(f"  Origin (LPS): {origin}")

    writer = vtk.vtkNIFTIImageWriter()
    writer.SetInputData(image)
    writer.SetFileName(output_path)
    writer.SetSFormMatrix(mat)
    writer.SetQFormMatrix(mat)
    writer.SetQFac(1.0)
    writer.Write()
    print(f"  Saved: {output_path}")


def save_dicom(image, F, G, N, output_dir, source_reader=None):
    """Save VTK image data as a DICOM CT series in LPS convention.

    Writes one .dcm file per axial slice with correct DICOM tags for
    import into TPS (Eclipse, RayStation) and Monte Carlo (TOPAS).

    Parameters
    ----------
    image : vtkImageData
    F, G, N : list[float]
        Patient orientation vectors in LPS space.
    output_dir : str
        Directory to write .dcm files into (created if needed).
    source_reader : vtk reader, optional
        Original reader — if vtkDICOMImageReader, tags are copied where possible.
    """
    print(f"Saving DICOM series to {output_dir}/...")

    dims = image.GetDimensions()       # (cols, rows, slices)
    spacing = image.GetSpacing()       # (col_sp, row_sp, slice_sp)
    origin = image.GetOrigin()         # LPS origin of voxel (0,0,0)

    n_cols, n_rows, n_slices = dims
    col_sp, row_sp, slice_sp = spacing

    # IOP: row direction (F) then column direction (G) — already LPS
    iop = [float(v) for v in F[:3]] + [float(v) for v in G[:3]]

    # Generate UIDs — one Study, one Series, one Frame of Reference
    study_uid = pydicom.uid.generate_uid()
    series_uid = pydicom.uid.generate_uid()
    frame_of_ref_uid = pydicom.uid.generate_uid()
    sop_class_uid = "1.2.840.10008.5.1.4.1.1.2"  # CT Image Storage

    now = datetime.datetime.now()
    date_str = now.strftime("%Y%m%d")
    time_str = now.strftime("%H%M%S.%f")

    os.makedirs(output_dir, exist_ok=True)

    # Extract the full numpy array from VTK (Z, Y, X) after reshaping
    vtk_array = image.GetPointData().GetScalars()
    np_array = np.frombuffer(
        memoryview(vtk_array), dtype=_vtk_to_numpy_dtype(vtk_array.GetDataType())
    ).reshape(n_slices, n_rows, n_cols)

    print(f"  Dimensions : {n_cols} x {n_rows} x {n_slices}")
    print(f"  Spacing    : col={col_sp:.4f}  row={row_sp:.4f}  slice={slice_sp:.4f} mm")
    print(f"  IOP        : {iop}")
    print(f"  Origin LPS : ({origin[0]:.4f}, {origin[1]:.4f}, {origin[2]:.4f})")

    for k in range(n_slices):
        # Image Position Patient — LPS coordinate of the first voxel in this slice
        ipp = [
            origin[0] + k * N[0] * slice_sp,
            origin[1] + k * N[1] * slice_sp,
            origin[2] + k * N[2] * slice_sp,
        ]

        sop_uid = pydicom.uid.generate_uid()

        # Create the FileDataset
        filename = os.path.join(output_dir, f"CT.{k:04d}.dcm")
        file_meta = pydicom.dataset.FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = sop_class_uid
        file_meta.MediaStorageSOPInstanceUID = sop_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset(filename, {}, file_meta=file_meta, preamble=b"\x00" * 128)

        # --- Patient Module ---
        ds.PatientName = "Anonymous"
        ds.PatientID = "ANON001"

        # --- General Study Module ---
        ds.StudyInstanceUID = study_uid
        ds.StudyDate = date_str
        ds.StudyTime = time_str
        ds.AccessionNumber = ""
        ds.ReferringPhysicianName = ""
        ds.StudyID = "1"

        # --- General Series Module ---
        ds.SeriesInstanceUID = series_uid
        ds.SeriesNumber = 1
        ds.Modality = "CT"
        ds.SeriesDescription = "Exported from CT Viewer"

        # --- Frame of Reference Module ---
        ds.FrameOfReferenceUID = frame_of_ref_uid
        ds.PositionReferenceIndicator = ""

        # --- General Equipment Module ---
        ds.Manufacturer = "CT Viewer Export"

        # --- General Image Module ---
        ds.InstanceNumber = k + 1
        ds.SOPClassUID = sop_class_uid
        ds.SOPInstanceUID = sop_uid

        # --- Image Plane Module ---
        ds.ImageOrientationPatient = iop
        ds.ImagePositionPatient = [float(v) for v in ipp]
        ds.PixelSpacing = [float(row_sp), float(col_sp)]
        ds.SliceThickness = float(slice_sp)
        ds.SliceLocation = float(
            ipp[0] * N[0] + ipp[1] * N[1] + ipp[2] * N[2]
        )
        ds.PatientPosition = "HFS"

        # --- Image Pixel Module ---
        slice_data = np_array[k, :, :]

        # CT images are stored as int16 with RescaleSlope/Intercept
        # If source data is already in HU (common from VTK DICOM reader),
        # store with intercept=0, slope=1 if values fit int16,
        # otherwise use standard CT convention (intercept=-1024)
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.Rows = n_rows
        ds.Columns = n_cols
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1  # signed

        ds.RescaleIntercept = 0.0
        ds.RescaleSlope = 1.0
        ds.RescaleType = "HU"

        # Clamp to int16 range and store
        pixel_array = np.clip(slice_data, -32768, 32767).astype(np.int16)
        ds.PixelData = pixel_array.tobytes()

        # --- CT Image Module ---
        ds.KVP = ""
        ds.AcquisitionNumber = 1
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]

        ds.save_as(filename, write_like_original=False)

    print(f"  Wrote {n_slices} DICOM slices to {output_dir}/")
    print(f"  Study UID  : {study_uid}")
    print(f"  Series UID : {series_uid}")
    print(f"  TOPAS usage:")
    print(f'    s:Ge/Patient/Type            = "TsDicomPatient"')
    print(f'    s:Ge/Patient/DicomDirectory   = "{os.path.abspath(output_dir)}"')
    print("  Done.")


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
