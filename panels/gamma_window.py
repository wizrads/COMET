"""Publication-grade 2D Film Gamma Analysis window for FLASH TPS.

Compares the registered radiochromic film (RCF) overlay against the simulated
TOPAS Coronal RT Dose plane in physical millimeter coordinates using the
Wendling on-the-fly interpolation algorithm (:func:`pymedphys.gamma`), per
AAPM TG-218 and AAPM TG-235 film dosimetry guidelines.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import pymedphys
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import nnls
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

import theme
import utils
from panels.base import NoScrollDoubleSpinBox
from panels.figures import (
    CLINICAL_FONT_STACK,
    _PUB_RC,
    apply_mpl_theme,
    build_mc_records_figure,
    configure_mpl_typography,
    format_dose_stat,
    style_mpl_toolbar,
)
from panels.uncertainty import (
    decimated_errorbar_indices,
    infield_uncertainty_summary,
    propagate_gaussian_smoothing_sigma,
)

# ── Channel & Calibration Constants ─────────────────────────────────────────

CHANNEL_RED = "Red Channel (EBT3)"
CHANNEL_GREEN = "Green Channel (UHDR)"
CHANNEL_BLUE = "Blue Channel"
CHANNEL_LUMINANCE = "RGB Luminance"
CHANNEL_RAW = "Raw Intensity (Calibrated)"

FILM_CHANNELS = (
    CHANNEL_RED,
    CHANNEL_GREEN,
    CHANNEL_BLUE,
    CHANNEL_LUMINANCE,
    CHANNEL_RAW,
)

CAL_AUTO_FIT = "Auto Scale (In-Field Fit)"
CAL_RELATIVE = "Relative (% of Peak)"
CAL_POLYNOMIAL = "Calibration: a·netOD + b·netODⁿ"

CALIBRATION_MODES = (
    CAL_AUTO_FIT,
    CAL_RELATIVE,
    CAL_POLYNOMIAL,
)

NORM_GLOBAL = "Global (Van Dyk)"
NORM_LOCAL = "Local"

GAMMA_PRESETS: list[tuple[str, float, float]] = [
    ("3% / 1 mm (Preclinical)", 3.0, 1.0),
    ("2% / 1 mm", 2.0, 1.0),
    ("3% / 2 mm", 3.0, 2.0),
    ("3% / 3 mm (Clinical)", 3.0, 3.0),
    ("2% / 2 mm", 2.0, 2.0),
]

PROFILE_X = "X Profile (Horizontal)"
PROFILE_Y = "Y Profile (Vertical)"

# Clinical pass/fail colormap capped at gamma = 2.0:
#   0.00 -> 0.50 (gamma 0.0 -> 1.0): clinical blue -> teal -> emerald green (pass)
#   0.50 -> 0.68 (gamma 1.0 -> 1.36): warm amber transition (borderline fail)
#   0.68 -> 1.00 (gamma 1.36 -> 2.0): orange-red -> crimson (fail)
_GAMMA_CMAP = LinearSegmentedColormap.from_list(
    "clinical_gamma",
    [
        (0.00, "#1d4ed8"),
        (0.25, "#0ea5e9"),
        (0.49, "#10b981"),
        (0.50, "#eab308"),
        (0.68, "#f97316"),
        (0.86, "#dc2626"),
        (1.00, "#991b1b"),
    ],
    N=256,
)
_GAMMA_CMAP.set_bad((0.0, 0.0, 0.0, 0.0))


@dataclass
class GammaAnalysisResult:
    """Computed 2D Coronal reference dose, registered film dose, and gamma map."""

    x_ref_mm: np.ndarray
    y_ref_mm: np.ndarray
    dose_ref: np.ndarray
    x_eval_mm: np.ndarray
    y_eval_mm: np.ndarray
    dose_eval: np.ndarray
    in_film_mask: np.ndarray
    x_gamma_mm: np.ndarray
    y_gamma_mm: np.ndarray
    dose_ref_overlap: np.ndarray
    gamma_map: np.ndarray
    pass_rate: float
    mean_gamma: float
    max_gamma: float
    evaluated_points: int
    slice_index: int
    slice_coord_mm: float
    slice_axis_name: str
    edge_labels: dict[str, str]
    dose_pct: float
    dta_mm: float
    cutoff_pct: float
    is_local: bool
    channel: str
    calibration_mode: str
    unit_label: str
    short_unit: str
    scale_factor: float
    fov_bounds: tuple[float, float, float, float]
    peak_xy: tuple[float, float]
    status_note: str = ""
    use_body_mask: bool = False
    body_structure_name: str | None = None
    smooth_mm: float = 0.0
    global_norm: float = 0.0
    sigma_ref: np.ndarray | None = None
    sigma_ref_gy_overlap: np.ndarray | None = None
    infield_mc_unc_pct: float | None = None


# ── Pure-Physics Coordinate & Dosimetry Helpers ─────────────────────────────


def extract_coronal_reference_dose(ct) -> dict[str, Any]:
    """Extract the pure-Gy Coronal 2D dose slice in the Coronal viewport mm frame.

    Always scales ``_dose_raw`` by ``dose_scale_spin * ref_dose_scale_factor``
    in Gy and never divides by ``_dose_rate_Ttotal``, even when Dose Rate wash
    or isodose display is active in the CT viewer.
    """
    if getattr(ct, "image", None) is None or "Coronal" not in getattr(ct, "views", {}):
        raise ValueError("CT volume with Coronal view is required.")
    dose_raw = getattr(ct, "_dose_raw", None)
    if dose_raw is None:
        raise ValueError("RT Dose volume is required.")

    gy_scale = float(ct.dose_scale_spin.value()) if hasattr(ct, "dose_scale_spin") else 1.0
    gy_scale *= float(getattr(ct, "ref_dose_scale_factor", 1.0))

    dims = tuple(int(d) for d in ct._dose_dims)
    dose_spacing = tuple(float(s) for s in ct._dose_spacing)
    dose_origin = tuple(float(o) for o in ct._dose_origin_lps)

    reuse_existing = (
        getattr(ct, "dose_image", None) is not None
        and getattr(ct, "_applied_dose_raw_id", None) == id(dose_raw)
        and getattr(ct, "_applied_dose_scale", None) is not None
        and abs(float(ct._applied_dose_scale) - gy_scale) <= 1e-12 * max(1.0, abs(gy_scale))
        and ct.dose_image.GetDimensions() == dims
    )
    if reuse_existing:
        dose_vtk = ct.dose_image
    else:
        scaled = np.ascontiguousarray(dose_raw * gy_scale, dtype=np.float32)
        vtk_arr = numpy_to_vtk(scaled.ravel(), deep=True, array_type=vtk.VTK_FLOAT)
        dose_vtk = vtk.vtkImageData()
        dose_vtk.SetDimensions(*dims)
        dose_vtk.SetSpacing(*dose_spacing)
        dose_vtk.SetOrigin(*dose_origin)
        dose_vtk.GetPointData().SetScalars(vtk_arr)

    cor_view = ct.views["Coronal"]
    ct_reslice = cor_view["reslice"]

    pinned_dc = getattr(ct, "rcf_direction_cosines", None)
    dc = (
        tuple(float(v) for v in pinned_dc)
        if pinned_dc is not None
        else tuple(float(v) for v in ct_reslice.GetResliceAxesDirectionCosines())
    )
    r_img = np.asarray(dc[0:3], dtype=np.float64)
    u_img = np.asarray(dc[3:6], dtype=np.float64)
    n_img = np.asarray(dc[6:9], dtype=np.float64)
    axis = int(np.argmax(np.abs(n_img)))

    pinned_idx = getattr(ct, "rcf_film_coronal_index", None)
    raw_idx = (
        int(pinned_idx)
        if pinned_idx is not None
        else int(ct._slice_index_for_view("Coronal"))
    )
    ct_dims = ct.image.GetDimensions()
    slice_idx = max(0, min(int(ct_dims[axis]) - 1, raw_idx))

    ct_origin = ct.image.GetOrigin()
    ct_spacing = ct.image.GetSpacing()
    slice_coord_mm = float(ct_origin[axis] + slice_idx * ct_spacing[axis])

    reslice_origin = [float(v) for v in ct.image.GetCenter()]
    if np.allclose(ct_reslice.GetResliceAxesDirectionCosines(), dc, rtol=0.0, atol=1e-6):
        reslice_origin = [float(v) for v in ct_reslice.GetResliceAxesOrigin()]
    reslice_origin[axis] = slice_coord_mm

    # Match center_x, center_y of Coronal CT image_actor in this exact reslice frame.
    if np.allclose(ct_reslice.GetResliceAxesDirectionCosines(), dc, rtol=0.0, atol=1e-6):
        ct_bounds = cor_view["image_actor"].GetBounds()
    else:
        ct_sp_r = max(
            abs(ct_spacing[0] * r_img[0])
            + abs(ct_spacing[1] * r_img[1])
            + abs(ct_spacing[2] * r_img[2]),
            1e-6,
        )
        ct_sp_u = max(
            abs(ct_spacing[0] * u_img[0])
            + abs(ct_spacing[1] * u_img[1])
            + abs(ct_spacing[2] * u_img[2]),
            1e-6,
        )
        tmp_ct = vtk.vtkImageReslice()
        tmp_ct.SetInputData(ct.image)
        tmp_ct.SetOutputDimensionality(2)
        tmp_ct.SetAutoCropOutput(True)
        tmp_ct.SetResliceAxesDirectionCosines(*dc)
        tmp_ct.SetResliceAxesOrigin(*reslice_origin)
        tmp_ct.SetOutputSpacing(float(ct_sp_r), float(ct_sp_u), 1.0)
        tmp_ct.Update()
        ct_bounds = tmp_ct.GetOutput().GetBounds()

    center_x = 0.5 * float(ct_bounds[0] + ct_bounds[1])
    center_y = 0.5 * float(ct_bounds[2] + ct_bounds[3])

    sp_r = max(
        abs(dose_spacing[0] * r_img[0])
        + abs(dose_spacing[1] * r_img[1])
        + abs(dose_spacing[2] * r_img[2]),
        1e-6,
    )
    sp_u = max(
        abs(dose_spacing[0] * u_img[0])
        + abs(dose_spacing[1] * u_img[1])
        + abs(dose_spacing[2] * u_img[2]),
        1e-6,
    )

    reslice = vtk.vtkImageReslice()
    reslice.SetInputData(dose_vtk)
    reslice.SetOutputDimensionality(2)
    reslice.SetInterpolationModeToLinear()
    reslice.SetAutoCropOutput(True)
    reslice.SetBackgroundLevel(0.0)
    reslice.SetResliceAxesDirectionCosines(*dc)
    reslice.SetResliceAxesOrigin(*reslice_origin)
    reslice.SetOutputSpacing(float(sp_r), float(sp_u), 1.0)
    reslice.Update()

    out = reslice.GetOutput()
    ext = out.GetExtent()
    orig = out.GetOrigin()
    sp = out.GetSpacing()

    x_ref_mm = float(orig[0]) + np.arange(ext[0], ext[1] + 1, dtype=np.float64) * float(sp[0])
    y_ref_mm = float(orig[1]) + np.arange(ext[2], ext[3] + 1, dtype=np.float64) * float(sp[1])

    nx_ref = int(ext[1] - ext[0] + 1)
    ny_ref = int(ext[3] - ext[2] + 1)
    scalars = out.GetPointData().GetScalars()
    if scalars is None or nx_ref <= 0 or ny_ref <= 0:
        dose_ref = np.zeros((max(ny_ref, 1), max(nx_ref, 1)), dtype=np.float64)
    else:
        dose_ref = vtk_to_numpy(scalars).reshape(ny_ref, nx_ref).astype(np.float64, copy=True)

    sigma_ref: np.ndarray | None = None
    unc_raw = getattr(ct, "_dose_unc_raw", None)
    if unc_raw is not None and unc_raw.shape == dose_raw.shape:
        unc_scaled = np.ascontiguousarray(unc_raw * gy_scale, dtype=np.float32)
        unc_vtk = vtk.vtkImageData()
        unc_vtk.SetDimensions(*dims)
        unc_vtk.SetSpacing(*dose_spacing)
        unc_vtk.SetOrigin(*dose_origin)
        unc_vtk.GetPointData().SetScalars(
            numpy_to_vtk(unc_scaled.ravel(), deep=True, array_type=vtk.VTK_FLOAT)
        )
        unc_reslice = vtk.vtkImageReslice()
        unc_reslice.SetInputData(unc_vtk)
        unc_reslice.SetOutputDimensionality(2)
        unc_reslice.SetInterpolationModeToLinear()
        unc_reslice.SetAutoCropOutput(True)
        unc_reslice.SetBackgroundLevel(0.0)
        unc_reslice.SetResliceAxesDirectionCosines(*dc)
        unc_reslice.SetResliceAxesOrigin(*reslice_origin)
        unc_reslice.SetOutputSpacing(float(sp_r), float(sp_u), 1.0)
        unc_reslice.Update()
        u_sc = unc_reslice.GetOutput().GetPointData().GetScalars()
        if u_sc is not None and nx_ref > 0 and ny_ref > 0:
            sigma_ref = vtk_to_numpy(u_sc).reshape(ny_ref, nx_ref).astype(np.float64, copy=True)

    if x_ref_mm.size > 1 and x_ref_mm[1] < x_ref_mm[0]:
        x_ref_mm = x_ref_mm[::-1].copy()
        dose_ref = dose_ref[:, ::-1].copy()
        if sigma_ref is not None:
            sigma_ref = sigma_ref[:, ::-1].copy()
    if y_ref_mm.size > 1 and y_ref_mm[1] < y_ref_mm[0]:
        y_ref_mm = y_ref_mm[::-1].copy()
        dose_ref = dose_ref[::-1, :].copy()
        if sigma_ref is not None:
            sigma_ref = sigma_ref[::-1, :].copy()

    dose_ref = np.maximum(dose_ref, 0.0)
    if sigma_ref is not None:
        sigma_ref = np.maximum(sigma_ref, 0.0)
    el = utils.edge_labels(dc, getattr(ct, "F", [1, 0, 0]), getattr(ct, "G", [0, 1, 0]), getattr(ct, "N", [0, 0, 1]))

    return {
        "x_ref_mm": x_ref_mm,
        "y_ref_mm": y_ref_mm,
        "dose_ref": dose_ref,
        "sigma_ref": sigma_ref,
        "center_x": center_x,
        "center_y": center_y,
        "slice_index": slice_idx,
        "slice_coord_mm": slice_coord_mm,
        "slice_axis_name": "XYZ"[axis],
        "edge_labels": el,
        "gy_scale": gy_scale,
        "dc": dc,
        "reslice_origin": tuple(float(v) for v in reslice_origin),
    }


def _resolve_body_structure_name(ct) -> str | None:
    """Choose the active body/clip structure from CT (or largest contour / PTV fallback)."""
    structures = getattr(ct, "structures", None) or {}
    if not structures:
        return None

    iso_body = getattr(ct, "_isodose_body_name", None)
    if iso_body and iso_body in structures and structures[iso_body].get("vtk_mask") is not None:
        return str(iso_body)

    combo = getattr(ct, "isodose_body_combo", None)
    if combo is not None:
        txt = combo.currentText().strip()
        if txt and txt not in ("(None)", "(none)") and txt in structures:
            if structures[txt].get("vtk_mask") is not None:
                return txt

    best_name: str | None = None
    best_voxels = -1
    for name, info in structures.items():
        vmask = info.get("vtk_mask")
        if vmask is None:
            continue
        scalars = vmask.GetPointData().GetScalars()
        if scalars is None:
            continue
        cnt = int(np.count_nonzero(vtk_to_numpy(scalars) > 0))
        if cnt > best_voxels:
            best_voxels = cnt
            best_name = str(name)
    if best_name is not None and best_voxels > 0:
        return best_name

    ptv = getattr(ct, "ptv_name", None)
    if ptv and ptv in structures and structures[ptv].get("vtk_mask") is not None:
        return str(ptv)
    return None


def extract_coronal_body_mask(
    ct,
    ref_info: dict[str, Any],
    structure_name: str | None = None,
) -> tuple[np.ndarray | None, str | None]:
    """Reslice ``structure_name``'s ``vtk_mask`` onto ``(x_ref_mm, y_ref_mm)`` via nearest-neighbour."""
    structures = getattr(ct, "structures", None) or {}
    name = structure_name or _resolve_body_structure_name(ct)
    if not name or name not in structures:
        return None, None
    vtk_mask = structures[name].get("vtk_mask")
    if vtk_mask is None:
        return None, None

    x_ref_mm = ref_info["x_ref_mm"]
    y_ref_mm = ref_info["y_ref_mm"]
    nx = int(x_ref_mm.size)
    ny = int(y_ref_mm.size)
    if nx <= 0 or ny <= 0:
        return None, None

    dc = ref_info.get("dc")
    reslice_origin = ref_info.get("reslice_origin")
    if dc is None or reslice_origin is None:
        return None, None

    dx = abs(float(x_ref_mm[1] - x_ref_mm[0])) if nx > 1 else 1.0
    dy = abs(float(y_ref_mm[1] - y_ref_mm[0])) if ny > 1 else 1.0

    rm = vtk.vtkImageReslice()
    rm.SetInputData(vtk_mask)
    rm.SetOutputDimensionality(2)
    rm.SetInterpolationModeToNearestNeighbor()
    rm.SetBackgroundLevel(0.0)
    rm.SetResliceAxesDirectionCosines(*dc)
    rm.SetResliceAxesOrigin(*reslice_origin)
    rm.SetOutputOrigin(float(x_ref_mm[0]), float(y_ref_mm[0]), 0.0)
    rm.SetOutputSpacing(max(dx, 1e-6), max(dy, 1e-6), 1.0)
    rm.SetOutputExtent(0, nx - 1, 0, ny - 1, 0, 0)
    rm.Update()

    scalars = rm.GetOutput().GetPointData().GetScalars()
    if scalars is None:
        return None, None
    mask_2d = vtk_to_numpy(scalars).reshape(ny, nx) > 0
    if not np.any(mask_2d):
        return None, None
    return mask_2d, name


def condition_coronal_reference_dose(
    dose_ref: np.ndarray,
    x_ref_mm: np.ndarray,
    y_ref_mm: np.ndarray,
    *,
    body_mask: np.ndarray | None = None,
    smooth_mm: float = 0.0,
) -> np.ndarray:
    """Zero out-of-body air spikes and optionally apply boundary-preserving Gaussian smoothing."""
    out = np.asarray(dose_ref, dtype=np.float64).copy()
    has_mask = (
        body_mask is not None
        and body_mask.shape == out.shape
        and bool(np.any(body_mask))
    )
    if has_mask:
        out = np.where(body_mask, out, 0.0)

    sm_mm = max(float(smooth_mm), 0.0)
    if sm_mm > 1e-6 and out.ndim == 2 and out.size > 1:
        dx = abs(float(x_ref_mm[1] - x_ref_mm[0])) if x_ref_mm.size > 1 else 1.0
        dy = abs(float(y_ref_mm[1] - y_ref_mm[0])) if y_ref_mm.size > 1 else 1.0
        sig_x = sm_mm / max(dx, 1e-4)
        sig_y = sm_mm / max(dy, 1e-4)
        if has_mask:
            weights = body_mask.astype(np.float64)
            num = ndimage.gaussian_filter(
                out, sigma=(sig_y, sig_x), mode="constant", cval=0.0
            )
            den = ndimage.gaussian_filter(
                weights, sigma=(sig_y, sig_x), mode="constant", cval=0.0
            )
            out = np.where(body_mask & (den > 1e-6), num / np.maximum(den, 1e-6), 0.0)
        else:
            out = ndimage.gaussian_filter(out, sigma=(sig_y, sig_x), mode="nearest")

    return np.maximum(out, 0.0)


def film_rgba_to_signal(rgba: np.ndarray, channel: str = CHANNEL_RED) -> np.ndarray:
    """Convert bottom-up ``(H, W, 4)`` film RGBA array to netOD or raw intensity."""
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3+) film image array, got {arr.shape}.")

    r = arr[..., 0].astype(np.float64)
    g = arr[..., 1].astype(np.float64)
    b = arr[..., 2].astype(np.float64)
    valid = arr[..., 3] > 0 if arr.shape[2] >= 4 else np.ones(r.shape, dtype=bool)
    if not np.any(valid):
        valid = np.ones(r.shape, dtype=bool)

    if channel == CHANNEL_RAW:
        if np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2]):
            sig = r
        else:
            sig = 0.299 * r + 0.587 * g + 0.114 * b
        return np.where(valid, np.maximum(sig, 0.0), 0.0)

    if channel == CHANNEL_RED:
        intensity = r
    elif channel == CHANNEL_GREEN:
        intensity = g
    elif channel == CHANNEL_BLUE:
        intensity = b
    elif channel == CHANNEL_LUMINANCE:
        intensity = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        raise ValueError(f"Unknown film channel: {channel!r}")

    h, w = intensity.shape
    bw = max(1, min(8, max(1, h // 10), max(1, w // 10)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    border_mask &= valid

    all_vals = intensity[valid]
    i0_overall = float(np.percentile(all_vals, 99.0)) if all_vals.size else 255.0
    border_vals = intensity[border_mask]
    if border_vals.size:
        i0_border = float(np.percentile(border_vals, 98.0))
        # Fall back to 99th overall percentile if the border itself is heavily irradiated.
        i0 = i0_overall if i0_border < 0.85 * i0_overall else i0_border
    else:
        i0 = i0_overall
    i0 = max(i0, 1.0)

    net_od = np.maximum(0.0, np.log10(i0 / np.clip(intensity, 1.0, None)))
    if not np.all(valid):
        net_od = np.where(valid, net_od, 0.0)
    return net_od


def register_film_to_coronal(
    signal_2d: np.ndarray,
    *,
    pixel_size: float,
    center_x: float,
    center_y: float,
    offset_x: float,
    offset_y: float,
    flip_h: bool,
    flip_v: bool,
    rotation_deg: float,
    dta_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map bottom-up ``(H, W)`` film signal into the Coronal ``(X_view, Y_view)`` mm frame.

    Matches ``FilmMixin._apply_rcf_overlay_transform()`` (`vtkProp3D` scale -> Z rotation
    -> translation). Downsamples evaluation spacing only when
    ``pixel_size < min(dta_mm / 4.0, 0.20)`` to satisfy AAPM TG-218 (``spacing <= DTA / 3``)
    while keeping high-DPI scans well under 250 ms.
    """
    sig = np.asarray(signal_2d, dtype=np.float64)
    height, width = sig.shape
    ps = max(float(pixel_size), 1e-5)
    tx = float(center_x) + float(offset_x)
    ty = float(center_y) + float(offset_y)
    rot = float(rotation_deg)

    min_target_sp = min(max(float(dta_mm), 0.1) / 4.0, 0.20)
    needs_downsample = ps < min_target_sp
    is_unrotated = abs(rot) < 1e-7

    if is_unrotated and not needs_downsample:
        arr = sig
        if flip_h:
            arr = arr[:, ::-1]
        if flip_v:
            arr = arr[::-1, :]
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        x_eval_mm = tx + (np.arange(width, dtype=np.float64) - 0.5 * (width - 1)) * ps
        y_eval_mm = ty + (np.arange(height, dtype=np.float64) - 0.5 * (height - 1)) * ps
        in_film_mask = np.ones((height, width), dtype=bool)
        return x_eval_mm, y_eval_mm, arr, in_film_mask

    eval_sp = min_target_sp if needs_downsample else ps
    if eval_sp > 1.5 * ps:
        sigma_px = 0.40 * (eval_sp / ps)
        sig_work = ndimage.gaussian_filter(sig, sigma=sigma_px, mode="nearest")
    else:
        sig_work = sig

    half_u = 0.5 * max(width - 1, 0) * ps
    half_v = 0.5 * max(height - 1, 0) * ps
    sx = -1.0 if flip_h else 1.0
    sy = -1.0 if flip_v else 1.0
    theta = np.deg2rad(rot)
    c_th, s_th = float(np.cos(theta)), float(np.sin(theta))

    corners_uv = np.array(
        [
            [-half_u, -half_v],
            [half_u, -half_v],
            [-half_u, half_v],
            [half_u, half_v],
        ],
        dtype=np.float64,
    )
    u_sc = sx * corners_uv[:, 0]
    v_sc = sy * corners_uv[:, 1]
    cx = tx + c_th * u_sc - s_th * v_sc
    cy = ty + s_th * u_sc + c_th * v_sc

    x_min, x_max = float(np.min(cx)), float(np.max(cx))
    y_min, y_max = float(np.min(cy)), float(np.max(cy))

    nx_e = max(2, int(round((x_max - x_min) / max(eval_sp, 1e-6))) + 1)
    ny_e = max(2, int(round((y_max - y_min) / max(eval_sp, 1e-6))) + 1)
    x_eval_mm = np.linspace(x_min, x_max, nx_e, dtype=np.float64)
    y_eval_mm = np.linspace(y_min, y_max, ny_e, dtype=np.float64)

    yy, xx = np.meshgrid(y_eval_mm, x_eval_mm, indexing="ij")
    dx = xx - tx
    dy = yy - ty
    u = sx * (c_th * dx + s_th * dy)
    v = sy * (-s_th * dx + c_th * dy)

    ix = u / ps + 0.5 * (width - 1)
    iy = v / ps + 0.5 * (height - 1)
    in_film_mask = (
        (ix >= -0.5)
        & (ix <= (width - 0.5))
        & (iy >= -0.5)
        & (iy <= (height - 0.5))
    )
    mapped = ndimage.map_coordinates(sig_work, [iy, ix], order=1, mode="nearest")
    return x_eval_mm, y_eval_mm, np.maximum(mapped, 0.0), in_film_mask


def _points_inside_film(
    xx: np.ndarray,
    yy: np.ndarray,
    *,
    width: int,
    height: int,
    pixel_size: float,
    center_x: float,
    center_y: float,
    offset_x: float,
    offset_y: float,
    flip_h: bool,
    flip_v: bool,
    rotation_deg: float,
) -> np.ndarray:
    """Boolean mask of ``(xx, yy)`` Coronal coordinates inside the physical film sheet."""
    ps = max(float(pixel_size), 1e-5)
    dx = xx - (float(center_x) + float(offset_x))
    dy = yy - (float(center_y) + float(offset_y))
    theta = np.deg2rad(float(rotation_deg))
    c_th, s_th = float(np.cos(theta)), float(np.sin(theta))
    sx = -1.0 if flip_h else 1.0
    sy = -1.0 if flip_v else 1.0
    u = sx * (c_th * dx + s_th * dy)
    v = sy * (-s_th * dx + c_th * dy)
    ix = u / ps + 0.5 * (width - 1)
    iy = v / ps + 0.5 * (height - 1)
    return (
        (ix >= -0.5)
        & (ix <= (width - 0.5))
        & (iy >= -0.5)
        & (iy <= (height - 0.5))
    )


def _robust_in_field_peak(values: np.ndarray, cutoff_frac: float = 0.10) -> float:
    """Return the 99th in-field percentile of positive values, rejecting MC spikes."""
    pos = np.asarray(values, dtype=np.float64)
    pos = pos[np.isfinite(pos) & (pos > 0.0)]
    if pos.size == 0:
        return 0.0
    rough_hi = float(np.percentile(pos, 99.5))
    if rough_hi <= 0.0:
        return float(np.max(pos))
    in_field = pos[pos >= max(float(cutoff_frac), 0.10) * rough_hi]
    if in_field.size == 0:
        in_field = pos
    return float(np.percentile(in_field, 99.0))


def _robust_ref_dose(
    dose_2d: np.ndarray,
    dx_mm: float = 1.0,
    dy_mm: float = 1.0,
    cutoff_frac: float = 0.10,
) -> float:
    """Return a spike-resistant field reference dose (exact on noiseless fields).

    On smooth analytic or measured distributions where ``max <= 1.5 * smoothed_p99``,
    returns ``np.max(dose_2d)`` so flat plateaus and Gaussian peaks match to < 1%.
    When isolated low-density air or low-history Monte Carlo spikes exist, returns
    the 99th percentile inside the irradiated field of a ~1.2 mm smoothed map.
    """
    arr = np.asarray(dose_2d, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    clean = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    raw_max = float(np.max(clean))
    if raw_max <= 0.0:
        return 0.0

    p99_raw = _robust_in_field_peak(clean, cutoff_frac)
    if clean.ndim == 2 and min(clean.shape) >= 3:
        sig_x = min(max(2.0, 1.2 / max(float(dx_mm), 1e-3)), max(1.0, clean.shape[1] / 3.0))
        sig_y = min(max(2.0, 1.2 / max(float(dy_mm), 1e-3)), max(1.0, clean.shape[0] / 3.0))
        sm = ndimage.gaussian_filter(clean, sigma=(sig_y, sig_x), mode="nearest")
        sm_peak = _robust_in_field_peak(sm, cutoff_frac)
    else:
        sm_peak = p99_raw

    if raw_max <= 1.5 * max(sm_peak, 1e-12) and raw_max <= 1.6 * max(p99_raw, 1e-12):
        return raw_max
    return sm_peak if sm_peak > 0.0 else p99_raw


def _robust_peak_xy(
    dose_2d: np.ndarray,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
) -> tuple[float, float]:
    """Locate the central irradiated field peak while ignoring isolated MC air spikes."""
    if dose_2d.size == 0 or x_mm.size == 0 or y_mm.size == 0:
        return (0.0, 0.0)
    clean = np.where(np.isfinite(dose_2d) & (dose_2d > 0.0), dose_2d, 0.0)
    if float(np.max(clean)) <= 0.0:
        return (
            float(x_mm[len(x_mm) // 2]),
            float(y_mm[len(y_mm) // 2]),
        )
    dx = abs(float(x_mm[1] - x_mm[0])) if x_mm.size > 1 else 1.0
    dy = abs(float(y_mm[1] - y_mm[0])) if y_mm.size > 1 else 1.0
    ref_d = _robust_ref_dose(clean, dx, dy)
    if clean.ndim == 2 and min(clean.shape) >= 3 and float(np.max(clean)) > 1.5 * max(ref_d, 1e-12):
        sig_x = min(1.5 / max(dx, 1e-3), max(1.0, clean.shape[1] / 3.0))
        sig_y = min(1.5 / max(dy, 1e-3), max(1.0, clean.shape[0] / 3.0))
        loc_map = ndimage.gaussian_filter(clean, sigma=(sig_y, sig_x), mode="nearest")
    else:
        loc_map = clean
    peak_flat = int(np.argmax(loc_map))
    py_i, px_i = np.unravel_index(peak_flat, loc_map.shape)
    return (float(x_mm[px_i]), float(y_mm[py_i]))


def calibrate_film_and_reference(
    x_ref_mm: np.ndarray,
    y_ref_mm: np.ndarray,
    dose_ref: np.ndarray,
    x_eval_mm: np.ndarray,
    y_eval_mm: np.ndarray,
    sig_eval: np.ndarray,
    in_film_mask: np.ndarray,
    *,
    calibration_mode: str = CAL_AUTO_FIT,
    cutoff_pct: float = 10.0,
    cal_a: float = 10.0,
    cal_b: float = 15.0,
    cal_n: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, str, str, float]:
    """Convert reference and film arrays into matched dose units (Gy or % of Peak)."""
    cutoff_frac = max(float(cutoff_pct) / 100.0, 0.05)
    dx_ref = abs(float(x_ref_mm[1] - x_ref_mm[0])) if x_ref_mm.size > 1 else 1.0
    dy_ref = abs(float(y_ref_mm[1] - y_ref_mm[0])) if y_ref_mm.size > 1 else 1.0

    if calibration_mode == CAL_POLYNOMIAL:
        sig_pos = np.maximum(sig_eval, 0.0)
        dose_eval = float(cal_a) * sig_pos + float(cal_b) * np.power(sig_pos, float(cal_n))
        dose_eval = np.maximum(dose_eval, 0.0)
        return dose_ref.copy(), dose_eval, "Dose (Gy)", "Gy", 1.0

    if calibration_mode == CAL_RELATIVE:
        ref_peak = _robust_ref_dose(dose_ref, dx_ref, dy_ref, cutoff_frac)
        film_vals = sig_eval[in_film_mask] if np.any(in_film_mask) else sig_eval
        film_peak = _robust_in_field_peak(film_vals, cutoff_frac)
        ref_norm = (100.0 / ref_peak) * dose_ref if ref_peak > 0.0 else np.zeros_like(dose_ref)
        eval_norm = (100.0 / film_peak) * sig_eval if film_peak > 0.0 else np.zeros_like(sig_eval)
        scale = (100.0 / film_peak) if film_peak > 0.0 else 0.0
        return ref_norm, eval_norm, "Relative Dose (%)", "%", float(scale)

    # Default: Auto Scale (In-Field Fit) — monotonic sensitometric fit over in-field overlap
    ref_peak = _robust_ref_dose(dose_ref, dx_ref, dy_ref, cutoff_frac)
    film_vals = sig_eval[in_film_mask] if np.any(in_film_mask) else sig_eval
    sig_peak = _robust_in_field_peak(film_vals, cutoff_frac)

    if ref_peak <= 0.0 or sig_peak <= 0.0:
        return dose_ref.copy(), np.zeros_like(sig_eval), "Dose (Gy)", "Gy", 0.0

    raw_max = float(np.max(dose_ref)) if dose_ref.size else 0.0
    if raw_max > 1.5 * ref_peak and dose_ref.ndim == 2 and min(dose_ref.shape) >= 3:
        fit_ref_src = ndimage.gaussian_filter(
            dose_ref,
            sigma=(1.2 / max(dy_ref, 1e-3), 1.2 / max(dx_ref, 1e-3)),
            mode="nearest",
        )
    else:
        fit_ref_src = dose_ref

    if x_ref_mm.size >= 2 and y_ref_mm.size >= 2:
        rgi = RegularGridInterpolator(
            (y_ref_mm, x_ref_mm), fit_ref_src, bounds_error=False, fill_value=0.0
        )
        yy, xx = np.meshgrid(y_eval_mm, x_eval_mm, indexing="ij")
        d_ref_interp = rgi((yy, xx))
        in_ref = (
            (xx >= float(x_ref_mm[0]))
            & (xx <= float(x_ref_mm[-1]))
            & (yy >= float(y_ref_mm[0]))
            & (yy <= float(y_ref_mm[-1]))
        )
    else:
        d_ref_interp = np.zeros_like(sig_eval)
        in_ref = np.zeros_like(in_film_mask, dtype=bool)

    fit_mask = (
        in_film_mask
        & in_ref
        & (d_ref_interp >= cutoff_frac * ref_peak)
        & (sig_eval >= cutoff_frac * sig_peak)
    )
    sig_pos = np.maximum(sig_eval, 0.0)
    if int(np.count_nonzero(fit_mask)) >= 8:
        d_sub = d_ref_interp[fit_mask]
        s_sub = sig_pos[fit_mask]
        if d_sub.size >= 25:
            cap = float(np.percentile(d_sub, 99.5))
            d_sub = np.minimum(d_sub, cap)
            s_max = max(float(np.max(s_sub)), 1e-12)
            u_sub = s_sub / s_max
            basis = np.column_stack([u_sub, u_sub * u_sub, u_sub * u_sub * u_sub])
            coef_u, _ = nnls(basis, d_sub)
            u_eval = sig_pos / s_max
            dose_eval_fit = (
                coef_u[0] * u_eval
                + coef_u[1] * (u_eval * u_eval)
                + coef_u[2] * (u_eval * u_eval * u_eval)
            )
            denom = float(np.sum(s_sub * s_sub))
            scale = float(np.sum(d_sub * s_sub) / denom) if denom > 1e-18 else (ref_peak / sig_peak)
            return dose_ref.copy(), np.maximum(dose_eval_fit, 0.0), "Dose (Gy)", "Gy", max(scale, 0.0)
        denom = float(np.sum(s_sub * s_sub))
        scale = float(np.sum(d_sub * s_sub) / denom) if denom > 1e-18 else (ref_peak / sig_peak)
    else:
        # Non-overlapping fallback preserves physical magnitude for visual misalignment diagnosis.
        scale = float(ref_peak / sig_peak)

    scale = max(scale, 0.0)
    return dose_ref.copy(), scale * sig_pos, "Dose (Gy)", "Gy", scale


def compute_film_gamma_from_ct(
    ct,
    *,
    dose_pct: float = 3.0,
    dta_mm: float = 1.0,
    cutoff_pct: float = 10.0,
    is_local: bool = False,
    channel: str = CHANNEL_RED,
    calibration_mode: str = CAL_AUTO_FIT,
    cal_a: float = 10.0,
    cal_b: float = 15.0,
    cal_n: float = 2.0,
    use_body_mask: bool = False,
    body_structure_name: str | None = None,
    smooth_mm: float = 0.0,
) -> GammaAnalysisResult:
    """End-to-end 2D Coronal gamma evaluation between ``ct._dose_raw`` and ``ct.rcf_rgba``."""
    rgba = getattr(ct, "rcf_rgba", None)
    if rgba is None or getattr(ct, "rcf_actor", None) is None:
        raise ValueError("Film image is not loaded.")

    ref_info = extract_coronal_reference_dose(ct)
    x_ref_mm = ref_info["x_ref_mm"]
    y_ref_mm = ref_info["y_ref_mm"]
    dose_ref_raw_gy = ref_info["dose_ref"]
    center_x = ref_info["center_x"]
    center_y = ref_info["center_y"]

    body_mask_2d: np.ndarray | None = None
    resolved_body_name: str | None = None
    if use_body_mask:
        body_mask_2d, resolved_body_name = extract_coronal_body_mask(
            ct, ref_info, structure_name=body_structure_name
        )

    dose_ref_gy = condition_coronal_reference_dose(
        dose_ref_raw_gy,
        x_ref_mm,
        y_ref_mm,
        body_mask=body_mask_2d,
        smooth_mm=float(smooth_mm),
    )

    sigma_ref_raw_gy = ref_info.get("sigma_ref")
    sigma_ref_gy: np.ndarray | None = None
    if sigma_ref_raw_gy is not None:
        sigma_ref_gy = propagate_gaussian_smoothing_sigma(
            sigma_ref_raw_gy,
            x_ref_mm,
            y_ref_mm,
            body_mask=body_mask_2d,
            smooth_mm=float(smooth_mm),
        )

    pixel_size = float(ct.rcf_pixel_size_spin.value())
    offset_x = float(ct.rcf_offset_x_spin.value())
    offset_y = float(ct.rcf_offset_y_spin.value())
    rotation_deg = float(ct.rcf_rotation_spin.value())
    flip_h = bool(ct.rcf_flip_h_cb.isChecked())
    flip_v = bool(ct.rcf_flip_v_cb.isChecked())

    sig_raw = film_rgba_to_signal(rgba, channel=channel)
    height, width = sig_raw.shape
    x_eval_mm, y_eval_mm, sig_eval, in_film_mask = register_film_to_coronal(
        sig_raw,
        pixel_size=pixel_size,
        center_x=center_x,
        center_y=center_y,
        offset_x=offset_x,
        offset_y=offset_y,
        flip_h=flip_h,
        flip_v=flip_v,
        rotation_deg=rotation_deg,
        dta_mm=dta_mm,
    )

    dose_ref_cal, dose_eval_cal, unit_label, short_unit, scale_factor = calibrate_film_and_reference(
        x_ref_mm,
        y_ref_mm,
        dose_ref_gy,
        x_eval_mm,
        y_eval_mm,
        sig_eval,
        in_film_mask,
        calibration_mode=calibration_mode,
        cutoff_pct=cutoff_pct,
        cal_a=cal_a,
        cal_b=cal_b,
        cal_n=cal_n,
    )

    sigma_ref_cal: np.ndarray | None = None
    if sigma_ref_gy is not None:
        if calibration_mode == CAL_RELATIVE:
            dx_r = abs(float(x_ref_mm[1] - x_ref_mm[0])) if x_ref_mm.size > 1 else 1.0
            dy_r = abs(float(y_ref_mm[1] - y_ref_mm[0])) if y_ref_mm.size > 1 else 1.0
            ref_pk = _robust_ref_dose(dose_ref_gy, dx_r, dy_r, max(float(cutoff_pct) / 100.0, 0.05))
            sigma_ref_cal = (100.0 / ref_pk) * sigma_ref_gy if ref_pk > 0.0 else np.zeros_like(sigma_ref_gy)
        else:
            sigma_ref_cal = sigma_ref_gy.copy()

    # Overlap bounding box in Coronal (X_view, Y_view) mm
    ox_min = max(float(x_ref_mm[0]), float(x_eval_mm[0]))
    ox_max = min(float(x_ref_mm[-1]), float(x_eval_mm[-1]))
    oy_min = max(float(y_ref_mm[0]), float(y_eval_mm[0]))
    oy_max = min(float(y_ref_mm[-1]), float(y_eval_mm[-1]))

    rx_mask = (x_ref_mm >= ox_min) & (x_ref_mm <= ox_max)
    ry_mask = (y_ref_mm >= oy_min) & (y_ref_mm <= oy_max)
    ex_mask = (x_eval_mm >= ox_min - float(dta_mm)) & (x_eval_mm <= ox_max + float(dta_mm))
    ey_mask = (y_eval_mm >= oy_min - float(dta_mm)) & (y_eval_mm <= oy_max + float(dta_mm))

    has_overlap = (
        ox_max > ox_min
        and oy_max > oy_min
        and int(np.count_nonzero(rx_mask)) >= 2
        and int(np.count_nonzero(ry_mask)) >= 2
        and int(np.count_nonzero(ex_mask)) >= 2
        and int(np.count_nonzero(ey_mask)) >= 2
    )

    if not has_overlap:
        union_bounds = (
            min(float(x_ref_mm[0]), float(x_eval_mm[0])),
            max(float(x_ref_mm[-1]), float(x_eval_mm[-1])),
            min(float(y_ref_mm[0]), float(y_eval_mm[0])),
            max(float(y_ref_mm[-1]), float(y_eval_mm[-1])),
        )
        peak_xy = _robust_peak_xy(dose_ref_cal, x_ref_mm, y_ref_mm)
        empty_gamma = np.full(dose_ref_cal.shape, np.nan, dtype=np.float64)
        return GammaAnalysisResult(
            x_ref_mm=x_ref_mm,
            y_ref_mm=y_ref_mm,
            dose_ref=dose_ref_cal,
            x_eval_mm=x_eval_mm,
            y_eval_mm=y_eval_mm,
            dose_eval=dose_eval_cal,
            in_film_mask=in_film_mask,
            x_gamma_mm=x_ref_mm,
            y_gamma_mm=y_ref_mm,
            dose_ref_overlap=dose_ref_cal,
            gamma_map=empty_gamma,
            pass_rate=float("nan"),
            mean_gamma=float("nan"),
            max_gamma=float("nan"),
            evaluated_points=0,
            slice_index=ref_info["slice_index"],
            slice_coord_mm=ref_info["slice_coord_mm"],
            slice_axis_name=ref_info["slice_axis_name"],
            edge_labels=ref_info["edge_labels"],
            dose_pct=float(dose_pct),
            dta_mm=float(dta_mm),
            cutoff_pct=float(cutoff_pct),
            is_local=bool(is_local),
            channel=channel,
            calibration_mode=calibration_mode,
            unit_label=unit_label,
            short_unit=short_unit,
            scale_factor=scale_factor,
            fov_bounds=union_bounds,
            peak_xy=peak_xy,
            status_note="No spatial overlap between registered film and RT Dose slice.",
            use_body_mask=bool(body_mask_2d is not None),
            body_structure_name=resolved_body_name,
            smooth_mm=float(smooth_mm),
            global_norm=0.0,
            sigma_ref=sigma_ref_cal,
            sigma_ref_gy_overlap=sigma_ref_gy,
            infield_mc_unc_pct=(
                infield_uncertainty_summary(dose_ref_gy, sigma_ref_gy)[1]
                if sigma_ref_gy is not None
                and infield_uncertainty_summary(dose_ref_gy, sigma_ref_gy) is not None
                else None
            ),
        )

    x_ref_c = x_ref_mm[rx_mask]
    y_ref_c = y_ref_mm[ry_mask]
    dose_ref_c = dose_ref_cal[np.ix_(ry_mask, rx_mask)].copy()

    x_eval_c = x_eval_mm[ex_mask]
    y_eval_c = y_eval_mm[ey_mask]
    dose_eval_c = dose_eval_cal[np.ix_(ey_mask, ex_mask)]

    # Exclude reference points outside the physical rotated film rectangle so
    # out-of-film corners are never falsely penalized.
    if abs(rotation_deg) >= 1e-7:
        yy_r, xx_r = np.meshgrid(y_ref_c, x_ref_c, indexing="ij")
        ref_inside_film = _points_inside_film(
            xx_r,
            yy_r,
            width=width,
            height=height,
            pixel_size=pixel_size,
            center_x=center_x,
            center_y=center_y,
            offset_x=offset_x,
            offset_y=offset_y,
            flip_h=flip_h,
            flip_v=flip_v,
            rotation_deg=rotation_deg,
        )
        dose_ref_for_gamma = np.where(ref_inside_film, dose_ref_c, 0.0)
    else:
        dose_ref_for_gamma = dose_ref_c

    dx_c = abs(float(x_ref_c[1] - x_ref_c[0])) if x_ref_c.size > 1 else 1.0
    dy_c = abs(float(y_ref_c[1] - y_ref_c[0])) if y_ref_c.size > 1 else 1.0
    cutoff_frac = max(float(cutoff_pct) / 100.0, 0.05)

    if calibration_mode == CAL_RELATIVE:
        global_norm = 100.0
    else:
        global_norm = _robust_ref_dose(dose_ref_for_gamma, dx_c, dy_c, cutoff_frac)
        is_norm = bool(getattr(ct, "_is_dose_normalized", lambda: False)())
        rx_gy = float(getattr(ct, "prescription_dose", 0.0) or 0.0)
        if is_norm and rx_gy > 0.0 and float(np.max(dose_ref_for_gamma)) > 1.8 * max(global_norm, 1e-12):
            global_norm = min(global_norm, max(1.5 * rx_gy, 1e-6))

    cutoff_val = (float(cutoff_pct) / 100.0) * global_norm
    active = (dose_ref_for_gamma >= cutoff_val) & (dose_ref_for_gamma > 0.0)

    gamma_map = np.full(dose_ref_c.shape, np.nan, dtype=np.float64)
    status_note = ""

    if global_norm <= 0.0 or not np.any(active):
        status_note = "No reference voxels exceed the lower dose cutoff in the overlap region."
    else:
        ry_idx = np.where(active.any(axis=1))[0]
        rx_idx = np.where(active.any(axis=0))[0]
        y0_i = max(0, int(ry_idx[0]) - 1)
        y1_i = min(len(y_ref_c), int(ry_idx[-1]) + 2)
        x0_i = max(0, int(rx_idx[0]) - 1)
        x1_i = min(len(x_ref_c), int(rx_idx[-1]) + 2)

        yr_sub = y_ref_c[y0_i:y1_i]
        xr_sub = x_ref_c[x0_i:x1_i]
        dr_sub = dose_ref_for_gamma[y0_i:y1_i, x0_i:x1_i]

        search_pad = max(5.0 * float(dta_mm), 2.0)
        ey_sub_m = (y_eval_c >= float(yr_sub[0]) - search_pad) & (
            y_eval_c <= float(yr_sub[-1]) + search_pad
        )
        ex_sub_m = (x_eval_c >= float(xr_sub[0]) - search_pad) & (
            x_eval_c <= float(xr_sub[-1]) + search_pad
        )
        if int(np.count_nonzero(ey_sub_m)) < 2:
            ey_sub_m = np.ones_like(y_eval_c, dtype=bool)
        if int(np.count_nonzero(ex_sub_m)) < 2:
            ex_sub_m = np.ones_like(x_eval_c, dtype=bool)

        if yr_sub.size >= 2 and xr_sub.size >= 2:
            g_sub = pymedphys.gamma(
                (yr_sub, xr_sub),
                dr_sub,
                (y_eval_c[ey_sub_m], x_eval_c[ex_sub_m]),
                dose_eval_c[np.ix_(ey_sub_m, ex_sub_m)],
                float(dose_pct),
                float(dta_mm),
                lower_percent_dose_cutoff=float(cutoff_pct),
                local_gamma=bool(is_local),
                global_normalisation=global_norm,
                max_gamma=4.5,
                quiet=True,
            )
            gamma_map[y0_i:y1_i, x0_i:x1_i] = g_sub
        else:
            g_full = pymedphys.gamma(
                (y_ref_c, x_ref_c),
                dose_ref_for_gamma,
                (y_eval_c, x_eval_c),
                dose_eval_c,
                float(dose_pct),
                float(dta_mm),
                lower_percent_dose_cutoff=float(cutoff_pct),
                local_gamma=bool(is_local),
                global_normalisation=global_norm,
                max_gamma=4.5,
                quiet=True,
            )
            gamma_map[:, :] = g_full

    valid_gamma = gamma_map[np.isfinite(gamma_map)]
    evaluated_points = int(valid_gamma.size)
    if evaluated_points > 0:
        pass_rate = float(100.0 * np.mean(valid_gamma <= 1.0))
        mean_gamma = float(np.mean(valid_gamma))
        max_gamma = float(np.max(valid_gamma))
    else:
        pass_rate = float("nan")
        mean_gamma = float("nan")
        max_gamma = float("nan")

    peak_xy = _robust_peak_xy(dose_ref_for_gamma, x_ref_c, y_ref_c)

    sigma_ref_gy_ov: np.ndarray | None = None
    infield_mc_pct: float | None = None
    if sigma_ref_gy is not None:
        sigma_ref_gy_ov = sigma_ref_gy[np.ix_(ry_mask, rx_mask)].copy()
        dose_gy_ov = dose_ref_gy[np.ix_(ry_mask, rx_mask)]
        if abs(rotation_deg) >= 1e-7:
            dose_gy_for_unc = np.where(ref_inside_film, dose_gy_ov, 0.0)
        else:
            dose_gy_for_unc = dose_gy_ov
        unc_summary = infield_uncertainty_summary(dose_gy_for_unc, sigma_ref_gy_ov, threshold_frac=0.50)
        if unc_summary is not None:
            infield_mc_pct = unc_summary[1]

    return GammaAnalysisResult(
        x_ref_mm=x_ref_mm,
        y_ref_mm=y_ref_mm,
        dose_ref=dose_ref_cal,
        x_eval_mm=x_eval_mm,
        y_eval_mm=y_eval_mm,
        dose_eval=dose_eval_cal,
        in_film_mask=in_film_mask,
        x_gamma_mm=x_ref_c,
        y_gamma_mm=y_ref_c,
        dose_ref_overlap=dose_ref_c,
        gamma_map=gamma_map,
        pass_rate=pass_rate,
        mean_gamma=mean_gamma,
        max_gamma=max_gamma,
        evaluated_points=evaluated_points,
        slice_index=ref_info["slice_index"],
        slice_coord_mm=ref_info["slice_coord_mm"],
        slice_axis_name=ref_info["slice_axis_name"],
        edge_labels=ref_info["edge_labels"],
        dose_pct=float(dose_pct),
        dta_mm=float(dta_mm),
        cutoff_pct=float(cutoff_pct),
        is_local=bool(is_local),
        channel=channel,
        calibration_mode=calibration_mode,
        unit_label=unit_label,
        short_unit=short_unit,
        scale_factor=scale_factor,
        fov_bounds=(ox_min, ox_max, oy_min, oy_max),
        peak_xy=peak_xy,
        status_note=status_note,
        use_body_mask=bool(body_mask_2d is not None),
        body_structure_name=resolved_body_name,
        smooth_mm=float(smooth_mm),
        global_norm=float(global_norm),
        sigma_ref=sigma_ref_cal,
        sigma_ref_gy_overlap=sigma_ref_gy_ov,
        infield_mc_unc_pct=infield_mc_pct,
    )


def _axis_extent(x: np.ndarray, y: np.ndarray) -> list[float]:
    """Half-pixel outer extent ``[x0, x1, y0, y1]`` for ``imshow(origin='lower')``."""
    dx = 0.5 * float(x[1] - x[0]) if x.size > 1 else 0.5
    dy = 0.5 * float(y[1] - y[0]) if y.size > 1 else 0.5
    return [
        float(x[0]) - dx,
        float(x[-1]) + dx,
        float(y[0]) - dy,
        float(y[-1]) + dy,
    ]


def _sample_profile_1d(
    res: GammaAnalysisResult,
    cross_x: float,
    cross_y: float,
    axis_mode: str,
) -> dict[str, Any]:
    """Sample 1D TOPAS reference, registered film, and gamma along X or Y."""
    ox_min, ox_max, oy_min, oy_max = res.fov_bounds
    is_x = axis_mode == PROFILE_X

    if is_x:
        coords = res.x_gamma_mm
        if coords.size < 2:
            coords = np.linspace(ox_min, ox_max, 100)
        pts_q = np.column_stack([np.full_like(coords, cross_y), coords])
        coord_label = "Coronal X (mm)"
        title = f"X Profile at Y = {cross_y:.2f} mm"
        marker_pos = cross_x
    else:
        coords = res.y_gamma_mm
        if coords.size < 2:
            coords = np.linspace(oy_min, oy_max, 100)
        pts_q = np.column_stack([coords, np.full_like(coords, cross_x)])
        coord_label = "Coronal Y (mm)"
        title = f"Y Profile at X = {cross_x:.2f} mm"
        marker_pos = cross_y

    if res.x_ref_mm.size >= 2 and res.y_ref_mm.size >= 2:
        rgi_ref = RegularGridInterpolator(
            (res.y_ref_mm, res.x_ref_mm), res.dose_ref, bounds_error=False, fill_value=np.nan
        )
        prof_ref = rgi_ref(pts_q)
        d_ref_pt = float(rgi_ref([[cross_y, cross_x]])[0])
    else:
        prof_ref = np.full_like(coords, np.nan)
        d_ref_pt = float("nan")

    prof_sigma_ref: np.ndarray | None = None
    sigma_ref_pt = float("nan")
    if (
        res.sigma_ref is not None
        and res.sigma_ref.shape == res.dose_ref.shape
        and res.x_ref_mm.size >= 2
        and res.y_ref_mm.size >= 2
    ):
        rgi_sig = RegularGridInterpolator(
            (res.y_ref_mm, res.x_ref_mm), res.sigma_ref, bounds_error=False, fill_value=np.nan
        )
        prof_sigma_ref = np.maximum(rgi_sig(pts_q), 0.0)
        sigma_ref_pt = float(rgi_sig([[cross_y, cross_x]])[0])

    if res.x_eval_mm.size >= 2 and res.y_eval_mm.size >= 2:
        film_masked = np.where(res.in_film_mask, res.dose_eval, np.nan)
        rgi_film = RegularGridInterpolator(
            (res.y_eval_mm, res.x_eval_mm), film_masked, bounds_error=False, fill_value=np.nan
        )
        prof_film = rgi_film(pts_q)
        d_film_pt = float(rgi_film([[cross_y, cross_x]])[0])
    else:
        prof_film = np.full_like(coords, np.nan)
        d_film_pt = float("nan")

    if res.x_gamma_mm.size >= 2 and res.y_gamma_mm.size >= 2:
        rgi_g = RegularGridInterpolator(
            (res.y_gamma_mm, res.x_gamma_mm), res.gamma_map, bounds_error=False, fill_value=np.nan
        )
        gamma_pt = float(rgi_g([[cross_y, cross_x]])[0])
    else:
        gamma_pt = float("nan")

    return {
        "coords": coords,
        "prof_ref": prof_ref,
        "prof_sigma_ref": prof_sigma_ref,
        "prof_film": prof_film,
        "coord_label": coord_label,
        "title": title,
        "marker_pos": marker_pos,
        "d_ref_pt": d_ref_pt,
        "sigma_ref_pt": sigma_ref_pt,
        "d_film_pt": d_film_pt,
        "gamma_pt": gamma_pt,
    }


# ── Interactive Qt Window ───────────────────────────────────────────────────


class GammaWindow(QDialog):
    """Non-modal publication-grade 2D Film vs TOPAS RT Dose Gamma QA window."""

    def __init__(self, ct_panel):
        super().__init__(ct_panel)
        self.ct = ct_panel
        self.setWindowTitle("2D Film Gamma Analysis (Coronal)")
        self.setWindowFlag(Qt.Window, True)
        self.resize(1240, 820)

        self.last_result: GammaAnalysisResult | None = None
        self.crosshair_xy: tuple[float, float] | None = None
        self._crosshair_user_set = False
        self._body_mask_user_set = False
        self._smooth_user_set = False
        self._last_ct_dose_id: int | None = None
        self._last_state_key: tuple[Any, ...] | None = None
        self._2d_axes: list[Any] = []
        self._crosshair_lines: list[tuple[Any, Any]] = []
        self._ax_prof = None
        self.vmax_dose: float = 1.0

        self._build_ui()
        self._connect_ct_conditioning_signals()
        self._sync_conditioning_from_ct(force_body=True, force_smooth=True)
        self._apply_optional_icons()
        self.refresh_from_ct(force=True)

    # ── Public Summary Properties ───────────────────────────────────────────

    @property
    def pass_rate(self) -> float:
        return self.last_result.pass_rate if self.last_result is not None else float("nan")

    @property
    def mean_gamma(self) -> float:
        return self.last_result.mean_gamma if self.last_result is not None else float("nan")

    @property
    def max_gamma(self) -> float:
        return self.last_result.max_gamma if self.last_result is not None else float("nan")

    @property
    def evaluated_points(self) -> int:
        return self.last_result.evaluated_points if self.last_result is not None else 0

    # ── UI Construction ─────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        # Controls card (2 compact rows)
        self._controls_frame = QFrame()
        self._controls_frame.setObjectName("gammaControlsCard")
        ctrl_vbox = QVBoxLayout(self._controls_frame)
        ctrl_vbox.setContentsMargins(8, 6, 8, 6)
        ctrl_vbox.setSpacing(5)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        row1.addStretch(1)

        row1.addWidget(self._field_lbl("Preset:"))
        self.preset_combo = QComboBox()
        for label, _d, _dta in GAMMA_PRESETS:
            self.preset_combo.addItem(label)
        self.preset_combo.addItem("Custom")
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        row1.addWidget(self.preset_combo)

        row1.addWidget(self._field_lbl("Dose:"))
        self.dose_pct_spin = NoScrollDoubleSpinBox()
        self.dose_pct_spin.setRange(0.1, 20.0)
        self.dose_pct_spin.setDecimals(1)
        self.dose_pct_spin.setSingleStep(0.5)
        self.dose_pct_spin.setSuffix(" %")
        self.dose_pct_spin.setValue(3.0)
        self.dose_pct_spin.setMinimumWidth(82)
        self.dose_pct_spin.setToolTip("Dose-difference criterion (%).")
        self.dose_pct_spin.valueChanged.connect(self._on_criteria_spin_changed)
        self.dd_spin = self.dose_pct_spin
        row1.addWidget(self.dose_pct_spin)

        row1.addWidget(self._field_lbl("DTA:"))
        self.dta_mm_spin = NoScrollDoubleSpinBox()
        self.dta_mm_spin.setRange(0.2, 10.0)
        self.dta_mm_spin.setDecimals(2)
        self.dta_mm_spin.setSingleStep(0.1)
        self.dta_mm_spin.setSuffix(" mm")
        self.dta_mm_spin.setValue(1.0)
        self.dta_mm_spin.setMinimumWidth(82)
        self.dta_mm_spin.setToolTip("Distance-to-agreement criterion (mm).")
        self.dta_mm_spin.valueChanged.connect(self._on_criteria_spin_changed)
        self.dta_spin = self.dta_mm_spin
        row1.addWidget(self.dta_mm_spin)

        row1.addWidget(self._field_lbl("Cutoff:"))
        self.cutoff_pct_spin = NoScrollDoubleSpinBox()
        self.cutoff_pct_spin.setRange(0.0, 90.0)
        self.cutoff_pct_spin.setDecimals(1)
        self.cutoff_pct_spin.setSingleStep(1.0)
        self.cutoff_pct_spin.setSuffix(" %")
        self.cutoff_pct_spin.setValue(10.0)
        self.cutoff_pct_spin.setMinimumWidth(82)
        self.cutoff_pct_spin.setToolTip(
            "Lower percent reference dose cutoff below which gamma is not evaluated."
        )
        self.cutoff_pct_spin.valueChanged.connect(self._on_any_param_changed)
        self.cutoff_spin = self.cutoff_pct_spin
        row1.addWidget(self.cutoff_pct_spin)

        row1.addWidget(self._field_lbl("Norm:"))
        self.norm_type_combo = QComboBox()
        self.norm_type_combo.addItems([NORM_GLOBAL, NORM_LOCAL])
        self.norm_type_combo.setToolTip(
            "Global normalizes % dose difference to peak reference dose (Van Dyk); "
            "Local normalizes at each evaluated point."
        )
        self.norm_type_combo.currentIndexChanged.connect(self._on_any_param_changed)
        row1.addWidget(self.norm_type_combo)

        row1.addWidget(self._field_lbl("Profile:"))
        self.profile_axis_combo = QComboBox()
        self.profile_axis_combo.addItems([PROFILE_X, PROFILE_Y])
        self.profile_axis_combo.setToolTip(
            "Select horizontal (X) or vertical (Y) 1D cross-profile through the crosshair."
        )
        self.profile_axis_combo.currentIndexChanged.connect(self._on_profile_axis_changed)
        row1.addWidget(self.profile_axis_combo)
        row1.addStretch(1)
        ctrl_vbox.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        row2.addStretch(1)

        row2.addWidget(self._field_lbl("Channel:"))
        self.channel_combo = QComboBox()
        self.channel_combo.addItems(list(FILM_CHANNELS))
        self.channel_combo.setToolTip(
            "Optical color channel converted to netOD (Red for EBT3 up to ~10 Gy, "
            "Green for higher-dose UHDR regimes)."
        )
        self.channel_combo.currentIndexChanged.connect(self._on_any_param_changed)
        row2.addWidget(self.channel_combo)

        row2.addWidget(self._field_lbl("Calibration:"))
        self.calibration_combo = QComboBox()
        self.calibration_combo.addItems(list(CALIBRATION_MODES))
        self.calibration_combo.setToolTip(
            "Film-to-dose conversion mode: automatic in-field sensitometric fit, "
            "relative % of 99th-percentile peak, or AAPM TG-235 batch polynomial."
        )
        self.calibration_combo.currentIndexChanged.connect(self._on_calibration_mode_changed)
        row2.addWidget(self.calibration_combo)

        row2.addWidget(self._field_lbl("Smooth σ:"))
        self.smooth_mm_spin = NoScrollDoubleSpinBox()
        self.smooth_mm_spin.setRange(0.0, 5.0)
        self.smooth_mm_spin.setDecimals(2)
        self.smooth_mm_spin.setSingleStep(0.10)
        self.smooth_mm_spin.setSuffix(" mm")
        self.smooth_mm_spin.setValue(0.0)
        self.smooth_mm_spin.setMinimumWidth(82)
        self.smooth_mm_spin.setToolTip(
            "Gaussian smoothing sigma (mm) applied to the Coronal reference dose before gamma evaluation."
        )
        self.smooth_mm_spin.valueChanged.connect(self._on_smooth_spin_changed)
        row2.addWidget(self.smooth_mm_spin)

        self.body_mask_cb = QCheckBox("Clip to Structure")
        self.body_mask_cb.setToolTip(
            "Clip Coronal reference dose to the body or target contour to suppress out-of-body air spikes."
        )
        self.body_mask_cb.toggled.connect(self._on_body_mask_toggled)
        row2.addWidget(self.body_mask_cb)

        row2.addSpacing(10)

        self.recompute_btn = QPushButton("Recompute")
        self.recompute_btn.setObjectName("primaryButton")
        self.recompute_btn.setToolTip("Recompute 2D gamma analysis from active CT and film state.")
        self.recompute_btn.clicked.connect(lambda: self.refresh_from_ct(force=True))
        row2.addWidget(self.recompute_btn)

        self.export_csv_btn = QPushButton("Export CSV…")
        self.export_csv_btn.setToolTip("Export 2D gamma map and summary metrics to CSV.")
        self.export_csv_btn.clicked.connect(self._on_export_csv)
        row2.addWidget(self.export_csv_btn)

        self.export_pdf_btn = QPushButton("Export PDF…")
        self.export_pdf_btn.setToolTip("Export publication-quality white-canvas 2D Gamma QA report to PDF.")
        self.export_pdf_btn.clicked.connect(self._on_export_pdf)
        row2.addWidget(self.export_pdf_btn)
        row2.addStretch(1)

        ctrl_vbox.addLayout(row2)

        self._cal_params_widget = QWidget()
        cal_row = QHBoxLayout(self._cal_params_widget)
        cal_row.setContentsMargins(0, 2, 0, 0)
        cal_row.setSpacing(6)
        cal_row.addStretch(1)
        cal_row.addWidget(self._field_lbl("Batch Curve  D = a·netOD + b·netODⁿ :"))
        cal_row.addWidget(self._field_lbl("a:"))
        self.cal_a_spin = NoScrollDoubleSpinBox()
        self.cal_a_spin.setRange(-10000.0, 10000.0)
        self.cal_a_spin.setDecimals(3)
        self.cal_a_spin.setSingleStep(0.5)
        self.cal_a_spin.setValue(10.0)
        self.cal_a_spin.setMinimumWidth(82)
        self.cal_a_spin.setToolTip("Linear coefficient a in D = a·netOD + b·netODⁿ (Gy).")
        self.cal_a_spin.valueChanged.connect(self._on_any_param_changed)
        cal_row.addWidget(self.cal_a_spin)

        cal_row.addWidget(self._field_lbl("b:"))
        self.cal_b_spin = NoScrollDoubleSpinBox()
        self.cal_b_spin.setRange(-10000.0, 10000.0)
        self.cal_b_spin.setDecimals(3)
        self.cal_b_spin.setSingleStep(0.5)
        self.cal_b_spin.setValue(15.0)
        self.cal_b_spin.setMinimumWidth(82)
        self.cal_b_spin.setToolTip("Nonlinear coefficient b in D = a·netOD + b·netODⁿ (Gy).")
        self.cal_b_spin.valueChanged.connect(self._on_any_param_changed)
        cal_row.addWidget(self.cal_b_spin)

        cal_row.addWidget(self._field_lbl("n:"))
        self.cal_n_spin = NoScrollDoubleSpinBox()
        self.cal_n_spin.setRange(0.5, 6.0)
        self.cal_n_spin.setDecimals(2)
        self.cal_n_spin.setSingleStep(0.1)
        self.cal_n_spin.setValue(2.0)
        self.cal_n_spin.setMinimumWidth(78)
        self.cal_n_spin.setToolTip("Exponent n in D = a·netOD + b·netODⁿ (AAPM TG-235).")
        self.cal_n_spin.valueChanged.connect(self._on_any_param_changed)
        cal_row.addWidget(self.cal_n_spin)
        cal_row.addStretch(1)

        self._cal_params_widget.setVisible(False)
        ctrl_vbox.addWidget(self._cal_params_widget)
        root.addWidget(self._controls_frame)

        # Summary KPI strip
        self._kpi_frame = QFrame()
        self._kpi_frame.setObjectName("gammaKpiStrip")
        kpi_row = QHBoxLayout(self._kpi_frame)
        kpi_row.setContentsMargins(10, 5, 10, 5)
        kpi_row.setSpacing(14)

        self.pass_rate_lbl = QLabel("Gamma Pass Rate (γ ≤ 1): N/A")
        kpi_row.addWidget(self.pass_rate_lbl)

        self.kpi_details_lbl = QLabel("")
        self.kpi_details_lbl.setObjectName("mutedLabel")
        self.kpi_details_lbl.setWordWrap(True)
        kpi_row.addWidget(self.kpi_details_lbl, 1)
        root.addWidget(self._kpi_frame)

        # 2x2 Matplotlib canvas + toolbar
        self.figure = Figure(figsize=(10.2, 6.4))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        style_mpl_toolbar(self.toolbar, self.canvas)
        root.addWidget(self.canvas, 1)
        root.addWidget(self.toolbar)

        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)

        self._style_cards()

    @staticmethod
    def _field_lbl(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("fieldLabel")
        return lbl

    def _apply_optional_icons(self):
        try:
            import icons  # type: ignore

            if hasattr(icons, "apply_dialog_icons"):
                icons.apply_dialog_icons(self)
        except Exception:
            pass

    def _style_cards(self):
        c = theme.current_colors()
        card_qss = (
            f"QFrame#gammaControlsCard, QFrame#gammaKpiStrip {{"
            f" background: {c['card']};"
            f" border: 1px solid {c['border']};"
            f" border-radius: 6px;"
            f"}}"
        )
        self._controls_frame.setStyleSheet(card_qss)
        self._kpi_frame.setStyleSheet(card_qss)
        self._refresh_kpi_labels()

    # ── Theme & State Sync Hooks ────────────────────────────────────────────

    def _connect_ct_conditioning_signals(self):
        ct = self.ct
        body_combo = getattr(ct, "isodose_body_combo", None)
        if body_combo is not None and hasattr(body_combo, "currentIndexChanged"):
            try:
                body_combo.currentIndexChanged.connect(self._on_ct_body_changed)
            except Exception:
                pass
        smooth_slider = getattr(ct, "isodose_smooth_slider", None)
        if smooth_slider is not None and hasattr(smooth_slider, "valueChanged"):
            try:
                smooth_slider.valueChanged.connect(self._on_ct_smooth_changed)
            except Exception:
                pass

    def closeEvent(self, event):
        ct = self.ct
        body_combo = getattr(ct, "isodose_body_combo", None)
        if body_combo is not None:
            try:
                body_combo.currentIndexChanged.disconnect(self._on_ct_body_changed)
            except Exception:
                pass
        smooth_slider = getattr(ct, "isodose_smooth_slider", None)
        if smooth_slider is not None:
            try:
                smooth_slider.valueChanged.disconnect(self._on_ct_smooth_changed)
            except Exception:
                pass
        super().closeEvent(event)

    def _coronal_mean_spacing_mm(self) -> float:
        ct = self.ct
        img = getattr(ct, "image", None)
        if img is None:
            return 0.5
        sp = tuple(float(s) for s in img.GetSpacing())
        cor_view = getattr(ct, "views", {}).get("Coronal")
        dc = getattr(ct, "rcf_direction_cosines", None)
        if dc is None and cor_view is not None:
            dc = tuple(float(v) for v in cor_view["reslice"].GetResliceAxesDirectionCosines())
        if dc is None:
            return float(0.5 * (sp[0] + sp[2]))
        r_img = np.asarray(dc[0:3], dtype=np.float64)
        u_img = np.asarray(dc[3:6], dtype=np.float64)
        sp_r = abs(sp[0] * r_img[0]) + abs(sp[1] * r_img[1]) + abs(sp[2] * r_img[2])
        sp_u = abs(sp[0] * u_img[0]) + abs(sp[1] * u_img[1]) + abs(sp[2] * u_img[2])
        return max(0.5 * float(sp_r + sp_u), 1e-3)

    def _coronal_has_mc_spikes(self) -> bool:
        ct = self.ct
        try:
            ref = extract_coronal_reference_dose(ct)
        except Exception:
            return False
        d = ref["dose_ref"]
        x_mm, y_mm = ref["x_ref_mm"], ref["y_ref_mm"]
        if d.size == 0:
            return False
        dx = abs(float(x_mm[1] - x_mm[0])) if x_mm.size > 1 else 1.0
        dy = abs(float(y_mm[1] - y_mm[0])) if y_mm.size > 1 else 1.0
        rob = _robust_ref_dose(d, dx, dy)
        return bool(rob > 0.0 and float(np.max(d)) > 1.5 * rob)

    def _sync_conditioning_from_ct(
        self,
        *,
        force_body: bool = False,
        force_smooth: bool = False,
    ):
        ct = self.ct
        structures = getattr(ct, "structures", None) or {}
        iso_body = getattr(ct, "_isodose_body_name", None)
        if not iso_body:
            combo = getattr(ct, "isodose_body_combo", None)
            if combo is not None:
                txt = combo.currentText().strip()
                if txt and txt not in ("(None)", "(none)") and txt in structures:
                    iso_body = txt

        has_any_mask = _resolve_body_structure_name(ct) is not None
        self.body_mask_cb.setEnabled(has_any_mask or bool(iso_body))

        if force_body or not self._body_mask_user_set:
            self.body_mask_cb.blockSignals(True)
            self.body_mask_cb.setChecked(bool(iso_body and iso_body in structures))
            self.body_mask_cb.blockSignals(False)

        slider = getattr(ct, "isodose_smooth_slider", None)
        slider_val = int(slider.value()) if slider is not None else 0
        if force_smooth or not self._smooth_user_set:
            if slider_val <= 0:
                target_smooth = 0.0
            elif slider_val == 10 and not iso_body and not self._coronal_has_mc_spikes():
                # Fresh default slider=10 on noiseless analytic phantoms stays at 0.00 mm.
                target_smooth = 0.0
            else:
                mean_sp = self._coronal_mean_spacing_mm()
                target_smooth = float(np.clip(round(0.1 * slider_val * mean_sp, 1), 0.0, 2.0))
            self.smooth_mm_spin.blockSignals(True)
            self.smooth_mm_spin.setValue(target_smooth)
            self.smooth_mm_spin.blockSignals(False)

        self._last_ct_dose_id = (
            id(ct._dose_raw) if getattr(ct, "_dose_raw", None) is not None else None
        )

    def _on_ct_body_changed(self, _idx=None):
        self._body_mask_user_set = False
        self._sync_conditioning_from_ct(force_body=True, force_smooth=False)
        self.refresh_from_ct(force=True)

    def _on_ct_smooth_changed(self, val=None):
        self._smooth_user_set = False
        ct = self.ct
        mean_sp = self._coronal_mean_spacing_mm()
        sval = int(val) if val is not None else int(ct.isodose_smooth_slider.value())
        target = 0.0 if sval <= 0 else float(np.clip(round(0.1 * sval * mean_sp, 1), 0.0, 2.0))
        self.smooth_mm_spin.blockSignals(True)
        self.smooth_mm_spin.setValue(target)
        self.smooth_mm_spin.blockSignals(False)
        self.refresh_from_ct(force=True)

    def on_theme_changed(self):
        """Refresh cards, Matplotlib 2x2 axes, and toolbar when light/dark mode toggles."""
        self._style_cards()
        style_mpl_toolbar(self.toolbar, self.canvas)
        self._apply_optional_icons()
        self._replot_all()

    def _current_state_key(self) -> tuple[Any, ...] | None:
        ct = self.ct
        if (
            getattr(ct, "image", None) is None
            or "Coronal" not in getattr(ct, "views", {})
            or getattr(ct, "_dose_raw", None) is None
            or getattr(ct, "rcf_rgba", None) is None
            or getattr(ct, "rcf_actor", None) is None
        ):
            return None

        gy_scale = float(ct.dose_scale_spin.value()) if hasattr(ct, "dose_scale_spin") else 1.0
        gy_scale *= float(getattr(ct, "ref_dose_scale_factor", 1.0))
        pinned_idx = getattr(ct, "rcf_film_coronal_index", None)
        slice_idx = (
            int(pinned_idx)
            if pinned_idx is not None
            else int(ct._slice_index_for_view("Coronal"))
        )
        dc = getattr(ct, "rcf_direction_cosines", None) or tuple(
            float(v) for v in ct.views["Coronal"]["reslice"].GetResliceAxesDirectionCosines()
        )
        body_name = _resolve_body_structure_name(ct) if self.body_mask_cb.isChecked() else None
        is_norm = bool(getattr(ct, "_is_dose_normalized", lambda: False)())
        rx_gy = round(float(getattr(ct, "prescription_dose", 0.0) or 0.0), 6)
        return (
            id(ct.image),
            id(ct._dose_raw),
            id(getattr(ct, "_dose_unc_raw", None)),
            round(gy_scale, 9),
            is_norm,
            rx_gy,
            slice_idx,
            tuple(round(float(v), 6) for v in dc),
            id(ct.rcf_rgba),
            round(float(ct.rcf_pixel_size_spin.value()), 6),
            round(float(ct.rcf_offset_x_spin.value()), 4),
            round(float(ct.rcf_offset_y_spin.value()), 4),
            round(float(ct.rcf_rotation_spin.value()), 4),
            bool(ct.rcf_flip_h_cb.isChecked()),
            bool(ct.rcf_flip_v_cb.isChecked()),
            round(float(self.dose_pct_spin.value()), 3),
            round(float(self.dta_mm_spin.value()), 3),
            round(float(self.cutoff_pct_spin.value()), 3),
            self.norm_type_combo.currentText(),
            self.channel_combo.currentText(),
            self.calibration_combo.currentText(),
            round(float(self.cal_a_spin.value()), 5),
            round(float(self.cal_b_spin.value()), 5),
            round(float(self.cal_n_spin.value()), 4),
            bool(self.body_mask_cb.isChecked()),
            body_name,
            round(float(self.smooth_mm_spin.value()), 3),
        )

    def refresh_from_ct(self, force: bool = False):
        """Re-extract Coronal dose & registered film from ``self.ct`` and update plots."""
        cur_dose_id = (
            id(self.ct._dose_raw) if getattr(self.ct, "_dose_raw", None) is not None else None
        )
        if cur_dose_id != self._last_ct_dose_id:
            self._sync_conditioning_from_ct(force_body=False, force_smooth=False)
        else:
            has_any_mask = _resolve_body_structure_name(self.ct) is not None
            self.body_mask_cb.setEnabled(
                has_any_mask or bool(getattr(self.ct, "_isodose_body_name", None))
            )

        key = self._current_state_key()
        if key is None:
            self.last_result = None
            self._last_state_key = None
            self._refresh_kpi_labels(
                missing_msg="Film or RT Dose unavailable: load CT, RT Dose, and film image."
            )
            self.figure.clear()
            self.canvas.draw_idle()
            return

        if not force and key == self._last_state_key and self.last_result is not None:
            return

        self._last_state_key = key
        use_mask = bool(self.body_mask_cb.isChecked())
        body_name = _resolve_body_structure_name(self.ct) if use_mask else None
        res = compute_film_gamma_from_ct(
            self.ct,
            dose_pct=float(self.dose_pct_spin.value()),
            dta_mm=float(self.dta_mm_spin.value()),
            cutoff_pct=float(self.cutoff_pct_spin.value()),
            is_local=(self.norm_type_combo.currentText() == NORM_LOCAL),
            channel=self.channel_combo.currentText(),
            calibration_mode=self.calibration_combo.currentText(),
            cal_a=float(self.cal_a_spin.value()),
            cal_b=float(self.cal_b_spin.value()),
            cal_n=float(self.cal_n_spin.value()),
            use_body_mask=use_mask,
            body_structure_name=body_name,
            smooth_mm=float(self.smooth_mm_spin.value()),
        )
        self.last_result = res

        ox_min, ox_max, oy_min, oy_max = res.fov_bounds
        if (
            not self._crosshair_user_set
            or self.crosshair_xy is None
            or not (ox_min <= self.crosshair_xy[0] <= ox_max)
            or not (oy_min <= self.crosshair_xy[1] <= oy_max)
        ):
            self.crosshair_xy = res.peak_xy
            self._crosshair_user_set = False

        self._refresh_kpi_labels()
        self._replot_all()

    # ── Control Callbacks ───────────────────────────────────────────────────

    def _on_preset_changed(self, idx: int):
        if 0 <= idx < len(GAMMA_PRESETS):
            _label, d_pct, dta = GAMMA_PRESETS[idx]
            self.dose_pct_spin.blockSignals(True)
            self.dta_mm_spin.blockSignals(True)
            self.dose_pct_spin.setValue(d_pct)
            self.dta_mm_spin.setValue(dta)
            self.dose_pct_spin.blockSignals(False)
            self.dta_mm_spin.blockSignals(False)
            self.refresh_from_ct(force=True)

    def _on_criteria_spin_changed(self, _val=None):
        d_pct = round(float(self.dose_pct_spin.value()), 2)
        dta = round(float(self.dta_mm_spin.value()), 2)
        matched = len(GAMMA_PRESETS)  # "Custom"
        for i, (_lbl, pd, pdta) in enumerate(GAMMA_PRESETS):
            if abs(d_pct - pd) < 1e-3 and abs(dta - pdta) < 1e-3:
                matched = i
                break
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(matched)
        self.preset_combo.blockSignals(False)
        self.refresh_from_ct(force=True)

    def _on_calibration_mode_changed(self, _idx=None):
        is_poly = self.calibration_combo.currentText() == CAL_POLYNOMIAL
        self._cal_params_widget.setVisible(is_poly)
        self.refresh_from_ct(force=True)

    def _on_smooth_spin_changed(self, _val=None):
        self._smooth_user_set = True
        self.refresh_from_ct(force=True)

    def _on_body_mask_toggled(self, _checked=None):
        self._body_mask_user_set = True
        self.refresh_from_ct(force=True)

    def _on_any_param_changed(self, _val=None):
        self.refresh_from_ct(force=True)

    def _on_profile_axis_changed(self, _idx=None):
        self._update_crosshair_and_profile()

    def _on_canvas_click(self, event):
        if (
            self.last_result is None
            or event.inaxes not in self._2d_axes
            or event.xdata is None
            or event.ydata is None
        ):
            return
        # Ignore clicks when Matplotlib pan/zoom tool is active
        if getattr(self.toolbar, "mode", ""):
            return
        ox_min, ox_max, oy_min, oy_max = self.last_result.fov_bounds
        cx = float(np.clip(event.xdata, ox_min, ox_max))
        cy = float(np.clip(event.ydata, oy_min, oy_max))
        self.crosshair_xy = (cx, cy)
        self._crosshair_user_set = True
        self._update_crosshair_and_profile()

    # ── KPI Strip Formatting ────────────────────────────────────────────────

    def _pass_rate_color(self, pass_rate: float) -> str:
        c = theme.current_colors()
        if not np.isfinite(pass_rate):
            return c["muted"]
        if pass_rate >= 95.0:
            return c["ready"]
        if pass_rate >= 85.0:
            return c["warn"]
        return "#f87171" if theme.current_mode() == "dark" else "#dc2626"

    def _refresh_kpi_labels(self, missing_msg: str | None = None):
        c = theme.current_colors()
        res = self.last_result
        if res is None:
            self.pass_rate_lbl.setText("Gamma Pass Rate (γ ≤ 1): N/A")
            self.pass_rate_lbl.setStyleSheet(
                f"color: {c['muted']}; font-size: 13.5px; font-weight: 700;"
            )
            self.kpi_details_lbl.setText(missing_msg or "")
            return

        col = self._pass_rate_color(res.pass_rate)
        if np.isfinite(res.pass_rate):
            self.pass_rate_lbl.setText(f"Gamma Pass Rate (γ ≤ 1): {res.pass_rate:.1f}%")
            mean_str = f"{res.mean_gamma:.2f}"
            max_str = f"{res.max_gamma:.2f}"
        else:
            self.pass_rate_lbl.setText("Gamma Pass Rate (γ ≤ 1): N/A")
            mean_str = "N/A"
            max_str = "N/A"
        self.pass_rate_lbl.setStyleSheet(
            f"color: {col}; font-size: 13.5px; font-weight: 700;"
        )

        norm_tag = "Local" if res.is_local else "Global"
        cond_bits = []
        if res.infield_mc_unc_pct is not None and np.isfinite(res.infield_mc_unc_pct):
            cond_bits.append(f"MC ±{res.infield_mc_unc_pct:.1f}%")
        if res.use_body_mask and res.body_structure_name:
            cond_bits.append(f"Clip: {res.body_structure_name}")
        if res.smooth_mm > 1e-6:
            cond_bits.append(f"Smooth σ = {res.smooth_mm:.2f} mm")
        cond_sfx = f"   ·   {' · '.join(cond_bits)}" if cond_bits else ""
        details = (
            f"Mean γ: {mean_str}   ·   Max γ: {max_str}   ·   "
            f"Evaluated Points: {res.evaluated_points:,}   ·   "
            f"Coronal Slice {res.slice_index + 1} "
            f"({res.slice_axis_name} = {res.slice_coord_mm:.2f} mm)   ·   "
            f"{res.dose_pct:.1f}% / {res.dta_mm:.2f} mm ({norm_tag}, ≥{res.cutoff_pct:.0f}% cutoff)"
            f"{cond_sfx}"
        )
        if res.status_note:
            details += f"   ·   {res.status_note}"
        self.kpi_details_lbl.setText(details)

    # ── 2x2 Plotting & Live Crosshair Redraw ────────────────────────────────

    def _compute_display_vmax_dose(self, res: GammaAnalysisResult) -> float:
        ref_ov_max = float(np.nanmax(res.dose_ref_overlap)) if res.dose_ref_overlap.size else 0.0
        film_in = res.dose_eval[res.in_film_mask] if np.any(res.in_film_mask) else res.dose_eval
        film_p995 = float(np.nanpercentile(film_in, 99.5)) if film_in.size else 0.0
        if res.calibration_mode == CAL_RELATIVE:
            return max(105.0, min(max(ref_ov_max, film_p995, 1e-6), 125.0))

        dx_g = abs(float(res.x_gamma_mm[1] - res.x_gamma_mm[0])) if res.x_gamma_mm.size > 1 else 1.0
        dy_g = abs(float(res.y_gamma_mm[1] - res.y_gamma_mm[0])) if res.y_gamma_mm.size > 1 else 1.0
        cutoff_frac = max(res.cutoff_pct / 100.0, 0.05)
        ref_robust = _robust_ref_dose(res.dose_ref_overlap, dx_g, dy_g, cutoff_frac)
        is_norm = bool(getattr(self.ct, "_is_dose_normalized", lambda: False)())
        rx_gy = float(getattr(self.ct, "prescription_dose", 0.0) or 0.0)
        if ref_ov_max <= 1.5 * max(ref_robust, 1e-9):
            ref_disp_max = ref_ov_max
            if is_norm and rx_gy > 0.0 and 0.25 * rx_gy <= ref_robust <= 4.0 * rx_gy:
                ref_disp_max = max(ref_disp_max, 1.05 * rx_gy)
        else:
            ov_pos = res.dose_ref_overlap[
                np.isfinite(res.dose_ref_overlap) & (res.dose_ref_overlap > 0.0)
            ]
            p995 = float(np.percentile(ov_pos, 99.5)) if ov_pos.size else ref_robust
            ref_disp_max = min(p995, ref_robust * 1.25)
            if is_norm and rx_gy > 0.0:
                ref_disp_max = max(1.25 * rx_gy, ref_robust * 1.15)
        return max(ref_disp_max, film_p995, 1e-6)

    def _replot_all(self):
        self.figure.clear()
        self._2d_axes = []
        self._crosshair_lines = []
        self._ax_prof = None

        res = self.last_result
        if res is None:
            self.canvas.draw_idle()
            return

        c = theme.current_colors()
        self._render_2x2_into_figure(self.figure, res, colors=c, publication=False)
        self.canvas.draw_idle()

    def _render_2x2_into_figure(
        self,
        fig: Figure,
        res: GammaAnalysisResult,
        *,
        colors: dict[str, str],
        publication: bool = False,
    ):
        configure_mpl_typography()
        gs = fig.add_gridspec(
            2,
            1,
            left=0.055,
            right=0.965,
            top=0.93,
            bottom=0.09,
            hspace=0.34,
            height_ratios=[1.35, 1.0],
        )
        gs_top = gs[0].subgridspec(1, 3, wspace=0.28)
        ax_ref = fig.add_subplot(gs_top[0, 0])
        ax_film = fig.add_subplot(gs_top[0, 1])
        ax_gamma = fig.add_subplot(gs_top[0, 2])
        ax_prof = fig.add_subplot(gs[1])

        if not publication:
            apply_mpl_theme(fig, [ax_ref, ax_film, ax_gamma, ax_prof], colors)

        ox_min, ox_max, oy_min, oy_max = res.fov_bounds
        cx, cy = self.crosshair_xy if self.crosshair_xy is not None else res.peak_xy

        # Spike-resistant shared display vmax for TOPAS Reference & Registered Film maps
        ref_ov_max = float(np.nanmax(res.dose_ref_overlap)) if res.dose_ref_overlap.size else 0.0
        vmax_dose = self._compute_display_vmax_dose(res)
        if not publication:
            self.vmax_dose = vmax_dose

        dose_cmap = mpl.colormaps["turbo"]
        x_lbl = "Coronal X (mm)"
        y_lbl = "Coronal Y (mm)"

        # 1) TOPAS Reference Dose
        im_ref = ax_ref.imshow(
            res.dose_ref,
            origin="lower",
            extent=_axis_extent(res.x_ref_mm, res.y_ref_mm),
            cmap=dose_cmap,
            vmin=0.0,
            vmax=vmax_dose,
            aspect="equal",
            interpolation="bilinear",
        )
        ax_ref.set_title("TOPAS Reference Dose", fontsize=11.5, pad=6)

        # 2) Registered Film Dose
        film_disp = np.where(res.in_film_mask, res.dose_eval, np.nan)
        im_film = ax_film.imshow(
            film_disp,
            origin="lower",
            extent=_axis_extent(res.x_eval_mm, res.y_eval_mm),
            cmap=dose_cmap,
            vmin=0.0,
            vmax=vmax_dose,
            aspect="equal",
            interpolation="bilinear",
        )
        film_title = (
            "Registered Film (% of Peak)"
            if res.calibration_mode == CAL_RELATIVE
            else "Registered Film Dose"
        )
        ax_film.set_title(film_title, fontsize=11.5, pad=6)

        # 3) 2D Gamma Map
        # Subtle underlay of reference dose contour structure so anatomy/beam context is clear
        if res.dose_ref_overlap.size and ref_ov_max > 0:
            ax_gamma.imshow(
                res.dose_ref_overlap,
                origin="lower",
                extent=_axis_extent(res.x_gamma_mm, res.y_gamma_mm),
                cmap="Greys" if publication else "gist_gray",
                vmin=0.0,
                vmax=vmax_dose * 1.4,
                alpha=0.18 if publication else 0.22,
                aspect="equal",
                interpolation="bilinear",
            )
        im_gamma = ax_gamma.imshow(
            res.gamma_map,
            origin="lower",
            extent=_axis_extent(res.x_gamma_mm, res.y_gamma_mm),
            cmap=_GAMMA_CMAP,
            vmin=0.0,
            vmax=2.0,
            aspect="equal",
            interpolation="nearest",
        )
        pr_txt = f"{res.pass_rate:.1f}% pass" if np.isfinite(res.pass_rate) else "N/A"
        ax_gamma.set_title(
            f"2D Gamma Map ({pr_txt})",
            fontsize=11.5,
            pad=6,
        )

        ch_color = "#111827" if publication else "#f8fafc"
        is_x_prof = self.profile_axis_combo.currentText() == PROFILE_X

        crosshair_pairs = []
        for ax_2d, im_obj, cbar_lbl in (
            (ax_ref, im_ref, res.short_unit),
            (ax_film, im_film, res.short_unit),
            (ax_gamma, im_gamma, "γ"),
        ):
            ax_2d.set_xlim(ox_min, ox_max)
            ax_2d.set_ylim(oy_min, oy_max)
            ax_2d.set_xlabel(x_lbl, fontsize=10.5)
            ax_2d.set_ylabel(y_lbl, fontsize=10.5)
            ax_2d.grid(False)
            for side in ("top", "right", "left", "bottom"):
                ax_2d.spines[side].set_visible(True)
                ax_2d.spines[side].set_color("#cbd5e1" if publication else colors["border_hi"])
                ax_2d.spines[side].set_linewidth(0.8)

            hline = ax_2d.axhline(
                cy,
                color=ch_color,
                lw=1.15 if is_x_prof else 0.75,
                ls="-" if is_x_prof else ":",
                alpha=0.85 if is_x_prof else 0.55,
                zorder=6,
            )
            vline = ax_2d.axvline(
                cx,
                color=ch_color,
                lw=0.75 if is_x_prof else 1.15,
                ls=":" if is_x_prof else "-",
                alpha=0.55 if is_x_prof else 0.85,
                zorder=6,
            )
            crosshair_pairs.append((hline, vline))

            divider = make_axes_locatable(ax_2d)
            cax = divider.append_axes("right", size="5%", pad=0.08)
            cb = fig.colorbar(im_obj, cax=cax)
            cb.set_label(
                cbar_lbl,
                fontsize=10.0,
                fontweight="bold",
                color="#111827" if publication else colors["text"],
                labelpad=8 if cbar_lbl == "γ" else 4,
            )
            cb.ax.tick_params(
                labelsize=9.5,
                colors="#374151" if publication else colors["muted"],
            )
            cb.outline.set_edgecolor("#cbd5e1" if publication else colors["border_hi"])
            cb.outline.set_linewidth(0.7)
            if cbar_lbl == "γ":
                cb.set_ticks([0.0, 0.5, 1.0, 1.5, 2.0])

        self._plot_profile_into_ax(ax_prof, res, cx, cy, colors=colors, publication=publication)

        if not publication:
            self._2d_axes = [ax_ref, ax_film, ax_gamma]
            self._crosshair_lines = crosshair_pairs
            self._ax_prof = ax_prof

    def _plot_profile_into_ax(
        self,
        ax_prof,
        res: GammaAnalysisResult,
        cx: float,
        cy: float,
        *,
        colors: dict[str, str],
        publication: bool = False,
    ):
        ax_prof.clear()
        if not publication:
            apply_mpl_theme(ax_prof.figure, ax_prof, colors)
        else:
            ax_prof.spines["top"].set_visible(False)
            ax_prof.spines["right"].set_visible(False)
            ax_prof.grid(False)
            ax_prof.yaxis.grid(
                True, which="major", linestyle="-", linewidth=0.6, color="#cbd5e1", alpha=0.45, zorder=0
            )
            ax_prof.set_axisbelow(True)

        prof = _sample_profile_1d(res, cx, cy, self.profile_axis_combo.currentText())
        coords = prof["coords"]
        p_ref = prof["prof_ref"]
        p_sig = prof["prof_sigma_ref"]
        p_film = prof["prof_film"]

        ref_col = "#0072B2" if (publication or theme.current_mode() == "light") else colors["accent_hi"]
        film_col = "#ea580c" if (publication or theme.current_mode() == "light") else "#fb923c"
        muted_col = "#64748b" if publication else colors["muted"]
        text_col = "#111827" if publication else colors["text"]

        has_prof_unc = (
            p_sig is not None
            and p_sig.shape == p_ref.shape
            and bool(np.any(np.isfinite(p_sig)))
        )
        ref_label = "TOPAS RT Dose (±1σ)" if has_prof_unc else "TOPAS RT Dose"
        hi_vals = p_ref

        if has_prof_unc:
            sig_clean = np.where(np.isfinite(p_sig), np.maximum(p_sig, 0.0), 0.0)
            y_lo = np.maximum(0.0, p_ref - sig_clean)
            y_hi = p_ref + sig_clean
            hi_vals = y_hi
            ax_prof.fill_between(
                coords,
                y_lo,
                y_hi,
                color=ref_col,
                alpha=0.22,
                linewidth=0,
                zorder=2,
                label="_nolegend_",
            )
            valid_idx = np.where(np.isfinite(p_ref) & np.isfinite(p_sig))[0]
            if valid_idx.size > 0:
                pick = valid_idx[decimated_errorbar_indices(valid_idx.size, target_bars=20)]
                ax_prof.errorbar(
                    coords[pick],
                    p_ref[pick],
                    yerr=[p_ref[pick] - y_lo[pick], y_hi[pick] - p_ref[pick]],
                    fmt="none",
                    ecolor=ref_col,
                    capsize=2.5,
                    elinewidth=0.9,
                    alpha=0.75,
                    zorder=3,
                    label="_nolegend_",
                )

        ax_prof.plot(
            coords,
            p_ref,
            "-",
            color=ref_col,
            linewidth=2.1,
            solid_capstyle="round",
            label=ref_label,
            zorder=4,
        )
        ax_prof.plot(
            coords,
            p_film,
            "--",
            color=film_col,
            linewidth=2.0,
            dash_capstyle="round",
            label="Registered Film",
            zorder=5,
        )
        ax_prof.axvline(
            prof["marker_pos"],
            color=muted_col,
            lw=0.9,
            ls=":",
            alpha=0.8,
            zorder=2,
            label="_nolegend_",
        )

        finite_vals = np.concatenate(
            [
                hi_vals[np.isfinite(hi_vals)],
                p_film[np.isfinite(p_film)],
            ]
        )
        disp_cap = self._compute_display_vmax_dose(res)
        if finite_vals.size and np.max(finite_vals) > 0:
            raw_top = float(np.max(finite_vals))
            if raw_top > 1.8 * max(disp_cap, 1e-6):
                y_top = disp_cap * 1.18
            else:
                y_top = raw_top * 1.12
        else:
            y_top = 1.0
        ax_prof.set_ylim(0.0, y_top)
        if coords.size > 1 and float(coords[-1]) > float(coords[0]):
            ax_prof.set_xlim(float(coords[0]), float(coords[-1]))

        pt_bits = []
        if np.isfinite(prof["d_ref_pt"]):
            if np.isfinite(prof["sigma_ref_pt"]):
                pt_bits.append(
                    f"Ref {format_dose_stat(prof['d_ref_pt'], 2)} ± "
                    f"{format_dose_stat(prof['sigma_ref_pt'], 2)} {res.short_unit}"
                )
            else:
                pt_bits.append(f"Ref {format_dose_stat(prof['d_ref_pt'], 2)} {res.short_unit}")
        if np.isfinite(prof["d_film_pt"]):
            pt_bits.append(f"Film {format_dose_stat(prof['d_film_pt'], 2)} {res.short_unit}")
        if np.isfinite(prof["gamma_pt"]):
            pt_bits.append(f"γ = {prof['gamma_pt']:.2f}")
        sub = f"  ({', '.join(pt_bits)})" if pt_bits else ""

        ax_prof.set_title(f"{prof['title']}{sub}", fontsize=11.0, pad=6, color=text_col)
        ax_prof.set_xlabel(prof["coord_label"], fontsize=10.5, color=text_col)
        ax_prof.set_ylabel(res.unit_label, fontsize=10.5, color=text_col)
        leg = ax_prof.legend(loc="upper right", fontsize=9.5, frameon=False)
        for txt in leg.get_texts():
            txt.set_color(text_col)
            txt.set_fontweight("normal")

    def _update_crosshair_and_profile(self):
        res = self.last_result
        if res is None or self._ax_prof is None:
            return
        cx, cy = self.crosshair_xy if self.crosshair_xy is not None else res.peak_xy
        is_x_prof = self.profile_axis_combo.currentText() == PROFILE_X
        for hline, vline in self._crosshair_lines:
            hline.set_ydata([cy, cy])
            hline.set_linewidth(1.15 if is_x_prof else 0.75)
            hline.set_linestyle("-" if is_x_prof else ":")
            hline.set_alpha(0.85 if is_x_prof else 0.55)

            vline.set_xdata([cx, cx])
            vline.set_linewidth(0.75 if is_x_prof else 1.15)
            vline.set_linestyle(":" if is_x_prof else "-")
            vline.set_alpha(0.55 if is_x_prof else 0.85)

        self._plot_profile_into_ax(
            self._ax_prof, res, cx, cy, colors=theme.current_colors(), publication=False
        )
        self.canvas.draw_idle()

    # ── CSV & Publication PDF Export ────────────────────────────────────────

    def export_gamma_csv(self, path: str):
        """Write summary metadata and 2D evaluated gamma grid to ``path``."""
        res = self.last_result
        if res is None:
            raise ValueError("No gamma analysis result available to export.")

        film_masked = np.where(res.in_film_mask, res.dose_eval, np.nan)
        if res.x_eval_mm.size >= 2 and res.y_eval_mm.size >= 2:
            rgi_film = RegularGridInterpolator(
                (res.y_eval_mm, res.x_eval_mm), film_masked, bounds_error=False, fill_value=np.nan
            )
            yy, xx = np.meshgrid(res.y_gamma_mm, res.x_gamma_mm, indexing="ij")
            film_on_ref = rgi_film((yy, xx))
        else:
            film_on_ref = np.full_like(res.dose_ref_overlap, np.nan)

        norm_tag = "Local" if res.is_local else "Global (Van Dyk)"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["# FLASH TPS: 2D Film Gamma Analysis"])
            w.writerow([
                "# Pass Rate (%)",
                f"{res.pass_rate:.2f}" if np.isfinite(res.pass_rate) else "N/A",
            ])
            w.writerow([
                "# Mean Gamma",
                f"{res.mean_gamma:.4f}" if np.isfinite(res.mean_gamma) else "N/A",
            ])
            w.writerow([
                "# Max Gamma",
                f"{res.max_gamma:.4f}" if np.isfinite(res.max_gamma) else "N/A",
            ])
            w.writerow(["# Evaluated Points", str(res.evaluated_points)])
            w.writerow([
                "# Criteria",
                f"{res.dose_pct:.1f}% / {res.dta_mm:.2f} mm ({norm_tag}, cutoff {res.cutoff_pct:.1f}%)",
            ])
            w.writerow(["# Channel", res.channel])
            w.writerow(["# Calibration", res.calibration_mode])
            w.writerow([
                "# Coronal Slice",
                f"{res.slice_index + 1} ({res.slice_axis_name} = {res.slice_coord_mm:.3f} mm)",
            ])
            if res.infield_mc_unc_pct is not None and np.isfinite(res.infield_mc_unc_pct):
                w.writerow(["# In-Field MC Uncertainty (1-sigma %)", f"{res.infield_mc_unc_pct:.2f}"])

            has_sig_ov = (
                res.sigma_ref_gy_overlap is not None
                and res.sigma_ref_gy_overlap.shape == res.dose_ref_overlap.shape
            )
            cols = [
                "x_mm",
                "y_mm",
                f"dose_ref_{res.short_unit}",
            ]
            if has_sig_ov:
                cols.append("ref_dose_sigma_gy")
            cols.extend([
                f"dose_film_{res.short_unit}",
                "gamma",
                "passed",
            ])
            w.writerow(cols)
            for iy, yv in enumerate(res.y_gamma_mm):
                for ix, xv in enumerate(res.x_gamma_mm):
                    gv = res.gamma_map[iy, ix]
                    if not np.isfinite(gv):
                        continue
                    dr = res.dose_ref_overlap[iy, ix]
                    df = film_on_ref[iy, ix]
                    row = [
                        f"{xv:.4f}",
                        f"{yv:.4f}",
                        f"{dr:.6g}",
                    ]
                    if has_sig_ov:
                        sg = res.sigma_ref_gy_overlap[iy, ix]
                        row.append(f"{sg:.6g}" if np.isfinite(sg) else "")
                    row.extend([
                        f"{df:.6g}" if np.isfinite(df) else "",
                        f"{gv:.4f}",
                        "1" if gv <= 1.0 else "0",
                    ])
                    w.writerow(row)

    def export_gamma_pdf(self, path: str):
        """Write a white-canvas publication 2x2 Gamma QA report PDF to ``path``."""
        res = self.last_result
        if res is None:
            raise ValueError("No gamma analysis result available to export.")

        mc_records = getattr(self.ct, "_mc_records", None)
        mc_tag = (
            f"  ·  MC ±{res.infield_mc_unc_pct:.1f}% (1σ)"
            if (res.infield_mc_unc_pct is not None and np.isfinite(res.infield_mc_unc_pct))
            else ""
        )

        with mpl.rc_context(_PUB_RC):
            fig = plt.figure(figsize=(11.0, 7.6))
            self._render_2x2_into_figure(
                fig, res, colors=theme.LIGHT, publication=True
            )
            pr_txt = f"{res.pass_rate:.1f}%" if np.isfinite(res.pass_rate) else "N/A"
            norm_tag = "Local" if res.is_local else "Global"
            fig.suptitle(
                f"2D Film Gamma Analysis  ·  Pass Rate (γ ≤ 1): {pr_txt}  ·  "
                f"{res.dose_pct:.1f}% / {res.dta_mm:.2f} mm ({norm_tag}){mc_tag}  ·  "
                f"Coronal Slice {res.slice_index + 1} ({res.slice_axis_name} = {res.slice_coord_mm:.2f} mm)",
                fontsize=12.0,
                fontweight="bold",
                color="#111827",
                y=0.985,
            )
            with PdfPages(path) as pdf:
                pdf.savefig(fig, bbox_inches="tight", pad_inches=0.08)
                plt.close(fig)

                if mc_records:
                    extra_rows = []
                    if res.infield_mc_unc_pct is not None and np.isfinite(res.infield_mc_unc_pct):
                        extra_rows.append(
                            ("Coronal In-Field MC Uncertainty (1σ)", f"±{res.infield_mc_unc_pct:.2f}%")
                        )
                    fig_rec = build_mc_records_figure(
                        mc_records,
                        title="2D Film Gamma QA",
                        extra_rows=extra_rows or None,
                        figsize=(11.0, 7.6),
                    )
                    if fig_rec is not None:
                        pdf.savefig(fig_rec, bbox_inches="tight", pad_inches=0.08)
                        plt.close(fig_rec)

    def _on_export_csv(self):
        if self.last_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Gamma Analysis CSV",
            "film_gamma_analysis.csv",
            "CSV (*.csv);;All files (*)",
        )
        if not path:
            return
        try:
            self.export_gamma_csv(path)
        except OSError as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not write CSV:\n{exc}")

    def _on_export_pdf(self):
        if self.last_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Gamma Analysis PDF",
            "film_gamma_report.pdf",
            "PDF (*.pdf);;All files (*)",
        )
        if not path:
            return
        try:
            self.export_gamma_pdf(path)
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not write PDF:\n{exc}")
