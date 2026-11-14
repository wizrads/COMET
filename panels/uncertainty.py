"""Shared Monte Carlo statistical uncertainty (1-sigma) helpers for FLASH TPS.

Provides companion uncertainty DICOM and AAPM TG-268 RECORDS JSON discovery,
linear prescription-scale uncertainty propagation, Gaussian smoothing variance
propagation, cumulative DVH/DRVH envelope calculation, and 3D line-profile
sampling.
"""

from __future__ import annotations

import json
import os
from typing import Any, Sequence

import numpy as np
import pydicom
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from vtkmodules.util.numpy_support import vtk_to_numpy

import utils
from panels.figures import format_dose_stat


# ── Companion Uncertainty & TG-268 RECORDS Discovery ────────────────────────


def discover_companion_files(
    dose_path: str,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Find companion 1-sigma uncertainty DICOM and TG-268 RECORDS JSON next to ``dose_path``.

    Checks ``<stem>_records.json`` (including its ``"uncertainty_file"`` entry),
    then ``<stem>_uncertainty.dcm``, ``<stem>_Standard_Deviation.dcm``, and
    ``<stem>_std.dcm`` using case-insensitive matching in the same folder.
    """
    if not dose_path:
        return None, None, None

    abs_dose = os.path.abspath(dose_path)
    parent = os.path.dirname(abs_dose)
    base = os.path.basename(abs_dose)
    stem, _ext = os.path.splitext(base)
    if not stem or not os.path.isdir(parent):
        return None, None, None

    try:
        entries = os.listdir(parent)
    except OSError:
        entries = []

    lower_map: dict[str, str] = {}
    for entry in sorted(entries):
        full = os.path.join(parent, entry)
        if os.path.isfile(full):
            lower_map.setdefault(entry.lower(), full)

    records_path = lower_map.get(f"{stem}_records.json".lower())
    records: dict[str, Any] | None = None
    if records_path is not None:
        try:
            with open(records_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                records = loaded
            else:
                records_path = None
        except (OSError, ValueError, TypeError):
            records = None
            records_path = None

    unc_path: str | None = None
    if records is not None:
        rec_unc = records.get("uncertainty_file")
        if isinstance(rec_unc, str) and rec_unc.strip():
            raw_cand = rec_unc.strip()
            cand_abs = raw_cand if os.path.isabs(raw_cand) else os.path.join(parent, raw_cand)
            if os.path.isfile(cand_abs) and os.path.abspath(cand_abs) != abs_dose:
                unc_path = os.path.abspath(cand_abs)
            else:
                by_name = lower_map.get(os.path.basename(raw_cand).lower())
                if by_name is not None and os.path.abspath(by_name) != abs_dose:
                    unc_path = os.path.abspath(by_name)

    if unc_path is None:
        for suffix in ("_uncertainty.dcm", "_Standard_Deviation.dcm", "_std.dcm"):
            cand = lower_map.get(f"{stem}{suffix}".lower())
            if cand is not None and os.path.abspath(cand) != abs_dose:
                unc_path = os.path.abspath(cand)
                break

    return unc_path, records_path, records


def read_rtdose_arrays(unc_path: str) -> np.ndarray:
    """Read a companion DICOM RT Dose 1-sigma uncertainty grid in Gy as ``float32``."""
    reader = getattr(utils, "read_rtdose_arrays", None)
    if callable(reader):
        raw = reader(unc_path)
        if isinstance(raw, dict):
            arr = raw.get("dose_raw", raw.get("dose", raw.get("array")))
        elif isinstance(raw, tuple):
            arr = raw[0]
        else:
            arr = raw
        return np.maximum(np.asarray(arr, dtype=np.float32), 0.0)

    ds = pydicom.dcmread(unc_path)
    scaling = float(getattr(ds, "DoseGridScaling", 1.0))
    arr = ds.pixel_array.astype(np.float32) * scaling
    return np.maximum(arr, 0.0)


def load_companion_uncertainty(
    dose_path: str,
    expected_shape: Sequence[int],
    explicit_unc_path: str | None = None,
) -> dict[str, Any]:
    """Load companion 1-sigma uncertainty and TG-268 RECORDS metadata if present.

    Never fabricates uncertainty: if no matching companion uncertainty DICOM
    exists or its shape differs from ``expected_shape``, ``dose_unc_raw`` is ``None``.
    """
    unc_path, records_path, records = discover_companion_files(dose_path)
    if explicit_unc_path and os.path.isfile(explicit_unc_path):
        unc_path = os.path.abspath(explicit_unc_path)

    want_shape = tuple(int(v) for v in expected_shape)
    unc_raw: np.ndarray | None = None
    valid_unc_path: str | None = None

    if unc_path is not None:
        try:
            arr = read_rtdose_arrays(unc_path)
            if (
                arr.ndim == 2
                and len(want_shape) == 3
                and want_shape[0] == 1
                and arr.shape == want_shape[1:]
            ):
                arr = arr[np.newaxis, :, :]
            if arr.shape == want_shape and np.all(np.isfinite(arr)):
                unc_raw = np.ascontiguousarray(arr, dtype=np.float32)
                valid_unc_path = unc_path
        except Exception:
            unc_raw = None
            valid_unc_path = None

    return {
        "dose_unc_raw": unc_raw,
        "rtdose_unc_path": valid_unc_path,
        "mc_records": records,
        "mc_records_path": records_path,
    }


def apply_explicit_uncertainty_path(ct, unc_path: str) -> bool:
    """Attach an explicit uncertainty DICOM file to ``ct`` when shapes match."""
    dose_raw = getattr(ct, "_dose_raw", None)
    if dose_raw is None or not unc_path or not os.path.isfile(unc_path):
        return False
    try:
        arr = read_rtdose_arrays(unc_path)
    except Exception:
        return False
    if (
        arr.ndim == 2
        and dose_raw.ndim == 3
        and dose_raw.shape[0] == 1
        and arr.shape == dose_raw.shape[1:]
    ):
        arr = arr[np.newaxis, :, :]
    if arr.shape != dose_raw.shape or not np.all(np.isfinite(arr)):
        return False
    ct._dose_unc_raw = np.ascontiguousarray(arr, dtype=np.float32)
    ct._rtdose_unc_path = os.path.abspath(unc_path)
    refresh_ct_uncertainty_ui(ct)
    if hasattr(ct, "_refresh_ref_point_label"):
        ct._refresh_ref_point_label()
    if hasattr(ct, "_sync_dvh_panel"):
        ct._sync_dvh_panel()
    if hasattr(ct, "_refresh_rcf_gamma_window"):
        ct._refresh_rcf_gamma_window()
    return True


# ── Linear Scaling, Variance Propagation & Summary Statistics ───────────────


def effective_gy_scale(ct) -> float:
    """Return the linear Gy display scale factor applied to ``ct._dose_raw``."""
    scale = (
        float(ct.dose_scale_spin.value())
        if hasattr(ct, "dose_scale_spin")
        else 1.0
    )
    scale *= float(getattr(ct, "ref_dose_scale_factor", 1.0))
    return scale


def _gaussian_weights_1d(sigma_px: float) -> np.ndarray:
    """Discrete 1D Gaussian weights matching ``scipy.ndimage.gaussian_filter1d``."""
    if sigma_px <= 1e-6:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(4.0 * sigma_px + 0.5))
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (grid / sigma_px) ** 2)
    return weights / weights.sum()


def propagate_gaussian_smoothing_sigma(
    sigma_2d: np.ndarray,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    *,
    body_mask: np.ndarray | None = None,
    smooth_mm: float = 0.0,
) -> np.ndarray:
    """Propagate independent voxel 1-sigma uncertainty through clipping and Gaussian smoothing.

    For linear smoothing ``D_smooth = G * D_raw``, uncorrelated voxel variances add
    with squared kernel weights: ``sigma_smooth = sqrt(G^2 * sigma_raw^2)``.
    """
    sig = np.maximum(np.asarray(sigma_2d, dtype=np.float64), 0.0)
    has_mask = (
        body_mask is not None
        and body_mask.shape == sig.shape
        and bool(np.any(body_mask))
    )
    if has_mask:
        sig = np.where(body_mask, sig, 0.0)

    sm_mm = max(float(smooth_mm), 0.0)
    if sm_mm <= 1e-6 or sig.ndim != 2 or sig.size <= 1:
        return sig

    dx = abs(float(x_mm[1] - x_mm[0])) if x_mm.size > 1 else 1.0
    dy = abs(float(y_mm[1] - y_mm[0])) if y_mm.size > 1 else 1.0
    sig_x = sm_mm / max(dx, 1e-4)
    sig_y = sm_mm / max(dy, 1e-4)
    wx2 = _gaussian_weights_1d(sig_x) ** 2
    wy2 = _gaussian_weights_1d(sig_y) ** 2

    var = sig * sig
    if has_mask:
        var_num = ndimage.convolve1d(var, wy2, axis=0, mode="constant", cval=0.0)
        var_num = ndimage.convolve1d(var_num, wx2, axis=1, mode="constant", cval=0.0)
        den = ndimage.gaussian_filter(
            body_mask.astype(np.float64),
            sigma=(sig_y, sig_x),
            mode="constant",
            cval=0.0,
        )
        return np.where(
            body_mask & (den > 1e-6),
            np.sqrt(np.maximum(var_num, 0.0)) / np.maximum(den, 1e-6),
            0.0,
        )

    var_out = ndimage.convolve1d(var, wy2, axis=0, mode="nearest")
    var_out = ndimage.convolve1d(var_out, wx2, axis=1, mode="nearest")
    return np.sqrt(np.maximum(var_out, 0.0))


def infield_uncertainty_summary(
    dose_arr: np.ndarray,
    sigma_arr: np.ndarray,
    threshold_frac: float = 0.50,
) -> tuple[float, float] | None:
    """Return ``(mean_sigma, mean_rel_pct)`` across in-field samples (``>= 50%`` of peak)."""
    d = np.asarray(dose_arr, dtype=np.float64)
    s = np.asarray(sigma_arr, dtype=np.float64)
    if d.shape != s.shape or d.size == 0:
        return None
    valid = np.isfinite(d) & np.isfinite(s) & (d > 0.0)
    if not np.any(valid):
        return None
    peak = float(np.max(d[valid]))
    if peak <= 0.0:
        return None
    infield = valid & (d >= float(threshold_frac) * peak)
    if not np.any(infield):
        infield = valid
    mean_sig = float(np.mean(s[infield]))
    mean_pct = float(100.0 * np.mean(s[infield] / d[infield]))
    return mean_sig, mean_pct


def decimated_errorbar_indices(n_points: int, target_bars: int = 20) -> np.ndarray:
    """Select ~18-22 evenly spaced sample indices so error-bar caps stay crisp."""
    if n_points <= 0:
        return np.empty(0, dtype=int)
    if n_points <= target_bars:
        return np.arange(n_points, dtype=int)
    stride = max(1, n_points // target_bars)
    return np.arange(stride // 2, n_points, stride, dtype=int)


# ── Cumulative DVH / DRVH Envelope & Metric Uncertainties ───────────────────


def _cumulative_volume_pct(values: np.ndarray, pos_edges: np.ndarray, n_voxels: int) -> np.ndarray:
    """Return cumulative volume % at ``[0.0, *pos_edges]`` matching ``DVHPanel._compute_dvh``."""
    pos = np.sort(values[values > 0.0])
    if pos.size == 0 or n_voxels <= 0:
        return np.concatenate([[100.0], np.zeros(pos_edges.size, dtype=np.float64)])
    ge_counts = pos.size - np.searchsorted(pos, pos_edges, side="left")
    return 100.0 * np.concatenate([[n_voxels], ge_counts]).astype(np.float64) / float(n_voxels)


def compute_dvh_uncertainty_bands(
    values: np.ndarray,
    unc_vals: np.ndarray,
    pos_edges: np.ndarray,
) -> dict[str, Any]:
    """Compute cumulative ``±1σ`` volume-percent envelopes and structure metric sigmas."""
    vals = np.asarray(values, dtype=np.float64)
    sigs = np.maximum(np.asarray(unc_vals, dtype=np.float64), 0.0)
    n_vox = int(vals.size)

    vals_lo = np.maximum(0.0, vals - sigs)
    vals_hi = np.maximum(0.0, vals + sigs)

    vol_lo = _cumulative_volume_pct(vals_lo, pos_edges, n_vox)
    vol_hi = _cumulative_volume_pct(vals_hi, pos_edges, n_vox)

    mean_sem = float(np.sqrt(np.mean(sigs ** 2)) / np.sqrt(max(n_vox, 1)))
    voxel_mean_sigma = float(np.mean(sigs)) if n_vox > 0 else 0.0

    p95_lo, p50_lo, p5_lo = (float(v) for v in np.percentile(vals_lo, [5.0, 50.0, 95.0]))
    p95_hi, p50_hi, p5_hi = (float(v) for v in np.percentile(vals_hi, [5.0, 50.0, 95.0]))

    return {
        "volume_pct_lo": vol_lo,
        "volume_pct_hi": vol_hi,
        "mean_sigma": mean_sem,
        "voxel_mean_sigma": voxel_mean_sigma,
        "p95_sigma": 0.5 * abs(p95_hi - p95_lo),
        "p50_sigma": 0.5 * abs(p50_hi - p50_lo),
        "p5_sigma": 0.5 * abs(p5_hi - p5_lo),
    }


# ── CT Sidebar / Normalization Uncertainty Readouts ─────────────────────────


def _roi_sigma_stats(ct, wx: float, wy: float, wz: float) -> tuple[float, float, float] | None:
    """Return ``(sem_sigma_gy, voxel_mean_sigma_gy, rel_pct)`` in the spherical ref ROI."""
    dose_raw = getattr(ct, "_dose_raw", None)
    unc_raw = getattr(ct, "_dose_unc_raw", None)
    if dose_raw is None or unc_raw is None or unc_raw.shape != dose_raw.shape:
        return None

    ox, oy, oz = ct._dose_origin_lps
    sx, sy, sz = ct._dose_spacing
    nz, ny, nx = dose_raw.shape
    radius = max(float(getattr(ct, "ref_point_radius_mm", 2.0)), 0.0)

    if radius <= 0.0:
        ix = int(round((wx - ox) / sx))
        iy = int(round((wy - oy) / sy))
        iz = int(round((wz - oz) / sz))
        if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
            return None
        d_vals = np.array([float(dose_raw[iz, iy, ix])], dtype=np.float64)
        u_vals = np.array([float(unc_raw[iz, iy, ix])], dtype=np.float64)
    else:
        ix0 = max(0, int(np.floor((wx - radius - ox) / sx)))
        ix1 = min(nx - 1, int(np.ceil((wx + radius - ox) / sx)))
        iy0 = max(0, int(np.floor((wy - radius - oy) / sy)))
        iy1 = min(ny - 1, int(np.ceil((wy + radius - oy) / sy)))
        iz0 = max(0, int(np.floor((wz - radius - oz) / sz)))
        iz1 = min(nz - 1, int(np.ceil((wz + radius - oz) / sz)))
        if ix0 > ix1 or iy0 > iy1 or iz0 > iz1:
            return None
        xs = ox + np.arange(ix0, ix1 + 1, dtype=np.float64) * sx - wx
        ys = oy + np.arange(iy0, iy1 + 1, dtype=np.float64) * sy - wy
        zs = oz + np.arange(iz0, iz1 + 1, dtype=np.float64) * sz - wz
        zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
        sphere = (xx * xx + yy * yy + zz * zz) <= radius * radius
        if not np.any(sphere):
            return None
        d_vals = dose_raw[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1][sphere].astype(np.float64)
        u_vals = unc_raw[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1][sphere].astype(np.float64)

    scale = effective_gy_scale(ct)
    d_mean = float(np.mean(d_vals)) * scale
    u_sem = float(np.sqrt(np.mean(u_vals ** 2)) / np.sqrt(max(u_vals.size, 1))) * scale
    u_vox = float(np.mean(u_vals)) * scale
    rel_pct = (100.0 * u_vox / d_mean) if d_mean > 0.0 else 0.0
    return u_sem, u_vox, rel_pct


def compute_anchor_uncertainty_line(ct) -> str | None:
    """Format concise 1-sigma uncertainty text for the active normalization anchor."""
    dose_raw = getattr(ct, "_dose_raw", None)
    unc_raw = getattr(ct, "_dose_unc_raw", None)
    if dose_raw is None or unc_raw is None or unc_raw.shape != dose_raw.shape:
        return None

    scale = effective_gy_scale(ct)
    mode = getattr(ct, "ref_anchor_mode", "click")

    if mode in ("click", "centroid") and getattr(ct, "ref_point_world", None) is not None:
        wx, wy, wz = ct.ref_point_world
        stats = _roi_sigma_stats(ct, float(wx), float(wy), float(wz))
        if stats is not None:
            _u_sem, u_vox, rel_pct = stats
            return f"MC uncertainty: ±{format_dose_stat(u_vox, 3)} Gy ({rel_pct:.1f}% 1σ)"

    if mode == "dvh_stat":
        name = getattr(ct, "ref_structure_name", None)
        stat = getattr(ct, "ref_dvh_stat", "D95")
        s_entry = (getattr(ct, "structures", None) or {}).get(name or "")
        mask_vtk = s_entry.get("vtk_mask") if s_entry else None
        if mask_vtk is not None:
            mask_arr, _cov = utils.resample_mask_to_dose(
                mask_vtk, ct._dose_origin_lps, ct._dose_spacing, ct._dose_dims
            )
            if mask_arr.any():
                d_vals = dose_raw[mask_arr].astype(np.float64) * scale
                u_vals = unc_raw[mask_arr].astype(np.float64) * scale
                if stat == "Mean":
                    anchor_val = float(np.mean(d_vals))
                    sig_val = float(np.sqrt(np.mean(u_vals ** 2)) / np.sqrt(max(u_vals.size, 1)))
                    vox_pct = (
                        100.0 * float(np.mean(u_vals)) / anchor_val
                        if anchor_val > 0.0 else 0.0
                    )
                    return (
                        f"MC uncertainty: ±{format_dose_stat(sig_val, 3)} Gy SEM "
                        f"({vox_pct:.1f}% voxel 1σ)"
                    )
                if str(stat).startswith("D"):
                    pct = 100.0 - float(str(stat)[1:])
                    anchor_val = float(np.percentile(d_vals, pct))
                    lo_p = float(np.percentile(np.maximum(0.0, d_vals - u_vals), pct))
                    hi_p = float(np.percentile(d_vals + u_vals, pct))
                    sig_val = 0.5 * abs(hi_p - lo_p)
                    rel_pct = (100.0 * sig_val / anchor_val) if anchor_val > 0.0 else 0.0
                    return f"MC uncertainty: ±{format_dose_stat(sig_val, 3)} Gy ({rel_pct:.1f}% 1σ)"

    summary = infield_uncertainty_summary(dose_raw * scale, unc_raw * scale)
    if summary is None:
        return None
    mean_sig, mean_pct = summary
    return f"In-field MC: ±{format_dose_stat(mean_sig, 3)} Gy ({mean_pct:.1f}% 1σ)"


def refresh_ct_uncertainty_ui(ct) -> None:
    """Update the CT sidebar Monte Carlo uncertainty summary label."""
    lbl = getattr(ct, "_dose_unc_lbl", None)
    if lbl is None:
        return
    dose_raw = getattr(ct, "_dose_raw", None)
    unc_raw = getattr(ct, "_dose_unc_raw", None)
    if dose_raw is None or unc_raw is None or unc_raw.shape != dose_raw.shape:
        lbl.setText("")
        lbl.setVisible(False)
        return

    scale = effective_gy_scale(ct)
    summary = infield_uncertainty_summary(dose_raw * scale, unc_raw * scale)
    if summary is None:
        lbl.setText("MC 1σ companion grid loaded")
        lbl.setVisible(True)
        return
    mean_sig, mean_pct = summary
    lbl.setText(f"In-field MC (±1σ): ±{format_dose_stat(mean_sig, 3)} Gy ({mean_pct:.1f}%)")
    lbl.setVisible(True)


# ── 3D Line Profile Sampling (CT HU + Dose + Companion 1-Sigma) ─────────────


def _interp_volume_3d(
    volume_zyx: np.ndarray,
    origin_lps: Sequence[float],
    spacing_xyz: Sequence[float],
    points_lps: np.ndarray,
    *,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Trilinearly sample a ``(nz, ny, nx)`` LPS volume at ``(N, 3)`` ``(x, y, z)`` points."""
    nz, ny, nx = volume_zyx.shape
    ox, oy, oz = (float(v) for v in origin_lps)
    sx, sy, sz = (float(v) for v in spacing_xyz)

    vol = volume_zyx.astype(np.float64, copy=False)
    z_ax = oz + np.arange(nz, dtype=np.float64) * sz
    y_ax = oy + np.arange(ny, dtype=np.float64) * sy
    x_ax = ox + np.arange(nx, dtype=np.float64) * sx

    # Pad any single-slice axis by half a voxel on each side so linear interpolation works.
    if nz == 1:
        half = 0.5 * max(abs(sz), 1e-3)
        z_ax = np.array([oz - half, oz + half], dtype=np.float64)
        vol = np.repeat(vol, 2, axis=0)
    if ny == 1:
        half = 0.5 * max(abs(sy), 1e-3)
        y_ax = np.array([oy - half, oy + half], dtype=np.float64)
        vol = np.repeat(vol, 2, axis=1)
    if nx == 1:
        half = 0.5 * max(abs(sx), 1e-3)
        x_ax = np.array([ox - half, ox + half], dtype=np.float64)
        vol = np.repeat(vol, 2, axis=2)

    interp = RegularGridInterpolator(
        (z_ax, y_ax, x_ax),
        vol,
        method="linear",
        bounds_error=False,
        fill_value=fill_value,
    )
    pts_zyx = np.column_stack([points_lps[:, 2], points_lps[:, 1], points_lps[:, 0]])
    return np.asarray(interp(pts_zyx), dtype=np.float64)


def sample_ct_line_profile(
    ct,
    view_name: str,
    p0: Sequence[float],
    p1: Sequence[float],
    n_samples: int | None = None,
) -> dict[str, Any]:
    """Sample CT HU, scaled Dose (or Dose Rate), and scaled ``dose_sigma`` along a 3D line."""
    p0_arr = np.asarray(p0, dtype=np.float64).reshape(3)
    p1_arr = np.asarray(p1, dtype=np.float64).reshape(3)
    length_mm = float(np.linalg.norm(p1_arr - p0_arr))

    if n_samples is None:
        spacings: list[float] = []
        if getattr(ct, "image", None) is not None:
            spacings.extend(float(s) for s in ct.image.GetSpacing() if s > 0)
        if getattr(ct, "_dose_spacing", None) is not None:
            spacings.extend(float(s) for s in ct._dose_spacing if s > 0)
        step_mm = 0.5 * min(spacings) if spacings else 0.25
        n_samples = (
            max(32, min(400, int(round(length_mm / max(step_mm, 0.05))) + 1))
            if length_mm > 0.0
            else 2
        )
    n_pts = max(2, int(n_samples))

    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    distance = t * length_mm
    points_arr = p0_arr[None, :] + t[:, None] * (p1_arr - p0_arr)[None, :]

    hu_vals: np.ndarray | None = None
    if getattr(ct, "image", None) is not None:
        dims = ct.image.GetDimensions()
        scalars = ct.image.GetPointData().GetScalars()
        if scalars is not None and dims[0] > 0 and dims[1] > 0 and dims[2] > 0:
            hu_vol = vtk_to_numpy(scalars).reshape(dims[2], dims[1], dims[0])
            hu_vals = _interp_volume_3d(
                hu_vol,
                ct.image.GetOrigin(),
                ct.image.GetSpacing(),
                points_arr,
                fill_value=np.nan,
            )
            if np.all(np.isnan(hu_vals)):
                hu_vals = None
            elif np.any(np.isnan(hu_vals)):
                valid = np.isfinite(hu_vals)
                hu_vals = np.interp(distance, distance[valid], hu_vals[valid])

    dose_vals: np.ndarray | None = None
    dose_gy_vals: np.ndarray | None = None
    sigma_gy_vals: np.ndarray | None = None
    dose_label = "Dose (Gy)"

    t_total = float(getattr(ct, "_dose_rate_Ttotal", 0.0) or 0.0)
    if t_total <= 0.0:
        dvh_panel = getattr(getattr(ct, "app", None), "dvh_panel", None)
        if dvh_panel is not None and hasattr(dvh_panel, "_prf_spin"):
            prf = float(dvh_panel._prf_spin.value())
            pulse_s = float(dvh_panel._pulse_us_spin.value()) / 1_000_000.0
            n_p = int(dvh_panel._n_pulses_spin.value())
            t_total = max((n_p - 1) / prf + pulse_s, 1e-12) if n_p > 0 else pulse_s

    mode = ct._dose_display_mode() if hasattr(ct, "_dose_display_mode") else "wash"
    is_rate_mode = mode in ("dose_rate_wash", "dose_rate_iso") and t_total > 0.0

    dose_raw = getattr(ct, "_dose_raw", None)
    if dose_raw is not None:
        gy_scale = effective_gy_scale(ct)
        raw_line = _interp_volume_3d(
            dose_raw,
            ct._dose_origin_lps,
            ct._dose_spacing,
            points_arr,
            fill_value=0.0,
        )
        dose_gy_vals = np.maximum(0.0, raw_line * gy_scale)
        if is_rate_mode:
            dose_vals = dose_gy_vals / t_total
            dose_label = "Dose Rate (Gy/s)"
        else:
            dose_vals = dose_gy_vals

        unc_raw = getattr(ct, "_dose_unc_raw", None)
        if unc_raw is not None and unc_raw.shape == dose_raw.shape:
            unc_line = _interp_volume_3d(
                unc_raw,
                ct._dose_origin_lps,
                ct._dose_spacing,
                points_arr,
                fill_value=0.0,
            )
            sigma_gy_vals = np.maximum(0.0, unc_line * gy_scale)

    return {
        "view": str(view_name),
        "p0": tuple(float(v) for v in p0_arr),
        "p1": tuple(float(v) for v in p1_arr),
        "length_mm": length_mm,
        "distance": distance,
        "points": [tuple(float(v) for v in pt) for pt in points_arr],
        "dose": dose_vals,
        "dose_gy": dose_gy_vals,
        "dose_sigma": sigma_gy_vals,
        "dose_sigma_gy": sigma_gy_vals,
        "delivery_time_s": t_total if t_total > 0.0 else None,
        "dose_label": dose_label,
        "hu": hu_vals,
    }


# ── AAPM TG-268 RECORDS Summary Formatting for Publication PDFs ─────────────


def format_records_summary_rows(records: dict[str, Any] | None) -> list[tuple[str, str]]:
    """Format an AAPM TG-268 RECORDS dictionary into clean ``(Parameter, Value)`` rows."""
    if not isinstance(records, dict) or not records:
        return []

    rows: list[tuple[str, str]] = []

    code = records.get("code") if isinstance(records.get("code"), dict) else {}
    code_bits: list[str] = []
    if code.get("name"):
        code_bits.append(str(code["name"]))
    if code.get("topas_version"):
        code_bits.append(f"v{code['topas_version']}")
    if code.get("geant4_version"):
        code_bits.append(f"(Geant4 {code['geant4_version']})")
    if code_bits:
        rows.append(("Simulation Code", " ".join(code_bits)))
    elif records.get("code_version"):
        rows.append(("Simulation Code", str(records["code_version"])))

    if records.get("timestamp"):
        rows.append(("Simulation Timestamp", str(records["timestamp"])))

    physics = records.get("physics") if isinstance(records.get("physics"), dict) else {}
    mods = physics.get("modules")
    if isinstance(mods, (list, tuple)) and mods:
        rows.append(("Physics Modules", ", ".join(str(m) for m in mods)))
    elif isinstance(mods, str) and mods:
        rows.append(("Physics Modules", mods))
    elif records.get("physics_list"):
        rows.append(("Physics Modules", str(records["physics_list"])))

    if physics.get("range_cut_mm") is not None:
        rows.append(("Production Range Cut", f"{float(physics['range_cut_mm']):g} mm"))
    if physics.get("hu_to_material"):
        rows.append(("HU Material Conversion", str(physics["hu_to_material"])))

    src = records.get("source") if isinstance(records.get("source"), dict) else {}
    src_bits: list[str] = []
    if src.get("mode"):
        src_bits.append(str(src["mode"]))
    if src.get("phsp_file"):
        src_bits.append(os.path.basename(str(src["phsp_file"])))
    if src_bits:
        rows.append(("Beam Source", " · ".join(src_bits)))

    hist = src.get("histories_simulated", records.get("histories_simulated", records.get("histories")))
    if hist is not None:
        hist_str = f"{int(hist):,}"
        if src.get("multiple_use") not in (None, 0, 1):
            hist_str += f" (recycling ×{src['multiple_use']})"
        if src.get("seed") is not None:
            hist_str += f" · seed {src['seed']}"
        rows.append(("Histories Simulated", hist_str))

    beam = records.get("beamline") if isinstance(records.get("beamline"), dict) else {}
    ap_bits: list[str] = []
    if beam.get("aperture_file"):
        ap_bits.append(os.path.basename(str(beam["aperture_file"])))
    if isinstance(beam.get("aperture_open_mm"), (list, tuple)) and len(beam["aperture_open_mm"]) == 2:
        w_mm, h_mm = beam["aperture_open_mm"]
        ap_bits.append(f"{float(w_mm):.2f} × {float(h_mm):.2f} mm")
    if beam.get("aperture_area_cm2") is not None:
        ap_bits.append(f"{float(beam['aperture_area_cm2']):.3f} cm²")
    if ap_bits:
        rows.append(("Collimator Aperture", " · ".join(ap_bits)))

    geom_bits: list[str] = []
    if beam.get("ssd_cm") is not None:
        geom_bits.append(f"SSD {float(beam['ssd_cm']):g} cm")
    if beam.get("airgap_cm") is not None:
        geom_bits.append(f"Air gap {float(beam['airgap_cm']):g} cm")
    if isinstance(beam.get("patient_trans_cm"), (list, tuple)) and len(beam["patient_trans_cm"]) >= 2:
        tx, ty = beam["patient_trans_cm"][:2]
        geom_bits.append(f"Shift ({float(tx):.3f}, {float(ty):.3f}) cm")
    if geom_bits:
        rows.append(("Beamline Geometry", " · ".join(geom_bits)))

    scoring = records.get("scoring") if isinstance(records.get("scoring"), dict) else {}
    grid_bits: list[str] = []
    if scoring.get("quantity"):
        grid_bits.append(str(scoring["quantity"]))
    if isinstance(scoring.get("grid_dims"), (list, tuple)) and len(scoring["grid_dims"]) == 3:
        nx, ny, nz = scoring["grid_dims"]
        grid_bits.append(f"{int(nx)} × {int(ny)} × {int(nz)} voxels")
    if isinstance(scoring.get("voxel_mm"), (list, tuple)) and len(scoring["voxel_mm"]) == 3:
        sx, sy, sz = scoring["voxel_mm"]
        grid_bits.append(f"{float(sx):.3g} × {float(sy):.3g} × {float(sz):.3g} mm")
    if grid_bits:
        rows.append(("Dose Scoring Grid", " · ".join(grid_bits)))

    unc_bits: list[str] = []
    if scoring.get("mean_infield_unc_pct") is not None:
        unc_bits.append(f"Mean in-field ±{float(scoring['mean_infield_unc_pct']):.2f}%")
    if scoring.get("ptv_mean_unc_pct") is not None:
        unc_bits.append(f"PTV ±{float(scoring['ptv_mean_unc_pct']):.2f}%")
    if unc_bits:
        rows.append(("Statistical Uncertainty (1σ)", " · ".join(unc_bits)))

    runtime = records.get("runtime") if isinstance(records.get("runtime"), dict) else {}
    rt_bits: list[str] = []
    if runtime.get("wall_s") is not None:
        rt_bits.append(f"{float(runtime['wall_s']):.1f} s wall")
    if runtime.get("threads") is not None:
        rt_bits.append(f"{int(runtime['threads'])} threads")
    if runtime.get("rate_hps") is not None:
        rt_bits.append(f"{float(runtime['rate_hps']):,.0f} hist/s")
    if rt_bits:
        rows.append(("Execution Runtime", " · ".join(rt_bits)))

    uhdr = records.get("uhdr") if isinstance(records.get("uhdr"), dict) else {}
    uhdr_bits: list[str] = []
    if uhdr.get("prf_hz") is not None:
        uhdr_bits.append(f"PRF {float(uhdr['prf_hz']):g} Hz")
    if uhdr.get("pulse_width_us") is not None:
        uhdr_bits.append(f"τ {float(uhdr['pulse_width_us']):g} µs")
    if uhdr.get("n_pulses") is not None:
        uhdr_bits.append(f"{int(uhdr['n_pulses'])} pulses")
    if uhdr_bits:
        rows.append(("UHDR Pulse Parameters", " · ".join(uhdr_bits)))

    # Fallback for custom/minimal flat test dictionaries
    if not rows:
        for key, val in records.items():
            if key in ("schema_version", "dose_file", "uncertainty_file"):
                continue
            if isinstance(val, (str, int, float, bool)):
                label = str(key).replace("_", " ").strip().title()
                rows.append((label, str(val)))

    # Sanitize forbidden arrow / ASCII-ellipsis substrings if present in external JSON strings
    cleaned: list[tuple[str, str]] = []
    for k, v in rows:
        ck = k.replace("->", " to ").replace("→", " to ").replace("...", "…")
        cv = v.replace("->", " to ").replace("→", " to ").replace("...", "…")
        cleaned.append((ck, cv))
    return cleaned
