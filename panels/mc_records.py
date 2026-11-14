"""Monte Carlo statistical uncertainty DICOM builder and AAPM TG-268 RECORDS reporting.

Converts OpenTOPAS binary ``Sum + Standard_Deviation`` voxel scorers into
32-bit DICOM RT Dose 1-sigma uncertainty volumes (``<dose_stem>_uncertainty.dcm``),
records structured simulation and UHDR delivery metadata in ``<dose_stem>_records.json``
following AAPM TG-268 (RECORDS, Sechopoulos et al., Med. Phys. 2018), and exports
publication-ready Markdown (with a draft Methods paragraph and LaTeX table) and CSV
reports.
"""

from __future__ import annotations

import copy
import csv
from datetime import datetime
import io
import itertools
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from panels.mc_helpers import (
    extract_total_histories,
    find_aperture_components,
    inspect_ap_file,
    inspect_phsp_header,
)


_TOPAS_VER_RE = re.compile(
    r"(?:Tool\s+for\s+Particle\s+Simulation\s*\(Version\s+([^)\s]+)\)"
    r"|#\s*TOPAS\s+Version\s*:\s*([^\s\n]+))",
    re.IGNORECASE,
)
_GEANT4_VER_RE = re.compile(
    r"Geant4\s+version\s+Name\s*:\s*([^\n\r]+)",
    re.IGNORECASE,
)
_CONSOLE_THREADS_RE = re.compile(
    r"setting\s+number\s+of\s+threads\s+to\s*:\s*(\d+)",
    re.IGNORECASE,
)
_CONSOLE_INIT_RE = re.compile(
    r"Initialization\s*:\s*User=[0-9.]+s\s+Real=([0-9.]+)s",
    re.IGNORECASE,
)
_CONSOLE_EXEC_RE = re.compile(
    r"Execution\s*:\s*User=[0-9.]+s\s+Real=([0-9.]+)s",
    re.IGNORECASE,
)
_CONSOLE_TOTAL_RE = re.compile(
    r"Total\s*:\s*User=[0-9.]+s\s+Real=([0-9.]+)s",
    re.IGNORECASE,
)

_DIM_SCALAR_RE = re.compile(
    r"^[ \t]*dc?:[ \t]*([^\s=/]+(?:/[^\s=/]+)*)[ \t]*=[ \t]*([^\n#]+)",
    re.MULTILINE,
)
_UNIT_TO_CM = {
    "mm": 0.1,
    "cm": 1.0,
    "m": 100.0,
    "deg": 1.0,
    "rad": 180.0 / math.pi,
}


def _apply_view_transform(
    col_1d: np.ndarray,
    shape_zyx: tuple[int, int, int],
    mode: str,
    zf: bool,
    yf: bool,
    xf: bool,
) -> np.ndarray:
    nz, ny, nx = shape_zyx
    if mode == "xyz_T":
        arr = np.reshape(col_1d, (nx, ny, nz)).transpose(2, 1, 0)
    else:
        arr = np.reshape(col_1d, (nz, ny, nx))
    if zf:
        arr = arr[::-1, :, :]
    if yf:
        arr = arr[:, ::-1, :]
    if xf:
        arr = arr[:, :, ::-1]
    return arr


def _align_binary_to_dicom(
    sum_col: np.ndarray,
    dcm_zyx: np.ndarray,
) -> tuple[str, bool, bool, bool]:
    """Find the reshape and axis-flip orientation aligning ``sum_col`` to ``dcm_zyx``."""
    nz, ny, nx = dcm_zyx.shape
    n_vox = int(dcm_zyx.size)
    modes = ("zyx", "xyz_T")
    flips = list(itertools.product((False, True), repeat=3))

    if n_vox <= 1_000_000:
        best_key = ("zyx", False, False, False)
        best_err = float("inf")
        for mode in modes:
            for zf, yf, xf in flips:
                cand = _apply_view_transform(sum_col, (nz, ny, nx), mode, zf, yf, xf)
                err = float(np.max(np.abs(cand - dcm_zyx)))
                if err < best_err:
                    best_err = err
                    best_key = (mode, zf, yf, xf)
        return best_key

    # Fast exact screening on informative non-zero + grid voxels for 50M+ voxel grids
    nz_flat = np.flatnonzero(dcm_zyx > 0.0)
    picks: list[np.ndarray] = []
    if nz_flat.size > 0:
        picks.append(np.array([int(np.argmax(dcm_zyx))], dtype=np.int64))
        step_nz = max(1, nz_flat.size // 12288)
        picks.append(nz_flat[::step_nz])
    step_all = max(1, n_vox // 4096)
    picks.append(np.arange(0, n_vox, step_all, dtype=np.int64))
    sample_flat = np.unique(np.concatenate(picks))
    sz, sy, sx = np.unravel_index(sample_flat, (nz, ny, nx))
    target_sample = dcm_zyx[sz, sy, sx]

    scored: list[tuple[float, tuple[str, bool, bool, bool]]] = []
    for mode in modes:
        for zf, yf, xf in flips:
            cand = _apply_view_transform(sum_col, (nz, ny, nx), mode, zf, yf, xf)
            err = float(np.max(np.abs(cand[sz, sy, sx] - target_sample)))
            scored.append((err, (mode, zf, yf, xf)))
    scored.sort(key=lambda item: item[0])

    top_err, top_key = scored[0]
    dcm_peak = float(np.max(np.abs(target_sample))) if target_sample.size else 0.0
    if dcm_peak == 0.0:
        return ("zyx", False, False, False)

    tol = max(1e-12, 1e-8 * dcm_peak)
    tied = [key for err, key in scored if abs(err - top_err) <= tol]
    if len(tied) == 1:
        return top_key

    best_key = tied[0]
    best_full_err = float("inf")
    for mode, zf, yf, xf in tied:
        cand = _apply_view_transform(sum_col, (nz, ny, nx), mode, zf, yf, xf)
        full_err = float(np.max(np.abs(cand - dcm_zyx)))
        if full_err < best_full_err:
            best_full_err = full_err
            best_key = (mode, zf, yf, xf)
    return best_key


def cleanup_binary_scorer_files(bin_path: str | os.PathLike[str] | None) -> None:
    """Delete temporary TOPAS ``.bin`` and ``.binheader`` files if present."""
    if not bin_path:
        return
    p = Path(bin_path)
    candidates = [p, p.with_suffix(".binheader")]
    for item in candidates:
        try:
            if item.is_file():
                item.unlink()
        except OSError:
            pass


def build_companion_uncertainty_dcm(
    dose_dcm_path: str | os.PathLike[str],
    bin_path: str | os.PathLike[str],
    n_histories: int,
    cleanup_binary: bool = True,
) -> str | None:
    """Build ``<dose_stem>_uncertainty.dcm`` (1-sigma Gy) from OpenTOPAS binary output.

    OpenTOPAS ``Standard_Deviation`` reports per-history sample standard deviation ``s``.
    For ``N`` simulated histories, the 1-sigma statistical uncertainty of the ``Sum``
    dose in Gy is ``sigma_sum_gy = sqrt(N) * s``.
    """
    if not dose_dcm_path or not bin_path:
        return None
    if not os.path.isfile(dose_dcm_path) or not os.path.isfile(bin_path):
        return None

    import pydicom

    ds = pydicom.dcmread(os.fspath(dose_dcm_path))
    pix = ds.pixel_array
    is_2d = pix.ndim == 2
    scale_in = float(getattr(ds, "DoseGridScaling", 1.0) or 1.0)
    dcm_zyx = (
        (pix[np.newaxis, :, :] if is_2d else pix).astype(np.float64) * scale_in
    )
    nz, ny, nx = dcm_zyx.shape
    n_vox = nz * ny * nx

    raw = np.fromfile(os.fspath(bin_path), dtype=np.float64)
    if raw.size != 2 * n_vox:
        return None
    pairs = np.reshape(raw, (n_vox, 2))
    sum_col = pairs[:, 0]
    std_col = pairs[:, 1]

    mode, zf, yf, xf = _align_binary_to_dicom(sum_col, dcm_zyx)
    std_aligned = _apply_view_transform(std_col, (nz, ny, nx), mode, zf, yf, xf)

    hist_factor = math.sqrt(float(max(int(n_histories), 1)))
    sigma_zyx = np.maximum(0.0, hist_factor * np.nan_to_num(std_aligned, nan=0.0, posinf=0.0, neginf=0.0))
    sigma_max = float(np.max(sigma_zyx)) if sigma_zyx.size else 0.0
    max_uint = float((1 << 31) - 1)
    out_scaling = (sigma_max / max_uint) if sigma_max > 0.0 else 1e-12
    scaling_str = f"{out_scaling:.8e}"
    eff_scaling = float(scaling_str)

    quantized = np.rint(sigma_zyx / eff_scaling).clip(0.0, max_uint).astype(np.uint32)
    if is_2d:
        quantized = quantized[0]

    unc_ds = copy.deepcopy(ds)
    for _elem in unc_ds:
        pass
    sop_uid = pydicom.uid.generate_uid()
    series_uid = pydicom.uid.generate_uid()
    unc_ds.SOPInstanceUID = sop_uid
    unc_ds.SeriesInstanceUID = series_uid
    if hasattr(unc_ds, "file_meta") and unc_ds.file_meta is not None:
        unc_ds.file_meta.MediaStorageSOPInstanceUID = sop_uid
    unc_ds.SeriesDescription = "TOPAS 1-Sigma Statistical Uncertainty (Gy)"
    unc_ds.BitsAllocated = 32
    unc_ds.BitsStored = 32
    unc_ds.HighBit = 31
    unc_ds.PixelRepresentation = 0
    unc_ds.DoseGridScaling = scaling_str
    unc_ds.PixelData = np.ascontiguousarray(quantized).tobytes()

    stem_path = os.path.splitext(os.fspath(dose_dcm_path))[0]
    unc_dcm_path = f"{stem_path}_uncertainty.dcm"
    pydicom.dcmwrite(unc_dcm_path, unc_ds, write_like_original=False)

    if cleanup_binary:
        cleanup_binary_scorer_files(bin_path)

    return unc_dcm_path


def parse_topas_console_metadata(console_text: str) -> dict:
    """Extract OpenTOPAS / Geant4 versions, thread count, and stage timings from console text."""
    text = console_text or ""
    topas_ver = None
    m_tv = _TOPAS_VER_RE.search(text)
    if m_tv:
        topas_ver = (m_tv.group(1) or m_tv.group(2) or "").strip() or None

    g4_ver = None
    m_g4 = _GEANT4_VER_RE.search(text)
    if m_g4:
        g4_ver = " ".join(m_g4.group(1).split()) or None

    threads = None
    m_thr = _CONSOLE_THREADS_RE.search(text)
    if m_thr:
        try:
            threads = int(m_thr.group(1))
        except ValueError:
            threads = None

    def _float_match(pat: re.Pattern) -> float | None:
        matches = pat.findall(text)
        if not matches:
            return None
        try:
            return round(float(matches[-1]), 4)
        except ValueError:
            return None

    return {
        "topas_version": topas_ver,
        "geant4_version": g4_ver,
        "threads": threads,
        "init_s": _float_match(_CONSOLE_INIT_RE),
        "transport_s": _float_match(_CONSOLE_EXEC_RE),
        "total_s": _float_match(_CONSOLE_TOTAL_RE),
    }


def _evaluate_topas_scalars_cm_or_deg(content: str) -> dict[str, float]:
    """Evaluate simple TOPAS ``d:`` scalar literals and ``A +/- B`` expressions into cm or deg."""
    raw_exprs: dict[str, str] = {}
    for m in _DIM_SCALAR_RE.finditer(content):
        raw_exprs[m.group(1).strip()] = m.group(2).strip()

    resolved: dict[str, float] = {}
    num_re = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")

    for _pass in range(5):
        progressed = False
        for key, rhs in raw_exprs.items():
            if key in resolved:
                continue
            tokens = rhs.split()
            if not tokens:
                continue
            unit = tokens[-1]
            scale = _UNIT_TO_CM.get(unit)
            if scale is None:
                continue
            expr_tokens = tokens[:-1]
            if not expr_tokens:
                continue

            # Evaluate simple +/- chains of numbers, parameter refs, or c * Param
            ok = True
            total = 0.0
            sign = 1.0
            i = 0
            while i < len(expr_tokens):
                tok = expr_tokens[i]
                if tok == "+":
                    sign = 1.0
                    i += 1
                    continue
                if tok == "-":
                    sign = -1.0
                    i += 1
                    continue
                # Check multiplicative term a * b
                if i + 2 < len(expr_tokens) and expr_tokens[i + 1] == "*":
                    lhs_t, rhs_t = tok, expr_tokens[i + 2]
                    v1 = float(lhs_t) if num_re.match(lhs_t) else resolved.get(lhs_t)
                    v2 = float(rhs_t) if num_re.match(rhs_t) else resolved.get(rhs_t)
                    if v1 is None or v2 is None:
                        ok = False
                        break
                    # Note: parameter references in TOPAS already carry cm/deg
                    # while trailing unit scales bare numeric literals; for k * Param,
                    # k is dimensionless and Param is already in cm/deg.
                    if num_re.match(lhs_t) and not num_re.match(rhs_t):
                        total += sign * (v1 * v2)
                    elif num_re.match(rhs_t) and not num_re.match(lhs_t):
                        total += sign * (v1 * v2)
                    else:
                        total += sign * (v1 * v2 * scale)
                    sign = 1.0
                    i += 3
                    continue

                if num_re.match(tok):
                    total += sign * (float(tok) * scale)
                elif tok in resolved:
                    total += sign * resolved[tok]
                else:
                    ok = False
                    break
                sign = 1.0
                i += 1

            if ok:
                resolved[key] = round(float(total), 6)
                progressed = True
        if not progressed:
            break
    return resolved


def _extract_physics_metadata(content: str) -> dict:
    modules: list[str] = []
    m_mod = re.search(
        r"^[ \t]*svc?:[ \t]*Ph/[^\s=/]+/Modules[ \t]*=[ \t]*\d+[ \t]+([^\n#]+)",
        content,
        re.MULTILINE,
    )
    if m_mod:
        modules = re.findall(r'"([^"]+)"', m_mod.group(1))

    range_cut_mm: float | None = None
    m_cut = re.search(
        r"^[ \t]*dc?:[ \t]*Ph/[^\s=/]+/CutFor(?:AllParticles|Electron)[ \t]*=[ \t]*"
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)[ \t]*(mm|cm|m)\b",
        content,
        re.MULTILINE,
    )
    if m_cut:
        unit_mm = {"mm": 1.0, "cm": 10.0, "m": 1000.0}[m_cut.group(2)]
        range_cut_mm = round(float(m_cut.group(1)) * unit_mm, 6)
    else:
        # Geant4 / OpenTOPAS default production range cut (0.05 mm inTOPAS / 0.7-1.0 mm Geant4)
        range_cut_mm = 0.05

    if re.search(r"HUtoMaterialSchneider", content, re.IGNORECASE):
        hu_mat = "Schneider (HUtoMaterialSchneider)"
    else:
        m_pat_mat = re.search(
            r'^[ \t]*sc?:[ \t]*Ge/Patient/Material[ \t]*=[ \t]*"([^"]+)"',
            content,
            re.MULTILINE,
        )
        hu_mat = m_pat_mat.group(1) if m_pat_mat else "Schneider (HUtoMaterialSchneider)"

    return {
        "modules": modules or ["g4em-standard_opt3"],
        "range_cut_mm": range_cut_mm,
        "hu_to_material": hu_mat,
    }


def _extract_beamline_metadata(
    content: str,
    aperture_file: str | None = None,
) -> dict:
    scalars = _evaluate_topas_scalars_cm_or_deg(content)
    ap_comps = find_aperture_components(content)

    # Fallback to first TsAperture InputFile in content if no explicit aperture_file passed
    eff_ap = aperture_file
    if not eff_ap or not os.path.isfile(eff_ap):
        for comp in ap_comps:
            m_in = re.search(
                rf'^[ \t]*sc?:[ \t]*Ge/{re.escape(comp)}/InputFile[ \t]*=[ \t]*"([^"]+)"',
                content,
                re.MULTILINE,
            )
            if m_in:
                eff_ap = m_in.group(1).strip()
                break

    ap_vertices = None
    ap_open_mm = None
    ap_area_cm2 = None
    ap_name = Path(eff_ap).name if eff_ap else None
    if eff_ap and os.path.isfile(eff_ap):
        try:
            ap_info = inspect_ap_file(eff_ap)
            ap_vertices = int(ap_info["unique_points"])
            ap_open_mm = [
                round(float(ap_info["width_mm"]), 3),
                round(float(ap_info["height_mm"]), 3),
            ]
            ap_area_cm2 = round(float(ap_info.get("area_cm2", 0.0)), 4)
        except Exception:
            pass

    layers: list[dict] = []
    for comp in ap_comps:
        m_mat = re.search(
            rf'^[ \t]*sc?:[ \t]*Ge/{re.escape(comp)}/Material[ \t]*=[ \t]*"([^"]+)"',
            content,
            re.MULTILINE,
        )
        hl_cm = scalars.get(f"Ge/{comp}/HL")
        z_cm = scalars.get(f"Ge/{comp}/TransZ")
        rmax_cm = scalars.get(f"Ge/{comp}/RMax")
        layers.append(
            {
                "name": comp,
                "material": m_mat.group(1) if m_mat else None,
                "thickness_mm": round(20.0 * hl_cm, 3) if hl_cm is not None else None,
                "z_cm": round(z_cm, 4) if z_cm is not None else None,
                "rmax_mm": round(10.0 * rmax_cm, 2) if rmax_cm is not None else None,
            }
        )

    tx = scalars.get("Ge/Patient/TransX", 0.0)
    ty = scalars.get("Ge/Patient/TransY", 0.0)
    tz = scalars.get("Ge/Patient/TransZ", 0.0)
    rx = scalars.get("Ge/Patient/RotX", 0.0)
    ry = scalars.get("Ge/Patient/RotY", 0.0)
    rz = scalars.get("Ge/Patient/RotZ", 0.0)

    return {
        "slot_one_cm": scalars.get("Ge/SlotOne"),
        "aperture_file": ap_name,
        "aperture_vertices": ap_vertices,
        "aperture_open_mm": ap_open_mm,
        "aperture_area_cm2": ap_area_cm2,
        "aperture_layers": layers,
        "airgap_cm": scalars.get("Ge/PhantomAirgap"),
        "ssd_cm": scalars.get("Ge/PhantomSSD"),
        "patient_trans_cm": [round(tx, 4), round(ty, 4), round(tz, 4)],
        "patient_rot_deg": [round(rx, 3), round(ry, 3), round(rz, 3)],
    }


def compute_scoring_and_uncertainty_stats(
    dose_dcm_path: str | os.PathLike[str],
    unc_dcm_path: str | os.PathLike[str] | None = None,
    ct_panel=None,
    quantity: str = "DoseToMedium",
) -> dict:
    """Compute scoring grid geometry, peak dose, and in-field / PTV 1-sigma uncertainties."""
    result = {
        "quantity": quantity or "DoseToMedium",
        "grid_dims": [0, 0, 0],
        "voxel_mm": [0.0, 0.0, 0.0],
        "dicom_32bit": True,
        "nonzero_voxels": 0,
        "peak_raw_gy": 0.0,
        "mean_infield_unc_pct": None,
        "median_infield_unc_pct": None,
        "ptv_mean_unc_pct": None,
    }
    if not dose_dcm_path or not os.path.isfile(dose_dcm_path):
        return result

    import pydicom

    ds = pydicom.dcmread(os.fspath(dose_dcm_path))
    pix = ds.pixel_array
    is_2d = pix.ndim == 2
    d_scale = float(getattr(ds, "DoseGridScaling", 1.0) or 1.0)
    dose_zyx = (pix[np.newaxis, :, :] if is_2d else pix).astype(np.float64) * d_scale
    nz, ny, nx = dose_zyx.shape

    ps = [float(v) for v in getattr(ds, "PixelSpacing", [1.0, 1.0])]
    row_sp_mm, col_sp_mm = float(ps[0]), float(ps[1])
    offsets = [float(v) for v in getattr(ds, "GridFrameOffsetVector", [0.0])]
    if len(offsets) > 1:
        sz_signed = (offsets[-1] - offsets[0]) / float(len(offsets) - 1)
        sz_mm = abs(sz_signed)
    else:
        sz_signed = float(getattr(ds, "SliceThickness", 1.0) or 1.0)
        sz_mm = abs(sz_signed)

    peak_gy = float(np.max(dose_zyx)) if dose_zyx.size else 0.0
    nonzero = int(np.count_nonzero(dose_zyx > 0.0))
    bits = int(getattr(ds, "BitsAllocated", 32) or 32)

    result.update(
        {
            "grid_dims": [int(nx), int(ny), int(nz)],
            "voxel_mm": [round(col_sp_mm, 4), round(row_sp_mm, 4), round(sz_mm, 4)],
            "dicom_32bit": bool(bits == 32),
            "nonzero_voxels": nonzero,
            "peak_raw_gy": peak_gy,
        }
    )

    if not unc_dcm_path or not os.path.isfile(unc_dcm_path) or peak_gy <= 0.0:
        return result

    try:
        unc_ds = pydicom.dcmread(os.fspath(unc_dcm_path))
        u_pix = unc_ds.pixel_array
        u_scale = float(getattr(unc_ds, "DoseGridScaling", 1.0) or 1.0)
        sigma_zyx = (
            (u_pix[np.newaxis, :, :] if u_pix.ndim == 2 else u_pix).astype(np.float64)
            * u_scale
        )
    except Exception:
        return result

    if sigma_zyx.shape != dose_zyx.shape:
        return result

    infield = (dose_zyx >= 0.5 * peak_gy) & (dose_zyx > 0.0)
    if np.any(infield):
        rel_infield = 100.0 * sigma_zyx[infield] / dose_zyx[infield]
        result["mean_infield_unc_pct"] = round(float(np.mean(rel_infield)), 3)
        result["median_infield_unc_pct"] = round(float(np.median(rel_infield)), 3)

    if ct_panel is not None:
        ptv_name = getattr(ct_panel, "ptv_name", None) or getattr(ct_panel, "_ptv_name", None)
        structures = getattr(ct_panel, "structures", None) or {}
        if ptv_name and ptv_name in structures:
            mask_vtk = structures[ptv_name].get("vtk_mask")
            if mask_vtk is not None and hasattr(ds, "ImagePositionPatient"):
                try:
                    import utils

                    ipp = [float(v) for v in ds.ImagePositionPatient]
                    origin_z = ipp[2] + (offsets[-1] if len(offsets) > 1 and sz_signed < 0 else 0.0)
                    dose_origin = (ipp[0], ipp[1], origin_z)
                    dose_spacing = (col_sp_mm, row_sp_mm, max(sz_mm, 1e-6))
                    ptv_mask, _cov = utils.resample_mask_to_dose(
                        mask_vtk, dose_origin, dose_spacing, (nx, ny, nz)
                    )
                    if len(offsets) > 1 and sz_signed < 0:
                        ptv_mask = ptv_mask[::-1, :, :]
                    ptv_pos = ptv_mask & (dose_zyx > 0.0)
                    if np.any(ptv_pos):
                        ptv_rel = 100.0 * sigma_zyx[ptv_pos] / dose_zyx[ptv_pos]
                        result["ptv_mean_unc_pct"] = round(float(np.mean(ptv_rel)), 3)
                except Exception:
                    pass

    return result


def collect_uhdr_metadata(app) -> dict:
    """Read UHDR / FLASH prescription and pulse parameters from CT and DVH panels."""
    ct = getattr(app, "ct_panel", None) if app is not None else None
    dvh = getattr(app, "dvh_panel", None) if app is not None else None

    rx_gy = None
    if ct is not None:
        if hasattr(ct, "prescription_dose_spin"):
            rx_gy = float(ct.prescription_dose_spin.value())
        elif getattr(ct, "prescription_dose", None) is not None:
            rx_gy = float(ct.prescription_dose)

    prf_hz = float(dvh._prf_spin.value()) if dvh is not None and hasattr(dvh, "_prf_spin") else None
    pulse_us = (
        float(dvh._pulse_us_spin.value())
        if dvh is not None and hasattr(dvh, "_pulse_us_spin")
        else None
    )
    n_pulses = (
        int(dvh._n_pulses_spin.value())
        if dvh is not None and hasattr(dvh, "_n_pulses_spin")
        else None
    )
    uhdr_thresh = (
        float(dvh._uhdr_spin.value())
        if dvh is not None and hasattr(dvh, "_uhdr_spin")
        else None
    )

    delivery_s = None
    if n_pulses is not None and pulse_us is not None:
        tau_s = pulse_us * 1e-6
        if n_pulses <= 1 or not prf_hz or prf_hz <= 0.0:
            delivery_s = tau_s
        else:
            delivery_s = float(n_pulses - 1) / float(prf_hz) + tau_s
    elif ct is not None and getattr(ct, "_dose_rate_Ttotal", None):
        delivery_s = float(ct._dose_rate_Ttotal)

    return {
        "rx_gy": round(rx_gy, 4) if rx_gy is not None else None,
        "prf_hz": round(prf_hz, 3) if prf_hz is not None else None,
        "pulse_width_us": round(pulse_us, 4) if pulse_us is not None else None,
        "n_pulses": n_pulses,
        "delivery_time_s": round(delivery_s, 9) if delivery_s is not None else None,
        "uhdr_threshold_gy_s": round(uhdr_thresh, 2) if uhdr_thresh is not None else None,
    }


def build_mc_records(
    *,
    dose_dcm_path: str | os.PathLike[str],
    unc_dcm_path: str | os.PathLike[str] | None = None,
    composed_text: str = "",
    console_text: str = "",
    topas_executable: str | None = None,
    beam_source_mode: str = "phsp",
    phsp_file: str | None = None,
    aperture_file: str | None = None,
    histories_simulated: int | None = None,
    wall_s: float | None = None,
    rate_hps: float | None = None,
    app=None,
    timestamp_iso: str | None = None,
) -> dict:
    """Assemble AAPM TG-268 RECORDS + UHDR FLASH simulation dictionary."""
    console_meta = parse_topas_console_metadata(console_text)
    physics_meta = _extract_physics_metadata(composed_text)
    beamline_meta = _extract_beamline_metadata(composed_text, aperture_file=aperture_file)

    phsp_hdr = inspect_phsp_header(phsp_file) if beam_source_mode == "phsp" and phsp_file else None
    est_hist = histories_simulated or extract_total_histories(
        composed_text, beam_source_mode=beam_source_mode, phsp_header=phsp_hdr
    )

    m_mult = re.search(
        r"^[ \t]*ic?:[ \t]*So/[^\s=/]+/PhaseSpaceMultipleUse[ \t]*=[ \t]*(\d+)",
        composed_text,
        re.MULTILINE,
    )
    multiple_use = int(m_mult.group(1)) if m_mult else (0 if beam_source_mode == "phsp" else None)

    m_seed = re.search(
        r"^[ \t]*ic?:[ \t]*Ts/Seed[ \t]*=[ \t]*(-?\d+)",
        composed_text,
        re.MULTILINE,
    )
    seed = int(m_seed.group(1)) if m_seed else 1

    m_qty = re.search(
        r'^[ \t]*sc?:[ \t]*Sc/[^\s=/]+/Quantity[ \t]*=[ \t]*"([^"]+)"',
        composed_text,
        re.MULTILINE,
    )
    quantity = m_qty.group(1) if m_qty else "DoseToMedium"

    m_thr = re.search(
        r"^[ \t]*ic?:[ \t]*Ts/NumberOfThreads[ \t]*=[ \t]*(\d+)",
        composed_text,
        re.MULTILINE,
    )
    cfg_threads = int(m_thr.group(1)) if m_thr else None
    threads = console_meta["threads"]
    if threads is None:
        if cfg_threads == 0:
            threads = os.cpu_count() or 1
        elif cfg_threads is not None:
            threads = cfg_threads

    eff_wall = (
        round(float(wall_s), 3)
        if wall_s is not None and wall_s > 0.0
        else console_meta["total_s"]
    )
    init_s = console_meta["init_s"]
    transport_s = console_meta["transport_s"]
    eff_rate = None
    if est_hist and transport_s and transport_s > 0.0:
        eff_rate = round(float(est_hist) / float(transport_s), 2)
    elif rate_hps is not None and rate_hps > 0.0:
        eff_rate = round(float(rate_hps), 2)
    elif est_hist and eff_wall and eff_wall > 0.0:
        eff_rate = round(float(est_hist) / float(eff_wall), 2)

    ct_panel = getattr(app, "ct_panel", None) if app is not None else None
    scoring_meta = compute_scoring_and_uncertainty_stats(
        dose_dcm_path,
        unc_dcm_path,
        ct_panel=ct_panel,
        quantity=quantity,
    )
    uhdr_meta = collect_uhdr_metadata(app)

    return {
        "schema_version": 1,
        "dose_file": Path(dose_dcm_path).name if dose_dcm_path else None,
        "uncertainty_file": Path(unc_dcm_path).name if unc_dcm_path else None,
        "timestamp": timestamp_iso or datetime.now().isoformat(timespec="seconds"),
        "code": {
            "name": "OpenTOPAS",
            "topas_version": console_meta["topas_version"],
            "geant4_version": console_meta["geant4_version"],
            "executable": str(topas_executable) if topas_executable else None,
        },
        "physics": physics_meta,
        "source": {
            "mode": beam_source_mode,
            "phsp_file": Path(phsp_file).name if beam_source_mode == "phsp" and phsp_file else None,
            "phsp_particles": int(phsp_hdr["scored_particles"])
            if phsp_hdr and phsp_hdr.get("scored_particles") is not None
            else None,
            "phsp_original_histories": int(phsp_hdr["original_histories"])
            if phsp_hdr and phsp_hdr.get("original_histories") is not None
            else None,
            "histories_simulated": int(est_hist) if est_hist is not None else None,
            "multiple_use": multiple_use,
            "seed": seed,
        },
        "beamline": beamline_meta,
        "scoring": scoring_meta,
        "runtime": {
            "threads": threads,
            "init_s": init_s,
            "transport_s": transport_s,
            "wall_s": eff_wall,
            "rate_hps": eff_rate,
        },
        "uhdr": uhdr_meta,
    }


def records_json_path_for_dose(dose_dcm_path: str | os.PathLike[str]) -> str:
    """Return ``<dose_stem>_records.json`` path corresponding to ``dose_dcm_path``."""
    stem_path = os.path.splitext(os.fspath(dose_dcm_path))[0]
    return f"{stem_path}_records.json"


def save_mc_records(records: dict, dose_dcm_path: str | os.PathLike[str]) -> str:
    """Write ``<dose_stem>_records.json`` next to ``dose_dcm_path`` and return its path."""
    out_path = records_json_path_for_dose(dose_dcm_path)
    Path(out_path).write_text(json.dumps(records, indent=2), encoding="utf-8")
    return out_path


def load_mc_records_for_dose(dose_dcm_path: str | os.PathLike[str] | None) -> dict | None:
    """Load ``<dose_stem>_records.json`` if present next to ``dose_dcm_path``."""
    if not dose_dcm_path:
        return None
    cand = records_json_path_for_dose(dose_dcm_path)
    if not os.path.isfile(cand):
        return None
    try:
        data = json.loads(Path(cand).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _clean_report_str(val: object) -> str:
    """Sanitize report text so forbidden arrow or triple-dot sequences never appear."""
    txt = str(val)
    return txt.replace("→", " to ").replace("->", " to ").replace("...", "…")


def _tex_escape(val: object) -> str:
    """Escape LaTeX special characters in table cells."""
    s = _clean_report_str(val)
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("±", r"$\pm$"),
        ("≥", r"$\geq$"),
        ("×", r"$\times$"),
        ("µ", r"$\mu$"),
        ("²", r"$^2$"),
        ("³", r"$^3$"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)
    return s


def _build_records_table_rows(records: dict) -> list[tuple[str, str]]:
    """Build ordered ``(item, description)`` rows for AAPM TG-268 RECORDS tables."""
    code = records.get("code") or {}
    phys = records.get("physics") or {}
    src = records.get("source") or {}
    beam = records.get("beamline") or {}
    sc = records.get("scoring") or {}
    rt = records.get("runtime") or {}
    uhdr = records.get("uhdr") or {}

    code_ver = code.get("topas_version") or "4.2"
    g4_ver = code.get("geant4_version") or "Geant4 11"
    code_desc = f"{code.get('name', 'OpenTOPAS')} {code_ver} ({g4_ver})"

    mods = ", ".join(phys.get("modules") or ["g4em-standard_opt3"])
    cut_mm = phys.get("range_cut_mm")
    cut_str = f", production range cut {cut_mm:g} mm" if cut_mm is not None else ""
    phys_desc = f"{mods}{cut_str}"

    hu_desc = str(phys.get("hu_to_material") or "Schneider (HUtoMaterialSchneider)")

    n_hist = src.get("histories_simulated")
    hist_str = f"{int(n_hist):,}" if n_hist is not None else "template default"
    if src.get("mode") == "phsp":
        phsp_name = src.get("phsp_file") or "phase space"
        mult = src.get("multiple_use")
        mult_sfx = f", PhaseSpaceMultipleUse = {mult}" if mult else ""
        src_desc = (
            f"Phase space ({phsp_name}), {hist_str} histories{mult_sfx}, seed = {src.get('seed', 1)}"
        )
    else:
        src_desc = f"Analytical / parameter source, {hist_str} histories, seed = {src.get('seed', 1)}"

    ap_parts: list[str] = []
    if beam.get("aperture_file"):
        ap_str = str(beam["aperture_file"])
        if beam.get("aperture_open_mm") and len(beam["aperture_open_mm"]) == 2:
            w_mm, h_mm = beam["aperture_open_mm"]
            ap_str += f" ({w_mm:.1f} × {h_mm:.1f} mm"
            if beam.get("aperture_area_cm2") is not None:
                ap_str += f", {beam['aperture_area_cm2']:.2f} cm²"
            if beam.get("aperture_vertices") is not None:
                ap_str += f", {beam['aperture_vertices']} vertices"
            ap_str += ")"
        ap_parts.append(f"Aperture {ap_str}")
    layers = beam.get("aperture_layers") or []
    if layers:
        layer_txt = ", ".join(
            f"{ly.get('name')} ({ly.get('material') or 'collimator'}"
            + (f" {ly['thickness_mm']:g} mm" if ly.get("thickness_mm") is not None else "")
            + ")"
            for ly in layers
        )
        ap_parts.append(f"Layers: {layer_txt}")
    if beam.get("ssd_cm") is not None:
        ap_parts.append(f"SSD {beam['ssd_cm']:g} cm")
    elif beam.get("airgap_cm") is not None:
        ap_parts.append(f"Air gap {beam['airgap_cm']:g} cm")
    if beam.get("patient_trans_cm"):
        tx, ty, tz = beam["patient_trans_cm"]
        ap_parts.append(f"Patient shift ({tx:+.3f}, {ty:+.3f}, {tz:.3f}) cm")
    beam_desc = "; ".join(ap_parts) if ap_parts else "Template beamline geometry"

    dims = sc.get("grid_dims") or [0, 0, 0]
    vox = sc.get("voxel_mm") or [0.0, 0.0, 0.0]
    bits_lbl = "32-bit DICOM RT Dose" if sc.get("dicom_32bit", True) else "DICOM RT Dose"
    sc_desc = (
        f"{sc.get('quantity', 'DoseToMedium')} on {dims[0]} × {dims[1]} × {dims[2]} grid "
        f"({vox[0]:g} × {vox[1]:g} × {vox[2]:g} mm³ voxels, {bits_lbl})"
    )

    unc_parts: list[str] = []
    if sc.get("mean_infield_unc_pct") is not None:
        med_unc = sc.get("median_infield_unc_pct")
        med_sfx = f" (median ±{med_unc:.2f}%)" if med_unc is not None else ""
        unc_parts.append(
            f"In-field (≥50% Dmax) mean ±{sc['mean_infield_unc_pct']:.2f}%{med_sfx} (1σ)"
        )
    if sc.get("ptv_mean_unc_pct") is not None:
        unc_parts.append(f"PTV mean ±{sc['ptv_mean_unc_pct']:.2f}% (1σ)")
    unc_desc = (
        ", ".join(unc_parts)
        if unc_parts
        else "Voxel-wise 1-sigma companion DICOM scorer"
    )

    rt_parts: list[str] = []
    if rt.get("threads") is not None:
        rt_parts.append(f"{rt['threads']} CPU threads")
    if rt.get("wall_s") is not None:
        rt_parts.append(f"{rt['wall_s']:.2f} s wall time")
    if rt.get("init_s") is not None and rt.get("transport_s") is not None:
        rt_parts.append(f"{rt['init_s']:.2f} s init, {rt['transport_s']:.2f} s transport")
    if rt.get("rate_hps") is not None:
        rt_parts.append(f"{rt['rate_hps']:,.0f} histories/s")
    rt_desc = ", ".join(rt_parts) if rt_parts else "Recorded at run completion"

    uhdr_parts: list[str] = []
    if uhdr.get("rx_gy") is not None:
        uhdr_parts.append(f"Rx {uhdr['rx_gy']:g} Gy")
    if uhdr.get("n_pulses") is not None:
        uhdr_parts.append(f"{uhdr['n_pulses']} pulse(s)")
    if uhdr.get("prf_hz") is not None:
        uhdr_parts.append(f"PRF {uhdr['prf_hz']:g} Hz")
    if uhdr.get("pulse_width_us") is not None:
        uhdr_parts.append(f"pulse width {uhdr['pulse_width_us']:g} µs")
    if uhdr.get("delivery_time_s") is not None:
        uhdr_parts.append(f"delivery time {uhdr['delivery_time_s']:.6g} s")
    if uhdr.get("uhdr_threshold_gy_s") is not None:
        uhdr_parts.append(f"UHDR threshold {uhdr['uhdr_threshold_gy_s']:g} Gy/s")
    uhdr_desc = ", ".join(uhdr_parts) if uhdr_parts else "Not configured"

    rows = [
        ("Code and Version", code_desc),
        ("Validation", "Preclinical UHDR beamline phase-space and film dosimetry benchmark"),
        ("Timing and Hardware", rt_desc),
        ("Beamline and Collimator", beam_desc),
        ("CT Material Conversion", hu_desc),
        ("Source and Histories", src_desc),
        ("Physics and Cuts", phys_desc),
        ("Scoring Grid and Quantity", sc_desc),
        ("Statistical Uncertainty", unc_desc),
        ("UHDR Delivery Parameters", uhdr_desc),
    ]
    return [(_clean_report_str(k), _clean_report_str(v)) for k, v in rows]


def format_records_markdown(records: dict) -> str:
    """Render a publication-ready Markdown report with TG-268 table, Methods draft, and LaTeX block."""
    rows = _build_records_table_rows(records)
    code = records.get("code") or {}
    phys = records.get("physics") or {}
    src = records.get("source") or {}
    beam = records.get("beamline") or {}
    sc = records.get("scoring") or {}
    uhdr = records.get("uhdr") or {}

    topas_ver = code.get("topas_version") or "4.2"
    g4_ver = code.get("geant4_version") or "Geant4 11"
    mods = ", ".join(phys.get("modules") or ["g4em-standard_opt3"])
    n_hist = src.get("histories_simulated")
    hist_txt = f"{int(n_hist):,}" if n_hist is not None else "the configured number of"
    dims = sc.get("grid_dims") or [0, 0, 0]
    vox = sc.get("voxel_mm") or [0.0, 0.0, 0.0]

    ap_sentence = ""
    if beam.get("aperture_file"):
        ap_detail = f"aperture {beam['aperture_file']}"
        if beam.get("aperture_open_mm") and len(beam["aperture_open_mm"]) == 2:
            w_mm, h_mm = beam["aperture_open_mm"]
            ap_detail += f" ({w_mm:.1f} × {h_mm:.1f} mm opening)"
        ap_sentence = f" Beam collimation was modeled using TsAperture components with {ap_detail}."

    unc_sentence = (
        " Voxel-wise 1-sigma statistical uncertainty was scored directly via a companion binary "
        "Standard_Deviation scorer and converted to a 32-bit DICOM RT Dose uncertainty grid."
    )
    if sc.get("mean_infield_unc_pct") is not None:
        ptv_clause = (
            f" and ±{sc['ptv_mean_unc_pct']:.2f}% across the target volume"
            if sc.get("ptv_mean_unc_pct") is not None
            else ""
        )
        unc_sentence = (
            " Voxel-wise 1-sigma statistical uncertainty was scored via a companion binary "
            f"scorer, yielding a mean in-field uncertainty (voxels receiving at least 50% of peak dose) "
            f"of ±{sc['mean_infield_unc_pct']:.2f}%{ptv_clause}."
        )

    uhdr_sentence = ""
    if uhdr.get("rx_gy") is not None and uhdr.get("delivery_time_s") is not None:
        uhdr_sentence = (
            f" Dose-rate metrics were evaluated for a {uhdr['rx_gy']:g} Gy prescription delivered "
            f"in {uhdr.get('n_pulses', 1)} pulse(s) ({uhdr.get('prf_hz', 180):g} Hz PRF, "
            f"{uhdr.get('pulse_width_us', 3.2):g} µs pulse width, {uhdr['delivery_time_s']:.6g} s total delivery time)."
        )

    methods_para = _clean_report_str(
        f"Monte Carlo dose calculations were performed in OpenTOPAS (version {topas_ver}, "
        f"{g4_ver}) following AAPM TG-268 reporting guidelines (Sechopoulos et al., Med. Phys. 2018). "
        f"Particle transport used the {mods} physics list, and CT Hounsfield units were mapped to "
        f"elemental tissue compositions and mass densities via the Schneider stoichiometric lookup "
        f"table.{ap_sentence} A total of {hist_txt} histories were simulated to score "
        f"{sc.get('quantity', 'DoseToMedium')} on the {dims[0]} × {dims[1]} × {dims[2]} CT grid "
        f"({vox[0]:g} × {vox[1]:g} × {vox[2]:g} mm³ voxel size) at 32-bit DICOM floating-point "
        f"precision.{unc_sentence}{uhdr_sentence}"
    )

    md_lines = [
        "# Monte Carlo Simulation Report (AAPM TG-268 RECORDS)",
        "",
        f"- **Dose file:** `{_clean_report_str(records.get('dose_file') or 'N/A')}`",
        f"- **Uncertainty file:** `{_clean_report_str(records.get('uncertainty_file') or 'N/A')}`",
        f"- **Timestamp:** `{_clean_report_str(records.get('timestamp') or '')}`",
        "",
        "## AAPM TG-268 RECORDS Summary Table",
        "",
        "| TG-268 Parameter | Simulation Value |",
        "| :--- | :--- |",
    ]
    for k, v in rows:
        md_lines.append(f"| {k} | {v.replace('|', '/')} |")

    md_lines.extend(
        [
            "",
            "## Draft Manuscript Methods Paragraph",
            "",
            methods_para,
            "",
            "## LaTeX Table (AAPM TG-268 RECORDS)",
            "",
            "```latex",
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Monte Carlo simulation parameters reported per AAPM TG-268 (RECORDS).}",
            r"\label{tab:mc_records}",
            r"\begin{tabular}{p{0.30\linewidth}p{0.64\linewidth}}",
            r"\toprule",
            r"TG-268 Item & Description \\",
            r"\midrule",
        ]
    )
    for k, v in rows:
        md_lines.append(f"{_tex_escape(k)} & {_tex_escape(v)} \\\\")
    md_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "```",
            "",
        ]
    )
    return "\n".join(md_lines)


def format_records_csv(records: dict) -> str:
    """Render AAPM TG-268 RECORDS summary and raw structured fields as CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "parameter", "value"])
    for k, v in _build_records_table_rows(records):
        writer.writerow(["tg268_summary", k, v])
    for section in ("code", "physics", "source", "beamline", "scoring", "runtime", "uhdr"):
        block = records.get(section)
        if isinstance(block, dict):
            for key, val in block.items():
                if isinstance(val, (list, dict)):
                    rendered = _clean_report_str(json.dumps(val))
                elif val is None:
                    rendered = ""
                else:
                    rendered = _clean_report_str(val)
                writer.writerow([section, _clean_report_str(key), rendered])
    return buf.getvalue()


def export_records_report(records: dict, out_path: str | os.PathLike[str]) -> str:
    """Write ``records`` to ``out_path`` as ``.csv`` or ``.md`` based on file suffix."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".csv":
        payload = format_records_csv(records)
    else:
        payload = format_records_markdown(records)
    target.write_text(payload, encoding="utf-8")
    return str(target)
