"""Calibrated 3D physical-space SDF contour post-processing for preclinical micro-CT.

Provides pure-CPU ``numpy`` and ``scipy.ndimage`` signed-distance-field (SDF)
smoothing with per-structure volume-preserving threshold calibration, anisotropy
guarding on thick-slice axes, organ-specific hole filling and island cleanup,
multi-label conflict resolution (``protect_internal_oars``), and NIfTI / kV
Monte Carlo dose-input synchronization.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gzip
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    distance_transform_edt,
    find_objects,
    gaussian_filter,
    generate_binary_structure,
    label as cc_label,
)

POSTPROCESS_MODES: tuple[str, ...] = ("off", "calibrated", "gaussian", "morphological")
CONFLICT_POLICIES: tuple[str, ...] = ("protect_internal_oars", "sdf_margin")

MOUSESEG_DEFAULT_CLASS_NAMES: dict[int, str] = {
    1: "bladder",
    2: "lung",
    3: "heart",
    4: "liver",
    5: "intestine",
    6: "kidney",
    7: "spleen",
    8: "stomach",
    9: "trachea",
    10: "bone",
    11: "thigh_muscle",
    12: "subcutaneous_tumor",
    13: "body",
}
PROTECTED_INTERNAL_OAR_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

_SOLID_NO_FILL_NAMES = frozenset({"trachea", "airway", "bone", "skeleton", "skull", "spine"})
_BILATERAL_OR_MULTILOBAR_NAMES = frozenset({"lung", "lungs", "kidney", "kidneys", "thigh_muscle", "bone", "skeleton"})
_PROTECTED_OAR_NAMES = frozenset(
    {
        "bladder",
        "lung",
        "lungs",
        "heart",
        "liver",
        "intestine",
        "kidney",
        "kidneys",
        "spleen",
        "stomach",
        "trachea",
        "bone",
        "skeleton",
        "brain",
    }
)
_TUMOR_NAMES = frozenset({"subcutaneous_tumor", "tumor", "gtv", "ptv", "tumor_ptv"})

_CONN6 = generate_binary_structure(3, 1)
_CONN26 = generate_binary_structure(3, 3)


@dataclass
class ContourPostprocessConfig:
    """Configuration for 3D physical-space contour post-processing."""

    mode: str = "calibrated"
    sigma_mm: float = 0.25
    calibrate_volume: bool = True
    fill_holes: bool = True
    min_island_mm3: float = 0.5
    conflict_policy: str = "protect_internal_oars"
    max_workers: int = 4

    def __post_init__(self) -> None:
        self.mode = str(self.mode or "calibrated").strip().lower()
        if self.mode not in POSTPROCESS_MODES:
            raise ValueError(f"Unsupported postprocess mode '{self.mode}'. Expected one of {POSTPROCESS_MODES}.")
        self.sigma_mm = max(0.0, float(self.sigma_mm))
        self.calibrate_volume = bool(self.calibrate_volume)
        self.fill_holes = bool(self.fill_holes)
        self.min_island_mm3 = max(0.0, float(self.min_island_mm3))
        self.conflict_policy = str(self.conflict_policy or "protect_internal_oars").strip().lower()
        if self.conflict_policy not in CONFLICT_POLICIES:
            raise ValueError(
                f"Unsupported conflict_policy '{self.conflict_policy}'. Expected one of {CONFLICT_POLICIES}."
            )
        self.max_workers = min(4, max(1, int(self.max_workers)))


@dataclass(frozen=True)
class _OrganProfile:
    eff_sigma_mm: float
    fill_holes: bool
    max_hole_fill_mm3: float | None
    min_island_mm3: float
    calibrate_volume: bool


def _normalize_spacing(spacing_zyx: Sequence[float]) -> tuple[float, float, float]:
    if len(spacing_zyx) != 3:
        raise ValueError(f"Expected 3D spacing (sz, sy, sx), got {spacing_zyx!r}")
    sp = tuple(float(s) for s in spacing_zyx)
    if any((not math.isfinite(s)) or s <= 0.0 for s in sp):
        raise ValueError(f"All voxel spacings must be positive finite numbers, got {spacing_zyx!r}")
    return sp


def _compute_sigma_vox(eff_sigma_mm: float, spacing_zyx: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert physical sigma (mm) to voxel units with an anisotropy guard on thick-slice axes."""
    if eff_sigma_mm <= 0.0:
        return (0.0, 0.0, 0.0)
    out: list[float] = []
    for sp_axis in spacing_zyx:
        if sp_axis > 2.0 * eff_sigma_mm:
            out.append(min(eff_sigma_mm / sp_axis, 0.45))
        else:
            out.append(eff_sigma_mm / sp_axis)
    return (out[0], out[1], out[2])


def _fill_holes_3d(
    mask_sub: np.ndarray,
    vox_vol_mm3: float,
    max_hole_mm3: float | None = None,
) -> tuple[np.ndarray, int]:
    if not np.any(mask_sub):
        return mask_sub, 0
    filled = binary_fill_holes(mask_sub)
    holes = filled & (~mask_sub)
    n_holes = int(np.count_nonzero(holes))
    if n_holes == 0:
        return mask_sub, 0
    if max_hole_mm3 is None:
        return filled, n_holes
    lbl, n_comp = cc_label(holes, structure=_CONN6)
    if n_comp == 0:
        return mask_sub, 0
    counts = np.bincount(lbl.ravel())[1:]
    keep_ids = np.flatnonzero(counts.astype(np.float64) * vox_vol_mm3 < float(max_hole_mm3)) + 1
    if keep_ids.size == 0:
        return mask_sub, 0
    if keep_ids.size == n_comp:
        return filled, n_holes
    fill_mask = np.isin(lbl, keep_ids)
    return (mask_sub | fill_mask), int(np.count_nonzero(fill_mask))


def _remove_small_islands_3d(
    mask_sub: np.ndarray,
    vox_vol_mm3: float,
    min_island_mm3: float,
) -> tuple[np.ndarray, int]:
    if min_island_mm3 <= 0.0 or not np.any(mask_sub):
        return mask_sub, 0
    lbl, n_comp = cc_label(mask_sub, structure=_CONN26)
    if n_comp <= 1:
        return mask_sub, 0
    counts = np.bincount(lbl.ravel())[1:]
    vols = counts.astype(np.float64) * float(vox_vol_mm3)
    keep = np.flatnonzero(vols >= float(min_island_mm3)) + 1
    if keep.size == 0:
        keep = np.array([int(np.argmax(counts)) + 1], dtype=np.int64)
    if keep.size == n_comp:
        return mask_sub, 0
    return np.isin(lbl, keep), int(n_comp - keep.size)


def _compute_signed_distance_mm(
    mask_sub: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    eff_sigma_mm: float,
    *,
    allow_parallel_chunks: bool = True,
    max_workers: int = 4,
) -> np.ndarray:
    """Compute physical-space signed distance field phi > 0 inside, phi < 0 outside (mm)."""
    nz, ny, nx = mask_sub.shape
    n_vox = nz * ny * nx
    worker_cap = min(4, max(1, int(max_workers)))
    if allow_parallel_chunks and worker_cap >= 2 and n_vox >= 500_000 and nz >= 24:
        pad_z = max(4, int(math.ceil(4.5 * max(eff_sigma_mm, 0.25) / spacing_zyx[0])) + 2)
        n_chunks = min(worker_cap, max(2, nz // 16), os.cpu_count() or 4)
        n_chunks = min(4, max(1, int(n_chunks)))
        if n_chunks >= 2 and 2 * pad_z < nz:
            edges = np.linspace(0, nz, n_chunks + 1, dtype=int)
            out_phi = np.empty(mask_sub.shape, dtype=np.float32)

            def _run_slab(idx: int) -> tuple[int, int, np.ndarray]:
                z0, z1 = int(edges[idx]), int(edges[idx + 1])
                pz0 = max(0, z0 - pad_z)
                pz1 = min(nz, z1 + pad_z)
                s = mask_sub[pz0:pz1]
                if not np.any(s):
                    slab_val = np.full((z1 - z0, ny, nx), -float(pad_z * spacing_zyx[0]), dtype=np.float32)
                    return z0, z1, slab_val
                if np.all(s):
                    slab_val = np.full((z1 - z0, ny, nx), float(pad_z * spacing_zyx[0]), dtype=np.float32)
                    return z0, z1, slab_val
                phi_chunk = distance_transform_edt(s, sampling=spacing_zyx) - distance_transform_edt(
                    ~s, sampling=spacing_zyx
                )
                return z0, z1, phi_chunk[(z0 - pz0) : (z1 - pz0)].astype(np.float32, copy=False)

            with ThreadPoolExecutor(max_workers=min(4, max(1, int(n_chunks)))) as pool:
                for z0, z1, slab in pool.map(_run_slab, range(n_chunks)):
                    out_phi[z0:z1] = slab
            return out_phi

    phi = distance_transform_edt(mask_sub, sampling=spacing_zyx) - distance_transform_edt(
        ~mask_sub, sampling=spacing_zyx
    )
    return phi.astype(np.float32, copy=False)


def _solve_calibrated_tau(
    phi_smooth: np.ndarray,
    target_voxels: int,
    eff_sigma_mm: float,
) -> float:
    """Solve for bounded level-set threshold tau* in [-0.65*eff_sigma, +0.65*eff_sigma]."""
    if target_voxels <= 0 or eff_sigma_mm <= 0.0:
        return 0.0
    tau_lim = 0.65 * float(eff_sigma_mm)
    n_above = int(np.count_nonzero(phi_smooth > tau_lim))
    band = phi_smooth[(phi_smooth >= -tau_lim) & (phi_smooth <= tau_lim)]
    if band.size == 0:
        return 0.0
    k = int(target_voxels) - n_above
    if k <= 0:
        return float(tau_lim)
    if k >= int(band.size):
        return float(-tau_lim)

    idx = int(band.size) - k
    if idx > 0:
        part = np.partition(band, [idx - 1, idx])
        v_lo = float(part[idx - 1])
        v_hi = float(part[idx])
        if v_lo < v_hi:
            tau = 0.5 * (v_lo + v_hi)
        else:
            # Handle discrete ties on symmetric shapes by picking the closer threshold side.
            cnt_ge = n_above + int(np.count_nonzero(band >= v_hi))
            cnt_gt = n_above + int(np.count_nonzero(band > v_hi))
            if abs(cnt_gt - target_voxels) < abs(cnt_ge - target_voxels):
                tau = min(tau_lim, float(np.nextafter(np.float32(v_hi), np.float32(np.inf))))
            else:
                tau = v_hi
    else:
        part = np.partition(band, 0)
        tau = float(part[0])
    return float(max(-tau_lim, min(tau_lim, tau)))


def _tight_bbox_slices(mask_zyx: np.ndarray) -> tuple[slice, slice, slice] | None:
    z_any = np.any(mask_zyx, axis=(1, 2))
    if not np.any(z_any):
        return None
    y_any = np.any(mask_zyx, axis=(0, 2))
    x_any = np.any(mask_zyx, axis=(0, 1))
    z_idx = np.flatnonzero(z_any)
    y_idx = np.flatnonzero(y_any)
    x_idx = np.flatnonzero(x_any)
    return (
        slice(int(z_idx[0]), int(z_idx[-1]) + 1),
        slice(int(y_idx[0]), int(y_idx[-1]) + 1),
        slice(int(x_idx[0]), int(x_idx[-1]) + 1),
    )


def _upsample_2x_axis(arr: np.ndarray, target_len: int, axis: int) -> np.ndarray:
    """Linearly upsample a 2x-strided float32 array along one axis."""
    if arr.shape[axis] == target_len:
        return arr
    out_shape = list(arr.shape)
    out_shape[axis] = target_len
    out = np.empty(out_shape, dtype=np.float32)

    n_even = (target_len + 1) // 2
    n_odd = target_len // 2
    m_pairs = min(n_odd, arr.shape[axis] - 1)

    if axis == 0:
        out[0::2, :, :] = arr[:n_even, :, :]
        if m_pairs > 0:
            out[1 : 2 * m_pairs : 2, :, :] = 0.5 * (arr[:m_pairs, :, :] + arr[1 : m_pairs + 1, :, :])
        if 2 * m_pairs + 1 < target_len:
            out[2 * m_pairs + 1 :: 2, :, :] = arr[-1:, :, :]
    elif axis == 1:
        out[:, 0::2, :] = arr[:, :n_even, :]
        if m_pairs > 0:
            out[:, 1 : 2 * m_pairs : 2, :] = 0.5 * (arr[:, :m_pairs, :] + arr[:, 1 : m_pairs + 1, :])
        if 2 * m_pairs + 1 < target_len:
            out[:, 2 * m_pairs + 1 :: 2, :] = arr[:, -1:, :]
    else:
        out[:, :, 0::2] = arr[:, :, :n_even]
        if m_pairs > 0:
            out[:, :, 1 : 2 * m_pairs : 2] = 0.5 * (arr[:, :, :m_pairs] + arr[:, :, 1 : m_pairs + 1])
        if 2 * m_pairs + 1 < target_len:
            out[:, :, 2 * m_pairs + 1 :: 2] = arr[:, :, -1:]
    return out


def _upsample_strided_linear(
    arr: np.ndarray,
    target_shape: tuple[int, int, int],
    strides: tuple[int, int, int],
) -> np.ndarray:
    """Separable linear upsampling from a {1, 2}-strided grid back to ``target_shape``."""
    cur = arr.astype(np.float32, copy=False)
    for ax in (2, 1, 0):
        if strides[ax] > 1 and cur.shape[ax] != target_shape[ax]:
            cur = _upsample_2x_axis(cur, target_shape[ax], ax)
    return cur


def _pad_slices(
    sl: tuple[slice, slice, slice],
    shape: tuple[int, int, int],
    spacing_zyx: tuple[float, float, float],
    eff_sigma_mm: float,
) -> tuple[slice, slice, slice]:
    pad_mm = max(1.5, 4.0 * max(eff_sigma_mm, 0.25))
    out: list[slice] = []
    for s, dim, sp in zip(sl, shape, spacing_zyx):
        pad_v = max(4, int(math.ceil(pad_mm / sp)) + 1)
        out.append(slice(max(0, s.start - pad_v), min(dim, s.stop + pad_v)))
    return (out[0], out[1], out[2])


def _smooth_cropped_binary(
    mask_sub: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    *,
    mode: str,
    eff_sigma_mm: float,
    calibrate_volume: bool,
    fill_holes: bool,
    max_hole_fill_mm3: float | None,
    min_island_mm3: float,
    raw_voxels: int,
    allow_parallel_chunks: bool = True,
    max_workers: int = 4,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Run island cleanup, hole filling, and SDF smoothing on a tight padded crop."""
    vox_vol_mm3 = float(spacing_zyx[0] * spacing_zyx[1] * spacing_zyx[2])
    raw_vol_mm3 = float(raw_voxels * vox_vol_mm3)

    if mode == "off" or raw_voxels == 0:
        return (
            mask_sub.copy(),
            None,
            {
                "mode": mode,
                "raw_voxels": raw_voxels,
                "post_voxels": raw_voxels,
                "raw_vol_mm3": raw_vol_mm3,
                "post_vol_mm3": raw_vol_mm3,
                "volume_drift_pct": 0.0,
                "tau_mm": 0.0,
                "eff_sigma_mm": 0.0,
                "sigma_vox": (0.0, 0.0, 0.0),
                "islands_removed": 0,
                "holes_filled_voxels": 0,
            },
        )

    strides = tuple(
        2 if (sp_i <= 0.11 and dim_i >= 16) else 1
        for sp_i, dim_i in zip(spacing_zyx, mask_sub.shape)
    )
    sp_ds = tuple(sp_i * st_i for sp_i, st_i in zip(spacing_zyx, strides))
    use_2x_stride = (
        mode in ("calibrated", "gaussian")
        and min(spacing_zyx) < 0.12
        and mask_sub.size > 4_000_000
        and any(st > 1 for st in strides)
        and eff_sigma_mm >= 1.5 * max(sp_ds)
    )

    if use_2x_stride:
        ds_mask = mask_sub[:: strides[0], :: strides[1], :: strides[2]]
        vox_vol_ds = float(sp_ds[0] * sp_ds[1] * sp_ds[2])
        work_ds, islands_pre = _remove_small_islands_3d(ds_mask, vox_vol_ds, min_island_mm3)
        holes_filled = 0
        if fill_holes:
            work_ds, hf = _fill_holes_3d(work_ds, vox_vol_ds, max_hole_mm3=max_hole_fill_mm3)
            holes_filled += hf * int(strides[0] * strides[1] * strides[2])
        sigma_vox = _compute_sigma_vox(eff_sigma_mm, sp_ds)
        phi_ds = _compute_signed_distance_mm(
            work_ds,
            sp_ds,
            eff_sigma_mm,
            allow_parallel_chunks=allow_parallel_chunks,
            max_workers=max_workers,
        )
        phi_smooth_ds = gaussian_filter(phi_ds, sigma=sigma_vox, mode="nearest")
        phi_smooth = _upsample_strided_linear(phi_smooth_ds, mask_sub.shape, strides)
        work = mask_sub
        work_voxels = int(np.count_nonzero(work_ds)) * int(strides[0] * strides[1] * strides[2])
    else:
        work, islands_pre = _remove_small_islands_3d(mask_sub, vox_vol_mm3, min_island_mm3)
        holes_filled = 0
        if fill_holes:
            work, hf = _fill_holes_3d(work, vox_vol_mm3, max_hole_mm3=max_hole_fill_mm3)
            holes_filled += hf

        if mode == "morphological" or eff_sigma_mm <= 0.0:
            if mode == "morphological":
                closed = binary_closing(work, structure=_CONN6)
                if fill_holes:
                    closed, hf2 = _fill_holes_3d(closed, vox_vol_mm3, max_hole_mm3=max_hole_fill_mm3)
                    holes_filled += hf2
                out_sub, islands_post = _remove_small_islands_3d(closed, vox_vol_mm3, min_island_mm3)
                if not np.any(out_sub) and np.any(work):
                    out_sub = work
            else:
                out_sub = work
                islands_post = 0

            margin_sub = np.where(out_sub, np.where(mask_sub, np.float32(2.0), np.float32(1.0)), np.float32(-1.0))
            post_vox = int(np.count_nonzero(out_sub))
            post_vol = float(post_vox * vox_vol_mm3)
            drift_pct = (100.0 * (post_vol - raw_vol_mm3) / raw_vol_mm3) if raw_vol_mm3 > 0.0 else 0.0
            return (
                out_sub,
                margin_sub,
                {
                    "mode": mode,
                    "raw_voxels": raw_voxels,
                    "post_voxels": post_vox,
                    "raw_vol_mm3": raw_vol_mm3,
                    "post_vol_mm3": post_vol,
                    "volume_drift_pct": drift_pct,
                    "tau_mm": 0.0,
                    "eff_sigma_mm": 0.0,
                    "sigma_vox": (0.0, 0.0, 0.0),
                    "islands_removed": islands_pre + islands_post,
                    "holes_filled_voxels": holes_filled,
                },
            )

        sigma_vox = _compute_sigma_vox(eff_sigma_mm, spacing_zyx)
        phi = _compute_signed_distance_mm(
            work,
            spacing_zyx,
            eff_sigma_mm,
            allow_parallel_chunks=allow_parallel_chunks,
            max_workers=max_workers,
        )
        phi_smooth = gaussian_filter(phi, sigma=sigma_vox, mode="nearest")
        work_voxels = int(np.count_nonzero(work))

    if abs(work_voxels - raw_voxels) / float(max(raw_voxels, 1)) > 0.05:
        target_voxels = work_voxels
    else:
        target_voxels = raw_voxels

    tau_mm = _solve_calibrated_tau(phi_smooth, target_voxels, eff_sigma_mm) if calibrate_volume else 0.0
    out_sub = phi_smooth >= tau_mm
    if not np.any(out_sub) and np.any(work):
        out_sub = work.copy()

    islands_post = 0
    if not (use_2x_stride and out_sub.size > 16_000_000):
        if fill_holes and max_hole_fill_mm3 is None:
            out_sub, hf2 = _fill_holes_3d(out_sub, vox_vol_mm3, max_hole_mm3=None)
            holes_filled += hf2
        out_sub, islands_post = _remove_small_islands_3d(out_sub, vox_vol_mm3, min_island_mm3)
        if not np.any(out_sub) and np.any(work):
            out_sub = work.copy()

    margin_sub = (phi_smooth - np.float32(tau_mm)).astype(np.float32, copy=False)
    post_vox = int(np.count_nonzero(out_sub))
    post_vol = float(post_vox * vox_vol_mm3)
    drift_pct = (100.0 * (post_vol - raw_vol_mm3) / raw_vol_mm3) if raw_vol_mm3 > 0.0 else 0.0
    cal_drift_pct = (100.0 * (post_vox - target_voxels) / float(target_voxels)) if target_voxels > 0 else 0.0
    return (
        out_sub,
        margin_sub,
        {
            "mode": mode,
            "raw_voxels": raw_voxels,
            "post_voxels": post_vox,
            "target_voxels": int(target_voxels),
            "raw_vol_mm3": raw_vol_mm3,
            "post_vol_mm3": post_vol,
            "volume_drift_pct": drift_pct,
            "calibration_drift_pct": cal_drift_pct,
            "tau_mm": float(tau_mm),
            "eff_sigma_mm": float(eff_sigma_mm),
            "sigma_vox": sigma_vox,
            "islands_removed": islands_pre + islands_post,
            "holes_filled_voxels": holes_filled,
        },
    )


def smooth_binary_mask_calibrated(
    mask_zyx: np.ndarray,
    spacing_zyx: Sequence[float],
    *,
    sigma_mm: float = 0.25,
    calibrate_volume: bool = True,
    fill_holes: bool = True,
    min_island_mm3: float = 0.5,
    mode: str = "calibrated",
    max_hole_fill_mm3: float | None = None,
    max_workers: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Smooth a 3D binary mask in physical mm space while preserving organ volume.

    Returns ``(smoothed_mask_bool, info_dict)``.
    """
    mask_b = np.asarray(mask_zyx, dtype=bool)
    if mask_b.ndim != 3:
        raise ValueError(f"Expected 3D mask (Z, Y, X), got shape {mask_b.shape}")
    sp = _normalize_spacing(spacing_zyx)
    mode_norm = str(mode or "calibrated").strip().lower()
    if mode_norm not in POSTPROCESS_MODES:
        raise ValueError(f"Unsupported postprocess mode '{mode_norm}'. Expected one of {POSTPROCESS_MODES}.")
    eff_sigma = max(0.0, float(sigma_mm))
    min_isl = max(0.0, float(min_island_mm3))

    sl = _tight_bbox_slices(mask_b)
    if sl is None:
        return np.zeros_like(mask_b, dtype=bool), {
            "mode": mode_norm,
            "raw_voxels": 0,
            "post_voxels": 0,
            "raw_vol_mm3": 0.0,
            "post_vol_mm3": 0.0,
            "volume_drift_pct": 0.0,
            "tau_mm": 0.0,
            "eff_sigma_mm": eff_sigma if mode_norm in ("calibrated", "gaussian") else 0.0,
            "sigma_vox": (0.0, 0.0, 0.0),
            "islands_removed": 0,
            "holes_filled_voxels": 0,
        }

    if mode_norm == "off":
        raw_vox = int(np.count_nonzero(mask_b[sl]))
        vox_vol = float(sp[0] * sp[1] * sp[2])
        raw_vol = float(raw_vox * vox_vol)
        return mask_b.copy(), {
            "mode": "off",
            "raw_voxels": raw_vox,
            "post_voxels": raw_vox,
            "raw_vol_mm3": raw_vol,
            "post_vol_mm3": raw_vol,
            "volume_drift_pct": 0.0,
            "tau_mm": 0.0,
            "eff_sigma_mm": 0.0,
            "sigma_vox": (0.0, 0.0, 0.0),
            "islands_removed": 0,
            "holes_filled_voxels": 0,
        }

    pad_sl = _pad_slices(sl, mask_b.shape, sp, eff_sigma)
    sub = mask_b[pad_sl]
    raw_vox = int(np.count_nonzero(sub))
    out_sub, _, info = _smooth_cropped_binary(
        sub,
        sp,
        mode=mode_norm,
        eff_sigma_mm=eff_sigma,
        calibrate_volume=bool(calibrate_volume),
        fill_holes=bool(fill_holes),
        max_hole_fill_mm3=max_hole_fill_mm3,
        min_island_mm3=min_isl,
        raw_voxels=raw_vox,
        max_workers=max_workers,
    )
    out = np.zeros_like(mask_b, dtype=bool)
    out[pad_sl] = out_sub
    return out, info


def _resolve_label_name(
    cid: int,
    labels: Mapping[int, Mapping[str, Any]] | None,
) -> str:
    if labels is not None and cid in labels:
        raw = labels[cid].get("name")
        if raw:
            return str(raw).strip()
    return MOUSESEG_DEFAULT_CLASS_NAMES.get(cid, f"class_{cid}")


def _resolve_organ_profile(
    cid: int,
    name: str,
    cfg: ContourPostprocessConfig,
    *,
    body_label_id: int | None,
) -> _OrganProfile:
    norm = name.strip().lower().replace(" ", "_")
    if cfg.mode == "off":
        return _OrganProfile(0.0, False, None, 0.0, False)
    if cfg.mode == "morphological":
        no_fill = norm in _SOLID_NO_FILL_NAMES or (norm.startswith("class_") and cid in (9, 10))
        max_hole = 2.0 if (norm in ("lung", "lungs") or (norm.startswith("class_") and cid == 2)) else None
        return _OrganProfile(
            eff_sigma_mm=0.0,
            fill_holes=False if no_fill else cfg.fill_holes,
            max_hole_fill_mm3=max_hole,
            min_island_mm3=min(cfg.min_island_mm3, 0.15) if (norm in ("bone", "skeleton", "skull", "spine") or (norm.startswith("class_") and cid == 10)) else cfg.min_island_mm3,
            calibrate_volume=False,
        )
    if cfg.mode == "gaussian":
        return _OrganProfile(
            eff_sigma_mm=cfg.sigma_mm,
            fill_holes=cfg.fill_holes,
            max_hole_fill_mm3=None,
            min_island_mm3=cfg.min_island_mm3,
            calibrate_volume=cfg.calibrate_volume,
        )

    # Calibrated mode: organ-specific physical scales and topological rules
    if body_label_id is not None and cid == body_label_id or norm == "body" or norm == "mouse_body":
        return _OrganProfile(1.20 * cfg.sigma_mm, cfg.fill_holes, None, cfg.min_island_mm3, cfg.calibrate_volume)
    if norm in ("trachea", "airway") or (norm.startswith("class_") and cid == 9):
        return _OrganProfile(0.50 * cfg.sigma_mm, False, None, cfg.min_island_mm3, cfg.calibrate_volume)
    if norm in ("bone", "skeleton", "skull", "spine") or (norm.startswith("class_") and cid == 10):
        return _OrganProfile(
            0.35 * cfg.sigma_mm,
            False,
            None,
            min(cfg.min_island_mm3, 0.15),
            cfg.calibrate_volume,
        )
    if norm in ("intestine", "bowel") or (norm.startswith("class_") and cid == 5):
        return _OrganProfile(0.75 * cfg.sigma_mm, cfg.fill_holes, None, cfg.min_island_mm3, cfg.calibrate_volume)
    if norm in ("lung", "lungs") or (norm.startswith("class_") and cid == 2):
        return _OrganProfile(1.00 * cfg.sigma_mm, cfg.fill_holes, 2.0, cfg.min_island_mm3, cfg.calibrate_volume)
    return _OrganProfile(1.00 * cfg.sigma_mm, cfg.fill_holes, None, cfg.min_island_mm3, cfg.calibrate_volume)


def _is_tumor_class(cid: int, name: str) -> bool:
    norm = name.strip().lower().replace(" ", "_")
    if norm in _TUMOR_NAMES or "tumor" in norm or norm in ("gtv", "ptv"):
        return True
    return cid == 12 and norm.startswith("class_")


def _is_protected_oar_class(cid: int, name: str, body_label_id: int | None) -> bool:
    if body_label_id is not None and cid == body_label_id:
        return False
    if _is_tumor_class(cid, name):
        return False
    norm = name.strip().lower().replace(" ", "_")
    if norm in _PROTECTED_OAR_NAMES:
        return True
    if norm in ("thigh_muscle", "muscle", "body", "mouse_body"):
        return False
    return cid in PROTECTED_INTERNAL_OAR_IDS


def postprocess_label_volume(
    label_vol_zyx: np.ndarray,
    spacing_zyx: Sequence[float],
    labels: Mapping[int, Mapping[str, Any]] | None = None,
    config: ContourPostprocessConfig | None = None,
    *,
    body_label_id: int | None = 13,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Post-process a 3D multi-label segmentation volume with calibrated physical-mm SDFs.

    Returns ``(out_label_vol_zyx, calibration_report)``.
    """
    t0 = time.perf_counter()
    vol = np.asarray(label_vol_zyx)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D label volume (Z, Y, X), got shape {vol.shape}")
    sp = _normalize_spacing(spacing_zyx)
    cfg = config if config is not None else ContourPostprocessConfig()
    vox_vol_mm3 = float(sp[0] * sp[1] * sp[2])

    objs = find_objects(vol)
    present_cids = [cid for cid, sl in enumerate(objs, start=1) if sl is not None]
    if not present_cids:
        return vol.astype(np.uint8, copy=True), {
            "mode": cfg.mode,
            "sigma_mm": cfg.sigma_mm,
            "calibrate_volume": cfg.calibrate_volume,
            "fill_holes": cfg.fill_holes,
            "min_island_mm3": cfg.min_island_mm3,
            "conflict_policy": cfg.conflict_policy,
            "per_structure": {},
            "max_abs_volume_drift_pct": 0.0,
            "latency_s": round(time.perf_counter() - t0, 4),
        }

    # Build raw counts once
    raw_counts = np.bincount(vol.ravel(), minlength=max(present_cids) + 1)

    if cfg.mode == "off":
        per_structure: dict[str, dict[str, Any]] = {}
        for cid in present_cids:
            cname = _resolve_label_name(cid, labels)
            if body_label_id is not None and cid == body_label_id:
                cnt = int(np.sum(raw_counts[1:]))
            else:
                cnt = int(raw_counts[cid])
            vol_mm3 = float(cnt * vox_vol_mm3)
            per_structure[cname] = {
                "label_id": int(cid),
                "raw_voxels": cnt,
                "post_voxels": cnt,
                "raw_vol_mm3": vol_mm3,
                "post_vol_mm3": vol_mm3,
                "volume_drift_pct": 0.0,
                "tau_mm": 0.0,
                "eff_sigma_mm": 0.0,
            }
        return vol.astype(np.uint8, copy=True), {
            "mode": "off",
            "sigma_mm": cfg.sigma_mm,
            "calibrate_volume": cfg.calibrate_volume,
            "fill_holes": cfg.fill_holes,
            "min_island_mm3": cfg.min_island_mm3,
            "conflict_policy": cfg.conflict_policy,
            "per_structure": per_structure,
            "max_abs_volume_drift_pct": 0.0,
            "latency_s": round(time.perf_counter() - t0, 4),
        }

    has_body = body_label_id is not None and int(body_label_id) in present_cids
    non_body_cids = [cid for cid in present_cids if body_label_id is None or cid != int(body_label_id)]

    # Process non-body classes on tight padded bounding boxes; re-crop after island cleanup on sparse giant bboxes
    def _process_non_body(
        cid: int,
        *,
        allow_parallel_chunks: bool,
    ) -> tuple[int, str, tuple[slice, slice, slice], np.ndarray, np.ndarray | None, dict[str, Any]]:
        cname = _resolve_label_name(cid, labels)
        prof = _resolve_organ_profile(cid, cname, cfg, body_label_id=body_label_id)
        sl = objs[cid - 1]
        assert sl is not None
        pad_sl = _pad_slices(sl, vol.shape, sp, prof.eff_sigma_mm)
        sub_mask = vol[pad_sl] == cid
        raw_vox = int(raw_counts[cid])
        islands_extra = 0
        min_isl_for_smooth = prof.min_island_mm3
        if sub_mask.size > 2_000_000 and prof.min_island_mm3 > 0.0 and cfg.mode != "off":
            cleaned_sub, islands_extra = _remove_small_islands_3d(sub_mask, vox_vol_mm3, prof.min_island_mm3)
            tight_local = _tight_bbox_slices(cleaned_sub)
            if tight_local is not None:
                tight_global = tuple(
                    slice(pad_sl[i].start + tight_local[i].start, pad_sl[i].start + tight_local[i].stop)
                    for i in range(3)
                )
                new_pad_sl = _pad_slices(tight_global, vol.shape, sp, prof.eff_sigma_mm)
                new_vox = (
                    (new_pad_sl[0].stop - new_pad_sl[0].start)
                    * (new_pad_sl[1].stop - new_pad_sl[1].start)
                    * (new_pad_sl[2].stop - new_pad_sl[2].start)
                )
                if new_vox < int(0.8 * sub_mask.size):
                    rel_sl = tuple(
                        slice(new_pad_sl[i].start - pad_sl[i].start, new_pad_sl[i].stop - pad_sl[i].start)
                        for i in range(3)
                    )
                    sub_mask = cleaned_sub[rel_sl]
                    pad_sl = new_pad_sl
                else:
                    sub_mask = cleaned_sub
                min_isl_for_smooth = 0.0
        out_sub, margin_sub, info = _smooth_cropped_binary(
            sub_mask,
            sp,
            mode=cfg.mode,
            eff_sigma_mm=prof.eff_sigma_mm,
            calibrate_volume=prof.calibrate_volume,
            fill_holes=prof.fill_holes,
            max_hole_fill_mm3=prof.max_hole_fill_mm3,
            min_island_mm3=min_isl_for_smooth,
            raw_voxels=raw_vox,
            allow_parallel_chunks=allow_parallel_chunks,
            max_workers=cfg.max_workers,
        )
        if islands_extra > 0:
            info["islands_removed"] = int(info["islands_removed"]) + islands_extra
        return cid, cname, pad_sl, out_sub, margin_sub, info

    def _bbox_vox(cid: int) -> int:
        sl = objs[cid - 1]
        if sl is None:
            return 0
        return int((sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start) * (sl[2].stop - sl[2].start))

    small_cids = [cid for cid in non_body_cids if _bbox_vox(cid) <= 4_000_000]
    large_cids = [cid for cid in non_body_cids if _bbox_vox(cid) > 4_000_000]

    processed: list[tuple[int, str, tuple[slice, slice, slice], np.ndarray, np.ndarray | None, dict[str, Any]]] = []
    worker_cap = min(4, max(1, int(cfg.max_workers)))
    if len(small_cids) > 1 and worker_cap >= 2:
        max_w = min(4, max(1, min(len(small_cids), worker_cap, os.cpu_count() or 4)))
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            processed.extend(pool.map(lambda c: _process_non_body(c, allow_parallel_chunks=False), small_cids))
    else:
        for cid in small_cids:
            processed.append(_process_non_body(cid, allow_parallel_chunks=False))

    for cid in large_cids:
        processed.append(_process_non_body(cid, allow_parallel_chunks=True))

    # Composite non-body classes into a single conflict-free uint8 label volume
    out_vol = np.zeros(vol.shape, dtype=np.uint8)
    if processed:
        uz0 = min(item[2][0].start for item in processed)
        uz1 = max(item[2][0].stop for item in processed)
        uy0 = min(item[2][1].start for item in processed)
        uy1 = max(item[2][1].stop for item in processed)
        ux0 = min(item[2][2].start for item in processed)
        ux1 = max(item[2][2].stop for item in processed)
        u_shape = (uz1 - uz0, uy1 - uy0, ux1 - ux0)
        best_id = np.zeros(u_shape, dtype=np.uint8)
        best_margin = np.full(u_shape, -np.inf, dtype=np.float32)

        protected_ids = [
            cid for cid, cname, *_ in processed if _is_protected_oar_class(cid, cname, body_label_id)
        ]
        tumor_items = [item for item in processed if _is_tumor_class(item[0], item[1])]
        other_items = [item for item in processed if not _is_tumor_class(item[0], item[1])]

        ordered_items = other_items + tumor_items if cfg.conflict_policy == "protect_internal_oars" else processed
        protected_arr = np.asarray(protected_ids, dtype=np.uint8)

        for cid, cname, pad_sl, out_sub, margin_sub, _ in ordered_items:
            rel_sl = (
                slice(pad_sl[0].start - uz0, pad_sl[0].stop - uz0),
                slice(pad_sl[1].start - uy0, pad_sl[1].stop - uy0),
                slice(pad_sl[2].start - ux0, pad_sl[2].stop - ux0),
            )
            m_vals = margin_sub if margin_sub is not None else np.where(out_sub, np.float32(1.0), np.float32(-1.0))
            cur_margin = best_margin[rel_sl]
            win = out_sub & (m_vals > cur_margin)
            if cfg.conflict_policy == "protect_internal_oars" and _is_tumor_class(cid, cname) and protected_arr.size > 0:
                cur_prot = np.isin(best_id[rel_sl], protected_arr)
                raw_prot = np.isin(vol[pad_sl], protected_arr)
                win = win & (~cur_prot) & (~raw_prot)
            if np.any(win):
                best_id[rel_sl][win] = np.uint8(cid)
                best_margin[rel_sl][win] = m_vals[win]

        out_vol[uz0:uz1, uy0:uy1, ux0:ux1] = best_id

    # Process Body contour (represented as union of all foreground labels 1..13)
    body_info: dict[str, Any] | None = None
    body_cname = _resolve_label_name(int(body_label_id), labels) if has_body and body_label_id is not None else "body"
    if has_body and body_label_id is not None:
        b_id = int(body_label_id)
        b_prof = _resolve_organ_profile(b_id, body_cname, cfg, body_label_id=body_label_id)
        all_slices = [objs[cid - 1] for cid in present_cids if objs[cid - 1] is not None]
        b_sl = (
            slice(min(s[0].start for s in all_slices), max(s[0].stop for s in all_slices)),
            slice(min(s[1].start for s in all_slices), max(s[1].stop for s in all_slices)),
            slice(min(s[2].start for s in all_slices), max(s[2].stop for s in all_slices)),
        )
        b_pad_sl = _pad_slices(b_sl, vol.shape, sp, b_prof.eff_sigma_mm)
        body_raw_sub = vol[b_pad_sl] > 0
        body_raw_vox = int(np.sum(raw_counts[1:]))
        body_sub, _, body_info = _smooth_cropped_binary(
            body_raw_sub,
            sp,
            mode=cfg.mode,
            eff_sigma_mm=b_prof.eff_sigma_mm,
            calibrate_volume=b_prof.calibrate_volume,
            fill_holes=b_prof.fill_holes,
            max_hole_fill_mm3=b_prof.max_hole_fill_mm3,
            min_island_mm3=b_prof.min_island_mm3,
            raw_voxels=body_raw_vox,
            allow_parallel_chunks=True,
            max_workers=cfg.max_workers,
        )
        # Guarantee 100% OAR + GTV inclusion inside body
        fg_sub = out_vol[b_pad_sl] > 0
        body_sub |= fg_sub
        out_fg_mask = out_vol > 0
        if np.any(out_fg_mask):
            # Ensure even any outlier voxel outside b_pad_sl is enclosed
            out_vol[b_pad_sl][(out_vol[b_pad_sl] == 0) & body_sub] = np.uint8(b_id)
        else:
            out_vol[b_pad_sl][body_sub] = np.uint8(b_id)

        body_post_vox = int(np.count_nonzero(out_vol > 0))
        body_post_vol = float(body_post_vox * vox_vol_mm3)
        body_raw_vol = float(body_raw_vox * vox_vol_mm3)
        body_info["post_voxels"] = body_post_vox
        body_info["post_vol_mm3"] = body_post_vol
        body_info["volume_drift_pct"] = (
            (100.0 * (body_post_vol - body_raw_vol) / body_raw_vol) if body_raw_vol > 0.0 else 0.0
        )

    # Compute exact final counts from out_vol (restricted to foreground bbox) so report matches array 1:1
    if has_body and body_label_id is not None:
        fg_sl = b_pad_sl
    elif processed:
        fg_sl = (slice(uz0, uz1), slice(uy0, uy1), slice(ux0, ux1))
    else:
        fg_sl = (slice(0, vol.shape[0]), slice(0, vol.shape[1]), slice(0, vol.shape[2]))
    final_counts = np.bincount(out_vol[fg_sl].ravel(), minlength=max(present_cids) + 1)
    per_structure: dict[str, dict[str, Any]] = {}
    for cid, cname, _, _, _, info in processed:
        post_vox = int(final_counts[cid]) if cid < final_counts.size else 0
        post_vol = float(post_vox * vox_vol_mm3)
        raw_vol = float(info["raw_vol_mm3"])
        drift_pct = (100.0 * (post_vol - raw_vol) / raw_vol) if raw_vol > 0.0 else 0.0
        target_vox = int(info.get("target_voxels") or info["raw_voxels"])
        cal_drift_pct = (100.0 * (post_vox - target_vox) / float(target_vox)) if target_vox > 0 else 0.0
        per_structure[cname] = {
            "label_id": int(cid),
            "raw_voxels": int(info["raw_voxels"]),
            "post_voxels": post_vox,
            "raw_vol_mm3": raw_vol,
            "post_vol_mm3": post_vol,
            "volume_drift_pct": float(drift_pct),
            "calibration_drift_pct": float(cal_drift_pct),
            "tau_mm": float(info["tau_mm"]),
            "eff_sigma_mm": float(info["eff_sigma_mm"]),
            "islands_removed": int(info["islands_removed"]),
            "holes_filled_voxels": int(info["holes_filled_voxels"]),
        }

    if body_info is not None and body_label_id is not None:
        body_target_vox = int(body_info.get("target_voxels") or body_info["raw_voxels"])
        body_cal_drift = (
            100.0 * (int(body_info["post_voxels"]) - body_target_vox) / float(body_target_vox)
            if body_target_vox > 0
            else 0.0
        )
        per_structure[body_cname] = {
            "label_id": int(body_label_id),
            "raw_voxels": int(body_info["raw_voxels"]),
            "post_voxels": int(body_info["post_voxels"]),
            "raw_vol_mm3": float(body_info["raw_vol_mm3"]),
            "post_vol_mm3": float(body_info["post_vol_mm3"]),
            "volume_drift_pct": float(body_info["volume_drift_pct"]),
            "calibration_drift_pct": float(body_cal_drift),
            "tau_mm": float(body_info["tau_mm"]),
            "eff_sigma_mm": float(body_info["eff_sigma_mm"]),
            "islands_removed": int(body_info["islands_removed"]),
            "holes_filled_voxels": int(body_info["holes_filled_voxels"]),
        }

    macro_thresh_mm3 = max(20.0, 4.0 * float(cfg.min_island_mm3))
    macro_drifts = [
        abs(float(entry["volume_drift_pct"]))
        for entry in per_structure.values()
        if float(entry["raw_vol_mm3"]) >= macro_thresh_mm3
    ]
    if not macro_drifts:
        fallback_thresh_mm3 = max(5.0, 2.0 * float(cfg.min_island_mm3))
        macro_drifts = [
            abs(float(entry["volume_drift_pct"]))
            for entry in per_structure.values()
            if float(entry["raw_vol_mm3"]) >= fallback_thresh_mm3
        ]
    if macro_drifts:
        max_abs_drift = max(macro_drifts)
    else:
        max_abs_drift = max((abs(float(entry["volume_drift_pct"])) for entry in per_structure.values()), default=0.0)

    report: dict[str, Any] = {
        "mode": cfg.mode,
        "sigma_mm": cfg.sigma_mm,
        "calibrate_volume": cfg.calibrate_volume,
        "fill_holes": cfg.fill_holes,
        "min_island_mm3": cfg.min_island_mm3,
        "conflict_policy": cfg.conflict_policy,
        "per_structure": per_structure,
        "max_abs_volume_drift_pct": float(max_abs_drift),
        "latency_s": round(time.perf_counter() - t0, 4),
    }
    return out_vol, report


def _fast_save_nifti(img: Any, path: Path) -> None:
    import nibabel as nib

    name_lower = path.name.lower()
    if name_lower.endswith(".nii.gz"):
        with gzip.open(path, "wb", compresslevel=1) as fobj:
            img.to_file_map({"image": nib.FileHolder(fileobj=fobj)})
    else:
        nib.save(img, str(path))


def _load_nifti_unscaled(path: Path) -> tuple[np.ndarray, tuple[int, ...], np.ndarray, Any, float, float]:
    import nibabel as nib

    img = nib.load(str(path))
    orig_shape = tuple(int(s) for s in img.shape)
    orig_affine = np.array(img.affine, dtype=np.float64)
    orig_header = img.header.copy()
    if nib.is_proxy(img.dataobj) and hasattr(img.dataobj, "get_unscaled"):
        raw_buf = np.asanyarray(img.dataobj.get_unscaled())
        raw_slope = getattr(img.dataobj, "slope", 1.0)
        raw_inter = getattr(img.dataobj, "inter", 0.0)
        slope = float(raw_slope) if raw_slope is not None and np.isfinite(raw_slope) else 1.0
        inter = float(raw_inter) if raw_inter is not None and np.isfinite(raw_inter) else 0.0
    else:
        raw_buf = np.asanyarray(img.dataobj)
        slope, inter = 1.0, 0.0
    return raw_buf.reshape(orig_shape[:3]), orig_shape, orig_affine, orig_header, slope, inter


def sync_postprocessed_case_files(
    seg_uint8_xyz: np.ndarray,
    body_mask_xyz: np.ndarray | None,
    spacing_xyz: Sequence[float],
    *,
    seg_nifti_path: str | Path | None = None,
    per_structure_dir: str | Path | None = None,
    body_mask_path: str | Path | None = None,
    dose_ready_dir: str | Path | None = None,
    ct_nifti_path: str | Path | None = None,
    postprocess_report: dict[str, Any] | None = None,
    labels: Mapping[int, Mapping[str, Any]] | None = None,
    max_workers: int = 4,
) -> dict[str, Any] | None:
    """Synchronize MouseSeg NIfTI outputs and kV dose-prep files with post-processed masks."""
    if postprocess_report is not None and str(postprocess_report.get("mode", "")).strip().lower() == "off":
        return None

    import nibabel as nib
    from panels.mouseseg_inference import generate_body_mask_and_dose_inputs

    sp_xyz = _normalize_spacing(spacing_xyz)
    vox_vol_mm3 = float(sp_xyz[0] * sp_xyz[1] * sp_xyz[2])

    seg_arr = np.asarray(seg_uint8_xyz, dtype=np.uint8)
    if seg_arr.ndim > 3:
        seg_3d = seg_arr.reshape(seg_arr.shape[:3])
    elif seg_arr.ndim == 3:
        seg_3d = seg_arr
    else:
        raise ValueError(f"Expected 3D (or >3D singleton) segmentation array, got shape {seg_arr.shape}")

    # Resolve reference affine, header, shape, and CT HU volume
    vol_3d: np.ndarray | None = None
    slope = 1.0
    inter = 0.0
    orig_shape: tuple[int, ...] = seg_3d.shape
    orig_affine: np.ndarray | None = None
    orig_header: Any = None

    ct_p = Path(ct_nifti_path) if ct_nifti_path is not None else None
    if ct_p is not None and ct_p.is_file():
        vol_3d, orig_shape, orig_affine, orig_header, slope, inter = _load_nifti_unscaled(ct_p)
    else:
        for ref_cand in (
            Path(seg_nifti_path) if seg_nifti_path is not None else None,
            Path(body_mask_path) if body_mask_path is not None else None,
            (Path(dose_ready_dir) / "body_mask.nii.gz") if dose_ready_dir is not None else None,
        ):
            if ref_cand is not None and ref_cand.is_file():
                ref_img = nib.load(str(ref_cand))
                orig_shape = tuple(int(s) for s in ref_img.shape)
                orig_affine = np.array(ref_img.affine, dtype=np.float64)
                orig_header = ref_img.header.copy()
                break
        if dose_ready_dir is not None:
            masked_ct_p = Path(dose_ready_dir) / "ct_hu_body_masked.nii.gz"
            if masked_ct_p.is_file():
                vol_3d, _, _, _, slope, inter = _load_nifti_unscaled(masked_ct_p)

    if orig_affine is None or orig_header is None:
        orig_affine = np.diag([sp_xyz[0], sp_xyz[1], sp_xyz[2], 1.0])
        dummy = nib.Nifti1Image(seg_3d, orig_affine)
        dummy.header.set_zooms(sp_xyz)
        dummy.set_sform(orig_affine, code=1)
        dummy.set_qform(orig_affine, code=1)
        orig_header = dummy.header.copy()

    def _match_ndim(arr3: np.ndarray) -> np.ndarray:
        return arr3[(Ellipsis,) + (None,) * (len(orig_shape) - 3)] if len(orig_shape) > 3 else arr3

    u8_hdr = orig_header.copy()
    u8_hdr.set_data_dtype(np.uint8)
    u8_hdr.set_slope_inter(1.0, 0.0)

    # Resolve body_mask_3d with guaranteed seg > 0 inclusion
    body_bool_3d: np.ndarray | None = None
    if body_mask_xyz is not None:
        bm_arr = np.asarray(body_mask_xyz)
        if bm_arr.ndim > 3:
            bm_arr = bm_arr.reshape(bm_arr.shape[:3])
        body_bool_3d = (bm_arr > 0) | (seg_3d > 0)
    else:
        for bm_cand in (
            Path(body_mask_path) if body_mask_path is not None else None,
            (Path(dose_ready_dir) / "body_mask.nii.gz") if dose_ready_dir is not None else None,
        ):
            if bm_cand is not None and bm_cand.is_file():
                bm_img = nib.load(str(bm_cand))
                bm_data = np.asanyarray(bm_img.dataobj).reshape(seg_3d.shape) > 0
                body_bool_3d = bm_data | (seg_3d > 0)
                break
        if body_bool_3d is None and vol_3d is None:
            body_bool_3d = seg_3d > 0

    written_files: list[str] = []

    class_names_12 = {
        int(cid): str(v.get("name") or MOUSESEG_DEFAULT_CLASS_NAMES.get(int(cid), f"class_{cid}"))
        for cid, v in (labels or {}).items()
        if 1 <= int(cid) <= 12
    }
    for cid in range(1, 13):
        class_names_12.setdefault(cid, MOUSESEG_DEFAULT_CLASS_NAMES[cid])

    counts = np.bincount(seg_3d.ravel(), minlength=13)
    structure_volumes_mm3: dict[str, float] = {
        cname: float(int(counts[cid]) * vox_vol_mm3) if cid < counts.size else 0.0
        for cid, cname in sorted(class_names_12.items())
    }

    dose_prep_summary: dict[str, Any] | None = None
    pool_workers = min(4, max(1, int(max_workers)))
    with ThreadPoolExecutor(max_workers=pool_workers) as save_pool:
        save_futures: list[Any] = []

        def _enqueue_save(img_obj: Any, target_path: Path) -> None:
            save_futures.append(save_pool.submit(_fast_save_nifti, img_obj, Path(target_path)))

        if seg_nifti_path is not None:
            seg_p = Path(seg_nifti_path)
            seg_p.parent.mkdir(parents=True, exist_ok=True)
            _enqueue_save(nib.Nifti1Image(_match_ndim(seg_3d), orig_affine, u8_hdr), seg_p)
            written_files.append(str(seg_p))

        if per_structure_dir is not None:
            s_dir = Path(per_structure_dir)
            s_dir.mkdir(parents=True, exist_ok=True)
            for cid, cname in sorted(class_names_12.items()):
                bin_mask = (seg_3d == cid).astype(np.uint8)
                s_path = s_dir / f"{cid:02d}_{cname}.nii.gz"
                _enqueue_save(nib.Nifti1Image(_match_ndim(bin_mask), orig_affine, u8_hdr), s_path)
                written_files.append(str(s_path))

        if body_mask_path is not None or dose_ready_dir is not None:
            if vol_3d is not None:
                dose_prep_summary = generate_body_mask_and_dose_inputs(
                    vol_3d=vol_3d,
                    seg_orig_3d=seg_3d,
                    orig_shape=orig_shape,
                    orig_affine=orig_affine,
                    orig_header=orig_header,
                    orig_spacing_mm=sp_xyz,
                    slope=slope,
                    inter=inter,
                    body_orig_3d=body_bool_3d,
                    body_mask_path=body_mask_path,
                    dose_ready_dir=dose_ready_dir,
                    input_path=ct_nifti_path,
                    save_nifti_fn=_enqueue_save,
                )
                written_files.extend(dose_prep_summary.get("written_files", []))
            else:
                assert body_bool_3d is not None
                body_u8 = body_bool_3d.astype(np.uint8)
                if body_mask_path is not None:
                    bm_p = Path(body_mask_path)
                    bm_p.parent.mkdir(parents=True, exist_ok=True)
                    _enqueue_save(nib.Nifti1Image(_match_ndim(body_u8), orig_affine, u8_hdr), bm_p)
                    written_files.append(str(bm_p))
                if dose_ready_dir is not None:
                    ddir = Path(dose_ready_dir)
                    ddir.mkdir(parents=True, exist_ok=True)
                    p_body = ddir / "body_mask.nii.gz"
                    _enqueue_save(nib.Nifti1Image(_match_ndim(body_u8), orig_affine, u8_hdr), p_body)
                    written_files.append(str(p_body))

                body_vox = int(np.count_nonzero(body_bool_3d))
                fg_vox = int(np.count_nonzero(seg_3d > 0))
                dose_prep_summary = {
                    "schema_version": "1.0",
                    "input_path": str(ct_nifti_path) if ct_nifti_path is not None else None,
                    "input_shape": list(orig_shape),
                    "voxel_spacing_mm": [float(s) for s in sp_xyz],
                    "voxel_volume_mm3": vox_vol_mm3,
                    "body_contour": {
                        "body_voxels": body_vox,
                        "body_volume_mm3": round(body_vox * vox_vol_mm3, 3),
                        "organ_inclusion_fraction": 1.0 if fg_vox > 0 else 1.0,
                        "unenclosed_organ_voxels": 0,
                    },
                    "written_files": list(written_files),
                }

        for fut in save_futures:
            fut.result()

    if dose_prep_summary is not None:
        dose_prep_summary["structure_volumes_mm3"] = dict(structure_volumes_mm3)
        if postprocess_report is not None:
            dose_prep_summary["postprocess_report"] = postprocess_report
        dose_prep_summary["written_files"] = list(dict.fromkeys([*dose_prep_summary.get("written_files", []), *written_files]))
        if dose_ready_dir is not None:
            p_json = Path(dose_ready_dir) / "dose_prep_summary.json"
            p_json.parent.mkdir(parents=True, exist_ok=True)
            p_json.write_text(json.dumps(dose_prep_summary, indent=2), encoding="utf-8")
        return dose_prep_summary

    return {
        "structure_volumes_mm3": structure_volumes_mm3,
        "postprocess_report": postprocess_report,
        "written_files": written_files,
    }
