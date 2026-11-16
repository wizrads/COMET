"""Ultra-fast 8-stage pure-CPU ONNX Runtime inference pipeline for whole-body mouse micro-CT.

Zero GPU, zero CUDA, zero PyTorch, and zero network requirement at runtime.
Instrumented with high-resolution `perf_counter` timers and RSS memory tracking
across all 8 pipeline stages while preserving exact input NIfTI affine, orientation,
voxel spacing, header metadata, and spatial dimensions.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import onnxruntime as ort
import psutil
from scipy.ndimage import distance_transform_edt, generate_binary_structure, label as cc_label

METADATA_JSON_KEY = "mouseseg_config_json"

DEFAULT_OAR_CLASS_NAMES: Dict[int, str] = {
    0: "background",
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
}
PROTECTED_INTERNAL_OAR_IDS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

GraphOptName = Literal["basic", "extended", "all"]
OrientationMode = Literal["header", "auto"]
ConflictPolicy = Literal[
    "protect_internal_oars",
    "probability_margin",
    "oar_priority",
    "tumor_priority",
]

KV_MATERIAL_DEFINITIONS: Dict[int, Dict[str, Any]] = {
    0: {
        "id": 0,
        "name": "air",
        "rule": "outside immobilization-stripped mouse body_mask (exterior air and stripped cradle)",
    },
    1: {
        "id": 1,
        "name": "lung_air",
        "rule": "inside body_mask where not bone and (seg in {2:lung, 9:trachea} or HU < -200)",
    },
    2: {
        "id": 2,
        "name": "soft_tissue",
        "rule": "inside body_mask where not bone and not lung_air",
    },
    3: {
        "id": 3,
        "name": "bone",
        "rule": "inside body_mask where seg == 10 (bone) or HU >= 350",
    },
}

STAGE_NAMES: Tuple[str, ...] = (
    "stage1_nifti_load_s",
    "stage2_orient_and_resample_s",
    "stage3_window_and_normalize_s",
    "stage4_body_crop_and_air_skip_s",
    "stage5_ort_inference_s",
    "stage6_grid_reconstruction_s",
    "stage7_postprocess_and_conflict_s",
    "stage8_nifti_write_s",
)


class _PeakRSSTracker:
    """Lightweight CPU process RSS memory tracker across pipeline stages."""

    def __init__(self) -> None:
        self._proc = psutil.Process(os.getpid())
        self.baseline_rss_mb = self.current_rss_mb()
        self.peak_rss_mb = self.baseline_rss_mb
        self.stage_rss_mb: Dict[str, float] = {}

    def current_rss_mb(self) -> float:
        return float(self._proc.memory_info().rss) / (1024.0 * 1024.0)

    def mark(self, stage_name: str) -> float:
        cur = self.current_rss_mb()
        if cur > self.peak_rss_mb:
            self.peak_rss_mb = cur
        self.stage_rss_mb[stage_name] = cur
        return cur


def repair_nifti_affine_if_unit_sform(
    img: nib.spatialimages.SpatialImage,
) -> Tuple[np.ndarray, bool]:
    """Detect and repair broken `sform = eye(4)` (`1.0 mm`) when `pixdim`/`qform` stores real mm spacing.

    Raw NIfTI files in `TumSeg database.zip` (Jensen et al., 2024) store `pixdim[1..3] = 0.21 mm`
    and `qform = diag(0.21, 0.21, 0.21, 1)` (`qform_code=1`), while `sform = eye(4)` (`sform_code=1`).
    """
    affine = np.array(img.affine, dtype=np.float64)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if hasattr(img, "get_sform") and hasattr(img, "get_qform"):
        sform, scode = img.get_sform(coded=True)
        qform, qcode = img.get_qform(coded=True)
        if (
            int(scode) > 0
            and np.allclose(np.abs(np.diag(sform)[:3]), 1.0, atol=1e-3)
            and not np.allclose(zooms, 1.0, atol=1e-3)
        ):
            if int(qcode) > 0 and not np.allclose(np.abs(np.diag(qform)[:3]), 1.0, atol=1e-3):
                return np.array(qform, dtype=np.float64), True
            repaired = np.diag([zooms[0], zooms[1], zooms[2], 1.0])
            repaired[:3, 3] = sform[:3, 3]
            return repaired, True
    return affine, False


def _map_graph_opt_level(level: GraphOptName) -> ort.GraphOptimizationLevel:
    norm = level.strip().lower()
    if norm == "basic":
        return ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    if norm == "extended":
        return ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    if norm == "all":
        return ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    raise ValueError(f"Unsupported graph_opt_level '{level}'. Expected 'basic', 'extended', or 'all'.")


def resolve_predictions_numpy(
    oar_logits: np.ndarray,
    tumor_logits: np.ndarray,
    *,
    channel_axis: int = 1,
    tumor_threshold: float = 0.5,
    policy: ConflictPolicy = "protect_internal_oars",
    protected_oar_ids: Sequence[int] = PROTECTED_INTERNAL_OAR_IDS,
    tumor_label_id: Optional[int] = None,
    voxel_spacing_mm: Optional[Sequence[float]] = None,
    oar_class_names: Optional[Mapping[int, str]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Pure-NumPy deterministic OAR-vs-tumor conflict resolution matching `models.resolve_predictions`."""
    if not (0.0 < tumor_threshold < 1.0):
        raise ValueError(f"tumor_threshold must be in (0, 1), got {tumor_threshold}")

    num_oar = int(oar_logits.shape[channel_axis])
    t_id = int(num_oar if tumor_label_id is None else tumor_label_id)
    name_map = (
        {int(k): str(v) for k, v in oar_class_names.items()}
        if oar_class_names is not None
        else {k: DEFAULT_OAR_CLASS_NAMES.get(k, f"class_{k}") for k in range(num_oar)}
    )

    oar_pred = np.argmax(oar_logits, axis=channel_axis).astype(np.uint8)
    tum_sq = np.squeeze(tumor_logits, axis=channel_axis)
    logit_thresh = math.log(tumor_threshold / (1.0 - tumor_threshold))
    tumor_pos = tum_sq >= logit_thresh

    overlap_mask = (oar_pred > 0) & tumor_pos
    total_overlap = int(np.count_nonzero(overlap_mask))

    unified = oar_pred.copy()
    unified[(oar_pred == 0) & tumor_pos] = t_id

    per_oar_overlap: Dict[str, int] = {}
    assigned_to_tumor = 0
    assigned_to_oar = 0

    if total_overlap > 0:
        ov_oar_vals = oar_pred[overlap_mask]
        u_ids, u_cnts = np.unique(ov_oar_vals, return_counts=True)
        for cid, cnt in zip(u_ids.tolist(), u_cnts.tolist()):
            per_oar_overlap[name_map.get(int(cid), f"class_{cid}")] = int(cnt)

        if policy == "oar_priority":
            tum_wins = np.zeros(total_overlap, dtype=bool)
        elif policy == "tumor_priority":
            tum_wins = np.ones(total_overlap, dtype=bool)
        elif policy in ("protect_internal_oars", "probability_margin"):
            oar_moved = np.moveaxis(oar_logits, channel_axis, -1)
            conf_oar = oar_moved[overlap_mask]
            conf_tum = tum_sq[overlap_mask]
            shifted = conf_oar - np.max(conf_oar, axis=-1, keepdims=True)
            exp_v = np.exp(shifted)
            oar_max_p = np.max(exp_v, axis=-1) / np.sum(exp_v, axis=-1)
            tum_p = 1.0 / (1.0 + np.exp(-np.clip(conf_tum, -60.0, 60.0)))
            tum_wins = tum_p > oar_max_p
            if policy == "protect_internal_oars" and len(protected_oar_ids) > 0:
                prot = np.isin(ov_oar_vals, np.asarray(list(protected_oar_ids), dtype=np.uint8))
                tum_wins = tum_wins & (~prot)
        else:
            raise ValueError(f"Unsupported conflict policy '{policy}'")

        assigned_to_tumor = int(np.count_nonzero(tum_wins))
        assigned_to_oar = int(total_overlap - assigned_to_tumor)
        if assigned_to_tumor > 0:
            ov_idx = np.flatnonzero(overlap_mask)
            unified.ravel()[ov_idx[tum_wins]] = t_id

    vv = float(np.prod(voxel_spacing_mm)) if voxel_spacing_mm is not None else None
    report: Dict[str, Any] = {
        "policy": policy,
        "tumor_threshold": float(tumor_threshold),
        "tumor_label_id": t_id,
        "protected_oar_ids": [int(i) for i in protected_oar_ids],
        "total_tumor_positive_voxels": int(np.count_nonzero(tumor_pos)),
        "final_tumor_voxels": int(np.count_nonzero(unified == t_id)),
        "total_overlap_voxels": total_overlap,
        "assigned_to_oar_voxels": assigned_to_oar,
        "assigned_to_tumor_voxels": assigned_to_tumor,
        "per_oar_overlap_voxels": per_oar_overlap,
        "overlap_volume_mm3": float(total_overlap * vv) if vv is not None else None,
    }
    return unified, report


def detect_mouse_body_bbox_3d(
    vol_ras_raw: np.ndarray,
    spacing_ras_mm: Tuple[float, float, float],
    slope: float = 1.0,
    inter: float = 0.0,
    hu_body_threshold: float = -500.0,
    margin_mm: float = 3.5,
) -> Tuple[Tuple[int, int, int, int, int, int], np.ndarray, Dict[str, Any]]:
    """Fast strided 3D mouse body bounding-box detection & cranial/caudal air-slice skipping.

    Evaluates a coarse ~0.4 mm subgrid (<2% of voxels on high-res 0.08 mm scans) with
    3D connected-component filtering so scanner cradle pins or random salt noise do not
    bloat the bounding box, then pads by `margin_mm` to guarantee protruding flank
    subcutaneous tumors are completely retained.
    """
    nx, ny, nz = vol_ras_raw.shape
    # Target ~0.4 mm coarse stride along each axis
    sx = max(1, int(round(0.40 / max(spacing_ras_mm[0], 1e-4))))
    sy = max(1, int(round(0.40 / max(spacing_ras_mm[1], 1e-4))))
    sz = max(1, int(round(0.40 / max(spacing_ras_mm[2], 1e-4))))

    sub = vol_ras_raw[::sx, ::sy, ::sz]
    # Check whether scan uses calibrated HU (outer border air < -350 HU) or uncalibrated units
    border_samples = np.concatenate([
        sub[0, :, :].ravel(),
        sub[-1, :, :].ravel(),
        sub[:, 0, :].ravel(),
        sub[:, -1, :].ravel(),
    ])
    border_hu_p10 = float(np.percentile(border_samples, 10.0)) * slope + inter

    if border_hu_p10 < -350.0:
        raw_thresh = (hu_body_threshold - inter) / (slope if slope != 0.0 else 1.0)
        fg_coarse = sub > raw_thresh
        threshold_mode = "calibrated_hu"
    else:
        # Uncalibrated intensity fallback: use Otsu-like percentile midpoint if dynamic range exists
        p05 = float(np.percentile(sub, 5.0))
        p98 = float(np.percentile(sub, 98.0))
        if p98 - p05 > 1e-3:
            raw_thresh = p05 + 0.20 * (p98 - p05)
            fg_coarse = sub > raw_thresh
            threshold_mode = "uncalibrated_adaptive"
        else:
            return (0, nx, 0, ny, 0, nz), np.ones(nz, dtype=bool), {"mode": "uniform_full_volume"}

    if not np.any(fg_coarse):
        return (0, nx, 0, ny, 0, nz), np.ones(nz, dtype=bool), {"mode": "empty_fallback_full_volume"}

    # Connected-component filter on coarse grid: keep main mouse body + nearby tissue (>= 5% of largest CC)
    labeled, n_cc = cc_label(fg_coarse, structure=generate_binary_structure(3, 2))
    if n_cc > 1:
        counts = np.bincount(labeled.ravel())[1:]
        max_c = int(np.max(counts))
        # Keep components with at least 4% of main body volume (filters isolated bed pins/noise)
        keep_ids = np.flatnonzero(counts >= max(8, int(0.04 * max_c))) + 1
        fg_coarse = np.isin(labeled, keep_ids)

    xs = np.flatnonzero(fg_coarse.any(axis=(1, 2)))
    ys = np.flatnonzero(fg_coarse.any(axis=(0, 2)))
    zs = np.flatnonzero(fg_coarse.any(axis=(0, 1)))
    if xs.size == 0 or ys.size == 0 or zs.size == 0:
        return (0, nx, 0, ny, 0, nz), np.ones(nz, dtype=bool), {"mode": "post_cc_fallback"}

    pad_x = int(math.ceil(margin_mm / max(spacing_ras_mm[0], 1e-4)))
    pad_y = int(math.ceil(margin_mm / max(spacing_ras_mm[1], 1e-4)))
    pad_z = int(math.ceil(margin_mm / max(spacing_ras_mm[2], 1e-4)))

    x0 = max(0, int(xs[0] * sx) - pad_x)
    x1 = min(nx, int((xs[-1] + 1) * sx) + pad_x)
    y0 = max(0, int(ys[0] * sy) - pad_y)
    y1 = min(ny, int((ys[-1] + 1) * sy) + pad_y)
    z0 = max(0, int(zs[0] * sz) - pad_z)
    z1 = min(nz, int((zs[-1] + 1) * sz) + pad_z)

    active_z = np.zeros(nz, dtype=bool)
    active_z[z0:z1] = True

    orig_vox = nx * ny * nz
    crop_vox = (x1 - x0) * (y1 - y0) * (z1 - z0)
    info = {
        "mode": threshold_mode,
        "bbox_ras": [x0, x1, y0, y1, z0, z1],
        "cropped_shape_ras": [x1 - x0, y1 - y0, z1 - z0],
        "voxel_reduction_ratio": float(orig_vox) / max(crop_vox, 1),
        "skipped_axial_slices": int(nz - (z1 - z0)),
    }
    return (x0, x1, y0, y1, z0, z1), active_z, info


def _build_1d_resample_matrix(d_in: int, d_out: int) -> np.ndarray:
    """Build exact 1D resampling matrix `W` of shape `(d_out, d_in)`.

    - Downsampling (`d_in / d_out > 1.25`): exact 1D fractional box/integral average over
      `[j * scale, (j + 1) * scale]`, preventing Nyquist aliasing of quantum mottle on
      high-resolution (e.g., 0.08 mm -> 0.20 mm) micro-CT scans while preserving exact
      voxel-center alignment `(j + 0.5) * scale - 0.5`.
    - Near-unity / upsampling (`d_in / d_out <= 1.25`): voxel-center-aligned linear
      interpolation `(j + 0.5) * scale - 0.5` clamped to `[0, d_in - 1]`.
    """
    W = np.zeros((d_out, d_in), dtype=np.float32)
    scale = d_in / float(d_out)
    if scale > 1.25:
        a = np.arange(d_out, dtype=np.float64)[:, None] * scale
        b = np.minimum(float(d_in), a + scale)
        idx = np.arange(d_in, dtype=np.float64)[None, :]
        ov = np.maximum(0.0, np.minimum(b, idx + 1.0) - np.maximum(a, idx)) / scale
        W[:] = ov.astype(np.float32)
    else:
        pos = np.clip(
            (np.arange(d_out, dtype=np.float64) + 0.5) * scale - 0.5,
            0.0,
            max(0.0, d_in - 1.0),
        )
        i0 = np.minimum(np.floor(pos).astype(np.int32), max(0, d_in - 1))
        i1 = np.minimum(i0 + 1, max(0, d_in - 1))
        w1 = (pos - i0).astype(np.float32)
        rows = np.arange(d_out, dtype=np.int32)
        W[rows, i0] += 1.0 - w1
        W[rows, i1] += w1
    return W


def _resample_trilinear_separable(
    vol: np.ndarray,
    out_shape: Tuple[int, int, int],
    slope: float = 1.0,
    inter: float = 0.0,
) -> np.ndarray:
    """Fast BLAS-accelerated separable 3D resampler to float32 with Nyquist anti-aliasing.

    Uses exact 1D fractional box-integral averaging `[j * scale, (j + 1) * scale]` on any
    axis decimated by `> 1.25x` (matching `prepare_dataset.py` SNR on 0.08 mm scans) and
    voxel-center-aligned linear interpolation otherwise.
    """
    in_shape = vol.shape
    if in_shape == out_shape:
        out = vol.astype(np.float32, copy=True)
        if slope != 1.0:
            out *= np.float32(slope)
        if inter != 0.0:
            out += np.float32(inter)
        return out

    # Transpose Fortran-strided (including cropped/flipped NIfTI views) so innermost axis is contiguous
    use_f_transpose = bool(vol.ndim == 3 and abs(vol.strides[0]) < abs(vol.strides[2]))
    work_vol = vol.T if use_f_transpose else vol
    work_out = (out_shape[2], out_shape[1], out_shape[0]) if use_f_transpose else out_shape

    cur = np.ascontiguousarray(work_vol, dtype=np.float32)
    d0, d1, d2 = cur.shape
    o0, o1, o2 = work_out

    # Order axes so downsampling axes execute before upsampling axes to minimize FLOPs
    axes_order = sorted(range(3), key=lambda a: work_out[a] / max(cur.shape[a], 1))
    for ax in axes_order:
        if ax == 0 and cur.shape[0] != o0:
            W0 = _build_1d_resample_matrix(cur.shape[0], o0)
            cur = (W0 @ cur.reshape(cur.shape[0], cur.shape[1] * cur.shape[2])).reshape(
                o0, cur.shape[1], cur.shape[2]
            )
        elif ax == 1 and cur.shape[1] != o1:
            W1 = _build_1d_resample_matrix(cur.shape[1], o1)
            cur = np.matmul(W1, cur)
        elif ax == 2 and cur.shape[2] != o2:
            W2T = np.ascontiguousarray(_build_1d_resample_matrix(cur.shape[2], o2).T)
            cur = (cur.reshape(cur.shape[0] * cur.shape[1], cur.shape[2]) @ W2T).reshape(
                cur.shape[0], cur.shape[1], o2
            )

    if slope != 1.0:
        cur *= np.float32(slope)
    if inter != 0.0:
        cur += np.float32(inter)
    return cur.T if use_f_transpose else cur


_AXCODE_TO_AXIS: Dict[str, int] = {"R": 0, "L": 0, "A": 1, "P": 1, "S": 2, "I": 2}


def parse_axcodes_override(axcodes: str) -> Tuple[str, str, str]:
    """Validate and normalize a 3-letter NIfTI input axis orientation code (e.g. 'RAS', 'LPS', 'ALI')."""
    code = str(axcodes).strip().upper()
    if len(code) != 3 or any(ch not in _AXCODE_TO_AXIS for ch in code):
        raise ValueError(
            f"Invalid input_axcodes '{axcodes}'. Expected 3 letters from (R/L, A/P, S/I), e.g. 'RAS', 'LPS', 'ALI'."
        )
    axes_seen = {_AXCODE_TO_AXIS[ch] for ch in code}
    if len(axes_seen) != 3:
        raise ValueError(
            f"Invalid input_axcodes '{axcodes}': all 3 anatomical axes (R/L, A/P, S/I) must appear exactly once."
        )
    return (code[0], code[1], code[2])


def _apply_pose_transform_3d(
    arr: np.ndarray,
    perm: Tuple[int, int, int] = (0, 1, 2),
    k_rot90: int = 0,
    z_flip: bool = False,
) -> np.ndarray:
    """Apply zero-copy 3D axis permutation, axial 90-deg rotation, and S-I flip."""
    out = np.transpose(arr, perm) if perm != (0, 1, 2) else arr
    k = int(k_rot90) % 4
    if k != 0:
        out = np.rot90(out, k=k, axes=(0, 1))
    if z_flip:
        out = np.flip(out, axis=2)
    return out


def _invert_pose_transform_3d(
    arr: np.ndarray,
    perm: Tuple[int, int, int] = (0, 1, 2),
    k_rot90: int = 0,
    z_flip: bool = False,
) -> np.ndarray:
    """Exact zero-copy inverse of `_apply_pose_transform_3d`."""
    out = np.flip(arr, axis=2) if z_flip else arr
    k = int(k_rot90) % 4
    if k != 0:
        out = np.rot90(out, k=(-k) % 4, axes=(0, 1))
    if perm != (0, 1, 2):
        inv_perm = tuple(int(i) for i in np.argsort(perm))
        out = np.transpose(out, inv_perm)
    return out


def _transform_spacing_3d(
    spacing_mm: Tuple[float, float, float],
    perm: Tuple[int, int, int] = (0, 1, 2),
    k_rot90: int = 0,
) -> Tuple[float, float, float]:
    """Permute physical voxel spacing (mm) to match `_apply_pose_transform_3d`."""
    sp = (float(spacing_mm[perm[0]]), float(spacing_mm[perm[1]]), float(spacing_mm[perm[2]]))
    if (int(k_rot90) % 2) == 1:
        return (sp[1], sp[0], sp[2])
    return sp


def _fill_holes_2d_xy(mask_3d: np.ndarray) -> np.ndarray:
    """Fill all 2D axial XY cavities across all Z slices simultaneously via one planar C `cc_label` call."""
    inv = ~mask_3d
    st = np.zeros((3, 3, 3), dtype=bool)
    st[1, 1, 1] = True
    st[0, 1, 1] = st[2, 1, 1] = st[1, 0, 1] = st[1, 2, 1] = True
    lbl, ncc = cc_label(inv, structure=st)
    if ncc == 0:
        return mask_3d.copy()
    border_ids = np.unique(
        np.concatenate([
            lbl[0, :, :].ravel(),
            lbl[-1, :, :].ravel(),
            lbl[:, 0, :].ravel(),
            lbl[:, -1, :].ravel(),
        ])
    )
    ext_lut = np.zeros(ncc + 1, dtype=bool)
    ext_lut[border_ids] = True
    return ~(ext_lut[lbl] & inv)


def _fill_holes_3d(mask_3d: np.ndarray) -> np.ndarray:
    """Fill all 3D enclosed interior cavities via one 6-connected exterior air `cc_label` call."""
    inv = ~mask_3d
    lbl, ncc = cc_label(inv, structure=generate_binary_structure(3, 1))
    if ncc == 0:
        return mask_3d.copy()
    border_ids = np.unique(
        np.concatenate([
            lbl[0, :, :].ravel(),
            lbl[-1, :, :].ravel(),
            lbl[:, 0, :].ravel(),
            lbl[:, -1, :].ravel(),
            lbl[:, :, 0].ravel(),
            lbl[:, :, -1].ravel(),
        ])
    )
    ext_lut = np.zeros(ncc + 1, dtype=bool)
    ext_lut[border_ids] = True
    return ~(ext_lut[lbl] & inv)


def estimate_canonical_mouse_pose_hu(
    vol_ras_raw: np.ndarray,
    spacing_ras_mm: Tuple[float, float, float],
    slope: float = 1.0,
    inter: float = 0.0,
) -> Dict[str, Any]:
    """Estimate canonical prone mouse RAS orientation from coarse CT HU physics before neural inference.

    Canonical mouse RAS convention across whole-body micro-CT cohorts:
      - Long cranial-caudal body axis along `Z`, with enclosed aerated thoracic lungs (`[-880, -220] HU`)
        superior (`+Z`) to solid abdominal viscera (`-Z`).
      - Dorsal vertebral column (`bone`) along posterior `-Y` and ventral viscera / heart along anterior `+Y`.
    """
    t0 = time.perf_counter()
    sx = max(1, int(round(0.65 / max(spacing_ras_mm[0], 1e-4))))
    sy = max(1, int(round(0.65 / max(spacing_ras_mm[1], 1e-4))))
    sz = max(1, int(round(0.65 / max(spacing_ras_mm[2], 1e-4))))
    sub = np.asarray(vol_ras_raw[::sx, ::sy, ::sz], dtype=np.float32)
    if slope != 1.0:
        sub = sub * np.float32(slope)
    if inter != 0.0:
        sub = sub + np.float32(inter)
    sp = (spacing_ras_mm[0] * sx, spacing_ras_mm[1] * sy, spacing_ras_mm[2] * sz)

    border = np.concatenate([
        sub[0, :, :].ravel(),
        sub[-1, :, :].ravel(),
        sub[:, 0, :].ravel(),
        sub[:, -1, :].ravel(),
    ])
    border_p10 = float(np.percentile(border, 10.0)) if border.size > 0 else -1000.0
    if border_p10 >= -350.0:
        p05, p995 = np.percentile(sub, [5.0, 99.5])
        if p995 - p05 > 1e-3:
            sub = -1000.0 + (sub - float(p05)) * (2800.0 / float(p995 - p05))
            border_p10 = -1000.0

    # 1. Detect if mouse long axis is transposed into X or Y instead of Z
    fg_rough = sub > -400.0
    if fg_rough.shape[0] > 2 and fg_rough.shape[1] > 2:
        fg_rough[0, :, :] = False
        fg_rough[-1, :, :] = False
        fg_rough[:, 0, :] = False
        fg_rough[:, -1, :] = False
    spans_mm: List[float] = []
    for ax in range(3):
        other = tuple(i for i in range(3) if i != ax)
        idx = np.flatnonzero(fg_rough.any(axis=other))
        span = float((idx[-1] - idx[0] + 1) * sp[ax]) if idx.size > 0 else float(sub.shape[ax] * sp[ax])
        spans_mm.append(span)

    max_ax = int(np.argmax(spans_mm))
    perm: Tuple[int, int, int]
    if max_ax != 2 and spans_mm[max_ax] > max(20.0, 1.45 * spans_mm[2]):
        perm = (1, 2, 0) if max_ax == 0 else (0, 2, 1)
        sub = np.transpose(sub, perm).copy()
        sp = (sp[perm[0]], sp[perm[1]], sp[perm[2]])
    else:
        perm = (0, 1, 2)

    # 2. Strip exterior cradle on solid tissue (> -350 HU) BEFORE 2D cavity filling
    fg_solid = sub > -350.0
    if fg_solid.shape[0] > 2 and fg_solid.shape[1] > 2:
        fg_solid[0, :, :] = False
        fg_solid[-1, :, :] = False
        fg_solid[:, 0, :] = False
        fg_solid[:, -1, :] = False

    edt_solid = distance_transform_edt(fg_solid, sampling=sp)
    core = edt_solid >= 1.3
    if not np.any(core):
        core = fg_solid
    lbl_s, n_s = cc_label(core, structure=generate_binary_structure(3, 2))
    if n_s > 1:
        cnt_s = np.bincount(lbl_s.ravel())[1:]
        core = lbl_s == (int(np.argmax(cnt_s)) + 1)
    dist_from_core = distance_transform_edt(~core, sampling=sp)
    mouse_solid = (dist_from_core <= 1.6) & fg_solid

    mouse_enclosed = _fill_holes_2d_xy(mouse_solid)
    enclosed_cavities = mouse_enclosed & (~mouse_solid)

    # 3. Cranial-caudal polarity (z_flip): enclosed aerated thoracic lung cavity (+Z) vs deep solid abdomen (-Z)
    lung_cand = enclosed_cavities & (sub >= -880.0) & (sub <= -220.0)
    lbl_l, n_l = cc_label(lung_cand, structure=generate_binary_structure(3, 2))
    if n_l > 0:
        c_l = np.bincount(lbl_l.ravel())[1:]
        keep_l = np.flatnonzero(c_l >= 0.35 * c_l.max()) + 1
        lung_main = np.isin(lbl_l, keep_l)
    else:
        lung_main = lung_cand

    sub_vox_vol = float(sp[0] * sp[1] * sp[2])
    if float(lung_main.sum()) * sub_vox_vol < 85.0 and border_p10 < -860.0:
        # Fallback if a thin intercostal gap prevented 2D closure on clean-air calibrated scans
        fg_env = (sub > -830.0) & (dist_from_core <= 4.0)
        edt_env = distance_transform_edt(fg_env, sampling=sp)
        lung_fb = (edt_env >= 1.6) & (sub >= -820.0) & (sub <= -220.0)
        lbl_fb, n_fb = cc_label(lung_fb, structure=generate_binary_structure(3, 2))
        if n_fb > 0:
            c_fb = np.bincount(lbl_fb.ravel())[1:]
            lung_fb = np.isin(lbl_fb, np.flatnonzero(c_fb >= 0.35 * c_fb.max()) + 1)
        if float(lung_fb.sum()) * sub_vox_vol >= 85.0:
            lung_main = lung_fb

    solid_abd = mouse_solid & (sub > -150.0) & (sub < 700.0)
    edt_abd = distance_transform_edt(solid_abd, sampling=sp)
    abd_w_z = np.sum(np.maximum(0.0, edt_abd - 1.4) ** 2, axis=(0, 1))
    if float(abd_w_z.sum()) <= 0.0:
        abd_w_z = solid_abd.sum(axis=(0, 1)).astype(np.float64)
    lung_w_z = lung_main.sum(axis=(0, 1)).astype(np.float64)

    z_mm = np.arange(sub.shape[2], dtype=np.float64) * sp[2]
    if lung_w_z.sum() >= 4 and abd_w_z.sum() > 0:
        z_lung = float((lung_w_z * z_mm).sum() / lung_w_z.sum())
        z_abd = float((abd_w_z * z_mm).sum() / abd_w_z.sum())
        dz_mm = z_lung - z_abd
        z_flip = bool(dz_mm < -1.5)
    else:
        dz_mm = 0.0
        z_flip = False

    # 4. Axial rotation k_rot90 in {0, 1, 2, 3}: vertebral spine (-Y) vs visceral soft tissue (+Y)
    sub_z = np.flip(sub, axis=2) if z_flip else sub
    enc_z = np.flip(mouse_enclosed, axis=2) if z_flip else mouse_enclosed
    zs = np.flatnonzero(enc_z.any(axis=(0, 1)))
    z_lo, z_hi = (int(zs[0]), int(zs[-1]) + 1) if zs.size > 0 else (0, sub_z.shape[2])
    z_span = max(1, z_hi - z_lo)
    # Upper-abdomen + thorax [0.34, 0.80] avoids caudal pelvic bladder contrast while retaining T/L spine
    z0 = z_lo + int(0.34 * z_span)
    z1 = z_lo + max(z0 - z_lo + 1, int(0.80 * z_span))

    trunk_mask = enc_z[:, :, z0:z1]
    trunk_hu = sub_z[:, :, z0:z1]
    edt_enc = distance_transform_edt(trunk_mask, sampling=sp)
    vals = trunk_hu[trunk_mask]
    if vals.size > 40:
        p975 = float(np.percentile(vals, 97.5))
        bone_th = (
            float(np.clip(p975, 650.0, 1150.0))
            if float(np.max(vals)) >= 800.0
            else float(np.clip(p975, 300.0, 750.0))
        )
    else:
        bone_th = 350.0

    # Dorsal spine sits within ~4.2 mm of dorsal skin; restricting peripheral depth excludes deep stomach chow
    dorsal_band = trunk_mask & ((edt_enc <= 4.2) if np.any(edt_enc > 4.2) else trunk_mask)
    bone_cand = dorsal_band & (trunk_hu >= bone_th)
    if not np.any(bone_cand):
        bone_cand = trunk_mask & (trunk_hu >= 300.0)
    bone_freq_xy = np.mean(bone_cand, axis=2)
    soft_freq_xy = np.mean(trunk_mask & (trunk_hu >= -200.0) & (trunk_hu < bone_th), axis=2)

    scores_mm: Dict[int, float] = {}
    best_k = 0
    best_score = -1e9
    for k in (0, 1, 2, 3):
        bf = np.rot90(bone_freq_xy, k=k, axes=(0, 1))
        sf = np.rot90(soft_freq_xy, k=k, axes=(0, 1))
        sp_y = sp[0] if (k % 2 == 1) else sp[1]
        w_b = bf * bf
        if w_b.sum() > 0 and sf.sum() > 0:
            ys = np.arange(bf.shape[1], dtype=np.float64) * sp_y
            dy = float((sf.sum(axis=0) * ys).sum() / sf.sum() - (w_b.sum(axis=0) * ys).sum() / w_b.sum())
        else:
            dy = 0.0
        scores_mm[k] = round(dy, 3)
        if dy > best_score:
            best_score = dy
            best_k = k

    # Preserve canonical k=0 under mild (<40 deg) roll tilt inside cylindrical holders
    if scores_mm[0] >= 0.45 and scores_mm[0] >= 0.50 * best_score:
        best_k = 0

    return {
        "perm": perm,
        "k_rot90": int(best_k),
        "z_flip": bool(z_flip),
        "is_identity": bool(perm == (0, 1, 2) and best_k == 0 and not z_flip),
        "coarse_thorax_minus_abdomen_z_mm": round(float(dz_mm), 3),
        "coarse_dv_scores_mm": scores_mm,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def compute_orientation_qc(
    unified_res_ras: np.ndarray,
    hu_qc_sub: np.ndarray,
    res_spacing_mm: Tuple[float, float, float],
    *,
    orientation_mode: str = "header",
    input_axcodes_effective: Tuple[str, str, str] = ("R", "A", "S"),
    input_axcodes_override: Optional[str] = None,
    auto_pose_applied: Optional[Dict[str, Any]] = None,
    two_pass_fallback_triggered: bool = False,
) -> Dict[str, Any]:
    """Sub-3ms post-inference anatomical orientation quality control on RAS centroids.

    Verifies:
      (a) Cranial-caudal: `lung`/`heart` (`2, 3`) Z-centroid is superior (`+Z`) to
          `liver`/`kidney`/`bladder` (`4, 6, 1`) Z-centroid.
      (b) Dorsal-ventral / axial-90: vertebral `bone` (`10`) / `>300 HU` spine XY-centroid
          is posterior (`-Y`) to visceral soft-tissue / `heart` (`3`) XY-centroid.
    """
    t0 = time.perf_counter()
    st = 4 if min(unified_res_ras.shape) >= 32 else 2
    seg_sub = np.ascontiguousarray(unified_res_ras[::st, ::st, ::st])
    sx2, sy2, sz2 = seg_sub.shape
    sp_sub = (res_spacing_mm[0] * st, res_spacing_mm[1] * st, res_spacing_mm[2] * st)
    sub_vox_vol = float(sp_sub[0] * sp_sub[1] * sp_sub[2])

    flat_lbl = seg_sub.ravel()
    fg_idx = np.flatnonzero(flat_lbl > 0)
    max_cid = 12
    cnts = np.zeros(max_cid + 1, dtype=np.int64)
    sum_x = np.zeros(max_cid + 1, dtype=np.float64)
    sum_y = np.zeros(max_cid + 1, dtype=np.float64)
    sum_z = np.zeros(max_cid + 1, dtype=np.float64)

    if fg_idx.size > 0:
        fg_cids = flat_lbl[fg_idx].astype(np.int32)
        max_cid = max(12, int(fg_cids.max()))
        iz = (fg_idx % sz2).astype(np.float64)
        tmp = fg_idx // sz2
        iy = (tmp % sy2).astype(np.float64)
        ix = (tmp // sy2).astype(np.float64)
        cnts = np.bincount(fg_cids, minlength=max_cid + 1)
        sum_x = np.bincount(fg_cids, weights=ix, minlength=max_cid + 1)
        sum_y = np.bincount(fg_cids, weights=iy, minlength=max_cid + 1)
        sum_z = np.bincount(fg_cids, weights=iz, minlength=max_cid + 1)

    organ_centroids_ras_norm: Dict[str, List[float]] = {}
    for cid, cname in DEFAULT_OAR_CLASS_NAMES.items():
        if cid == 0 or cid >= cnts.size or cnts[cid] <= 0:
            continue
        c_n = float(cnts[cid])
        organ_centroids_ras_norm[cname] = [
            round(float(sum_x[cid] / c_n) / max(sx2, 1), 4),
            round(float(sum_y[cid] / c_n) / max(sy2, 1), 4),
            round(float(sum_z[cid] / c_n) / max(sz2, 1), 4),
        ]
    if 12 < cnts.size and cnts[12] > 0:
        c12 = float(cnts[12])
        organ_centroids_ras_norm["subcutaneous_tumor"] = [
            round(float(sum_x[12] / c12) / max(sx2, 1), 4),
            round(float(sum_y[12] / c12) / max(sy2, 1), 4),
            round(float(sum_z[12] / c12) / max(sz2, 1), 4),
        ]

    # Match hu_qc_sub stride if caller passed a finer or coarser subgrid
    if hu_qc_sub.shape == unified_res_ras.shape:
        hu_s = hu_qc_sub[::st, ::st, ::st]
    elif hu_qc_sub.shape == seg_sub.shape:
        hu_s = hu_qc_sub
    else:
        hu_s = np.empty((0, 0, 0), dtype=np.float32)

    # (a) Cranial-caudal Z-centroid check
    cran_ids = (2, 3) if (cnts[2] + cnts[3]) >= 2 else (2, 3, 9)
    caud_ids = (4, 6, 1) if (cnts[4] + cnts[6] + cnts[1]) >= 2 else (1, 4, 5, 6, 7, 8, 11)
    n_cran = int(sum(cnts[c] for c in cran_ids if c < cnts.size))
    n_caud = int(sum(cnts[c] for c in caud_ids if c < cnts.size))
    cran_vol_mm3 = float(n_cran * sub_vox_vol)
    caud_vol_mm3 = float(n_caud * sub_vox_vol)

    cranial_caudal_evaluable = False
    neural_cc_confident = False
    dz_mm: Optional[float] = None
    cranial_caudal_ok = True
    suggested_z_flip = False

    if n_cran >= 2 and n_caud >= 2:
        z_cran_mm = float(sum(sum_z[c] for c in cran_ids if c < cnts.size) / n_cran) * sp_sub[2]
        z_caud_mm = float(sum(sum_z[c] for c in caud_ids if c < cnts.size) / n_caud) * sp_sub[2]
        dz_mm = round(z_cran_mm - z_caud_mm, 3)
        cranial_caudal_evaluable = True
        neural_cc_confident = bool(cran_vol_mm3 >= 25.0 and caud_vol_mm3 >= 40.0)
        if dz_mm <= 0.0:
            cranial_caudal_ok = False
            suggested_z_flip = True
    elif hu_s.size > 0:
        lung_hu = (hu_s >= -850.0) & (hu_s <= -250.0)
        soft_hu = (hu_s >= -50.0) & (hu_s <= 280.0)
        nl_hu = int(lung_hu.sum())
        ns_hu = int(soft_hu.sum())
        if nl_hu >= 4 and ns_hu >= 8:
            z_coords = np.arange(hu_s.shape[2], dtype=np.float64) * sp_sub[2]
            zl = float((lung_hu.sum(axis=(0, 1)) * z_coords).sum() / nl_hu)
            zs_a = float((soft_hu.sum(axis=(0, 1)) * z_coords).sum() / ns_hu)
            dz_mm = round(zl - zs_a, 3)
            cranial_caudal_evaluable = True
            if dz_mm < -1.0:
                cranial_caudal_ok = False
                suggested_z_flip = True

    # (b) Dorsal-ventral & axial-90 XY-centroid check (spine/bone vs heart/soft-tissue)
    dorsal_xy_parts: List[Tuple[float, float, float]] = []
    if cnts[10] >= 2:
        dorsal_xy_parts.append((
            0.55,
            float(sum_x[10] / cnts[10]) * sp_sub[0],
            float(sum_y[10] / cnts[10]) * sp_sub[1],
        ))
    if cnts[6] >= 2:
        dorsal_xy_parts.append((
            0.35,
            float(sum_x[6] / cnts[6]) * sp_sub[0],
            float(sum_y[6] / cnts[6]) * sp_sub[1],
        ))

    if hu_s.shape == seg_sub.shape and hu_s.size > 0:
        z_lo2 = int(0.25 * sz2)
        z_hi2 = max(z_lo2 + 1, int(0.80 * sz2))
        spine_hu_mask = (
            (hu_s[:, :, z_lo2:z_hi2] > 300.0)
            & (seg_sub[:, :, z_lo2:z_hi2] != 1)
            & (seg_sub[:, :, z_lo2:z_hi2] != 8)
        )
        n_sp_hu = int(spine_hu_mask.sum())
        if n_sp_hu >= 2:
            mx_sp = spine_hu_mask.sum(axis=(1, 2)).astype(np.float64)
            my_sp = spine_hu_mask.sum(axis=(0, 2)).astype(np.float64)
            w_hu = 0.35 if dorsal_xy_parts else 1.0
            dorsal_xy_parts.append((
                w_hu,
                float((mx_sp * np.arange(sx2, dtype=np.float64)).sum() / n_sp_hu) * sp_sub[0],
                float((my_sp * np.arange(sy2, dtype=np.float64)).sum() / n_sp_hu) * sp_sub[1],
            ))

    ventral_xy_parts: List[Tuple[float, float, float]] = []
    if cnts[3] >= 2:
        ventral_xy_parts.append((
            0.60,
            float(sum_x[3] / cnts[3]) * sp_sub[0],
            float(sum_y[3] / cnts[3]) * sp_sub[1],
        ))
    visc_ids = (1, 3, 4, 5, 8)
    n_visc = int(sum(cnts[c] for c in visc_ids if c < cnts.size))
    if n_visc >= 3:
        ventral_xy_parts.append((
            0.40 if cnts[3] >= 2 else 1.0,
            float(sum(sum_x[c] for c in visc_ids if c < cnts.size) / n_visc) * sp_sub[0],
            float(sum(sum_y[c] for c in visc_ids if c < cnts.size) / n_visc) * sp_sub[1],
        ))
    elif hu_s.shape == seg_sub.shape and hu_s.size > 0:
        soft_m = (hu_s >= -150.0) & (hu_s <= 300.0)
        n_sm = int(soft_m.sum())
        if n_sm >= 6:
            mx_sm = soft_m.sum(axis=(1, 2)).astype(np.float64)
            my_sm = soft_m.sum(axis=(0, 2)).astype(np.float64)
            ventral_xy_parts.append((
                0.40 if ventral_xy_parts else 1.0,
                float((mx_sm * np.arange(sx2, dtype=np.float64)).sum() / n_sm) * sp_sub[0],
                float((my_sm * np.arange(sy2, dtype=np.float64)).sum() / n_sm) * sp_sub[1],
            ))

    dorsal_ventral_evaluable = bool(dorsal_xy_parts and ventral_xy_parts)
    neural_dv_confident = bool((cnts[10] + cnts[6]) * sub_vox_vol >= 25.0 and (cnts[3] + n_visc) * sub_vox_vol >= 35.0)
    ventral_minus_spine_xy_mm: Optional[List[float]] = None
    dorsal_ventral_ok = True
    suggested_k_rot90 = 0

    if dorsal_ventral_evaluable:
        wd = sum(p[0] for p in dorsal_xy_parts)
        dx_d = sum(p[0] * p[1] for p in dorsal_xy_parts) / wd
        dy_d = sum(p[0] * p[2] for p in dorsal_xy_parts) / wd
        wv = sum(p[0] for p in ventral_xy_parts)
        vx_v = sum(p[0] * p[1] for p in ventral_xy_parts) / wv
        vy_v = sum(p[0] * p[2] for p in ventral_xy_parts) / wv
        dx_mm = float(vx_v - dx_d)
        dy_mm = float(vy_v - dy_d)
        ventral_minus_spine_xy_mm = [round(dx_mm, 3), round(dy_mm, 3)]

        if dy_mm < -0.6 and abs(dy_mm) >= 0.75 * abs(dx_mm):
            dorsal_ventral_ok = False
            suggested_k_rot90 = 2
        elif abs(dx_mm) > 1.2 and abs(dx_mm) > 1.40 * max(0.0, dy_mm):
            dorsal_ventral_ok = False
            suggested_k_rot90 = 1 if dx_mm > 0.0 else 3

    warnings: List[str] = []
    if not cranial_caudal_ok and dz_mm is not None:
        warnings.append(
            f"Cranial-caudal S-I inversion detected in RAS: lung/heart Z-centroid is inferior to "
            f"liver/kidney/bladder Z-centroid ({dz_mm:+.2f} mm). Mouse appears tail-first; "
            f"use --orientation-mode auto or --input-axcodes."
        )
    if not dorsal_ventral_ok and ventral_minus_spine_xy_mm is not None:
        dx_w, dy_w = ventral_minus_spine_xy_mm
        if suggested_k_rot90 == 2:
            warnings.append(
                f"Dorsal-ventral 180-deg supine inversion detected in RAS: ventral heart/soft-tissue XY-centroid "
                f"lies posterior to spine/bone XY-centroid (dXY=[{dx_w:+.2f}, {dy_w:+.2f}] mm). "
                f"Use --orientation-mode auto or --input-axcodes."
            )
        else:
            warnings.append(
                f"Axial 90-deg lateral rotation detected in RAS: ventral-minus-spine vector points laterally "
                f"(dXY=[{dx_w:+.2f}, {dy_w:+.2f}] mm, suggested rot90 k={suggested_k_rot90}). "
                f"Use --orientation-mode auto or --input-axcodes."
            )

    plausible = bool(cranial_caudal_ok and dorsal_ventral_ok)
    return {
        "plausible": plausible,
        "cranial_caudal_ok": cranial_caudal_ok,
        "dorsal_ventral_ok": dorsal_ventral_ok,
        "cranial_caudal_evaluable": cranial_caudal_evaluable,
        "dorsal_ventral_evaluable": dorsal_ventral_evaluable,
        "neural_confident": bool(neural_cc_confident or neural_dv_confident),
        "cranial_minus_caudal_z_mm": dz_mm,
        "ventral_minus_spine_xy_mm": ventral_minus_spine_xy_mm,
        "suggested_k_rot90": int(suggested_k_rot90),
        "suggested_z_flip": bool(suggested_z_flip),
        "organ_centroids_ras_norm": organ_centroids_ras_norm,
        "orientation_mode": orientation_mode,
        "input_axcodes_effective": "".join(input_axcodes_effective),
        "input_axcodes_override": input_axcodes_override,
        "auto_reorientation_applied": auto_pose_applied,
        "two_pass_fallback_triggered": bool(two_pass_fallback_triggered),
        "warnings": warnings,
        "qc_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def hu_to_mass_density_g_cm3(
    hu_arr: np.ndarray,
    body_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Stoichiometric piecewise-linear kV micro-CT HU to mass density (g/cm^3) in [0.0012, 2.20].

    Exterior air / stripped immobilization cradle outside `body_mask` is assigned dry air
    (`0.0012 g/cm^3`). Inside `body_mask`, knots follow ICRU-44 air (-1000 HU -> 0.0012),
    adipose (-98 HU -> 0.93), water (0 HU -> 1.00), soft tissue (+100 HU -> 1.06),
    cortical bone (+2500 HU -> 1.92), and dense mineral clamp (+3300 HU -> 2.20).
    """
    air_rho = np.float32(0.0012)
    if body_mask is not None:
        out = np.full(hu_arr.shape, air_rho, dtype=np.float32)
        bmask = np.asarray(body_mask, dtype=bool)
        if not np.any(bmask):
            return out
        h = np.asarray(hu_arr[bmask], dtype=np.float32)
    else:
        h = np.asarray(hu_arr, dtype=np.float32).ravel()
        out = np.empty(hu_arr.shape, dtype=np.float32)

    r = np.empty_like(h, dtype=np.float32)
    m1 = h <= -98.0
    r[m1] = np.float32(0.0012) + (np.maximum(h[m1], np.float32(-1000.0)) + np.float32(1000.0)) * np.float32(
        (0.9300 - 0.0012) / 902.0
    )
    m2 = (h > -98.0) & (h <= 0.0)
    r[m2] = np.float32(0.9300) + (h[m2] + np.float32(98.0)) * np.float32(0.0700 / 98.0)
    m3 = (h > 0.0) & (h <= 100.0)
    r[m3] = np.float32(1.0000) + h[m3] * np.float32(0.0600 / 100.0)
    m4 = (h > 100.0) & (h <= 2500.0)
    r[m4] = np.float32(1.0600) + (h[m4] - np.float32(100.0)) * np.float32(0.8600 / 2400.0)
    m5 = h > 2500.0
    r[m5] = np.float32(1.9200) + (np.minimum(h[m5], np.float32(3300.0)) - np.float32(2500.0)) * np.float32(
        0.2800 / 800.0
    )
    np.clip(r, np.float32(0.0012), np.float32(2.2000), out=r)

    if body_mask is not None:
        out[bmask] = r
        return out
    out.ravel()[:] = r
    return out


def compute_stripped_mouse_body_mask_resampled(
    vol_res_hu: np.ndarray,
    unified_res_ras: np.ndarray,
    res_spacing_mm: Tuple[float, float, float],
    *,
    is_calibrated_hu: bool = True,
    open_radius_mm: float = 1.15,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate immobilization-stripped mouse `Body` mask on ~0.20 mm resampled crop grid.

    Combines Z-extruded uniform plastic cradle slab stripping, physical-mm 3D EDT morphological
    opening (`~1.15 mm` radius) on a ~0.40 mm decimated grid, connected-component selection
    anchored to predicted mouse anatomy + skeleton, skin-surface boundary recovery, 2D axial &
    3D cavity hole-filling (enclosing lungs/trachea/GI gas), and exact union with `(seg > 0)`.
    """
    t0 = time.perf_counter()
    if is_calibrated_hu:
        thresh = -450.0
        skin_thresh = -500.0
    else:
        p05 = float(np.percentile(vol_res_hu, 5.0))
        p98 = float(np.percentile(vol_res_hu, 98.0))
        span = max(p98 - p05, 1.0)
        thresh = p05 + 0.22 * span
        skin_thresh = p05 + 0.18 * span

    fg_raw = vol_res_hu > thresh
    anat = unified_res_ras > 0
    internal_anat = (unified_res_ras >= 1) & (unified_res_ras <= 11)

    sx = 2 if (res_spacing_mm[0] <= 0.25 and vol_res_hu.shape[0] >= 48) else 1
    sy = 2 if (res_spacing_mm[1] <= 0.25 and vol_res_hu.shape[1] >= 48) else 1
    sz = 2 if (res_spacing_mm[2] <= 0.25 and vol_res_hu.shape[2] >= 48) else 1
    sp_c = (res_spacing_mm[0] * sx, res_spacing_mm[1] * sy, res_spacing_mm[2] * sz)

    hu_c = vol_res_hu[::sx, ::sy, ::sz]
    fg_c = fg_raw[::sx, ::sy, ::sz].copy()
    anat_c = anat[::sx, ::sy, ::sz]
    int_anat_c = internal_anat[::sx, ::sy, ::sz]

    zs_act = np.flatnonzero(fg_c.any(axis=(0, 1)))
    strip_c: Optional[np.ndarray] = None
    if is_calibrated_hu and zs_act.size >= 6:
        za0, za1 = int(zs_act[0]), int(zs_act[-1]) + 1
        sub_z = hu_c[:, :, za0:za1]
        fg_z = fg_c[:, :, za0:za1]
        solid_frac = np.mean(fg_z, axis=2)
        anat_any = np.any(anat_c[:, :, za0:za1], axis=2)
        bone_any = np.any(sub_z > 300.0, axis=2)
        cnt_z = np.maximum(1, np.sum(fg_z, axis=2))
        mean_z = np.sum(np.where(fg_z, sub_z, 0.0), axis=2) / cnt_z
        var_z = np.sum(np.where(fg_z, (sub_z - mean_z[:, :, None]) ** 2, 0.0), axis=2) / cnt_z
        std_z = np.sqrt(np.maximum(0.0, var_z))

        # Stationary Z-extruded plastic cradle/bed profile: uniform plastic HU (-350..+260), zero bone, outside organs
        plastic_xy = (
            (solid_frac >= 0.45)
            & (~anat_any)
            & (~bone_any)
            & (mean_z >= -350.0)
            & (mean_z <= 260.0)
            & (std_z <= 85.0)
        )
        if np.any(plastic_xy):
            r_frac = np.mean(plastic_xy, axis=0)
            c_frac = np.mean(plastic_xy, axis=1)
            slab_xy = plastic_xy.copy()
            # Extend planar slab lines across ventral abdomen contact zone where bone is absent and HU is uniform plastic
            uniform_nonbone_xy = (
                (solid_frac >= 0.45)
                & (~bone_any)
                & (mean_z >= -350.0)
                & (mean_z <= 260.0)
                & (std_z <= 85.0)
            )
            if np.any(r_frac >= 0.18):
                slab_xy |= (r_frac >= 0.18)[None, :] & uniform_nonbone_xy
            if np.any(c_frac >= 0.18):
                slab_xy |= (c_frac >= 0.18)[:, None] & uniform_nonbone_xy

            prot = (
                (distance_transform_edt(~anat_c, sampling=sp_c) <= 1.15)
                if np.any(anat_c)
                else np.zeros_like(fg_c)
            )
            strip_c = slab_xy[:, :, None] & (~prot) & (hu_c <= 280.0)
            fg_c &= ~strip_c

    edt_fg = distance_transform_edt(fg_c, sampling=sp_c)
    eroded = edt_fg >= open_radius_mm
    lbl, ncc = cc_label(eroded, structure=generate_binary_structure(3, 2))
    keep_ids: List[int] = []
    if ncc > 0:
        ref = int_anat_c if int(int_anat_c.sum()) >= 12 else anat_c
        skel_c = hu_c > 350.0
        if np.any(ref):
            ov = np.bincount(lbl[ref], minlength=ncc + 1)[1:]
            ov_skel = np.bincount(lbl[skel_c], minlength=ncc + 1)[1:] if np.any(skel_c) else np.zeros_like(ov)
            score_cc = ov + 2 * ov_skel
            max_sc = int(score_cc.max()) if score_cc.size > 0 else 0
            if max_sc > 0:
                keep_ids = (
                    np.flatnonzero((ov >= max(4, int(0.002 * ref.sum()))) & (score_cc >= int(0.01 * max_sc))) + 1
                ).tolist()
                if not keep_ids:
                    keep_ids = [int(np.argmax(score_cc)) + 1]
        if not keep_ids:
            cnts_cc = np.bincount(lbl.ravel())[1:]
            keep_ids = [int(np.argmax(cnts_cc)) + 1]
        core_c = np.isin(lbl, keep_ids)
    else:
        core_c = anat_c.copy() if np.any(anat_c) else fg_c.copy()

    dil_c = distance_transform_edt(~core_c, sampling=sp_c) <= (open_radius_mm + 0.25)
    if strip_c is not None:
        dil_c &= ~strip_c

    ux = np.minimum(np.arange(vol_res_hu.shape[0]) // sx, dil_c.shape[0] - 1)
    uy = np.minimum(np.arange(vol_res_hu.shape[1]) // sy, dil_c.shape[1] - 1)
    uz = np.minimum(np.arange(vol_res_hu.shape[2]) // sz, dil_c.shape[2] - 1)
    dil_fine = dil_c[np.ix_(ux, uy, uz)] & (vol_res_hu > skin_thresh)

    body_res = dil_fine | anat
    body_res = _fill_holes_2d_xy(body_res)
    body_res = _fill_holes_3d(body_res)
    body_res |= anat

    meta = {
        "threshold_hu": float(thresh),
        "open_radius_mm": float(open_radius_mm),
        "plastic_slab_stripped": bool(strip_c is not None and np.any(strip_c)),
        "kept_eroded_components": len(keep_ids),
        "resampled_body_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    return body_res, meta


def generate_body_mask_and_dose_inputs(
    vol_3d: np.ndarray,
    seg_orig_3d: np.ndarray,
    orig_shape: Tuple[int, ...],
    orig_affine: np.ndarray,
    orig_header: nib.Nifti1Header,
    orig_spacing_mm: Tuple[float, float, float],
    *,
    slope: float = 1.0,
    inter: float = 0.0,
    body_orig_3d: Optional[np.ndarray] = None,
    body_mask_path: Optional[str | Path] = None,
    dose_ready_dir: Optional[str | Path] = None,
    input_path: Optional[str | Path] = None,
    save_nifti_fn: Optional[Any] = None,
    return_arrays: bool = False,
) -> Dict[str, Any]:
    """Build immobilization-stripped mouse `Body` contour and 4-tissue kV Monte Carlo dose package.

    All NIfTI outputs match the exact native input shape (3D or 5D), affine, and header with
    `slope=1.0, inter=0.0`.
    """
    t0 = time.perf_counter()
    saver = save_nifti_fn if save_nifti_fn is not None else MouseMicroCTInferenceEngine._fast_save_nifti

    ct_hu_3d = vol_3d.astype(np.float32, copy=True)
    if slope != 1.0:
        ct_hu_3d *= np.float32(slope)
    if inter != 0.0:
        ct_hu_3d += np.float32(inter)

    sx_b = max(1, int(round(0.40 / max(orig_spacing_mm[0], 1e-4))))
    sy_b = max(1, int(round(0.40 / max(orig_spacing_mm[1], 1e-4))))
    sz_b = max(1, int(round(0.40 / max(orig_spacing_mm[2], 1e-4))))
    sub_b = ct_hu_3d[::sx_b, ::sy_b, ::sz_b]
    border_samples = np.concatenate([
        sub_b[0, :, :].ravel(),
        sub_b[-1, :, :].ravel(),
        sub_b[:, 0, :].ravel(),
        sub_b[:, -1, :].ravel(),
    ])
    border_p10_hu = float(np.percentile(border_samples, 10.0)) if border_samples.size > 0 else -1000.0
    is_calibrated_hu = bool(border_p10_hu < -350.0)

    if body_orig_3d is None:
        # Standalone execution path: resample to ~0.20 mm, strip cradle, and upsample back to native grid
        r_shape = tuple(
            max(1, int(round(d * sp / 0.20))) if sp < 0.18 else int(d)
            for d, sp in zip(orig_shape[:3], orig_spacing_mm)
        )
        r_sp = tuple(
            orig_spacing_mm[i] * orig_shape[i] / max(r_shape[i], 1) for i in range(3)
        )
        ct_res = _resample_trilinear_separable(ct_hu_3d, (r_shape[0], r_shape[1], r_shape[2]))
        jx = np.clip(
            np.floor((np.arange(r_shape[0], dtype=np.float32) + 0.5) * np.float32(orig_shape[0] / max(r_shape[0], 1))).astype(np.int32),
            0,
            orig_shape[0] - 1,
        )
        jy = np.clip(
            np.floor((np.arange(r_shape[1], dtype=np.float32) + 0.5) * np.float32(orig_shape[1] / max(r_shape[1], 1))).astype(np.int32),
            0,
            orig_shape[1] - 1,
        )
        jz = np.clip(
            np.floor((np.arange(r_shape[2], dtype=np.float32) + 0.5) * np.float32(orig_shape[2] / max(r_shape[2], 1))).astype(np.int32),
            0,
            orig_shape[2] - 1,
        )
        seg_res = seg_orig_3d[np.ix_(jx, jy, jz)]
        body_res, body_algo_meta = compute_stripped_mouse_body_mask_resampled(
            ct_res,
            seg_res,
            (r_sp[0], r_sp[1], r_sp[2]),
            is_calibrated_hu=is_calibrated_hu,
        )
        kx = np.clip(
            np.floor((np.arange(orig_shape[0], dtype=np.float32) + 0.5) * np.float32(r_shape[0] / max(orig_shape[0], 1))).astype(np.int32),
            0,
            r_shape[0] - 1,
        )
        ky = np.clip(
            np.floor((np.arange(orig_shape[1], dtype=np.float32) + 0.5) * np.float32(r_shape[1] / max(orig_shape[1], 1))).astype(np.int32),
            0,
            r_shape[1] - 1,
        )
        kz = np.clip(
            np.floor((np.arange(orig_shape[2], dtype=np.float32) + 0.5) * np.float32(r_shape[2] / max(orig_shape[2], 1))).astype(np.int32),
            0,
            r_shape[2] - 1,
        )
        small_b_zyx = np.ascontiguousarray(body_res.T)
        bx = np.take(small_b_zyx, kx, axis=2)
        byx = np.take(bx, ky, axis=1)
        body_bool_3d = np.take(byx, kz, axis=0).T.copy()
        body_bool_3d |= seg_orig_3d > 0
    else:
        body_bool_3d = np.asarray(body_orig_3d, dtype=bool) | (seg_orig_3d > 0)
        body_algo_meta = {"source": "pipeline_resampled_crop"}

    def _match_ndim(arr3: np.ndarray) -> np.ndarray:
        return arr3[(Ellipsis,) + (None,) * (len(orig_shape) - 3)] if len(orig_shape) > 3 else arr3

    u8_hdr = orig_header.copy()
    u8_hdr.set_data_dtype(np.uint8)
    u8_hdr.set_slope_inter(1.0, 0.0)

    f32_hdr = orig_header.copy()
    f32_hdr.set_data_dtype(np.float32)
    f32_hdr.set_slope_inter(1.0, 0.0)

    body_u8 = body_bool_3d.astype(np.uint8)
    written_files: List[str] = []

    if body_mask_path is not None:
        bm_p = Path(body_mask_path)
        bm_p.parent.mkdir(parents=True, exist_ok=True)
        saver(nib.Nifti1Image(_match_ndim(body_u8), orig_affine, u8_hdr), bm_p)
        written_files.append(str(bm_p))

    vox_vol_mm3 = float(np.prod(orig_spacing_mm))
    fg_seg = seg_orig_3d > 0
    fg_seg_count = int(np.count_nonzero(fg_seg))
    unenclosed_organs = int(np.count_nonzero(fg_seg & (~body_bool_3d)))
    organ_inclusion_fraction = (
        float(fg_seg_count - unenclosed_organs) / float(fg_seg_count) if fg_seg_count > 0 else 1.0
    )

    solid_thresh_hu = (
        -450.0
        if is_calibrated_hu
        else float(np.percentile(sub_b, 5.0) + 0.22 * (np.percentile(sub_b, 98.0) - np.percentile(sub_b, 5.0)))
    )
    body_voxels = int(np.count_nonzero(body_bool_3d))
    stripped_ext_voxels = int(np.count_nonzero((~body_bool_3d) & (ct_hu_3d > solid_thresh_hu)))

    summary: Dict[str, Any] = {
        "schema_version": "1.0",
        "input_path": str(input_path) if input_path is not None else None,
        "input_shape": list(orig_shape),
        "voxel_spacing_mm": [float(s) for s in orig_spacing_mm],
        "voxel_volume_mm3": vox_vol_mm3,
        "hu_calibration": {
            "status": "calibrated_hu" if is_calibrated_hu else "uncalibrated_warning",
            "is_calibrated_hu": is_calibrated_hu,
            "border_air_p10_hu": round(border_p10_hu, 2),
            "note": (
                "Exterior air matches calibrated Hounsfield scale (<-350 HU)."
                if is_calibrated_hu
                else "WARNING: Exterior border intensity >= -350 HU; apply scanner kVp phantom HU calibration before Monte Carlo dose calculation."
            ),
        },
        "body_contour": {
            "body_voxels": body_voxels,
            "body_volume_mm3": round(body_voxels * vox_vol_mm3, 3),
            "stripped_exterior_solid_voxels": stripped_ext_voxels,
            "stripped_exterior_solid_volume_mm3": round(stripped_ext_voxels * vox_vol_mm3, 3),
            "organ_inclusion_fraction": round(organ_inclusion_fraction, 6),
            "unenclosed_organ_voxels": unenclosed_organs,
            "algorithm": body_algo_meta,
        },
        "written_files": written_files,
    }

    ct_hu_masked: Optional[np.ndarray] = None
    kv_mat: Optional[np.ndarray] = None
    rho_map: Optional[np.ndarray] = None

    if dose_ready_dir is not None or return_arrays:
        ct_hu_masked = np.where(body_bool_3d, ct_hu_3d, np.float32(-1000.0))

        # 4-tissue kV Monte Carlo material assignment: 0=air, 1=lung_air, 2=soft_tissue, 3=bone
        kv_mat = np.zeros(orig_shape[:3], dtype=np.uint8)
        kv_mat[body_bool_3d] = 2  # default in-body soft_tissue
        is_lung = body_bool_3d & ((seg_orig_3d == 2) | (seg_orig_3d == 9) | (ct_hu_3d < -200.0))
        kv_mat[is_lung] = 1
        is_bone = body_bool_3d & ((seg_orig_3d == 10) | (ct_hu_3d >= 350.0))
        kv_mat[is_bone] = 3

        rho_map = hu_to_mass_density_g_cm3(ct_hu_3d, body_mask=body_bool_3d)

        mat_counts = np.bincount(kv_mat.ravel(), minlength=4)
        mat_rho_sums = np.bincount(kv_mat.ravel(), weights=rho_map.ravel(), minlength=4)
        mat_hu_sums = np.bincount(kv_mat.ravel(), weights=ct_hu_masked.ravel(), minlength=4)
        kv_materials_summary: Dict[str, Any] = {}
        for mid, mdef in KV_MATERIAL_DEFINITIONS.items():
            mcnt = int(mat_counts[mid])
            kv_materials_summary[f"{mid}_{mdef['name']}"] = {
                "id": mid,
                "name": mdef["name"],
                "rule": mdef["rule"],
                "voxels": mcnt,
                "volume_mm3": round(mcnt * vox_vol_mm3, 3),
                "mean_hu": round(float(mat_hu_sums[mid] / mcnt), 2) if mcnt > 0 else None,
                "mean_mass_density_g_cm3": round(float(mat_rho_sums[mid] / mcnt), 4) if mcnt > 0 else None,
            }
        summary["kv_materials"] = kv_materials_summary
        summary["density_conversion"] = {
            "curve_name": "stoichiometric_kv_microct_piecewise_linear_v1",
            "knots_hu": [-1000.0, -98.0, 0.0, 100.0, 2500.0, 3300.0],
            "knots_g_cm3": [0.0012, 0.93, 1.0, 1.06, 1.92, 2.2],
            "exterior_air_g_cm3": 0.0012,
        }

    if dose_ready_dir is not None:
        ddir = Path(dose_ready_dir)
        ddir.mkdir(parents=True, exist_ok=True)
        p_body = ddir / "body_mask.nii.gz"
        p_ct = ddir / "ct_hu_body_masked.nii.gz"
        p_mat = ddir / "kv_material_map.nii.gz"
        p_rho = ddir / "mass_density_g_cm3.nii.gz"
        p_json = ddir / "dose_prep_summary.json"

        saver(nib.Nifti1Image(_match_ndim(body_u8), orig_affine, u8_hdr), p_body)
        assert ct_hu_masked is not None and kv_mat is not None and rho_map is not None
        saver(nib.Nifti1Image(_match_ndim(ct_hu_masked), orig_affine, f32_hdr), p_ct)
        saver(nib.Nifti1Image(_match_ndim(kv_mat), orig_affine, u8_hdr), p_mat)
        saver(nib.Nifti1Image(_match_ndim(rho_map), orig_affine, f32_hdr), p_rho)

        written_files.extend([str(p_body), str(p_ct), str(p_mat), str(p_rho), str(p_json)])
        summary["files"] = {
            "body_mask": str(p_body),
            "ct_hu_body_masked": str(p_ct),
            "kv_material_map": str(p_mat),
            "mass_density_g_cm3": str(p_rho),
            "dose_prep_summary": str(p_json),
        }
        summary["dose_prep_latency_s"] = round(time.perf_counter() - t0, 4)
        p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        summary["dose_prep_latency_s"] = round(time.perf_counter() - t0, 4)

    if return_arrays:
        summary["arrays"] = {
            "body_mask": _match_ndim(body_u8),
            "ct_hu_body_masked": _match_ndim(ct_hu_masked) if ct_hu_masked is not None else None,
            "kv_material_map": _match_ndim(kv_mat) if kv_mat is not None else None,
            "mass_density_g_cm3": _match_ndim(rho_map) if rho_map is not None else None,
        }
    return summary


class MouseMicroCTInferenceEngine:
    """Reusable pure-CPU ONNX Runtime whole-body mouse micro-CT segmentation engine."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        intra_op_threads: int = 8,
        inter_op_threads: int = 1,
        graph_opt_level: GraphOptName = "all",
        batch_size: int = 16,
        xy_resolution_scale: float = 1.0,
        z_resolution_scale: float = 1.0,
        tumor_threshold: float = 0.5,
        conflict_policy: ConflictPolicy = "protect_internal_oars",
        min_tumor_vol_mm3: float = 0.0,
        crop_margin_mm: float = 3.5,
        enable_body_crop: bool = True,
        use_iobinding: bool = False,
        orientation_mode: OrientationMode = "header",
        input_axcodes: Optional[str] = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        if orientation_mode not in ("header", "auto"):
            raise ValueError(f"Unsupported orientation_mode '{orientation_mode}'. Expected 'header' or 'auto'.")
        if input_axcodes is not None:
            parse_axcodes_override(input_axcodes)

        self.intra_op_threads = int(intra_op_threads)
        self.inter_op_threads = int(inter_op_threads)
        self.graph_opt_level = graph_opt_level
        self.batch_size = max(1, int(batch_size))
        self.xy_resolution_scale = float(xy_resolution_scale)
        self.z_resolution_scale = float(z_resolution_scale)
        self.tumor_threshold = float(tumor_threshold)
        self.conflict_policy: ConflictPolicy = conflict_policy
        self.min_tumor_vol_mm3 = float(min_tumor_vol_mm3)
        self.crop_margin_mm = float(crop_margin_mm)
        self.enable_body_crop = bool(enable_body_crop)
        self.use_iobinding = bool(use_iobinding)
        self.orientation_mode: OrientationMode = orientation_mode
        self.input_axcodes: Optional[str] = input_axcodes

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.intra_op_threads
        so.inter_op_num_threads = self.inter_op_threads
        so.execution_mode = (
            ort.ExecutionMode.ORT_PARALLEL if self.inter_op_threads > 1 else ort.ExecutionMode.ORT_SEQUENTIAL
        )
        so.graph_optimization_level = _map_graph_opt_level(graph_opt_level)
        so.enable_cpu_mem_arena = True
        so.enable_mem_pattern = True

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        in_shape = self.session.get_inputs()[0].shape
        self.static_batch_size: Optional[int] = (
            int(in_shape[0]) if isinstance(in_shape[0], int) and in_shape[0] > 0 else None
        )
        self.static_spatial: Optional[Tuple[int, ...]] = (
            tuple(int(d) for d in in_shape[2:])
            if all(isinstance(d, int) and d > 0 for d in in_shape[2:])
            else None
        )

        # Parse embedded self-describing ONNX metadata in <0.1 ms without reloading via `onnx`
        custom_map = self.session.get_modelmeta().custom_metadata_map or {}
        meta: Dict[str, Any] = {}
        if METADATA_JSON_KEY in custom_map:
            try:
                meta = json.loads(custom_map[METADATA_JSON_KEY])
            except Exception:
                meta = {}

        self.metadata = meta
        self.is_3d = bool(meta.get("is_3d", len(in_shape) == 5))
        self.in_channels = int(
            meta.get("in_channels", in_shape[1] if isinstance(in_shape[1], int) else 1)
        )
        self.slice_context_k = int(meta.get("slice_context_k", self.in_channels))
        self.spatial_divisor = int(meta.get("spatial_divisor", 16 if not self.is_3d else 8))
        self.num_oar_classes = int(meta.get("num_oar_classes", 12))
        self.tumor_label_id = int(meta.get("tumor_label_id", self.num_oar_classes))
        self.hu_min = float(meta.get("hu_min", -1000.0))
        self.hu_max = float(meta.get("hu_max", 5000.0))
        base_sp = meta.get("target_spacing_mm", [0.2, 0.2, 0.2])
        self.model_spacing_mm = (float(base_sp[0]), float(base_sp[1]), float(base_sp[2]))
        self.slice_orientation = str(meta.get("slice_orientation", "axial"))

        raw_names = meta.get("oar_class_names", DEFAULT_OAR_CLASS_NAMES)
        self.oar_class_names: Dict[int, str] = {int(k): str(v) for k, v in raw_names.items()}
        self.all_class_names: Dict[int, str] = {
            **self.oar_class_names,
            self.tumor_label_id: "subcutaneous_tumor",
        }
        self.model_size_mb = os.path.getsize(self.onnx_path) / (1024.0 * 1024.0)

    def _run_ort_batch(self, x_contig: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.use_iobinding:
            oar_out, tum_out = self.session.run(None, {self.input_name: x_contig})
            return oar_out, tum_out
        io_binding = self.session.io_binding()
        ort_in = ort.OrtValue.ortvalue_from_numpy(x_contig, "cpu", 0)
        io_binding.bind_ortvalue_input(self.input_name, ort_in)
        for out_meta in self.session.get_outputs():
            io_binding.bind_output(out_meta.name, "cpu")
        self.session.run_with_iobinding(io_binding)
        outputs = io_binding.copy_outputs_to_cpu()
        return outputs[0], outputs[1]

    def _run_ras_inference_pass(
        self,
        vol_ras: np.ndarray,
        spacing_ras_mm: Tuple[float, float, float],
        *,
        slope: float,
        inter: float,
        orig_spacing_mm: Tuple[float, float, float],
        need_full_hu_res: bool,
        timings: Dict[str, float],
        rss: _PeakRSSTracker,
    ) -> Dict[str, Any]:
        """Execute Stages 4, 2b, 3, 5, and 7 on a canonical-RAS view `vol_ras`."""
        nx_ras, ny_ras, nz_ras = vol_ras.shape

        # Stage 4: Fast 3D Body Detection, Tight Bounding-Box Crop & Air-Slice Skip
        t4 = time.perf_counter()
        if self.enable_body_crop:
            bbox_ras, _, crop_info = detect_mouse_body_bbox_3d(
                vol_ras,
                spacing_ras_mm=spacing_ras_mm,
                slope=slope,
                inter=inter,
                margin_mm=self.crop_margin_mm,
            )
        else:
            bbox_ras = (0, nx_ras, 0, ny_ras, 0, nz_ras)
            crop_info = {
                "mode": "disabled",
                "bbox_ras": list(bbox_ras),
                "cropped_shape_ras": [nx_ras, ny_ras, nz_ras],
                "voxel_reduction_ratio": 1.0,
                "skipped_axial_slices": 0,
            }
        x0, x1, y0, y1, z0, z1 = bbox_ras
        crop_raw = vol_ras[x0:x1, y0:y1, z0:z1]
        timings["stage4_body_crop_and_air_skip_s"] += time.perf_counter() - t4
        rss.mark("stage4_body_crop_and_air_skip")

        # Stage 2 (part B): Fast Separable Resampling on Tight Body Crop
        t2b = time.perf_counter()
        eff_target_spacing = (
            self.model_spacing_mm[0] * self.xy_resolution_scale,
            self.model_spacing_mm[1] * self.xy_resolution_scale,
            self.model_spacing_mm[2] * self.z_resolution_scale,
        )
        res_shape_list: List[int] = []
        for c_dim, sp_in, sp_tgt in zip(crop_raw.shape, spacing_ras_mm, eff_target_spacing):
            if abs(sp_in - sp_tgt) / max(sp_tgt, 1e-6) <= 0.03:
                res_shape_list.append(int(c_dim))
            else:
                res_shape_list.append(max(1, int(round(c_dim * sp_in / sp_tgt))))
        res_shape = (res_shape_list[0], res_shape_list[1], res_shape_list[2])

        vol_res = _resample_trilinear_separable(crop_raw, res_shape, slope=slope, inter=inter)
        qc_st = 4 if min(vol_res.shape) >= 32 else 2
        hu_qc_sub = vol_res[::qc_st, ::qc_st, ::qc_st].copy()
        vol_res_hu = vol_res.copy() if need_full_hu_res else None
        timings["stage2_orient_and_resample_s"] += time.perf_counter() - t2b
        rss.mark("stage2_orient_and_resample")

        # Stage 3: In-Place Float32 HU Windowing, Normalization & Spatial Padding
        t3 = time.perf_counter()
        np.clip(vol_res, self.hu_min, self.hu_max, out=vol_res)
        vol_res -= np.float32(self.hu_min)
        vol_res *= np.float32(1.0 / max(self.hu_max - self.hu_min, 1e-6))

        if self.is_3d or self.slice_orientation == "axial":
            stack = np.ascontiguousarray(np.transpose(vol_res, (2, 0, 1)), dtype=np.float32)  # [D=Rz, H=Rx, W=Ry]
        elif self.slice_orientation == "coronal":
            stack = np.ascontiguousarray(np.transpose(vol_res, (1, 0, 2)), dtype=np.float32)  # [Ry, Rx, Rz]
        else:
            stack = np.ascontiguousarray(vol_res, dtype=np.float32)  # [Rx, Ry, Rz]
        del vol_res

        n_slices, h_unpad, w_unpad = stack.shape
        slice_max = np.max(stack, axis=(1, 2))
        non_air_idx = np.flatnonzero(slice_max > 0.05) if self.enable_body_crop else np.arange(n_slices)
        if non_air_idx.size == 0:
            non_air_idx = np.arange(n_slices)

        div = self.spatial_divisor
        if self.static_spatial is not None and not self.is_3d:
            h_pad, w_pad = self.static_spatial[0], self.static_spatial[1]
        else:
            h_pad = int(math.ceil(h_unpad / div) * div)
            w_pad = int(math.ceil(w_unpad / div) * div)

        if h_pad > h_unpad or w_pad > w_unpad:
            stack_padded = np.zeros((n_slices, h_pad, w_pad), dtype=np.float32)
            stack_padded[:, :h_unpad, :w_unpad] = stack
        else:
            stack_padded = stack[:, :h_pad, :w_pad]

        timings["stage3_window_and_normalize_s"] += time.perf_counter() - t3
        rss.mark("stage3_window_and_normalize")

        # Stage 5: ONNX Runtime CPUExecutionProvider Batched Neural Inference
        t5 = time.perf_counter()
        logit_thresh = math.log(self.tumor_threshold / (1.0 - self.tumor_threshold))
        oar_stack_pred = np.zeros((n_slices, h_unpad, w_unpad), dtype=np.uint8)
        tum_stack_pos = np.zeros((n_slices, h_unpad, w_unpad), dtype=bool)
        conflict_flat_indices: List[np.ndarray] = []
        conflict_tum_wins_flags: List[np.ndarray] = []

        eff_h = min(h_unpad, h_pad)
        eff_w = min(w_unpad, w_pad)
        prot_arr = np.asarray(PROTECTED_INTERNAL_OAR_IDS, dtype=np.uint8)

        if self.is_3d:
            d_pad = (
                self.static_spatial[0]
                if self.static_spatial is not None
                else int(math.ceil(n_slices / div) * div)
            )
            if d_pad > n_slices:
                vol_3d_in = np.zeros((1, 1, d_pad, h_pad, w_pad), dtype=np.float32)
                vol_3d_in[0, 0, :n_slices] = stack_padded
            else:
                vol_3d_in = stack_padded[:d_pad][None, None, ...]

            oar_out, tum_out = self._run_ort_batch(vol_3d_in)
            eff_d = min(n_slices, d_pad)
            oar_sub = oar_out[0, :, :eff_d, :eff_h, :eff_w]
            tum_sub = tum_out[0, 0, :eff_d, :eff_h, :eff_w]

            oar_cls = np.argmax(oar_sub, axis=0).astype(np.uint8)
            t_pos = tum_sub >= logit_thresh
            oar_stack_pred[:eff_d, :eff_h, :eff_w] = oar_cls
            tum_stack_pos[:eff_d, :eff_h, :eff_w] = t_pos

            ov = (oar_cls > 0) & t_pos
            if np.any(ov) and self.conflict_policy in ("protect_internal_oars", "probability_margin"):
                oar_moved = np.moveaxis(oar_sub, 0, -1)[ov]
                shifted = oar_moved - np.max(oar_moved, axis=-1, keepdims=True)
                exp_v = np.exp(shifted)
                oar_max_p = np.max(exp_v, axis=-1) / np.sum(exp_v, axis=-1)
                tum_p = 1.0 / (1.0 + np.exp(-np.clip(tum_sub[ov], -60.0, 60.0)))
                tw = tum_p > oar_max_p
                if self.conflict_policy == "protect_internal_oars":
                    tw = tw & (~np.isin(oar_cls[ov], prot_arr))
                ov_full = np.zeros_like(tum_stack_pos)
                ov_full[:eff_d, :eff_h, :eff_w] = ov
                conflict_flat_indices.append(np.flatnonzero(ov_full))
                conflict_tum_wins_flags.append(tw)

        else:
            bsize = self.static_batch_size if self.static_batch_size is not None else self.batch_size
            half_k = self.in_channels // 2
            offsets = np.arange(-half_k, half_k + 1, dtype=np.int32)
            batch_buf = np.empty((bsize, self.in_channels, h_pad, w_pad), dtype=np.float32)
            n_active = int(non_air_idx.size)

            for start in range(0, n_active, bsize):
                sel = non_air_idx[start : start + bsize]
                cur_b = int(sel.size)

                if cur_b == bsize:
                    x_in = batch_buf
                elif self.static_batch_size is not None:
                    x_in = batch_buf
                    x_in.fill(0.0)
                else:
                    x_in = np.empty((cur_b, self.in_channels, h_pad, w_pad), dtype=np.float32)

                if self.in_channels == 1:
                    x_in[:cur_b, 0] = stack_padded[sel]
                else:
                    ctx_idx = np.clip(sel[:, None] + offsets[None, :], 0, n_slices - 1)
                    x_in[:cur_b] = stack_padded[ctx_idx]

                oar_out, tum_out = self._run_ort_batch(x_in)
                oar_sub = oar_out[:cur_b, :, :eff_h, :eff_w]
                tum_sub = tum_out[:cur_b, 0, :eff_h, :eff_w]

                oar_cls = np.argmax(oar_sub, axis=1).astype(np.uint8)
                t_pos = tum_sub >= logit_thresh

                oar_stack_pred[sel, :eff_h, :eff_w] = oar_cls
                tum_stack_pos[sel, :eff_h, :eff_w] = t_pos

                if self.conflict_policy in ("protect_internal_oars", "probability_margin"):
                    if self.conflict_policy == "protect_internal_oars":
                        cand_ov = (oar_cls > 0) & (~np.isin(oar_cls, prot_arr)) & t_pos
                    else:
                        cand_ov = (oar_cls > 0) & t_pos
                    if np.any(cand_ov):
                        oar_moved = np.moveaxis(oar_sub, 1, -1)[cand_ov]
                        shifted = oar_moved - np.max(oar_moved, axis=-1, keepdims=True)
                        denom_oar = np.sum(np.exp(shifted), axis=-1)
                        denom_tum = np.float32(1.0) + np.exp(
                            -np.clip(tum_sub[cand_ov], np.float32(-60.0), np.float32(60.0))
                        )
                        tw = denom_tum < denom_oar
                        if np.any(tw):
                            b_local, y_local, x_local = np.nonzero(cand_ov)
                            z_global = sel[b_local[tw]]
                            flat_idx = (z_global * h_unpad + y_local[tw]) * w_unpad + x_local[tw]
                            conflict_flat_indices.append(flat_idx)
                            conflict_tum_wins_flags.append(np.ones(flat_idx.size, dtype=bool))

        del stack_padded
        timings["stage5_ort_inference_s"] += time.perf_counter() - t5
        rss.mark("stage5_ort_inference")

        # Stage 7: Lightweight Postprocessing & Deterministic Conflict Resolution
        t7 = time.perf_counter()
        cx, cy, cz = x1 - x0, y1 - y0, z1 - z0
        res_eff_spacing = (
            cx * spacing_ras_mm[0] / max(res_shape[0], 1),
            cy * spacing_ras_mm[1] / max(res_shape[1], 1),
            cz * spacing_ras_mm[2] / max(res_shape[2], 1),
        )

        if self.min_tumor_vol_mm3 > 0.0 and np.any(tum_stack_pos):
            res_vox_vol = float(np.prod(res_eff_spacing))
            min_vox = max(1, int(math.ceil(self.min_tumor_vol_mm3 / max(res_vox_vol, 1e-6))))
            lbl_t, n_t = cc_label(tum_stack_pos, structure=generate_binary_structure(3, 3))
            if n_t > 0:
                cnts_t = np.bincount(lbl_t.ravel())[1:]
                keep_t = np.flatnonzero(cnts_t >= min_vox) + 1
                if keep_t.size == 0:
                    tum_stack_pos.fill(False)
                elif keep_t.size < n_t:
                    tum_stack_pos = np.isin(lbl_t, keep_t)

        unified_stack = oar_stack_pred.copy()
        unified_stack[(oar_stack_pred == 0) & tum_stack_pos] = self.tumor_label_id

        overlap_stack_mask = (oar_stack_pred > 0) & tum_stack_pos
        if np.any(overlap_stack_mask):
            if self.conflict_policy == "tumor_priority":
                unified_stack[overlap_stack_mask] = self.tumor_label_id
            elif self.conflict_policy in ("protect_internal_oars", "probability_margin") and conflict_flat_indices:
                all_fidx = np.concatenate(conflict_flat_indices)
                all_tw = np.concatenate(conflict_tum_wins_flags)
                win_fidx = all_fidx[all_tw]
                if win_fidx.size > 0:
                    still_pos = tum_stack_pos.ravel()[win_fidx]
                    unified_stack.ravel()[win_fidx[still_pos]] = self.tumor_label_id

        if self.is_3d or self.slice_orientation == "axial":
            unified_res_ras = np.transpose(unified_stack, (1, 2, 0))
            oar_res_ras = np.transpose(oar_stack_pred, (1, 2, 0))
            tum_res_ras = np.transpose(tum_stack_pos, (1, 2, 0))
            ov_res_ras = np.transpose(overlap_stack_mask, (1, 2, 0))
        elif self.slice_orientation == "coronal":
            unified_res_ras = np.transpose(unified_stack, (1, 0, 2))
            oar_res_ras = np.transpose(oar_stack_pred, (1, 0, 2))
            tum_res_ras = np.transpose(tum_stack_pos, (1, 0, 2))
            ov_res_ras = np.transpose(overlap_stack_mask, (1, 0, 2))
        else:
            unified_res_ras = unified_stack
            oar_res_ras = oar_stack_pred
            tum_res_ras = tum_stack_pos
            ov_res_ras = overlap_stack_mask

        rx, ry, rz = unified_res_ras.shape
        ix = np.clip(
            np.floor((np.arange(cx, dtype=np.float32) + 0.5) * np.float32(rx / max(cx, 1))).astype(np.int32),
            0,
            rx - 1,
        )
        iy = np.clip(
            np.floor((np.arange(cy, dtype=np.float32) + 0.5) * np.float32(ry / max(cy, 1))).astype(np.int32),
            0,
            ry - 1,
        )
        iz = np.clip(
            np.floor((np.arange(cz, dtype=np.float32) + 0.5) * np.float32(rz / max(cz, 1))).astype(np.int32),
            0,
            rz - 1,
        )
        mx = np.bincount(ix, minlength=rx).astype(np.int64)
        my = np.bincount(iy, minlength=ry).astype(np.int64)
        mz = np.bincount(iz, minlength=rz).astype(np.int64)

        native_voxel_vol_mm3 = float(np.prod(orig_spacing_mm))
        per_oar_overlap_native: Dict[str, int] = {}
        total_overlap_native = 0
        assigned_to_tumor_native = 0
        if np.any(ov_res_ras):
            ux, uy, uz = np.nonzero(ov_res_ras)
            mults = mx[ux] * my[uy] * mz[uz]
            total_overlap_native = int(np.sum(mults))
            ov_classes = oar_res_ras[ux, uy, uz]
            for cid in np.unique(ov_classes).tolist():
                cname = self.oar_class_names.get(int(cid), f"class_{cid}")
                per_oar_overlap_native[cname] = int(np.sum(mults[ov_classes == cid]))
            won_tum = unified_res_ras[ux, uy, uz] == self.tumor_label_id
            assigned_to_tumor_native = int(np.sum(mults[won_tum]))

        if np.any(tum_res_ras):
            tx, ty, tz = np.nonzero(tum_res_ras)
            total_tum_pos_native = int(np.sum(mx[tx] * my[ty] * mz[tz]))
        else:
            total_tum_pos_native = 0

        conflict_report: Dict[str, Any] = {
            "policy": self.conflict_policy,
            "tumor_threshold": self.tumor_threshold,
            "tumor_label_id": self.tumor_label_id,
            "total_tumor_positive_voxels": total_tum_pos_native,
            "total_overlap_voxels": total_overlap_native,
            "assigned_to_oar_voxels": total_overlap_native - assigned_to_tumor_native,
            "assigned_to_tumor_voxels": assigned_to_tumor_native,
            "per_oar_overlap_voxels": per_oar_overlap_native,
            "overlap_volume_mm3": float(total_overlap_native * native_voxel_vol_mm3),
        }
        timings["stage7_postprocess_and_conflict_s"] += time.perf_counter() - t7
        rss.mark("stage7_postprocess_and_conflict")

        return {
            "bbox_ras": bbox_ras,
            "crop_info": crop_info,
            "res_shape": res_shape,
            "res_eff_spacing": res_eff_spacing,
            "n_slices": n_slices,
            "n_active_slices": int(non_air_idx.size),
            "unified_res_ras": unified_res_ras,
            "hu_qc_sub": hu_qc_sub,
            "vol_res_hu": vol_res_hu,
            "ix": ix,
            "iy": iy,
            "iz": iz,
            "mx": mx,
            "my": my,
            "mz": mz,
            "conflict_report": conflict_report,
        }

    def predict_volume(
        self,
        input_path: str | Path,
        output_path: Optional[str | Path] = None,
        per_structure_dir: Optional[str | Path] = None,
        return_segmentation_array: bool = False,
        *,
        orientation_mode: Optional[OrientationMode] = None,
        input_axcodes: Optional[str] = None,
        body_mask_path: Optional[str | Path] = None,
        dose_ready_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Run complete 8-stage CPU inference from input NIfTI/Analyze to output NIfTI."""
        rss = _PeakRSSTracker()
        timings: Dict[str, float] = {k: 0.0 for k in STAGE_NAMES}
        t_total_start = time.perf_counter()

        eff_orientation_mode: OrientationMode = (
            orientation_mode if orientation_mode is not None else self.orientation_mode
        )
        if eff_orientation_mode not in ("header", "auto"):
            raise ValueError(
                f"Unsupported orientation_mode '{eff_orientation_mode}'. Expected 'header' or 'auto'."
            )
        eff_axcodes_raw = input_axcodes if input_axcodes is not None else self.input_axcodes
        need_body_or_dose = (body_mask_path is not None) or (dose_ready_dir is not None)

        # ------------------------------------------------------------------
        # Stage 1: Fast NIfTI / Analyze Loading (direct buffer, zero float64 cast)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        in_path = Path(input_path)
        nib_img = nib.load(str(in_path))
        orig_shape = tuple(int(s) for s in nib_img.shape)
        orig_affine = np.array(nib_img.affine, dtype=np.float64)
        geom_affine, repaired_unit_sform = repair_nifti_affine_if_unit_sform(nib_img)
        orig_header = nib_img.header.copy()

        if len(orig_shape) < 3 or any(s != 1 for s in orig_shape[3:]):
            raise ValueError(
                f"Expected 3D CT scan (with optional trailing singleton dims), got shape {orig_shape}"
            )

        if nib.is_proxy(nib_img.dataobj) and hasattr(nib_img.dataobj, "get_unscaled"):
            raw_buf = np.asanyarray(nib_img.dataobj.get_unscaled())
            raw_slope = getattr(nib_img.dataobj, "slope", 1.0)
            raw_inter = getattr(nib_img.dataobj, "inter", 0.0)
            slope = float(raw_slope) if raw_slope is not None and np.isfinite(raw_slope) else 1.0
            inter = float(raw_inter) if raw_inter is not None and np.isfinite(raw_inter) else 0.0
        else:
            raw_buf = np.asanyarray(nib_img.dataobj)
            slope, inter = 1.0, 0.0

        vol_3d = raw_buf.reshape(orig_shape[:3])
        orig_spacing_mm = tuple(float(v) for v in nib.affines.voxel_sizes(geom_affine)[:3])
        timings["stage1_nifti_load_s"] = time.perf_counter() - t0
        rss.mark("stage1_nifti_load")

        # ------------------------------------------------------------------
        # Stage 2 (part A): Canonical RAS zero-copy orientation view (+ optional auto-pose)
        # ------------------------------------------------------------------
        t2a = time.perf_counter()
        if eff_axcodes_raw is not None:
            eff_axcodes_tuple = parse_axcodes_override(eff_axcodes_raw)
            in_ornt = nib.orientations.axcodes2ornt(eff_axcodes_tuple)
        else:
            in_ornt = nib.io_orientation(geom_affine)
            eff_axcodes_tuple = nib.orientations.ornt2axcodes(in_ornt)

        ras_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
        to_ras_xform = nib.orientations.ornt_transform(in_ornt, ras_ornt)
        from_ras_xform = nib.orientations.ornt_transform(ras_ornt, in_ornt)

        vol_ras_hdr = nib.orientations.apply_orientation(vol_3d, to_ras_xform)
        ras_affine = geom_affine @ nib.orientations.inv_ornt_aff(to_ras_xform, vol_3d.shape)
        spacing_ras_hdr = tuple(float(v) for v in nib.affines.voxel_sizes(ras_affine)[:3])

        pose_perm: Tuple[int, int, int] = (0, 1, 2)
        pose_k: int = 0
        pose_zf: bool = False
        auto_pose_meta: Optional[Dict[str, Any]] = None

        if eff_orientation_mode == "auto":
            auto_pose_meta = estimate_canonical_mouse_pose_hu(
                vol_ras_hdr,
                spacing_ras_hdr,
                slope=slope,
                inter=inter,
            )
            pose_perm = auto_pose_meta["perm"]
            pose_k = int(auto_pose_meta["k_rot90"])
            pose_zf = bool(auto_pose_meta["z_flip"])
            vol_ras = _apply_pose_transform_3d(vol_ras_hdr, pose_perm, pose_k, pose_zf)
            spacing_ras_mm = _transform_spacing_3d(spacing_ras_hdr, pose_perm, pose_k)
        else:
            vol_ras = vol_ras_hdr
            spacing_ras_mm = spacing_ras_hdr

        timings["stage2_orient_and_resample_s"] += time.perf_counter() - t2a

        # Execute Stages 4, 2b, 3, 5, 7
        pass_out = self._run_ras_inference_pass(
            vol_ras,
            spacing_ras_mm,
            slope=slope,
            inter=inter,
            orig_spacing_mm=orig_spacing_mm,
            need_full_hu_res=need_body_or_dose,
            timings=timings,
            rss=rss,
        )

        # Sub-3ms post-inference anatomical orientation QC
        t_qc = time.perf_counter()
        applied_pose_summary: Optional[Dict[str, Any]] = (
            {
                "perm": list(pose_perm),
                "k_rot90": int(pose_k),
                "z_flip": bool(pose_zf),
                "is_identity": bool(pose_perm == (0, 1, 2) and pose_k == 0 and not pose_zf),
                "pass1_hu_estimate": auto_pose_meta,
            }
            if eff_orientation_mode == "auto"
            else None
        )
        orientation_qc = compute_orientation_qc(
            pass_out["unified_res_ras"],
            pass_out["hu_qc_sub"],
            pass_out["res_eff_spacing"],
            orientation_mode=eff_orientation_mode,
            input_axcodes_effective=eff_axcodes_tuple,
            input_axcodes_override=eff_axcodes_raw,
            auto_pose_applied=applied_pose_summary,
            two_pass_fallback_triggered=False,
        )
        timings["stage7_postprocess_and_conflict_s"] += time.perf_counter() - t_qc

        # Two-pass fallback when `--orientation-mode auto` detects residual misorientation via neural QC
        if (
            eff_orientation_mode == "auto"
            and not orientation_qc["plausible"]
            and orientation_qc["neural_confident"]
            and (orientation_qc["suggested_k_rot90"] != 0 or orientation_qc["suggested_z_flip"])
        ):
            t_fb = time.perf_counter()
            pose_k = (pose_k + int(orientation_qc["suggested_k_rot90"])) % 4
            pose_zf = bool(pose_zf ^ bool(orientation_qc["suggested_z_flip"]))
            vol_ras = _apply_pose_transform_3d(vol_ras_hdr, pose_perm, pose_k, pose_zf)
            spacing_ras_mm = _transform_spacing_3d(spacing_ras_hdr, pose_perm, pose_k)
            timings["stage2_orient_and_resample_s"] += time.perf_counter() - t_fb

            pass_out = self._run_ras_inference_pass(
                vol_ras,
                spacing_ras_mm,
                slope=slope,
                inter=inter,
                orig_spacing_mm=orig_spacing_mm,
                need_full_hu_res=need_body_or_dose,
                timings=timings,
                rss=rss,
            )
            t_qc2 = time.perf_counter()
            applied_pose_summary = {
                "perm": list(pose_perm),
                "k_rot90": int(pose_k),
                "z_flip": bool(pose_zf),
                "is_identity": bool(pose_perm == (0, 1, 2) and pose_k == 0 and not pose_zf),
                "pass1_hu_estimate": auto_pose_meta,
            }
            orientation_qc = compute_orientation_qc(
                pass_out["unified_res_ras"],
                pass_out["hu_qc_sub"],
                pass_out["res_eff_spacing"],
                orientation_mode=eff_orientation_mode,
                input_axcodes_effective=eff_axcodes_tuple,
                input_axcodes_override=eff_axcodes_raw,
                auto_pose_applied=applied_pose_summary,
                two_pass_fallback_triggered=True,
            )
            timings["stage7_postprocess_and_conflict_s"] += time.perf_counter() - t_qc2

        bbox_ras = pass_out["bbox_ras"]
        crop_info = pass_out["crop_info"]
        res_shape = pass_out["res_shape"]
        n_slices = pass_out["n_slices"]
        n_active_slices = pass_out["n_active_slices"]
        unified_res_ras = pass_out["unified_res_ras"]
        vol_res_hu = pass_out["vol_res_hu"]
        ix, iy, iz = pass_out["ix"], pass_out["iy"], pass_out["iz"]
        mx, my, mz = pass_out["mx"], pass_out["my"], pass_out["mz"]
        conflict_report = pass_out["conflict_report"]

        x0, x1, y0, y1, z0, z1 = bbox_ras
        cx, cy, cz = x1 - x0, y1 - y0, z1 - z0
        rx, ry, rz = unified_res_ras.shape
        nx_ras, ny_ras, nz_ras = vol_ras.shape
        native_voxel_vol_mm3 = float(np.prod(orig_spacing_mm))

        # ------------------------------------------------------------------
        # Stage 6: Fast Reconstruction onto Exact Original Input NIfTI Physical Grid
        # ------------------------------------------------------------------
        t6 = time.perf_counter()
        full_zyx = np.zeros((nz_ras, ny_ras, nx_ras), dtype=np.uint8)
        if rx == cx and ry == cy and rz == cz:
            full_zyx[z0:z1, y0:y1, x0:x1] = unified_res_ras.T
        else:
            small_zyx = np.ascontiguousarray(unified_res_ras.T)
            t_x = np.take(small_zyx, ix, axis=2)
            t_yx = np.take(t_x, iy, axis=1)
            full_zyx[z0:z1, y0:y1, x0:x1] = np.take(t_yx, iz, axis=0)
        full_ras_seg = full_zyx.T  # Zero-copy F-contiguous (nx_ras, ny_ras, nz_ras)

        # Invert BOTH optional auto-pose transform and header/axcodes RAS transform (zero-copy!)
        seg_ras_hdr = (
            _invert_pose_transform_3d(full_ras_seg, pose_perm, pose_k, pose_zf)
            if eff_orientation_mode == "auto"
            else full_ras_seg
        )
        seg_orig_3d = nib.orientations.apply_orientation(seg_ras_hdr, from_ras_xform)
        seg_final = (
            seg_orig_3d[(Ellipsis,) + (None,) * (len(orig_shape) - 3)]
            if len(orig_shape) > 3
            else seg_orig_3d
        )

        # Exact native foreground class counts via separable multiplicity tensor on small resampled grid (~2ms vs 110ms)
        mult_3d = (mx[:, None, None] * my[None, :, None]) * mz[None, None, :]
        fg_counts = np.bincount(
            unified_res_ras.ravel(),
            weights=mult_3d.ravel(),
            minlength=self.tumor_label_id + 1,
        )
        structure_volumes_mm3: Dict[str, float] = {}
        for cid, cname in sorted(self.all_class_names.items()):
            if cid == 0:
                continue
            cnt = int(round(float(fg_counts[cid]))) if cid < fg_counts.size else 0
            structure_volumes_mm3[cname] = float(cnt * native_voxel_vol_mm3)
        conflict_report["final_tumor_voxels"] = int(
            round(float(fg_counts[self.tumor_label_id])) if self.tumor_label_id < fg_counts.size else 0
        )

        body_orig_3d: Optional[np.ndarray] = None
        if need_body_or_dose:
            assert vol_res_hu is not None
            # Check exterior border calibration on working RAS volume
            sx_cal = max(1, int(round(0.40 / max(spacing_ras_mm[0], 1e-4))))
            sy_cal = max(1, int(round(0.40 / max(spacing_ras_mm[1], 1e-4))))
            sz_cal = max(1, int(round(0.40 / max(spacing_ras_mm[2], 1e-4))))
            sub_cal = vol_ras[::sx_cal, ::sy_cal, ::sz_cal]
            b_cal = np.concatenate([
                sub_cal[0, :, :].ravel(),
                sub_cal[-1, :, :].ravel(),
                sub_cal[:, 0, :].ravel(),
                sub_cal[:, -1, :].ravel(),
            ])
            is_cal_hu = bool((float(np.percentile(b_cal, 10.0)) * slope + inter) < -350.0) if b_cal.size > 0 else True

            body_res_ras, _ = compute_stripped_mouse_body_mask_resampled(
                vol_res_hu,
                unified_res_ras,
                pass_out["res_eff_spacing"],
                is_calibrated_hu=is_cal_hu,
            )
            full_body_zyx = np.zeros((nz_ras, ny_ras, nx_ras), dtype=np.uint8)
            if rx == cx and ry == cy and rz == cz:
                full_body_zyx[z0:z1, y0:y1, x0:x1] = body_res_ras.T.astype(np.uint8)
            else:
                small_b_zyx = np.ascontiguousarray(body_res_ras.T, dtype=np.uint8)
                bx = np.take(small_b_zyx, ix, axis=2)
                byx = np.take(bx, iy, axis=1)
                full_body_zyx[z0:z1, y0:y1, x0:x1] = np.take(byx, iz, axis=0)
            full_ras_body = full_body_zyx.T > 0
            body_ras_hdr = (
                _invert_pose_transform_3d(full_ras_body, pose_perm, pose_k, pose_zf)
                if eff_orientation_mode == "auto"
                else full_ras_body
            )
            body_orig_3d = nib.orientations.apply_orientation(body_ras_hdr, from_ras_xform) | (seg_orig_3d > 0)

        timings["stage6_grid_reconstruction_s"] = time.perf_counter() - t6
        rss.mark("stage6_grid_reconstruction")

        # ------------------------------------------------------------------
        # Stage 8: Fast uint8 NIfTI Output Writing (Exact Header/Affine Preservation)
        # ------------------------------------------------------------------
        t8 = time.perf_counter()
        out_hdr = orig_header.copy()
        out_hdr.set_data_dtype(np.uint8)
        # Reset CT HU slope/intercept so label integers 0..12 are preserved verbatim!
        out_hdr.set_slope_inter(1.0, 0.0)

        written_files: List[str] = []
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_img = nib.Nifti1Image(seg_final, orig_affine, out_hdr)
            self._fast_save_nifti(out_img, out_p)
            written_files.append(str(out_p))

        if per_structure_dir is not None:
            s_dir = Path(per_structure_dir)
            s_dir.mkdir(parents=True, exist_ok=True)
            for cid, cname in sorted(self.all_class_names.items()):
                if cid == 0:
                    continue
                bin_mask = (seg_final == cid).astype(np.uint8)
                s_path = s_dir / f"{cid:02d}_{cname}.nii.gz"
                self._fast_save_nifti(nib.Nifti1Image(bin_mask, orig_affine, out_hdr), s_path)
                written_files.append(str(s_path))

        dose_prep_summary: Optional[Dict[str, Any]] = None
        if need_body_or_dose:
            dose_prep_summary = generate_body_mask_and_dose_inputs(
                vol_3d=vol_3d,
                seg_orig_3d=seg_orig_3d,
                orig_shape=orig_shape,
                orig_affine=orig_affine,
                orig_header=orig_header,
                orig_spacing_mm=orig_spacing_mm,
                slope=slope,
                inter=inter,
                body_orig_3d=body_orig_3d,
                body_mask_path=body_mask_path,
                dose_ready_dir=dose_ready_dir,
                input_path=in_path,
                save_nifti_fn=self._fast_save_nifti,
            )
            written_files.extend(dose_prep_summary.get("written_files", []))

        timings["stage8_nifti_write_s"] = time.perf_counter() - t8
        rss.mark("stage8_nifti_write")

        total_s = time.perf_counter() - t_total_start
        result: Dict[str, Any] = {
            "input_path": str(in_path),
            "output_path": str(output_path) if output_path is not None else None,
            "body_mask_path": str(body_mask_path) if body_mask_path is not None else None,
            "dose_ready_dir": str(dose_ready_dir) if dose_ready_dir is not None else None,
            "written_files": written_files,
            "onnx_model_path": str(self.onnx_path),
            "model_size_mb": self.model_size_mb,
            "arch": self.metadata.get("arch", "unknown"),
            "intra_op_threads": self.intra_op_threads,
            "inter_op_threads": self.inter_op_threads,
            "batch_size": self.batch_size,
            "xy_resolution_scale": self.xy_resolution_scale,
            "input_shape": list(orig_shape),
            "output_shape": list(seg_final.shape),
            "input_spacing_mm": list(orig_spacing_mm),
            "repaired_unit_sform": bool(repaired_unit_sform),
            "resampled_crop_shape": list(res_shape),
            "active_slices_processed": int(n_active_slices),
            "total_resampled_slices": int(n_slices),
            "body_crop_info": crop_info,
            "orientation_qc": orientation_qc,
            "stage_timings_s": timings,
            "total_latency_s": total_s,
            "baseline_rss_mb": rss.baseline_rss_mb,
            "peak_rss_mb": rss.peak_rss_mb,
            "peak_rss_delta_mb": max(0.0, rss.peak_rss_mb - rss.baseline_rss_mb),
            "stage_rss_mb": rss.stage_rss_mb,
            "structure_volumes_mm3": structure_volumes_mm3,
            "conflict_report": conflict_report,
            "dose_prep_summary": dose_prep_summary,
        }
        if return_segmentation_array:
            result["segmentation"] = seg_final
        return result

    @staticmethod
    def _fast_save_nifti(img: nib.Nifti1Image, path: Path) -> None:
        name_lower = path.name.lower()
        if name_lower.endswith(".nii.gz"):
            with gzip.open(path, "wb", compresslevel=1) as fobj:
                img.to_file_map({"image": nib.FileHolder(fileobj=fobj)})
        else:
            nib.save(img, str(path))
