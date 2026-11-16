"""CPU-first preclinical mouse CT auto-segmentation and postprocessing engine.

Provides pure-Python, NumPy, SciPy, and SimpleITK preprocessing, 3D sliding-window
patch inference (PyTorch/TorchScript, MONAI ``state_dict`` checkpoints, ONNX
Runtime, nnU-Net/CLI commands, and a zero-weight built-in mouse HU segmenter),
morphological cleanup, and NIfTI labelmap + ``.labels.csv`` export. Contains
zero Qt widgets so all routines run safely on background worker threads.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
from scipy import ndimage as ndi
import SimpleITK as sitk

import utils


class SegmentationCancelled(RuntimeError):
    """Raised when a running segmentation is cancelled via ``cancel_event``."""


MOUSE_ORGAN_PRESET: dict[int, dict[str, Any]] = {
    1: {"name": "Lung_L", "color": (0.23, 0.51, 0.96)},
    2: {"name": "Lung_R", "color": (0.06, 0.73, 0.51)},
    3: {"name": "Heart", "color": (0.94, 0.27, 0.27)},
    4: {"name": "Spinal_Cord", "color": (0.96, 0.75, 0.15)},
    5: {"name": "Liver", "color": (0.85, 0.47, 0.20)},
    6: {"name": "Kidney_L", "color": (0.66, 0.33, 0.97)},
    7: {"name": "Kidney_R", "color": (0.93, 0.28, 0.60)},
    8: {"name": "Brain", "color": (0.38, 0.65, 0.98)},
    9: {"name": "Tumor_PTV", "color": (1.00, 0.35, 0.20)},
}

BUILTIN_MOUSE_LABELS: dict[int, dict[str, Any]] = {
    1: {"name": "Mouse_Body", "color": (0.30, 0.72, 0.96)},
    2: {"name": "Lungs", "color": (0.16, 0.80, 0.55)},
    3: {"name": "Skeleton", "color": (0.96, 0.82, 0.32)},
}

_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.23, 0.51, 0.96), (0.06, 0.73, 0.51), (0.94, 0.27, 0.27),
    (0.96, 0.75, 0.15), (0.66, 0.33, 0.97), (0.93, 0.28, 0.60),
    (0.85, 0.47, 0.20), (0.14, 0.78, 0.85), (1.00, 0.35, 0.20),
)


def default_cpu_threads() -> int:
    """Return the default 4-core CPU budget capped by available logical cores."""
    return min(4, max(1, os.cpu_count() or 4))


@dataclass
class SegmentationConfig:
    """Plain configuration bundle for a 3D segmentation run."""

    backend: str = "builtin"  # "pytorch", "onnx", "cli", "builtin"
    model_path: str = ""
    arch_hint: str = "Auto / TorchScript"
    cli_command: str = ""
    labels: dict[int, dict[str, Any]] = field(default_factory=dict)
    resample_mm: tuple[float, float, float] | None = None
    intensity_mode: str = "Clip HU & Scale [0, 1]"
    hu_min: float = -1000.0
    hu_max: float = 1000.0
    remove_bed: bool = True
    device: str = "cpu"
    cpu_threads: int = field(default_factory=default_cpu_threads)
    full_volume: bool = False
    patch_xyz: tuple[int, int, int] = (96, 96, 96)
    overlap: float = 0.25
    axis_order: str = "ZYX"
    binary_threshold: float = 0.50
    # MouseSeg-CPU 12-class OAR/GTV + kV dose-prep options (backend="mouseseg")
    mouseseg_variant: str = "clean_int8"
    mouseseg_exec_mode: str = "engine"  # "engine" or "cli"
    mouseseg_orientation_mode: str = "auto"  # "auto" or "header"
    mouseseg_tumor_preset: str = "gtv_sensitivity"
    mouseseg_tumor_threshold: float = 0.01
    mouseseg_conflict_policy: str = "protect_internal_oars"
    mouseseg_min_tumor_vol_mm3: float = 15.0
    mouseseg_keep_single_gtv: bool = True
    mouseseg_seed_zyx: tuple[int, int, int] | None = None
    mouseseg_batch_size: int = 16
    mouseseg_enable_body_crop: bool = True
    mouseseg_include_body: bool = True
    mouseseg_write_rois: bool = True
    mouseseg_prepare_kv_dose: bool = True
    mouseseg_case_dir: str = ""
    source_nifti_path: str = ""
    ct_nifti_unmodified: bool = False
    nifti_qfac: float = 1.0
    fgn: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None = None
    postprocess_mode: str = "off"  # "off", "calibrated", "gaussian", "morphological"
    smooth_sigma_mm: float = 0.25
    calibrate_volume: bool = True
    fill_holes: bool = True
    min_island_mm3: float = 0.5
    last_mouseseg_output: Any = field(default=None, repr=False, compare=False)


def default_label_color(label_id: int) -> tuple[float, float, float]:
    """Return a distinct RGB color in ``[0, 1]`` for integer class ``label_id``."""
    return _PALETTE[(max(1, int(label_id)) - 1) % len(_PALETTE)]


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise SegmentationCancelled("Segmentation cancelled.")


def _stem_without_ext(path: Path) -> Path:
    name = path.name
    return path.with_name(name[:-7]) if name.lower().endswith(".nii.gz") else path.with_suffix("")


def _parse_rgb(raw: Any) -> tuple[float, float, float] | None:
    try:
        vals = [float(v) for v in raw[:3]]
        if len(vals) == 3 and all(np.isfinite(c) and 0.0 <= c <= 255.0 for c in vals):
            scale = 255.0 if max(vals) > 1.0 else 1.0
            return (vals[0] / scale, vals[1] / scale, vals[2] / scale)
    except Exception:
        pass
    return None


def load_label_metadata(path: str | Path) -> dict[int, dict[str, Any]]:
    """Parse organ names and colors from ``.labels.csv``, ``dataset.json``, or ``.json``."""
    p = Path(path)
    if not p.is_file():
        return {}
    out: dict[int, dict[str, Any]] = {}
    if p.suffix.lower() == ".csv":
        with open(p, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                try:
                    lid = int(row.get("LabelValue", ""))
                except (TypeError, ValueError):
                    continue
                name = (row.get("Name") or "").strip()
                if lid <= 0 or name.lower() in ("background", "bg", "clear label"):
                    continue
                col = _parse_rgb([row.get("Color_R"), row.get("Color_G"), row.get("Color_B")])
                out[lid] = {"name": name or f"Organ_{lid}", "color": col or default_label_color(lid)}
        return out

    payload = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return out
    raw_labels = payload.get("labels", payload.get("classes", payload))
    raw_colors = payload.get("colors", {}) if isinstance(payload.get("colors"), dict) else {}
    if isinstance(raw_labels, dict):
        for k, v in raw_labels.items():
            lid, name = None, ""
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                lid, name = int(v), str(k).strip()
            elif isinstance(v, (list, tuple)) and v and all(isinstance(x, int) for x in v):
                lid, name = int(max(v)), str(k).strip()
            elif isinstance(v, str):
                try:
                    lid, name = int(k), v.strip()
                except (TypeError, ValueError):
                    continue
            elif isinstance(v, dict):
                try:
                    lid = int(v.get("id", k))
                    name = str(v.get("name", f"Organ_{lid}")).strip()
                except (TypeError, ValueError):
                    continue
                if lid > 0 and name.lower() not in ("background", "bg"):
                    out[lid] = {"name": name, "color": _parse_rgb(v.get("color")) or default_label_color(lid)}
                continue
            if lid is None or lid <= 0 or name.lower() in ("background", "bg"):
                continue
            col = _parse_rgb(raw_colors.get(str(lid)) or raw_colors.get(name))
            out[lid] = {"name": name or f"Organ_{lid}", "color": col or default_label_color(lid)}
    elif isinstance(raw_labels, list):
        for idx, item in enumerate(raw_labels):
            if isinstance(item, str) and idx > 0 and item.lower() not in ("background", "bg"):
                out[idx] = {"name": item.strip(), "color": default_label_color(idx)}
    return out


def discover_model_labels(model_path: str | Path) -> tuple[dict[int, dict[str, Any]], Path | None]:
    """Auto-discover companion ``.labels.csv``, ``<stem>.json``, or ``dataset.json``."""
    if not model_path:
        return {}, None
    p = Path(model_path)
    if p.is_dir():
        candidates = [*sorted(p.glob("*.labels.csv")), p / "dataset.json", p.parent / "dataset.json"]
    else:
        stem = _stem_without_ext(p)
        candidates = [Path(f"{stem}.labels.csv"), Path(f"{stem}.json"), p.parent / "dataset.json", p.parent.parent / "dataset.json"]
    for cand in candidates:
        if cand.is_file():
            try:
                parsed = load_label_metadata(cand)
                if parsed:
                    return parsed, cand
            except Exception:
                continue
    return {}, None


def export_labelmap_nifti(
    masks_by_name: dict[str, np.ndarray],
    path: str | Path,
    spacing_mm: tuple[float, float, float],
    origin_mm: tuple[float, float, float],
    colors: dict[str, tuple[float, float, float]] | None = None,
) -> tuple[Path, Path]:
    """Write canonical LPS integer labelmap NIfTI and ``<stem>.labels.csv`` sidecar."""
    out_path = Path(path)
    if not (out_path.name.lower().endswith(".nii.gz") or out_path.name.lower().endswith(".nii")):
        out_path = out_path.with_name(out_path.name + ".nii.gz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = Path(f"{_stem_without_ext(out_path)}.labels.csv")

    non_empty = [(n, np.asarray(m) > 0) for n, m in masks_by_name.items() if m is not None and np.any(m)]
    if not non_empty:
        raise ValueError("No non-empty masks to export.")

    shape = non_empty[0][1].shape
    labelmap = np.zeros(shape, dtype=np.uint8 if len(non_empty) < 255 else np.uint16)
    rows: list[list[Any]] = []
    color_map = colors or {}
    for label_val, (name, mask) in enumerate(non_empty, start=1):
        if mask.shape != shape:
            raise ValueError(f"Mask {name!r} shape {mask.shape} != {shape}.")
        labelmap[mask] = label_val
        rgb = color_map.get(name) or default_label_color(label_val)
        r, g, b = (max(0, min(255, int(round(float(c) * 255.0)))) for c in rgb[:3])
        rows.append([label_val, name, r, g, b])

    img = sitk.GetImageFromArray(labelmap)
    img.SetSpacing(tuple(float(s) for s in spacing_mm))
    img.SetOrigin(tuple(float(o) for o in origin_mm))
    img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(sitk.DICOMOrient(img, "LPS"), str(out_path))
    with open(sidecar, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["LabelValue", "Name", "Color_R", "Color_G", "Color_B"])
        writer.writerows(rows)
    return out_path, sidecar


def _tight_bbox(mask: np.ndarray) -> tuple[slice, slice, slice] | None:
    nz = np.flatnonzero(np.any(mask, axis=(1, 2)))
    if nz.size == 0:
        return None
    sub = mask[nz[0] : nz[-1] + 1]
    ny = np.flatnonzero(np.any(sub, axis=(0, 2)))
    nx = np.flatnonzero(np.any(sub, axis=(0, 1)))
    return slice(int(nz[0]), int(nz[-1]) + 1), slice(int(ny[0]), int(ny[-1]) + 1), slice(int(nx[0]), int(nx[-1]) + 1)


def extract_mouse_body_mask(
    hu_zyx: np.ndarray, spacing_mm: tuple[float, float, float], threshold_hu: float = -500.0
) -> np.ndarray:
    """Segment external mouse body contour while stripping cradle/holder and filling cavities."""
    fg = np.asarray(hu_zyx) > float(threshold_hu)
    box = _tight_bbox(fg)
    if box is None:
        return np.zeros(hu_zyx.shape, dtype=bool)

    crop = fg[box]
    ds = 2 if (crop.size > 8_000_000 and crop.shape[1] >= 128 and crop.shape[2] >= 128) else 1
    work = crop[:, ::ds, ::ds] if ds > 1 else crop
    closed = ndi.binary_closing(np.pad(work, 1, mode="constant", constant_values=False), iterations=1)
    lbl, n_cc = ndi.label(closed)
    if n_cc > 0:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        largest = lbl == int(np.argmax(counts))
    else:
        largest = closed

    filled = ndi.binary_fill_holes(largest)
    for z in range(1, filled.shape[0] - 1):
        if np.any(filled[z]):
            filled[z] = ndi.binary_fill_holes(filled[z])
    filled = ndi.binary_fill_holes(filled)[1:-1, 1:-1, 1:-1]
    if ds > 1:
        filled = np.repeat(np.repeat(filled, ds, axis=1), ds, axis=2)[: crop.shape[0], : crop.shape[1], : crop.shape[2]]
    out = np.zeros(hu_zyx.shape, dtype=bool)
    out[box] = filled
    return out


def resample_ct_sitk(
    hu_zyx: np.ndarray,
    spacing_mm: tuple[float, float, float],
    origin_mm: tuple[float, float, float],
    target_spacing_mm: tuple[float, float, float] | None,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Resample ``hu_zyx`` in canonical LPS with linear interpolation via SimpleITK."""
    src_sp = tuple(float(s) for s in spacing_mm)
    if target_spacing_mm is None or all(abs(a - float(b)) < 1e-5 for a, b in zip(src_sp, target_spacing_mm)):
        return np.asarray(hu_zyx, dtype=np.float32).copy(), src_sp
    dst_sp = tuple(max(1e-3, float(s)) for s in target_spacing_mm)
    img = sitk.GetImageFromArray(np.asarray(hu_zyx, dtype=np.float32))
    img.SetSpacing(src_sp)
    img.SetOrigin(tuple(float(o) for o in origin_mm))
    img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    in_size = img.GetSize()
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize([max(1, int(round(in_size[i] * src_sp[i] / dst_sp[i]))) for i in range(3)])
    resampler.SetOutputSpacing(dst_sp)
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(-1000.0)
    return sitk.GetArrayFromImage(resampler.Execute(img)).astype(np.float32), dst_sp


def resample_labelmap_to_grid(
    label_zyx: np.ndarray,
    src_spacing_mm: tuple[float, float, float],
    origin_mm: tuple[float, float, float],
    dst_shape_zyx: tuple[int, int, int],
    dst_spacing_mm: tuple[float, float, float],
) -> np.ndarray:
    """Nearest-neighbor resample an integer labelmap back onto the exact CT ``(Z, Y, X)`` grid."""
    if label_zyx.shape == dst_shape_zyx and all(abs(float(a) - float(b)) < 1e-5 for a, b in zip(src_spacing_mm, dst_spacing_mm)):
        return np.asarray(label_zyx, dtype=np.uint16)
    img = sitk.GetImageFromArray(np.asarray(label_zyx, dtype=np.uint16))
    img.SetSpacing(tuple(float(s) for s in src_spacing_mm))
    img.SetOrigin(tuple(float(o) for o in origin_mm))
    img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize([int(dst_shape_zyx[2]), int(dst_shape_zyx[1]), int(dst_shape_zyx[0])])
    resampler.SetOutputSpacing(tuple(float(s) for s in dst_spacing_mm))
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    return sitk.GetArrayFromImage(resampler.Execute(img)).astype(np.uint16)


def normalize_intensity(
    hu: np.ndarray, mode: str = "Clip HU & Scale [0, 1]", hu_min: float = -1000.0, hu_max: float = 1000.0
) -> np.ndarray:
    """Normalize CT Hounsfield Units to ``float32`` according to ``mode``."""
    arr = np.asarray(hu, dtype=np.float32)
    lo, hi = float(min(hu_min, hu_max)), float(max(hu_min, hu_max))
    key = (mode or "").strip().lower()
    if "raw" in key:
        return arr.copy()
    if "nnunet" in key or "foreground" in key:
        fg = arr[arr > -500.0]
        sample = fg if fg.size >= 16 else arr.ravel()
        p_lo, p_hi = np.percentile(sample[:: max(1, sample.size // 200_000)], [0.5, 99.5])
        clipped = np.clip(arr, float(p_lo), float(p_hi))
        return ((clipped - float(np.mean(sample))) / max(float(np.std(sample)), 1e-6)).astype(np.float32)
    clipped = np.clip(arr, lo, hi)
    if "z-score" in key or "zscore" in key:
        return ((clipped - float(np.mean(clipped))) / max(float(np.std(clipped)), 1e-6)).astype(np.float32)
    return ((clipped - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def gaussian_importance_map(patch_shape: tuple[int, int, int]) -> np.ndarray:
    """Return a separable 3D Gaussian patch blending weight array in ``float32``."""
    axes = []
    for length in patch_shape:
        n = max(1, int(length))
        if n == 1:
            axes.append(np.ones(1, dtype=np.float32))
        else:
            c = np.linspace(-1.0, 1.0, n, dtype=np.float32)
            axes.append(np.maximum(np.exp(-0.5 * (c / 0.5) ** 2), 1e-3).astype(np.float32))
    return (axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]).astype(np.float32)


def _patch_starts(length: int, patch: int, overlap: float) -> list[int]:
    if length <= patch:
        return [0]
    step = max(1, int(round(patch * (1.0 - max(0.0, min(0.75, float(overlap)))))))
    starts = list(range(0, length - patch, step))
    if not starts or starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def sliding_window_inference_3d(
    vol_zyx: np.ndarray,
    predictor_fn: Callable[[np.ndarray], np.ndarray],
    *,
    patch_xyz: tuple[int, int, int] = (96, 96, 96),
    full_volume: bool = False,
    overlap: float = 0.25,
    axis_order: str = "ZYX",
    binary_threshold: float = 0.50,
    divisible_by: int = 16,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Run 3D patch or full-volume inference with Gaussian importance blending."""
    use_xyz = str(axis_order).upper().startswith("XYZ")
    spatial = np.transpose(vol_zyx, (2, 1, 0)) if use_xyz else np.asarray(vol_zyx, dtype=np.float32)
    orig = spatial.shape
    if full_volume:
        div = max(1, int(divisible_by))
        p_shape = tuple(int(math.ceil(d / div) * div) if div > 1 else d for d in orig)
        pad_to = list(p_shape)
    else:
        px, py, pz = (max(8, int(v)) for v in patch_xyz)
        p_shape = (px, py, pz) if use_xyz else (pz, py, px)
        pad_to = [max(orig[i], p_shape[i]) for i in range(3)]

    pad_w = [(0, pad_to[i] - orig[i]) for i in range(3)]
    work = np.pad(spatial, pad_w, mode="edge") if any(pw[1] > 0 for pw in pad_w) else spatial
    coords = [
        (i0, i1, i2)
        for i0 in _patch_starts(work.shape[0], p_shape[0], overlap)
        for i1 in _patch_starts(work.shape[1], p_shape[1], overlap)
        for i2 in _patch_starts(work.shape[2], p_shape[2], overlap)
    ]
    total = len(coords)
    weight = gaussian_importance_map(p_shape) if total > 1 else np.ones(p_shape, dtype=np.float32)
    acc: np.ndarray | None = None
    w_sum = np.zeros(work.shape, dtype=np.float32)

    for idx, (i0, i1, i2) in enumerate(coords, start=1):
        _check_cancel(cancel_event)
        sl = (slice(i0, i0 + p_shape[0]), slice(i1, i1 + p_shape[1]), slice(i2, i2 + p_shape[2]))
        inp = np.ascontiguousarray(work[sl][None, None, ...], dtype=np.float32)
        raw_out = np.asarray(predictor_fn(inp), dtype=np.float32)
        if raw_out.ndim == 4:
            raw_out = raw_out[None, ...]
        if acc is None:
            acc = np.zeros((int(raw_out.shape[1]), *work.shape), dtype=np.float32)
        acc[(slice(None), *sl)] += raw_out[0] * weight[None, ...]
        w_sum[sl] += weight
        if progress_cb is not None:
            progress_cb(idx, total)

    assert acc is not None
    cropped = acc[:, : orig[0], : orig[1], : orig[2]] / np.maximum(w_sum[None, : orig[0], : orig[1], : orig[2]], 1e-6)
    if use_xyz:
        cropped = np.transpose(cropped, (0, 3, 2, 1))
    if cropped.shape[0] == 1:
        ch0 = cropped[0]
        prob = 1.0 / (1.0 + np.exp(-np.clip(ch0, -40.0, 40.0))) if (ch0.min() < -1e-3 or ch0.max() > 1.001) else ch0
        return (prob >= float(binary_threshold)).astype(np.uint16)
    return np.argmax(cropped, axis=0).astype(np.uint16)


def _strip_state_dict_prefix(sd: dict[str, Any]) -> dict[str, Any]:
    for pfx in ("module.", "model.", "net.", "network."):
        if sd and all(isinstance(k, str) and k.startswith(pfx) for k in sd):
            if pfx == "model." and any(k.startswith("model.0.") for k in sd):
                break
            sd = {k[len(pfx) :]: v for k, v in sd.items()}
    return sd


def _discover_companion_arch(model_path: str | Path) -> dict[str, Any] | None:
    p = Path(model_path) if model_path else None
    if p and p.is_file():
        js = Path(f"{_stem_without_ext(p)}.json")
        if js.is_file():
            try:
                data = json.loads(js.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("architecture"), dict):
                    return data["architecture"]
            except Exception:
                pass
    return None


def _build_monai_from_state_dict(
    sd: dict[str, Any], arch_hint: str = "Auto / TorchScript", arch_cfg: dict[str, Any] | None = None, fallback_out_channels: int = 2
):
    """Instantiate a 3D MONAI network matching ``sd`` tensor shapes or ``arch_cfg``."""
    from monai.networks.nets import DynUNet, SegResNet, UNet

    cfg = dict(arch_cfg or {})
    hint = (cfg.get("name") or arch_hint or "auto").lower()
    if "segresnet" in hint or ("auto" in hint and "convInit.conv.weight" in sd):
        w_in, w_out = sd.get("convInit.conv.weight"), sd.get("conv_final.2.conv.weight")
        init_f = int(cfg.get("init_filters", w_in.shape[0] if w_in is not None else 8))
        bd = cfg.get("blocks_down")
        if bd is None:
            bd, layer = [], 0
            while any(k.startswith(f"down_layers.{layer}.") for k in sd):
                bd.append(max(1, sum(1 for k in sd if k.startswith(f"down_layers.{layer}.") and k.endswith(".conv1.conv.weight"))))
                layer += 1
        bd_tup = tuple(bd) if bd else (1, 2, 2, 4)
        bu = cfg.get("blocks_up")
        if bu is None:
            bu, u_layer = [], 0
            while any(k.startswith(f"up_layers.{u_layer}.") for k in sd):
                bu.append(max(1, sum(1 for k in sd if k.startswith(f"up_layers.{u_layer}.") and k.endswith(".conv1.conv.weight"))))
                u_layer += 1
            bu_tup = tuple(bu) if bu else (1,) * max(1, len(bd_tup) - 1)
        else:
            bu_tup = tuple(bu)
        ng = next((g for g in (8, 4, 2, 1) if init_f % g == 0), 1)
        return SegResNet(
            spatial_dims=3,
            init_filters=init_f,
            in_channels=int(cfg.get("in_channels", w_in.shape[1] if w_in is not None else 1)),
            out_channels=int(cfg.get("out_channels", w_out.shape[0] if w_out is not None else fallback_out_channels)),
            blocks_down=bd_tup,
            blocks_up=bu_tup,
            norm=cfg.get("norm", ("GROUP", {"num_groups": ng})),
        )

    if "dynunet" in hint or ("auto" in hint and "input_block.conv1.conv.weight" in sd):
        w_in, w_out = sd.get("input_block.conv1.conv.weight"), sd.get("output_block.conv.conv.weight")
        filters = cfg.get("filters")
        if filters is None and w_in is not None:
            filters, idx = [int(w_in.shape[0])], 0
            while f"downsamples.{idx}.conv1.conv.weight" in sd:
                filters.append(int(sd[f"downsamples.{idx}.conv1.conv.weight"].shape[0]))
                idx += 1
            if "bottleneck.conv1.conv.weight" in sd:
                filters.append(int(sd["bottleneck.conv1.conv.weight"].shape[0]))
        filters = list(filters or [16, 32, 64])
        n_st = len(filters)
        return DynUNet(
            spatial_dims=3,
            in_channels=int(cfg.get("in_channels", w_in.shape[1] if w_in is not None else 1)),
            out_channels=int(cfg.get("out_channels", w_out.shape[0] if w_out is not None else fallback_out_channels)),
            kernel_size=cfg.get("kernel_size") or [[3, 3, 3]] * n_st,
            strides=cfg.get("strides") or ([[1, 1, 1]] + [[2, 2, 2]] * (n_st - 1)),
            upsample_kernel_size=cfg.get("upsample_kernel_size") or [[2, 2, 2]] * (n_st - 1),
            filters=filters,
        )

    w0 = sd.get("model.0.conv.unit0.conv.weight", sd.get("model.0.conv.weight"))
    in_ch = int(cfg.get("in_channels", w0.shape[1] if w0 is not None else 1))
    if "out_channels" in cfg:
        out_ch = int(cfg["out_channels"])
    elif "model.2.1.conv.unit0.conv.weight" in sd:
        out_ch = int(sd["model.2.1.conv.unit0.conv.weight"].shape[0])
    elif "model.2.0.conv.weight" in sd:
        out_ch = int(sd["model.2.0.conv.weight"].shape[1])
    elif "model.2.conv.weight" in sd:
        out_ch = int(sd["model.2.conv.weight"].shape[1])
    else:
        conv5 = [v for v in sd.values() if hasattr(v, "ndim") and v.ndim == 5]
        out_ch = int(conv5[-1].shape[0]) if conv5 else fallback_out_channels
    n_res = cfg.get("num_res_units")
    if n_res is None:
        n_res = sum(1 for i in range(8) if f"model.0.conv.unit{i}.conv.weight" in sd)
    channels = cfg.get("channels")
    if channels is None and w0 is not None:
        ch_list, prefix = [int(w0.shape[0])], "model.1.submodule."
        for _ in range(8):
            w_d = sd.get(f"{prefix}0.conv.unit0.conv.weight", sd.get(f"{prefix}0.conv.weight"))
            if w_d is not None:
                ch_list.append(int(w_d.shape[0]))
                prefix += "1.submodule."
            else:
                w_b = sd.get(f"{prefix}conv.unit0.conv.weight", sd.get(f"{prefix}conv.weight"))
                if w_b is not None:
                    ch_list.append(int(w_b.shape[0]))
                break
        channels = tuple(ch_list) if len(ch_list) >= 2 else (16, 32, 64)
    channels = tuple(int(c) for c in (channels or (16, 32, 64)))
    strides = tuple(int(s) for s in cfg.get("strides", (2,) * (len(channels) - 1)))
    return UNet(spatial_dims=3, in_channels=in_ch, out_channels=out_ch, channels=channels, strides=strides, num_res_units=int(n_res))


def build_pytorch_predictor(
    model_path: str | Path, *, device: str = "cpu", cpu_threads: int = 4, arch_hint: str = "Auto / TorchScript", fallback_out_channels: int = 2
) -> Callable[[np.ndarray], np.ndarray]:
    """Load a TorchScript, pickled ``nn.Module``, or MONAI ``state_dict`` checkpoint."""
    import torch

    torch.set_num_threads(max(1, int(cpu_threads)))
    dev = torch.device("mps" if (str(device).lower() == "mps" and torch.backends.mps.is_available()) else "cpu")
    try:
        model = torch.jit.load(str(model_path), map_location=dev).eval()
    except Exception:
        ckpt = torch.load(str(model_path), map_location=dev, weights_only=False)
        if isinstance(ckpt, torch.nn.Module):
            model = ckpt.to(dev).eval()
        elif isinstance(ckpt, dict) and isinstance(ckpt.get("model"), torch.nn.Module):
            model = ckpt["model"].to(dev).eval()
        elif isinstance(ckpt, dict):
            sd = next((ckpt[k] for k in ("state_dict", "model_state_dict", "network_weights", "model") if isinstance(ckpt.get(k), dict)), None)
            if sd is None and ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                sd = ckpt
            if sd is None:
                raise ValueError(f"Unrecognized PyTorch checkpoint structure in {model_path}")
            sd = _strip_state_dict_prefix(sd)
            arch_cfg = ckpt.get("architecture") if isinstance(ckpt.get("architecture"), dict) else _discover_companion_arch(model_path)
            net = _build_monai_from_state_dict(sd, arch_hint=arch_hint, arch_cfg=arch_cfg, fallback_out_channels=fallback_out_channels)
            net.load_state_dict(sd, strict=True)
            model = net.to(dev).eval()
        else:
            raise ValueError(f"Unsupported PyTorch model file: {model_path}")

    def _predict(batch_np: np.ndarray) -> np.ndarray:
        torch.set_num_threads(max(1, int(cpu_threads)))
        with torch.inference_mode():
            out_t = model(torch.from_numpy(batch_np).to(dev))
            if isinstance(out_t, (list, tuple)):
                out_t = out_t[0]
            elif isinstance(out_t, dict):
                out_t = next(iter(out_t.values()))
            return out_t.detach().cpu().numpy()

    return _predict


def build_onnx_predictor(model_path: str | Path, *, cpu_threads: int = 4) -> tuple[Callable[[np.ndarray], np.ndarray], int]:
    """Create a CPU ``onnxruntime.InferenceSession`` predictor and spatial divisor."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(cpu_threads))
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = inp.shape or []
    div = 1 if (len(shape) == 5 and all(isinstance(d, int) and d > 0 for d in shape[2:])) else 16
    return (lambda batch_np: np.asarray(sess.run(None, {inp.name: batch_np.astype(np.float32)})[0], dtype=np.float32)), div


def run_cli_segmentation(
    hu_zyx: np.ndarray,
    spacing_mm: tuple[float, float, float],
    origin_mm: tuple[float, float, float],
    *,
    model_path: str = "",
    cli_command: str = "",
    cpu_threads: int = 4,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Run an external nnU-Net v2 or ``{input_nifti}``/``{output_nifti}`` CLI command."""
    _check_cancel(cancel_event)
    if progress_cb is not None:
        progress_cb(0, 1)
    with tempfile.TemporaryDirectory(prefix="flash_tps_seg_") as tmp:
        in_dir, out_dir = Path(tmp) / "in", Path(tmp) / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        in_nifti, out_nifti = in_dir / "case_0000.nii.gz", out_dir / "case.nii.gz"
        ct_img = sitk.GetImageFromArray(np.asarray(hu_zyx, dtype=np.float32))
        ct_img.SetSpacing(tuple(float(s) for s in spacing_mm))
        ct_img.SetOrigin(tuple(float(o) for o in origin_mm))
        ct_img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(sitk.DICOMOrient(ct_img, "LPS"), str(in_nifti))

        cmd_tpl = (cli_command or "").strip()
        if cmd_tpl:
            rendered = (
                cmd_tpl.replace("{input_nifti}", str(in_nifti))
                .replace("{output_nifti}", str(out_nifti))
                .replace("{input_dir}", str(in_dir))
                .replace("{output_dir}", str(out_dir))
                .replace("{model_path}", str(model_path))
            )
            args = shlex.split(rendered)
        elif model_path and Path(model_path).is_dir():
            args = ["nnUNetv2_predict", "-i", str(in_dir), "-o", str(out_dir), "-m", str(model_path), "-device", "cpu", "-npp", "1", "-nps", "1"]
        else:
            raise ValueError("Provide a CLI command with {input_nifti} and {output_nifti} or an nnU-Net folder.")

        env = {**os.environ, "OMP_NUM_THREADS": str(max(1, int(cpu_threads)))}
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise SegmentationCancelled("CLI segmentation cancelled.")
            time.sleep(0.08)
        if proc.returncode != 0:
            raise RuntimeError(f"Segmentation command exited with code {proc.returncode}: {(proc.stderr.read() if proc.stderr else '').strip()}")
        if not out_nifti.is_file():
            niftis = sorted(out_dir.glob("*.nii*"))
            if not niftis:
                raise FileNotFoundError("CLI command did not produce an output NIfTI mask.")
            out_nifti = niftis[0]
        pred_img = sitk.DICOMOrient(sitk.ReadImage(str(out_nifti)), "LPS")
        res = resample_labelmap_to_grid(
            sitk.GetArrayFromImage(pred_img).astype(np.uint16),
            tuple(float(s) for s in pred_img.GetSpacing()),
            origin_mm,
            hu_zyx.shape,
            spacing_mm,
        )
        if progress_cb is not None:
            progress_cb(1, 1)
        return res


def segment_builtin_mouse_hu(
    hu_zyx: np.ndarray,
    spacing_mm: tuple[float, float, float],
    *,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[int, np.ndarray]:
    """Built-in zero-weight mouse segmenter for ``Mouse_Body``, ``Lungs``, and ``Skeleton``."""
    _check_cancel(cancel_event)
    if progress_cb is not None:
        progress_cb(0, 3)
    body = extract_mouse_body_mask(hu_zyx, spacing_mm, threshold_hu=-500.0)
    if progress_cb is not None:
        progress_cb(1, 3)
    _check_cancel(cancel_event)

    box = _tight_bbox(body)
    lungs = np.zeros(hu_zyx.shape, dtype=bool)
    if box is not None:
        body_crop, hu_crop = body[box], hu_zyx[box]
        interior = ndi.binary_erosion(body_crop, iterations=1) if all(d >= 8 for d in body_crop.shape) else body_crop
        raw_cav = interior & (hu_crop >= -950.0) & (hu_crop <= -250.0)
        voxel_mm3 = abs(float(spacing_mm[0]) * float(spacing_mm[1]) * float(spacing_mm[2]))
        min_vox = max(2, int(round(1.0 / max(voxel_mm3, 1e-6))))
        lbl, n_cc = ndi.label(raw_cav)
        if n_cc > 0:
            counts = np.bincount(lbl.ravel())
            keep = np.zeros(n_cc + 1, dtype=bool)
            keep[1:] = counts[1:] >= min_vox
            if not np.any(keep) and counts[1:].max() > 0:
                keep[int(np.argmax(counts[1:])) + 1] = True
            lungs[box] = keep[lbl]
    if progress_cb is not None:
        progress_cb(2, 3)
    _check_cancel(cancel_event)
    skeleton = body & (hu_zyx > 250.0)
    if progress_cb is not None:
        progress_cb(3, 3)
    return {1: body.astype(np.uint8), 2: lungs.astype(np.uint8), 3: skeleton.astype(np.uint8)}


def postprocess_mask(
    mask_zyx: np.ndarray,
    spacing_mm: tuple[float, float, float],
    *,
    keep_largest_cc: bool = False,
    min_island_mm3: float = 0.5,
    fill_holes_3d: bool = False,
) -> np.ndarray:
    """Apply fast bounding-box 3D connected-component filtering and hole filling."""
    fg = np.asarray(mask_zyx) > 0
    box = _tight_bbox(fg)
    if box is None:
        return np.zeros(mask_zyx.shape, dtype=np.uint8)
    crop = np.pad(fg[box], 1, mode="constant", constant_values=False)
    if keep_largest_cc:
        lbl, n_cc = ndi.label(crop)
        if n_cc > 1:
            counts = np.bincount(lbl.ravel())
            counts[0] = 0
            crop = lbl == int(np.argmax(counts))
    voxel_mm3 = abs(float(spacing_mm[0]) * float(spacing_mm[1]) * float(spacing_mm[2]))
    min_vox = int(math.ceil(float(min_island_mm3) / max(voxel_mm3, 1e-9))) if min_island_mm3 > 0 else 0
    if min_vox > 1 and np.any(crop):
        lbl, n_cc = ndi.label(crop)
        if n_cc > 0:
            counts = np.bincount(lbl.ravel())
            keep = np.zeros(n_cc + 1, dtype=bool)
            keep[1:] = counts[1:] >= min_vox
            crop = keep[lbl]
    if fill_holes_3d and np.any(crop):
        crop = ndi.binary_fill_holes(crop)
    out = np.zeros(mask_zyx.shape, dtype=np.uint8)
    out[box] = crop[1:-1, 1:-1, 1:-1].astype(np.uint8)
    return out


def compute_structure_metrics(
    hu_zyx: np.ndarray, mask_zyx: np.ndarray, spacing_mm: tuple[float, float, float]
) -> dict[str, float]:
    """Compute voxel count, volume in mm³ and cm³, and mean CT HU inside ``mask_zyx``."""
    m = np.asarray(mask_zyx) > 0
    n_vox = int(np.count_nonzero(m))
    vol_mm3 = float(n_vox * abs(float(spacing_mm[0]) * float(spacing_mm[1]) * float(spacing_mm[2])))
    return {"voxels": n_vox, "volume_mm3": vol_mm3, "volume_cc": vol_mm3 / 1000.0, "mean_hu": float(np.mean(hu_zyx[m])) if n_vox > 0 else 0.0}


def run_auto_segmentation(
    hu_zyx: np.ndarray,
    spacing_mm: tuple[float, float, float],
    origin_mm: tuple[float, float, float],
    cfg: SegmentationConfig,
    *,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, dict[str, Any]]]:
    """Execute end-to-end CT preprocessing, model inference, and grid restoration."""
    _check_cancel(cancel_event)
    backend = (cfg.backend or "builtin").lower()
    if "mouseseg" in backend:
        variant = cfg.model_path.strip() or cfg.mouseseg_variant or "clean_int8"
        runner = run_mouseseg_cli if (cfg.mouseseg_exec_mode or "").lower() == "cli" else run_mouseseg_segmentation
        preset_key = str(cfg.mouseseg_tumor_preset or "gtv_sensitivity").strip().lower()
        use_preset = preset_key in TUMOR_PRESETS
        out = runner(
            hu_zyx=hu_zyx,
            spacing_mm=spacing_mm,
            origin_mm=origin_mm,
            fgn=cfg.fgn,
            source_nifti_path=cfg.source_nifti_path or None,
            ct_nifti_unmodified=bool(cfg.ct_nifti_unmodified),
            nifti_qfac=float(cfg.nifti_qfac),
            case_dir=cfg.mouseseg_case_dir or None,
            model_variant_or_path=variant,
            intra_op_threads=max(1, int(cfg.cpu_threads)),
            batch_size=max(1, int(cfg.mouseseg_batch_size)),
            tumor_preset=(preset_key if use_preset else "custom"),
            tumor_threshold=(None if use_preset else float(cfg.mouseseg_tumor_threshold)),
            conflict_policy=cfg.mouseseg_conflict_policy,
            min_tumor_vol_mm3=(None if use_preset else float(cfg.mouseseg_min_tumor_vol_mm3)),
            keep_single_gtv=bool(cfg.mouseseg_keep_single_gtv),
            seed_zyx=cfg.mouseseg_seed_zyx,
            enable_body_crop=bool(cfg.mouseseg_enable_body_crop),
            orientation_mode=cfg.mouseseg_orientation_mode,
            include_body_in_tps_volume=bool(cfg.mouseseg_include_body),
            write_per_structure=bool(cfg.mouseseg_write_rois),
            prepare_kv_dose_inputs=bool(cfg.mouseseg_prepare_kv_dose),
            postprocess_mode=cfg.postprocess_mode,
            smooth_sigma_mm=float(cfg.smooth_sigma_mm),
            calibrate_volume=bool(cfg.calibrate_volume),
            fill_holes=bool(cfg.fill_holes),
            min_island_mm3=float(cfg.min_island_mm3),
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        cfg.last_mouseseg_output = out
        seg_zyx = out.seg_zyx if out.seg_zyx is not None else out.label_volume_zyx
        raw_masks: dict[int, np.ndarray] = {}
        organ_ids = sorted(cid for cid in out.labels if int(cid) != MOUSESEG_BODY_LABEL_ID) or list(range(1, 13))
        for cid in organ_ids:
            m = seg_zyx == int(cid)
            if np.any(m):
                raw_masks[int(cid)] = m.astype(np.uint8)
        if cfg.mouseseg_include_body and out.body_mask_zyx is not None and np.any(out.body_mask_zyx):
            raw_masks[MOUSESEG_BODY_LABEL_ID] = (out.body_mask_zyx > 0).astype(np.uint8)
        labels = {k: dict(v) for k, v in out.labels.items()}
        for k, v in (cfg.labels or {}).items():
            labels[int(k)] = dict(v)
        return raw_masks, labels

    if "built-in" in backend or backend == "builtin":
        raw_masks = segment_builtin_mouse_hu(hu_zyx, spacing_mm, progress_cb=progress_cb, cancel_event=cancel_event)
        labels = {k: dict(v) for k, v in (cfg.labels or BUILTIN_MOUSE_LABELS).items()}
        for k, v in BUILTIN_MOUSE_LABELS.items():
            labels.setdefault(k, dict(v))
        return {k: m for k, m in raw_masks.items() if np.any(m)}, labels

    labels = {k: dict(v) for k, v in cfg.labels.items()}
    if not labels and cfg.model_path:
        disc, _ = discover_model_labels(cfg.model_path)
        labels.update(disc)

    body_mask = extract_mouse_body_mask(hu_zyx, spacing_mm, threshold_hu=-500.0) if cfg.remove_bed else None
    work_hu = np.asarray(hu_zyx, dtype=np.float32).copy()
    if body_mask is not None:
        work_hu[~body_mask] = -1000.0

    _check_cancel(cancel_event)
    if "cli" in backend or "nnu-net" in backend or "nnunet" in backend:
        labelmap = run_cli_segmentation(
            work_hu, spacing_mm, origin_mm, model_path=cfg.model_path, cli_command=cfg.cli_command,
            cpu_threads=cfg.cpu_threads, progress_cb=progress_cb, cancel_event=cancel_event,
        )
    else:
        res_hu, res_sp = resample_ct_sitk(work_hu, spacing_mm, origin_mm, cfg.resample_mm)
        norm_vol = normalize_intensity(res_hu, cfg.intensity_mode, cfg.hu_min, cfg.hu_max)
        fallback_out = max(2, max(labels.keys(), default=1) + 1)
        if "onnx" in backend:
            predictor, div = build_onnx_predictor(cfg.model_path, cpu_threads=cfg.cpu_threads)
        else:
            predictor = build_pytorch_predictor(
                cfg.model_path, device=cfg.device, cpu_threads=cfg.cpu_threads,
                arch_hint=cfg.arch_hint, fallback_out_channels=fallback_out,
            )
            div = 16
        pred_res = sliding_window_inference_3d(
            norm_vol, predictor, patch_xyz=cfg.patch_xyz, full_volume=cfg.full_volume, overlap=cfg.overlap,
            axis_order=cfg.axis_order, binary_threshold=cfg.binary_threshold, divisible_by=div,
            progress_cb=progress_cb, cancel_event=cancel_event,
        )
        labelmap = resample_labelmap_to_grid(pred_res, res_sp, origin_mm, hu_zyx.shape, spacing_mm)

    if body_mask is not None:
        labelmap = np.where(body_mask, labelmap, 0)
    raw_masks = {int(v): (labelmap == int(v)).astype(np.uint8) for v in np.unique(labelmap) if int(v) > 0}
    for lid in raw_masks:
        labels.setdefault(lid, {"name": f"Organ_{lid}", "color": default_label_color(lid)})
    return raw_masks, labels


run_segmentation = run_auto_segmentation


# ---------------------------------------------------------------------------
# MouseSeg-CPU pure-CPU 12-class OAR/GTV + kV dose-prep integration
# ---------------------------------------------------------------------------

PACKAGE_ROOT = Path(os.environ.get("MOUSESEG_ROOT", "/Users/joeys/MouseSeg-CPU"))
MOUSESEG_ROOT = PACKAGE_ROOT
_REPO_ROOT = Path(__file__).resolve().parent.parent
VENDORED_MOUSESEG_MODELS_DIR = _REPO_ROOT / "models" / "mouseseg"

MODEL_CLEAN_25D_INT8 = (
    PACKAGE_ROOT / "models" / "ablation3_kd_clean_int8.onnx"
    if (PACKAGE_ROOT / "models" / "ablation3_kd_clean_int8.onnx").is_file()
    else VENDORED_MOUSESEG_MODELS_DIR / "ablation3_kd_clean_int8.onnx"
)
MODEL_LOWDOSE_2D_INT8 = (
    PACKAGE_ROOT / "models" / "student_a_2d_kd_degraded_int8.onnx"
    if (PACKAGE_ROOT / "models" / "student_a_2d_kd_degraded_int8.onnx").is_file()
    else VENDORED_MOUSESEG_MODELS_DIR / "student_a_2d_kd_degraded_int8.onnx"
)

TUMOR_PRESETS: dict[str, dict[str, float]] = {
    "gtv_sensitivity": {"tumor_threshold": 0.01, "min_tumor_vol_mm3": 15.0},
    "gtv_small_lesion": {"tumor_threshold": 0.01, "min_tumor_vol_mm3": 5.0},
    "gtv_conformal": {"tumor_threshold": 0.90, "min_tumor_vol_mm3": 15.0},
    "healthy_screening": {"tumor_threshold": 0.995, "min_tumor_vol_mm3": 30.0},
}

if (PACKAGE_ROOT / "src" / "inference.py").is_file():
    if str(PACKAGE_ROOT) not in sys.path:
        sys.path.insert(0, str(PACKAGE_ROOT))
    from src.inference import MouseMicroCTInferenceEngine
else:
    from panels.mouseseg_inference import MouseMicroCTInferenceEngine

MOUSESEG_12CLASS_LABELS: dict[int, dict[str, Any]] = {
    1: {"name": "bladder", "color": (0.96, 0.84, 0.22)},
    2: {"name": "lung", "color": (0.20, 0.78, 0.88)},
    3: {"name": "heart", "color": (0.92, 0.22, 0.24)},
    4: {"name": "liver", "color": (0.76, 0.42, 0.18)},
    5: {"name": "intestine", "color": (0.88, 0.62, 0.36)},
    6: {"name": "kidney", "color": (0.58, 0.34, 0.92)},
    7: {"name": "spleen", "color": (0.18, 0.72, 0.48)},
    8: {"name": "stomach", "color": (0.95, 0.52, 0.20)},
    9: {"name": "trachea", "color": (0.38, 0.64, 0.96)},
    10: {"name": "bone", "color": (0.94, 0.92, 0.82)},
    11: {"name": "thigh_muscle", "color": (0.74, 0.38, 0.48)},
    12: {"name": "subcutaneous_tumor", "color": (0.98, 0.18, 0.68)},
}
MOUSESEG_BODY_LABEL_ID = 13
MOUSESEG_BODY_LABEL: dict[str, Any] = {"name": "body", "color": (0.30, 0.72, 0.96)}

_MOUSESEG_RGB_BY_NAME: dict[str, tuple[float, float, float]] = {
    "bladder": (0.96, 0.84, 0.22),
    "lung": (0.20, 0.78, 0.88),
    "lungs": (0.20, 0.78, 0.88),
    "heart": (0.92, 0.22, 0.24),
    "liver": (0.76, 0.42, 0.18),
    "intestine": (0.88, 0.62, 0.36),
    "kidney": (0.58, 0.34, 0.92),
    "kidneys": (0.58, 0.34, 0.92),
    "spleen": (0.18, 0.72, 0.48),
    "stomach": (0.95, 0.52, 0.20),
    "trachea": (0.38, 0.64, 0.96),
    "bone": (0.94, 0.92, 0.82),
    "skeleton": (0.94, 0.92, 0.82),
    "brain": (0.42, 0.66, 0.98),
    "thigh_muscle": (0.74, 0.38, 0.48),
    "subcutaneous_tumor": (0.98, 0.18, 0.68),
    "body": (0.30, 0.72, 0.96),
}


def resolve_mouseseg_preset(
    preset: str | None = "gtv_sensitivity",
    tumor_threshold: float | None = None,
    min_tumor_vol_mm3: float | None = None,
) -> tuple[float, float]:
    """Resolve ``(tumor_threshold, min_tumor_vol_mm3)`` from a named preset or explicit values."""
    key = str(preset or "gtv_sensitivity").strip().lower()
    if key in TUMOR_PRESETS:
        p = TUMOR_PRESETS[key]
        eff_thresh = float(tumor_threshold) if tumor_threshold is not None else float(p["tumor_threshold"])
        eff_min = float(min_tumor_vol_mm3) if min_tumor_vol_mm3 is not None else float(p["min_tumor_vol_mm3"])
        return eff_thresh, eff_min
    if key in {"custom", "manual"}:
        eff_thresh = float(tumor_threshold) if tumor_threshold is not None else 0.01
        eff_min = float(min_tumor_vol_mm3) if min_tumor_vol_mm3 is not None else 15.0
        return eff_thresh, eff_min
    raise ValueError(f"Unknown MouseSeg tumor preset: {preset!r}. Expected one of {list(TUMOR_PRESETS)} or 'custom'.")


def get_mouseseg_labels_from_engine(engine: Any, include_body: bool = True) -> dict[int, dict[str, Any]]:
    """Build TPS label dict ``{id: {'name', 'color'}}`` dynamically from ``engine.all_class_names``."""
    raw_names = getattr(engine, "all_class_names", None) if engine is not None else None
    labels: dict[int, dict[str, Any]] = {}
    if isinstance(raw_names, dict):
        for raw_id in sorted(raw_names, key=lambda k: int(k)):
            cid = int(raw_id)
            if cid <= 0:
                continue
            cname = str(raw_names[raw_id]).strip()
            color = _MOUSESEG_RGB_BY_NAME.get(
                cname.lower(),
                MOUSESEG_12CLASS_LABELS.get(cid, {}).get("color", default_label_color(cid)),
            )
            labels[cid] = {"name": cname, "color": color}
    if not labels:
        labels = {k: dict(v) for k, v in MOUSESEG_12CLASS_LABELS.items()}
    if include_body:
        labels[MOUSESEG_BODY_LABEL_ID] = dict(MOUSESEG_BODY_LABEL)
    return labels

MOUSESEG_MODEL_FILENAMES: dict[str, str] = {
    "clean_int8": "ablation3_kd_clean_int8.onnx",
    "clean_fp32": "ablation3_kd_clean.onnx",
    "degraded_int8": "student_a_2d_kd_degraded_int8.onnx",
}
_MOUSESEG_VARIANT_ALIASES: dict[str, str] = {
    "clean_int8": "clean_int8",
    "clean 2.5d int8": "clean_int8",
    "ablation3_kd_clean_int8": "clean_int8",
    "clean_fp32": "clean_fp32",
    "clean 2.5d fp32": "clean_fp32",
    "ablation3_kd_clean": "clean_fp32",
    "degraded_int8": "degraded_int8",
    "low-dose 2d int8": "degraded_int8",
    "student_a_2d_kd_degraded_int8": "degraded_int8",
}

_MOUSESEG_CACHE_LOCK = threading.Lock()
_MOUSESEG_ENGINE_CACHE: dict[tuple[str, int, int, str], Any] = {}
_LAST_MOUSESEG_OUTPUT: Any = None


@dataclass
class MouseSegRunOutput:
    """Result bundle from a MouseSeg-CPU 12-class segmentation and kV dose-prep run."""

    label_volume_zyx: np.ndarray
    seg_uint8_native: np.ndarray
    body_mask_zyx: np.ndarray | None
    labels: dict[int, dict[str, Any]]
    structure_volumes_mm3: dict[str, float]
    orientation_qc: dict[str, Any]
    dose_prep_summary: dict[str, Any] | None
    total_latency_s: float
    case_dir: Path
    seg_nifti_path: Path
    per_structure_dir: Path | None
    body_mask_path: Path | None
    dose_ready_dir: Path | None
    model_path: Path
    seg_zyx: np.ndarray | None = None
    report: dict[str, Any] = field(default_factory=dict)
    postprocess_report: dict[str, Any] | None = None
    gtv_filter_qc: dict[str, Any] | None = None
    visceral_gtv_filter_qc: dict[str, Any] | None = None


def _current_mouseseg_root() -> Path:
    return Path(os.environ.get("MOUSESEG_ROOT", str(MOUSESEG_ROOT)))


def _resolve_mouseseg_engine_cls():
    root = _current_mouseseg_root()
    if (root / "src" / "inference.py").is_file():
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        if root == MOUSESEG_ROOT:
            return MouseMicroCTInferenceEngine
        from src.inference import MouseMicroCTInferenceEngine as _ExternalEngine
        return _ExternalEngine
    from panels.mouseseg_inference import MouseMicroCTInferenceEngine as _VendoredEngine
    return _VendoredEngine


def resolve_mouseseg_model_path(variant_or_path: str | Path | None = None) -> Path:
    """Resolve a MouseSeg ONNX model variant key or custom file path."""
    root = _current_mouseseg_root()
    raw = str(variant_or_path or "").strip()
    if not raw:
        raw = "clean_int8"
    key = _MOUSESEG_VARIANT_ALIASES.get(raw.lower())
    if key is not None:
        fname = MOUSESEG_MODEL_FILENAMES[key]
        candidates = [root / "models" / fname, VENDORED_MOUSESEG_MODELS_DIR / fname]
        for cand in candidates:
            if cand.is_file():
                return cand.resolve()
        raise FileNotFoundError(f"MouseSeg model '{key}' ({fname}) not found in {candidates[0]} or {candidates[1]}")

    p = Path(raw)
    if p.is_file():
        return p.resolve()
    for base in (root / "models", VENDORED_MOUSESEG_MODELS_DIR):
        cand = base / p.name
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"MouseSeg ONNX model not found: {variant_or_path}")


def mouseseg_model_available(variant_or_path: str | Path | None = None) -> bool:
    """Return True if the requested MouseSeg ONNX model exists on disk."""
    try:
        resolve_mouseseg_model_path(variant_or_path)
        return True
    except FileNotFoundError:
        return False


def mouseseg_cli_available() -> bool:
    """Return True if standalone ``segment_mouse.py`` exists under ``MOUSESEG_ROOT``."""
    return (_current_mouseseg_root() / "segment_mouse.py").is_file()


def mouseseg_available() -> bool:
    """Return True if the default MouseSeg INT8 ONNX model is available."""
    return mouseseg_model_available("clean_int8")


def clear_mouseseg_engine_cache() -> None:
    """Clear cached singleton ``MouseMicroCTInferenceEngine`` instances."""
    with _MOUSESEG_CACHE_LOCK:
        _MOUSESEG_ENGINE_CACHE.clear()


def get_last_mouseseg_output() -> MouseSegRunOutput | None:
    """Return the most recent ``MouseSegRunOutput`` produced in this process."""
    return _LAST_MOUSESEG_OUTPUT


def get_mouseseg_engine(
    onnx_path: str | Path | None = None,
    intra_op_threads: int = 4,
    inter_op_threads: int = 1,
    graph_opt_level: str = "all",
    batch_size: int = 16,
    tumor_threshold: float = 0.5,
    conflict_policy: str = "protect_internal_oars",
    min_tumor_vol_mm3: float = 0.0,
    enable_body_crop: bool = True,
    orientation_mode: str = "auto",
):
    """Return a cached thread-safe ``MouseMicroCTInferenceEngine`` singleton."""
    resolved = resolve_mouseseg_model_path(onnx_path)
    n_intra = max(1, int(intra_op_threads))
    n_inter = max(1, int(inter_op_threads))
    opt = str(graph_opt_level or "all").strip().lower()
    if orientation_mode not in ("header", "auto"):
        raise ValueError(f"Unsupported orientation_mode '{orientation_mode}'. Expected 'header' or 'auto'.")
    if not (0.0 < float(tumor_threshold) < 1.0):
        raise ValueError(f"tumor_threshold must be in (0, 1), got {tumor_threshold}")
    if conflict_policy not in ("protect_internal_oars", "probability_margin", "oar_priority", "tumor_priority"):
        raise ValueError(f"Unsupported conflict_policy '{conflict_policy}'")

    cache_key = (str(resolved), n_intra, n_inter, opt)
    with _MOUSESEG_CACHE_LOCK:
        engine = _MOUSESEG_ENGINE_CACHE.get(cache_key)
        if engine is None:
            cls = _resolve_mouseseg_engine_cls()
            engine = cls(
                onnx_path=resolved,
                intra_op_threads=n_intra,
                inter_op_threads=n_inter,
                graph_opt_level=opt,
                batch_size=max(1, int(batch_size)),
                tumor_threshold=float(tumor_threshold),
                conflict_policy=conflict_policy,
                min_tumor_vol_mm3=float(min_tumor_vol_mm3),
                enable_body_crop=bool(enable_body_crop),
                orientation_mode=orientation_mode,
            )
            _MOUSESEG_ENGINE_CACHE[cache_key] = engine
        else:
            engine.batch_size = max(1, int(batch_size))
            engine.tumor_threshold = float(tumor_threshold)
            engine.conflict_policy = conflict_policy
            engine.min_tumor_vol_mm3 = float(min_tumor_vol_mm3)
            engine.enable_body_crop = bool(enable_body_crop)
            engine.orientation_mode = orientation_mode
        return engine


def _prepare_mouseseg_case_io(
    *,
    hu_zyx: np.ndarray | None,
    spacing_mm: tuple[float, float, float] | None,
    origin_mm: tuple[float, float, float] | None,
    fgn: tuple[Sequence[float], Sequence[float], Sequence[float]] | None,
    source_nifti_path: str | Path | None,
    ct_nifti_unmodified: bool,
    nifti_qfac: float,
    case_dir: str | Path | None,
    include_body_in_tps_volume: bool,
    write_per_structure: bool,
    prepare_kv_dose_inputs: bool,
) -> dict[str, Any]:
    import nibabel as nib

    cdir = Path(case_dir) if case_dir else Path(tempfile.mkdtemp(prefix="mouseseg_case_"))
    cdir.mkdir(parents=True, exist_ok=True)

    src_p = Path(source_nifti_path) if source_nifti_path else None
    use_native_nifti = bool(src_p is not None and src_p.is_file() and ct_nifti_unmodified)
    if use_native_nifti:
        assert src_p is not None
        input_nifti_path = src_p
        flip_z_for_vtk = float(nifti_qfac) < 0.0
    else:
        if hu_zyx is None or spacing_mm is None:
            raise ValueError("hu_zyx and spacing_mm are required when no unmodified NIfTI CT path is provided.")
        f_v, g_v, n_v = fgn if fgn is not None else ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        orig_v = origin_mm if origin_mm is not None else (0.0, 0.0, 0.0)
        vol_xyz = np.ascontiguousarray(np.transpose(np.asarray(hu_zyx, dtype=np.float32), (2, 1, 0)))
        affine_ras = utils.lps_to_nifti_ras_affine(f_v, g_v, n_v, spacing_mm, orig_v)
        nii = nib.Nifti1Image(vol_xyz, affine_ras)
        nii.header.set_data_dtype(np.float32)
        nii.header.set_zooms(tuple(float(s) for s in spacing_mm[:3]))
        nii.header.set_slope_inter(1.0, 0.0)
        nii.set_sform(affine_ras, code=1)
        nii.set_qform(affine_ras, code=1)
        input_nifti_path = cdir / "planning_ct.nii"
        nib.save(nii, str(input_nifti_path))
        flip_z_for_vtk = False

    need_body = bool(include_body_in_tps_volume or prepare_kv_dose_inputs)
    return {
        "case_dir": cdir,
        "input_nifti_path": input_nifti_path,
        "use_native_nifti": use_native_nifti,
        "flip_z_for_vtk": flip_z_for_vtk,
        "spacing_xyz": tuple(float(s) for s in spacing_mm[:3]) if spacing_mm is not None else None,
        "seg_nifti_path": cdir / "mouse_seg_12class.nii.gz",
        "per_structure_dir": (cdir / "rois") if write_per_structure else None,
        "body_mask_path": (cdir / "body_mask.nii.gz") if need_body else None,
        "dose_ready_dir": (cdir / "dose_inputs") if prepare_kv_dose_inputs else None,
    }


def _native_xyz_to_tps_zyx(arr_native: np.ndarray, flip_z_for_vtk: bool) -> np.ndarray:
    arr3 = np.asarray(arr_native)
    if arr3.ndim > 3:
        arr3 = arr3.reshape(arr3.shape[:3])
    if flip_z_for_vtk:
        arr3 = arr3[:, :, ::-1]
    return np.ascontiguousarray(np.transpose(arr3, (2, 1, 0)))


def _tps_zyx_to_native_xyz(arr_zyx: np.ndarray, flip_z_for_vtk: bool) -> np.ndarray:
    arr3 = np.transpose(np.asarray(arr_zyx), (2, 1, 0))
    if flip_z_for_vtk:
        arr3 = arr3[:, :, ::-1]
    return np.ascontiguousarray(arr3)


def _fast_save_nifti(img: Any, path: Path) -> None:
    import gzip
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.lower().endswith(".nii.gz"):
        with gzip.open(path, "wb", compresslevel=1) as fobj:
            img.to_file_map({"image": nib.FileHolder(fileobj=fobj)})
    else:
        nib.save(img, str(path))


def _tps_seed_zyx_to_native_ijk(
    seed_zyx: Sequence[int],
    native_shape: Sequence[int],
    flip_z_for_vtk: bool,
) -> tuple[int, int, int]:
    nx, ny, nz = int(native_shape[0]), int(native_shape[1]), int(native_shape[2])
    iz = int(round(float(seed_zyx[0])))
    iy = int(round(float(seed_zyx[1])))
    ix = int(round(float(seed_zyx[2])))
    iz_native = (nz - 1 - iz) if flip_z_for_vtk else iz
    return (
        max(0, min(nx - 1, ix)),
        max(0, min(ny - 1, iy)),
        max(0, min(nz - 1, iz_native)),
    )


def _filter_gtv_components(
    seg_native: np.ndarray,
    *,
    tumor_id: int = 12,
    seed_ijk: tuple[int, int, int] | None = None,
    keep_single_gtv: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Filter label-``tumor_id`` 26-connected components to a seeded or largest single GTV."""
    seg_arr = np.asarray(seg_native, dtype=np.uint8)
    was_4d = seg_arr.ndim > 3
    orig_shape = seg_arr.shape
    seg3 = seg_arr.reshape(orig_shape[:3]) if was_4d else seg_arr

    tum = seg3 == int(tumor_id)
    total_vox = int(np.count_nonzero(tum))
    if seed_ijk is None and not keep_single_gtv:
        return seg_arr, {"applied": False, "kept_voxels": total_vox, "dropped_voxels": 0}
    if total_vox == 0:
        return seg_arr, {
            "applied": True,
            "n_components_before": 0,
            "n_components_after": 0,
            "kept_component_id": 0,
            "kept_voxels": 0,
            "dropped_voxels": 0,
            "selection_mode": "empty",
            "seed_ijk": list(seed_ijk) if seed_ijk is not None else None,
        }

    struct26 = ndi.generate_binary_structure(3, 3)
    lbl, n_comp = ndi.label(tum, structure=struct26)
    counts = np.bincount(lbl.ravel(), minlength=n_comp + 1)

    keep_id: int
    selection_mode: str
    clamped_seed: tuple[int, int, int] | None = None
    if seed_ijk is not None:
        nx, ny, nz = seg3.shape
        sx = max(0, min(nx - 1, int(round(float(seed_ijk[0])))))
        sy = max(0, min(ny - 1, int(round(float(seed_ijk[1])))))
        sz = max(0, min(nz - 1, int(round(float(seed_ijk[2])))))
        clamped_seed = (sx, sy, sz)
        direct_cid = int(lbl[sx, sy, sz])
        if direct_cid > 0:
            keep_id = direct_cid
            selection_mode = "seed_exact"
        else:
            x0, x1 = max(0, sx - 1), min(nx, sx + 2)
            y0, y1 = max(0, sy - 1), min(ny, sy + 2)
            z0, z1 = max(0, sz - 1), min(nz, sz + 2)
            patch = lbl[x0:x1, y0:y1, z0:z1]
            nz_coords = np.argwhere(patch > 0)
            if nz_coords.size > 0:
                best_key: tuple[int, int] | None = None
                best_cid = 0
                for dx_o, dy_o, dz_o in nz_coords:
                    cid = int(patch[dx_o, dy_o, dz_o])
                    dist2 = int((x0 + dx_o - sx) ** 2 + (y0 + dy_o - sy) ** 2 + (z0 + dz_o - sz) ** 2)
                    key = (dist2, -int(counts[cid]))
                    if best_key is None or key < best_key:
                        best_key = key
                        best_cid = cid
                keep_id = best_cid
                selection_mode = "seed_3x3x3"
            else:
                keep_id = int(np.argmax(counts[1:]) + 1)
                selection_mode = "seed_fallback_largest"
    else:
        keep_id = int(np.argmax(counts[1:]) + 1)
        selection_mode = "largest"

    out3 = seg3.copy()
    drop_mask = tum & (lbl != keep_id)
    dropped_vox = int(np.count_nonzero(drop_mask))
    if dropped_vox > 0:
        out3[drop_mask] = 0
    kept_vox = int(counts[keep_id])
    out_arr = out3.reshape(orig_shape) if was_4d else out3
    return out_arr, {
        "applied": True,
        "n_components_before": int(n_comp),
        "n_components_after": 1,
        "kept_component_id": int(keep_id),
        "kept_voxels": kept_vox,
        "dropped_voxels": dropped_vox,
        "selection_mode": selection_mode,
        "seed_ijk": list(clamped_seed) if clamped_seed is not None else None,
    }


def _load_hu_native_for_seg(
    ct_path: str | Path | None,
    expected_shape: tuple[int, int, int],
) -> np.ndarray | None:
    """Load native CT HU volume matching ``expected_shape`` if available."""
    if not ct_path:
        return None
    p = Path(ct_path)
    if not p.is_file():
        return None
    import nibabel as nib

    img = nib.load(str(p))
    arr = np.asanyarray(img.dataobj)
    if arr.ndim > 3:
        arr = arr.reshape(arr.shape[:3])
    if tuple(arr.shape) != tuple(expected_shape):
        return None
    return np.asarray(arr, dtype=np.float32)


def _find_label_id_by_name(
    labels: Mapping[int, Mapping[str, Any]] | None,
    target_names: set[str],
    default_id: int | None = None,
) -> int | None:
    if labels:
        for cid, meta in labels.items():
            nm = str((meta or {}).get("name") or "").strip().lower().replace(" ", "_")
            if nm in target_names:
                return int(cid)
    return default_id


def _suppress_visceral_false_positive_gtv(
    seg_native: np.ndarray,
    *,
    hu_native: np.ndarray | None = None,
    body_mask_native: np.ndarray | None = None,
    spacing_xyz: tuple[float, float, float] = (0.2, 0.2, 0.2),
    labels: Mapping[int, Mapping[str, Any]] | None = None,
    tumor_id: int = 12,
    seed_ijk: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reassign contrast-filled bladder GTV false positives to ``bladder`` and drop deep visceral false positives.

    Always honors an explicit user ``seed_ijk`` if it points inside (or within 1 voxel of)
    a tumor component.
    """
    seg_arr = np.asarray(seg_native, dtype=np.uint8)
    was_4d = seg_arr.ndim > 3
    orig_shape = seg_arr.shape
    seg3 = seg_arr.reshape(orig_shape[:3]) if was_4d else seg_arr

    tum_mask = seg3 == int(tumor_id)
    if not np.any(tum_mask):
        return seg_arr, {
            "applied": False,
            "reassigned_to_bladder_voxels": 0,
            "rejected_visceral_voxels": 0,
            "components": [],
        }

    lbl_map = labels if labels else MOUSESEG_12CLASS_LABELS
    bladder_id = _find_label_id_by_name(lbl_map, {"bladder"}, default_id=1)
    trachea_id = _find_label_id_by_name(lbl_map, {"trachea", "airway"}, default_id=9)
    bone_id = _find_label_id_by_name(lbl_map, {"bone", "skeleton", "spine"}, default_id=10)
    visc_names = {"bladder", "lung", "lungs", "heart", "liver", "intestine", "bowel", "kidney", "kidneys", "spleen", "stomach"}
    deep_visc_ids = [
        int(cid)
        for cid, meta in lbl_map.items()
        if str((meta or {}).get("name") or "").strip().lower().replace(" ", "_") in visc_names
    ]
    if not deep_visc_ids:
        deep_visc_ids = [1, 2, 3, 4, 5, 6, 7, 8]
    cran_ids = [
        int(cid)
        for cid, meta in lbl_map.items()
        if str((meta or {}).get("name") or "").strip().lower().replace(" ", "_") in {"lung", "lungs", "heart"}
    ] or [2, 3]
    caud_ids = [
        int(cid)
        for cid, meta in lbl_map.items()
        if str((meta or {}).get("name") or "").strip().lower().replace(" ", "_") in {"intestine", "bowel", "kidney", "kidneys"}
    ] or [5, 6]
    trunk_visc_ids = [
        int(cid)
        for cid, meta in lbl_map.items()
        if str((meta or {}).get("name") or "").strip().lower().replace(" ", "_") in {"heart", "liver", "intestine", "bowel"}
    ] or [3, 4, 5]

    struct26 = ndi.generate_binary_structure(3, 3)
    lbl_t, n_comp = ndi.label(tum_mask, structure=struct26)

    # Honor explicit user seed_ijk: protect whichever component it points into
    protected_cid: int | None = None
    if seed_ijk is not None:
        nx, ny, nz = seg3.shape
        sx_i = max(0, min(nx - 1, int(round(float(seed_ijk[0])))))
        sy_i = max(0, min(ny - 1, int(round(float(seed_ijk[1])))))
        sz_i = max(0, min(nz - 1, int(round(float(seed_ijk[2])))))
        direct = int(lbl_t[sx_i, sy_i, sz_i])
        if direct > 0:
            protected_cid = direct
        else:
            patch = lbl_t[max(0, sx_i - 1) : min(nx, sx_i + 2), max(0, sy_i - 1) : min(ny, sy_i + 2), max(0, sz_i - 1) : min(nz, sz_i + 2)]
            nz_p = patch[patch > 0]
            if nz_p.size > 0:
                protected_cid = int(nz_p[0])

    # Build ~0.24-0.32 mm strided physical-mm grid for fast EDT and OAR topology
    sp = (max(float(spacing_xyz[0]), 1e-4), max(float(spacing_xyz[1]), 1e-4), max(float(spacing_xyz[2]), 1e-4))
    strides = tuple(
        max(1, min(dim // 16 if dim >= 32 else 1, int(round(0.28 / sp_ax))))
        for dim, sp_ax in zip(seg3.shape, sp)
    )
    sx, sy, sz = strides
    sp_c = (sp[0] * sx, sp[1] * sy, sp[2] * sz)

    seg_c = seg3[::sx, ::sy, ::sz]
    lbl_c = lbl_t[::sx, ::sy, ::sz]
    hu_c = hu_native[::sx, ::sy, ::sz] if hu_native is not None else None

    if body_mask_native is not None:
        bm3 = np.asarray(body_mask_native)
        if bm3.ndim > 3:
            bm3 = bm3.reshape(bm3.shape[:3])
        body_c = (bm3[::sx, ::sy, ::sz] > 0) | (seg_c > 0)
    elif hu_c is not None:
        fg_c = (hu_c > -450.0) | (seg_c > 0)
        cc_fg, n_fg = ndi.label(fg_c, structure=ndi.generate_binary_structure(3, 2))
        if n_fg > 1:
            anat_ids = np.unique(cc_fg[seg_c > 0])
            anat_ids = anat_ids[anat_ids > 0]
            if anat_ids.size > 0:
                fg_c = np.isin(cc_fg, anat_ids)
        body_c = fg_c
    else:
        body_c = seg_c > 0

    body_c = ndi.binary_fill_holes(body_c)
    if not np.any(body_c):
        return seg_arr, {
            "applied": False,
            "reassigned_to_bladder_voxels": 0,
            "rejected_visceral_voxels": 0,
            "components": [],
        }

    d_skin_mm = ndi.distance_transform_edt(body_c, sampling=sp_c)
    coords_b = np.where(body_c)
    spans_mm = [(int(coords_b[ax].max() - coords_b[ax].min()) + 1) * sp_c[ax] for ax in range(3)]
    long_ax = int(np.argmax(spans_mm))
    t_axes = [ax for ax in range(3) if ax != long_ax]
    ax_u, ax_v = t_axes[0], t_axes[1]

    b_lo = int(coords_b[long_ax].min())
    b_hi = int(coords_b[long_ax].max())
    b_span = max(1.0, float(b_hi - b_lo))

    # Cranial-caudal polarity along long_ax
    cran_m = np.isin(seg_c, cran_ids)
    caud_m = (seg_c == bladder_id) if (bladder_id is not None and np.any(seg_c == bladder_id)) else np.isin(seg_c, caud_ids)
    cc_dir: int | None = None
    if np.any(cran_m) and np.any(caud_m):
        c_cran = float(np.mean(np.where(cran_m)[long_ax]))
        c_caud = float(np.mean(np.where(caud_m)[long_ax]))
        if abs(c_caud - c_cran) > 1.0:
            cc_dir = 1 if c_caud > c_cran else -1

    # Anatomical Left-Right midline vector perpendicular to Spine -> Viscera (D-V)
    trunk_sl: list[slice] = [slice(None), slice(None), slice(None)]
    trunk_sl[long_ax] = slice(b_lo + int(0.25 * b_span), b_lo + max(1, int(0.75 * b_span)))
    trunk_sl_t = tuple(trunk_sl)
    spine_m = np.zeros_like(body_c)
    if bone_id is not None:
        spine_m[trunk_sl_t] = seg_c[trunk_sl_t] == bone_id
    visc_m = np.zeros_like(body_c)
    visc_m[trunk_sl_t] = np.isin(seg_c[trunk_sl_t], trunk_visc_ids)
    if np.any(spine_m) and np.any(visc_m):
        su = float(np.mean(np.where(spine_m)[ax_u])) * sp_c[ax_u]
        sv = float(np.mean(np.where(spine_m)[ax_v])) * sp_c[ax_v]
        vu = float(np.mean(np.where(visc_m)[ax_u])) * sp_c[ax_u]
        vv = float(np.mean(np.where(visc_m)[ax_v])) * sp_c[ax_v]
        dv = np.array([vu - su, vv - sv], dtype=np.float64)
        nrm = float(np.linalg.norm(dv))
        dv = (dv / nrm) if nrm > 1e-3 else np.array([0.0, 1.0], dtype=np.float64)
        lr_vec = np.array([-dv[1], dv[0]], dtype=np.float64)
        mid_uv = np.array([0.5 * (su + vu), 0.5 * (sv + vv)], dtype=np.float64)
    else:
        lr_vec = np.array([1.0, 0.0], dtype=np.float64)
        mid_uv = np.array(
            [float(np.mean(coords_b[ax_u])) * sp_c[ax_u], float(np.mean(coords_b[ax_v])) * sp_c[ax_v]],
            dtype=np.float64,
        )

    body_lr_proj = (coords_b[ax_u] * sp_c[ax_u] - mid_uv[0]) * lr_vec[0] + (
        coords_b[ax_v] * sp_c[ax_v] - mid_uv[1]
    ) * lr_vec[1]
    lr_half = max(2.0, 0.5 * float(np.percentile(body_lr_proj, 99.0) - np.percentile(body_lr_proj, 1.0)))

    blad_c = (seg_c == bladder_id) if bladder_id is not None else np.zeros_like(body_c)
    has_bladder = bool(bladder_id is not None and np.any(blad_c))
    d_blad_mm = ndi.distance_transform_edt(~blad_c, sampling=sp_c) if has_bladder else None
    trach_c = (seg_c == trachea_id) if trachea_id is not None else np.zeros_like(body_c)
    has_trachea = bool(trachea_id is not None and np.any(trach_c))
    d_trach_mm = ndi.distance_transform_edt(~trach_c, sampling=sp_c) if has_trachea else None

    struct6 = ndi.generate_binary_structure(3, 1)
    deep_visc_arr = np.asarray(deep_visc_ids, dtype=np.uint8)

    out3 = seg3.copy()
    reassigned_vox = 0
    rejected_vox = 0
    comp_reports: list[dict[str, Any]] = []
    full_counts = np.bincount(lbl_t.ravel(), minlength=n_comp + 1)

    for cid in range(1, n_comp + 1):
        n_full = int(full_counts[cid])
        if protected_cid is not None and cid == protected_cid:
            comp_reports.append({"cid": cid, "voxels": n_full, "action": "keep_seeded"})
            continue

        m_c = lbl_c == cid
        if not np.any(m_c):
            comp_reports.append({"cid": cid, "voxels": n_full, "action": "keep_substride"})
            continue

        c_coords = np.where(m_c)
        c_means = [float(np.mean(c_coords[ax])) for ax in range(3)]
        if cc_dir == 1:
            caudal_frac = (c_means[long_ax] - b_lo) / b_span
        elif cc_dir == -1:
            caudal_frac = (b_hi - c_means[long_ax]) / b_span
        else:
            caudal_frac = 0.5

        c_uv = np.array([c_means[ax_u] * sp_c[ax_u], c_means[ax_v] * sp_c[ax_v]], dtype=np.float64)
        lat_off = abs(float(np.dot(c_uv - mid_uv, lr_vec))) / lr_half

        ds_vals = d_skin_mm[m_c]
        d_p05 = float(np.percentile(ds_vals, 5.0))
        d_med = float(np.median(ds_vals))
        mean_hu = float(np.mean(hu_c[m_c])) if hu_c is not None else None

        dil = ndi.binary_dilation(m_c, structure=struct6, iterations=2) & (~m_c)
        n_surf = max(1, int(np.count_nonzero(dil)))
        blad_frac = float(np.count_nonzero(seg_c[dil] == bladder_id)) / n_surf if bladder_id is not None else 0.0
        visc_frac = float(np.count_nonzero(np.isin(seg_c[dil], deep_visc_arr))) / n_surf

        d_blad_min = float(np.min(d_blad_mm[m_c])) if d_blad_mm is not None else 999.0
        d_trach_min = float(np.min(d_trach_mm[m_c])) if d_trach_mm is not None else 999.0

        action = "keep"
        target_lbl: int | None = None

        # (a) Contrast-Bladder Completion & Exclusion
        if has_bladder and bladder_id is not None and d_blad_min <= 0.85 and caudal_frac >= 0.40:
            is_deep_pelvic = d_p05 > 1.2
            is_medial_contrast_or_fused = d_med > 2.8 and (
                lat_off < 0.35 or (mean_hu is not None and mean_hu >= 95.0) or blad_frac >= 0.05
            )
            is_bright_midline_urine = (mean_hu is not None and mean_hu >= 110.0) and lat_off < 0.35
            if is_deep_pelvic or is_medial_contrast_or_fused or is_bright_midline_urine:
                action = "reassign_bladder"
                target_lbl = int(bladder_id)

        # (b) Deep Visceral Cavity Guard (even if bladder has 0 predicted voxels)
        if action == "keep":
            if d_p05 > 2.2 and d_med > 4.0:
                action = "reject_deep_viscera"
                target_lbl = 0
            elif (d_p05 > 1.5 or d_med > 2.6) and visc_frac >= 0.15:
                action = "reject_visceral_enclosed"
                target_lbl = 0
            elif has_trachea and d_trach_min <= 0.85 and lat_off < 0.28 and caudal_frac < 0.30:
                action = "reject_pharyngeal_trachea"
                target_lbl = 0
            elif (
                bladder_id is not None
                and caudal_frac >= 0.45
                and lat_off < 0.30
                and d_p05 > 0.8
                and d_med > 2.5
                and mean_hu is not None
                and mean_hu >= 100.0
            ):
                action = "reassign_bladder"
                target_lbl = int(bladder_id)

        if target_lbl is not None:
            comp_mask = lbl_t == cid
            out3[comp_mask] = np.uint8(target_lbl)
            if target_lbl == bladder_id and target_lbl != 0:
                reassigned_vox += n_full
            else:
                rejected_vox += n_full

        comp_reports.append(
            {
                "cid": cid,
                "voxels": n_full,
                "d_skin_p05_mm": round(d_p05, 3),
                "d_skin_median_mm": round(d_med, 3),
                "lat_offset_norm": round(lat_off, 3),
                "caudal_frac": round(caudal_frac, 3),
                "d_bladder_min_mm": round(d_blad_min, 3) if d_blad_mm is not None else None,
                "visc_contact_frac": round(visc_frac, 3),
                "mean_hu": round(mean_hu, 1) if mean_hu is not None else None,
                "action": action,
            }
        )

    out_arr = out3.reshape(orig_shape) if was_4d else out3
    return out_arr, {
        "applied": bool(reassigned_vox > 0 or rejected_vox > 0),
        "reassigned_to_bladder_voxels": int(reassigned_vox),
        "rejected_visceral_voxels": int(rejected_vox),
        "protected_component_id": protected_cid,
        "components": comp_reports,
    }


def _sync_filtered_gtv_files(
    seg_native: np.ndarray,
    *,
    tumor_id: int,
    tumor_name: str,
    spacing_xyz: tuple[float, float, float],
    seg_nifti_path: Path,
    per_structure_dir: Path | None,
    dose_ready_dir: Path | None,
    report: dict[str, Any],
    gtv_qc: dict[str, Any],
    extra_structures: Sequence[tuple[int, str]] = (),
    visceral_qc: dict[str, Any] | None = None,
) -> None:
    import nibabel as nib

    ref_img = nib.load(str(seg_nifti_path))
    orig_affine = np.array(ref_img.affine, dtype=np.float64)
    orig_hdr = ref_img.header.copy()
    orig_hdr.set_data_dtype(np.uint8)
    orig_hdr.set_slope_inter(1.0, 0.0)
    orig_shape = ref_img.shape
    seg_out = np.asarray(seg_native, dtype=np.uint8)
    if len(orig_shape) > 3 and seg_out.ndim == 3:
        seg_out = seg_out.reshape(orig_shape)

    _fast_save_nifti(nib.Nifti1Image(seg_out, orig_affine, orig_hdr), Path(seg_nifti_path))

    sync_list: list[tuple[int, str]] = [(int(tumor_id), str(tumor_name))]
    for eid, ename in extra_structures:
        pair = (int(eid), str(ename))
        if pair not in sync_list:
            sync_list.append(pair)

    if per_structure_dir is not None:
        s_dir = Path(per_structure_dir)
        s_dir.mkdir(parents=True, exist_ok=True)
        for sid, sname in sync_list:
            s_bin = (seg_out == sid).astype(np.uint8)
            _fast_save_nifti(
                nib.Nifti1Image(s_bin, orig_affine, orig_hdr),
                s_dir / f"{sid:02d}_{sname}.nii.gz",
            )

    vox_vol_mm3 = float(np.prod(spacing_xyz[:3]))
    vols = report.setdefault("structure_volumes_mm3", {})
    if isinstance(vols, dict):
        for sid, sname in sync_list:
            vols[sname] = float(np.count_nonzero(np.asarray(seg_native) == sid) * vox_vol_mm3)

    if dose_ready_dir is not None:
        ddir = Path(dose_ready_dir)
        summary_path = ddir / "dose_prep_summary.json"
        dp_sum = report.get("dose_prep_summary")
        if dp_sum is None and summary_path.is_file():
            dp_sum = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(dp_sum, dict):
            dp_sum = dict(dp_sum)
            if isinstance(vols, dict):
                dp_sum["structure_volumes_mm3"] = dict(vols)
            dp_sum["gtv_filter_qc"] = dict(gtv_qc)
            if visceral_qc is not None:
                dp_sum["visceral_gtv_filter_qc"] = dict(visceral_qc)
            report["dose_prep_summary"] = dp_sum
            if ddir.is_dir():
                summary_path.write_text(json.dumps(dp_sum, indent=2), encoding="utf-8")


def _labels_from_cli_report(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
    vols = report.get("structure_volumes_mm3")
    if isinstance(vols, dict) and vols:
        labels: dict[int, dict[str, Any]] = {}
        for cid, raw_name in enumerate(vols.keys(), start=1):
            cname = str(raw_name).strip()
            color = _MOUSESEG_RGB_BY_NAME.get(
                cname.lower(),
                MOUSESEG_12CLASS_LABELS.get(cid, {}).get("color", default_label_color(cid)),
            )
            labels[cid] = {"name": cname, "color": color}
        return labels
    return {k: dict(v) for k, v in MOUSESEG_12CLASS_LABELS.items()}


def _assemble_mouseseg_output(
    *,
    io_cfg: dict[str, Any],
    seg_native: np.ndarray,
    report: dict[str, Any],
    model_path: Path,
    include_body_in_tps_volume: bool,
    engine_labels: dict[int, dict[str, Any]] | None = None,
    tumor_id: int = 12,
    keep_single_gtv: bool = False,
    seed_zyx: tuple[int, int, int] | None = None,
    conflict_policy: str = "protect_internal_oars",
    postprocess_mode: str = "off",
    smooth_sigma_mm: float = 0.25,
    calibrate_volume: bool = True,
    fill_holes: bool = True,
    min_island_mm3: float = 0.5,
    wall_t0: float | None = None,
) -> MouseSegRunOutput:
    global _LAST_MOUSESEG_OUTPUT
    import nibabel as nib

    base_labels = {
        int(k): dict(v)
        for k, v in (engine_labels or MOUSESEG_12CLASS_LABELS).items()
        if int(k) != MOUSESEG_BODY_LABEL_ID
    }
    tumor_name = str(base_labels.get(int(tumor_id), {}).get("name") or "subcutaneous_tumor")

    seg_u8 = np.asarray(seg_native, dtype=np.uint8)
    if seg_u8.ndim > 3:
        seg_u8 = seg_u8.reshape(seg_u8.shape[:3])
    flip_z = bool(io_cfg["flip_z_for_vtk"])

    raw_sp = report.get("input_spacing_mm") or io_cfg.get("spacing_xyz")
    if raw_sp is None:
        raw_sp = nib.load(str(io_cfg["seg_nifti_path"])).header.get_zooms()[:3]
    sp_xyz = (float(raw_sp[0]), float(raw_sp[1]), float(raw_sp[2]))
    spacing_zyx = (sp_xyz[2], sp_xyz[1], sp_xyz[0])

    body_mask_path: Path | None = io_cfg["body_mask_path"]
    dose_ready_dir: Path | None = io_cfg["dose_ready_dir"]

    structure_volumes_mm3 = {str(k): float(v) for k, v in (report.get("structure_volumes_mm3") or {}).items()}
    dose_prep_summary = report.get("dose_prep_summary")
    postprocess_report: dict[str, Any] | None = None
    gtv_filter_qc: dict[str, Any] | None = None
    visceral_gtv_filter_qc: dict[str, Any] | None = None

    bm_file = None
    if body_mask_path is not None and body_mask_path.is_file():
        bm_file = body_mask_path
    elif dose_ready_dir is not None and (dose_ready_dir / "body_mask.nii.gz").is_file():
        bm_file = dose_ready_dir / "body_mask.nii.gz"

    bm_native: np.ndarray | None = None
    body_mask_zyx: np.ndarray | None = None
    if bm_file is not None:
        bm_img = nib.load(str(bm_file))
        bm_native = np.asanyarray(bm_img.dataobj) > 0
        body_mask_zyx = _native_xyz_to_tps_zyx(bm_native, flip_z).astype(np.uint8)

    seed_ijk = _tps_seed_zyx_to_native_ijk(seed_zyx, seg_u8.shape, flip_z) if seed_zyx is not None else None
    bladder_id = _find_label_id_by_name(base_labels, {"bladder"}, default_id=1)
    bladder_name = str(base_labels.get(int(bladder_id), {}).get("name") or "bladder") if bladder_id is not None else "bladder"

    hu_native = (
        _load_hu_native_for_seg(io_cfg.get("input_nifti_path"), seg_u8.shape)
        if np.any(seg_u8 == int(tumor_id))
        else None
    )
    seg_u8, visceral_gtv_filter_qc = _suppress_visceral_false_positive_gtv(
        seg_u8,
        hu_native=hu_native,
        body_mask_native=bm_native,
        spacing_xyz=sp_xyz,
        labels=base_labels,
        tumor_id=int(tumor_id),
        seed_ijk=seed_ijk,
    )
    visc_changed = bool(visceral_gtv_filter_qc.get("applied", False))

    pp_mode = str(postprocess_mode or "off").strip().lower()
    if seed_zyx is not None or keep_single_gtv:
        seg_u8, gtv_filter_qc = _filter_gtv_components(
            seg_u8,
            tumor_id=int(tumor_id),
            seed_ijk=seed_ijk,
            keep_single_gtv=bool(keep_single_gtv),
        )
    gtv_dropped = int((gtv_filter_qc or {}).get("dropped_voxels", 0)) > 0

    if visc_changed or seed_zyx is not None or keep_single_gtv:
        vox_vol_mm3 = float(np.prod(sp_xyz))
        structure_volumes_mm3[tumor_name] = float(np.count_nonzero(seg_u8 == int(tumor_id)) * vox_vol_mm3)
        if bladder_id is not None and int(visceral_gtv_filter_qc.get("reassigned_to_bladder_voxels", 0)) > 0:
            structure_volumes_mm3[bladder_name] = float(np.count_nonzero(seg_u8 == int(bladder_id)) * vox_vol_mm3)
        if isinstance(report, dict):
            report = dict(report)
            if gtv_filter_qc is not None:
                report["gtv_filter_qc"] = gtv_filter_qc
            report["visceral_gtv_filter_qc"] = visceral_gtv_filter_qc
            rep_vols = dict(report.get("structure_volumes_mm3") or {})
            rep_vols[tumor_name] = structure_volumes_mm3[tumor_name]
            if bladder_id is not None and bladder_name in structure_volumes_mm3:
                rep_vols[bladder_name] = structure_volumes_mm3[bladder_name]
            report["structure_volumes_mm3"] = rep_vols
        if (pp_mode == "off" and (visc_changed or gtv_dropped)) or (
            pp_mode != "off" and visc_changed
        ):
            extra_sync: list[tuple[int, str]] = []
            if bladder_id is not None and int(visceral_gtv_filter_qc.get("reassigned_to_bladder_voxels", 0)) > 0:
                extra_sync.append((int(bladder_id), bladder_name))
            _sync_filtered_gtv_files(
                seg_u8,
                tumor_id=int(tumor_id),
                tumor_name=tumor_name,
                spacing_xyz=sp_xyz,
                seg_nifti_path=io_cfg["seg_nifti_path"],
                per_structure_dir=(io_cfg["per_structure_dir"] if pp_mode == "off" else None),
                dose_ready_dir=(dose_ready_dir if pp_mode == "off" else None),
                report=report,
                gtv_qc=(gtv_filter_qc or {"applied": False}),
                extra_structures=extra_sync,
                visceral_qc=visceral_gtv_filter_qc,
            )
            dose_prep_summary = report.get("dose_prep_summary", dose_prep_summary)

    seg_zyx = _native_xyz_to_tps_zyx(seg_u8, flip_z).astype(np.uint8)

    if pp_mode != "off":
        from panels.contour_postprocess import (
            ContourPostprocessConfig,
            postprocess_label_volume,
            sync_postprocessed_case_files,
        )

        pp_input_zyx = seg_zyx.copy()
        pp_labels = {k: dict(v) for k, v in base_labels.items()}
        if body_mask_zyx is not None:
            pp_input_zyx[(body_mask_zyx > 0) & (pp_input_zyx == 0)] = MOUSESEG_BODY_LABEL_ID
            pp_labels[MOUSESEG_BODY_LABEL_ID] = dict(MOUSESEG_BODY_LABEL)

        pp_cfg = ContourPostprocessConfig(
            mode=pp_mode,
            sigma_mm=float(smooth_sigma_mm),
            calibrate_volume=bool(calibrate_volume),
            fill_holes=bool(fill_holes),
            min_island_mm3=float(min_island_mm3),
            conflict_policy=(
                "protect_internal_oars" if str(conflict_policy) == "protect_internal_oars" else "sdf_margin"
            ),
        )
        pp_vol_zyx, postprocess_report = postprocess_label_volume(
            pp_input_zyx,
            spacing_zyx,
            labels=pp_labels,
            config=pp_cfg,
            body_label_id=(MOUSESEG_BODY_LABEL_ID if body_mask_zyx is not None else None),
        )
        max_organ_id = max(base_labels) if base_labels else 12
        seg_zyx = np.where((pp_vol_zyx >= 1) & (pp_vol_zyx <= max_organ_id), pp_vol_zyx, 0).astype(np.uint8)
        if body_mask_zyx is not None:
            body_mask_zyx = (pp_vol_zyx > 0).astype(np.uint8)

        seg_u8 = _tps_zyx_to_native_xyz(seg_zyx, flip_z).astype(np.uint8)
        body_native = _tps_zyx_to_native_xyz(body_mask_zyx, flip_z).astype(np.uint8) if body_mask_zyx is not None else None

        sync_res = sync_postprocessed_case_files(
            seg_u8,
            body_native,
            sp_xyz,
            seg_nifti_path=io_cfg["seg_nifti_path"],
            per_structure_dir=io_cfg["per_structure_dir"],
            body_mask_path=body_mask_path,
            dose_ready_dir=dose_ready_dir,
            ct_nifti_path=io_cfg["input_nifti_path"],
            postprocess_report=postprocess_report,
            labels=base_labels,
        )
        if isinstance(sync_res, dict):
            if "structure_volumes_mm3" in sync_res:
                structure_volumes_mm3 = {str(k): float(v) for k, v in sync_res["structure_volumes_mm3"].items()}
            if "body_contour" in sync_res:
                dose_prep_summary = sync_res
        if isinstance(report, dict):
            report = dict(report)
            report["postprocess_report"] = postprocess_report

    if not io_cfg.get("use_native_nifti", True):
        temp_ct = Path(io_cfg["input_nifti_path"])
        try:
            temp_ct.unlink(missing_ok=True)
        except OSError:
            pass
        if isinstance(dose_prep_summary, dict):
            dose_prep_summary = dict(dose_prep_summary)
            dose_prep_summary["input_path"] = None
            if gtv_filter_qc is not None:
                dose_prep_summary["gtv_filter_qc"] = dict(gtv_filter_qc)
            if dose_ready_dir is not None:
                summary_json = dose_ready_dir / "dose_prep_summary.json"
                if summary_json.is_file():
                    summary_json.write_text(json.dumps(dose_prep_summary, indent=2), encoding="utf-8")

    label_volume_zyx = seg_zyx.copy()
    labels = {k: dict(v) for k, v in base_labels.items()}
    if include_body_in_tps_volume and body_mask_zyx is not None:
        label_volume_zyx[(body_mask_zyx > 0) & (label_volume_zyx == 0)] = MOUSESEG_BODY_LABEL_ID
        labels[MOUSESEG_BODY_LABEL_ID] = dict(MOUSESEG_BODY_LABEL)

    total_latency_s = (
        float(time.perf_counter() - wall_t0) if wall_t0 is not None else float(report.get("total_latency_s") or 0.0)
    )
    if isinstance(report, dict):
        report = dict(report)
        report["total_latency_s"] = total_latency_s

    out = MouseSegRunOutput(
        label_volume_zyx=label_volume_zyx,
        seg_uint8_native=seg_u8,
        body_mask_zyx=body_mask_zyx,
        labels=labels,
        structure_volumes_mm3=structure_volumes_mm3,
        orientation_qc=dict(report.get("orientation_qc") or {}),
        dose_prep_summary=dose_prep_summary,
        total_latency_s=total_latency_s,
        case_dir=io_cfg["case_dir"],
        seg_nifti_path=io_cfg["seg_nifti_path"],
        per_structure_dir=io_cfg["per_structure_dir"],
        body_mask_path=body_mask_path if (body_mask_path is not None and body_mask_path.is_file()) else None,
        dose_ready_dir=dose_ready_dir if (dose_ready_dir is not None and dose_ready_dir.is_dir()) else None,
        model_path=model_path,
        seg_zyx=seg_zyx,
        report=report,
        postprocess_report=postprocess_report,
        gtv_filter_qc=gtv_filter_qc,
        visceral_gtv_filter_qc=visceral_gtv_filter_qc,
    )
    _LAST_MOUSESEG_OUTPUT = out
    return out


def run_tps_mouse_segmentation(
    ct_nii_path: str | Path,
    out_seg_path: str | Path,
    preset: str = "gtv_sensitivity",
    seed_ijk: tuple[int, int, int] | None = None,
    keep_single_gtv: bool = False,
    per_structure_dir: str | Path | None = None,
    body_mask_path: str | Path | None = None,
    dose_ready_dir: str | Path | None = None,
    *,
    model_variant_or_path: str | Path = "clean_int8",
    intra_op_threads: int = 4,
    tumor_threshold: float | None = None,
    min_tumor_vol_mm3: float | None = None,
) -> dict[str, Any]:
    """Run singleton MouseSeg NIfTI inference with named tumor preset and optional GTV seed/single-lesion filter."""
    eff_thresh, eff_min_vol = resolve_mouseseg_preset(preset, tumor_threshold, min_tumor_vol_mm3)
    engine = get_mouseseg_engine(
        onnx_path=model_variant_or_path,
        intra_op_threads=intra_op_threads,
        tumor_threshold=eff_thresh,
        conflict_policy="protect_internal_oars",
        min_tumor_vol_mm3=eff_min_vol,
        orientation_mode="auto",
    )
    res = engine.predict_volume(
        input_path=str(ct_nii_path),
        output_path=str(out_seg_path),
        per_structure_dir=str(per_structure_dir) if per_structure_dir else None,
        return_segmentation_array=True,
        orientation_mode="auto",
        body_mask_path=str(body_mask_path) if body_mask_path else None,
        dose_ready_dir=str(dose_ready_dir) if dose_ready_dir else None,
    )

    tumor_id = int(getattr(engine, "tumor_label_id", 12))
    engine_labels = get_mouseseg_labels_from_engine(engine, include_body=True)
    tumor_name = str(engine_labels.get(tumor_id, {}).get("name") or "subcutaneous_tumor")
    bladder_id = _find_label_id_by_name(engine_labels, {"bladder"}, default_id=1)
    bladder_name = str(engine_labels.get(int(bladder_id), {}).get("name") or "bladder") if bladder_id is not None else "bladder"

    seg_u8 = np.asarray(res["segmentation"], dtype=np.uint8)
    raw_sp = res.get("input_spacing_mm") or (1.0, 1.0, 1.0)
    sp_xyz = (float(raw_sp[0]), float(raw_sp[1]), float(raw_sp[2]))

    bm_native: np.ndarray | None = None
    bm_cand = Path(body_mask_path) if body_mask_path else (Path(dose_ready_dir) / "body_mask.nii.gz" if dose_ready_dir else None)
    if bm_cand is not None and bm_cand.is_file():
        import nibabel as nib
        bm_arr = np.asanyarray(nib.load(str(bm_cand)).dataobj)
        if bm_arr.ndim > 3:
            bm_arr = bm_arr.reshape(bm_arr.shape[:3])
        if tuple(bm_arr.shape) == tuple(seg_u8.shape):
            bm_native = bm_arr > 0

    hu_native = _load_hu_native_for_seg(ct_nii_path, seg_u8.shape) if np.any(seg_u8 == tumor_id) else None
    seg_u8, visc_qc = _suppress_visceral_false_positive_gtv(
        seg_u8,
        hu_native=hu_native,
        body_mask_native=bm_native,
        spacing_xyz=sp_xyz,
        labels=engine_labels,
        tumor_id=tumor_id,
        seed_ijk=seed_ijk,
    )
    visc_changed = bool(visc_qc.get("applied", False))
    res["segmentation"] = seg_u8

    gtv_qc: dict[str, Any] = {"applied": False}
    if seed_ijk is not None or keep_single_gtv:
        seg_u8, gtv_qc = _filter_gtv_components(
            seg_u8,
            tumor_id=tumor_id,
            seed_ijk=seed_ijk,
            keep_single_gtv=bool(keep_single_gtv),
        )
        res["segmentation"] = seg_u8

    gtv_dropped = int(gtv_qc.get("dropped_voxels", 0)) > 0
    if visc_changed or gtv_dropped:
        extra_sync: list[tuple[int, str]] = []
        if bladder_id is not None and int(visc_qc.get("reassigned_to_bladder_voxels", 0)) > 0:
            extra_sync.append((int(bladder_id), bladder_name))
        _sync_filtered_gtv_files(
            seg_u8,
            tumor_id=tumor_id,
            tumor_name=tumor_name,
            spacing_xyz=sp_xyz,
            seg_nifti_path=Path(out_seg_path),
            per_structure_dir=Path(per_structure_dir) if per_structure_dir else None,
            dose_ready_dir=Path(dose_ready_dir) if dose_ready_dir else None,
            report=res,
            gtv_qc=gtv_qc,
            extra_structures=extra_sync,
            visceral_qc=visc_qc,
        )

    res["labels"] = engine_labels
    res["preset"] = str(preset)
    res["tumor_threshold"] = eff_thresh
    res["min_tumor_vol_mm3"] = eff_min_vol
    res["gtv_filter_qc"] = gtv_qc
    res["visceral_gtv_filter_qc"] = visc_qc
    return res


def run_mouseseg_segmentation(
    *,
    hu_zyx: np.ndarray | None = None,
    spacing_mm: tuple[float, float, float] | None = None,
    origin_mm: tuple[float, float, float] | None = None,
    fgn: tuple[Sequence[float], Sequence[float], Sequence[float]] | None = None,
    source_nifti_path: str | Path | None = None,
    ct_nifti_unmodified: bool = False,
    nifti_qfac: float = 1.0,
    case_dir: str | Path | None = None,
    model_variant_or_path: str | Path | None = None,
    intra_op_threads: int = 4,
    inter_op_threads: int = 1,
    graph_opt_level: str = "all",
    batch_size: int = 16,
    tumor_threshold: float | None = None,
    conflict_policy: str = "protect_internal_oars",
    min_tumor_vol_mm3: float | None = None,
    tumor_preset: str = "gtv_sensitivity",
    keep_single_gtv: bool = False,
    seed_zyx: tuple[int, int, int] | None = None,
    enable_body_crop: bool = True,
    orientation_mode: str = "auto",
    include_body_in_tps_volume: bool = True,
    write_per_structure: bool = True,
    prepare_kv_dose_inputs: bool = True,
    postprocess_mode: str = "off",
    smooth_sigma_mm: float = 0.25,
    calibrate_volume: bool = True,
    fill_holes: bool = True,
    min_island_mm3: float = 0.5,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> MouseSegRunOutput:
    """Run pure-CPU MouseSeg 12-class OAR/GTV segmentation and optional kV dose prep."""
    _check_cancel(cancel_event)
    wall_t0 = time.perf_counter()
    if progress_cb is not None:
        progress_cb(0, 3)

    eff_thresh, eff_min_vol = resolve_mouseseg_preset(tumor_preset, tumor_threshold, min_tumor_vol_mm3)

    io_cfg = _prepare_mouseseg_case_io(
        hu_zyx=hu_zyx,
        spacing_mm=spacing_mm,
        origin_mm=origin_mm,
        fgn=fgn,
        source_nifti_path=source_nifti_path,
        ct_nifti_unmodified=ct_nifti_unmodified,
        nifti_qfac=nifti_qfac,
        case_dir=case_dir,
        include_body_in_tps_volume=include_body_in_tps_volume,
        write_per_structure=write_per_structure,
        prepare_kv_dose_inputs=prepare_kv_dose_inputs,
    )
    _check_cancel(cancel_event)

    engine = get_mouseseg_engine(
        onnx_path=model_variant_or_path,
        intra_op_threads=intra_op_threads,
        inter_op_threads=inter_op_threads,
        graph_opt_level=graph_opt_level,
        batch_size=batch_size,
        tumor_threshold=eff_thresh,
        conflict_policy=conflict_policy,
        min_tumor_vol_mm3=eff_min_vol,
        enable_body_crop=enable_body_crop,
        orientation_mode=orientation_mode,
    )
    if progress_cb is not None:
        progress_cb(1, 3)
    _check_cancel(cancel_event)

    pp_enabled = str(postprocess_mode or "off").strip().lower() != "off"
    res = engine.predict_volume(
        input_path=io_cfg["input_nifti_path"],
        output_path=io_cfg["seg_nifti_path"],
        per_structure_dir=(None if pp_enabled else io_cfg["per_structure_dir"]),
        return_segmentation_array=True,
        orientation_mode=orientation_mode,
        body_mask_path=io_cfg["body_mask_path"],
        dose_ready_dir=(None if pp_enabled else io_cfg["dose_ready_dir"]),
    )
    _check_cancel(cancel_event)
    if progress_cb is not None:
        progress_cb(2, 3)

    seg_native = res.pop("segmentation")
    engine_labels = get_mouseseg_labels_from_engine(engine, include_body=False)
    tumor_id = int(getattr(engine, "tumor_label_id", 12))
    out = _assemble_mouseseg_output(
        io_cfg=io_cfg,
        seg_native=seg_native,
        report=res,
        model_path=Path(engine.onnx_path),
        include_body_in_tps_volume=include_body_in_tps_volume,
        engine_labels=engine_labels,
        tumor_id=tumor_id,
        keep_single_gtv=keep_single_gtv,
        seed_zyx=seed_zyx,
        conflict_policy=conflict_policy,
        postprocess_mode=postprocess_mode,
        smooth_sigma_mm=smooth_sigma_mm,
        calibrate_volume=calibrate_volume,
        fill_holes=fill_holes,
        min_island_mm3=min_island_mm3,
        wall_t0=wall_t0,
    )
    if progress_cb is not None:
        progress_cb(3, 3)
    return out


def run_mouseseg_cli(
    *,
    hu_zyx: np.ndarray | None = None,
    spacing_mm: tuple[float, float, float] | None = None,
    origin_mm: tuple[float, float, float] | None = None,
    fgn: tuple[Sequence[float], Sequence[float], Sequence[float]] | None = None,
    source_nifti_path: str | Path | None = None,
    ct_nifti_unmodified: bool = False,
    nifti_qfac: float = 1.0,
    case_dir: str | Path | None = None,
    model_variant_or_path: str | Path | None = None,
    intra_op_threads: int = 4,
    inter_op_threads: int = 1,
    graph_opt_level: str = "all",
    batch_size: int = 16,
    tumor_threshold: float | None = None,
    conflict_policy: str = "protect_internal_oars",
    min_tumor_vol_mm3: float | None = None,
    tumor_preset: str = "gtv_sensitivity",
    keep_single_gtv: bool = False,
    seed_zyx: tuple[int, int, int] | None = None,
    enable_body_crop: bool = True,
    orientation_mode: str = "auto",
    include_body_in_tps_volume: bool = True,
    write_per_structure: bool = True,
    prepare_kv_dose_inputs: bool = True,
    postprocess_mode: str = "off",
    smooth_sigma_mm: float = 0.25,
    calibrate_volume: bool = True,
    fill_holes: bool = True,
    min_island_mm3: float = 0.5,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> MouseSegRunOutput:
    """Invoke standalone ``segment_mouse.py`` via subprocess and parse ``seg_report.json``."""
    import nibabel as nib

    _check_cancel(cancel_event)
    wall_t0 = time.perf_counter()
    eff_thresh, eff_min_vol = resolve_mouseseg_preset(tumor_preset, tumor_threshold, min_tumor_vol_mm3)
    script = _current_mouseseg_root() / "segment_mouse.py"
    if not script.is_file():
        raise FileNotFoundError(f"MouseSeg CLI script not found: {script}")
    if progress_cb is not None:
        progress_cb(0, 3)

    resolved_model = resolve_mouseseg_model_path(model_variant_or_path)
    io_cfg = _prepare_mouseseg_case_io(
        hu_zyx=hu_zyx,
        spacing_mm=spacing_mm,
        origin_mm=origin_mm,
        fgn=fgn,
        source_nifti_path=source_nifti_path,
        ct_nifti_unmodified=ct_nifti_unmodified,
        nifti_qfac=nifti_qfac,
        case_dir=case_dir,
        include_body_in_tps_volume=include_body_in_tps_volume,
        write_per_structure=write_per_structure,
        prepare_kv_dose_inputs=prepare_kv_dose_inputs,
    )
    report_path = io_cfg["case_dir"] / "seg_report.json"

    cmd = [
        sys.executable,
        str(script),
        "--input", str(io_cfg["input_nifti_path"]),
        "--output", str(io_cfg["seg_nifti_path"]),
        "--device", "cpu",
        "--model", str(resolved_model),
        "--threads", str(max(1, int(intra_op_threads))),
        "--batch-size", str(max(1, int(batch_size))),
        "--tumor-threshold", str(float(eff_thresh)),
        "--conflict-policy", str(conflict_policy),
        "--min-tumor-vol-mm3", str(float(eff_min_vol)),
        "--graph-opt", str(graph_opt_level),
        "--orientation-mode", str(orientation_mode),
        "--report", str(report_path),
        "--quiet",
    ]
    pp_enabled = str(postprocess_mode or "off").strip().lower() != "off"
    if not enable_body_crop:
        cmd.append("--no-body-crop")
    if (not pp_enabled) and io_cfg["per_structure_dir"] is not None:
        cmd.extend(["--per-structure-dir", str(io_cfg["per_structure_dir"])])
    if io_cfg["body_mask_path"] is not None:
        cmd.extend(["--body-mask", str(io_cfg["body_mask_path"])])
    if (not pp_enabled) and io_cfg["dose_ready_dir"] is not None:
        cmd.extend(["--dose-ready-dir", str(io_cfg["dose_ready_dir"])])

    if progress_cb is not None:
        progress_cb(1, 3)

    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": str(max(1, int(intra_op_threads))),
    }
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise SegmentationCancelled("MouseSeg CLI segmentation cancelled.")
        time.sleep(0.08)

    if proc.returncode != 0:
        err_txt = (proc.stderr.read() if proc.stderr else "").strip()
        raise RuntimeError(f"MouseSeg CLI exited with code {proc.returncode}: {err_txt}")
    if progress_cb is not None:
        progress_cb(2, 3)

    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    seg_img = nib.load(str(io_cfg["seg_nifti_path"]))
    seg_native = np.asanyarray(seg_img.dataobj).astype(np.uint8)
    cli_labels = _labels_from_cli_report(report)
    tumor_id = next(
        (cid for cid, meta in cli_labels.items() if str(meta.get("name", "")).lower() == "subcutaneous_tumor"),
        12,
    )
    out = _assemble_mouseseg_output(
        io_cfg=io_cfg,
        seg_native=seg_native,
        report=report,
        model_path=resolved_model,
        include_body_in_tps_volume=include_body_in_tps_volume,
        engine_labels=cli_labels,
        tumor_id=tumor_id,
        keep_single_gtv=keep_single_gtv,
        seed_zyx=seed_zyx,
        conflict_policy=conflict_policy,
        postprocess_mode=postprocess_mode,
        smooth_sigma_mm=smooth_sigma_mm,
        calibrate_volume=calibrate_volume,
        fill_holes=fill_holes,
        min_island_mm3=min_island_mm3,
        wall_t0=wall_t0,
    )
    if progress_cb is not None:
        progress_cb(3, 3)
    return out
