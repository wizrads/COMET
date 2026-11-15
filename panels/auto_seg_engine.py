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
import tempfile
import threading
import time
from typing import Any, Callable

import numpy as np
from scipy import ndimage as ndi
import SimpleITK as sitk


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
    cpu_threads: int = 2
    full_volume: bool = False
    patch_xyz: tuple[int, int, int] = (96, 96, 96)
    overlap: float = 0.25
    axis_order: str = "ZYX"
    binary_threshold: float = 0.50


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
    model_path: str | Path, *, device: str = "cpu", cpu_threads: int = 2, arch_hint: str = "Auto / TorchScript", fallback_out_channels: int = 2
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


def build_onnx_predictor(model_path: str | Path, *, cpu_threads: int = 2) -> tuple[Callable[[np.ndarray], np.ndarray], int]:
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
    cpu_threads: int = 2,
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
