"""Preclinical mouse CT auto-segmentation extension panel for FLASH TPS.

Supports CPU-first 3D inference with PyTorch/TorchScript, MONAI ``state_dict``
checkpoints, ONNX Runtime, nnU-Net v2 or custom CLI commands, and a zero-weight
built-in mouse body, lung, and skeleton HU segmenter, with interactive 2D slice
preview, morphological cleanup, NIfTI labelmap export, and one-click import into
the ``CT`` and ``DVH`` tabs via ``self.workspace.import_structures()``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping, Sequence
import dataclasses
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter,
    QStyleOptionButton, QStyleOptionToolButton, QTableWidget, QTableWidgetItem,
    QToolButton, QVBoxLayout, QWidget,
)

import icons
from panels import auto_seg_engine as seg_engine
from panels import contour_postprocess as cpp
from panels.base import BasePanel, NoScrollDoubleSpinBox, NoScrollSpinBox
from panels.figures import (
    apply_mpl_theme, format_volume_cc, legible_color, safe_tight_layout, style_mpl_toolbar,
)
import theme

_REPO_ROOT = Path(__file__).resolve().parent.parent

_MOUSESEG_BACKEND_LABEL = "MouseSeg CPU (12 OAR + GTV + kV)"
_MOUSESEG_VARIANTS: tuple[tuple[str, str], ...] = (
    ("Clean 2.5D INT8", "clean_int8"),
    ("Low-Dose 2D INT8", "degraded_int8"),
    ("Clean 2.5D FP32", "clean_fp32"),
    ("Custom (.onnx)", "custom"),
)
_MOUSESEG_TUMOR_PRESETS: tuple[tuple[str, str, float | None, float | None, bool | None], ...] = (
    ("GTV Sensitivity", "gtv_sensitivity", 0.010, 15.0, True),
    ("GTV Small Lesion", "gtv_small_lesion", 0.010, 5.0, True),
    ("GTV Conformal", "gtv_conformal", 0.900, 15.0, None),
    ("Healthy Screening", "healthy_screening", 0.995, 30.0, None),
    ("Custom", "custom", None, None, None),
)
_POSTPROCESS_MODES: tuple[tuple[str, str], ...] = (
    ("Calibrated Smooth", "calibrated"),
    ("Gaussian SDF", "gaussian"),
    ("Morphology Clean", "morphological"),
    ("Off (Raw)", "off"),
)

_WINDOW_PRESETS: dict[str, tuple[float, float] | None] = {
    "Soft Tissue": (-160.0, 240.0),
    "Lung": (-1350.0, 150.0),
    "Bone": (-450.0, 1050.0),
    "Auto": None,
}

_TABLE_COLS = (
    "Import", "Label", "Structure Name", "Largest CC",
    "Volume (mm³)", "Volume (cm³)", "Mean HU",
)


class _AmpPushButton(QPushButton):
    """QPushButton that renders literal '&' without mnemonic underlining."""

    def initStyleOption(self, option: QStyleOptionButton) -> None:
        super().initStyleOption(option)
        if "&" in option.text:
            option.text = option.text.replace("&", "&&")


class _AmpSectionButton(QToolButton):
    """Collapsible section header QToolButton that renders literal '&'."""

    def initStyleOption(self, option: QStyleOptionToolButton) -> None:
        super().initStyleOption(option)
        if "&" in option.text:
            option.text = option.text.replace("&", "&&")


class _WorkerSignals(QObject):
    progress = Signal(int, int)
    finished = Signal(object, object, float, object)
    cancelled = Signal()
    failed = Signal(str)


class _SmoothingWorker(QThread):
    """Background worker for off-UI-thread SDF smoothing, case sync, and HU stats."""

    progress = Signal(int, int)
    finished_ok = Signal(object, object, object, object, object, float)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        *,
        raw_masks: _LabelVolumeMaskMap,
        entries: dict[int, dict[str, Any]],
        spacing_xyz: tuple[float, float, float],
        hu_zyx: np.ndarray | None,
        pp_cfg: cpp.ContourPostprocessConfig,
        body_mask_zyx: np.ndarray | None,
        body_lid: int | None,
        mouseseg_output: seg_engine.MouseSegRunOutput | None,
        ct_nifti_unmodified: bool,
        ct_nifti_path: str,
        nifti_qfac: float,
        cancel_event: threading.Event,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._raw_masks = raw_masks
        self._entries = entries
        self._spacing_xyz = spacing_xyz
        self._hu_zyx = hu_zyx
        self._pp_cfg = pp_cfg
        self._body_mask_zyx = body_mask_zyx
        self._body_lid = body_lid
        self._mouseseg_output = mouseseg_output
        self._ct_nifti_unmodified = ct_nifti_unmodified
        self._ct_nifti_path = ct_nifti_path
        self._nifti_qfac = nifti_qfac
        self._cancel_event = cancel_event

    def run(self) -> None:
        t0 = time.monotonic()
        try:
            self.progress.emit(0, 3)
            if self._cancel_event.is_set():
                self.cancelled.emit()
                return

            post_masks, pp_report, upd_body_zyx = _apply_contour_postprocess(
                self._raw_masks,
                self._entries,
                self._spacing_xyz,
                self._pp_cfg,
                body_mask_zyx=self._body_mask_zyx,
                body_lid=self._body_lid,
            )
            if self._cancel_event.is_set():
                self.cancelled.emit()
                return
            self.progress.emit(1, 3)

            sync_res: dict[str, Any] | None = None
            if self._mouseseg_output is not None:
                sync_res = AutoSegmentationPanel._sync_case_files_for_bundle(
                    self._mouseseg_output,
                    self._ct_nifti_unmodified,
                    post_masks,
                    upd_body_zyx,
                    self._spacing_xyz,
                    pp_report,
                    ct_nifti_path=self._ct_nifti_path,
                    nifti_qfac=self._nifti_qfac,
                    max_workers=self._pp_cfg.max_workers,
                )
            if self._cancel_event.is_set():
                self.cancelled.emit()
                return
            self.progress.emit(2, 3)

            stats, best_slices = _compute_all_structure_stats(
                post_masks,
                self._hu_zyx,
                self._spacing_xyz,
                sorted(self._entries),
            )
            if self._cancel_event.is_set():
                self.cancelled.emit()
                return
            self.progress.emit(3, 3)
            self.finished_ok.emit(
                post_masks,
                pp_report,
                sync_res,
                stats,
                best_slices,
                time.monotonic() - t0,
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class _LabelVolumeMaskMap(MutableMapping[int, np.ndarray]):
    """Memory-compact mapping over a single uint8 3D label volume.

    Exposes per-structure binary ``uint8`` masks on demand via ``vol == lid``
    (and ``vol > 0`` for an enclosing body label) so 13 structures occupy one
    compact 3D array (~107 MB on 0.08 mm micro-CT) instead of 13 separate arrays.
    """

    def __init__(
        self,
        label_vol: np.ndarray | None = None,
        present_ids: Sequence[int] = (),
        *,
        body_lid: int | None = None,
        extra: dict[int, np.ndarray] | None = None,
    ) -> None:
        self.label_vol: np.ndarray | None = label_vol
        self.body_lid: int | None = int(body_lid) if body_lid is not None else None
        self._extra: dict[int, np.ndarray] = dict(extra) if extra else {}
        ids_set = {int(k) for k in present_ids} | {int(k) for k in self._extra}
        self._present_ids: list[int] = sorted(ids_set)
        self._present_set: set[int] = ids_set

    def _sync_ids(self, new_id: int | None = None) -> None:
        if new_id is not None:
            self._present_set.add(int(new_id))
        self._present_ids = sorted(self._present_set)

    def __len__(self) -> int:
        return len(self._present_ids)

    def __iter__(self) -> Iterator[int]:
        return iter(self._present_ids)

    def __contains__(self, lid: object) -> bool:
        try:
            return int(lid) in self._present_set
        except (TypeError, ValueError):
            return False

    def __getitem__(self, lid: int) -> np.ndarray:
        key = int(lid)
        if key in self._extra:
            return self._extra[key]
        if key not in self._present_set or self.label_vol is None:
            raise KeyError(lid)
        if self.body_lid is not None and key == self.body_lid:
            return (self.label_vol > 0).astype(np.uint8)
        return (self.label_vol == key).astype(np.uint8)

    def __setitem__(self, lid: int, arr: np.ndarray) -> None:
        key = int(lid)
        u8 = np.asarray(arr, dtype=np.uint8)
        if self.label_vol is None and 1 <= key <= 255 and key != self.body_lid:
            self.label_vol = np.where(u8 > 0, np.uint8(key), np.uint8(0))
        elif (
            self.label_vol is not None
            and self.label_vol.shape == u8.shape
            and 1 <= key <= 255
            and key != self.body_lid
            and self._extra.get(key) is None
            and not np.any((self.label_vol > 0) & (u8 > 0))
        ):
            self.label_vol[u8 > 0] = np.uint8(key)
        else:
            self._extra[key] = u8
        self._sync_ids(key)

    def __delitem__(self, lid: int) -> None:
        key = int(lid)
        if key not in self._present_set:
            raise KeyError(lid)
        self._extra.pop(key, None)
        if self.label_vol is not None and key != self.body_lid:
            self.label_vol[self.label_vol == key] = 0
        self._present_set.discard(key)
        self._sync_ids()

    def clear(self) -> None:
        self.label_vol = None
        self.body_lid = None
        self._extra.clear()
        self._present_ids.clear()
        self._present_set.clear()

    def clone(self) -> "_LabelVolumeMaskMap":
        return _LabelVolumeMaskMap(
            self.label_vol.copy() if self.label_vol is not None else None,
            list(self._present_ids),
            body_lid=self.body_lid,
            extra={k: v.copy() for k, v in self._extra.items()},
        )


def _pack_masks_to_vol_map(
    masks: dict[int, np.ndarray] | _LabelVolumeMaskMap,
    *,
    body_lid: int | None = None,
    drop_source: bool = False,
) -> _LabelVolumeMaskMap:
    """Pack per-structure masks into a single compact uint8 label volume map."""
    if isinstance(masks, _LabelVolumeMaskMap):
        return masks
    if not masks:
        return _LabelVolumeMaskMap()

    lids = sorted(int(k) for k in masks)
    sample = next((masks[k] for k in lids if masks[k] is not None), None)
    if sample is None:
        return _LabelVolumeMaskMap()

    shape_zyx = sample.shape
    max_id = max(lids)
    dtype = np.uint8 if max_id <= 255 else np.uint16
    label_vol = np.zeros(shape_zyx, dtype=dtype)
    extra: dict[int, np.ndarray] = {}
    present_ids: list[int] = []

    for lid in lids:
        if body_lid is not None and lid == body_lid:
            continue
        arr = masks.pop(lid) if drop_source else masks.get(lid)
        if arr is None:
            continue
        present_ids.append(lid)
        m = np.asarray(arr) > 0
        if not np.any(m):
            continue
        if np.any(label_vol[m] > 0):
            extra[lid] = np.asarray(arr, dtype=np.uint8)
        else:
            label_vol[m] = lid

    eff_body_lid: int | None = None
    if body_lid is not None and body_lid in masks:
        b_arr = masks.pop(body_lid) if drop_source else masks.get(body_lid)
        present_ids.append(int(body_lid))
        if b_arr is not None:
            b_m = np.asarray(b_arr) > 0
            if np.any((label_vol > 0) & (~b_m)):
                extra[int(body_lid)] = np.asarray(b_arr, dtype=np.uint8)
                label_vol[b_m & (label_vol == 0)] = int(body_lid)
            else:
                label_vol[b_m & (label_vol == 0)] = int(body_lid)
                eff_body_lid = int(body_lid)

    return _LabelVolumeMaskMap(label_vol, present_ids, body_lid=eff_body_lid, extra=extra)


def _compute_all_structure_stats(
    masks_map: Mapping[int, np.ndarray],
    hu_zyx: np.ndarray | None,
    spacing_xyz: tuple[float, float, float],
    lids: Sequence[int],
) -> tuple[dict[int, dict[str, float | int]], dict[int, int]]:
    """Compute per-structure voxels, volumes, mean HU, and best slices in one vectorized pass."""
    vox_vol_mm3 = abs(float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2]))
    stats: dict[int, dict[str, float | int]] = {}
    best_slices: dict[int, int] = {}
    if not lids:
        return stats, best_slices

    if isinstance(masks_map, _LabelVolumeMaskMap) and masks_map.label_vol is not None:
        lbl = masks_map.label_vol
        body_lid = masks_map.body_lid
        extra = masks_map._extra
        max_id = max([int(k) for k in lids] + [int(body_lid) if body_lid is not None else 0])

        z_any = np.any(lbl, axis=(1, 2)) if lbl.size else np.zeros(0, dtype=bool)
        if np.any(z_any):
            z_idx = np.flatnonzero(z_any)
            z0, z1 = int(z_idx[0]), int(z_idx[-1]) + 1
            sub_lbl = lbl[z0:z1]
            sub_hu = hu_zyx[z0:z1] if (hu_zyx is not None and hu_zyx.shape == lbl.shape) else None
            max_id = max(max_id, int(sub_lbl.max()))
            flat_lbl = sub_lbl.ravel()
            counts = np.bincount(flat_lbl, minlength=max_id + 1)
            hu_sums = (
                np.bincount(flat_lbl, weights=sub_hu.ravel(), minlength=max_id + 1)
                if sub_hu is not None
                else None
            )

            non_body = (sub_lbl > 0) & (sub_lbl != body_lid) if body_lid is not None else (sub_lbl > 0)
            if not np.any(non_body):
                non_body = sub_lbl > 0
            if np.any(non_body):
                best_slices[0] = z0 + int(np.argmax(np.count_nonzero(non_body, axis=(1, 2))))
                best_slices[1] = int(np.argmax(np.count_nonzero(non_body, axis=(0, 2))))
                best_slices[2] = int(np.argmax(np.count_nonzero(non_body, axis=(0, 1))))
        else:
            counts = np.zeros(max_id + 1, dtype=np.int64)
            hu_sums = None

        for lid in lids:
            if lid in extra:
                m = extra[lid] > 0
                vox = int(np.count_nonzero(m))
                mean_hu = float(np.mean(hu_zyx[m])) if (vox > 0 and hu_zyx is not None and hu_zyx.shape == m.shape) else 0.0
            elif body_lid is not None and lid == body_lid:
                vox = int(np.sum(counts[1:]))
                mean_hu = float(np.sum(hu_sums[1:]) / vox) if (vox > 0 and hu_sums is not None) else 0.0
            else:
                vox = int(counts[lid]) if lid < counts.size else 0
                mean_hu = float(hu_sums[lid] / vox) if (vox > 0 and hu_sums is not None and lid < hu_sums.size) else 0.0
            vol_mm3 = float(vox * vox_vol_mm3)
            stats[int(lid)] = {
                "voxels": vox,
                "volume_mm3": vol_mm3,
                "volume_cc": vol_mm3 / 1000.0,
                "mean_hu": mean_hu,
            }
        return stats, best_slices

    for lid in lids:
        m = masks_map.get(lid)
        if m is not None and hu_zyx is not None:
            met = seg_engine.compute_structure_metrics(hu_zyx, m, spacing_xyz)
            stats[int(lid)] = {
                "voxels": int(np.count_nonzero(m)),
                "volume_mm3": float(met["volume_mm3"]),
                "volume_cc": float(met["volume_cc"]),
                "mean_hu": float(met["mean_hu"]),
            }
        else:
            stats[int(lid)] = {"voxels": 0, "volume_mm3": 0.0, "volume_cc": 0.0, "mean_hu": 0.0}
    return stats, best_slices


def _swatch_icon(rgb: tuple[float, float, float]) -> QIcon:
    pix = QPixmap(12, 12)
    r, g, b = (max(0, min(255, int(round(float(c) * 255.0)))) for c in rgb[:3])
    pix.fill(QColor(r, g, b))
    return QIcon(pix)


def _mps_available() -> bool:
    try:
        import torch
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def _sanitize_ui_text(text: str) -> str:
    """Ensure dynamic QC strings never introduce forbidden UI tokens."""
    out = str(text or "")
    out = out.replace("...", "…").replace("->", ":").replace("→", ":")
    return out


def _format_qc_warning(text: str) -> str:
    """Strip CLI flag hints and forbidden UI tokens from QC warnings for GUI display."""
    out = _sanitize_ui_text(text)
    out = re.sub(
        r"\s*[;.]?\s*\b[Uu]se\s+--[\w-]+(?:\s+[A-Za-z0-9_]+)?(?:\s+or\s+--[\w-]+(?:\s+[A-Za-z0-9_]+)?)*\.?",
        "",
        out,
    )
    out = re.sub(r"\s*--[\w-]+(?:\s+[A-Za-z0-9_]+)?", "", out)
    out = re.sub(r"\s{2,}", " ", out).strip(" ;,")
    if out and out[-1] not in ".!?":
        out += "."
    return out


def _apply_contour_postprocess(
    raw_masks: dict[int, np.ndarray] | _LabelVolumeMaskMap,
    entries: dict[int, dict[str, Any]],
    spacing_xyz: tuple[float, float, float],
    pp_cfg: cpp.ContourPostprocessConfig,
    *,
    body_mask_zyx: np.ndarray | None = None,
    body_lid: int | None = None,
) -> tuple[_LabelVolumeMaskMap, dict[str, Any], np.ndarray | None]:
    """Run SDF contour post-processing on cached raw masks without re-running inference."""
    if not raw_masks:
        return _LabelVolumeMaskMap(), {"mode": pp_cfg.mode, "sigma_mm": pp_cfg.sigma_mm, "max_abs_volume_drift_pct": 0.0, "per_structure": {}}, body_mask_zyx

    raw_map = (
        raw_masks
        if isinstance(raw_masks, _LabelVolumeMaskMap)
        else _pack_masks_to_vol_map(raw_masks, body_lid=body_lid)
    )
    present_lids = sorted(int(k) for k in raw_map)

    if pp_cfg.mode == "off":
        post_map = raw_map.clone()
        for lid in present_lids:
            ent = entries.get(lid) or {}
            if ent.get("largest_cc", False):
                if lid in post_map._extra:
                    post_map._extra[lid] = seg_engine.postprocess_mask(
                        post_map._extra[lid], spacing_xyz, keep_largest_cc=True, min_island_mm3=0.0, fill_holes_3d=False
                    )
                elif post_map.label_vol is not None and lid != post_map.body_lid:
                    m_cur = post_map.label_vol == lid
                    if np.any(m_cur):
                        m_lcc = seg_engine.postprocess_mask(
                            m_cur, spacing_xyz, keep_largest_cc=True, min_island_mm3=0.0, fill_holes_3d=False
                        )
                        dropped = m_cur & (m_lcc == 0)
                        if np.any(dropped):
                            post_map.label_vol[dropped] = np.uint8(
                                post_map.body_lid if post_map.body_lid is not None else 0
                            )
                elif post_map.label_vol is not None and lid == post_map.body_lid:
                    b_lcc = seg_engine.postprocess_mask(
                        post_map.label_vol > 0, spacing_xyz, keep_largest_cc=True, min_island_mm3=0.0, fill_holes_3d=False
                    )
                    post_map.label_vol[b_lcc == 0] = 0
        report: dict[str, Any] = {
            "mode": "off",
            "sigma_mm": float(pp_cfg.sigma_mm),
            "calibrate_volume": bool(pp_cfg.calibrate_volume),
            "fill_holes": bool(pp_cfg.fill_holes),
            "min_island_mm3": float(pp_cfg.min_island_mm3),
            "max_abs_volume_drift_pct": 0.0,
            "per_structure": {},
        }
        return post_map, report, body_mask_zyx

    if raw_map.label_vol is not None and not raw_map._extra:
        label_vol_zyx = raw_map.label_vol.copy()
        pp_labels: dict[int, dict[str, Any]] = {}
        if body_lid is not None:
            if body_mask_zyx is not None and np.any(body_mask_zyx):
                label_vol_zyx[(np.asarray(body_mask_zyx) > 0) & (label_vol_zyx == 0)] = body_lid
            if np.any(label_vol_zyx == body_lid):
                b_name = (entries.get(body_lid) or {}).get("name") or "body"
                pp_labels[int(body_lid)] = {"name": str(b_name)}
        for lid in present_lids:
            if body_lid is not None and lid == body_lid:
                continue
            pp_labels[int(lid)] = {"name": str((entries.get(lid) or {}).get("name") or f"Organ_{lid}")}
    else:
        sample_arr = next(iter(raw_map.values()))
        shape_zyx = sample_arr.shape
        max_id = max(present_lids + ([int(body_lid)] if body_lid is not None else [0]))
        dtype = np.uint8 if max_id <= 255 else np.uint16
        label_vol_zyx = np.zeros(shape_zyx, dtype=dtype)
        pp_labels = {}

        if body_lid is not None:
            b_arr = raw_map.get(body_lid)
            if b_arr is None:
                b_arr = body_mask_zyx
            if b_arr is not None and np.any(b_arr):
                label_vol_zyx[np.asarray(b_arr) > 0] = body_lid
                b_name = (entries.get(body_lid) or {}).get("name") or "body"
                pp_labels[int(body_lid)] = {"name": str(b_name)}

        for lid in present_lids:
            if body_lid is not None and lid == body_lid:
                continue
            arr = raw_map[lid]
            if arr is not None and np.any(arr):
                label_vol_zyx[np.asarray(arr) > 0] = lid
                pp_labels[int(lid)] = {"name": str((entries.get(lid) or {}).get("name") or f"Organ_{lid}")}

    spacing_zyx = (float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0]))
    eff_body_lid = body_lid if (body_lid is not None and np.any(label_vol_zyx == body_lid)) else None
    pp_vol_zyx, report = cpp.postprocess_label_volume(
        label_vol_zyx,
        spacing_zyx,
        labels=pp_labels,
        config=pp_cfg,
        body_label_id=eff_body_lid,
    )

    for lid in present_lids:
        if eff_body_lid is not None and lid == eff_body_lid:
            continue
        if (entries.get(lid) or {}).get("largest_cc", False):
            m_cur = pp_vol_zyx == lid
            if np.any(m_cur):
                m_lcc = seg_engine.postprocess_mask(
                    m_cur, spacing_xyz, keep_largest_cc=True, min_island_mm3=0.0, fill_holes_3d=False
                )
                dropped = m_cur & (m_lcc == 0)
                if np.any(dropped):
                    pp_vol_zyx[dropped] = np.uint8(eff_body_lid if eff_body_lid is not None else 0)

    post_map = _LabelVolumeMaskMap(
        pp_vol_zyx,
        present_lids,
        body_lid=eff_body_lid if (eff_body_lid is not None and eff_body_lid in present_lids) else None,
    )
    updated_body = (pp_vol_zyx > 0).astype(np.uint8) if eff_body_lid is not None else body_mask_zyx
    return post_map, report, updated_body


class AutoSegmentationPanel(BasePanel):
    """Preclinical mouse CT auto-segmentation, preview, and structure import tab."""

    key = "seg"
    title = "Segmentation"
    icon_name = "contours"
    auto_mount = True

    def _build(self) -> None:
        self._ct_hu: np.ndarray | None = None
        self._ct_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._ct_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._ct_image_id: int | None = None
        self._cached_ct_signature: tuple[Any, ...] | None = None
        self._loaded_labels: dict[int, dict[str, Any]] = {}
        self._raw_masks: _LabelVolumeMaskMap = _LabelVolumeMaskMap()
        self._post_masks: _LabelVolumeMaskMap = _LabelVolumeMaskMap()
        self._entries: dict[int, dict[str, Any]] = {}
        self._structure_stats: dict[int, dict[str, float | int]] = {}
        self._best_slice_cache: dict[int, int] = {}
        self._model_path: str = ""
        self._cancel_event: threading.Event | None = None
        self._worker_thread: threading.Thread | None = None
        self._smoothing_worker: _SmoothingWorker | None = None
        self._run_t0: float = 0.0
        self._last_prog_ui: float = 0.0
        self._updating_table: bool = False
        self._dirty: bool = True
        self._ms_custom_model_path: str = ""
        self._mouseseg_output: seg_engine.MouseSegRunOutput | None = None
        self._raw_body_mask_zyx: np.ndarray | None = None
        self._last_case_dir: str = ""
        self._last_dose_ready_dir: str = ""
        self._last_ct_nifti_path: str = ""
        self._last_ct_nifti_unmodified: bool = False
        self._last_nifti_qfac: float = 1.0
        self._orientation_qc: dict[str, Any] | None = None
        self._dose_prep_summary: dict[str, Any] | None = None
        self._postprocess_report: dict[str, Any] | None = None
        self._study_dir: Path | None = None
        self._suppress_post_signals: bool = False
        self._suppress_preset_signals: bool = False
        self._tumor_seed_zyx: tuple[int, int, int] | None = None

        self._preview_ax = None
        self._ct_im = None
        self._ovl_im = None
        self._seed_marker = None
        self._seed_marker_bg = None
        self._preview_title = None
        self._preview_legend = None
        self._preview_layout_key: tuple[Any, ...] | None = None
        self._preview_legend_key: tuple[Any, ...] | None = None
        self._display_label_zyx: np.ndarray | None = None
        self._display_label_dirty: bool = True
        self._display_lut_dirty: bool = True
        self._display_rgb_lut: np.ndarray | None = None
        self._display_fill_lut: np.ndarray | None = None
        self._display_remap: np.ndarray | None = None
        self._display_names: dict[int, str] = {}
        self._display_colors: dict[int, tuple[float, float, float]] = {}
        self._preview_pending: bool = False
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(12)
        self._preview_timer.timeout.connect(self.flush_preview)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # ── Left workspace: 2D Slice Preview + 1 Hz Status Strip + Organ Table
        left_split = QSplitter(Qt.Vertical)
        preview_box = QWidget()
        preview_lay = QVBoxLayout(preview_box)
        preview_lay.setContentsMargins(0, 0, 0, 0)
        preview_lay.setSpacing(0)

        bar = QWidget()
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(8, 6, 8, 4)
        bar_lay.setSpacing(8)
        self.orient_combo = QComboBox()
        self.orient_combo.addItems(["Axial", "Coronal", "Sagittal"])
        self.orient_combo.currentIndexChanged.connect(self._on_orientation_changed)
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setRange(0, 0)
        self.slice_slider.valueChanged.connect(self._on_slice_changed)
        self.slice_slider.sliderReleased.connect(self.flush_preview)
        self.slice_lbl = QLabel("0 / 0")
        self.slice_lbl.setMinimumWidth(58)
        self.win_combo = QComboBox()
        self.win_combo.addItems(list(_WINDOW_PRESETS.keys()))
        self.win_combo.currentIndexChanged.connect(self._redraw_preview)
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(45)
        self.opacity_slider.setMaximumWidth(96)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self.opacity_slider.sliderReleased.connect(self.flush_preview)
        self.opacity_lbl = QLabel("45%")
        self.opacity_lbl.setMinimumWidth(34)

        bar_lay.addWidget(QLabel("Plane:"))
        bar_lay.addWidget(self.orient_combo)
        bar_lay.addWidget(QLabel("Slice:"))
        bar_lay.addWidget(self.slice_slider, 1)
        bar_lay.addWidget(self.slice_lbl)
        bar_lay.addWidget(QLabel("Window:"))
        bar_lay.addWidget(self.win_combo)
        bar_lay.addWidget(QLabel("Overlay:"))
        bar_lay.addWidget(self.opacity_slider)
        bar_lay.addWidget(self.opacity_lbl)
        preview_lay.addWidget(bar)

        self.figure = Figure(figsize=(7.6, 4.6))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self.toolbar = NavigationToolbar2QT(self.canvas, preview_box)
        preview_lay.addWidget(self.canvas, 1)
        preview_lay.addWidget(self.toolbar)

        status_strip = QFrame()
        status_lay = QHBoxLayout(status_strip)
        status_lay.setContentsMargins(10, 5, 10, 5)
        status_lay.setSpacing(10)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setMaximumWidth(220)
        self.status_lbl = QLabel("Load a CT volume to run preclinical segmentation.")
        self.status_lbl.setObjectName("mutedLabel")
        status_lay.addWidget(self.progress_bar)
        status_lay.addWidget(self.status_lbl, 1)
        preview_lay.addWidget(status_strip)

        self.qc_label = QLabel("", wordWrap=True)
        self.qc_label.setObjectName("mutedLabel")
        self.qc_label.setContentsMargins(10, 0, 10, 4)
        self.qc_label.setVisible(False)
        self.qc_lbl = self.qc_label
        preview_lay.addWidget(self.qc_label)
        left_split.addWidget(preview_box)

        self.table = QTableWidget(0, len(_TABLE_COLS))
        for col, text in enumerate(_TABLE_COLS):
            it = QTableWidgetItem(text)
            align = Qt.AlignLeft if col in (0, 2, 3) else Qt.AlignRight
            it.setTextAlignment(align | Qt.AlignVCenter)
            self.table.setHorizontalHeaderItem(col, it)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        for col in (0, 1, 3):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        for col in (2, 4, 5, 6):
            hdr.setSectionResizeMode(col, QHeaderView.Stretch)
        self.table.itemChanged.connect(self._on_table_item_changed)
        self.table.cellClicked.connect(self._on_table_row_clicked)
        left_split.addWidget(self.table)
        left_split.setSizes([540, 230])

        # ── Right scrollable sidebar + sticky Run / Stop footer
        sidebar_host = QWidget()
        sidebar_outer = QVBoxLayout(sidebar_host)
        sidebar_outer.setContentsMargins(0, 0, 0, 0)
        sidebar_outer.setSpacing(0)

        sb_inner = QWidget()
        sb = QVBoxLayout(sb_inner)
        sb.setContentsMargins(8, 8, 8, 8)
        sb.setSpacing(6)
        self._build_sidebar_sections(sb)
        sb.addStretch(1)

        scroll = QScrollArea(widgetResizable=True, horizontalScrollBarPolicy=Qt.ScrollBarAlwaysOff)
        scroll.setWidget(sb_inner)
        sidebar_outer.addWidget(scroll, 1)

        sidebar_outer.addWidget(self._separator())
        footer = QWidget()
        footer_lay = QHBoxLayout(footer)
        footer_lay.setContentsMargins(8, 6, 8, 8)
        footer_lay.setSpacing(6)
        self.btn_run = QPushButton("Run Segmentation")
        self.btn_run.setObjectName("primaryButton")
        self.btn_run.setToolTip("Run 3D segmentation on the loaded CT volume.")
        self.btn_run.clicked.connect(self._on_run_clicked)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("dangerButton")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setToolTip("Cancel the active segmentation run.")
        self.btn_stop.clicked.connect(self._on_stop_clicked)
        footer_lay.addWidget(self.btn_run, 1)
        footer_lay.addWidget(self.btn_stop, 0)
        sidebar_outer.addWidget(footer)

        root.addWidget(self._make_sidebar_splitter(left_split, sidebar_host, sidebar_side="right"))
        self._style_table_indicators()
        style_mpl_toolbar(self.toolbar, self.canvas)
        self._on_backend_changed()
        self._on_ms_variant_changed()
        self._on_spacing_mode_changed()
        self._on_patch_mode_changed()
        self._update_kv_action_buttons()

    def _style_table_indicators(self) -> None:
        c = theme.current_colors()
        self.table.setStyleSheet(
            f"QTableWidget::indicator {{ width: 14px; height: 14px; "
            f"border: 1px solid {c['border_hi']}; border-radius: 3px; background: {c['bg_alt']}; }} "
            f"QTableWidget::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; }}"
        )

    def _amp_section(self, title: str, parent_layout: QVBoxLayout, expanded: bool = False):
        """Collapsible section header preserving literal '&' in Qt rendering."""
        wrap = QWidget()
        w_lay = QVBoxLayout(wrap)
        w_lay.setContentsMargins(0, 0, 0, 0)
        w_lay.setSpacing(0)
        btn = _AmpSectionButton()
        btn.setObjectName("sectionHeader")
        btn.setProperty("_section_title", title)
        btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        btn.setText(f"{'▾' if expanded else '▸'}  {title}")
        icons.apply_section_header_icon(btn)
        btn.setCheckable(True)
        btn.setChecked(expanded)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        w_lay.addWidget(btn)

        body = QWidget()
        body.setObjectName("sectionBody")
        body._section_btn = btn
        body.setVisible(expanded)
        b_lay = QVBoxLayout(body)
        b_lay.setContentsMargins(6, 4, 6, 6)
        b_lay.setSpacing(4)
        w_lay.addWidget(body)
        parent_layout.addWidget(wrap)

        def _toggle(checked: bool) -> None:
            body.setVisible(checked)
            btn.setText(f"{'▾' if checked else '▸'}  {title}")

        btn.toggled.connect(_toggle)
        return body, b_lay

    def _build_sidebar_sections(self, sb: QVBoxLayout) -> None:
        # 1. Model
        _, sec_m = self._amp_section("Model", sb, expanded=True)
        self.backend_combo = QComboBox()
        backends: list[str] = []
        if seg_engine.mouseseg_available():
            backends.append(_MOUSESEG_BACKEND_LABEL)
        backends.extend([
            "Built-in: Mouse Body, Lungs & Bone",
            "PyTorch / TorchScript (.pt, .pth)",
            "ONNX Runtime (.onnx)",
            "nnU-Net / Custom CLI",
        ])
        self.backend_combo.addItems(backends)
        self.backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        sec_m.addWidget(QLabel("Backend"))
        sec_m.addWidget(self.backend_combo)

        self.mouseseg_box = QWidget()
        ms_lay = QVBoxLayout(self.mouseseg_box)
        ms_lay.setContentsMargins(0, 2, 0, 0)
        ms_lay.setSpacing(4)
        ms_f1 = QFormLayout()
        ms_f1.setContentsMargins(0, 0, 0, 0)
        self.ms_variant_combo = QComboBox()
        for idx, (label, var_key) in enumerate(_MOUSESEG_VARIANTS):
            self.ms_variant_combo.addItem(label)
            if var_key != "custom" and not seg_engine.mouseseg_model_available(var_key):
                it = self.ms_variant_combo.model().item(idx)
                if it is not None:
                    it.setEnabled(False)
        self.ms_variant_combo.currentIndexChanged.connect(self._on_ms_variant_changed)
        ms_f1.addRow("Model:", self.ms_variant_combo)
        ms_lay.addLayout(ms_f1)

        self._ms_custom_row = QWidget()
        ms_cust_lay = QVBoxLayout(self._ms_custom_row)
        ms_cust_lay.setContentsMargins(0, 0, 0, 0)
        ms_cust_lay.setSpacing(3)
        self.btn_ms_browse = QPushButton("Select ONNX…")
        self.btn_ms_browse.setToolTip("Select a custom MouseSeg ONNX model file.")
        self.btn_ms_browse.clicked.connect(self._on_ms_browse_model)
        self.ms_custom_lbl = QLabel("No ONNX file selected", wordWrap=True, objectName="mutedLabel")
        ms_cust_lay.addWidget(self.btn_ms_browse)
        ms_cust_lay.addWidget(self.ms_custom_lbl)
        self._ms_custom_row.setVisible(False)
        ms_lay.addWidget(self._ms_custom_row)

        ms_f2 = QFormLayout()
        ms_f2.setContentsMargins(0, 0, 0, 0)
        self.ms_exec_combo = QComboBox()
        self.ms_exec_combo.addItems(["Direct Engine", "Subprocess CLI"])
        if not seg_engine.mouseseg_cli_available():
            cli_item = self.ms_exec_combo.model().item(1)
            if cli_item is not None:
                cli_item.setEnabled(False)
        self.ms_orient_combo = QComboBox()
        self.ms_orient_combo.addItems(["auto", "header"])
        self.ms_preset_combo = QComboBox()
        self.ms_preset_combo.addItems([label for label, _, _, _, _ in _MOUSESEG_TUMOR_PRESETS])
        self.ms_preset_combo.currentIndexChanged.connect(self._on_ms_preset_changed)
        self.ms_tumor_thresh_spin = self._dspin(0.001, 0.999, 0.010, 3, 0.01)
        self.ms_tumor_thresh_spin.valueChanged.connect(self._on_ms_tumor_params_edited)
        self.ms_conflict_combo = QComboBox()
        self.ms_conflict_combo.addItems([
            "protect_internal_oars",
            "probability_margin",
            "oar_priority",
            "tumor_priority",
        ])
        self.ms_min_tumor_spin = self._dspin(0.0, 5000.0, 15.0, 1, 1.0)
        self.ms_min_tumor_spin.setSuffix(" mm³")
        self.ms_min_tumor_spin.valueChanged.connect(self._on_ms_tumor_params_edited)
        ms_f2.addRow("Mode:", self.ms_exec_combo)
        ms_f2.addRow("Orientation:", self.ms_orient_combo)
        ms_f2.addRow("Preset:", self.ms_preset_combo)
        ms_f2.addRow("Tumor Thresh:", self.ms_tumor_thresh_spin)
        ms_f2.addRow("Conflict:", self.ms_conflict_combo)
        ms_f2.addRow("Min Tumor:", self.ms_min_tumor_spin)
        ms_lay.addLayout(ms_f2)

        self.ms_single_gtv_cb = QCheckBox("Single flank lesion", checked=True)
        self.ms_single_gtv_cb.setToolTip("Keep only the seeded or largest connected subcutaneous tumor lesion.")
        ms_lay.addWidget(self.ms_single_gtv_cb)

        seed_row = QHBoxLayout()
        seed_row.setContentsMargins(0, 0, 0, 0)
        seed_row.setSpacing(4)
        self.btn_pick_seed = QPushButton("Pick Seed")
        self.btn_pick_seed.setCheckable(True)
        self.btn_pick_seed.setToolTip("Click a slice in the preview to place a target tumor seed.")
        self.btn_pick_seed.toggled.connect(self._on_pick_seed_toggled)
        self.btn_iso_seed = QPushButton("Isocenter")
        self.btn_iso_seed.setToolTip("Set tumor seed from CT reference point, PTV centroid, or collimator CAX.")
        self.btn_iso_seed.clicked.connect(self._on_use_isocenter_seed)
        self.btn_clear_seed = QPushButton("Clear")
        self.btn_clear_seed.setToolTip("Reset tumor seed to largest GTV component.")
        self.btn_clear_seed.clicked.connect(self._on_clear_seed)
        seed_row.addWidget(self.btn_pick_seed, 1)
        seed_row.addWidget(self.btn_iso_seed, 1)
        seed_row.addWidget(self.btn_clear_seed, 0)
        ms_lay.addLayout(seed_row)
        self.seed_lbl = QLabel("Seed: Largest GTV", wordWrap=True, objectName="mutedLabel")
        ms_lay.addWidget(self.seed_lbl)

        self.ms_include_body_cb = QCheckBox("Include Body contour", checked=True)
        self.ms_write_rois_cb = QCheckBox("Write ROI masks (01-12)", checked=True)
        self.ms_prepare_kv_cb = QCheckBox("Prepare kV dose inputs", checked=True)
        ms_lay.addWidget(self.ms_include_body_cb)
        ms_lay.addWidget(self.ms_write_rois_cb)
        ms_lay.addWidget(self.ms_prepare_kv_cb)
        sec_m.addWidget(self.mouseseg_box)

        self.btn_load_model = QPushButton("Load Model…")
        self.btn_load_model.setToolTip("Select a trained PyTorch, ONNX, or nnU-Net model.")
        self.btn_load_model.clicked.connect(self._on_load_model)
        sec_m.addWidget(self.btn_load_model)
        self.model_lbl = QLabel("", wordWrap=True, objectName="mutedLabel")
        self.model_lbl.setVisible(False)
        sec_m.addWidget(self.model_lbl)

        self._arch_row = QWidget()
        arch_f = QFormLayout(self._arch_row)
        arch_f.setContentsMargins(0, 0, 0, 0)
        self.arch_combo = QComboBox()
        self.arch_combo.addItems(["Auto / TorchScript", "MONAI 3D UNet", "MONAI SegResNet", "MONAI DynUNet"])
        arch_f.addRow("Arch:", self.arch_combo)
        sec_m.addWidget(self._arch_row)

        self.cli_edit = QLineEdit()
        self.cli_edit.setPlaceholderText("Command with {input_nifti} {output_nifti}")
        sec_m.addWidget(self.cli_edit)

        self.btn_load_labels = QPushButton("Load Labels…")
        self.btn_load_labels.setToolTip("Load organ names and colors from .labels.csv or dataset.json.")
        self.btn_load_labels.clicked.connect(self._on_load_labels)
        sec_m.addWidget(self.btn_load_labels)
        self.btn_mouse_preset = QPushButton("Mouse Organ Preset")
        self.btn_mouse_preset.setToolTip("Apply the 9-organ preclinical mouse thorax and abdomen label preset.")
        self.btn_mouse_preset.clicked.connect(self._on_apply_mouse_preset)
        sec_m.addWidget(self.btn_mouse_preset)
        self.labels_lbl = QLabel("", wordWrap=True, objectName="mutedLabel")
        self.labels_lbl.setVisible(False)
        sec_m.addWidget(self.labels_lbl)

        # 2. Preprocessing
        _, sec_pre = self._amp_section("Preprocessing", sb, expanded=False)
        pre_f = QFormLayout()
        pre_f.setContentsMargins(0, 0, 0, 0)
        self.spacing_combo = QComboBox()
        self.spacing_combo.addItems(["Keep CT spacing", "Resample (mm)"])
        self.spacing_combo.currentIndexChanged.connect(self._on_spacing_mode_changed)
        pre_f.addRow("Spacing:", self.spacing_combo)
        sec_pre.addLayout(pre_f)

        self._sp_widget = QWidget()
        sp_row = QHBoxLayout(self._sp_widget)
        sp_row.setContentsMargins(0, 0, 0, 0)
        sp_row.setSpacing(4)
        self.sp_x_spin = self._dspin(0.02, 5.0, 0.20, 2, 0.05)
        self.sp_y_spin = self._dspin(0.02, 5.0, 0.20, 2, 0.05)
        self.sp_z_spin = self._dspin(0.02, 5.0, 0.20, 2, 0.05)
        for sp_w, tip in ((self.sp_x_spin, "X mm"), (self.sp_y_spin, "Y mm"), (self.sp_z_spin, "Z mm")):
            sp_w.setToolTip(f"Target voxel spacing ({tip}).")
            sp_row.addWidget(sp_w)
        sec_pre.addWidget(self._sp_widget)

        self.intensity_combo = QComboBox()
        self.intensity_combo.addItems([
            "Clip HU & Scale [0, 1]",
            "Clip HU & Z-Score",
            "Foreground Z-Score (nnU-Net CT)",
            "Raw HU",
        ])
        sec_pre.addWidget(QLabel("Intensity Normalization"))
        sec_pre.addWidget(self.intensity_combo)

        hu_f = QFormLayout()
        hu_f.setContentsMargins(0, 0, 0, 0)
        self.hu_min_spin = self._dspin(-3000.0, 3000.0, -1000.0, 0, 50.0)
        self.hu_max_spin = self._dspin(-3000.0, 5000.0, 1000.0, 0, 50.0)
        hu_f.addRow("HU Min:", self.hu_min_spin)
        hu_f.addRow("HU Max:", self.hu_max_spin)
        sec_pre.addLayout(hu_f)
        self.remove_bed_cb = QCheckBox("Remove mouse bed / holder", checked=True)
        sec_pre.addWidget(self.remove_bed_cb)

        # 3. CPU & Patch Inference
        _, sec_inf = self._amp_section("CPU & Patch Inference", sb, expanded=False)
        inf_f = QFormLayout()
        inf_f.setContentsMargins(0, 0, 0, 0)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CPU", "MPS"] if _mps_available() else ["CPU"])
        self.threads_spin = NoScrollSpinBox()
        max_cpus = max(1, os.cpu_count() or 4)
        self.threads_spin.setRange(1, max_cpus)
        self.threads_spin.setValue(min(4, max_cpus))
        self.patch_mode_combo = QComboBox()
        self.patch_mode_combo.addItems(["Sliding Window 3D", "Full Volume"])
        self.patch_mode_combo.currentIndexChanged.connect(self._on_patch_mode_changed)
        inf_f.addRow("Device:", self.device_combo)
        inf_f.addRow("CPU Threads:", self.threads_spin)
        inf_f.addRow("Patch Mode:", self.patch_mode_combo)
        sec_inf.addLayout(inf_f)

        self._patch_widget = QWidget()
        p_lay = QVBoxLayout(self._patch_widget)
        p_lay.setContentsMargins(0, 0, 0, 0)
        p_lay.setSpacing(4)
        p_lay.addWidget(QLabel("Patch Size X / Y / Z (voxels)"))
        p_row = QHBoxLayout()
        p_row.setContentsMargins(0, 0, 0, 0)
        p_row.setSpacing(4)
        self.patch_x_spin = self._ispin(8, 512, 96, 16)
        self.patch_y_spin = self._ispin(8, 512, 96, 16)
        self.patch_z_spin = self._ispin(8, 512, 96, 16)
        for pw in (self.patch_x_spin, self.patch_y_spin, self.patch_z_spin):
            p_row.addWidget(pw)
        p_lay.addLayout(p_row)
        ov_f = QFormLayout()
        ov_f.setContentsMargins(0, 0, 0, 0)
        self.overlap_spin = self._dspin(0.0, 0.75, 0.25, 2, 0.05)
        ov_f.addRow("Overlap:", self.overlap_spin)
        p_lay.addLayout(ov_f)
        sec_inf.addWidget(self._patch_widget)

        ax_f = QFormLayout()
        ax_f.setContentsMargins(0, 0, 0, 0)
        self.axis_order_combo = QComboBox()
        self.axis_order_combo.addItems(["ZYX (Standard)", "XYZ"])
        self.thresh_spin = self._dspin(0.05, 0.95, 0.50, 2, 0.05)
        ax_f.addRow("Axis Order:", self.axis_order_combo)
        ax_f.addRow("Binary Thresh:", self.thresh_spin)
        sec_inf.addLayout(ax_f)

        # 4. Contour Post-Processing
        _, sec_post = self._amp_section("Contour Post-Processing", sb, expanded=True)
        post_f = QFormLayout()
        post_f.setContentsMargins(0, 0, 0, 0)
        self.postprocess_mode_combo = QComboBox()
        self.postprocess_mode_combo.addItems([label for label, _ in _POSTPROCESS_MODES])
        self.postprocess_mode_combo.currentIndexChanged.connect(self._on_postprocess_ctrl_changed)
        self.smooth_sigma_spin = self._dspin(0.05, 2.00, 0.25, 2, 0.05)
        self.smooth_sigma_spin.valueChanged.connect(self._on_postprocess_ctrl_changed)
        self.min_island_spin = self._dspin(0.0, 5000.0, 0.50, 2, 0.25)
        self.min_island_spin.valueChanged.connect(self._on_postprocess_ctrl_changed)
        post_f.addRow("Post-process:", self.postprocess_mode_combo)
        post_f.addRow("Sigma (mm):", self.smooth_sigma_spin)
        post_f.addRow("Min Island (mm³):", self.min_island_spin)
        sec_post.addLayout(post_f)
        self.calibrate_vol_cb = QCheckBox("Calibrate volume", checked=True)
        self.calibrate_vol_cb.toggled.connect(self._on_postprocess_ctrl_changed)
        sec_post.addWidget(self.calibrate_vol_cb)
        self.fill_holes_cb = QCheckBox("Fill 3D holes", checked=True)
        self.fill_holes_cb.toggled.connect(self._on_postprocess_ctrl_changed)
        sec_post.addWidget(self.fill_holes_cb)
        self.postprocess_lbl = QLabel("", wordWrap=True, objectName="mutedLabel")
        self.postprocess_lbl.setVisible(False)
        sec_post.addWidget(self.postprocess_lbl)
        self.btn_apply_smoothing = QPushButton("Apply Smoothing")
        self.btn_apply_smoothing.setToolTip("Re-apply contour smoothing and cleanup without re-running model inference.")
        self.btn_apply_smoothing.clicked.connect(self._on_apply_smoothing_clicked)
        self.btn_reapply_post = self.btn_apply_smoothing
        sec_post.addWidget(self.btn_apply_smoothing)

        # 5. Import & Export
        _, sec_io = self._amp_section("Import & Export", sb, expanded=True)
        self.replace_cb = QCheckBox("Replace existing structures with same name", checked=True)
        sec_io.addWidget(self.replace_cb)
        ptv_f = QFormLayout()
        ptv_f.setContentsMargins(0, 0, 0, 0)
        self.set_ptv_combo = QComboBox()
        self.set_ptv_combo.addItem("(Keep current)")
        self.ptv_combo = self.set_ptv_combo
        ptv_f.addRow("Set Target (PTV):", self.set_ptv_combo)
        sec_io.addLayout(ptv_f)
        self.btn_import_ct = _AmpPushButton("Import to CT & DVH")
        self.btn_import_ct.setToolTip("Register checked segmented masks on the CT and DVH views.")
        self.btn_import_ct.clicked.connect(self.import_to_workspace)
        sec_io.addWidget(self.btn_import_ct)
        self.btn_send_kv_mc = QPushButton("Send kV to MC")
        self.btn_send_kv_mc.setToolTip("Send prepared cradle-stripped kV CT and material map to Monte Carlo.")
        self.btn_send_kv_mc.clicked.connect(self._on_send_kv_to_mc)
        sec_io.addWidget(self.btn_send_kv_mc)
        self.btn_export_nifti = QPushButton("Export Mask (NIfTI)…")
        self.btn_export_nifti.setToolTip("Save integer labelmap NIfTI and companion .labels.csv sidecar.")
        self.btn_export_nifti.clicked.connect(self._on_export_nifti)
        sec_io.addWidget(self.btn_export_nifti)
        self.btn_export_kv_case = QPushButton("Export kV Case…")
        self.btn_export_kv_case.setToolTip("Copy MouseSeg labelmap, ROIs, body mask, and kV dose inputs to a chosen folder.")
        self.btn_export_kv_case.clicked.connect(self._on_export_kv_case)
        sec_io.addWidget(self.btn_export_kv_case)

    @staticmethod
    def _dspin(lo: float, hi: float, val: float, dec: int, step: float) -> NoScrollDoubleSpinBox:
        sp = NoScrollDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(dec)
        sp.setSingleStep(step)
        sp.setValue(val)
        return sp

    @staticmethod
    def _ispin(lo: int, hi: int, val: int, step: int) -> NoScrollSpinBox:
        sp = NoScrollSpinBox()
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setValue(val)
        return sp

    # ── Sidebar state & model/label loaders ──────────────────────────────

    def _backend_key(self) -> str:
        txt = self.backend_combo.currentText().lower()
        if "mouseseg" in txt:
            return "mouseseg"
        if "built-in" in txt:
            return "builtin"
        if "onnx" in txt:
            return "onnx"
        if "cli" in txt or "nnu-net" in txt:
            return "cli"
        return "pytorch"

    def _mouseseg_variant_key(self) -> str:
        txt = self.ms_variant_combo.currentText()
        for label, key in _MOUSESEG_VARIANTS:
            if label == txt:
                return key
        return "clean_int8"

    def _mouseseg_preset_key(self) -> str:
        txt = self.ms_preset_combo.currentText()
        for label, key, _, _, _ in _MOUSESEG_TUMOR_PRESETS:
            if label == txt:
                return key
        return "gtv_sensitivity"

    def _on_ms_preset_changed(self) -> None:
        if self._suppress_preset_signals:
            return
        txt = self.ms_preset_combo.currentText()
        for label, key, thresh, min_vol, single_gtv in _MOUSESEG_TUMOR_PRESETS:
            if label == txt:
                self._suppress_preset_signals = True
                try:
                    if thresh is not None:
                        self.ms_tumor_thresh_spin.blockSignals(True)
                        self.ms_tumor_thresh_spin.setValue(float(thresh))
                        self.ms_tumor_thresh_spin.blockSignals(False)
                    if min_vol is not None:
                        self.ms_min_tumor_spin.blockSignals(True)
                        self.ms_min_tumor_spin.setValue(float(min_vol))
                        self.ms_min_tumor_spin.blockSignals(False)
                    if single_gtv is not None:
                        self.ms_single_gtv_cb.setChecked(bool(single_gtv))
                finally:
                    self._suppress_preset_signals = False
                return

    def _on_ms_tumor_params_edited(self) -> None:
        if self._suppress_preset_signals:
            return
        cur_t = float(self.ms_tumor_thresh_spin.value())
        cur_v = float(self.ms_min_tumor_spin.value())
        matched = "Custom"
        for label, _, thresh, min_vol, _ in _MOUSESEG_TUMOR_PRESETS:
            if thresh is not None and min_vol is not None:
                if abs(cur_t - float(thresh)) < 1e-4 and abs(cur_v - float(min_vol)) < 0.05:
                    matched = label
                    break
        self._suppress_preset_signals = True
        try:
            self.ms_preset_combo.blockSignals(True)
            self.ms_preset_combo.setCurrentText(matched)
            self.ms_preset_combo.blockSignals(False)
        finally:
            self._suppress_preset_signals = False

    def _update_seed_label(self) -> None:
        if self._tumor_seed_zyx is None:
            self.seed_lbl.setText("Seed: Largest GTV")
        else:
            iz, iy, ix = self._tumor_seed_zyx
            self.seed_lbl.setText(f"Seed: ({ix}, {iy}, {iz})")

    def _on_pick_seed_toggled(self, checked: bool) -> None:
        if checked:
            self.canvas.setCursor(Qt.CrossCursor)
            self.workspace.show_status("Click on the 2D CT preview slice to set the tumor seed.")
        else:
            self.canvas.unsetCursor()

    def _on_use_isocenter_seed(self) -> None:
        seed = self.workspace.target_seed_zyx()
        if seed is None:
            QMessageBox.information(
                self,
                "Target Seed",
                "No CT reference point, selected Target (PTV), or collimator CAX shift is active.",
            )
            return
        self.btn_pick_seed.setChecked(False)
        self._tumor_seed_zyx = (int(seed[0]), int(seed[1]), int(seed[2]))
        self._update_seed_label()
        axis = self.orient_combo.currentIndex()
        self.slice_slider.setValue(int(self._tumor_seed_zyx[axis]))
        self._redraw_preview()

    def _on_clear_seed(self) -> None:
        self.btn_pick_seed.setChecked(False)
        self._tumor_seed_zyx = None
        self._update_seed_label()
        self._redraw_preview()

    def _on_canvas_click(self, event) -> None:
        if not self.btn_pick_seed.isChecked() or self._ct_hu is None:
            return
        if event.button != 1 or event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        sx, sy, sz = (max(abs(float(v)), 1e-6) for v in self._ct_spacing)
        z_dim, y_dim, x_dim = self._ct_hu.shape
        axis = self.orient_combo.currentIndex()
        idx = max(0, min(int(self._ct_hu.shape[axis]) - 1, int(self.slice_slider.value())))
        if axis == 0:
            ix = max(0, min(x_dim - 1, int(float(event.xdata) / sx)))
            iy = max(0, min(y_dim - 1, int(float(event.ydata) / sy)))
            iz = idx
        elif axis == 1:
            ix = max(0, min(x_dim - 1, int(float(event.xdata) / sx)))
            iy = idx
            iz = max(0, min(z_dim - 1, int(float(event.ydata) / sz)))
        else:
            ix = idx
            iy = max(0, min(y_dim - 1, int(float(event.xdata) / sy)))
            iz = max(0, min(z_dim - 1, int(float(event.ydata) / sz)))
        self._tumor_seed_zyx = (iz, iy, ix)
        self.btn_pick_seed.setChecked(False)
        self._update_seed_label()
        self._redraw_preview()

    def _postprocess_mode_key(self) -> str:
        txt = self.postprocess_mode_combo.currentText()
        for label, key in _POSTPROCESS_MODES:
            if label == txt:
                return key
        return "calibrated"

    def _build_postprocess_config(self, conflict_policy: str | None = None) -> cpp.ContourPostprocessConfig:
        raw_pol = str(conflict_policy or self.ms_conflict_combo.currentText() or "protect_internal_oars")
        pp_pol = "protect_internal_oars" if raw_pol == "protect_internal_oars" else "sdf_margin"
        return cpp.ContourPostprocessConfig(
            mode=self._postprocess_mode_key(),
            sigma_mm=float(self.smooth_sigma_spin.value()),
            calibrate_volume=bool(self.calibrate_vol_cb.isChecked()),
            fill_holes=bool(self.fill_holes_cb.isChecked()),
            min_island_mm3=float(self.min_island_spin.value()),
            conflict_policy=pp_pol,
            max_workers=int(self.threads_spin.value()),
        )

    def _on_backend_changed(self) -> None:
        bk = self._backend_key()
        is_ms = bk == "mouseseg"
        self.mouseseg_box.setVisible(is_ms)
        self._arch_row.setVisible(bk == "pytorch")
        self.cli_edit.setVisible(bk == "cli")
        self.btn_load_model.setVisible(not is_ms)
        self.btn_load_model.setEnabled(bk not in ("builtin", "mouseseg"))
        self.btn_load_labels.setVisible(not is_ms)
        self.btn_mouse_preset.setVisible(not is_ms)
        if bk in ("builtin", "mouseseg"):
            self.model_lbl.setText("")
            self.model_lbl.setVisible(False)
            if is_ms or not self._loaded_labels:
                self.labels_lbl.setText("")
                self.labels_lbl.setVisible(False)
        elif self._model_path:
            self.model_lbl.setText(Path(self._model_path).name)
            self.model_lbl.setVisible(True)
        else:
            self.model_lbl.setText("No model file selected")
            self.model_lbl.setVisible(True)
        self._on_ms_variant_changed()
        self._update_kv_action_buttons()

    def _on_ms_variant_changed(self) -> None:
        is_ms = self._backend_key() == "mouseseg"
        is_custom = self._mouseseg_variant_key() == "custom"
        self._ms_custom_row.setVisible(is_ms and is_custom)
        if self._ms_custom_model_path:
            self.ms_custom_lbl.setText(Path(self._ms_custom_model_path).name)
        else:
            self.ms_custom_lbl.setText("No ONNX file selected")

    def _on_ms_browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select MouseSeg ONNX Model",
            "",
            "ONNX Models (*.onnx);;All Files (*)",
        )
        if path:
            self._ms_custom_model_path = str(path)
            self.ms_custom_lbl.setText(Path(path).name)

    def _on_postprocess_ctrl_changed(self) -> None:
        mode = self._postprocess_mode_key()
        uses_sdf = mode in ("calibrated", "gaussian")
        active = mode != "off"
        self.smooth_sigma_spin.setEnabled(uses_sdf)
        self.calibrate_vol_cb.setEnabled(uses_sdf)
        self.fill_holes_cb.setEnabled(active)
        self.min_island_spin.setEnabled(active)
        if not self._suppress_post_signals and self._raw_masks and self._ct_hu is not None:
            self.reapply_postprocessing()

    def _default_mouseseg_case_dir(self) -> str:
        src_info = self.workspace.ct_source_info()
        ct_path = src_info.get("ct_path")
        stem = "ct"
        if ct_path:
            p = Path(str(ct_path))
            name = p.name
            if name.lower().endswith(".nii.gz"):
                stem = name[:-7]
            elif name.lower().endswith(".nii"):
                stem = name[:-4]
            else:
                stem = p.stem or p.name
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "ct"
        base_dir = self._study_dir if (self._study_dir is not None and self._study_dir.is_dir()) else _REPO_ROOT
        return str(base_dir / "mc_runs" / f"mouseseg_{safe_stem}")

    def _update_kv_action_buttons(self) -> None:
        has_case = bool(self._last_case_dir and Path(self._last_case_dir).is_dir())
        has_dose = bool(self._last_dose_ready_dir and Path(self._last_dose_ready_dir).is_dir())
        self.btn_send_kv_mc.setEnabled(has_dose)
        self.btn_export_kv_case.setEnabled(has_case)

    def _on_spacing_mode_changed(self) -> None:
        self._sp_widget.setVisible(self.spacing_combo.currentIndex() == 1)

    def _on_patch_mode_changed(self) -> None:
        self._patch_widget.setVisible(self.patch_mode_combo.currentIndex() == 0)

    def set_model_path(self, path: str | Path) -> None:
        """Configure model file or folder path and auto-discover companion label metadata."""
        p = Path(path)
        self._model_path = str(p)
        suf = p.suffix.lower()
        if p.is_dir():
            self.backend_combo.setCurrentText("nnU-Net / Custom CLI")
        elif suf == ".onnx":
            self.backend_combo.setCurrentText("ONNX Runtime (.onnx)")
        elif suf in (".pt", ".pth", ".ts", ".ckpt"):
            self.backend_combo.setCurrentText("PyTorch / TorchScript (.pt, .pth)")
        self.model_lbl.setText(p.name)
        self.model_lbl.setVisible(True)
        disc, src = seg_engine.discover_model_labels(p)
        if disc:
            self._loaded_labels = disc
            self.labels_lbl.setText(f"{len(disc)} organs ({src.name})")
            self.labels_lbl.setVisible(True)

    def _on_load_model(self) -> None:
        if self._backend_key() == "cli":
            folder = QFileDialog.getExistingDirectory(self, "Select nnU-Net Model Folder")
            if folder:
                self.set_model_path(folder)
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Segmentation Model", "",
            "Models (*.pt *.pth *.ts *.ckpt *.onnx);;All Files (*)",
        )
        if path:
            self.set_model_path(path)

    def _on_load_labels(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Organ Labels", "", "Label Files (*.csv *.json);;All Files (*)"
        )
        if path:
            parsed = seg_engine.load_label_metadata(path)
            if parsed:
                self._loaded_labels = parsed
                self.labels_lbl.setText(f"{len(parsed)} organs ({Path(path).name})")
                self.labels_lbl.setVisible(True)

    def _on_apply_mouse_preset(self) -> None:
        self._loaded_labels = {k: dict(v) for k, v in seg_engine.MOUSE_ORGAN_PRESET.items()}
        self.labels_lbl.setText(f"Mouse Thorax & Abdomen ({len(self._loaded_labels)} organs)")
        self.labels_lbl.setVisible(True)
        if self._raw_masks:
            for lid, ent in self._entries.items():
                if lid in self._loaded_labels:
                    ent["name"] = self._loaded_labels[lid]["name"]
                    ent["color"] = self._loaded_labels[lid]["color"]
            self._display_lut_dirty = True
            self._preview_legend_key = None
            self._populate_table()
            self._redraw_preview()

    def build_config(self) -> seg_engine.SegmentationConfig:
        """Assemble a ``SegmentationConfig`` from current sidebar controls."""
        resample = (
            (float(self.sp_x_spin.value()), float(self.sp_y_spin.value()), float(self.sp_z_spin.value()))
            if self.spacing_combo.currentIndex() == 1
            else None
        )
        bk = self._backend_key()
        ms_var = self._mouseseg_variant_key()
        model_path = self._ms_custom_model_path if (bk == "mouseseg" and ms_var == "custom") else self._model_path
        src_info = self.workspace.ct_source_info()
        source_nifti = str(src_info.get("ct_path") or "") if src_info.get("is_nifti") else ""
        return seg_engine.SegmentationConfig(
            backend=bk,
            model_path=model_path,
            arch_hint=self.arch_combo.currentText(),
            cli_command=self.cli_edit.text().strip(),
            labels={k: dict(v) for k, v in self._loaded_labels.items()},
            resample_mm=resample,
            intensity_mode=self.intensity_combo.currentText(),
            hu_min=float(self.hu_min_spin.value()),
            hu_max=float(self.hu_max_spin.value()),
            remove_bed=bool(self.remove_bed_cb.isChecked()),
            device=self.device_combo.currentText().lower(),
            cpu_threads=int(self.threads_spin.value()),
            full_volume=(self.patch_mode_combo.currentIndex() == 1),
            patch_xyz=(int(self.patch_x_spin.value()), int(self.patch_y_spin.value()), int(self.patch_z_spin.value())),
            overlap=float(self.overlap_spin.value()),
            axis_order="XYZ" if self.axis_order_combo.currentText().startswith("XYZ") else "ZYX",
            binary_threshold=float(self.thresh_spin.value()),
            mouseseg_variant=ms_var,
            mouseseg_exec_mode="cli" if self.ms_exec_combo.currentText() == "Subprocess CLI" else "direct",
            mouseseg_orientation_mode=self.ms_orient_combo.currentText(),
            mouseseg_tumor_preset=self._mouseseg_preset_key(),
            mouseseg_tumor_threshold=float(self.ms_tumor_thresh_spin.value()),
            mouseseg_conflict_policy=self.ms_conflict_combo.currentText(),
            mouseseg_min_tumor_vol_mm3=float(self.ms_min_tumor_spin.value()),
            mouseseg_keep_single_gtv=bool(self.ms_single_gtv_cb.isChecked()),
            mouseseg_seed_zyx=tuple(self._tumor_seed_zyx) if self._tumor_seed_zyx is not None else None,
            mouseseg_include_body=bool(self.ms_include_body_cb.isChecked()),
            mouseseg_write_rois=bool(self.ms_write_rois_cb.isChecked()),
            mouseseg_prepare_kv_dose=bool(self.ms_prepare_kv_cb.isChecked()),
            mouseseg_case_dir=self._default_mouseseg_case_dir() if bk == "mouseseg" else "",
            source_nifti_path=source_nifti,
            ct_nifti_unmodified=bool(src_info.get("nifti_unmodified", False)),
            nifti_qfac=float(src_info.get("qfac", 1.0)),
            fgn=src_info.get("fgn"),
            postprocess_mode=self._postprocess_mode_key(),
            smooth_sigma_mm=float(self.smooth_sigma_spin.value()),
            calibrate_volume=bool(self.calibrate_vol_cb.isChecked()),
            fill_holes=bool(self.fill_holes_cb.isChecked()),
            min_island_mm3=float(self.min_island_spin.value()),
        )

    # ── Execution, Progress, Postprocessing & Workspace Handoff ──────────

    def _validate_ready_to_run(self, cfg: seg_engine.SegmentationConfig) -> str | None:
        if not self.workspace.has_ct:
            return "Load a CT volume before running segmentation."
        if cfg.backend == "mouseseg":
            if cfg.mouseseg_variant == "custom":
                if not (cfg.model_path and Path(cfg.model_path).is_file()):
                    return "Select a valid custom MouseSeg ONNX model file."
            elif not seg_engine.mouseseg_model_available(cfg.mouseseg_variant):
                return f"MouseSeg model variant '{cfg.mouseseg_variant}' is not available on disk."
            if cfg.mouseseg_exec_mode == "cli" and not seg_engine.mouseseg_cli_available():
                return "MouseSeg standalone CLI script is not available."
            return None
        if cfg.backend in ("pytorch", "onnx") and not (cfg.model_path and Path(cfg.model_path).is_file()):
            return "Select a valid model file before running inference."
        if cfg.backend == "cli" and not (cfg.cli_command or (cfg.model_path and Path(cfg.model_path).is_dir())):
            return "Provide a CLI command or select an nnU-Net model folder."
        return None

    @staticmethod
    def _build_default_entries(
        raw_masks: dict[int, np.ndarray],
        labels: dict[int, dict[str, Any]],
        backend: str,
    ) -> dict[int, dict[str, Any]]:
        entries: dict[int, dict[str, Any]] = {}
        for lid in sorted(raw_masks):
            meta = labels.get(lid, {})
            name = str(meta.get("name") or f"Organ_{lid}")
            col = tuple(meta.get("color") or seg_engine.default_label_color(lid))
            if backend == "mouseseg":
                default_lcc = lid == seg_engine.MOUSESEG_BODY_LABEL_ID or name.lower() == "body"
            else:
                default_lcc = name.lower() in ("mouse_body", "body", "heart", "liver", "brain")
            entries[lid] = {"name": name, "color": col, "import": True, "largest_cc": default_lcc}
        return entries

    @staticmethod
    def _infer_body_lid(
        entries: dict[int, dict[str, Any]],
        raw_masks: dict[int, np.ndarray],
        raw_body_mask_zyx: np.ndarray | None = None,
    ) -> int | None:
        if seg_engine.MOUSESEG_BODY_LABEL_ID in raw_masks or raw_body_mask_zyx is not None:
            return seg_engine.MOUSESEG_BODY_LABEL_ID
        for lid in sorted(entries):
            if str(entries[lid].get("name") or "").strip().lower() in ("body", "mouse_body"):
                return int(lid)
        return None

    def _execute_raw_and_postprocess(
        self,
        hu_zyx: np.ndarray,
        spacing_xyz: tuple[float, float, float],
        origin_mm: tuple[float, float, float],
        cfg: seg_engine.SegmentationConfig,
        *,
        progress_cb=None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[_LabelVolumeMaskMap, dict[int, dict[str, Any]], dict[str, Any]]:
        """Run inference once (without postprocess) and compute initial contour post-processing."""
        t_wall0 = time.monotonic()
        skip_dup_rois = cfg.backend == "mouseseg" and cfg.postprocess_mode != "off" and cfg.mouseseg_write_rois
        run_cfg = (
            dataclasses.replace(cfg, postprocess_mode="off", mouseseg_write_rois=False)
            if skip_dup_rois
            else dataclasses.replace(cfg, postprocess_mode="off")
        )
        raw_dict, labels = seg_engine.run_auto_segmentation(
            hu_zyx,
            spacing_xyz,
            origin_mm,
            run_cfg,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        ms_out = run_cfg.last_mouseseg_output if cfg.backend == "mouseseg" else None
        if ms_out is not None and skip_dup_rois:
            ms_out.per_structure_dir = Path(ms_out.case_dir) / "rois"
        raw_body_zyx = (
            np.asarray(ms_out.body_mask_zyx, dtype=np.uint8).copy()
            if (ms_out is not None and ms_out.body_mask_zyx is not None)
            else None
        )
        entries = self._build_default_entries(raw_dict, labels, cfg.backend)
        body_lid = self._infer_body_lid(entries, raw_dict, raw_body_zyx)
        raw_masks = _pack_masks_to_vol_map(raw_dict, body_lid=body_lid, drop_source=True)
        raw_dict.clear()

        pp_cfg = cpp.ContourPostprocessConfig(
            mode=cfg.postprocess_mode,
            sigma_mm=float(cfg.smooth_sigma_mm),
            calibrate_volume=bool(cfg.calibrate_volume),
            fill_holes=bool(cfg.fill_holes),
            min_island_mm3=float(cfg.min_island_mm3),
            conflict_policy=("protect_internal_oars" if cfg.mouseseg_conflict_policy == "protect_internal_oars" else "sdf_margin"),
            max_workers=int(cfg.cpu_threads),
        )
        post_masks, pp_report, upd_body_zyx = _apply_contour_postprocess(
            raw_masks,
            entries,
            spacing_xyz,
            pp_cfg,
            body_mask_zyx=raw_body_zyx,
            body_lid=body_lid,
        )
        if ms_out is not None:
            if cfg.postprocess_mode != "off":
                sync_res = self._sync_case_files_for_bundle(
                    ms_out,
                    cfg,
                    post_masks,
                    upd_body_zyx,
                    spacing_xyz,
                    pp_report,
                    max_workers=int(cfg.cpu_threads),
                )
                if isinstance(sync_res, dict) and "body_contour" in sync_res:
                    ms_out.dose_prep_summary = sync_res
                ms_out.postprocess_report = pp_report
            if not cfg.ct_nifti_unmodified:
                for tmp_name in ("planning_ct.nii", "planning_ct.nii.gz"):
                    tmp_ct = Path(ms_out.case_dir) / tmp_name
                    if tmp_ct.is_file():
                        try:
                            tmp_ct.unlink()
                        except OSError:
                            pass
            ms_out.total_latency_s = float(time.monotonic() - t_wall0)
        structure_stats, best_slices = _compute_all_structure_stats(
            post_masks,
            hu_zyx,
            spacing_xyz,
            sorted(entries),
        )
        meta = {
            "backend": cfg.backend,
            "mouseseg_output": ms_out,
            "raw_body_mask_zyx": raw_body_zyx,
            "entries": entries,
            "post_masks": post_masks,
            "postprocess_report": pp_report,
            "structure_stats": structure_stats,
            "best_slices": best_slices,
            "ct_nifti_path": cfg.source_nifti_path,
            "ct_nifti_unmodified": bool(cfg.ct_nifti_unmodified),
            "nifti_qfac": float(cfg.nifti_qfac),
        }
        return raw_masks, labels, meta

    @staticmethod
    def _sync_case_files_for_bundle(
        ms_out: seg_engine.MouseSegRunOutput,
        cfg_or_nifti_unmod: Any,
        post_masks: dict[int, np.ndarray] | _LabelVolumeMaskMap,
        body_mask_zyx: np.ndarray | None,
        spacing_xyz: tuple[float, float, float],
        pp_report: dict[str, Any] | None,
        *,
        ct_nifti_path: str = "",
        nifti_qfac: float = 1.0,
        max_workers: int = 4,
    ) -> dict[str, Any] | None:
        if not post_masks and body_mask_zyx is None:
            return None
        if isinstance(post_masks, _LabelVolumeMaskMap) and post_masks.label_vol is not None and not post_masks._extra:
            lv = post_masks.label_vol
            seg_zyx = np.where((lv >= 1) & (lv <= 12), lv, np.uint8(0)).astype(np.uint8, copy=False)
        else:
            sample = next(iter(post_masks.values())) if post_masks else body_mask_zyx
            assert sample is not None
            seg_zyx = np.zeros(sample.shape, dtype=np.uint8)
            for lid in sorted(post_masks):
                if 1 <= int(lid) <= 12:
                    m = post_masks[lid]
                    if m is not None:
                        seg_zyx[np.asarray(m) > 0] = int(lid)

        if isinstance(cfg_or_nifti_unmod, seg_engine.SegmentationConfig):
            unmod = bool(cfg_or_nifti_unmod.ct_nifti_unmodified)
            src_nii = str(cfg_or_nifti_unmod.source_nifti_path or "")
            qfac = float(cfg_or_nifti_unmod.nifti_qfac)
            eff_workers = int(cfg_or_nifti_unmod.cpu_threads)
        else:
            unmod = bool(cfg_or_nifti_unmod)
            src_nii = str(ct_nifti_path or "")
            qfac = float(nifti_qfac)
            eff_workers = int(max_workers)

        use_native = bool(unmod and src_nii and Path(src_nii).is_file())
        flip_z = bool(use_native and qfac < 0.0)
        ct_nii_p: Path | None = None
        if use_native:
            ct_nii_p = Path(src_nii)
        else:
            candidates = [
                Path(ms_out.case_dir) / "planning_ct.nii",
                Path(ms_out.case_dir) / "planning_ct.nii.gz",
            ]
            if ms_out.dose_ready_dir is not None:
                candidates.append(Path(ms_out.dose_ready_dir) / "ct_hu_body_masked.nii.gz")
            ct_nii_p = next((p for p in candidates if p.is_file()), None)

        raw_sp = (ms_out.report or {}).get("input_spacing_mm") if isinstance(ms_out.report, dict) else None
        sp_xyz = (
            (float(raw_sp[0]), float(raw_sp[1]), float(raw_sp[2]))
            if (raw_sp is not None and len(raw_sp) >= 3)
            else tuple(float(v) for v in spacing_xyz[:3])
        )
        seg_u8 = seg_engine._tps_zyx_to_native_xyz(seg_zyx, flip_z).astype(np.uint8)
        body_native = (
            seg_engine._tps_zyx_to_native_xyz(body_mask_zyx, flip_z).astype(np.uint8)
            if body_mask_zyx is not None
            else None
        )
        dyn_labels = (
            {int(k): dict(v) for k, v in ms_out.labels.items() if 1 <= int(k) <= 12}
            if isinstance(getattr(ms_out, "labels", None), dict) and ms_out.labels
            else seg_engine.MOUSESEG_12CLASS_LABELS
        )
        return cpp.sync_postprocessed_case_files(
            seg_u8,
            body_native,
            sp_xyz,
            seg_nifti_path=ms_out.seg_nifti_path,
            per_structure_dir=ms_out.per_structure_dir,
            body_mask_path=ms_out.body_mask_path,
            dose_ready_dir=ms_out.dose_ready_dir,
            ct_nifti_path=ct_nii_p,
            postprocess_report=pp_report,
            labels=dyn_labels,
            max_workers=eff_workers,
        )

    def run_segmentation_sync(self) -> dict[str, np.ndarray]:
        """Run segmentation synchronously (used by automated tests and scripting)."""
        self._sync_ct_volume()
        cfg = self.build_config()
        err = self._validate_ready_to_run(cfg)
        if err:
            raise ValueError(err)
        assert self._ct_hu is not None
        t0 = time.monotonic()
        raw_masks, labels, meta = self._execute_raw_and_postprocess(
            self._ct_hu, self._ct_spacing, self._ct_origin, cfg
        )
        self._apply_raw_results(raw_masks, labels, time.monotonic() - t0, meta)
        return dict(self.selected_masks())

    def _is_worker_running(self) -> bool:
        seg_busy = self._worker_thread is not None and self._worker_thread.is_alive()
        sm_busy = self._smoothing_worker is not None and self._smoothing_worker.isRunning()
        return seg_busy or sm_busy

    def _on_run_clicked(self) -> None:
        if self._is_worker_running():
            return
        self._sync_ct_volume()
        cfg = self.build_config()
        err = self._validate_ready_to_run(cfg)
        if err:
            QMessageBox.warning(self, "Segmentation", err)
            return
        assert self._ct_hu is not None
        hu_copy = self._ct_hu.copy()
        sp, orig = self._ct_spacing, self._ct_origin

        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        self._run_t0 = time.monotonic()
        self._last_prog_ui = 0.0
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Starting segmentation on CPU…")
        self.btn_run.setEnabled(False)
        self.btn_apply_smoothing.setEnabled(False)
        self.btn_stop.setEnabled(True)

        sigs = _WorkerSignals(self)
        sigs.progress.connect(self._on_worker_progress)
        sigs.finished.connect(self._on_worker_finished)
        sigs.cancelled.connect(self._on_worker_cancelled)
        sigs.failed.connect(self._on_worker_failed)
        self._active_signals = sigs

        def _target() -> None:
            t_start = time.monotonic()
            try:
                raw_masks, labels, meta = self._execute_raw_and_postprocess(
                    hu_copy,
                    sp,
                    orig,
                    cfg,
                    progress_cb=lambda d, tot: sigs.progress.emit(int(d), int(tot)),
                    cancel_event=cancel_ev,
                )
                sigs.finished.emit(raw_masks, labels, time.monotonic() - t_start, meta)
            except seg_engine.SegmentationCancelled:
                sigs.cancelled.emit()
            except Exception as exc:
                sigs.failed.emit(str(exc))

        self._worker_thread = threading.Thread(target=_target, name="AutoSegWorker", daemon=True)
        self._worker_thread.start()

    def _on_stop_clicked(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.status_lbl.setText("Cancelling operation…")

    def _on_worker_progress(self, done: int, total: int) -> None:
        now = time.monotonic()
        if done not in (0, total) and (now - self._last_prog_ui) < 1.0:
            return
        self._last_prog_ui = now
        tot = max(1, int(total))
        self.progress_bar.setRange(0, tot)
        self.progress_bar.setValue(min(tot, max(0, int(done))))
        elapsed = max(now - self._run_t0, 1e-3)
        if done > 0 and tot > 1:
            rate = done / elapsed
            rem = max(0.0, (tot - done) / max(rate, 1e-6))
            mm, ss = divmod(int(round(rem)), 60)
            self.status_lbl.setText(f"Patch {done} / {tot} · {rate:.1f} patches/s · ETA {mm:02d}:{ss:02d}")
        else:
            self.status_lbl.setText(f"Running step {done} / {tot}…")

    def _finish_ui_run_state(self) -> None:
        self.btn_run.setEnabled(True)
        self.btn_apply_smoothing.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._cancel_event = None

    def _on_worker_cancelled(self) -> None:
        self._finish_ui_run_state()
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Segmentation cancelled.")

    def _on_worker_failed(self, msg: str) -> None:
        self._finish_ui_run_state()
        self.progress_bar.setValue(0)
        self.status_lbl.setText(f"Segmentation failed: {msg}")
        QMessageBox.warning(self, "Segmentation Error", msg)

    def _on_worker_finished(self, raw_masks: dict, labels: dict, elapsed_s: float, meta: Any = None) -> None:
        self._finish_ui_run_state()
        self._apply_raw_results(raw_masks, labels, elapsed_s, meta)

    def _update_qc_and_postprocess_labels(self) -> None:
        pp = self._postprocess_report
        if isinstance(pp, dict) and pp:
            mode = str(pp.get("mode") or "off")
            if mode == "off":
                self.postprocess_lbl.setText("Post-processing off (raw contours)")
            else:
                drift = float(pp.get("max_abs_volume_drift_pct") or 0.0)
                sigma = float(pp.get("sigma_mm") or self.smooth_sigma_spin.value())
                mode_lbl = {
                    "calibrated": "Calibrated smooth",
                    "gaussian": "Gaussian SDF",
                    "morphology": "Morphology clean",
                    "morphological": "Morphology clean",
                }.get(mode, mode)
                if mode in ("calibrated", "gaussian"):
                    self.postprocess_lbl.setText(f"{mode_lbl} ({sigma:.2f} mm, ΔV <= {drift:.1f}%)")
                else:
                    self.postprocess_lbl.setText(f"{mode_lbl} (ΔV <= {drift:.1f}%)")
            self.postprocess_lbl.setVisible(True)
        else:
            self.postprocess_lbl.setText("")
            self.postprocess_lbl.setVisible(False)

        qc_parts: list[str] = []
        has_warn = False
        ori_qc = self._orientation_qc
        if isinstance(ori_qc, dict) and ori_qc:
            corr = str(ori_qc.get("applied_correction") or ori_qc.get("pose_correction") or ori_qc.get("detected_pose") or "").strip()
            if corr and corr.lower() not in ("none", "identity"):
                qc_parts.append(f"Pose: {corr}")
            if ori_qc.get("plausible") is False:
                has_warn = True
            for w in (ori_qc.get("warnings") or []):
                has_warn = True
                cleaned = _format_qc_warning(str(w))
                if cleaned:
                    qc_parts.append(cleaned)

        summary = self._dose_prep_summary
        if isinstance(summary, dict) and summary:
            bc = summary.get("body_contour") if isinstance(summary.get("body_contour"), dict) else {}
            if bc:
                vol_cm3 = bc.get("volume_cm3")
                stripped = bc.get("stripped_exterior_voxels")
                if vol_cm3 is None and bc.get("volume_mm3") is not None:
                    vol_cm3 = float(bc["volume_mm3"]) / 1000.0
                if vol_cm3 is not None:
                    b_txt = f"kV Body: {format_volume_cc(float(vol_cm3))}"
                    if stripped is not None and int(stripped) > 0:
                        b_txt += f", stripped {int(stripped):,} exterior vox"
                    qc_parts.append(b_txt)
            hu_cal = summary.get("hu_calibration") if isinstance(summary.get("hu_calibration"), dict) else {}
            hu_warns = hu_cal.get("warnings") or []
            if hu_cal.get("plausible") is False or hu_warns:
                has_warn = True
                if hu_warns:
                    qc_parts.extend(_format_qc_warning(str(w)) for w in hu_warns if _format_qc_warning(str(w)))
                else:
                    qc_parts.append("HU calibration warning")

        if qc_parts:
            text = _sanitize_ui_text(" | ".join(qc_parts))
            self.qc_label.setText(text)
            if has_warn:
                self.qc_label.setStyleSheet("color: #f59e0b;")
            else:
                self.qc_label.setStyleSheet("")
            self.qc_label.setVisible(True)
        else:
            self.qc_label.setText("")
            self.qc_label.setStyleSheet("")
            self.qc_label.setVisible(False)

    def _apply_raw_results(
        self,
        raw_masks: dict[int, np.ndarray] | _LabelVolumeMaskMap,
        labels: dict[int, dict[str, Any]],
        elapsed_s: float,
        meta: dict[str, Any] | None = None,
    ) -> None:
        meta_d = meta if isinstance(meta, dict) else {}
        ms_out = meta_d.get("mouseseg_output")
        self._mouseseg_output = ms_out if isinstance(ms_out, seg_engine.MouseSegRunOutput) else None
        if self._mouseseg_output is not None:
            self._last_case_dir = str(self._mouseseg_output.case_dir)
            self._last_dose_ready_dir = str(self._mouseseg_output.dose_ready_dir) if self._mouseseg_output.dose_ready_dir else ""
            self._orientation_qc = dict(self._mouseseg_output.orientation_qc or {})
            self._dose_prep_summary = (
                dict(self._mouseseg_output.dose_prep_summary)
                if isinstance(self._mouseseg_output.dose_prep_summary, dict)
                else None
            )
            self._raw_body_mask_zyx = meta_d.get("raw_body_mask_zyx")
            self._last_ct_nifti_path = str(meta_d.get("ct_nifti_path") or "")
            self._last_ct_nifti_unmodified = bool(meta_d.get("ct_nifti_unmodified", False))
            self._last_nifti_qfac = float(meta_d.get("nifti_qfac", 1.0))
        else:
            self._raw_body_mask_zyx = None
            self._last_case_dir = ""
            self._last_dose_ready_dir = ""
            self._orientation_qc = None
            self._dose_prep_summary = None

        if isinstance(meta_d.get("entries"), dict) and isinstance(meta_d.get("post_masks"), Mapping):
            self._entries = meta_d["entries"]
            body_lid = self._infer_body_lid(self._entries, raw_masks, self._raw_body_mask_zyx)
            self._raw_masks = _pack_masks_to_vol_map(raw_masks, body_lid=body_lid)
            raw_post = meta_d["post_masks"]
            self._post_masks = (
                raw_post
                if isinstance(raw_post, _LabelVolumeMaskMap)
                else _pack_masks_to_vol_map(raw_post, body_lid=body_lid)
            )
            self._postprocess_report = meta_d.get("postprocess_report")
            if isinstance(meta_d.get("structure_stats"), dict):
                self._structure_stats = dict(meta_d["structure_stats"])
            else:
                self._structure_stats, _ = _compute_all_structure_stats(
                    self._post_masks, self._ct_hu, self._ct_spacing, sorted(self._entries)
                )
            self._best_slice_cache = dict(meta_d.get("best_slices") or {})
            self._display_label_dirty = True
            self._preview_legend_key = None
            self._populate_table()
            self._redraw_preview(immediate=True)
        else:
            self._entries = self._build_default_entries(raw_masks, labels, self._backend_key())
            body_lid = self._infer_body_lid(self._entries, raw_masks, self._raw_body_mask_zyx)
            self._raw_masks = _pack_masks_to_vol_map(raw_masks, body_lid=body_lid)
            self.apply_smoothing_sync(sync_case=False)

        self._update_qc_and_postprocess_labels()
        self._update_kv_action_buttons()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        if self._mouseseg_output is not None:
            lat = self._mouseseg_output.total_latency_s or elapsed_s
            self.status_lbl.setText(f"MouseSeg segmented {len(self._post_masks)} structures in {lat:.2f} s")
        else:
            self.status_lbl.setText(f"Segmented {len(self._post_masks)} structures in {elapsed_s:.1f} s")
        self._jump_to_informative_slice()
        if self.app is not None and hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()

    def _apply_smoothing_result(
        self,
        post_masks: _LabelVolumeMaskMap,
        pp_report: dict[str, Any] | None,
        sync_res: dict[str, Any] | None,
        structure_stats: dict[int, dict[str, float | int]],
        best_slices: dict[int, int],
    ) -> None:
        self._post_masks = post_masks
        self._postprocess_report = pp_report
        self._structure_stats = dict(structure_stats)
        self._best_slice_cache = dict(best_slices)
        self._display_label_dirty = True
        self._preview_legend_key = None

        if self._mouseseg_output is not None:
            self._mouseseg_output.postprocess_report = pp_report
            if isinstance(sync_res, dict) and "body_contour" in sync_res:
                self._dose_prep_summary = sync_res
                self._mouseseg_output.dose_prep_summary = sync_res
                cur_prep = self.workspace.kv_dose_prep
                if (
                    isinstance(cur_prep, dict)
                    and self._last_dose_ready_dir
                    and cur_prep.get("dose_ready_dir") == self._last_dose_ready_dir
                ):
                    self.workspace.set_kv_dose_prep(self._last_dose_ready_dir, summary=sync_res)

        self._update_qc_and_postprocess_labels()
        self._populate_table()
        self._redraw_preview(immediate=True)

    def _on_apply_smoothing_clicked(self) -> None:
        """Run contour smoothing, case sync, and stats off the Qt UI thread."""
        if self._is_worker_running():
            return
        if not self._raw_masks or self._ct_hu is None:
            self.apply_smoothing_sync(sync_case=False)
            return

        pp_cfg = self._build_postprocess_config()
        entries_snap = {int(k): dict(v) for k, v in self._entries.items()}
        body_lid = self._infer_body_lid(entries_snap, self._raw_masks, self._raw_body_mask_zyx)
        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        self.btn_run.setEnabled(False)
        self.btn_apply_smoothing.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setRange(0, 3)
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Applying contour smoothing on CPU…")

        worker = _SmoothingWorker(
            raw_masks=self._raw_masks,
            entries=entries_snap,
            spacing_xyz=self._ct_spacing,
            hu_zyx=self._ct_hu,
            pp_cfg=pp_cfg,
            body_mask_zyx=self._raw_body_mask_zyx,
            body_lid=body_lid,
            mouseseg_output=self._mouseseg_output,
            ct_nifti_unmodified=self._last_ct_nifti_unmodified,
            ct_nifti_path=self._last_ct_nifti_path,
            nifti_qfac=self._last_nifti_qfac,
            cancel_event=cancel_ev,
            parent=self,
        )
        self._smoothing_worker = worker
        worker.progress.connect(self._on_smoothing_progress)
        worker.finished_ok.connect(self._on_smoothing_finished)
        worker.cancelled.connect(self._on_smoothing_cancelled)
        worker.failed.connect(self._on_smoothing_failed)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_smoothing_progress(self, done: int, total: int) -> None:
        tot = max(1, int(total))
        self.progress_bar.setRange(0, tot)
        self.progress_bar.setValue(min(tot, max(0, int(done))))

    def _on_smoothing_finished(
        self,
        post_masks: _LabelVolumeMaskMap,
        pp_report: dict[str, Any] | None,
        sync_res: dict[str, Any] | None,
        structure_stats: dict[int, dict[str, float | int]],
        best_slices: dict[int, int],
        elapsed_s: float,
    ) -> None:
        self._smoothing_worker = None
        self._finish_ui_run_state()
        self._apply_smoothing_result(post_masks, pp_report, sync_res, structure_stats, best_slices)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.status_lbl.setText(f"Smoothed {len(self._post_masks)} structures in {elapsed_s:.2f} s")

    def _on_smoothing_cancelled(self) -> None:
        self._smoothing_worker = None
        self._finish_ui_run_state()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Contour smoothing cancelled.")

    def _on_smoothing_failed(self, msg: str) -> None:
        self._smoothing_worker = None
        self._finish_ui_run_state()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_lbl.setText(f"Contour smoothing failed: {msg}")
        QMessageBox.warning(self, "Smoothing Error", msg)

    def apply_smoothing_sync(self, *, sync_case: bool = True) -> None:
        """Synchronously re-apply contour post-processing on cached raw masks."""
        if not self._raw_masks or self._ct_hu is None:
            self._post_masks.clear()
            self._structure_stats.clear()
            self._best_slice_cache.clear()
            self._postprocess_report = None
            self._display_label_dirty = True
            self._preview_legend_key = None
            self._update_qc_and_postprocess_labels()
            self._populate_table()
            self._redraw_preview(immediate=True)
            return

        pp_cfg = self._build_postprocess_config()
        body_lid = self._infer_body_lid(self._entries, self._raw_masks, self._raw_body_mask_zyx)
        post_masks, pp_report, upd_body_zyx = _apply_contour_postprocess(
            self._raw_masks,
            self._entries,
            self._ct_spacing,
            pp_cfg,
            body_mask_zyx=self._raw_body_mask_zyx,
            body_lid=body_lid,
        )
        sync_res: dict[str, Any] | None = None
        if sync_case and self._mouseseg_output is not None:
            sync_res = self._sync_case_files_for_bundle(
                self._mouseseg_output,
                self._last_ct_nifti_unmodified,
                post_masks,
                upd_body_zyx,
                self._ct_spacing,
                pp_report,
                ct_nifti_path=self._last_ct_nifti_path,
                nifti_qfac=self._last_nifti_qfac,
                max_workers=pp_cfg.max_workers,
            )
        stats, best_slices = _compute_all_structure_stats(
            post_masks,
            self._ct_hu,
            self._ct_spacing,
            sorted(self._entries),
        )
        self._apply_smoothing_result(post_masks, pp_report, sync_res, stats, best_slices)

    def reapply_postprocessing(self, *, sync_case: bool = True) -> None:
        """Re-apply contour smoothing, island cleanup, largest-CC, and 3D holes on cached raw masks."""
        self.apply_smoothing_sync(sync_case=sync_case)

    def _populate_table(self) -> None:
        self._updating_table = True
        lids = sorted(self._entries)
        self.table.setRowCount(len(lids))
        missing_lids = [lid for lid in lids if lid not in self._structure_stats]
        if missing_lids and self._post_masks and self._ct_hu is not None:
            computed, _ = _compute_all_structure_stats(
                self._post_masks, self._ct_hu, self._ct_spacing, missing_lids
            )
            self._structure_stats.update(computed)

        for row, lid in enumerate(lids):
            ent = self._entries[lid]
            stats = self._structure_stats.get(lid) or {
                "voxels": 0,
                "volume_mm3": 0.0,
                "volume_cc": 0.0,
                "mean_hu": 0.0,
            }
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk.setCheckState(Qt.Checked if ent["import"] else Qt.Unchecked)
            chk.setIcon(_swatch_icon(ent["color"]))
            chk.setData(Qt.UserRole, lid)
            self.table.setItem(row, 0, chk)

            id_it = QTableWidgetItem(str(lid))
            id_it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            id_it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(row, 1, id_it)

            name_it = QTableWidgetItem(ent["name"])
            name_it.setFlags(Qt.ItemIsEditable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, 2, name_it)

            lcc_it = QTableWidgetItem()
            lcc_it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            lcc_it.setCheckState(Qt.Checked if ent["largest_cc"] else Qt.Unchecked)
            self.table.setItem(row, 3, lcc_it)

            for col, txt in (
                (4, f"{stats['volume_mm3']:.1f}"),
                (5, format_volume_cc(stats["volume_cc"])),
                (6, f"{stats['mean_hu']:.0f}"),
            ):
                st_it = QTableWidgetItem(txt)
                st_it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                st_it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, col, st_it)

        self._updating_table = False
        self._refresh_set_ptv_combo()

    def _refresh_set_ptv_combo(self) -> None:
        prev = self.set_ptv_combo.currentText()
        names = [self._entries[lid]["name"] for lid in sorted(self._entries) if self._entries[lid]["import"]]
        non_empty_names: list[str] = []
        for lid in sorted(self._entries):
            if not self._entries[lid]["import"]:
                continue
            st = self._structure_stats.get(lid)
            if st is not None:
                if int(st.get("voxels", 0)) > 0:
                    non_empty_names.append(self._entries[lid]["name"])
            elif lid in self._post_masks and np.any(self._post_masks[lid]):
                non_empty_names.append(self._entries[lid]["name"])
        self.set_ptv_combo.blockSignals(True)
        self.set_ptv_combo.clear()
        self.set_ptv_combo.addItem("(Keep current)")
        for n in names:
            self.set_ptv_combo.addItem(n)
        if prev in names:
            self.set_ptv_combo.setCurrentText(prev)
        elif self._backend_key() == "mouseseg" or self._mouseseg_output is not None:
            if "subcutaneous_tumor" in non_empty_names:
                self.set_ptv_combo.setCurrentText("subcutaneous_tumor")
            else:
                self.set_ptv_combo.setCurrentText("(Keep current)")
        else:
            ptv_cand = next((n for n in names if "ptv" in n.lower() or "tumor" in n.lower()), None)
            if ptv_cand:
                self.set_ptv_combo.setCurrentText(ptv_cand)
        self.set_ptv_combo.blockSignals(False)

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_table:
            return
        row, col = item.row(), item.column()
        lid_item = self.table.item(row, 0)
        if lid_item is None:
            return
        lid = int(lid_item.data(Qt.UserRole))
        ent = self._entries.get(lid)
        if ent is None:
            return
        if col == 0:
            ent["import"] = item.checkState() == Qt.Checked
            self._display_label_dirty = True
            self._preview_legend_key = None
            self._refresh_set_ptv_combo()
            self._redraw_preview()
        elif col == 2:
            cleaned = item.text().strip() or f"Organ_{lid}"
            ent["name"] = cleaned
            self._display_lut_dirty = True
            self._preview_legend_key = None
            self._refresh_set_ptv_combo()
            self._redraw_preview()
        elif col == 3:
            ent["largest_cc"] = item.checkState() == Qt.Checked
            if lid in self._raw_masks and self._ct_hu is not None:
                self.reapply_postprocessing()

    def _on_table_row_clicked(self, row: int, _col: int) -> None:
        lid_item = self.table.item(row, 0)
        if lid_item is None:
            return
        lid = int(lid_item.data(Qt.UserRole))
        st = self._structure_stats.get(lid)
        if st is not None and int(st.get("voxels", 0)) <= 0:
            return
        axis = self.orient_combo.currentIndex()
        proj_axes = tuple(i for i in range(3) if i != axis)
        if (
            isinstance(self._post_masks, _LabelVolumeMaskMap)
            and self._post_masks.label_vol is not None
            and lid not in self._post_masks._extra
        ):
            lv = self._post_masks.label_vol
            counts = (
                np.count_nonzero(lv > 0, axis=proj_axes)
                if (self._post_masks.body_lid is not None and lid == self._post_masks.body_lid)
                else np.count_nonzero(lv == lid, axis=proj_axes)
            )
        else:
            mask = self._post_masks.get(lid)
            if mask is None or not np.any(mask):
                return
            counts = np.count_nonzero(mask, axis=proj_axes)
        if counts.max() > 0:
            self.slice_slider.setValue(int(np.argmax(counts)))

    def selected_masks(self) -> dict[str, np.ndarray]:
        """Return checked ``{structure_name: mask_zyx}`` ready for import or export."""
        out: dict[str, np.ndarray] = {}
        for lid in sorted(self._entries):
            ent = self._entries[lid]
            if not ent["import"] or lid not in self._post_masks:
                continue
            st = self._structure_stats.get(lid)
            if st is not None and int(st.get("voxels", 0)) <= 0:
                continue
            mask = self._post_masks.get(lid)
            if mask is not None and (st is not None or np.any(mask)):
                out[ent["name"]] = mask
        return out

    def selected_colors(self) -> dict[str, tuple[float, float, float]]:
        return {ent["name"]: ent["color"] for ent in self._entries.values() if ent["import"]}

    def import_to_workspace(self) -> list[str]:
        """Import checked segmented masks into ``CT`` and ``DVH`` and hand off kV prep to ``Monte Carlo``."""
        masks = self.selected_masks()
        if not masks:
            return []
        ptv_choice = self.set_ptv_combo.currentText()
        set_ptv = None if ptv_choice.startswith("(") else ptv_choice
        imported = self.workspace.import_structures(
            masks,
            colors=self.selected_colors(),
            replace_existing=bool(self.replace_cb.isChecked()),
            set_ptv=set_ptv,
        )
        sent_kv = False
        if self._last_dose_ready_dir and Path(self._last_dose_ready_dir).is_dir():
            self.workspace.set_kv_dose_prep(self._last_dose_ready_dir, summary=self._dose_prep_summary)
            sent_kv = self.workspace.send_kv_prep_to_mc(
                self._last_dose_ready_dir,
                summary=self._dose_prep_summary,
                enable=True,
            )
        msg = f"Imported {len(imported)} segmented structures into CT and DVH."
        if sent_kv:
            msg = f"Imported {len(imported)} structures into CT & DVH and sent kV prep to Monte Carlo."
        self.workspace.show_status(msg)
        return imported

    def _on_send_kv_to_mc(self) -> None:
        if not (self._last_dose_ready_dir and Path(self._last_dose_ready_dir).is_dir()):
            QMessageBox.information(
                self,
                "kV Monte Carlo Prep",
                "Run MouseSeg with 'Prepare kV dose inputs' enabled first.",
            )
            return
        self.workspace.set_kv_dose_prep(self._last_dose_ready_dir, summary=self._dose_prep_summary)
        ok = self.workspace.send_kv_prep_to_mc(
            self._last_dose_ready_dir,
            summary=self._dose_prep_summary,
            enable=True,
        )
        if ok:
            self.workspace.show_status(f"Sent kV dose prep ({Path(self._last_dose_ready_dir).name}) to Monte Carlo.")
        else:
            self.workspace.show_status("Stored kV dose prep on workspace.")

    def _on_export_nifti(self) -> None:
        masks = self.selected_masks()
        if not masks:
            QMessageBox.information(self, "Export Mask", "Run segmentation and select at least one structure first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Segmentation Mask (NIfTI)", "mouse_segmentation.nii.gz",
            "NIfTI Volume (*.nii.gz *.nii)",
        )
        if path:
            nii_p, csv_p = seg_engine.export_labelmap_nifti(
                masks, path, self._ct_spacing, self._ct_origin, colors=self.selected_colors()
            )
            self.workspace.show_status(f"Exported {nii_p.name} and {csv_p.name}")

    def _on_export_kv_case(self) -> None:
        if not (self._last_case_dir and Path(self._last_case_dir).is_dir()):
            QMessageBox.information(
                self,
                "Export kV Case",
                "Run MouseSeg segmentation before exporting case outputs.",
            )
            return
        dest_root = QFileDialog.getExistingDirectory(self, "Select Destination Folder for kV Case")
        if not dest_root:
            return
        src_dir = Path(self._last_case_dir)
        dest_dir = Path(dest_root) / src_dir.name
        dest_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("mouse_seg_12class.nii.gz", "body_mask.nii.gz", "planning_ct.nii.gz", "seg_report.json"):
            src_file = src_dir / fname
            if src_file.is_file():
                shutil.copy2(src_file, dest_dir / fname)
        for subname in ("rois", "dose_inputs"):
            sub_src = src_dir / subname
            if sub_src.is_dir():
                shutil.copytree(sub_src, dest_dir / subname, dirs_exist_ok=True)
        self.workspace.show_status(f"Exported MouseSeg kV case to {dest_dir}")

    # ── 2D Slice Preview & Lifecycle Hooks ───────────────────────────────

    def _clear_segmentation_outputs(self) -> None:
        self._raw_masks.clear()
        self._post_masks.clear()
        self._entries.clear()
        self._structure_stats.clear()
        self._best_slice_cache.clear()
        self._display_label_zyx = None
        self._display_label_dirty = True
        self._display_lut_dirty = True
        self._display_rgb_lut = None
        self._display_fill_lut = None
        self._display_remap = None
        self._preview_legend_key = None
        self._mouseseg_output = None
        self._raw_body_mask_zyx = None
        self._last_case_dir = ""
        self._last_dose_ready_dir = ""
        self._orientation_qc = None
        self._dose_prep_summary = None
        self._postprocess_report = None
        self._tumor_seed_zyx = None
        if hasattr(self, "btn_pick_seed") and self.btn_pick_seed.isChecked():
            self.btn_pick_seed.setChecked(False)
        if hasattr(self, "seed_lbl"):
            self._update_seed_label()
        self.progress_bar.setValue(0)
        self._update_qc_and_postprocess_labels()
        self._update_kv_action_buttons()

    def _current_ct_signature(self) -> tuple[Any, ...] | None:
        ct = getattr(self.app, "ct_panel", None) if self.app is not None else None
        img = getattr(ct, "image", None) if ct is not None else None
        if img is None:
            return None
        mtime = int(img.GetMTime()) if hasattr(img, "GetMTime") else 0
        if hasattr(ct, "F") and hasattr(ct, "G") and hasattr(ct, "N"):
            fgn = (
                tuple(float(v) for v in ct.F),
                tuple(float(v) for v in ct.G),
                tuple(float(v) for v in ct.N),
            )
        else:
            fgn = self.workspace.ct_source_info().get("fgn")
        return (id(img), mtime, fgn)

    def _sync_ct_volume(self) -> None:
        ct = getattr(self.app, "ct_panel", None) if self.app is not None else None
        img = getattr(ct, "image", None) if ct is not None else None
        img_id = id(img) if img is not None else None
        if img is None:
            self._ct_hu = None
            self._ct_image_id = None
            self._cached_ct_signature = None
            self._clear_segmentation_outputs()
            self.slice_slider.setRange(0, 0)
            self.slice_lbl.setText("0 / 0")
            self.status_lbl.setText("Load a CT volume to run preclinical segmentation.")
            self._populate_table()
            self._dirty = True
            return
        sig = self._current_ct_signature()
        if sig is not None and sig == self._cached_ct_signature and self._ct_hu is not None:
            return
        vol_info = self.workspace.ct_volume()
        if vol_info is None:
            return
        hu, sp, orig = vol_info
        prev_shape = self._ct_hu.shape if self._ct_hu is not None else None
        new_ct = self._ct_image_id is not None and img_id != self._ct_image_id
        if new_ct:
            self._clear_segmentation_outputs()
            self._populate_table()
        self._ct_hu, self._ct_spacing, self._ct_origin = hu, sp, orig
        self._ct_image_id = img_id
        self._cached_ct_signature = sig
        self._dirty = True
        if prev_shape != hu.shape or new_ct or self._ct_image_id is None:
            self._reset_slice_slider(center=True)
        elif self.slice_slider.maximum() != max(0, self._axis_dim() - 1):
            self._reset_slice_slider(center=True)
        z, y, x = hu.shape
        if not self._post_masks:
            self.status_lbl.setText(f"Ready · CT {x}×{y}×{z} ({sp[0]:.3g}×{sp[1]:.3g}×{sp[2]:.3g} mm)")

    def _axis_dim(self) -> int:
        if self._ct_hu is None:
            return 0
        return int(self._ct_hu.shape[self.orient_combo.currentIndex()])

    def _reset_slice_slider(self, center: bool = False) -> None:
        n = self._axis_dim()
        self.slice_slider.blockSignals(True)
        if n <= 0:
            self.slice_slider.setRange(0, 0)
            self.slice_slider.setValue(0)
            self.slice_lbl.setText("0 / 0")
        else:
            self.slice_slider.setRange(0, n - 1)
            val = (n // 2) if center else min(self.slice_slider.value(), n - 1)
            self.slice_slider.setValue(val)
            self.slice_lbl.setText(f"{val + 1} / {n}")
        self.slice_slider.blockSignals(False)

    def _jump_to_informative_slice(self) -> None:
        if not self._post_masks or self._ct_hu is None:
            return
        axis = self.orient_combo.currentIndex()
        cached_idx = self._best_slice_cache.get(axis)
        if cached_idx is not None:
            n = self._axis_dim()
            if n > 0:
                self.slice_slider.setValue(max(0, min(n - 1, int(cached_idx))))
            return
        proj_axes = tuple(i for i in range(3) if i != axis)
        if isinstance(self._post_masks, _LabelVolumeMaskMap) and self._post_masks.label_vol is not None and not self._post_masks._extra:
            lv = self._post_masks.label_vol
            body_lid = self._post_masks.body_lid
            non_body = (lv > 0) & (lv != body_lid) if body_lid is not None else (lv > 0)
            target = non_body if np.any(non_body) else (lv > 0)
            score = np.count_nonzero(target, axis=proj_axes)
            if int(np.max(score)) > 0:
                best = int(np.argmax(score))
                self._best_slice_cache[axis] = best
                self.slice_slider.setValue(best)
            return
        non_body_l = [m for lid, m in self._post_masks.items() if "body" not in self._entries[lid]["name"].lower() and np.any(m)]
        target_list = non_body_l or [m for m in self._post_masks.values() if np.any(m)]
        if not target_list:
            return
        score = sum(np.count_nonzero(m, axis=proj_axes) for m in target_list)
        if int(np.max(score)) > 0:
            best = int(np.argmax(score))
            self._best_slice_cache[axis] = best
            self.slice_slider.setValue(best)

    def _on_orientation_changed(self) -> None:
        self._reset_slice_slider(center=True)
        self._jump_to_informative_slice()
        self._redraw_preview()

    def _on_slice_changed(self, val: int) -> None:
        n = self._axis_dim()
        self.slice_lbl.setText(f"{val + 1} / {n}" if n > 0 else "0 / 0")
        self._redraw_preview()

    def _on_opacity_changed(self, val: int) -> None:
        self.opacity_lbl.setText(f"{int(val)}%")
        self._redraw_preview()

    def _extract_2d(self, vol: np.ndarray, axis: int, idx: int) -> np.ndarray:
        idx = max(0, min(int(idx), vol.shape[axis] - 1))
        if axis == 0:
            return vol[idx, :, :]
        if axis == 1:
            return vol[:, idx, :]
        return vol[:, :, idx]

    def _ensure_display_caches(self) -> None:
        if self._display_label_dirty:
            checked_lids = [
                lid for lid in sorted(self._entries)
                if self._entries[lid]["import"] and lid in self._post_masks
            ]
            self._display_names = {}
            self._display_colors = {}
            if not checked_lids:
                self._display_label_zyx = None
                self._display_remap = None
            elif (
                isinstance(self._post_masks, _LabelVolumeMaskMap)
                and self._post_masks.label_vol is not None
                and not self._post_masks._extra
                and all(lid <= 255 for lid in checked_lids)
            ):
                self._display_label_zyx = self._post_masks.label_vol
                body_lid = self._post_masks.body_lid
                all_checked = all(
                    (lid in self._entries and self._entries[lid]["import"])
                    for lid in self._post_masks
                )
                if all_checked:
                    self._display_remap = None
                else:
                    body_checked = bool(
                        body_lid is not None
                        and body_lid <= 255
                        and body_lid in self._entries
                        and self._entries[body_lid]["import"]
                    )
                    remap = np.zeros(256, dtype=np.uint8)
                    for lid in self._post_masks:
                        if lid <= 255:
                            if lid in self._entries and self._entries[lid]["import"]:
                                remap[lid] = np.uint8(lid)
                            elif body_checked and body_lid is not None:
                                remap[lid] = np.uint8(body_lid)
                    self._display_remap = remap
                for lid in checked_lids:
                    self._display_names[lid] = self._entries[lid]["name"]
                    self._display_colors[lid] = legible_color(self._entries[lid]["color"])
            else:
                sample = next(iter(self._post_masks.values()))
                disp = np.zeros(sample.shape, dtype=np.uint8)
                ordered = sorted(
                    checked_lids,
                    key=lambda k: int((self._structure_stats.get(k) or {}).get("voxels", 0)),
                    reverse=True,
                )
                for idx_disp, lid in enumerate(ordered, start=1):
                    disp_id = lid if (1 <= lid <= 255 and len(ordered) <= 255 and max(ordered) <= 255) else min(255, idx_disp)
                    m = self._post_masks[lid]
                    disp[np.asarray(m) > 0] = np.uint8(disp_id)
                    self._display_names[disp_id] = self._entries[lid]["name"]
                    self._display_colors[disp_id] = legible_color(self._entries[lid]["color"])
                self._display_label_zyx = disp
                self._display_remap = None
            self._display_label_dirty = False
            self._display_lut_dirty = True

        if self._display_lut_dirty:
            if not self._display_names and self._display_label_zyx is not None:
                for lid in sorted(self._entries):
                    if self._entries[lid]["import"] and lid in self._post_masks and lid <= 255:
                        self._display_names[lid] = self._entries[lid]["name"]
                        self._display_colors[lid] = legible_color(self._entries[lid]["color"])
            max_disp = max(self._display_names.keys(), default=0)
            rgb_lut = np.zeros((max_disp + 1, 3), dtype=np.float32)
            fill_lut = np.zeros(max_disp + 1, dtype=np.float32)
            for disp_id, name in self._display_names.items():
                col = legible_color(
                    self._entries[disp_id]["color"] if disp_id in self._entries else self._display_colors[disp_id]
                )
                self._display_colors[disp_id] = col
                if disp_id in self._entries:
                    self._display_names[disp_id] = self._entries[disp_id]["name"]
                rgb_lut[disp_id, 0] = float(col[0])
                rgb_lut[disp_id, 1] = float(col[1])
                rgb_lut[disp_id, 2] = float(col[2])
                fill_lut[disp_id] = 0.28 if "body" in self._display_names[disp_id].lower() else 0.45
            self._display_rgb_lut = rgb_lut
            self._display_fill_lut = fill_lut
            self._display_lut_dirty = False

    def _compose_overlay_rgba(
        self,
        axis: int,
        idx: int,
        alpha: float,
    ) -> tuple[np.ndarray | None, tuple[int, ...]]:
        if alpha <= 0.0:
            return None, ()
        self._ensure_display_caches()
        if self._display_label_zyx is None or self._display_rgb_lut is None or self._display_fill_lut is None:
            return None, ()

        lbl_slice = self._extract_2d(self._display_label_zyx, axis, idx)
        if self._display_remap is not None:
            lbl_2d = self._display_remap[lbl_slice]
        else:
            lbl_2d = np.ascontiguousarray(lbl_slice)

        if not np.any(lbl_2d):
            return None, ()

        n_lut = self._display_rgb_lut.shape[0]
        lut_rgba = np.empty((n_lut, 4), dtype=np.float32)
        lut_rgba[:, :3] = self._display_rgb_lut
        lut_rgba[:, 3] = self._display_fill_lut * np.float32(alpha)
        lut_rgba[0, :] = 0.0

        rgba = lut_rgba[lbl_2d]
        h, w = lbl_2d.shape
        edge = np.zeros((h, w), dtype=bool)
        if h > 1:
            dy = lbl_2d[1:, :] != lbl_2d[:-1, :]
            edge[1:, :] |= dy
            edge[:-1, :] |= dy
        if w > 1:
            dx = lbl_2d[:, 1:] != lbl_2d[:, :-1]
            edge[:, 1:] |= dx
            edge[:, :-1] |= dx
        edge &= lbl_2d > 0
        if np.any(edge):
            rgba[edge, 3] = np.float32(min(1.0, float(alpha) * 1.6 + 0.35))

        counts = np.bincount(lbl_2d.ravel(), minlength=n_lut)
        present_ids = tuple(int(i) for i in (np.flatnonzero(counts[1:]) + 1) if int(i) in self._display_names)
        return rgba, present_ids

    def _render_preview_now(self) -> None:
        self._dirty = False
        if self._ct_hu is None:
            if self._preview_layout_key != ("empty",) or self._preview_ax is None:
                self.figure.clear()
                ax = self.figure.add_subplot(111)
                c = apply_mpl_theme(self.figure, ax)
                ax.grid(False)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(
                    0.5,
                    0.5,
                    "Load a CT volume to preview slices and segmented contours",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color=c["muted"],
                )
                self._preview_ax = ax
                self._ct_im = None
                self._ovl_im = None
                self._seed_marker = None
                self._seed_marker_bg = None
                self._preview_title = None
                self._preview_legend = None
                self._preview_legend_key = None
                self._preview_layout_key = ("empty",)
                safe_tight_layout(self.figure, self.canvas)
            return

        axis = self.orient_combo.currentIndex()
        idx = self.slice_slider.value()
        sl_hu = self._extract_2d(self._ct_hu, axis, idx)
        sx, sy, sz = self._ct_spacing
        z_dim, y_dim, x_dim = self._ct_hu.shape
        if axis == 0:
            extent, origin, xlab, ylab = [0.0, x_dim * sx, y_dim * sy, 0.0], "upper", "R / L (mm)", "A / P (mm)"
        elif axis == 1:
            extent, origin, xlab, ylab = [0.0, x_dim * sx, 0.0, z_dim * sz], "lower", "R / L (mm)", "I / S (mm)"
        else:
            extent, origin, xlab, ylab = [0.0, y_dim * sy, 0.0, z_dim * sz], "lower", "A / P (mm)", "I / S (mm)"

        preset = _WINDOW_PRESETS.get(self.win_combo.currentText())
        if preset is None:
            fg = sl_hu[sl_hu > -950.0]
            vmin, vmax = (
                np.percentile(fg, [1.0, 99.5])
                if fg.size >= 16
                else (float(sl_hu.min()), float(sl_hu.max()) + 1.0)
            )
        else:
            vmin, vmax = preset

        layout_key = (axis, self._ct_hu.shape, self._ct_spacing, theme.current_colors().get("bg"))
        if (
            self._preview_ax is None
            or self._ct_im is None
            or self._ovl_im is None
            or self._seed_marker is None
            or self._preview_layout_key != layout_key
        ):
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            c = apply_mpl_theme(self.figure, ax)
            ax.grid(False)
            self._ct_im = ax.imshow(
                sl_hu,
                cmap="gray",
                vmin=float(vmin),
                vmax=float(vmax),
                origin=origin,
                extent=extent,
                aspect="equal",
                interpolation="bilinear",
            )
            empty_rgba = np.zeros((*sl_hu.shape, 4), dtype=np.float32)
            self._ovl_im = ax.imshow(
                empty_rgba,
                origin=origin,
                extent=extent,
                aspect="equal",
                interpolation="nearest",
            )
            self._ovl_im.set_visible(False)
            (self._seed_marker_bg,) = ax.plot(
                [], [], marker="+", color="#fbbf24", markersize=13, markeredgewidth=2.8, zorder=10, linestyle="None"
            )
            (self._seed_marker,) = ax.plot(
                [], [], marker="+", color="#22d3ee", markersize=11, markeredgewidth=1.6, zorder=11, linestyle="None"
            )
            self._seed_marker_bg.set_visible(False)
            self._seed_marker.set_visible(False)
            ax.set_xlabel(xlab)
            ax.set_ylabel(ylab)
            self._preview_title = ax.set_title(
                f"{self.orient_combo.currentText()} Slice {idx + 1} / {self._axis_dim()}", pad=6
            )
            self._preview_ax = ax
            self._preview_legend = None
            self._preview_legend_key = None
            self._preview_layout_key = layout_key
            safe_tight_layout(self.figure, self.canvas)
        else:
            c = theme.current_colors()
            self._ct_im.set_data(sl_hu)
            self._ct_im.set_clim(float(vmin), float(vmax))
            if self._preview_title is not None:
                self._preview_title.set_text(
                    f"{self.orient_combo.currentText()} Slice {idx + 1} / {self._axis_dim()}"
                )

        alpha = float(self.opacity_slider.value()) / 100.0
        rgba, present_ids = self._compose_overlay_rgba(axis, idx, alpha)
        if rgba is not None:
            self._ovl_im.set_data(rgba)
            self._ovl_im.set_visible(True)
        else:
            self._ovl_im.set_visible(False)

        if present_ids != self._preview_legend_key:
            self._preview_legend_key = present_ids
            if present_ids:
                handles = [
                    Line2D([0], [0], color=self._display_colors[lid], lw=2.2, label=self._display_names[lid])
                    for lid in present_ids
                ]
                self._preview_legend = self._preview_ax.legend(
                    handles=handles,
                    loc="upper right",
                    frameon=True,
                    facecolor=c["card"],
                    edgecolor=c["border"],
                    labelcolor=c["text"],
                )
            else:
                if self._preview_legend is not None:
                    self._preview_legend.remove()
                    self._preview_legend = None

        show_seed = False
        if self._tumor_seed_zyx is not None:
            sz_i, sy_i, sx_i = self._tumor_seed_zyx
            if abs(int(self._tumor_seed_zyx[axis]) - idx) <= 1:
                if axis == 0:
                    mx, my = (sx_i + 0.5) * sx, (sy_i + 0.5) * sy
                elif axis == 1:
                    mx, my = (sx_i + 0.5) * sx, (sz_i + 0.5) * sz
                else:
                    mx, my = (sy_i + 0.5) * sy, (sz_i + 0.5) * sz
                self._seed_marker_bg.set_data([mx], [my])
                self._seed_marker.set_data([mx], [my])
                show_seed = True
        self._seed_marker_bg.set_visible(show_seed)
        self._seed_marker.set_visible(show_seed)

    def flush_preview(self, *, sync_draw: bool = False) -> None:
        """Render any pending coalesced preview update immediately."""
        self._preview_timer.stop()
        self._preview_pending = False
        if not self.isVisible():
            self._dirty = True
            return
        self._render_preview_now()
        if sync_draw:
            self.canvas.draw()
        else:
            self.canvas.draw_idle()

    def _redraw_preview(self, *_args: Any, immediate: bool | None = None) -> None:
        if not self.isVisible():
            self._dirty = True
            return
        if immediate is None:
            immediate = not (self.slice_slider.isSliderDown() or self.opacity_slider.isSliderDown())
        if not immediate:
            self._preview_pending = True
            self._preview_timer.start()
            return
        self._preview_timer.stop()
        self._preview_pending = False
        self._render_preview_now()
        self.canvas.draw_idle()

    def on_activated(self) -> None:
        """Activate tab using cached CT signature to avoid redundant 3D copies."""
        sig = self._current_ct_signature()
        if sig is not None and sig == self._cached_ct_signature and self._ct_hu is not None:
            if self._dirty:
                self._redraw_preview(immediate=True)
            return
        self._sync_ct_volume()
        if self._dirty or self._ct_hu is not None:
            self._redraw_preview(immediate=True)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.on_activated()

    def closeEvent(self, event) -> None:
        self._preview_timer.stop()
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._smoothing_worker is not None and self._smoothing_worker.isRunning():
            self._smoothing_worker.wait(1500)
        super().closeEvent(event)

    def is_ready(self) -> tuple[bool, str]:
        ok = bool(self.workspace.has_ct and self._post_masks)
        return ok, (f"{len(self._post_masks)} segmented structures" if ok else "Run segmentation on a loaded CT")

    def on_study_changed(self) -> None:
        ct = getattr(self.app, "ct_panel", None) if self.app is not None else None
        img = getattr(ct, "image", None) if ct is not None else None
        img_id = id(img) if img is not None else None
        if img_id != self._ct_image_id and (self._raw_masks or self._post_masks or self._last_case_dir):
            self._clear_segmentation_outputs()
            self._populate_table()
            if img is None:
                self._ct_hu = None
                self._ct_image_id = None
                self._cached_ct_signature = None
                self.status_lbl.setText("Load a CT volume to run preclinical segmentation.")
        if not self.isVisible():
            self._dirty = True
            return
        self._sync_ct_volume()
        self._redraw_preview(immediate=True)

    def save_state(
        self,
        study_dir: Path | None = None,
        study_stem: str | None = None,
    ) -> dict:
        if study_dir is not None:
            self._study_dir = Path(study_dir)
        state: dict[str, Any] = {
            "backend": self.backend_combo.currentText(),
            "model_path": self._model_path,
            "mouseseg_custom_model_path": self._ms_custom_model_path,
            "mouseseg_variant": self.ms_variant_combo.currentText(),
            "mouseseg_exec_mode": self.ms_exec_combo.currentText(),
            "mouseseg_orientation_mode": self.ms_orient_combo.currentText(),
            "ms_preset": self.ms_preset_combo.currentText(),
            "ms_keep_single_gtv": bool(self.ms_single_gtv_cb.isChecked()),
            "ms_seed_zyx": list(self._tumor_seed_zyx) if self._tumor_seed_zyx is not None else None,
            "mouseseg_tumor_threshold": float(self.ms_tumor_thresh_spin.value()),
            "mouseseg_conflict_policy": self.ms_conflict_combo.currentText(),
            "mouseseg_min_tumor_vol_mm3": float(self.ms_min_tumor_spin.value()),
            "mouseseg_include_body": bool(self.ms_include_body_cb.isChecked()),
            "mouseseg_write_rois": bool(self.ms_write_rois_cb.isChecked()),
            "mouseseg_prepare_kv_dose": bool(self.ms_prepare_kv_cb.isChecked()),
            "postprocess_mode": self.postprocess_mode_combo.currentText(),
            "smooth_sigma_mm": float(self.smooth_sigma_spin.value()),
            "calibrate_volume": bool(self.calibrate_vol_cb.isChecked()),
            "last_case_dir": self._last_case_dir,
            "dose_ready_dir": self._last_dose_ready_dir,
            "orientation_qc": self._orientation_qc,
            "dose_prep_summary": self._dose_prep_summary,
            "postprocess_report": self._postprocess_report,
            "arch_hint": self.arch_combo.currentText(),
            "cli_command": self.cli_edit.text(),
            "spacing_mode": self.spacing_combo.currentText(),
            "resample_xyz": [float(self.sp_x_spin.value()), float(self.sp_y_spin.value()), float(self.sp_z_spin.value())],
            "intensity_mode": self.intensity_combo.currentText(),
            "hu_min": float(self.hu_min_spin.value()),
            "hu_max": float(self.hu_max_spin.value()),
            "remove_bed": bool(self.remove_bed_cb.isChecked()),
            "device": self.device_combo.currentText(),
            "cpu_threads": int(self.threads_spin.value()),
            "patch_mode": self.patch_mode_combo.currentText(),
            "patch_xyz": [int(self.patch_x_spin.value()), int(self.patch_y_spin.value()), int(self.patch_z_spin.value())],
            "overlap": float(self.overlap_spin.value()),
            "axis_order": self.axis_order_combo.currentText(),
            "binary_threshold": float(self.thresh_spin.value()),
            "min_island_mm3": float(self.min_island_spin.value()),
            "fill_holes_3d": bool(self.fill_holes_cb.isChecked()),
            "replace_existing": bool(self.replace_cb.isChecked()),
            "orientation": self.orient_combo.currentText(),
            "window_preset": self.win_combo.currentText(),
            "overlay_opacity": int(self.opacity_slider.value()),
        }
        if study_dir is not None and study_stem:
            npz_path = Path(study_dir) / f"{study_stem}_seg.npz"
            non_empty = {
                str(lid): m.astype(np.uint8)
                for lid, m in self._raw_masks.items()
                if m is not None and np.any(m)
            }
            if non_empty:
                try:
                    np.savez_compressed(npz_path, **non_empty)
                    state["seg_npz"] = npz_path.name
                    state["entries"] = {
                        str(lid): {
                            "name": str(self._entries[lid]["name"]),
                            "color": [float(c) for c in self._entries[lid]["color"]],
                            "import": bool(self._entries[lid]["import"]),
                            "largest_cc": bool(self._entries[lid]["largest_cc"]),
                        }
                        for lid in sorted(self._raw_masks)
                        if str(lid) in non_empty and lid in self._entries
                    }
                except Exception:
                    pass
            elif npz_path.exists():
                try:
                    npz_path.unlink()
                except OSError:
                    pass
        return state

    def load_state(self, state: dict, study_dir: Path | None = None) -> None:
        if not isinstance(state, dict):
            return
        self._study_dir = Path(study_dir) if study_dir is not None else None
        self._model_path = str(state.get("model_path") or "")
        self._ms_custom_model_path = str(state.get("mouseseg_custom_model_path") or "")
        self._suppress_post_signals = True
        self._suppress_preset_signals = True
        try:
            pairs = (
                (self.backend_combo, "setCurrentText", "backend"),
                (self.ms_variant_combo, "setCurrentText", "mouseseg_variant"),
                (self.ms_exec_combo, "setCurrentText", "mouseseg_exec_mode"),
                (self.ms_orient_combo, "setCurrentText", "mouseseg_orientation_mode"),
                (self.ms_preset_combo, "setCurrentText", "ms_preset"),
                (self.ms_single_gtv_cb, "setChecked", "ms_keep_single_gtv"),
                (self.ms_tumor_thresh_spin, "setValue", "mouseseg_tumor_threshold"),
                (self.ms_conflict_combo, "setCurrentText", "mouseseg_conflict_policy"),
                (self.ms_min_tumor_spin, "setValue", "mouseseg_min_tumor_vol_mm3"),
                (self.ms_include_body_cb, "setChecked", "mouseseg_include_body"),
                (self.ms_write_rois_cb, "setChecked", "mouseseg_write_rois"),
                (self.ms_prepare_kv_cb, "setChecked", "mouseseg_prepare_kv_dose"),
                (self.postprocess_mode_combo, "setCurrentText", "postprocess_mode"),
                (self.smooth_sigma_spin, "setValue", "smooth_sigma_mm"),
                (self.calibrate_vol_cb, "setChecked", "calibrate_volume"),
                (self.arch_combo, "setCurrentText", "arch_hint"),
                (self.cli_edit, "setText", "cli_command"),
                (self.spacing_combo, "setCurrentText", "spacing_mode"),
                (self.intensity_combo, "setCurrentText", "intensity_mode"),
                (self.hu_min_spin, "setValue", "hu_min"),
                (self.hu_max_spin, "setValue", "hu_max"),
                (self.remove_bed_cb, "setChecked", "remove_bed"),
                (self.device_combo, "setCurrentText", "device"),
                (self.threads_spin, "setValue", "cpu_threads"),
                (self.patch_mode_combo, "setCurrentText", "patch_mode"),
                (self.overlap_spin, "setValue", "overlap"),
                (self.axis_order_combo, "setCurrentText", "axis_order"),
                (self.thresh_spin, "setValue", "binary_threshold"),
                (self.min_island_spin, "setValue", "min_island_mm3"),
                (self.fill_holes_cb, "setChecked", "fill_holes_3d"),
                (self.replace_cb, "setChecked", "replace_existing"),
                (self.orient_combo, "setCurrentText", "orientation"),
                (self.win_combo, "setCurrentText", "window_preset"),
                (self.opacity_slider, "setValue", "overlay_opacity"),
            )
            for widget, setter, key in pairs:
                if key in state and state[key] is not None:
                    widget.blockSignals(True)
                    getattr(widget, setter)(state[key])
                    widget.blockSignals(False)
            if isinstance(state.get("resample_xyz"), (list, tuple)) and len(state["resample_xyz"]) == 3:
                for sp_w, val in zip((self.sp_x_spin, self.sp_y_spin, self.sp_z_spin), state["resample_xyz"]):
                    sp_w.blockSignals(True)
                    sp_w.setValue(float(val))
                    sp_w.blockSignals(False)
            if isinstance(state.get("patch_xyz"), (list, tuple)) and len(state["patch_xyz"]) == 3:
                for pw, val in zip((self.patch_x_spin, self.patch_y_spin, self.patch_z_spin), state["patch_xyz"]):
                    pw.blockSignals(True)
                    pw.setValue(int(val))
                    pw.blockSignals(False)
            self.opacity_lbl.setText(f"{int(self.opacity_slider.value())}%")
            self._on_backend_changed()
            self._on_spacing_mode_changed()
            self._on_patch_mode_changed()
            self._on_postprocess_ctrl_changed()
        finally:
            self._suppress_post_signals = False
            self._suppress_preset_signals = False

        self._clear_segmentation_outputs()
        self._last_case_dir = str(state.get("last_case_dir") or "")
        self._last_dose_ready_dir = str(state.get("dose_ready_dir") or "")
        if isinstance(state.get("orientation_qc"), dict):
            self._orientation_qc = dict(state["orientation_qc"])
        if isinstance(state.get("dose_prep_summary"), dict):
            self._dose_prep_summary = dict(state["dose_prep_summary"])
        elif self._last_dose_ready_dir and Path(self._last_dose_ready_dir).is_dir():
            sum_file = Path(self._last_dose_ready_dir) / "dose_prep_summary.json"
            if sum_file.is_file():
                try:
                    self._dose_prep_summary = json.loads(sum_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
        if isinstance(state.get("postprocess_report"), dict):
            self._postprocess_report = dict(state["postprocess_report"])

        self._ct_image_id = None
        self._cached_ct_signature = None
        saved_case_dir = self._last_case_dir
        saved_dose_dir = self._last_dose_ready_dir
        saved_oqc = self._orientation_qc
        saved_dps = self._dose_prep_summary
        saved_ppr = self._postprocess_report
        self._sync_ct_volume()
        self._last_case_dir = saved_case_dir
        self._last_dose_ready_dir = saved_dose_dir
        self._orientation_qc = saved_oqc
        self._dose_prep_summary = saved_dps
        self._postprocess_report = saved_ppr
        raw_seed = state.get("ms_seed_zyx")
        if isinstance(raw_seed, (list, tuple)) and len(raw_seed) == 3:
            self._tumor_seed_zyx = (int(raw_seed[0]), int(raw_seed[1]), int(raw_seed[2]))
        else:
            self._tumor_seed_zyx = None
        self._update_seed_label()

        seg_npz = state.get("seg_npz")
        if study_dir is not None and seg_npz and self._ct_hu is not None:
            npz_path = Path(study_dir) / str(seg_npz)
            if npz_path.is_file():
                try:
                    saved_entries = state.get("entries") or {}
                    loaded_dict: dict[int, np.ndarray] = {}
                    with np.load(npz_path) as bundle:
                        for k in bundle.files:
                            lid = int(k)
                            arr = np.asarray(bundle[k], dtype=np.uint8)
                            if arr.shape != self._ct_hu.shape:
                                continue
                            loaded_dict[lid] = arr
                            meta = saved_entries.get(str(lid)) or {}
                            name = str(meta.get("name") or f"Organ_{lid}")
                            raw_col = meta.get("color") or seg_engine.default_label_color(lid)
                            col = (float(raw_col[0]), float(raw_col[1]), float(raw_col[2]))
                            default_lcc = name.lower() in ("mouse_body", "body", "heart", "liver", "brain")
                            self._entries[lid] = {
                                "name": name,
                                "color": col,
                                "import": bool(meta.get("import", True)),
                                "largest_cc": bool(meta.get("largest_cc", default_lcc)),
                            }
                    if loaded_dict:
                        body_lid = self._infer_body_lid(self._entries, loaded_dict, None)
                        self._raw_masks = _pack_masks_to_vol_map(loaded_dict, body_lid=body_lid)
                        if seg_engine.MOUSESEG_BODY_LABEL_ID in self._raw_masks:
                            self._raw_body_mask_zyx = self._raw_masks[seg_engine.MOUSESEG_BODY_LABEL_ID]
                        self.apply_smoothing_sync(sync_case=False)
                        self.progress_bar.setRange(0, 100)
                        self.progress_bar.setValue(100)
                        self.status_lbl.setText(f"Segmented {len(self._post_masks)} structures (restored)")
                        self._jump_to_informative_slice()
                except Exception:
                    self._clear_segmentation_outputs()
        if not self._raw_masks:
            self._update_qc_and_postprocess_labels()
            self._populate_table()
        self._update_kv_action_buttons()
        if self._last_dose_ready_dir and Path(self._last_dose_ready_dir).is_dir():
            self.workspace.set_kv_dose_prep(self._last_dose_ready_dir, summary=self._dose_prep_summary)

        if self.isVisible():
            self._redraw_preview(immediate=True)
        else:
            self._dirty = True
