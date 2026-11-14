"""Collimator panel — Beam's-Eye View (BEV) aperture extraction and TOPAS .ap export.

Projects the CT tab's selected PTV onto the anterior BEV plane ``(LPS-X, LPS-Z)``,
centers the aperture on the ROI centroid, applies radial margin / convex hull /
polygon simplification, overlays a cached CT maximum-intensity DRR backdrop, and
exports or pushes the resulting ``XYCoordinates`` aperture to Monte Carlo.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pydicom
import vtk
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

import theme
from panels.base import BasePanel, NoScrollDoubleSpinBox

SIMPLIFY_METHODS = ("None", "RDP", "Visvalingam-Whyatt")


def _nice_grid_step(span: float) -> float:
    """Choose a 1-2-5 mm grid step targeting ~8 divisions across ``span``."""
    raw = max(float(span), 1e-3) / 8.0
    exp = 10.0 ** math.floor(math.log10(raw))
    frac = raw / exp
    if frac <= 1.5:
        return exp
    if frac <= 3.5:
        return 2.0 * exp
    if frac <= 7.5:
        return 5.0 * exp
    return 10.0 * exp


# ---------------------------------------------------------------------------
# BEV preview widget
# ---------------------------------------------------------------------------


class BEVPreview(QWidget):
    """Theme-aware QPainter preview of the extracted BEV aperture polygon (mm)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._points: list[tuple[float, float]] = []
        self._original_points: list[tuple[float, float]] = []
        self._meta = ""
        self._drr_image: QImage | None = None
        self._drr_extent: tuple[float, float, float, float] | None = None

    def set_bev(
        self,
        points,
        original_points=(),
        meta: str = "",
        drr_image: QImage | None = None,
        drr_extent: tuple | None = None,
    ):
        self._points = list(points)
        self._original_points = list(original_points)
        self._meta = meta
        self._drr_image = drr_image
        self._drr_extent = drr_extent
        self.update()

    def set_polygon(self, points, meta=""):
        self._points = list(points)
        self._meta = meta
        self.update()

    def set_original_polygon(self, points):
        self._original_points = list(points)
        self.update()

    def set_drr(self, qimage: QImage | None, extent: tuple | None):
        self._drr_image = qimage
        self._drr_extent = extent
        self.update()

    def clear(self):
        self._points = []
        self._original_points = []
        self._meta = ""
        self._drr_image = None
        self._drr_extent = None
        self.update()

    @staticmethod
    def _draw_hud_pill(painter: QPainter, rect: QRectF, text: str, align: Qt.AlignmentFlag,
                       text_color: QColor, bg_color: QColor, border_color: QColor):
        if not text:
            return
        fm = painter.fontMetrics()
        flags = int(align) | int(Qt.TextWordWrap)
        bounds = fm.boundingRect(rect.toRect(), flags, text)
        pad_x, pad_y = 7, 4
        pill = QRectF(bounds).adjusted(-pad_x, -pad_y, pad_x, pad_y)
        painter.setPen(QPen(border_color, 1))
        painter.setBrush(QBrush(bg_color))
        painter.drawRoundedRect(pill, 5, 5)
        painter.setPen(text_color)
        painter.drawText(bounds, flags, text)

    def paintEvent(self, _event):
        c = theme.current_colors()
        is_light = theme.current_mode() == "light"
        has_drr = self._drr_image is not None and self._drr_extent is not None
        dark_canvas = has_drr or not is_light

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)

        p.fillRect(self.rect(), QColor(c["bg"]))
        rect = self.rect().adjusted(10, 10, -10, -10)
        canvas_bg = QColor("#0b0d10") if has_drr else QColor(c["card"])
        p.fillRect(rect, canvas_bg)

        font = self.font()
        if not self._points and not has_drr:
            p.setPen(QPen(QColor(c["border"]), 1))
            p.setBrush(Qt.NoBrush)
            p.drawRect(rect)
            font.setPointSize(11)
            p.setFont(font)
            p.setPen(QColor(c["muted"]))
            p.drawText(
                rect,
                Qt.AlignCenter,
                "No BEV aperture yet\n\nLoad CT + contours, select a PTV in the CT tab,\n"
                "and click Extract / Update BEV.",
            )
            return

        all_pts = self._points + self._original_points
        if all_pts:
            arr = np.asarray(all_pts, dtype=float)
            x_min, y_min = map(float, arr.min(axis=0))
            x_max, y_max = map(float, arr.max(axis=0))
        else:
            x_min, x_max, y_min, y_max = self._drr_extent

        if has_drr:
            dx0, dx1, dy0, dy1 = self._drr_extent
            x_min, x_max = min(x_min, dx0), max(x_max, dx1)
            y_min, y_max = min(y_min, dy0), max(y_max, dy1)

        x_span = max(x_max - x_min, 1.0)
        y_span = max(y_max - y_min, 1.0)
        pad = 0.14
        scale = min(
            rect.width() / (x_span * (1.0 + 2.0 * pad)),
            rect.height() / (y_span * (1.0 + 2.0 * pad)),
        )
        cx_w, cy_w = rect.center().x(), rect.center().y()
        cx_d, cy_d = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)

        def to_px(x: float, y: float) -> QPointF:
            return QPointF(cx_w + (x - cx_d) * scale, cy_w - (y - cy_d) * scale)

        p.save()
        p.setClipRect(rect)

        if has_drr:
            dx0, dx1, dy0, dy1 = self._drr_extent
            target = QRectF(to_px(dx0, dy1), to_px(dx1, dy0)).normalized()
            p.drawImage(target, self._drr_image)

        step = _nice_grid_step(max(x_span, y_span))
        if self._points:
            grid_pen = (
                QColor(255, 255, 255, 30) if dark_canvas else QColor(c["border"])
            )
            p.setPen(QPen(grid_pen, 1, Qt.DotLine))
            x_lo = x_min - x_span * pad
            x_hi = x_max + x_span * pad
            y_lo = y_min - y_span * pad
            y_hi = y_max + y_span * pad

            gx_start = math.floor(x_lo / step) * step
            n_gx = min(int(math.ceil((x_hi - gx_start) / step)) + 1, 64)
            for k in range(n_gx):
                gx = gx_start + k * step
                p.drawLine(to_px(gx, y_lo), to_px(gx, y_hi))

            gy_start = math.floor(y_lo / step) * step
            n_gy = min(int(math.ceil((y_hi - gy_start) / step)) + 1, 64)
            for k in range(n_gy):
                gy = gy_start + k * step
                p.drawLine(to_px(x_lo, gy), to_px(x_hi, gy))

            axis_pen = (
                QColor(255, 255, 255, 78) if dark_canvas else QColor(c["border_hi"])
            )
            p.setPen(QPen(axis_pen, 1))
            p.drawLine(to_px(x_lo, 0.0), to_px(x_hi, 0.0))
            p.drawLine(to_px(0.0, y_lo), to_px(0.0, y_hi))

            if self._original_points:
                orig_poly = QPolygonF([to_px(x, y) for x, y in self._original_points])
                orig_col = (
                    QColor(251, 191, 36, 150)
                    if dark_canvas
                    else QColor(180, 83, 9, 150)
                )
                p.setPen(QPen(orig_col, 1.0, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawPolygon(orig_poly)

            poly = QPolygonF([to_px(x, y) for x, y in self._points])
            stroke = QColor("#fbbf24") if dark_canvas else QColor("#d97706")
            fill = (
                QColor(251, 191, 36, 44)
                if dark_canvas
                else QColor(217, 119, 6, 34)
            )
            dot_col = QColor("#fde68a") if dark_canvas else QColor("#b45309")
            p.setPen(QPen(stroke, 1.8))
            p.setBrush(QBrush(fill))
            p.drawPolygon(poly)

            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(dot_col))
            for x, y in self._points:
                p.drawEllipse(to_px(x, y), 2.2, 2.2)

        p.restore()

        p.setPen(QPen(QColor(c["border"]), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect)

        font.setPointSize(9)
        p.setFont(font)
        hud_text = QColor("#e6e9ef") if dark_canvas else QColor(c["text"])
        hud_bg = (
            QColor(15, 17, 21, 190) if has_drr else QColor(c["card_hi"])
        )
        hud_border = (
            QColor(255, 255, 255, 36) if has_drr else QColor(c["border"])
        )
        inner_hud = QRectF(rect.adjusted(10, 10, -10, -10))

        if self._meta:
            self._draw_hud_pill(
                p, inner_hud, self._meta, Qt.AlignTop | Qt.AlignLeft,
                hud_text, hud_bg, hud_border,
            )
        if self._points:
            pts_arr = np.asarray(self._points, dtype=float)
            px0, py0 = pts_arr.min(axis=0)
            px1, py1 = pts_arr.max(axis=0)
            bbox_txt = (
                f"{len(self._points)} pts  ·  "
                f"x [{px0:.1f}, {px1:.1f}] mm  ·  "
                f"y [{py0:.1f}, {py1:.1f}] mm  ·  "
                f"grid {step:g} mm"
            )
            self._draw_hud_pill(
                p, inner_hud, bbox_txt, Qt.AlignBottom | Qt.AlignLeft,
                hud_text, hud_bg, hud_border,
            )


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _ensure_closed(points):
    if not points:
        return points
    first, last = points[0], points[-1]
    if abs(first[0] - last[0]) > 1e-6 or abs(first[1] - last[1]) > 1e-6:
        return list(points) + [first]
    return list(points)


def _convex_hull(points):
    """Return convex-hull vertices of a 2D polygon, or None if scipy is missing."""
    if len(points) < 3:
        return list(points)
    try:
        from scipy.spatial import ConvexHull

        arr = np.asarray(points, dtype=np.float64)
        hull = ConvexHull(arr)
        return [tuple(arr[i].tolist()) for i in hull.vertices]
    except ImportError:
        return None


def _simplify_rdp(points, tolerance):
    try:
        import rdp

        out = rdp.rdp(np.asarray(points, dtype=np.float64), epsilon=tolerance)
        return [tuple(p) for p in out.tolist()]
    except ImportError:
        return None


def _simplify_vw(points, area_threshold):
    try:
        from simplification.cutil import simplify_coords_vw

        return [tuple(p) for p in simplify_coords_vw(list(points), area_threshold)]
    except ImportError:
        return None


def _bev_axis_decomposition(proj_axis_ijk: int):
    """Return ``(np_axis, rows_ijk, cols_ijk)`` for a (Z, Y, X) NumPy volume."""
    np_axis = 2 - proj_axis_ijk
    rows_ijk, cols_ijk = sorted(
        (a for a in (0, 1, 2) if a != proj_axis_ijk), reverse=True
    )
    return np_axis, rows_ijk, cols_ijk


def _vtk_volume_to_numpy(vtk_image):
    """Return the ``(Z, Y, X)`` NumPy view of ``vtk_image``, or ``None``."""
    scalars = vtk_image.GetPointData().GetScalars()
    if scalars is None:
        return None
    dims = vtk_image.GetDimensions()
    try:
        return np.reshape(vtk_to_numpy(scalars), (dims[2], dims[1], dims[0]))
    except ValueError:
        return None


def cross_section_polygon_from_mask(vtk_mask, proj_axis_ijk: int):
    """Extract ordered 3D world-space contour vertices on the max-area BEV slice.

    Pads the 2D binary slice with a 1-voxel zero border before running
    ``vtkContourFilter`` + ``vtkStripper`` so structures touching the CT
    grid boundary still produce closed loops.
    """
    vol = _vtk_volume_to_numpy(vtk_mask)
    if vol is None:
        return []
    spacing = vtk_mask.GetSpacing()
    origin = np.asarray(vtk_mask.GetOrigin(), dtype=np.float64)

    np_axis, rows_ijk, cols_ijk = _bev_axis_decomposition(proj_axis_ijk)
    other_np = tuple(a for a in (0, 1, 2) if a != np_axis)
    areas = np.count_nonzero(vol > 0, axis=other_np)
    if areas.size == 0 or int(areas.max()) == 0:
        return []
    best_idx = int(np.argmax(areas))

    slice_2d = (np.take(vol, best_idx, axis=np_axis) > 0).astype(np.float32)
    nrows, ncols = slice_2d.shape
    if nrows < 1 or ncols < 1:
        return []

    padded = np.pad(slice_2d, 1, mode="constant", constant_values=0.0)
    sp_col = float(spacing[cols_ijk])
    sp_row = float(spacing[rows_ijk])

    img2d = vtk.vtkImageData()
    img2d.SetDimensions(int(ncols + 2), int(nrows + 2), 1)
    img2d.SetSpacing(sp_col, sp_row, 1.0)
    img2d.SetOrigin(-sp_col, -sp_row, 0.0)
    img2d.GetPointData().SetScalars(
        numpy_to_vtk(
            np.ascontiguousarray(padded).ravel(),
            deep=True,
            array_type=vtk.VTK_FLOAT,
        )
    )

    cf = vtk.vtkContourFilter()
    cf.SetInputData(img2d)
    cf.SetValue(0, 0.5)

    stripper = vtk.vtkStripper()
    stripper.SetInputConnection(cf.GetOutputPort())
    stripper.JoinContiguousSegmentsOn()
    stripper.Update()
    poly = stripper.GetOutput()

    n_pts = poly.GetNumberOfPoints()
    if n_pts < 3:
        return []
    pts_np = vtk_to_numpy(poly.GetPoints().GetData())

    loops: list[np.ndarray] = []
    for c in range(poly.GetNumberOfCells()):
        id_list = poly.GetCell(c).GetPointIds()
        m = id_list.GetNumberOfIds()
        if m < 3:
            continue
        ids = [id_list.GetId(k) for k in range(m)]
        if len(ids) >= 4 and ids[0] == ids[-1]:
            ids = ids[:-1]
        if len(ids) >= 3:
            loops.append(pts_np[ids, :2])
    if not loops:
        return []

    loops.sort(key=len, reverse=True)
    xy = np.vstack(loops).astype(np.float64)
    world = np.broadcast_to(origin, (xy.shape[0], 3)).copy()
    world[:, proj_axis_ijk] += float(best_idx) * float(spacing[proj_axis_ijk])
    world[:, cols_ijk] += xy[:, 0]
    world[:, rows_ijk] += xy[:, 1]
    return [tuple(row) for row in world.tolist()]


def apply_margin_and_simplify(points, margin_mm, method, tolerance, use_convex_hull):
    """Radial margin -> convex hull -> polygon simplification."""
    if not points:
        return list(points), []

    warnings = []
    if margin_mm > 0:
        arr = np.asarray(points, dtype=np.float64)
        radii = np.hypot(arr[:, 0], arr[:, 1])
        nz = radii > 0.0
        arr[nz] += (arr[nz] / radii[nz, None]) * float(margin_mm)
        points = [tuple(p) for p in arr.tolist()]

    if use_convex_hull:
        hulled = _convex_hull(points)
        if hulled is None:
            warnings.append("scipy not installed — skipped convex hull")
        else:
            points = hulled

    if method == "RDP" and tolerance > 0:
        out = _simplify_rdp(points, tolerance)
        if out is None:
            warnings.append("rdp not installed — skipped RDP simplification")
        else:
            points = out
    elif method == "Visvalingam-Whyatt" and tolerance > 0:
        out = _simplify_vw(points, tolerance * tolerance)
        if out is None:
            warnings.append(
                "simplification not installed — skipped Visvalingam-Whyatt"
            )
        else:
            points = out

    return points, warnings


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------


class CollimatorPanel(BasePanel):
    """Beam's-eye-view aperture designer and TOPAS .ap exporter."""

    title = "CC"

    def _build(self):
        self.rtstruct_path: str | None = None
        self.bev_contours: OrderedDict[str, dict] = OrderedDict()
        self.bev_points: list[tuple[float, float]] = []
        self._ptv_display: str | None = None
        self.last_roi_name: str | None = None
        self.last_dicom_shift_mm: tuple[float, float] = (0.0, 0.0)
        self._contour_cache: dict = {}
        self._drr_cache: tuple | None = None
        self._temp_ap_path: str | None = None

        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        sidebar_inner = QWidget()
        sb = QVBoxLayout(sidebar_inner)
        sb.setContentsMargins(8, 8, 8, 8)
        sb.setSpacing(6)

        _, tgt = self._collapsible_section("Target (PTV)", sb, expanded=True)
        self.ptv_label = QLabel(
            "No PTV selected — choose one in the CT tab (Structures → PTV)."
        )
        self.ptv_label.setWordWrap(True)
        self.ptv_label.setObjectName("mutedLabel")
        tgt.addWidget(self.ptv_label)

        _, ap = self._collapsible_section("Aperture", sb, expanded=True)
        ap_form = QFormLayout()
        ap_form.setContentsMargins(0, 0, 0, 0)
        ap_form.setSpacing(4)

        self.simplify_combo = QComboBox()
        self.simplify_combo.addItems(SIMPLIFY_METHODS)
        self.simplify_combo.currentTextChanged.connect(self._on_simplify_changed)
        ap_form.addRow("Simplify:", self.simplify_combo)

        tol_row = QHBoxLayout()
        tol_row.setContentsMargins(0, 0, 0, 0)
        tol_row.setSpacing(4)
        self.tol_spin = NoScrollDoubleSpinBox()
        self.tol_spin.setRange(0.0, 50.0)
        self.tol_spin.setSingleStep(0.05)
        self.tol_spin.setDecimals(2)
        self.tol_spin.setValue(1.0)
        self.tol_spin.setToolTip(
            "Polygon simplification tolerance (use 0.1–0.2 mm for sub-cm small-animal targets)."
        )
        self.tol_unit = QLabel("mm")
        self.tol_unit.setObjectName("mutedLabel")
        tol_row.addWidget(self.tol_spin)
        tol_row.addWidget(self.tol_unit)
        tol_row.addStretch()
        ap_form.addRow("Tolerance:", tol_row)

        self.margin_spin = NoScrollDoubleSpinBox()
        self.margin_spin.setRange(0.0, 50.0)
        self.margin_spin.setSingleStep(0.1)
        self.margin_spin.setDecimals(2)
        self.margin_spin.setValue(0.0)
        self.margin_spin.setSuffix(" mm")
        ap_form.addRow("Margin:", self.margin_spin)
        ap.addLayout(ap_form)

        self.hull_cb = QCheckBox("Apply convex hull")
        self.hull_cb.setChecked(True)
        ap.addWidget(self.hull_cb)

        _, cx = self._collapsible_section("DICOM Shift", sb)
        self.push_cax_cb = QCheckBox("Push DICOM shift to MC (Patient/TransX,Y)")
        self.push_cax_cb.setChecked(True)
        self.push_cax_cb.setToolTip(
            "When sending to Monte Carlo, enable Patient/TransX and "
            "Patient/TransY override so the DICOM volume aligns the ROI "
            "centroid with the aperture CAX."
        )
        cx.addWidget(self.push_cax_cb)

        self.btn_extract = QPushButton("Extract / Update BEV")
        self.btn_extract.setObjectName("primaryButton")
        self.btn_extract.clicked.connect(lambda: self._on_extract_bev(silent=False))
        sb.addWidget(self.btn_extract)

        _, ex = self._collapsible_section("Export", sb, expanded=True)
        self.btn_export = QPushButton("Save .ap…")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export_ap)
        ex.addWidget(self.btn_export)

        self.btn_to_mc = QPushButton("Send to Monte Carlo →")
        self.btn_to_mc.setEnabled(False)
        self.btn_to_mc.clicked.connect(self._on_send_to_mc)
        ex.addWidget(self.btn_to_mc)

        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setObjectName("mutedLabel")
        sb.addWidget(self.summary_label)
        sb.addStretch()

        self.margin_spin.valueChanged.connect(self._on_aperture_param_changed)
        self.tol_spin.valueChanged.connect(self._on_aperture_param_changed)
        self.hull_cb.toggled.connect(self._on_aperture_param_changed)
        self.simplify_combo.currentTextChanged.connect(self._on_aperture_param_changed)

        self.preview = BEVPreview()

        scroll = QScrollArea()
        scroll.setWidget(sidebar_inner)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        main_layout.addWidget(self._make_sidebar_splitter(self.preview, scroll))
        self._on_use_ct_structures(silent=True)

    def on_theme_changed(self):
        """Repaint BEV preview when light/dark theme switches."""
        self.preview.update()

    # ------------------------------------------------------------------
    # ROI source loaders
    # ------------------------------------------------------------------

    def sync_from_ct(self):
        """Sync structures and selected PTV from the CT tab automatically."""
        self._on_use_ct_structures(silent=True)

    def _on_use_ct_structures(self, silent: bool = False):
        structures = getattr(self.app.ct_panel, "structures", None) or {}
        if not structures:
            self.bev_contours = OrderedDict()
            self._contour_cache.clear()
            self._sync_ptv_selection(silent=silent)
            if not silent:
                QMessageBox.information(
                    self,
                    "No structures in CT tab",
                    "Load an RTStruct or NIfTI segmentation in the CT tab first.",
                )
            return

        contours: OrderedDict[str, dict] = OrderedDict()
        for name, s in structures.items():
            mask = s.get("vtk_mask")
            if mask is None:
                continue
            contours[name] = {
                "roi_name": name,
                "vtk_mask": mask,
                "n_planes": None,
                "source": "ct-structures",
            }

        stale = set(self._contour_cache) - set(contours)
        for k in stale:
            self._contour_cache.pop(k, None)

        if not contours:
            if not silent:
                QMessageBox.information(
                    self,
                    "No usable structures",
                    "The CT tab's structures contained no mask volumes.",
                )
            return

        rt_path = getattr(self.app.ct_panel, "rtstruct_path", None)
        descriptor = f"From CT panel — {len(contours)} ROI(s)" + (
            f" ({Path(rt_path).name})" if rt_path else ""
        )
        self._populate_rois(contours, descriptor, silent=silent)

    def _on_browse_rtstruct(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open RT Structure Set",
            "",
            "RTSTRUCT (*.dcm *.DCM);;All files (*)",
        )
        if path:
            self._load_rtstruct(path)

    def _load_rtstruct(self, path):
        try:
            ds = pydicom.dcmread(path, force=True)
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Could not read RTStruct:\n{exc}")
            return

        if getattr(ds, "Modality", None) != "RTSTRUCT":
            QMessageBox.warning(
                self, "Not an RTSTRUCT", "Selected file is not an RT Structure Set."
            )
            return

        if not hasattr(ds, "StructureSetROISequence") or not hasattr(ds, "ROIContourSequence"):
            QMessageBox.warning(
                self,
                "Empty RTSTRUCT",
                "RT Structure Set has no ROI definitions or contour data.",
            )
            return

        roi_map = {
            int(roi.ROINumber): roi.ROIName.strip()
            for roi in ds.StructureSetROISequence
        }
        contours: OrderedDict[str, dict] = OrderedDict()
        for rc in ds.ROIContourSequence:
            num = int(rc.ReferencedROINumber)
            if num not in roi_map:
                continue
            name = roi_map[num]
            planes: list[list[tuple[float, float, float]]] = []
            for seq in getattr(rc, "ContourSequence", []):
                raw = seq.ContourData
                if len(raw) >= 9 and len(raw) % 3 == 0:
                    arr = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
                    planes.append([tuple(pt) for pt in arr.tolist()])
            if planes:
                contours[f"{name} (ROI {num})"] = {
                    "roi_name": name,
                    "planes": planes,
                    "n_planes": len(planes),
                    "source": "rtstruct",
                }

        if not contours:
            QMessageBox.information(self, "Empty RTSTRUCT", "No contour data found.")
            return

        self.rtstruct_path = path
        self._populate_rois(contours, path, silent=False)

    def _populate_rois(self, contours: OrderedDict, _descriptor: str, silent: bool = False):
        self.bev_contours = contours
        self._sync_ptv_selection(silent=silent)

    def _sync_ptv_selection(self, silent: bool = True):
        ptv = getattr(self.app.ct_panel, "ptv_name", None)
        display = None
        if ptv:
            if ptv in self.bev_contours:
                display = ptv
            else:
                for key, payload in self.bev_contours.items():
                    if payload.get("roi_name") == ptv:
                        display = key
                        break
        self._ptv_display = display

        if display is not None:
            self.ptv_label.setText(f"PTV: {self.bev_contours[display]['roi_name']}")
            self._on_extract_bev(silent=silent)
        else:
            self.bev_points = []
            self.btn_export.setEnabled(False)
            self.btn_to_mc.setEnabled(False)
            self.preview.clear()
            self.summary_label.setText("")
            if not self.bev_contours:
                self.ptv_label.setText(
                    "No contours loaded — load an RTStruct or NIfTI seg in the CT tab."
                )
            else:
                self.ptv_label.setText(
                    "No PTV selected — choose one in the CT tab (Structures → PTV)."
                )
            if hasattr(self.app, "update_workflow_status"):
                self.app.update_workflow_status()

    # ------------------------------------------------------------------
    # Extract / export
    # ------------------------------------------------------------------

    def _on_simplify_changed(self, method: str):
        self.tol_unit.setText("mm² (area)" if method == "Visvalingam-Whyatt" else "mm")

    def _on_aperture_param_changed(self, *_args):
        if self._ptv_display:
            self._on_extract_bev(silent=True)

    def _cached_mask_contour(self, name: str, mask_vtk, proj_axis_ijk: int):
        scalars = mask_vtk.GetPointData().GetScalars()
        s_mtime = int(scalars.GetMTime()) if scalars is not None else 0
        key = (id(mask_vtk), int(mask_vtk.GetMTime()), s_mtime, int(proj_axis_ijk))
        cached = self._contour_cache.get(name)
        if cached is not None and cached[0] == key:
            return cached[1]
        pts_3d = cross_section_polygon_from_mask(mask_vtk, proj_axis_ijk)
        self._contour_cache[name] = (key, pts_3d)
        return pts_3d

    def _on_extract_bev(self, silent: bool = False):
        if not self.bev_contours:
            if not silent:
                QMessageBox.warning(
                    self,
                    "No contours",
                    "Load an RTStruct or NIfTI segmentation in the CT tab first.",
                )
            return

        display = self._ptv_display
        if not display or display not in self.bev_contours:
            if not silent:
                QMessageBox.information(
                    self,
                    "No PTV",
                    "Select a PTV in the CT tab (Structures → PTV) first.",
                )
            return

        try:
            r_img, u_img, image_origin, proj_axis_ijk = self._bev_projection_axes()
        except RuntimeError as exc:
            if not silent:
                QMessageBox.warning(self, "No CT loaded", str(exc))
            else:
                self.summary_label.setText(str(exc))
            return

        payload = self.bev_contours[display]
        roi_name = payload["roi_name"]
        origin = np.asarray(image_origin, dtype=np.float64)

        if "vtk_mask" in payload:
            pts_3d = self._cached_mask_contour(
                display, payload["vtk_mask"], proj_axis_ijk
            )
            origin_text = f"A/P cross-section: {len(pts_3d)} source pts"
        else:
            planes = payload.get("planes")
            pts_3d = max(planes, key=len) if planes else payload.get("points_3d", [])
            origin_text = f"Source plane: {len(pts_3d)} pts"

        if not pts_3d:
            if not silent:
                QMessageBox.warning(self, "No data", "ROI has no usable contour data.")
            else:
                self.summary_label.setText("Selected PTV contains no contour points.")
            return

        offsets = np.asarray(pts_3d, dtype=np.float64) - origin
        proj = offsets @ np.column_stack((r_img, u_img))
        roi_cx, roi_cy = float(proj[:, 0].mean()), float(proj[:, 1].mean())
        rel_arr = proj - np.array([roi_cx, roi_cy])
        relative = [tuple(pt) for pt in rel_arr.tolist()]

        dicom_cx, dicom_cy = self._dicom_center_bev(r_img, u_img)
        delta_x = roi_cx - dicom_cx
        delta_z = roi_cy - dicom_cy
        self.last_dicom_shift_mm = (delta_x, -delta_z)

        margin = self.margin_spin.value()
        method = self.simplify_combo.currentText()
        tol = self.tol_spin.value()
        use_hull = self.hull_cb.isChecked()

        processed, warnings = apply_margin_and_simplify(
            relative, margin, method, tol, use_hull
        )
        if len(processed) < 3:
            if not silent:
                QMessageBox.warning(
                    self,
                    "Polygon too small",
                    "Fewer than 3 vertices remain after simplification. "
                    "Reduce tolerance and try again.",
                )
            else:
                self.summary_label.setText(
                    "Fewer than 3 vertices remain — reduce simplification tolerance."
                )
            return

        processed = _ensure_closed(processed)
        self.bev_points = processed
        self.last_roi_name = roi_name

        drr_img, drr_extent = self._compute_drr(
            r_img, u_img, proj_axis_ijk, roi_cx, roi_cy
        )
        dx, dy = self.last_dicom_shift_mm
        meta = (
            f"PTV: {roi_name}  ({payload['source']})\n"
            f"margin {margin:.1f} mm  ·  {method} (tol {tol:.2f})  ·  "
            f"hull {'on' if use_hull else 'off'}\n"
            f"DICOM shift ({dx:.1f}, {dy:.1f}) mm"
        )
        self.preview.set_bev(
            processed,
            original_points=_ensure_closed(relative),
            meta=meta,
            drr_image=drr_img,
            drr_extent=drr_extent,
        )

        warn_txt = ("\n" + "\n".join(f"Note: {w}" for w in warnings)) if warnings else ""
        self.summary_label.setText(
            f"Aperture: {len(processed)} vertices · {origin_text}{warn_txt}"
        )
        self.btn_export.setEnabled(True)
        self.btn_to_mc.setEnabled(True)
        self.app.statusBar().showMessage(
            f"BEV extracted for {roi_name} ({len(processed)} pts)"
        )
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()

    def _on_export_ap(self):
        if not self._require_polygon():
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export TOPAS aperture",
            self._suggest_filename(),
            "TOPAS aperture (*.ap);;All files (*)",
        )
        if not path:
            return
        try:
            self._write_ap_file(path, self.bev_points)
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", f"Could not write file:\n{exc}")
            return
        self.app.statusBar().showMessage(f"Exported aperture: {path}")
        QMessageBox.information(
            self, "Exported", f"Wrote {len(self.bev_points)} points to:\n{path}"
        )

    def _on_send_to_mc(self):
        if not self._require_polygon():
            return
        prev_tmp = self._temp_ap_path
        try:
            tmp = tempfile.NamedTemporaryFile(
                prefix=f"{self._slug(self.last_roi_name)}_",
                suffix=".ap",
                delete=False,
                mode="w",
                encoding="utf-8",
            )
            self._write_ap_file(tmp.name, self.bev_points, opened=tmp)
            tmp.close()
            self._temp_ap_path = tmp.name
        except OSError as exc:
            QMessageBox.critical(self, "Failed", f"Could not write temp .ap:\n{exc}")
            return

        if prev_tmp and prev_tmp != self._temp_ap_path and os.path.exists(prev_tmp):
            try:
                os.unlink(prev_tmp)
            except OSError:
                pass

        mc = self.app.mc_panel
        if self.push_cax_cb.isChecked():
            dx_mm, dy_mm = self.last_dicom_shift_mm
            if hasattr(mc, "_apply_pos_cb"):
                mc._apply_pos_cb.setChecked(True)
            mc._trans_x_spin.setValue(dx_mm / 10.0)
            mc._trans_y_spin.setValue(dy_mm / 10.0)

        try:
            mc.set_aperture_file(self._temp_ap_path, silent=True)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Monte Carlo error",
                f"Failed to push aperture into MC tab:\n{exc}",
            )
            return

        self.app.navigate_to("mc")
        msg = f"Sent {len(self.bev_points)}-point aperture to Monte Carlo"
        if self.push_cax_cb.isChecked():
            dx_mm, dy_mm = self.last_dicom_shift_mm
            msg += (
                f" (Patient/TransX={dx_mm / 10.0:.3f} cm, "
                f"Patient/TransY={dy_mm / 10.0:.3f} cm)"
            )
        self.app.statusBar().showMessage(msg)

    # ------------------------------------------------------------------
    # Orientation / cached DRR helpers
    # ------------------------------------------------------------------

    def _bev_projection_axes(self):
        """Return ``(r_img, u_img, image_origin, proj_axis_ijk)`` in image space."""
        ct = self.app.ct_panel
        if getattr(ct, "image", None) is None:
            raise RuntimeError(
                "Load a CT in the CT tab first — BEV needs the volume orientation."
            )
        F = np.asarray(ct.F, dtype=np.float64)
        G = np.asarray(ct.G, dtype=np.float64)
        N = np.asarray(ct.N, dtype=np.float64)
        M = np.column_stack((F, G, N))
        try:
            M_inv = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            M_inv = M.T
        r_img = M_inv @ np.array([1.0, 0.0, 0.0])
        u_img = M_inv @ np.array([0.0, 0.0, 1.0])
        proj_axis_ijk = int(np.argmax(np.abs([F[1], G[1], N[1]])))
        return r_img, u_img, ct.image.GetOrigin(), proj_axis_ijk

    def _dicom_center_bev(self, r_img, u_img):
        ct = self.app.ct_panel
        dims = np.asarray(ct.image.GetDimensions(), dtype=np.float64)
        spacing = np.asarray(ct.image.GetSpacing(), dtype=np.float64)
        center_offset = (dims - 1.0) * 0.5 * spacing
        return float(center_offset @ r_img), float(center_offset @ u_img)

    def _compute_drr(self, r_img, u_img, proj_axis_ijk, cax_x, cax_y):
        """Cached anterior MIP DRR in ROI-centroid-relative BEV mm coordinates."""
        ct = self.app.ct_panel
        image = getattr(ct, "image", None)
        if image is None:
            return None, None

        scalars = image.GetPointData().GetScalars()
        s_mtime = int(scalars.GetMTime()) if scalars is not None else 0
        orient_key = (
            id(image),
            int(image.GetMTime()),
            s_mtime,
            tuple(round(float(v), 6) for v in ct.F),
            tuple(round(float(v), 6) for v in ct.G),
            tuple(round(float(v), 6) for v in ct.N),
        )

        if self._drr_cache is not None and self._drr_cache[0] == orient_key:
            qimg, base_extent = self._drr_cache[1], self._drr_cache[2]
        else:
            vol = _vtk_volume_to_numpy(image)
            if vol is None:
                return None, None

            dims = image.GetDimensions()
            spacing = image.GetSpacing()
            np_axis, rows_ijk, cols_ijk = _bev_axis_decomposition(proj_axis_ijk)

            mip = vol.max(axis=np_axis).astype(np.float32, copy=False)
            lo, hi = np.percentile(mip, [2.0, 98.0])
            if hi <= lo:
                hi = lo + 1.0
            gray = (np.clip((mip - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)

            M = np.column_stack((
                np.asarray(ct.F, dtype=np.float64),
                np.asarray(ct.G, dtype=np.float64),
                np.asarray(ct.N, dtype=np.float64),
            ))
            x_axis_ijk = int(np.argmax(np.abs(M[0, :])))
            y_axis_ijk = int(np.argmax(np.abs(M[2, :])))
            x_sign = np.sign(M[0, x_axis_ijk]) or 1.0
            y_sign = np.sign(M[2, y_axis_ijk]) or 1.0

            gray2d = gray.T if rows_ijk == x_axis_ijk else gray
            if x_sign < 0:
                gray2d = gray2d[:, ::-1]
            if y_sign < 0:
                gray2d = gray2d[::-1, :]
            gray2d = np.ascontiguousarray(gray2d[::-1, :])

            h, w = gray2d.shape
            qimg = QImage(gray2d.data, w, h, w, QImage.Format_Grayscale8).copy()

            sp = np.asarray(spacing, dtype=np.float64)
            ex = np.zeros(3)
            ex[x_axis_ijk] = (dims[x_axis_ijk] - 1) * sp[x_axis_ijk]
            ey = np.zeros(3)
            ey[y_axis_ijk] = (dims[y_axis_ijk] - 1) * sp[y_axis_ijk]
            xs = (0.0, float(ex @ r_img), float(ey @ r_img))
            ys = (0.0, float(ex @ u_img), float(ey @ u_img))
            base_extent = (min(xs), max(xs), min(ys), max(ys))
            self._drr_cache = (orient_key, qimg, base_extent)

        bx0, bx1, by0, by1 = base_extent
        extent = (bx0 - cax_x, bx1 - cax_x, by0 - cax_y, by1 - cax_y)
        return qimg, extent

    # ------------------------------------------------------------------
    # File helpers
    # ------------------------------------------------------------------

    def _require_polygon(self):
        if not self.bev_points or len(self.bev_points) < 3:
            QMessageBox.warning(
                self, "No polygon", "Extract a BEV polygon first."
            )
            return False
        return True

    def _suggest_filename(self):
        roi = self._slug(self.last_roi_name) or "aperture"
        return f"{roi}.ap"

    @staticmethod
    def _slug(name):
        if not name:
            return ""
        return "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()

    @staticmethod
    def _write_ap_file(path, points, opened=None):
        """Write a TOPAS XYCoordinates aperture file (negating X for TOPAS world)."""
        handle = opened if opened is not None else open(path, "w", encoding="utf-8")
        try:
            handle.write(f"{len(points)}\n")
            for x, y in points:
                handle.write(f"{-x:.3f},{y:.3f}\n")
        finally:
            if opened is None:
                handle.close()
