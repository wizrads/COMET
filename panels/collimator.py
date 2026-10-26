"""Collimator panel — BEV (Beam's-Eye View) → aperture polygon → TOPAS .ap.

User flow:

1. (Optional) load a CT in the CT tab and an RTStruct — the path is auto-picked
   up here. Or browse an RTStruct directly.
2. Pick an ROI from the dropdown.
3. Tweak margin / simplify method / convex-hull / tolerance.
4. Click *Extract BEV* — the ROI's contour points are projected to the
   (x, z) BEV plane, centered on the ROI centroid, and run through margin /
   convex-hull / simplification. The polygon is rendered in the preview.
5. Click *Export .ap* to save a TOPAS aperture file
   (``count\\nx.xxx,y.yyy\\n...``), or *Send to Monte Carlo* to push it
   straight into the MC tab — which then injects it into the TOPAS .params.

The CAD / STL / 3D-printed-holder generation from the original wxPython
panel is intentionally out of scope; this is the lean BEV→.ap port.
"""

from __future__ import annotations

import math
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pydicom
import vtk
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from panels.base import BasePanel, NoScrollDoubleSpinBox


SIMPLIFY_METHODS = ("None", "RDP", "Visvalingam-Whyatt")


# ---------------------------------------------------------------------------
# BEV preview widget
# ---------------------------------------------------------------------------


class BEVPreview(QWidget):
    """QPainter-based preview of the extracted aperture polygon (in mm)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAutoFillBackground(True)
        self._points: list[tuple[float, float]] = []
        # Original (un-simplified, no margin) ROI contour, in the same
        # ROI-centroid-relative coords as _points. Rendered faded behind
        # the processed polygon so the user can see what got smoothed.
        self._original_points: list[tuple[float, float]] = []
        self._meta = ""
        self._drr_image: QImage | None = None
        # DRR extent in BEV mm: (x_min, x_max, y_min, y_max)
        self._drr_extent: tuple[float, float, float, float] | None = None

    def set_polygon(self, points, meta=""):
        self._points = list(points)
        self._meta = meta
        self.update()

    def set_original_polygon(self, points):
        self._original_points = list(points)
        self.update()

    def set_drr(self, qimage: QImage | None, extent: tuple | None):
        """Backdrop image to draw beneath the polygon, in BEV mm coords."""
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

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)

        rect = self.rect().adjusted(8, 8, -8, -8)
        p.fillRect(self.rect(), QColor(20, 22, 28))
        p.setPen(QPen(QColor(60, 64, 72), 1))
        p.drawRect(rect)

        if not self._points and self._drr_image is None:
            p.setPen(QColor(140, 140, 150))
            p.setFont(QFont("", 11))
            p.drawText(rect, Qt.AlignCenter,
                       "No BEV polygon yet.\n\nLoad an RTStruct, pick an ROI,\n"
                       "and click Extract BEV.")
            return

        # Frame = union of polygon bbox, original-contour bbox, and DRR extent (in BEV mm).
        all_pts = list(self._points) + list(self._original_points)
        if all_pts:
            xs = [pt[0] for pt in all_pts]
            ys = [pt[1] for pt in all_pts]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
        else:
            x_min, x_max, y_min, y_max = self._drr_extent
        if self._drr_extent is not None:
            dx0, dx1, dy0, dy1 = self._drr_extent
            x_min, x_max = min(x_min, dx0), max(x_max, dx1)
            y_min, y_max = min(y_min, dy0), max(y_max, dy1)
        x_span = max(x_max - x_min, 1.0)
        y_span = max(y_max - y_min, 1.0)

        margin = 0.15
        scale = min(rect.width()  / (x_span * (1 + 2 * margin)),
                    rect.height() / (y_span * (1 + 2 * margin)))
        cx_widget = rect.center().x()
        cy_widget = rect.center().y()
        cx_data = (x_min + x_max) / 2.0
        cy_data = (y_min + y_max) / 2.0

        def to_pixel(x, y):
            # invert y so +y points up in the preview
            return QPointF(
                cx_widget + (x - cx_data) * scale,
                cy_widget - (y - cy_data) * scale,
            )

        # DRR backdrop (drawn before grid/polygon)
        if self._drr_image is not None and self._drr_extent is not None:
            dx0, dx1, dy0, dy1 = self._drr_extent
            top_left = to_pixel(dx0, dy1)  # +y in mm = top of widget
            bottom_right = to_pixel(dx1, dy0)
            target = QRectF(top_left, bottom_right).normalized()
            p.drawImage(target, self._drr_image)

        if not self._points:
            # DRR-only display: skip polygon-specific rendering.
            p.setPen(QColor(220, 220, 230))
            p.setFont(QFont("", 10))
            if self._meta:
                p.drawText(rect.adjusted(8, 8, -8, 0),
                           Qt.AlignTop | Qt.AlignLeft, self._meta)
            return

        # grid every 10 mm
        p.setPen(QPen(QColor(40, 44, 52), 1, Qt.DotLine))
        grid_x_lo = math.floor(x_min / 10.0) * 10.0
        grid_x_hi = math.ceil(x_max / 10.0) * 10.0
        grid_y_lo = math.floor(y_min / 10.0) * 10.0
        grid_y_hi = math.ceil(y_max / 10.0) * 10.0
        gx = grid_x_lo
        while gx <= grid_x_hi:
            p1 = to_pixel(gx, y_min - y_span * margin)
            p2 = to_pixel(gx, y_max + y_span * margin)
            p.drawLine(p1, p2)
            gx += 10.0
        gy = grid_y_lo
        while gy <= grid_y_hi:
            p1 = to_pixel(x_min - x_span * margin, gy)
            p2 = to_pixel(x_max + x_span * margin, gy)
            p.drawLine(p1, p2)
            gy += 10.0

        # axes through origin
        p.setPen(QPen(QColor(90, 95, 105), 1))
        p.drawLine(to_pixel(x_min - x_span * margin, 0.0),
                   to_pixel(x_max + x_span * margin, 0.0))
        p.drawLine(to_pixel(0.0, y_min - y_span * margin),
                   to_pixel(0.0, y_max + y_span * margin))

        # original (un-simplified) contour — drawn faded behind the processed polygon
        if self._original_points:
            orig_poly = QPolygonF([to_pixel(x, y) for x, y in self._original_points])
            p.setPen(QPen(QColor(255, 180, 90, 200), 1, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(orig_poly)

        # polygon
        poly = QPolygonF([to_pixel(x, y) for x, y in self._points])
        p.setPen(QPen(QColor(255, 215, 0), 2))
        p.setBrush(QBrush(QColor(255, 215, 0, 60)))
        p.drawPolygon(poly)

        # vertices
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(255, 240, 100)))
        for x, y in self._points:
            pt = to_pixel(x, y)
            p.drawEllipse(pt, 2.5, 2.5)

        # caption
        p.setPen(QColor(220, 220, 230))
        p.setFont(QFont("", 10))
        bbox = (
            f"{len(self._points)} pts   "
            f"x: [{x_min:.1f}, {x_max:.1f}] mm   "
            f"y: [{y_min:.1f}, {y_max:.1f}] mm"
        )
        p.drawText(rect.adjusted(8, 0, -8, -8), Qt.AlignBottom | Qt.AlignLeft, bbox)
        if self._meta:
            p.drawText(rect.adjusted(8, 8, -8, 0), Qt.AlignTop | Qt.AlignLeft, self._meta)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _ensure_closed(points):
    if not points:
        return points
    first, last = points[0], points[-1]
    if abs(first[0] - last[0]) > 1e-6 or abs(first[1] - last[1]) > 1e-6:
        points = list(points) + [first]
    return points


def _convex_hull(points):
    """Return convex-hull vertices of a 2D polygon, or None if scipy missing."""
    if len(points) < 3:
        return points
    try:
        import numpy as np
        from scipy.spatial import ConvexHull
        arr = np.asarray(points)
        hull = ConvexHull(arr)
        return [tuple(arr[i].tolist()) for i in hull.vertices]
    except ImportError:
        return None


def _simplify_rdp(points, tolerance):
    try:
        import numpy as np
        import rdp
        arr = np.asarray(points)
        out = rdp.rdp(arr, epsilon=tolerance)
        return [tuple(p) for p in out.tolist()]
    except ImportError:
        return None


def _simplify_vw(points, area_threshold):
    try:
        from simplification.cutil import simplify_coords_vw
        out = simplify_coords_vw(list(points), area_threshold)
        return [tuple(p) for p in out]
    except ImportError:
        return None


def _bev_axis_decomposition(proj_axis_ijk):
    """Given the IJK projection axis, return (np_axis, rows_ijk, cols_ijk).

    Numpy stores the volume as (Z, Y, X), so IJK axis i maps to numpy axis 2-i.
    The two surviving IJK axes sorted descending give (rows_ijk, cols_ijk),
    matching np.take's axis-preserving ordering.
    """
    np_axis = 2 - proj_axis_ijk
    rows_ijk, cols_ijk = sorted(
        (a for a in (0, 1, 2) if a != proj_axis_ijk), reverse=True
    )
    return np_axis, rows_ijk, cols_ijk


def _vtk_volume_to_numpy(vtk_image):
    """Return the (Z, Y, X) numpy view of ``vtk_image`` or None on failure."""
    scalars = vtk_image.GetPointData().GetScalars()
    if scalars is None:
        return None
    dims = vtk_image.GetDimensions()
    try:
        return vtk_to_numpy(scalars).reshape(dims[2], dims[1], dims[0])
    except ValueError:
        return None


def cross_section_polygon_from_mask(vtk_mask, proj_axis_ijk):
    """Pick the slice of ``vtk_mask`` perpendicular to ``proj_axis_ijk`` with
    the largest occupied area, run a 2D contour on it, and return the largest
    closed loop as ordered 3D points in image-world (image-axis) coordinates.

    Returns [] if the mask is empty.
    """
    vol = _vtk_volume_to_numpy(vtk_mask)
    if vol is None:
        return []
    spacing = vtk_mask.GetSpacing()
    origin = np.asarray(vtk_mask.GetOrigin(), dtype=float)

    np_axis, rows_ijk, cols_ijk = _bev_axis_decomposition(proj_axis_ijk)
    other_np = tuple(a for a in (0, 1, 2) if a != np_axis)
    areas = (vol > 0).sum(axis=other_np)
    if areas.max() == 0:
        return []
    best_idx = int(np.argmax(areas))

    slice_2d = np.take(vol, best_idx, axis=np_axis).astype(np.float32)
    nrows, ncols = slice_2d.shape
    if nrows < 2 or ncols < 2:
        return []

    # 2D vtkImageData with mm spacing so the contour returns mm coords.
    img2d = vtk.vtkImageData()
    img2d.SetDimensions(ncols, nrows, 1)
    img2d.SetSpacing(spacing[cols_ijk], spacing[rows_ijk], 1.0)
    img2d.SetOrigin(0.0, 0.0, 0.0)
    img2d.GetPointData().SetScalars(
        numpy_to_vtk(slice_2d.ravel(order="C"), deep=True, array_type=vtk.VTK_FLOAT)
    )

    cf = vtk.vtkContourFilter()
    cf.SetInputData(img2d)
    cf.SetValue(0, 0.5)
    cf.Update()
    poly = cf.GetOutput()

    n_pts = poly.GetNumberOfPoints()
    if n_pts < 3:
        return []
    pts = [poly.GetPoint(i) for i in range(n_pts)]

    adj: dict[int, list[int]] = {i: [] for i in range(n_pts)}
    for c in range(poly.GetNumberOfCells()):
        ids = poly.GetCell(c).GetPointIds()
        if ids.GetNumberOfIds() >= 2:
            a, b = ids.GetId(0), ids.GetId(1)
            adj[a].append(b)
            adj[b].append(a)

    # Walk adjacency to find all closed loops; keep all of them so disjoint
    # structures (e.g. bilateral organs) are fully represented.
    visited: set[int] = set()
    loops: list[list[int]] = []
    for start in range(n_pts):
        if start in visited or not adj[start]:
            continue
        loop = [start]
        visited.add(start)
        prev, curr = None, start
        while True:
            nxt = next((n for n in adj[curr] if n != prev), None)
            if nxt is None or nxt == start or nxt in visited:
                break
            visited.add(nxt)
            loop.append(nxt)
            prev, curr = curr, nxt
        if len(loop) >= 3:
            loops.append(loop)
    if not loops:
        return []

    # Reconstruct 3D image-world coords for ALL loop points (disjoint regions
    # are all included; downstream convex-hull / margin handles the union).
    base = best_idx * spacing[proj_axis_ijk]
    out = []
    for loop in loops:
        for i in loop:
            x_mm, y_mm, _ = pts[i]
            offset = np.zeros(3)
            offset[proj_axis_ijk] = base
            offset[cols_ijk] = x_mm
            offset[rows_ijk] = y_mm
            out.append(tuple((origin + offset).tolist()))
    return out


def apply_margin_and_simplify(points, margin_mm, method, tolerance, use_convex_hull):
    """Radial margin → convex hull → simplification (matches legacy order)."""
    if not points:
        return points, []

    warnings = []

    if margin_mm > 0:
        expanded = []
        for x, y in points:
            r = math.hypot(x, y)
            if r > 0:
                expanded.append((x + (x / r) * margin_mm,
                                 y + (y / r) * margin_mm))
            else:
                expanded.append((x, y))
        points = expanded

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
    title = "CC"

    def _build(self):
        # ---- State ----
        self.rtstruct_path: str | None = None
        self.bev_contours: OrderedDict[str, dict] = OrderedDict()
        self.bev_points: list[tuple[float, float]] = []
        self._ptv_display: str | None = None   # key into bev_contours for the PTV
        self.last_roi_name: str | None = None
        self.last_dicom_shift_mm: tuple[float, float] = (0.0, 0.0)

        # ---- Layout ----
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ---- Sidebar ----
        sidebar_inner = QWidget()
        sb = QVBoxLayout(sidebar_inner)
        sb.setContentsMargins(10, 10, 10, 10)
        sb.setSpacing(8)

        # ── Target — read-only; the PTV is chosen in the CT tab ─────────────
        _, tgt = self._collapsible_section("Target (PTV)", sb, expanded=True)
        self.ptv_label = QLabel("No PTV selected — choose one in the CT tab\n"
                                "(Contours → PTV).")
        self.ptv_label.setWordWrap(True)
        tgt.addWidget(self.ptv_label)

        _, ap = self._collapsible_section("Aperture", sb, expanded=True)
        simp_row = QHBoxLayout()
        simp_row.addWidget(QLabel("Simplify:"))
        self.simplify_combo = QComboBox()
        self.simplify_combo.addItems(SIMPLIFY_METHODS)
        self.simplify_combo.currentTextChanged.connect(self._on_simplify_changed)
        simp_row.addWidget(self.simplify_combo, 1)
        ap.addLayout(simp_row)

        tol_row = QHBoxLayout()
        tol_row.addWidget(QLabel("Tolerance:"))
        self.tol_spin = NoScrollDoubleSpinBox()
        self.tol_spin.setRange(0.0, 50.0)
        self.tol_spin.setSingleStep(0.1)
        self.tol_spin.setDecimals(2)
        self.tol_spin.setValue(1.0)
        self.tol_unit = QLabel("mm")
        tol_row.addWidget(self.tol_spin)
        tol_row.addWidget(self.tol_unit)
        tol_row.addStretch()
        ap.addLayout(tol_row)

        self.hull_cb = QCheckBox("Apply convex hull")
        self.hull_cb.setChecked(True)
        ap.addWidget(self.hull_cb)

        margin_row = QHBoxLayout()
        margin_row.addWidget(QLabel("Margin:"))
        self.margin_spin = NoScrollDoubleSpinBox()
        self.margin_spin.setRange(0.0, 50.0)
        self.margin_spin.setSingleStep(0.5)
        self.margin_spin.setDecimals(1)
        self.margin_spin.setValue(0.0)
        self.margin_spin.setSuffix(" mm")
        margin_row.addWidget(self.margin_spin)
        margin_row.addStretch()
        ap.addLayout(margin_row)

        # Aperture polygon is always centred on the ROI centroid (so the
        # exported (0,0) is the beam-eye CAX). The corresponding offset of
        # the centroid from the DICOM volume centre is pushed to TOPAS as
        # Patient/TransX,TransY so the patient/DICOM shifts to put the ROI
        # on the beam axis. See https://topas.readthedocs.io/en/3.6.1/parameters/geometry/specialized.html#geometry-aperture
        _, cx = self._collapsible_section("DICOM shift", sb)
        self.push_cax_cb = QCheckBox("Push DICOM shift to MC (Patient/TransX,Y)")
        self.push_cax_cb.setChecked(True)
        self.push_cax_cb.setToolTip(
            "When sending to Monte Carlo, overwrite Patient/TransX and "
            "Patient/TransY in the TOPAS .params so the DICOM shifts to "
            "align the ROI centroid with the (centred) aperture's CAX. "
            "Disable if your beam geometry already handles aiming."
        )
        cx.addWidget(self.push_cax_cb)

        self.btn_extract = QPushButton("Extract / Update BEV")
        self.btn_extract.setObjectName("primaryButton")
        self.btn_extract.clicked.connect(self._on_extract_bev)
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

        # Re-extract automatically whenever an aperture parameter changes —
        # the PTV itself is fixed in the CT tab, so this is always safe.
        self.margin_spin.valueChanged.connect(self._on_aperture_param_changed)
        self.tol_spin.valueChanged.connect(self._on_aperture_param_changed)
        self.hull_cb.toggled.connect(self._on_aperture_param_changed)
        self.simplify_combo.currentTextChanged.connect(
            self._on_aperture_param_changed
        )

        # ---- BEV preview ----
        self.preview = BEVPreview()

        scroll = QScrollArea()
        scroll.setWidget(sidebar_inner)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # Draggable split; sidebar width is shared with every other tab.
        main_layout.addWidget(self._make_sidebar_splitter(self.preview, scroll))

        # Auto-pick whatever the CT panel already has loaded (RTStruct or NIfTI seg).
        self._on_use_ct_structures(silent=True)

    # ------------------------------------------------------------------
    # ROI source loaders
    # ------------------------------------------------------------------
    #
    # The panel keeps a unified per-ROI dict:
    #     self.bev_contours[display_name] = {
    #         "roi_name": str,
    #         "points_3d": list[(x, y, z)],   # in patient mm (LPS)
    #         "n_planes": int | None,         # only set when source is RTStruct
    #         "source": "rtstruct" | "ct-structures",
    #     }
    # Both NIfTI and RTStruct end up in this same shape so the BEV pipeline
    # downstream doesn't care about the source.

    def sync_from_ct(self):
        """Public hook called by the CT panel whenever its structures or the
        selected PTV change. Pulls structures in silently and auto-extracts
        the BEV for the PTV so this tab is always ready without extra clicks."""
        self._on_use_ct_structures(silent=True)

    def _on_use_ct_structures(self, silent=False):
        """Pull ROIs from the CT tab — works for RTStruct and NIfTI seg alike."""
        structures = getattr(self.app.ct_panel, "structures", None) or {}
        if not structures:
            # CT tab was cleared — drop stale contours and reset the view.
            self.bev_contours = OrderedDict()
            self._sync_ptv_selection()
            if not silent:
                QMessageBox.information(
                    self, "No structures in CT tab",
                    "Load an RTStruct or a NIfTI segmentation in the CT tab "
                    "first, then click this again.",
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

        if not contours:
            if not silent:
                QMessageBox.information(
                    self, "No usable structures",
                    "The CT tab's structures contained no surface points.",
                )
            return

        rt_path = getattr(self.app.ct_panel, "rtstruct_path", None)
        descriptor = (f"From CT panel — {len(contours)} ROI(s)"
                      + (f"   (RTStruct: {Path(rt_path).name})" if rt_path else ""))
        self._populate_rois(contours, descriptor)

    def _on_browse_rtstruct(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RT Structure Set", "",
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
            QMessageBox.warning(self, "Not an RTSTRUCT",
                                "Selected file is not an RT Structure Set.")
            return

        if not hasattr(ds, "StructureSetROISequence") or not hasattr(ds, "ROIContourSequence"):
            QMessageBox.warning(self, "Empty RTSTRUCT",
                                "RT Structure Set has no ROI definitions or contour data.")
            return

        roi_map = {int(roi.ROINumber): roi.ROIName.strip()
                   for roi in ds.StructureSetROISequence}

        contours: OrderedDict[str, dict] = OrderedDict()
        for rc in ds.ROIContourSequence:
            num = int(rc.ReferencedROINumber)
            if num not in roi_map:
                continue
            name = roi_map[num]
            planes: list[list[tuple[float, float, float]]] = []
            for seq in getattr(rc, "ContourSequence", []):
                raw = seq.ContourData
                if len(raw) % 3 != 0:
                    continue
                triplets = [(float(raw[i]), float(raw[i + 1]), float(raw[i + 2]))
                            for i in range(0, len(raw), 3)]
                if triplets:
                    planes.append(triplets)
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
        self._populate_rois(contours, path)

    def _populate_rois(self, contours: OrderedDict, descriptor: str):
        """Store the contours and re-derive the PTV-driven BEV state.
        ``descriptor`` is informational only (kept for parity with callers)."""
        self.bev_contours = contours
        self._sync_ptv_selection()

    def _sync_ptv_selection(self):
        """Resolve the CT tab's PTV against the loaded contours; auto-extract
        the BEV when the PTV is available, otherwise show a guidance message.
        The ROI is *never* selected in this tab — the CT tab owns that choice."""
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
            self.ptv_label.setText(f"PTV:  {self.bev_contours[display]['roi_name']}")
            self._on_extract_bev()
        else:
            self.bev_points = []
            self.btn_export.setEnabled(False)
            self.btn_to_mc.setEnabled(False)
            self.preview.clear()
            self.summary_label.setText("")
            if not self.bev_contours:
                self.ptv_label.setText(
                    "No contours loaded — load an RTStruct or NIfTI seg in "
                    "the CT tab."
                )
            else:
                self.ptv_label.setText(
                    "No PTV selected — choose one in the CT tab "
                    "(Contours → PTV)."
                )
            if hasattr(self.app, "update_workflow_status"):
                self.app.update_workflow_status()

    # ------------------------------------------------------------------
    # Extract / export
    # ------------------------------------------------------------------

    def _on_simplify_changed(self, method: str):
        self.tol_unit.setText("mm² (area)" if method == "Visvalingam-Whyatt" else "mm")

    def _on_aperture_param_changed(self, *_args):
        """Margin / hull / simplify changed — refresh the BEV automatically."""
        if self._ptv_display:
            self._on_extract_bev()

    def _on_extract_bev(self):
        if not self.bev_contours:
            QMessageBox.warning(
                self, "No contours",
                "Load an RTStruct or NIfTI segmentation in the CT tab first.",
            )
            return
        display = self._ptv_display
        if not display or display not in self.bev_contours:
            QMessageBox.information(
                self, "No PTV",
                "Select a PTV in the CT tab (Contours → PTV) first — the "
                "aperture is designed around that structure.",
            )
            return
        payload = self.bev_contours[display]
        roi_name = payload["roi_name"]

        # Pick BEV plane = (LPS-X, LPS-Z) and beam axis = LPS-Y, all from
        # the CT panel's current F/G/N — anterior view after orientation fix.
        try:
            r_img, u_img, image_origin, proj_axis_ijk = self._bev_projection_axes()
        except RuntimeError as exc:
            QMessageBox.warning(self, "No CT loaded", str(exc))
            return

        origin = np.asarray(image_origin)
        if "vtk_mask" in payload:
            pts_3d = cross_section_polygon_from_mask(
                payload["vtk_mask"], proj_axis_ijk
            )
            n_source_pts = len(pts_3d)
            origin_text = (
                f"A/P cross-section (all regions): {n_source_pts} contour points"
            )
        else:
            # RTStruct browse: pick the source plane with the most points
            # (best proxy for "largest cross-section" without a mask).
            planes = payload.get("planes")
            if planes:
                pts_3d = max(planes, key=len)
            else:
                pts_3d = payload.get("points_3d", [])
            n_source_pts = len(pts_3d)
            origin_text = f"source plane points: {n_source_pts}"

        if not pts_3d:
            QMessageBox.warning(self, "No data", "ROI has no usable contour data.")
            return

        bev_2d = []
        for pt in pts_3d:
            offset = np.asarray(pt, dtype=float) - origin
            bev_2d.append((float(offset @ r_img), float(offset @ u_img)))

        # The exported polygon is always centred on the ROI centroid —
        # (0, 0) in the .ap is the aperture's CAX. The corresponding
        # DICOM shift (centroid offset from the volume centre) is what
        # gets pushed to TOPAS as Patient/TransX,Y so the patient slides
        # to put the ROI on the beam axis.
        roi_cx = sum(x for x, _ in bev_2d) / len(bev_2d)
        roi_cy = sum(y for _, y in bev_2d) / len(bev_2d)
        relative = [(x - roi_cx, y - roi_cy) for x, y in bev_2d]
        dicom_cx, dicom_cy = self._dicom_center_bev(r_img, u_img)
        # ROI centroid offset from the DICOM volume centre, in BEV-mm
        # (= LPS-X, LPS-Z). This becomes Patient/TransX,Y in TOPAS.
        #
        # Patient component has RotX(90) · RotZ(180), which maps:
        #   LPS-X -> TOPAS-world-X (negated)   -> TransX = +Δx
        #   LPS-Z -> TOPAS-world-Y             -> TransY = -Δz
        # so the ROI centroid lands on the (0,0) beam axis.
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
            QMessageBox.warning(
                self, "Polygon too small",
                "After processing, fewer than 3 points remain. "
                "Reduce simplification tolerance and try again.",
            )
            return

        processed = _ensure_closed(processed)
        self.bev_points = processed
        self.last_roi_name = roi_name

        # DRR backdrop: max-intensity projection of CT along anterior,
        # framed in the same ROI-centroid-relative coordinates as the polygon.
        drr_img, drr_extent = self._compute_drr(
            r_img, u_img, proj_axis_ijk, roi_cx, roi_cy
        )

        dx, dy = self.last_dicom_shift_mm
        meta = (
            f"ROI: {roi_name}   source: {payload['source']}\n"
            f"margin {margin:.1f} mm   simplify {method} (tol {tol:.2f})\n"
            f"hull: {'yes' if use_hull else 'no'}   "
            f"DICOM shift: ({dx:.1f}, {dy:.1f}) mm"
        )
        self.preview.set_drr(drr_img, drr_extent)
        # Original (un-simplified) contour is drawn faded behind the
        # processed one so the user can see what got smoothed away.
        self.preview.set_original_polygon(_ensure_closed(relative))
        self.preview.set_polygon(processed, meta)

        bullet = "\n".join(f"• {w}" for w in warnings)
        suffix = f"\n\nWarnings:\n{bullet}" if warnings else ""
        self.summary_label.setText(
            f"BEV polygon: {len(processed)} points   {origin_text}{suffix}"
        )
        self.btn_export.setEnabled(True)
        self.btn_to_mc.setEnabled(True)
        self.app.statusBar().showMessage(
            f"BEV extracted for {roi_name} ({len(processed)} points) — "
            "send it to Monte Carlo when the margin looks right"
        )
        # BEV now exists → the Monte Carlo step is unlocked.
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()

    def _on_export_ap(self):
        if not self._require_polygon():
            return
        default_name = self._suggest_filename()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export TOPAS aperture", default_name,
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
        QMessageBox.information(self, "Exported",
                                f"Wrote {len(self.bev_points)} points to:\n{path}")

    def _on_send_to_mc(self):
        if not self._require_polygon():
            return
        # Save to a temp .ap so the MC panel always points at a real file.
        try:
            tmp = tempfile.NamedTemporaryFile(
                prefix=f"{self._slug(self.last_roi_name)}_",
                suffix=".ap", delete=False, mode="w", encoding="utf-8",
            )
            self._write_ap_file(tmp.name, self.bev_points, opened=tmp)
            tmp.close()
        except OSError as exc:
            QMessageBox.critical(self, "Failed", f"Could not write temp .ap:\n{exc}")
            return

        mc = self.app.mc_panel
        if self.push_cax_cb.isChecked():
            dx_mm, dy_mm = self.last_dicom_shift_mm
            mc._trans_x_spin.setValue(dx_mm / 10.0)
            mc._trans_y_spin.setValue(dy_mm / 10.0)

        # silent=True: no "pick a TOPAS parameter file" popup — the user is
        # simply taken to the Monte Carlo tab, where the choice lives anyway.
        try:
            mc.set_aperture_file(tmp.name, silent=True)
        except Exception as exc:
            QMessageBox.critical(self, "Monte Carlo error",
                                 f"Failed to push aperture into MC tab:\n{exc}")
            return

        self.app.navigate_to("mc")
        msg = f"Sent {len(self.bev_points)}-point aperture to Monte Carlo"
        if self.push_cax_cb.isChecked():
            dx_mm, dy_mm = self.last_dicom_shift_mm
            msg += (f" (Patient/TransX={dx_mm/10.0:.3f} cm, "
                    f"Patient/TransY={dy_mm/10.0:.3f} cm)")
        self.app.statusBar().showMessage(msg)

    # ------------------------------------------------------------------
    # Orientation / DRR helpers
    # ------------------------------------------------------------------

    def _bev_projection_axes(self):
        """Return (r_img, u_img, image_origin, proj_axis_ijk).

        r_img and u_img are unit vectors in image-axis space pointing along
        LPS+X (BEV horizontal) and LPS+Z (BEV vertical) respectively, given
        the CT panel's current orientation (F, G, N). ``proj_axis_ijk`` is
        the IJK axis that maps to LPS-Y after the orientation fix — the
        beam-eye direction (anterior). The user's flip/rotate produces
        signed-permutation F/G/N so this always picks out one axis cleanly.
        """
        ct = self.app.ct_panel
        if getattr(ct, "image", None) is None:
            raise RuntimeError(
                "Load a CT in the CT tab first — the BEV needs the volume's "
                "current orientation."
            )
        F = np.asarray(ct.F, dtype=float)
        G = np.asarray(ct.G, dtype=float)
        N = np.asarray(ct.N, dtype=float)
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
        """BEV (x, y) in mm of the CT volume's geometric center."""
        ct = self.app.ct_panel
        dims = np.asarray(ct.image.GetDimensions(), dtype=float)
        spacing = np.asarray(ct.image.GetSpacing(), dtype=float)
        center_offset = (dims - 1) * 0.5 * spacing
        return float(center_offset @ r_img), float(center_offset @ u_img)

    def _compute_drr(self, r_img, u_img, proj_axis_ijk, cax_x, cax_y):
        """Max-intensity projection of the CT volume along the anterior axis.

        Returns (QImage, (x_min, x_max, y_min, y_max)) in BEV mm coords,
        ready to hand to BEVPreview.set_drr. The extent is shifted by the
        same CAX offset applied to the polygon so the DRR aligns with it.
        """
        ct = self.app.ct_panel
        image = ct.image
        if image is None:
            return None, None
        vol = _vtk_volume_to_numpy(image)
        if vol is None:
            return None, None

        dims = image.GetDimensions()
        spacing = image.GetSpacing()
        np_axis, rows_ijk, cols_ijk = _bev_axis_decomposition(proj_axis_ijk)

        mip = vol.max(axis=np_axis).astype(np.float32)
        # Window the MIP to [p2, p98] so air doesn't dominate.
        lo, hi = np.percentile(mip, [2.0, 98.0])
        if hi <= lo:
            hi = lo + 1.0
        gray = (np.clip((mip - lo) / (hi - lo), 0.0, 1.0) * 255).astype(np.uint8)
        # gray is indexed (rows_ijk, cols_ijk).

        # Map surviving IJK axes → BEV (LPS-X horizontal, LPS-Z vertical).
        # F/G/N is a signed permutation, so argmax picks out the dominant axis.
        M = np.column_stack((np.asarray(ct.F, dtype=float),
                             np.asarray(ct.G, dtype=float),
                             np.asarray(ct.N, dtype=float)))
        x_axis_ijk = int(np.argmax(np.abs(M[0, :])))
        y_axis_ijk = int(np.argmax(np.abs(M[2, :])))
        x_sign = np.sign(M[0, x_axis_ijk]) or 1.0
        y_sign = np.sign(M[2, y_axis_ijk]) or 1.0

        # Want QImage rows → LPS-Z, cols → LPS-X. If gray rows are already
        # the LPS-X axis, transpose first.
        gray2d = gray.T if rows_ijk == x_axis_ijk else gray
        if x_sign < 0:
            gray2d = gray2d[:, ::-1]
        if y_sign < 0:
            gray2d = gray2d[::-1, :]
        # QImage row 0 = top, but BEV +y = up → flip rows once more.
        gray2d = np.ascontiguousarray(gray2d[::-1, :])

        h, w = gray2d.shape
        qimg = QImage(gray2d.data, w, h, w, QImage.Format_Grayscale8).copy()

        # Extent in BEV mm: project the two extreme corners of each surviving
        # axis (at proj_axis index 0) and take the bounding box, minus CAX.
        sp = np.asarray(spacing)
        ex = np.zeros(3); ex[x_axis_ijk] = (dims[x_axis_ijk] - 1) * sp[x_axis_ijk]
        ey = np.zeros(3); ey[y_axis_ijk] = (dims[y_axis_ijk] - 1) * sp[y_axis_ijk]
        xs = [0.0, float(ex @ r_img), float(ey @ r_img)]
        ys = [0.0, float(ex @ u_img), float(ey @ u_img)]
        extent = (
            min(xs) - cax_x, max(xs) - cax_x,
            min(ys) - cax_y, max(ys) - cax_y,
        )
        return qimg, extent

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_polygon(self):
        if not self.bev_points or len(self.bev_points) < 3:
            QMessageBox.warning(self, "No polygon",
                                "Extract a BEV polygon first.")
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
        """Write a TOPAS XYCoordinates aperture file.

        Polygon X is negated on write because the patient component's
        ``RotX(90) · RotZ(180)`` makes TOPAS-world-X = −patient-LPS-X. Our
        BEV polygon is stored in LPS-X (so the on-screen preview follows the
        usual radiograph convention with patient-left on screen-right), but
        the aperture cutout must be in TOPAS-world-X to actually block the
        right side of the beam.
        """
        handle = opened
        if handle is None:
            handle = open(path, "w", encoding="utf-8")
        try:
            handle.write(f"{len(points)}\n")
            for x, y in points:
                handle.write(f"{-x:.3f},{y:.3f}\n")
        finally:
            if opened is None:
                handle.close()
