"""Collimator panel — Beam's Eye View (BEV) aperture extraction and TOPAS .ap export.

Projects the CT tab's selected Target (PTV) onto the anterior BEV plane
``(LPS-X, LPS-Z)``, centers the aperture on the Central Axis ``CAX (0, 0)`` at
the ROI centroid, applies radial margin, convex hull, and pure-NumPy polygon
simplification, renders a clinical collimator portal over a cached radiograph
DRR backdrop, and exports or sends the ``XYCoordinates`` aperture to Monte Carlo.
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
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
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
import utils
from panels.base import BasePanel, NoScrollDoubleSpinBox

SIMPLIFY_METHODS = ("None", "RDP", "Visvalingam-Whyatt")


def _nice_grid_step(span: float) -> float:
    """Choose a 1-2-5 mm grid step targeting ~7-8 divisions across ``span``."""
    raw = max(float(span), 1e-3) / 7.5
    exp = 10.0 ** math.floor(math.log10(raw))
    frac = raw / exp
    if frac <= 1.5:
        return exp
    if frac <= 3.5:
        return 2.0 * exp
    if frac <= 7.5:
        return 5.0 * exp
    return 10.0 * exp


def _fmt_signed_mm(val: float, decimals: int = 2) -> str:
    """Format signed millimeter coordinate using a true Unicode minus sign."""
    if abs(val) < 0.5 * (10.0 ** (-decimals)):
        val = 0.0
    txt = f"{val:+.{decimals}f}"
    return txt.replace("-", "−")


def _fmt_ruler_mm(val: float) -> str:
    """Format ruler tick label cleanly using a true Unicode minus sign."""
    if abs(val) < 1e-9:
        return "0"
    txt = f"{val:g}"
    return txt.replace("-", "−")


def _polygon_area_mm2(points) -> float:
    """Compute planar polygon area (mm²) via the Shoelace formula."""
    if not points or len(points) < 3:
        return 0.0
    pts = np.asarray(points, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _unique_vertex_count(points) -> int:
    if not points:
        return 0
    if len(points) >= 2:
        p0, p1 = points[0], points[-1]
        if abs(p0[0] - p1[0]) <= 1e-6 and abs(p0[1] - p1[1]) <= 1e-6:
            return len(points) - 1
    return len(points)


def _clinical_font(point_size: float, bold: bool = False) -> QFont:
    font = QFont("Arial")
    font.setStyleHint(QFont.SansSerif)
    font.setPointSizeF(point_size)
    font.setBold(bold)
    return font


# ---------------------------------------------------------------------------
# BEV Collimator Portal widget
# ---------------------------------------------------------------------------


class BEVPreview(QWidget):
    """Clinical Beam's Eye View (BEV) collimator portal preview (mm)."""

    _LEFT_GUTTER = 38
    _BOTTOM_GUTTER = 26
    _TOP_PAD = 10
    _RIGHT_PAD = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

        self._points: list[tuple[float, float]] = []
        self._original_points: list[tuple[float, float]] = []
        self._original_loops: list[list[tuple[float, float]]] = []
        self._meta = ""
        self._roi_name = ""
        self._drr_image: QImage | None = None
        self._drr_extent: tuple[float, float, float, float] | None = None
        # Canonical Anterior BEV (+X = Patient Left, +Y = Patient Superior):
        # screen left (-X) = R, screen right (+X) = L, top (+Y) = S, bottom (-Y) = I.
        self._orient_labels: dict[str, str] = {"L": "R", "R": "L", "T": "S", "B": "I"}

        self._zoom: float = 1.0
        self._pan_mm: tuple[float, float] = (0.0, 0.0)
        self._drag_last_pos: QPointF | None = None
        self._hover_mm: tuple[float, float] | None = None

    def reset_view(self):
        """Reset interactive zoom and pan to the default framed portal view."""
        self._zoom = 1.0
        self._pan_mm = (0.0, 0.0)
        self.update()

    def set_bev(
        self,
        points,
        original_points=(),
        meta: str = "",
        drr_image: QImage | None = None,
        drr_extent: tuple | None = None,
        roi_name: str = "",
        orient_labels: dict[str, str] | None = None,
        original_loops=None,
    ):
        if roi_name and roi_name != self._roi_name:
            self._zoom = 1.0
            self._pan_mm = (0.0, 0.0)
        self._points = list(points)
        self._original_points = list(original_points)
        if original_loops is not None:
            self._original_loops = [list(lp) for lp in original_loops if len(lp) >= 3]
        else:
            self._original_loops = (
                [self._original_points] if len(self._original_points) >= 3 else []
            )
        self._meta = meta
        self._roi_name = roi_name
        self._drr_image = drr_image
        self._drr_extent = drr_extent
        if orient_labels:
            self._orient_labels = dict(orient_labels)
        self.update()

    def set_polygon(self, points, meta=""):
        self._points = list(points)
        self._meta = meta
        self.update()

    def set_original_polygon(self, points):
        self._original_points = list(points)
        self._original_loops = (
            [self._original_points] if len(self._original_points) >= 3 else []
        )
        self.update()

    def set_drr(self, qimage: QImage | None, extent: tuple | None):
        self._drr_image = qimage
        self._drr_extent = extent
        self.update()

    def clear(self):
        self._points = []
        self._original_points = []
        self._original_loops = []
        self._meta = ""
        self._roi_name = ""
        self._drr_image = None
        self._drr_extent = None
        self._zoom = 1.0
        self._pan_mm = (0.0, 0.0)
        self._hover_mm = None
        self.update()

    def _portal_rect(self) -> QRectF:
        r = self.rect().adjusted(
            self._LEFT_GUTTER,
            self._TOP_PAD,
            -self._RIGHT_PAD,
            -self._BOTTOM_GUTTER,
        )
        return QRectF(r)

    def _view_transform(self, view_rect: QRectF):
        """Return ``(cx_mm, cy_mm, px_per_mm)`` for the current portal state."""
        has_drr = self._drr_image is not None and self._drr_extent is not None
        all_pts = self._points + self._original_points

        if all_pts:
            arr = np.asarray(all_pts, dtype=np.float64)
            x_min, y_min = map(float, arr.min(axis=0))
            x_max, y_max = map(float, arr.max(axis=0))
            ap_span = max(x_max - x_min, y_max - y_min, 1.0)
            mid_x, mid_y = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
            base_cx = 0.0 if abs(mid_x) <= ap_span else mid_x
            base_cy = 0.0 if abs(mid_y) <= ap_span else mid_y

            if has_drr:
                dx0, dx1, dy0, dy1 = self._drr_extent
                drr_span = max(dx1 - dx0, dy1 - dy0, 1.0)
                fit_span = min(
                    drr_span * 1.05,
                    max(ap_span * 2.8, min(drr_span * 0.52, max(ap_span * 3.8, 26.0))),
                )
            else:
                fit_span = ap_span * 1.65
        elif has_drr:
            dx0, dx1, dy0, dy1 = self._drr_extent
            base_cx = 0.5 * (dx0 + dx1)
            base_cy = 0.5 * (dy0 + dy1)
            fit_span = max(dx1 - dx0, dy1 - dy0, 1.0) * 1.08
        else:
            return 0.0, 0.0, 1.0

        base_scale = min(view_rect.width(), view_rect.height()) / max(fit_span, 1e-3)
        scale = max(base_scale * self._zoom, 1e-3)
        cx_mm = base_cx + self._pan_mm[0]
        cy_mm = base_cy + self._pan_mm[1]
        return cx_mm, cy_mm, scale

    # ── Interactive zoom, pan & live cursor tracking ─────────────────────

    def wheelEvent(self, event):
        has_drr = self._drr_image is not None and self._drr_extent is not None
        if not self._points and not has_drr:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        view_rect = self._portal_rect()
        if view_rect.width() <= 10 or view_rect.height() <= 10:
            return

        pos = event.position()
        cx_before, cy_before, scale_before = self._view_transform(view_rect)
        vw_cx, vw_cy = view_rect.center().x(), view_rect.center().y()
        mx = cx_before + (pos.x() - vw_cx) / scale_before
        my = cy_before - (pos.y() - vw_cy) / scale_before

        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        self._zoom = float(np.clip(self._zoom * factor, 0.15, 40.0))

        cx_after_0, cy_after_0, scale_after = self._view_transform(view_rect)
        base_cx = cx_after_0 - self._pan_mm[0]
        base_cy = cy_after_0 - self._pan_mm[1]
        new_cx = mx - (pos.x() - vw_cx) / scale_after
        new_cy = my + (pos.y() - vw_cy) / scale_after
        self._pan_mm = (new_cx - base_cx, new_cy - base_cy)

        if view_rect.contains(pos):
            self._hover_mm = (mx, my)
        self.update()
        event.accept()

    def mousePressEvent(self, event):
        view_rect = self._portal_rect()
        if event.button() == Qt.LeftButton and view_rect.contains(event.position()):
            self._drag_last_pos = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        view_rect = self._portal_rect()
        pos = event.position()
        has_content = bool(self._points) or (
            self._drr_image is not None and self._drr_extent is not None
        )
        if not has_content or view_rect.width() <= 10 or view_rect.height() <= 10:
            return

        if self._drag_last_pos is not None and (event.buttons() & Qt.LeftButton):
            _, _, scale = self._view_transform(view_rect)
            dx_px = pos.x() - self._drag_last_pos.x()
            dy_px = pos.y() - self._drag_last_pos.y()
            self._pan_mm = (
                self._pan_mm[0] - dx_px / scale,
                self._pan_mm[1] + dy_px / scale,
            )
            self._drag_last_pos = pos

        if view_rect.contains(pos):
            if self._drag_last_pos is None:
                self.setCursor(Qt.CrossCursor)
            cx_mm, cy_mm, scale = self._view_transform(view_rect)
            mx = cx_mm + (pos.x() - view_rect.center().x()) / scale
            my = cy_mm - (pos.y() - view_rect.center().y()) / scale
            self._hover_mm = (mx, my)
        else:
            if self._drag_last_pos is None:
                self.setCursor(Qt.ArrowCursor)
            self._hover_mm = None
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drag_last_pos is not None:
            self._drag_last_pos = None
            view_rect = self._portal_rect()
            self.setCursor(
                Qt.CrossCursor if view_rect.contains(event.position()) else Qt.ArrowCursor
            )
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event):
        if self._hover_mm is not None:
            self._hover_mm = None
            self.update()
        super().leaveEvent(event)

    # ── HUD & Painting ───────────────────────────────────────────────────

    @staticmethod
    def _draw_hud_pill(
        painter: QPainter,
        rect: QRectF,
        text: str,
        align: Qt.AlignmentFlag,
        text_color: QColor,
        bg_color: QColor,
        border_color: QColor,
    ):
        if not text:
            return
        fm = painter.fontMetrics()
        flags = int(align) | int(Qt.TextWordWrap)
        bounds = fm.boundingRect(rect.toRect(), flags, text)
        pad_x, pad_y = 8, 4
        pill = QRectF(bounds).adjusted(-pad_x, -pad_y, pad_x, pad_y)
        painter.setPen(QPen(border_color, 1.0))
        painter.setBrush(QBrush(bg_color))
        painter.drawRoundedRect(pill, 5.0, 5.0)
        painter.setPen(text_color)
        painter.drawText(bounds, flags, text)

    def paintEvent(self, _event):
        c = theme.current_colors()
        is_light = theme.current_mode() == "light"
        has_drr = self._drr_image is not None and self._drr_extent is not None
        dark_portal = has_drr or not is_light

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)

        p.fillRect(self.rect(), QColor(c["bg"]))

        if not self._points and not has_drr:
            empty_rect = QRectF(self.rect().adjusted(12, 12, -12, -12))
            p.setPen(QPen(QColor(c["border"]), 1.0))
            p.setBrush(QBrush(QColor(c["card"])))
            p.drawRoundedRect(empty_rect, 6.0, 6.0)
            p.setFont(_clinical_font(11.0, bold=False))
            p.setPen(QColor(c["muted"]))
            p.drawText(
                empty_rect.adjusted(24, 24, -24, -24),
                Qt.AlignCenter | Qt.TextWordWrap,
                "No Beam's Eye View (BEV) aperture\n\n"
                "Load CT and structures, select a Target (PTV) in the CT tab,\n"
                "and open Collimator to inspect the beam portal.",
            )
            return

        view_rect = self._portal_rect()
        if view_rect.width() < 40 or view_rect.height() < 40:
            return

        cx_d, cy_d, scale = self._view_transform(view_rect)
        cx_w, cy_w = view_rect.center().x(), view_rect.center().y()

        def to_px(x: float, y: float) -> QPointF:
            return QPointF(cx_w + (x - cx_d) * scale, cy_w - (y - cy_d) * scale)

        vx0 = cx_d - 0.5 * view_rect.width() / scale
        vx1 = cx_d + 0.5 * view_rect.width() / scale
        vy0 = cy_d - 0.5 * view_rect.height() / scale
        vy1 = cy_d + 0.5 * view_rect.height() / scale
        step = _nice_grid_step(max(vx1 - vx0, vy1 - vy0))

        # ── 1. Portal interior: DRR radiograph + collimator block veil ───
        p.save()
        p.setClipRect(view_rect)

        portal_bg = (
            QColor("#0a0c10")
            if has_drr
            else (QColor("#151922") if not is_light else QColor("#ffffff"))
        )
        p.fillRect(view_rect, portal_bg)

        if has_drr:
            dx0, dx1, dy0, dy1 = self._drr_extent
            target = QRectF(to_px(dx0, dy1), to_px(dx1, dy0)).normalized()
            p.drawImage(target, self._drr_image)

        # Physical collimator plate block shading outside open aperture portal
        if len(self._points) >= 3:
            ap_poly = QPolygonF([to_px(x, y) for x, y in self._points])
            outer_path = QPainterPath()
            outer_path.addRect(view_rect.adjusted(-2.0, -2.0, 2.0, 2.0))
            portal_path = QPainterPath()
            portal_path.addPolygon(ap_poly)
            portal_path.closeSubpath()
            block_path = outer_path.subtracted(portal_path)

            if has_drr:
                veil = QColor(9, 11, 16, 148)
            elif is_light:
                veil = QColor(100, 116, 139, 56)
            else:
                veil = QColor(8, 10, 14, 138)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(veil))
            p.drawPath(block_path)
        else:
            ap_poly = None

        # Subtle planar coordinate grid
        grid_col = QColor(255, 255, 255, 20) if dark_portal else QColor(15, 23, 42, 18)
        p.setPen(QPen(grid_col, 0.8, Qt.DotLine))

        gx_start = math.floor(vx0 / step) * step
        n_gx = min(int(math.ceil((vx1 - gx_start) / step)) + 1, 80)
        for k in range(n_gx):
            gx = gx_start + k * step
            if abs(gx) > 1e-6:
                px = cx_w + (gx - cx_d) * scale
                p.drawLine(QPointF(px, view_rect.top()), QPointF(px, view_rect.bottom()))

        gy_start = math.floor(vy0 / step) * step
        n_gy = min(int(math.ceil((vy1 - gy_start) / step)) + 1, 80)
        for k in range(n_gy):
            gy = gy_start + k * step
            if abs(gy) > 1e-6:
                py = cy_w - (gy - cy_d) * scale
                p.drawLine(QPointF(view_rect.left(), py), QPointF(view_rect.right(), py))

        # Center-gapped Central Axis (CAX) reticle at (0, 0)
        cax_px = to_px(0.0, 0.0)
        gap = 5.5
        reticle_col = (
            QColor(255, 255, 255, 110) if dark_portal else QColor(30, 41, 59, 105)
        )
        p.setPen(QPen(reticle_col, 1.0))
        if view_rect.top() <= cax_px.y() <= view_rect.bottom():
            if cax_px.x() - gap > view_rect.left():
                p.drawLine(QPointF(view_rect.left(), cax_px.y()), QPointF(cax_px.x() - gap, cax_px.y()))
            if cax_px.x() + gap < view_rect.right():
                p.drawLine(QPointF(cax_px.x() + gap, cax_px.y()), QPointF(view_rect.right(), cax_px.y()))
        if view_rect.left() <= cax_px.x() <= view_rect.right():
            if cax_px.y() - gap > view_rect.top():
                p.drawLine(QPointF(cax_px.x(), view_rect.top()), QPointF(cax_px.x(), cax_px.y() - gap))
            if cax_px.y() + gap < view_rect.bottom():
                p.drawLine(QPointF(cax_px.x(), cax_px.y() + gap), QPointF(cax_px.x(), view_rect.bottom()))

        # Subtle graduation ticks along CAX crosswires
        for k in range(n_gx):
            gx = gx_start + k * step
            if abs(gx) > 1e-6:
                px = cx_w + (gx - cx_d) * scale
                p.drawLine(QPointF(px, cax_px.y() - 2.5), QPointF(px, cax_px.y() + 2.5))
        for k in range(n_gy):
            gy = gy_start + k * step
            if abs(gy) > 1e-6:
                py = cy_w - (gy - cy_d) * scale
                p.drawLine(QPointF(cax_px.x() - 2.5, py), QPointF(cax_px.x() + 2.5, py))

        # Unexpanded Target (PTV) contour loops (dashed cyan/teal, no cross-loop jump chords)
        ptv_col = QColor("#22d3ee") if dark_portal else QColor("#0891b2")
        loops_to_draw = (
            self._original_loops
            if self._original_loops
            else ([self._original_points] if len(self._original_points) >= 3 else [])
        )
        if loops_to_draw:
            ptv_pen = QPen(ptv_col, 1.35)
            ptv_pen.setDashPattern([5.0, 3.5])
            ptv_pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(ptv_pen)
            p.setBrush(Qt.NoBrush)
            for lp in loops_to_draw:
                if len(lp) >= 3:
                    p.drawPolygon(QPolygonF([to_px(x, y) for x, y in lp]))

        # Machined Collimator Aperture boundary (crisp amber/gold)
        ap_col = QColor("#f59e0b") if dark_portal else QColor("#d97706")
        if ap_poly is not None:
            ap_pen = QPen(ap_col, 1.85)
            ap_pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(ap_pen)
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(ap_poly)

            n_uniq = _unique_vertex_count(self._points)
            if n_uniq <= 60 or self._zoom >= 3.0:
                dot_fill = QColor("#fde68a") if dark_portal else QColor("#b45309")
                dot_edge = QColor(15, 17, 21, 180) if dark_portal else QColor(255, 255, 255, 210)
                p.setPen(QPen(dot_edge, 0.8))
                p.setBrush(QBrush(dot_fill))
                for x, y in self._points[:n_uniq]:
                    p.drawEllipse(to_px(x, y), 2.1, 2.1)

        # Inward frame ruler tick marks along left and bottom portal edges
        tick_col = QColor(255, 255, 255, 135) if dark_portal else QColor(c["muted"])
        p.setPen(QPen(tick_col, 1.0))
        half_step = 0.5 * step

        hx_start = math.floor(vx0 / half_step) * half_step
        n_hx = min(int(math.ceil((vx1 - hx_start) / half_step)) + 1, 160)
        for k in range(n_hx):
            xv = hx_start + k * half_step
            px = cx_w + (xv - cx_d) * scale
            if view_rect.left() + 2 <= px <= view_rect.right() - 2:
                is_major = abs(round(xv / step) * step - xv) <= 1e-5 * max(step, 1.0)
                tlen = 6.0 if is_major else 3.2
                p.drawLine(QPointF(px, view_rect.bottom()), QPointF(px, view_rect.bottom() - tlen))

        hy_start = math.floor(vy0 / half_step) * half_step
        n_hy = min(int(math.ceil((vy1 - hy_start) / half_step)) + 1, 160)
        for k in range(n_hy):
            yv = hy_start + k * half_step
            py = cy_w - (yv - cy_d) * scale
            if view_rect.top() + 2 <= py <= view_rect.bottom() - 2:
                is_major = abs(round(yv / step) * step - yv) <= 1e-5 * max(step, 1.0)
                tlen = 6.0 if is_major else 3.2
                p.drawLine(QPointF(view_rect.left(), py), QPointF(view_rect.left() + tlen, py))

        # ── 2. Orientation letters (R / L / S / I) at 4 portal mid-edges ─
        p.setFont(_clinical_font(10.0, bold=True))
        orient_fg = QColor("#e2e8f0") if dark_portal else QColor(c["text"])
        orient_bg = QColor(12, 14, 19, 165) if dark_portal else QColor(255, 255, 255, 195)
        fm_or = p.fontMetrics()

        edge_positions = [
            (self._orient_labels.get("T", "S"), QPointF(cx_w, view_rect.top() + 14)),
            (self._orient_labels.get("B", "I"), QPointF(cx_w, view_rect.bottom() - 14)),
            (self._orient_labels.get("L", "R"), QPointF(view_rect.left() + 16, cy_w)),
            (self._orient_labels.get("R", "L"), QPointF(view_rect.right() - 16, cy_w)),
        ]
        for letter, center_pt in edge_positions:
            bw = max(fm_or.horizontalAdvance(letter) + 10, 18)
            bh = fm_or.height() + 2
            box = QRectF(center_pt.x() - 0.5 * bw, center_pt.y() - 0.5 * bh, bw, bh)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(orient_bg))
            p.drawRoundedRect(box, 3.5, 3.5)
            p.setPen(orient_fg)
            p.drawText(box, Qt.AlignCenter, letter)

        # ── 3. Physical mm scale bar (bottom-right) ──────────────────────
        bar_mm = _nice_grid_step((68.0 / scale) * 7.5)
        bar_px = bar_mm * scale
        if bar_px > view_rect.width() * 0.30:
            bar_mm *= 0.5
            bar_px = bar_mm * scale

        hud_text = QColor("#e6e9ef") if dark_portal else QColor(c["text"])
        hud_bg = QColor(14, 17, 23, 196) if dark_portal else QColor(255, 255, 255, 224)
        hud_border = (
            QColor(255, 255, 255, 38) if dark_portal else QColor(c["border_hi"])
        )

        p.setFont(_clinical_font(9.5, bold=False))
        fm_hud = p.fontMetrics()
        bar_label = f"{bar_mm:g} mm"
        pill_w = max(bar_px + 18.0, fm_hud.horizontalAdvance(bar_label) + 18.0)
        pill_h = fm_hud.height() + 14.0
        sb_rect = QRectF(
            view_rect.right() - pill_w - 8.0,
            view_rect.bottom() - pill_h - 8.0,
            pill_w,
            pill_h,
        )
        p.setPen(QPen(hud_border, 1.0))
        p.setBrush(QBrush(hud_bg))
        p.drawRoundedRect(sb_rect, 5.0, 5.0)

        bx0 = sb_rect.center().x() - 0.5 * bar_px
        bx1 = sb_rect.center().x() + 0.5 * bar_px
        by = sb_rect.bottom() - 6.0
        p.setPen(QPen(hud_text, 1.6))
        p.drawLine(QPointF(bx0, by), QPointF(bx1, by))
        p.drawLine(QPointF(bx0, by - 3.0), QPointF(bx0, by + 1.5))
        p.drawLine(QPointF(bx1, by - 3.0), QPointF(bx1, by + 1.5))
        p.setPen(hud_text)
        p.drawText(
            QRectF(sb_rect.left(), sb_rect.top() + 2.0, sb_rect.width(), fm_hud.height()),
            Qt.AlignCenter,
            bar_label,
        )

        # ── 4. Top-right contour key (PTV vs Aperture) ───────────────────
        if self._points:
            has_orig = len(self._original_points) >= 3
            key_items = []
            if has_orig:
                key_items.append(("PTV", ptv_col, True))
            key_items.append(("Aperture", ap_col, False))

            item_gap = 12.0
            sw_len = 15.0
            total_w = 14.0 + sum(
                sw_len + 5.0 + fm_hud.horizontalAdvance(lbl) for lbl, _, _ in key_items
            ) + item_gap * max(len(key_items) - 1, 0)
            key_h = fm_hud.height() + 8.0
            key_rect = QRectF(
                view_rect.right() - total_w - 8.0,
                view_rect.top() + 8.0,
                total_w,
                key_h,
            )
            p.setPen(QPen(hud_border, 1.0))
            p.setBrush(QBrush(hud_bg))
            p.drawRoundedRect(key_rect, 5.0, 5.0)

            kx = key_rect.left() + 7.0
            ky = key_rect.center().y()
            for lbl, col, is_dashed in key_items:
                sw_pen = QPen(col, 1.6 if not is_dashed else 1.35)
                if is_dashed:
                    sw_pen.setDashPattern([3.5, 2.5])
                p.setPen(sw_pen)
                p.drawLine(QPointF(kx, ky), QPointF(kx + sw_len, ky))
                kx += sw_len + 5.0
                tw = fm_hud.horizontalAdvance(lbl)
                p.setPen(hud_text)
                p.drawText(
                    QRectF(kx, key_rect.top(), tw + 2.0, key_h),
                    Qt.AlignLeft | Qt.AlignVCenter,
                    lbl,
                )
                kx += tw + item_gap

        # ── 5. Top-left minimal clinical summary pill ────────────────────
        max_left_w = max(140.0, view_rect.width() * 0.43)
        if self._points:
            pts_arr = np.asarray(self._points, dtype=np.float64)
            px0, py0 = pts_arr.min(axis=0)
            px1, py1 = pts_arr.max(axis=0)
            fw = float(px1 - px0)
            fh = float(py1 - py0)
            area_mm2 = _polygon_area_mm2(self._points)
            area_cm2 = area_mm2 / 100.0
            n_uniq = _unique_vertex_count(self._points)
            lines = []
            if self._roi_name:
                lines.append(f"Target: {self._roi_name}")
            lines.append(
                f"Field {fw:.1f} × {fh:.1f} mm · {area_mm2:.1f} mm² ({area_cm2:.2f} cm²) · {n_uniq} pts"
            )
            if self._meta:
                lines.append(self._meta)
            top_left_txt = "\n".join(lines)
        else:
            top_left_txt = self._meta

        if top_left_txt:
            tl_box = QRectF(
                view_rect.left() + 8.0,
                view_rect.top() + 8.0,
                max_left_w,
                view_rect.height() * 0.36,
            )
            self._draw_hud_pill(
                p,
                tl_box,
                top_left_txt,
                Qt.AlignTop | Qt.AlignLeft,
                hud_text,
                hud_bg,
                hud_border,
            )

        # ── 6. Bottom-left live cursor (X, Y) mm / zoom readout ──────────
        bl_txt = ""
        if self._hover_mm is not None:
            hx, hy = self._hover_mm
            bl_txt = f"CAX (X, Y): ({_fmt_signed_mm(hx)}, {_fmt_signed_mm(hy)}) mm"
        elif abs(self._zoom - 1.0) > 0.02 or abs(self._pan_mm[0]) > 1e-3 or abs(self._pan_mm[1]) > 1e-3:
            bl_txt = f"Zoom {self._zoom:.1f}× · Double-click to reset"
        elif self._points:
            bl_txt = "CAX (0, 0) mm · Scroll to zoom"

        if bl_txt:
            bl_box = QRectF(
                view_rect.left() + 8.0,
                view_rect.bottom() - 48.0,
                max_left_w,
                40.0,
            )
            self._draw_hud_pill(
                p,
                bl_box,
                bl_txt,
                Qt.AlignBottom | Qt.AlignLeft,
                hud_text,
                hud_bg,
                hud_border,
            )

        p.restore()

        # ── 7. Crisp portal border + external tabular Arial ruler labels ──
        p.setPen(QPen(QColor(c["border_hi"]), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawRect(view_rect)

        p.setFont(_clinical_font(9.0, bold=False))
        p.setPen(QColor(c["muted"]))
        fm_r = p.fontMetrics()

        # Bottom X (mm) ruler labels
        last_x_right = -1e9
        for k in range(n_gx):
            gx = gx_start + k * step
            px = cx_w + (gx - cx_d) * scale
            if view_rect.left() + 8.0 <= px <= view_rect.right() - 8.0:
                lbl = _fmt_ruler_mm(gx)
                tw = fm_r.horizontalAdvance(lbl)
                lx = px - 0.5 * tw
                if lx < last_x_right + 6.0:
                    continue
                p.drawText(
                    QRectF(lx - 2.0, view_rect.bottom() + 4.0, tw + 4.0, fm_r.height() + 2.0),
                    Qt.AlignHCenter | Qt.AlignTop,
                    lbl,
                )
                last_x_right = lx + tw

        # Left Y (mm) ruler labels
        last_y_top = 1e9
        for k in range(n_gy):
            gy = gy_start + k * step
            py = cy_w - (gy - cy_d) * scale
            if view_rect.top() + 10.0 <= py <= view_rect.bottom() - 10.0:
                lbl = _fmt_ruler_mm(gy)
                th = fm_r.height()
                ty = py - 0.5 * th
                if ty + th > last_y_top - 3.0:
                    continue
                p.drawText(
                    QRectF(2.0, ty, self._LEFT_GUTTER - 7.0, th),
                    Qt.AlignRight | Qt.AlignVCenter,
                    lbl,
                )
                last_y_top = ty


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


def _rdp_open_2d(pts: np.ndarray, tolerance: float) -> np.ndarray:
    """Iterative pure-NumPy 2D Ramer-Douglas-Peucker on an open polyline."""
    n = len(pts)
    if n <= 2:
        return pts.copy()
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        p0 = pts[i0]
        chord = pts[i1] - p0
        seg = pts[i0 + 1 : i1]
        l2 = float(chord[0] * chord[0] + chord[1] * chord[1])
        if l2 <= 1e-18:
            dists = np.hypot(seg[:, 0] - p0[0], seg[:, 1] - p0[1])
        else:
            t = np.clip(((seg - p0) @ chord) / l2, 0.0, 1.0)
            proj = p0 + t[:, None] * chord
            dists = np.hypot(seg[:, 0] - proj[:, 0], seg[:, 1] - proj[:, 1])
        rel_idx = int(np.argmax(dists))
        if float(dists[rel_idx]) > tolerance:
            split = i0 + 1 + rel_idx
            keep[split] = True
            stack.append((i0, split))
            stack.append((split, i1))

    return pts[keep]


def _simplify_rdp(points, tolerance):
    """Pure-NumPy 2D Ramer-Douglas-Peucker simplification (closed-loop safe)."""
    if not points or len(points) < 3 or tolerance <= 0:
        return [tuple(map(float, p)) for p in points]

    arr = np.asarray(points, dtype=np.float64)
    is_closed = float(np.hypot(*(arr[0] - arr[-1]))) <= 1e-6
    if is_closed:
        ring = arr[:-1]
        if len(ring) < 3:
            return [tuple(p) for p in ring.tolist()]
        anchor = int(np.argmin(ring[:, 0] + ring[:, 1]))
        rolled = np.roll(ring, -anchor, axis=0)
        opp = int(np.argmax(np.sum((rolled - rolled[0]) ** 2, axis=1)))
        if opp <= 0 or opp >= len(rolled):
            out = _rdp_open_2d(rolled, float(tolerance))
        else:
            half1 = _rdp_open_2d(rolled[: opp + 1], float(tolerance))
            half2 = _rdp_open_2d(
                np.vstack((rolled[opp:], rolled[0:1])), float(tolerance)
            )
            out = np.vstack((half1[:-1], half2[:-1]))
        return [tuple(p) for p in out.tolist()]

    out = _rdp_open_2d(arr, float(tolerance))
    return [tuple(p) for p in out.tolist()]


def _simplify_vw(points, area_threshold):
    """Visvalingam-Whyatt simplification with pure-NumPy closed-ring fallback."""
    if not points or len(points) < 4 or area_threshold <= 0:
        return [tuple(map(float, p)) for p in points]
    try:
        from simplification.cutil import simplify_coords_vw

        return [tuple(p) for p in simplify_coords_vw(list(points), area_threshold)]
    except ImportError:
        pts = [tuple(map(float, p)) for p in points]
        if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-6:
            pts = pts[:-1]
        while len(pts) > 3:
            m = len(pts)
            min_area = float("inf")
            min_idx = -1
            for i in range(m):
                ax, ay = pts[(i - 1) % m]
                bx, by = pts[i]
                cx, cy = pts[(i + 1) % m]
                area = 0.5 * abs(ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
                if area < min_area:
                    min_area = area
                    min_idx = i
            if min_area >= area_threshold or min_idx < 0:
                break
            pts.pop(min_idx)
        return pts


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


def cross_section_loops_from_mask(vtk_mask, proj_axis_ijk: int):
    """Extract ordered 3D world-space contour loops on the max-area BEV slice.

    Returns ``list[list[tuple[float, float, float]]]`` sorted largest-loop-first.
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
    world_loops: list[list[tuple[float, float, float]]] = []
    proj_offset = float(best_idx) * float(spacing[proj_axis_ijk])
    for lp in loops:
        xy = lp.astype(np.float64)
        world = np.broadcast_to(origin, (xy.shape[0], 3)).copy()
        world[:, proj_axis_ijk] += proj_offset
        world[:, cols_ijk] += xy[:, 0]
        world[:, rows_ijk] += xy[:, 1]
        world_loops.append([tuple(row) for row in world.tolist()])
    return world_loops


def cross_section_polygon_from_mask(vtk_mask, proj_axis_ijk: int):
    """Extract ordered 3D world-space contour vertices on the max-area BEV slice."""
    world_loops = cross_section_loops_from_mask(vtk_mask, proj_axis_ijk)
    return [pt for lp in world_loops for pt in lp]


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
        points = _simplify_rdp(_ensure_closed(points), tolerance)
    elif method == "Visvalingam-Whyatt" and tolerance > 0:
        points = _simplify_vw(_ensure_closed(points), tolerance * tolerance)

    return points, warnings


def _projection_axes_for_ct(ct_panel):
    """Return ``(r_img, u_img, image_origin, proj_axis_ijk)`` for ``ct_panel``, or ``None``."""
    image = getattr(ct_panel, "image", None) if ct_panel is not None else None
    if image is None:
        return None
    F = np.asarray(ct_panel.F, dtype=np.float64)
    G = np.asarray(ct_panel.G, dtype=np.float64)
    N = np.asarray(ct_panel.N, dtype=np.float64)
    M = np.column_stack((F, G, N))
    try:
        M_inv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        M_inv = M.T
    r_img = M_inv @ np.array([1.0, 0.0, 0.0])
    u_img = M_inv @ np.array([0.0, 0.0, 1.0])
    proj_axis_ijk = int(np.argmax(np.abs([F[1], G[1], N[1]])))
    return r_img, u_img, image.GetOrigin(), proj_axis_ijk


def _dicom_center_for_ct(ct_panel, r_img, u_img) -> tuple[float, float]:
    """Return projected ``(dicom_cx, dicom_cy)`` center offset in mm on the BEV plane."""
    dims = np.asarray(ct_panel.image.GetDimensions(), dtype=np.float64)
    spacing = np.asarray(ct_panel.image.GetSpacing(), dtype=np.float64)
    center_offset = (dims - 1.0) * 0.5 * spacing
    return float(center_offset @ r_img), float(center_offset @ u_img)


def compute_ptv_cax_shift_mm(
    ct_panel,
    roi_name: str | None = None,
) -> tuple[float, float] | None:
    """Compute ``(delta_x_mm, -delta_z_mm)`` patient shift aligning Target (PTV) to CAX.

    Matches :meth:`CollimatorPanel._on_extract_bev` ``last_dicom_shift_mm`` so
    Monte Carlo's ``Sync from Target (PTV)`` agrees identically whether or not
    the user visited the Collimator tab first.
    """
    axes = _projection_axes_for_ct(ct_panel)
    if axes is None:
        return None
    r_img, u_img, image_origin, proj_axis_ijk = axes

    target = roi_name if roi_name is not None else getattr(ct_panel, "ptv_name", None)
    structures = getattr(ct_panel, "structures", None) or {}
    if not target or target not in structures:
        return None
    mask_vtk = structures[target].get("vtk_mask")
    if mask_vtk is None:
        return None

    loops_3d = cross_section_loops_from_mask(mask_vtk, proj_axis_ijk)
    pts_3d = [pt for lp in loops_3d for pt in lp]
    if not pts_3d:
        return None

    proj_mat = np.column_stack((r_img, u_img))
    offsets = np.asarray(pts_3d, dtype=np.float64) - np.asarray(image_origin, dtype=np.float64)
    proj = offsets @ proj_mat
    roi_cx = float(proj[:, 0].mean())
    roi_cy = float(proj[:, 1].mean())

    dicom_cx, dicom_cy = _dicom_center_for_ct(ct_panel, r_img, u_img)
    delta_x = roi_cx - dicom_cx
    delta_z = roi_cy - dicom_cy
    return float(delta_x), float(-delta_z)


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------


class CollimatorPanel(BasePanel):
    """Beam's Eye View (BEV) aperture designer and TOPAS .ap exporter."""

    title = "Collimator"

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
            "No Target (PTV) selected. Choose one in the CT tab (Structures, Target PTV)."
        )
        self.ptv_label.setWordWrap(True)
        self.ptv_label.setObjectName("mutedLabel")
        tgt.addWidget(self.ptv_label)

        _, ap = self._collapsible_section("Aperture", sb, expanded=True)
        ap_form = QFormLayout()
        ap_form.setContentsMargins(0, 0, 0, 0)
        ap_form.setSpacing(4)

        self.margin_spin = NoScrollDoubleSpinBox()
        self.margin_spin.setRange(0.0, 50.0)
        self.margin_spin.setSingleStep(0.1)
        self.margin_spin.setDecimals(2)
        self.margin_spin.setValue(0.0)
        self.margin_spin.setSuffix(" mm")
        self.margin_spin.setToolTip("Radial aperture margin around Target (PTV) in mm.")
        ap_form.addRow("Margin:", self.margin_spin)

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
        ap.addLayout(ap_form)

        self.hull_cb = QCheckBox("Convex hull")
        self.hull_cb.setChecked(True)
        ap.addWidget(self.hull_cb)

        _, cx = self._collapsible_section("Central Axis (CAX)", sb)
        self.push_cax_cb = QCheckBox("Align Target (PTV) to CAX in Monte Carlo")
        self.push_cax_cb.setChecked(True)
        self.push_cax_cb.setToolTip(
            "When sending to Monte Carlo, set Patient/TransX and Patient/TransY "
            "so the CT volume aligns the PTV centroid with the Central Axis (CAX)."
        )
        cx.addWidget(self.push_cax_cb)

        self.btn_extract = QPushButton("Update BEV")
        self.btn_extract.setObjectName("primaryButton")
        self.btn_extract.clicked.connect(lambda: self._on_extract_bev(silent=False))
        sb.addWidget(self.btn_extract)

        _, ex = self._collapsible_section("Export", sb, expanded=True)
        self.btn_export = QPushButton("Export Aperture (.ap)…")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export_ap)
        ex.addWidget(self.btn_export)

        self.btn_to_mc = QPushButton("Send to Monte Carlo")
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
                    "No Structures",
                    "Load a Structure Set or segmentation in the CT tab first.",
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
                "source": "CT",
            }

        stale = set(self._contour_cache) - set(contours)
        for k in stale:
            self._contour_cache.pop(k, None)

        if not contours:
            if not silent:
                QMessageBox.information(
                    self,
                    "No Usable Structures",
                    "The CT tab's structures contained no mask volumes.",
                )
            return

        rt_path = getattr(self.app.ct_panel, "rtstruct_path", None)
        descriptor = f"From CT — {len(contours)} structure(s)" + (
            f" ({Path(rt_path).name})" if rt_path else ""
        )
        self._populate_rois(contours, descriptor, silent=silent)

    def _on_browse_rtstruct(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open RT Structure Set",
            "",
            "RT Structure Set (*.dcm *.DCM);;All files (*)",
        )
        if path:
            self._load_rtstruct(path)

    def _load_rtstruct(self, path):
        try:
            ds = pydicom.dcmread(path, force=True)
        except Exception as exc:
            QMessageBox.critical(self, "Load Failed", f"Could not read Structure Set:\n{exc}")
            return

        if getattr(ds, "Modality", None) != "RTSTRUCT":
            QMessageBox.warning(
                self, "Invalid Modality", "Selected file is not an RT Structure Set."
            )
            return

        if not hasattr(ds, "StructureSetROISequence") or not hasattr(ds, "ROIContourSequence"):
            QMessageBox.warning(
                self,
                "Empty Structure Set",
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
                    "source": "RT Structure Set",
                }

        if not contours:
            QMessageBox.information(self, "Empty Structure Set", "No contour data found.")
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
            self.ptv_label.setText(f"Target (PTV): {self.bev_contours[display]['roi_name']}")
            self._on_extract_bev(silent=silent)
        else:
            self.bev_points = []
            self.btn_export.setEnabled(False)
            self.btn_to_mc.setEnabled(False)
            self.preview.clear()
            self.summary_label.setText("")
            if not self.bev_contours:
                self.ptv_label.setText(
                    "No structures loaded. Load a Structure Set or segmentation in the CT tab."
                )
            else:
                self.ptv_label.setText(
                    "No Target (PTV) selected. Choose one in the CT tab (Structures, Target PTV)."
                )
            if hasattr(self.app, "update_workflow_status"):
                self.app.update_workflow_status()

    # ------------------------------------------------------------------
    # Extract / export
    # ------------------------------------------------------------------

    def _on_simplify_changed(self, method: str):
        self.tol_unit.setText("mm²" if method == "Visvalingam-Whyatt" else "mm")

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
        loops_3d = cross_section_loops_from_mask(mask_vtk, proj_axis_ijk)
        self._contour_cache[name] = (key, loops_3d)
        return loops_3d

    def _bev_orientation_labels(self, r_img, u_img) -> dict[str, str]:
        """Compute exact BEV portal edge labels verified against LPS projection."""
        ct = self.app.ct_panel
        M = np.column_stack((
            np.asarray(ct.F, dtype=np.float64),
            np.asarray(ct.G, dtype=np.float64),
            np.asarray(ct.N, dtype=np.float64),
        ))
        r_lps = (M @ np.asarray(r_img, dtype=np.float64)).tolist()
        u_lps = (M @ np.asarray(u_img, dtype=np.float64)).tolist()
        return {
            "R": utils.lps_to_label(r_lps),
            "L": utils.lps_to_label([-v for v in r_lps]),
            "T": utils.lps_to_label(u_lps),
            "B": utils.lps_to_label([-v for v in u_lps]),
        }

    def _on_extract_bev(self, silent: bool = False):
        if not self.bev_contours:
            if not silent:
                QMessageBox.warning(
                    self,
                    "No Structures",
                    "Load a Structure Set or segmentation in the CT tab first.",
                )
            return

        display = self._ptv_display
        if not display or display not in self.bev_contours:
            if not silent:
                QMessageBox.information(
                    self,
                    "No Target (PTV)",
                    "Select a Target (PTV) in the CT tab (Structures, Target PTV) first.",
                )
            return

        try:
            r_img, u_img, image_origin, proj_axis_ijk = self._bev_projection_axes()
        except RuntimeError as exc:
            if not silent:
                QMessageBox.warning(self, "No CT Loaded", str(exc))
            else:
                self.summary_label.setText(str(exc))
            return

        payload = self.bev_contours[display]
        roi_name = payload["roi_name"]
        origin = np.asarray(image_origin, dtype=np.float64)

        if "vtk_mask" in payload:
            loops_3d = self._cached_mask_contour(
                display, payload["vtk_mask"], proj_axis_ijk
            )
            pts_3d = [pt for lp in loops_3d for pt in lp]
            origin_text = f"{len(pts_3d)} contour pts"
        else:
            planes = payload.get("planes")
            pts_3d = max(planes, key=len) if planes else payload.get("points_3d", [])
            loops_3d = [pts_3d] if pts_3d else []
            origin_text = f"{len(pts_3d)} source pts"

        if not pts_3d:
            if not silent:
                QMessageBox.warning(self, "No Contour Data", "Selected Target (PTV) has no usable contour points.")
            else:
                self.summary_label.setText("Selected Target (PTV) contains no contour points.")
            return

        proj_mat = np.column_stack((r_img, u_img))
        offsets = np.asarray(pts_3d, dtype=np.float64) - origin
        proj = offsets @ proj_mat
        roi_cx, roi_cy = float(proj[:, 0].mean()), float(proj[:, 1].mean())
        cax_shift = np.array([roi_cx, roi_cy])
        rel_arr = proj - cax_shift
        relative = [tuple(pt) for pt in rel_arr.tolist()]

        rel_loops: list[list[tuple[float, float]]] = []
        for lp in loops_3d:
            if len(lp) >= 3:
                lp_proj = (np.asarray(lp, dtype=np.float64) - origin) @ proj_mat - cax_shift
                rel_loops.append(_ensure_closed([tuple(pt) for pt in lp_proj.tolist()]))

        dicom_cx, dicom_cy = self._dicom_center_bev(r_img, u_img)
        delta_x = roi_cx - dicom_cx
        delta_z = roi_cy - dicom_cy
        self.last_dicom_shift_mm = (delta_x, -delta_z)

        margin = self.margin_spin.value()
        method = self.simplify_combo.currentText()
        tol = self.tol_spin.value()
        use_hull = self.hull_cb.isChecked()

        source_for_ap = (
            relative
            if use_hull or not rel_loops
            else rel_loops[0][:-1]
        )
        processed, warnings = apply_margin_and_simplify(
            source_for_ap, margin, method, tol, use_hull
        )
        if len(processed) < 3:
            if not silent:
                QMessageBox.warning(
                    self,
                    "Aperture Too Small",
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
        parts = [f"Margin {margin:.2f} mm"]
        if method != "None":
            parts.append(f"{method} ({tol:.2f})")
        if use_hull:
            parts.append("Hull")
        parts.append(f"CAX shift ({_fmt_signed_mm(dx, 1)}, {_fmt_signed_mm(dy, 1)}) mm")
        meta = " · ".join(parts)

        orient_labels = self._bev_orientation_labels(r_img, u_img)
        self.preview.set_bev(
            processed,
            original_points=rel_loops[0] if rel_loops else _ensure_closed(relative),
            meta=meta,
            drr_image=drr_img,
            drr_extent=drr_extent,
            roi_name=roi_name,
            orient_labels=orient_labels,
            original_loops=rel_loops,
        )

        n_uniq = _unique_vertex_count(processed)
        area_mm2 = _polygon_area_mm2(processed)
        warn_txt = ("\n" + "\n".join(f"Note: {w}" for w in warnings)) if warnings else ""
        self.summary_label.setText(
            f"Aperture: {n_uniq} vertices · {area_mm2:.1f} mm² · {origin_text}{warn_txt}"
        )
        self.btn_export.setEnabled(True)
        self.btn_to_mc.setEnabled(True)
        self.app.statusBar().showMessage(
            f"BEV updated for {roi_name} ({n_uniq} vertices, {area_mm2:.1f} mm²)"
        )
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()

    def _on_export_ap(self):
        if not self._require_polygon():
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export TOPAS Aperture",
            self._suggest_filename(),
            "TOPAS aperture (*.ap);;All files (*)",
        )
        if not path:
            return
        try:
            self._write_ap_file(path, self.bev_points)
        except OSError as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not write file:\n{exc}")
            return
        self.app.statusBar().showMessage(f"Exported aperture: {path}")
        QMessageBox.information(
            self, "Aperture Exported", f"Wrote {len(self.bev_points)} points to:\n{path}"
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
            QMessageBox.critical(self, "Export Failed", f"Could not write temporary .ap:\n{exc}")
            return

        if prev_tmp and prev_tmp != self._temp_ap_path and os.path.exists(prev_tmp):
            try:
                os.unlink(prev_tmp)
            except OSError:
                pass

        mc = self.app.mc_panel
        if self.push_cax_cb.isChecked():
            dx_mm, dy_mm = self.last_dicom_shift_mm
            if hasattr(mc, "apply_cax_shift_mm"):
                mc.apply_cax_shift_mm(dx_mm, dy_mm, expand=True)
            else:
                if hasattr(mc, "_apply_pos_cb"):
                    mc._apply_pos_cb.setChecked(True)
                mc._trans_x_spin.setValue(dx_mm / 10.0)
                mc._trans_y_spin.setValue(dy_mm / 10.0)

        try:
            mc.set_aperture_file(self._temp_ap_path, silent=True)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Monte Carlo Error",
                f"Failed to send aperture to Monte Carlo:\n{exc}",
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
    # Orientation / cached radiograph DRR helpers
    # ------------------------------------------------------------------

    def _bev_projection_axes(self):
        """Return ``(r_img, u_img, image_origin, proj_axis_ijk)`` in image space."""
        axes = _projection_axes_for_ct(self.app.ct_panel)
        if axes is None:
            raise RuntimeError(
                "No CT loaded. Load a CT volume in the CT tab first."
            )
        return axes

    def _dicom_center_bev(self, r_img, u_img):
        return _dicom_center_for_ct(self.app.ct_panel, r_img, u_img)

    def _compute_drr(self, r_img, u_img, proj_axis_ijk, cax_x, cax_y):
        """Cached planar radiograph DRR (ray-sum attenuation + bone emphasis)."""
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

            # Physical linear attenuation ray-sum (mu/mu_water = 1 + HU/1000) + bone emphasis
            hu_clamped = np.maximum(vol, -1000)
            ray_sum = (hu_clamped.mean(axis=np_axis, dtype=np.float32) + 1000.0) * 1e-3

            bone_excess = np.maximum(vol, 170) - 170
            bone_mean = bone_excess.mean(axis=np_axis, dtype=np.float32)
            bone_mip = bone_excess.max(axis=np_axis).astype(np.float32, copy=False)

            fg = ray_sum > 0.025
            has_fg = int(np.count_nonzero(fg)) >= 16
            sample_soft = ray_sum[fg] if has_fg else ray_sum.ravel()
            s_lo, s_hi = np.percentile(sample_soft, [2.0, 99.6])
            if s_hi <= s_lo:
                s_hi = s_lo + 1e-3
            soft_norm = np.clip((ray_sum - float(s_lo)) / float(s_hi - s_lo), 0.0, 1.0)
            soft_comp = np.log1p(2.4 * soft_norm) / math.log1p(2.4)

            bm_ref = float(np.percentile(bone_mean[fg] if has_fg else bone_mean, 99.7))
            bx_ref = float(np.percentile(bone_mip[fg] if has_fg else bone_mip, 99.8))
            bone_norm = 0.0
            if bm_ref > 1e-6 or bx_ref > 1e-6:
                b_mean_n = np.clip(bone_mean / max(bm_ref, 1e-6), 0.0, 1.1)
                b_mip_n = np.clip(bone_mip / max(bx_ref, 1e-6), 0.0, 1.1)
                bone_norm = 0.65 * b_mean_n + 0.35 * b_mip_n

            blended = 0.56 * soft_comp + 0.44 * bone_norm
            b_sample = blended[fg] if has_fg else blended.ravel()
            b_lo, b_hi = np.percentile(b_sample, [1.5, 99.85])
            if b_hi <= b_lo:
                b_hi = b_lo + 1e-3
            norm_img = np.clip((blended - float(b_lo)) / float(b_hi - b_lo), 0.0, 1.0)
            if has_fg and np.any(~fg):
                norm_img = np.where(fg, 0.05 + 0.85 * norm_img, 0.0)
            gray = (norm_img * 255.0).astype(np.uint8)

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
                self, "No Aperture", "Extract a Beam's Eye View (BEV) aperture first."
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
