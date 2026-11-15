"""FLASH TPS — centralized HiDPI clinical vector icon engine and theme binder.

Renders crisp geometric ``1.5 px`` stroke icons onto ``@2x`` HiDPI ``QPixmap``
surfaces via ``QPainter`` antialiasing, populating both ``QIcon.Normal`` (full
ink) and ``QIcon.Disabled`` (``38%`` alpha) modes and caching ``QIcon`` objects
by ``(icon_name, hex_color, logical_size)``.

``apply_window_icons(window)`` wires icons across the top-bar theme toggle,
``File`` and ``View`` menu actions, Home action bar, CT toolbar, and panel
sidebars without modifying panel modules or altering any button label text.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QMainWindow, QPushButton, QToolButton, QWidget

import theme

DISABLED_ALPHA = 0.38
PRIMARY_ICON_HEX = "#ffffff"
STOP_ICON_HEX = "#ef4444"

THEME_ICON_SIZE = 13
TOOLBAR_ICON_SIZE = 13
SIDEBAR_ICON_SIZE = 14
SECTION_ICON_SIZE = 14
HOME_ICON_SIZE = 15
MENU_ICON_SIZE = 16
TAB_ICON_SIZE = 16
TOPBAR_LOGO_SIZE = 22
HOME_LOGO_SIZE = 52

_ICON_PNG_PATH = Path(__file__).resolve().parent / "icon.png"

_ICON_CACHE: dict[tuple[str, str, int], QIcon] = {}
_LOGO_CROPPED_IMAGE: QImage | None = None
_LOGO_PIXMAP_CACHE: dict[int, QPixmap] = {}
_APP_ICON_CACHE: QIcon | None = None


# ---------------------------------------------------------------------------
# Vector glyph primitives (canonical 16 x 16 logical grid, 1.5 px stroke)
# ---------------------------------------------------------------------------


def _dot(p: QPainter, col: QColor, cx: float, cy: float, r: float = 1.05) -> None:
    """Draw a crisp filled center point while preserving the active stroke pen."""
    pen = p.pen()
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(col))
    p.drawEllipse(QPointF(cx, cy), r, r)
    p.setBrush(Qt.NoBrush)
    p.setPen(pen)


def _glyph_save(p: QPainter, _col: QColor) -> None:
    body = QPainterPath()
    body.moveTo(3.4, 2.5)
    body.lineTo(10.8, 2.5)
    body.lineTo(13.5, 5.2)
    body.lineTo(13.5, 12.6)
    body.quadTo(13.5, 13.5, 12.6, 13.5)
    body.lineTo(3.4, 13.5)
    body.quadTo(2.5, 13.5, 2.5, 12.6)
    body.lineTo(2.5, 3.4)
    body.quadTo(2.5, 2.5, 3.4, 2.5)
    p.drawPath(body)

    shutter = QPainterPath()
    shutter.moveTo(5.2, 2.6)
    shutter.lineTo(5.2, 5.8)
    shutter.lineTo(10.1, 5.8)
    shutter.lineTo(10.1, 2.8)
    p.drawPath(shutter)

    label = QPainterPath()
    label.moveTo(4.8, 13.4)
    label.lineTo(4.8, 9.3)
    label.lineTo(11.2, 9.3)
    label.lineTo(11.2, 13.4)
    p.drawPath(label)


def _glyph_folder_open(p: QPainter, _col: QColor) -> None:
    back = QPainterPath()
    back.moveTo(2.3, 12.8)
    back.lineTo(2.3, 4.0)
    back.lineTo(6.0, 4.0)
    back.lineTo(7.4, 5.5)
    back.lineTo(12.6, 5.5)
    back.lineTo(12.6, 7.8)
    p.drawPath(back)

    flap = QPolygonF([
        QPointF(2.3, 12.8),
        QPointF(4.1, 8.0),
        QPointF(13.9, 8.0),
        QPointF(12.2, 12.8),
    ])
    p.drawPolygon(flap)


def _glyph_upload(p: QPainter, _col: QColor) -> None:
    p.drawLine(QPointF(3.0, 13.3), QPointF(13.0, 13.3))
    p.drawLine(QPointF(8.0, 10.6), QPointF(8.0, 2.8))
    p.drawPolyline(QPolygonF([
        QPointF(5.1, 5.7),
        QPointF(8.0, 2.8),
        QPointF(10.9, 5.7),
    ]))


def _glyph_import_file(p: QPainter, _col: QColor) -> None:
    doc = QPainterPath()
    doc.moveTo(6.4, 2.4)
    doc.lineTo(10.5, 2.4)
    doc.lineTo(13.3, 5.2)
    doc.lineTo(13.3, 13.6)
    doc.lineTo(6.4, 13.6)
    p.drawPath(doc)
    p.drawPolyline(QPolygonF([
        QPointF(10.5, 2.4),
        QPointF(10.5, 5.2),
        QPointF(13.3, 5.2),
    ]))
    p.drawLine(QPointF(2.3, 8.8), QPointF(9.2, 8.8))
    p.drawPolyline(QPolygonF([
        QPointF(6.8, 6.4),
        QPointF(9.2, 8.8),
        QPointF(6.8, 11.2),
    ]))


def _glyph_export(p: QPainter, _col: QColor) -> None:
    p.drawPolyline(QPolygonF([
        QPointF(2.6, 9.8),
        QPointF(2.6, 13.3),
        QPointF(13.4, 13.3),
        QPointF(13.4, 9.8),
    ]))
    p.drawLine(QPointF(8.0, 10.2), QPointF(8.0, 2.6))
    p.drawPolyline(QPolygonF([
        QPointF(5.2, 5.4),
        QPointF(8.0, 2.6),
        QPointF(10.8, 5.4),
    ]))


def _glyph_pdf(p: QPainter, _col: QColor) -> None:
    doc = QPolygonF([
        QPointF(3.2, 2.3),
        QPointF(9.8, 2.3),
        QPointF(12.8, 5.3),
        QPointF(12.8, 13.7),
        QPointF(3.2, 13.7),
    ])
    p.drawPolygon(doc)
    p.drawPolyline(QPolygonF([
        QPointF(9.8, 2.3),
        QPointF(9.8, 5.3),
        QPointF(12.8, 5.3),
    ]))
    p.drawLine(QPointF(5.4, 8.6), QPointF(10.6, 8.6))
    p.drawLine(QPointF(5.4, 11.1), QPointF(9.2, 11.1))


def _glyph_csv(p: QPainter, _col: QColor) -> None:
    p.drawRoundedRect(QRectF(2.4, 2.8, 11.2, 10.4), 1.5, 1.5)
    p.drawLine(QPointF(2.4, 6.3), QPointF(13.6, 6.3))
    p.drawLine(QPointF(2.4, 9.8), QPointF(13.6, 9.8))
    p.drawLine(QPointF(7.4, 6.3), QPointF(7.4, 13.2))


def _glyph_edit(p: QPainter, _col: QColor) -> None:
    box = QPainterPath()
    box.moveTo(8.4, 3.2)
    box.lineTo(3.6, 3.2)
    box.quadTo(2.6, 3.2, 2.6, 4.2)
    box.lineTo(2.6, 12.4)
    box.quadTo(2.6, 13.4, 3.6, 13.4)
    box.lineTo(11.8, 13.4)
    box.quadTo(12.8, 13.4, 12.8, 12.4)
    box.lineTo(12.8, 7.6)
    p.drawPath(box)

    pen = QPolygonF([
        QPointF(12.0, 2.4),
        QPointF(13.6, 4.0),
        QPointF(8.2, 9.4),
        QPointF(6.2, 9.8),
        QPointF(6.6, 7.8),
    ])
    p.drawPolygon(pen)


def _glyph_ct(p: QPainter, _col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 8.0), 5.5, 5.5)
    p.drawEllipse(QPointF(8.0, 8.0), 2.3, 2.3)
    p.drawLine(QPointF(8.0, 2.5), QPointF(8.0, 4.0))
    p.drawLine(QPointF(8.0, 12.0), QPointF(8.0, 13.5))
    p.drawLine(QPointF(2.5, 8.0), QPointF(4.0, 8.0))
    p.drawLine(QPointF(12.0, 8.0), QPointF(13.5, 8.0))


def _glyph_structures(p: QPainter, _col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 8.0), 5.6, 4.8)
    p.drawEllipse(QPointF(9.1, 7.8), 2.2, 2.2)
    p.drawEllipse(QPointF(5.2, 8.4), 1.2, 1.2)


def _glyph_contours(p: QPainter, _col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 8.2), 5.7, 4.7)
    p.drawEllipse(QPointF(5.7, 8.1), 1.65, 2.25)
    p.drawEllipse(QPointF(10.3, 8.1), 1.65, 2.25)


def _glyph_dose(p: QPainter, col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 8.0), 5.5, 5.5)
    p.drawEllipse(QPointF(8.0, 8.0), 3.1, 3.1)
    _dot(p, col, 8.0, 8.0, 1.05)


def _glyph_film(p: QPainter, col: QColor) -> None:
    p.drawRoundedRect(QRectF(2.5, 2.8, 11.0, 10.4), 1.3, 1.3)
    p.drawPolyline(QPolygonF([QPointF(4.4, 6.0), QPointF(4.4, 4.6), QPointF(5.8, 4.6)]))
    p.drawPolyline(QPolygonF([QPointF(10.2, 4.6), QPointF(11.6, 4.6), QPointF(11.6, 6.0)]))
    p.drawPolyline(QPolygonF([QPointF(4.4, 10.0), QPointF(4.4, 11.4), QPointF(5.8, 11.4)]))
    p.drawPolyline(QPolygonF([QPointF(10.2, 11.4), QPointF(11.6, 11.4), QPointF(11.6, 10.0)]))
    _dot(p, col, 8.0, 8.0, 0.95)


def _glyph_gamma(p: QPainter, _col: QColor) -> None:
    gam = QPainterPath()
    gam.moveTo(3.2, 4.4)
    gam.cubicTo(4.8, 4.4, 6.1, 7.2, 6.8, 10.0)
    gam.cubicTo(7.3, 11.8, 7.0, 13.4, 6.3, 13.4)
    gam.cubicTo(5.6, 13.4, 5.6, 11.6, 6.6, 9.8)
    gam.cubicTo(7.7, 7.8, 9.2, 5.6, 10.2, 4.2)
    p.drawPath(gam)
    p.drawPolyline(QPolygonF([
        QPointF(10.4, 9.6),
        QPointF(11.6, 10.9),
        QPointF(13.8, 8.2),
    ]))


def _glyph_ruler(p: QPainter, _col: QColor) -> None:
    p.drawRoundedRect(QRectF(2.2, 5.2, 11.6, 5.6), 1.0, 1.0)
    for x, h in ((4.6, 2.7), (6.9, 1.7), (9.1, 2.7), (11.4, 1.7)):
        p.drawLine(QPointF(x, 5.2), QPointF(x, 5.2 + h))


def _glyph_line_profile(p: QPainter, _col: QColor) -> None:
    p.drawPolyline(QPolygonF([
        QPointF(2.4, 2.8),
        QPointF(2.4, 13.3),
        QPointF(13.7, 13.3),
    ]))
    prof = QPainterPath()
    prof.moveTo(3.4, 11.3)
    prof.cubicTo(4.7, 11.3, 5.0, 4.5, 6.3, 4.5)
    prof.lineTo(10.0, 4.5)
    prof.cubicTo(11.3, 4.5, 11.6, 11.3, 13.0, 11.3)
    p.drawPath(prof)


def _glyph_fit(p: QPainter, _col: QColor) -> None:
    p.drawPolyline(QPolygonF([QPointF(2.5, 5.6), QPointF(2.5, 2.5), QPointF(5.6, 2.5)]))
    p.drawPolyline(QPolygonF([QPointF(10.4, 2.5), QPointF(13.5, 2.5), QPointF(13.5, 5.6)]))
    p.drawPolyline(QPolygonF([QPointF(2.5, 10.4), QPointF(2.5, 13.5), QPointF(5.6, 13.5)]))
    p.drawPolyline(QPolygonF([QPointF(10.4, 13.5), QPointF(13.5, 13.5), QPointF(13.5, 10.4)]))


def _glyph_reset(p: QPainter, _col: QColor) -> None:
    rect = QRectF(3.2, 3.2, 9.6, 9.6)
    arc = QPainterPath()
    arc.arcMoveTo(rect, 225.0)
    arc.arcTo(rect, 225.0, 280.0)
    p.drawPath(arc)
    tip_x = 8.0 + 4.8 * math.cos(math.radians(145.0))
    tip_y = 8.0 - 4.8 * math.sin(math.radians(145.0))
    p.drawPolyline(QPolygonF([
        QPointF(3.8, 2.6),
        QPointF(tip_x, tip_y),
        QPointF(6.8, 5.0),
    ]))


def _glyph_pin(p: QPainter, _col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 5.1), 2.5, 2.5)
    p.drawLine(QPointF(8.0, 7.6), QPointF(8.0, 13.2))
    p.drawLine(QPointF(3.6, 13.2), QPointF(12.4, 13.2))


def _glyph_goto(p: QPainter, _col: QColor) -> None:
    p.drawLine(QPointF(12.8, 3.0), QPointF(12.8, 13.0))
    p.drawLine(QPointF(2.5, 8.0), QPointF(10.1, 8.0))
    p.drawPolyline(QPolygonF([
        QPointF(7.2, 5.1),
        QPointF(10.1, 8.0),
        QPointF(7.2, 10.9),
    ]))


def _glyph_draw(p: QPainter, _col: QColor) -> None:
    stylus = QPolygonF([
        QPointF(10.8, 2.6),
        QPointF(13.4, 5.2),
        QPointF(6.2, 12.4),
        QPointF(2.8, 13.2),
        QPointF(3.6, 9.8),
    ])
    p.drawPolygon(stylus)
    p.drawLine(QPointF(9.3, 4.1), QPointF(11.9, 6.7))


def _glyph_undo(p: QPainter, _col: QColor) -> None:
    path = QPainterPath()
    path.moveTo(3.0, 6.2)
    path.lineTo(9.6, 6.2)
    path.arcTo(QRectF(6.4, 6.2, 6.4, 6.4), 90.0, -180.0)
    path.lineTo(5.2, 12.6)
    p.drawPath(path)
    p.drawPolyline(QPolygonF([
        QPointF(5.8, 3.4),
        QPointF(3.0, 6.2),
        QPointF(5.8, 9.0),
    ]))


def _glyph_interpolate(p: QPainter, _col: QColor) -> None:
    top = QPolygonF([
        QPointF(8.0, 2.4),
        QPointF(13.4, 5.0),
        QPointF(8.0, 7.6),
        QPointF(2.6, 5.0),
    ])
    p.drawPolygon(top)
    p.drawPolyline(QPolygonF([QPointF(2.6, 8.2), QPointF(8.0, 10.8), QPointF(13.4, 8.2)]))
    p.drawPolyline(QPolygonF([QPointF(2.6, 11.0), QPointF(8.0, 13.6), QPointF(13.4, 11.0)]))


def _glyph_trash(p: QPainter, _col: QColor) -> None:
    p.drawLine(QPointF(2.8, 4.4), QPointF(13.2, 4.4))
    p.drawPolyline(QPolygonF([
        QPointF(6.0, 4.4),
        QPointF(6.0, 2.7),
        QPointF(10.0, 2.7),
        QPointF(10.0, 4.4),
    ]))
    p.drawPolyline(QPolygonF([
        QPointF(4.1, 4.4),
        QPointF(4.7, 13.3),
        QPointF(11.3, 13.3),
        QPointF(11.9, 4.4),
    ]))
    p.drawLine(QPointF(6.8, 6.9), QPointF(6.8, 11.1))
    p.drawLine(QPointF(9.2, 6.9), QPointF(9.2, 11.1))


def _glyph_clear(p: QPainter, _col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 8.0), 5.4, 5.4)
    p.drawLine(QPointF(5.8, 5.8), QPointF(10.2, 10.2))
    p.drawLine(QPointF(10.2, 5.8), QPointF(5.8, 10.2))


def _glyph_normalize(p: QPainter, col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 8.0), 4.3, 4.3)
    p.drawLine(QPointF(8.0, 2.1), QPointF(8.0, 4.9))
    p.drawLine(QPointF(8.0, 11.1), QPointF(8.0, 13.9))
    p.drawLine(QPointF(2.1, 8.0), QPointF(4.9, 8.0))
    p.drawLine(QPointF(11.1, 8.0), QPointF(13.9, 8.0))
    _dot(p, col, 8.0, 8.0, 1.0)


def _glyph_target(p: QPainter, col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 8.0), 5.1, 5.1)
    p.drawLine(QPointF(8.0, 2.3), QPointF(8.0, 5.1))
    p.drawLine(QPointF(8.0, 10.9), QPointF(8.0, 13.7))
    p.drawLine(QPointF(2.3, 8.0), QPointF(5.1, 8.0))
    p.drawLine(QPointF(10.9, 8.0), QPointF(13.7, 8.0))
    _dot(p, col, 8.0, 8.0, 1.05)


def _glyph_crosshair(p: QPainter, col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 8.0), 4.6, 4.6)
    p.drawLine(QPointF(8.0, 1.8), QPointF(8.0, 5.6))
    p.drawLine(QPointF(8.0, 10.4), QPointF(8.0, 14.2))
    p.drawLine(QPointF(1.8, 8.0), QPointF(5.6, 8.0))
    p.drawLine(QPointF(10.4, 8.0), QPointF(14.2, 8.0))
    _dot(p, col, 8.0, 8.0, 0.95)


def _glyph_aperture(p: QPainter, _col: QColor) -> None:
    p.drawRoundedRect(QRectF(2.3, 2.3, 11.4, 11.4), 2.0, 2.0)
    pts = [
        QPointF(
            8.0 + 3.5 * math.cos(math.radians(60.0 * k)),
            8.0 + 3.5 * math.sin(math.radians(60.0 * k)),
        )
        for k in range(6)
    ]
    p.drawPolygon(QPolygonF(pts))


def _glyph_send(p: QPainter, _col: QColor) -> None:
    p.drawPolyline(QPolygonF([
        QPointF(9.8, 2.8),
        QPointF(13.4, 2.8),
        QPointF(13.4, 13.2),
        QPointF(9.8, 13.2),
    ]))
    p.drawLine(QPointF(2.4, 8.0), QPointF(10.3, 8.0))
    p.drawPolyline(QPolygonF([
        QPointF(7.3, 5.0),
        QPointF(10.3, 8.0),
        QPointF(7.3, 11.0),
    ]))


def _glyph_preview(p: QPainter, _col: QColor) -> None:
    hex_pts = QPolygonF([
        QPointF(8.0, 2.2),
        QPointF(13.1, 5.1),
        QPointF(13.1, 10.9),
        QPointF(8.0, 13.8),
        QPointF(2.9, 10.9),
        QPointF(2.9, 5.1),
    ])
    p.drawPolygon(hex_pts)
    p.drawLine(QPointF(2.9, 5.1), QPointF(8.0, 8.0))
    p.drawLine(QPointF(13.1, 5.1), QPointF(8.0, 8.0))
    p.drawLine(QPointF(8.0, 13.8), QPointF(8.0, 8.0))


def _glyph_play(p: QPainter, _col: QColor) -> None:
    tri = QPolygonF([
        QPointF(4.2, 2.9),
        QPointF(13.1, 8.0),
        QPointF(4.2, 13.1),
    ])
    p.drawPolygon(tri)


def _glyph_stop(p: QPainter, _col: QColor) -> None:
    p.drawRoundedRect(QRectF(3.5, 3.5, 9.0, 9.0), 1.7, 1.7)


def _glyph_refresh(p: QPainter, _col: QColor) -> None:
    rect = QRectF(3.2, 3.2, 9.6, 9.6)
    top = QPainterPath()
    top.arcMoveTo(rect, 160.0)
    top.arcTo(rect, 160.0, -130.0)
    p.drawPath(top)
    tx1 = 8.0 + 4.8 * math.cos(math.radians(30.0))
    ty1 = 8.0 - 4.8 * math.sin(math.radians(30.0))
    p.drawPolyline(QPolygonF([
        QPointF(12.3, 2.9),
        QPointF(tx1, ty1),
        QPointF(9.5, 5.5),
    ]))

    bot = QPainterPath()
    bot.arcMoveTo(rect, 340.0)
    bot.arcTo(rect, 340.0, -130.0)
    p.drawPath(bot)
    tx2 = 8.0 + 4.8 * math.cos(math.radians(210.0))
    ty2 = 8.0 - 4.8 * math.sin(math.radians(210.0))
    p.drawPolyline(QPolygonF([
        QPointF(3.7, 13.1),
        QPointF(tx2, ty2),
        QPointF(6.5, 10.5),
    ]))


def _glyph_compute(p: QPainter, _col: QColor) -> None:
    p.drawPolyline(QPolygonF([
        QPointF(2.0, 8.6),
        QPointF(4.7, 8.6),
        QPointF(6.5, 2.9),
        QPointF(9.2, 13.1),
        QPointF(11.1, 6.2),
        QPointF(12.3, 8.6),
        QPointF(14.0, 8.6),
    ]))


def _glyph_sun(p: QPainter, _col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 8.0), 2.7, 2.7)
    for k in range(8):
        ang = math.radians(45.0 * k)
        c_ang, s_ang = math.cos(ang), math.sin(ang)
        p.drawLine(
            QPointF(8.0 + 4.5 * c_ang, 8.0 + 4.5 * s_ang),
            QPointF(8.0 + 6.1 * c_ang, 8.0 + 6.1 * s_ang),
        )


def _glyph_moon(p: QPainter, _col: QColor) -> None:
    outer = QPainterPath()
    outer.addEllipse(QPointF(8.2, 8.0), 5.0, 5.0)
    cutout = QPainterPath()
    cutout.addEllipse(QPointF(10.8, 5.6), 4.3, 4.3)
    p.drawPath(outer.subtracted(cutout))


def _glyph_home(p: QPainter, _col: QColor) -> None:
    p.drawPolyline(QPolygonF([
        QPointF(2.2, 7.6),
        QPointF(8.0, 2.5),
        QPointF(13.8, 7.6),
    ]))
    p.drawPolyline(QPolygonF([
        QPointF(4.0, 6.3),
        QPointF(4.0, 13.4),
        QPointF(12.0, 13.4),
        QPointF(12.0, 6.3),
    ]))
    p.drawPolyline(QPolygonF([
        QPointF(6.6, 13.4),
        QPointF(6.6, 9.5),
        QPointF(9.4, 9.5),
        QPointF(9.4, 13.4),
    ]))


def _glyph_data(p: QPainter, _col: QColor) -> None:
    p.drawEllipse(QPointF(8.0, 4.3), 5.0, 1.9)
    p.drawLine(QPointF(3.0, 4.3), QPointF(3.0, 11.7))
    p.drawLine(QPointF(13.0, 4.3), QPointF(13.0, 11.7))
    for cy in (8.0, 11.7):
        arc = QPainterPath()
        rect = QRectF(3.0, cy - 1.9, 10.0, 3.8)
        arc.arcMoveTo(rect, 180.0)
        arc.arcTo(rect, 180.0, 180.0)
        p.drawPath(arc)


def _glyph_eye(p: QPainter, col: QColor) -> None:
    lid = QPainterPath()
    lid.moveTo(1.9, 8.0)
    lid.quadTo(8.0, 2.6, 14.1, 8.0)
    lid.quadTo(8.0, 13.4, 1.9, 8.0)
    p.drawPath(lid)
    p.drawEllipse(QPointF(8.0, 8.0), 2.1, 2.1)
    _dot(p, col, 8.0, 8.0, 0.75)


def _glyph_sliders(p: QPainter, _col: QColor) -> None:
    r = 1.45
    for y, kx in ((4.3, 5.8), (8.0, 10.4), (11.7, 6.6)):
        p.drawLine(QPointF(2.4, y), QPointF(kx - r, y))
        p.drawLine(QPointF(kx + r, y), QPointF(13.6, y))
        p.drawEllipse(QPointF(kx, y), r, r)


def _glyph_beam(p: QPainter, _col: QColor) -> None:
    p.drawRoundedRect(QRectF(5.2, 2.2, 5.6, 2.3), 0.8, 0.8)
    p.drawLine(QPointF(6.0, 4.5), QPointF(2.8, 13.3))
    p.drawLine(QPointF(10.0, 4.5), QPointF(13.2, 13.3))
    p.drawLine(QPointF(8.0, 4.5), QPointF(8.0, 11.6))
    p.drawPolyline(QPolygonF([
        QPointF(6.3, 9.9),
        QPointF(8.0, 11.7),
        QPointF(9.7, 9.9),
    ]))
    p.drawLine(QPointF(2.4, 13.4), QPointF(13.6, 13.4))


def _glyph_phase_space(p: QPainter, col: QColor) -> None:
    p.drawLine(QPointF(5.0, 2.5), QPointF(5.0, 13.5))
    for y0, y1 in ((5.2, 3.6), (8.0, 8.0), (10.8, 12.4)):
        _dot(p, col, 2.7, y0, 0.85)
        p.drawLine(QPointF(5.0, y0), QPointF(13.1, y1))
    p.drawPolyline(QPolygonF([QPointF(11.1, 6.4), QPointF(13.2, 8.0), QPointF(11.1, 9.6)]))


def _glyph_chart(p: QPainter, _col: QColor) -> None:
    p.drawPolyline(QPolygonF([
        QPointF(2.5, 2.5),
        QPointF(2.5, 13.5),
        QPointF(13.7, 13.5),
    ]))
    dvh = QPainterPath()
    dvh.moveTo(2.7, 4.2)
    dvh.lineTo(6.9, 4.2)
    dvh.cubicTo(9.2, 4.2, 9.0, 12.1, 13.1, 12.2)
    p.drawPath(dvh)


def _glyph_trim(p: QPainter, _col: QColor) -> None:
    p.drawPolyline(QPolygonF([
        QPointF(4.6, 2.2),
        QPointF(4.6, 11.4),
        QPointF(13.8, 11.4),
    ]))
    p.drawPolyline(QPolygonF([
        QPointF(2.2, 4.6),
        QPointF(11.4, 4.6),
        QPointF(11.4, 13.8),
    ]))


def _glyph_orientation(p: QPainter, _col: QColor) -> None:
    ox, oy = 4.6, 11.4
    p.drawLine(QPointF(ox, oy), QPointF(ox, 2.7))
    p.drawPolyline(QPolygonF([QPointF(3.1, 4.4), QPointF(ox, 2.6), QPointF(6.1, 4.4)]))
    p.drawLine(QPointF(ox, oy), QPointF(13.3, oy))
    p.drawPolyline(QPolygonF([QPointF(11.6, 9.9), QPointF(13.4, oy), QPointF(11.6, 12.9)]))
    p.drawLine(QPointF(ox, oy), QPointF(10.2, 5.8))
    p.drawPolyline(QPolygonF([QPointF(8.1, 5.8), QPointF(10.3, 5.7), QPointF(10.2, 7.9)]))


def _glyph_polygon(p: QPainter, col: QColor) -> None:
    pts = [
        QPointF(4.2, 3.4),
        QPointF(11.6, 2.9),
        QPointF(13.4, 8.6),
        QPointF(9.2, 13.2),
        QPointF(3.0, 10.6),
    ]
    p.drawPolygon(QPolygonF(pts))
    for pt in pts:
        _dot(p, col, pt.x(), pt.y(), 0.95)


_GLYPHS: dict[str, Callable[[QPainter, QColor], None]] = {
    # Navigation & Sections
    "home": _glyph_home,
    "data": _glyph_data,
    "eye": _glyph_eye,
    "view": _glyph_eye,
    "sliders": _glyph_sliders,
    "more": _glyph_sliders,
    "beam": _glyph_beam,
    "monte_carlo": _glyph_beam,
    "phase_space": _glyph_phase_space,
    "chart": _glyph_chart,
    "dvh": _glyph_chart,
    "trim": _glyph_trim,
    "orientation": _glyph_orientation,
    "polygon": _glyph_polygon,
    # Study & File I/O
    "save": _glyph_save,
    "folder": _glyph_folder_open,
    "folder_open": _glyph_folder_open,
    "upload": _glyph_upload,
    "import_file": _glyph_import_file,
    "export": _glyph_export,
    "pdf": _glyph_pdf,
    "csv": _glyph_csv,
    "edit": _glyph_edit,
    # Imaging & TPS Anatomy
    "ct": _glyph_ct,
    "structures": _glyph_structures,
    "contours": _glyph_contours,
    "dose": _glyph_dose,
    "film": _glyph_film,
    "gamma": _glyph_gamma,
    "ruler": _glyph_ruler,
    "line_profile": _glyph_line_profile,
    "fit": _glyph_fit,
    "reset": _glyph_reset,
    "pin": _glyph_pin,
    "goto": _glyph_goto,
    # Contouring & Normalization
    "draw": _glyph_draw,
    "undo": _glyph_undo,
    "interpolate": _glyph_interpolate,
    "trash": _glyph_trash,
    "clear": _glyph_clear,
    "normalize": _glyph_normalize,
    "target": _glyph_target,
    "crosshair": _glyph_crosshair,
    # Collimator, Monte Carlo, DVH & Theme
    "aperture": _glyph_aperture,
    "send": _glyph_send,
    "preview": _glyph_preview,
    "play": _glyph_play,
    "stop": _glyph_stop,
    "refresh": _glyph_refresh,
    "compute": _glyph_compute,
    "pulse": _glyph_compute,
    "sun": _glyph_sun,
    "moon": _glyph_moon,
}

ICON_NAMES: tuple[str, ...] = tuple(_GLYPHS.keys())


# ---------------------------------------------------------------------------
# Brand emblem (icon.png) — exterior-transparent, interior-bolt-preserved
# ---------------------------------------------------------------------------


def _prepare_logo_rgba(rgba: np.ndarray) -> np.ndarray:
    """Return tightly cropped square ``RGBA8888`` emblem with transparent exterior.

    If the source image has an opaque white square background connected to the
    4 borders, a border-seeded flood fill removes only exterior background white
    pixels (with soft edge feathering on the outer contour boundary) while
    preserving interior white pixels of the diagonal FLASH lightning bolt.
    """
    out = np.array(rgba, dtype=np.uint8, copy=True)
    h, w, _ = out.shape
    r, g, b, a = out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]

    border_white = (a > 0) & (r > 245) & (g > 245) & (b > 245)
    has_opaque_border = bool(
        np.any(border_white[0, :])
        or np.any(border_white[-1, :])
        or np.any(border_white[:, 0])
        or np.any(border_white[:, -1])
    )

    if has_opaque_border:
        max_c = np.maximum(np.maximum(r, g), b).astype(np.int16)
        min_c = np.minimum(np.minimum(r, g), b).astype(np.int16)
        colored = (a > 32) & ((max_c - min_c) > 25)

        inside_ring = np.zeros((h, w), dtype=bool)
        if np.any(colored):
            xs_grid = np.arange(w)[None, :]
            ys_grid = np.arange(h)[:, None]
            row_has = np.any(colored, axis=1)
            col_has = np.any(colored, axis=0)
            row_min = np.where(row_has, np.argmax(colored, axis=1), w)
            row_max = np.where(row_has, w - 1 - np.argmax(colored[:, ::-1], axis=1), -1)
            col_min = np.where(col_has, np.argmax(colored, axis=0), h)
            col_max = np.where(col_has, h - 1 - np.argmax(colored[::-1, :], axis=0), -1)
            inside_ring = (
                (xs_grid > row_min[:, None])
                & (xs_grid < row_max[:, None])
                & (ys_grid > col_min[None, :])
                & (ys_grid < col_max[None, :])
            )

        walkable = border_white & (~inside_ring)
        visited = np.zeros((h, w), dtype=bool)
        q: deque[tuple[int, int]] = deque()
        for x in range(w):
            for y in (0, h - 1):
                if walkable[y, x] and not visited[y, x]:
                    visited[y, x] = True
                    q.append((y, x))
        for y in range(1, h - 1):
            for x in (0, w - 1):
                if walkable[y, x] and not visited[y, x]:
                    visited[y, x] = True
                    q.append((y, x))

        while q:
            cy, cx = q.popleft()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and walkable[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))

        out[visited, 3] = 0

        # Soft 1-px antialiasing feather along the outer contour boundary
        dilated = np.zeros((h, w), dtype=bool)
        dilated[1:, :] |= visited[:-1, :]
        dilated[:-1, :] |= visited[1:, :]
        dilated[:, 1:] |= visited[:, :-1]
        dilated[:, :-1] |= visited[:, 1:]
        fringe = dilated & (~visited) & (~inside_ring) & (min_c > 220)
        if np.any(fringe):
            fade = np.clip((255.0 - min_c[fringe].astype(np.float32)) / 35.0, 0.0, 1.0)
            out[fringe, 3] = np.round(out[fringe, 3].astype(np.float32) * fade).astype(np.uint8)

    ys, xs = np.where(out[:, :, 3] > 4)
    if len(ys) == 0:
        return out

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    span = max(bh, bw)
    pad = max(2, round(span * 0.03))
    side = span + 2 * pad

    canvas = np.zeros((side, side, 4), dtype=np.uint8)
    dy = (side - bh) // 2
    dx = (side - bw) // 2
    canvas[dy : dy + bh, dx : dx + bw] = out[y0:y1, x0:x1]
    return canvas


def _get_cropped_logo_qimage() -> QImage:
    global _LOGO_CROPPED_IMAGE
    if _LOGO_CROPPED_IMAGE is not None:
        return _LOGO_CROPPED_IMAGE

    src = QImage(str(_ICON_PNG_PATH))
    if src.isNull():
        fallback = QImage(64, 64, QImage.Format_RGBA8888)
        fallback.fill(Qt.transparent)
        _LOGO_CROPPED_IMAGE = fallback
        return _LOGO_CROPPED_IMAGE

    rgba_img = src.convertToFormat(QImage.Format_RGBA8888)
    arr = np.frombuffer(rgba_img.constBits(), dtype=np.uint8).reshape(
        rgba_img.height(), rgba_img.width(), 4
    )
    cropped = _prepare_logo_rgba(arr)
    side = cropped.shape[0]
    qimg = QImage(cropped.data, side, side, side * 4, QImage.Format_RGBA8888).copy()
    _LOGO_CROPPED_IMAGE = qimg
    return _LOGO_CROPPED_IMAGE


def get_app_logo_pixmap(size: int = HOME_LOGO_SIZE) -> QPixmap:
    """Return a cached ``@2x`` HiDPI ``QPixmap`` of the FLASH brand emblem."""
    logical = max(12, int(size))
    cached = _LOGO_PIXMAP_CACHE.get(logical)
    if cached is not None:
        return cached

    px = logical * 2
    qimg = _get_cropped_logo_qimage()
    while qimg.width() > px * 2:
        half = max(px, qimg.width() // 2)
        qimg = qimg.scaled(half, half, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    if qimg.width() != px or qimg.height() != px:
        qimg = qimg.scaled(px, px, Qt.KeepAspectRatio, Qt.SmoothTransformation)

    pix = QPixmap.fromImage(qimg)
    pix.setDevicePixelRatio(2.0)
    _LOGO_PIXMAP_CACHE[logical] = pix
    return pix


def get_app_icon() -> QIcon:
    """Return a multi-resolution ``QIcon`` for window and Dock branding."""
    global _APP_ICON_CACHE
    if _APP_ICON_CACHE is not None:
        return _APP_ICON_CACHE

    ico = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        ico.addPixmap(get_app_logo_pixmap(sz))
    _APP_ICON_CACHE = ico
    return ico


# ---------------------------------------------------------------------------
# HiDPI QPixmap / QIcon rendering & caching
# ---------------------------------------------------------------------------


def _canonical_hex(color: str | None) -> str:
    raw = color if color else theme.current_colors()["text"]
    qc = QColor(raw)
    return qc.name().lower() if qc.isValid() else "#e6e9ef"


def render_icon_pixmap(
    icon_name: str,
    hex_color: str,
    logical_size: int = 16,
    alpha: float = 1.0,
) -> QPixmap:
    """Render ``icon_name`` onto a ``@2x`` HiDPI ``QPixmap`` of ``logical_size``."""
    drawer = _GLYPHS.get(icon_name)
    if drawer is None:
        raise KeyError(f"Unknown clinical icon glyph: {icon_name!r}")

    size = max(8, int(logical_size))
    px = size * 2
    pix = QPixmap(px, px)
    pix.setDevicePixelRatio(2.0)
    pix.fill(Qt.transparent)

    col = QColor(_canonical_hex(hex_color))
    clamped_alpha = max(0.0, min(1.0, float(alpha)))

    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.scale(size / 16.0, size / 16.0)
    pen = QPen(col, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)
    drawer(painter, col)
    if clamped_alpha < 0.999:
        painter.setCompositionMode(QPainter.CompositionMode_DestinationIn)
        painter.fillRect(
            QRectF(0.0, 0.0, 16.0, 16.0),
            QColor(0, 0, 0, round(255 * clamped_alpha)),
        )
    painter.end()
    return pix


def get_icon(
    icon_name: str,
    color: str | None = None,
    logical_size: int = 16,
) -> QIcon:
    """Return a cached ``QIcon`` with ``Normal`` and ``Disabled`` (38% alpha) states."""
    if icon_name not in _GLYPHS:
        raise KeyError(f"Unknown clinical icon glyph: {icon_name!r}")
    hex_color = _canonical_hex(color)
    size = max(8, int(logical_size))
    key = (icon_name, hex_color, size)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached

    normal_pix = render_icon_pixmap(icon_name, hex_color, size, alpha=1.0)
    disabled_pix = render_icon_pixmap(icon_name, hex_color, size, alpha=DISABLED_ALPHA)

    ico = QIcon()
    for state in (QIcon.Off, QIcon.On):
        ico.addPixmap(normal_pix, QIcon.Normal, state)
        ico.addPixmap(normal_pix, QIcon.Active, state)
        ico.addPixmap(normal_pix, QIcon.Selected, state)
        ico.addPixmap(disabled_pix, QIcon.Disabled, state)

    _ICON_CACHE[key] = ico
    return ico


def clear_icon_cache() -> None:
    """Clear the vector ``QIcon`` and brand logo caches."""
    global _LOGO_CROPPED_IMAGE, _APP_ICON_CACHE
    _ICON_CACHE.clear()
    _LOGO_PIXMAP_CACHE.clear()
    _LOGO_CROPPED_IMAGE = None
    _APP_ICON_CACHE = None


# ---------------------------------------------------------------------------
# Centralized tab, section-header, button, menu, and theme-toggle wiring
# ---------------------------------------------------------------------------

TAB_ICON_MAP: dict[str, str] = {
    "home": "home",
    "ct": "ct",
    "cc": "aperture",
    "mc": "beam",
    "dvh": "chart",
    "seg": "contours",
    "Home": "home",
    "CT": "ct",
    "Collimator": "aperture",
    "Monte Carlo": "beam",
    "DVH": "chart",
    "Segmentation": "contours",
}

SECTION_ICON_MAP: dict[str, str] = {
    # CT panel
    "Data": "data",
    "View": "eye",
    "Structures": "structures",
    "Dose": "dose",
    "More": "sliders",
    "RCF Film Overlay": "film",
    "Trim Contours": "trim",
    "Orientation": "orientation",
    "Export": "export",
    # Collimator panel
    "Target (PTV)": "target",
    "Target & Geometry": "target",
    "Aperture": "aperture",
    "Polygon Simplification": "polygon",
    "Central Axis (CAX)": "crosshair",
    "Portal View": "eye",
    "Export & Handoff": "send",
    # Monte Carlo panel
    "Beam Source": "beam",
    "Phase Space": "phase_space",
    "Patient Alignment": "crosshair",
    "Geometry Preview": "preview",
    "Simulation": "play",
    # DVH & Extension panels
    "Display": "eye",
    "Dose Rate (DRVH)": "pulse",
    "Radiobiology": "dose",
    "FLASH Model": "dose",
    # Auto-Segmentation extension panel
    "Model": "data",
    "Preprocessing": "sliders",
    "CPU & Patch Inference": "compute",
    "CPU Patch Inference": "compute",
    "Postprocessing": "polygon",
    "Import & Export": "send",
    "Import Export": "send",
}

BUTTON_ICON_MAP: dict[str, str] = {
    # Study & Home / Data I/O
    "Save Study": "save",
    "Save Study As…": "save",
    "Open Study…": "folder_open",
    "Set Studies Folder…": "folder_open",
    "Load CT…": "ct",
    "Load Structure Set…": "structures",
    "Load Segmentation…": "import_file",
    "Load RT Dose…": "dose",
    "Export CT (NIfTI)…": "export",
    "Export CT (DICOM)…": "export",
    # CT View & Toolbar
    "Fit": "fit",
    "Line Profile": "line_profile",
    "Reset Window/Level": "reset",
    "Toggle Rulers (mm)": "ruler",
    "Toggle Rulers": "ruler",
    # Contouring & Structures
    "Draw Contour": "draw",
    "Start Drawing": "draw",
    "Stop Drawing": "draw",
    "Undo": "undo",
    "Clear Slice": "clear",
    "Interpolate Slices": "interpolate",
    "Export Mask (NIfTI)…": "export",
    "Export Structure Set…": "export",
    # Normalization
    "Place Reference Point": "target",
    "Click MPR View": "target",
    "Normalize": "normalize",
    # RCF Film & Gamma
    "Load Film Image…": "film",
    "Gamma Analysis…": "gamma",
    "Pin to Current Slice": "pin",
    "Go to Film Slice": "goto",
    "Reset": "reset",
    "Clear": "trash",
    # Collimator
    "Update BEV": "aperture",
    "Export Aperture (.ap)…": "export",
    "Send to Monte Carlo": "send",
    # Monte Carlo
    "Load Template…": "import_file",
    "Use Default Template": "refresh",
    "Load Parameter File…": "import_file",
    "Open in Editor": "edit",
    "Load Phase Space…": "upload",
    "Load Aperture…": "aperture",
    "Sync from Target (PTV)": "crosshair",
    "Output Folder…": "folder",
    "Open Output Folder": "folder",
    "Preview Geometry (Qt)": "preview",
    "Run Simulation": "play",
    "Stop": "stop",
    "Inspect Run File…": "edit",
    "Load Dose Output…": "dose",
    "Load into CT & DVH": "dose",
    "Load into CT DVH": "dose",
    "Clear Console": "clear",
    # DVH & Dialogs
    "Refresh": "refresh",
    "Recompute": "refresh",
    "Compute DRVH": "compute",
    "Export CSV…": "csv",
    "Export PDF…": "pdf",
    "Export DRVH CSV…": "csv",
    # Auto-Segmentation
    "Run Segmentation": "play",
    "Load Model…": "folder_open",
    "Load Labels…": "csv",
    "Mouse Organ Preset": "contours",
    "Re-apply Postprocessing": "refresh",
    "Import to CT & DVH": "send",
    "Import to CT DVH": "send",
}

MENU_ICON_MAP: dict[str, str] = {
    "Load CT…": "ct",
    "Load Structure Set…": "structures",
    "Load Segmentation…": "import_file",
    "Load RT Dose…": "dose",
    "Export CT (NIfTI)…": "export",
    "Export CT (DICOM)…": "export",
    "Open Study…": "folder_open",
    "Save Study": "save",
    "Save Study As…": "save",
    "Set Studies Folder…": "folder_open",
    "Reset Window/Level": "reset",
    "Toggle Rulers": "ruler",
    "Extensions": "sliders",
}

_SKIP_OBJECT_NAMES = frozenset({"compactButton", "recentItem"})
_SKIP_LABELS = frozenset({
    "+",
    "−",
    "-",
    "Flip X",
    "Flip Y",
    "Flip Z",
    "Select…",
    "Folder…",
    "New…",
    "Soft Tissue",
    "Lung",
    "Bone",
    "Brain",
})


def _normalize_label(text: str) -> str:
    return " ".join((text or "").replace("&", "").split())


def _has_ancestor_named(widget: QWidget, object_name: str) -> bool:
    cur = widget.parentWidget()
    while cur is not None:
        if cur.objectName() == object_name:
            return True
        cur = cur.parentWidget()
    return False


def _should_skip_button(btn: QPushButton, label: str) -> bool:
    if not label or label in _SKIP_LABELS:
        return True
    if btn.objectName() in _SKIP_OBJECT_NAMES:
        return True
    if 0 < btn.maximumWidth() <= 100:
        return True
    return False


def _resolve_button_size(btn: QPushButton) -> int:
    if _has_ancestor_named(btn, "homeActionBar"):
        return HOME_ICON_SIZE
    if _has_ancestor_named(btn, "ctToolbar"):
        return TOOLBAR_ICON_SIZE
    return SIDEBAR_ICON_SIZE


def _resolve_button_color(btn: QPushButton, label: str, colors: dict) -> str:
    if btn.objectName() == "primaryButton":
        return PRIMARY_ICON_HEX
    if btn.isCheckable() and btn.isChecked():
        return PRIMARY_ICON_HEX
    if label == "Stop" or btn.objectName() == "dangerButton":
        return STOP_ICON_HEX
    return colors["text"]


def apply_button_icon(btn: QPushButton, colors: dict | None = None) -> bool:
    """Apply the matching theme-aware clinical icon to ``btn`` if eligible."""
    label = _normalize_label(btn.text())
    if _should_skip_button(btn, label):
        return False
    icon_name = BUTTON_ICON_MAP.get(label)
    if icon_name is None:
        return False

    c = colors if colors is not None else theme.current_colors()
    hex_col = _resolve_button_color(btn, label, c)
    size = _resolve_button_size(btn)

    btn.setIcon(get_icon(icon_name, hex_col, size))
    btn.setIconSize(QSize(size, size))
    btn.setProperty("_icon_name", icon_name)
    btn.setProperty("_icon_color", _canonical_hex(hex_col))

    if btn.isCheckable() and not btn.property("_ui_icon_toggled_hooked"):
        btn.setProperty("_ui_icon_toggled_hooked", True)
        btn.toggled.connect(lambda _checked, b=btn: apply_button_icon(b))
    return True


def _extract_section_title(btn: QToolButton) -> str:
    prop = btn.property("_section_title")
    if isinstance(prop, str) and prop.strip():
        return prop.strip()
    raw = (btn.text() or "").strip()
    if raw and raw[0] in ("▾", "▸"):
        raw = raw[1:].strip()
    return raw


def apply_section_header_icon(btn: QToolButton | None, colors: dict | None = None) -> bool:
    """Apply a theme-aware ``14x14`` clinical icon to ``QToolButton#sectionHeader``."""
    if btn is None:
        return False
    title = _extract_section_title(btn)
    if not title:
        return False
    icon_name = SECTION_ICON_MAP.get(title, "sliders")
    c = colors if colors is not None else theme.current_colors()
    hex_col = _canonical_hex(c["text"])

    btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    btn.setIconSize(QSize(SECTION_ICON_SIZE, SECTION_ICON_SIZE))
    btn.setIcon(get_icon(icon_name, hex_col, SECTION_ICON_SIZE))
    btn.setProperty("_icon_name", icon_name)
    btn.setProperty("_icon_color", hex_col)
    return True


def apply_tab_icons(window: QMainWindow | None, colors: dict | None = None) -> None:
    """Apply theme-aware ``16x16`` clinical icons to ``MainWindow.tabs``."""
    if window is None:
        return
    tabs = getattr(window, "tabs", None)
    if tabs is None:
        return

    c = colors if colors is not None else theme.current_colors()
    tabs.setIconSize(QSize(TAB_ICON_SIZE, TAB_ICON_SIZE))

    idx_to_key = {
        idx: key for key, idx in getattr(window, "_tab_index", {}).items()
    }
    ext_icons = getattr(window, "_extension_icons", {})
    ready_map = getattr(window, "_tab_ready", {})
    cur = tabs.currentIndex()

    for idx in range(tabs.count()):
        key = idx_to_key.get(idx)
        label = (tabs.tabText(idx) or "").removeprefix("✓ ").strip()
        panel = tabs.widget(idx)
        panel_icon = getattr(panel, "icon_name", None) if panel is not None else None
        icon_name = (
            ext_icons.get(key or "")
            or TAB_ICON_MAP.get(key or "")
            or TAB_ICON_MAP.get(label)
            or (panel_icon if panel_icon in _GLYPHS else None)
        )
        if icon_name is None:
            continue
        if ready_map.get(idx):
            raw_col = c["ready"]
        elif idx == cur:
            raw_col = c["title"]
        else:
            raw_col = c["muted"]
        hex_col = _canonical_hex(raw_col)
        tabs.setTabIcon(idx, get_icon(icon_name, hex_col, TAB_ICON_SIZE))


def apply_theme_button_icon(btn: QToolButton | None) -> None:
    """Sync ``sun`` / ``moon`` icon onto ``MainWindow.theme_button``."""
    if btn is None:
        return
    going_light = theme.current_mode() == "dark"
    icon_name = "sun" if going_light else "moon"
    hex_col = _canonical_hex(theme.current_colors()["text"])
    btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    btn.setIconSize(QSize(THEME_ICON_SIZE, THEME_ICON_SIZE))
    btn.setIcon(get_icon(icon_name, hex_col, THEME_ICON_SIZE))
    btn.setProperty("_icon_name", icon_name)
    btn.setProperty("_icon_color", hex_col)


def apply_dialog_icons(widget: QWidget | None) -> None:
    """Apply theme-aware clinical icons to buttons and section headers in ``widget``."""
    if widget is None:
        return
    colors = theme.current_colors()
    for hdr in widget.findChildren(QToolButton, "sectionHeader"):
        apply_section_header_icon(hdr, colors)
    for btn in widget.findChildren(QPushButton):
        apply_button_icon(btn, colors)


def apply_window_icons(window: QMainWindow | None) -> None:
    """Apply theme-aware clinical icons across ``MainWindow`` tabs, menus, and panels."""
    if window is None:
        return
    colors = theme.current_colors()
    text_hex = _canonical_hex(colors["text"])
    going_light = theme.current_mode() == "dark"

    apply_theme_button_icon(getattr(window, "theme_button", None))
    apply_tab_icons(window, colors)

    for menu_attr in ("_file_menu", "_view_menu", "_nav_menu"):
        menu = getattr(window, menu_attr, None)
        if menu is None:
            continue
        for act in menu.actions():
            if act.isSeparator():
                continue
            label = _normalize_label(act.text())
            if label == "Switch Theme":
                icon_name = "sun" if going_light else "moon"
            else:
                ext_ico = act.property("_ext_icon_name")
                icon_name = (
                    (ext_ico if ext_ico in _GLYPHS else None)
                    or MENU_ICON_MAP.get(label)
                    or TAB_ICON_MAP.get(label)
                )
            if icon_name is None:
                continue
            act.setIcon(get_icon(icon_name, text_hex, MENU_ICON_SIZE))
            act.setIconVisibleInMenu(True)
            act.setProperty("_icon_name", icon_name)
            act.setProperty("_icon_color", text_hex)

    for hdr in window.findChildren(QToolButton, "sectionHeader"):
        apply_section_header_icon(hdr, colors)

    for btn in window.findChildren(QPushButton):
        apply_button_icon(btn, colors)
