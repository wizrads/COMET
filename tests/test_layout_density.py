"""Layout density and nested collapsible stability tests."""

import os

import numpy as np
import SimpleITK as sitk
from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from test_ui_smooth import CT_PATH, _app, _settle  # also sets up QT_API / QVTKRWIBase

import theme
from main_window import MainWindow
from panels.base import BasePanel, stabilize_sidebar_scroll


def test_no_letter_spacing():
    assert all("letter-spacing" not in theme._qss(c) for c in (theme.DARK, theme.LIGHT))


def test_home_boxes_fit_content():
    app = _app()
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    for box in (w.home_panel._recent_box, w.home_panel._status_box):
        assert box.height() <= box.sizeHint().height() + 4
    w.close()


def test_main_window_launches_filling_screen():
    import inspect
    import main as app_entry

    src = inspect.getsource(app_entry.main)
    assert "window.fit_to_screen()" in src
    assert "window.showMaximized()" in src

    app = _app()
    screen = QGuiApplication.screenAt(QCursor.pos()) or app.primaryScreen()
    assert screen is not None
    avail = screen.availableGeometry()

    w = MainWindow()
    try:
        assert w.size() == avail.size()
        w.fit_to_screen()
        w.showMaximized()
        _settle(app, 8)
        assert w.isMaximized() or w.frameGeometry().size() == avail.size()
        assert w.frameGeometry().width() == avail.width()
        assert w.frameGeometry().height() == avail.height()
    finally:
        w.ct_panel.cleanup()
        w.close()


def _sections(n, group):
    _app()
    host = QWidget()
    lay = QVBoxLayout(host)
    return host, [BasePanel._collapsible_section(f"S{i}", lay, group=group) for i in range(n)]


def test_accordion_one_open():
    host, secs = _sections(3, [])
    for b, _ in secs:
        b._section_btn.setChecked(True)
        assert [x[0]._section_btn.isChecked() for x in secs].count(True) == 1
    secs[1][0]._section_btn.setChecked(True)
    assert secs[0][0].isHidden() and secs[2][0].isHidden() and not secs[1][0].isHidden()


def test_no_group_independent():
    host, secs = _sections(2, None)
    for b, _ in secs:
        b._section_btn.setChecked(True)
    assert all(b._section_btn.isChecked() and not b.isHidden() for b, _ in secs)


def test_sidebar_density():
    host, ((_, layout),) = _sections(1, None)
    m = layout.contentsMargins()
    assert (m.left(), m.top(), m.right(), m.bottom()) == (6, 4, 6, 6)
    assert layout.spacing() == 4


def _rgba(img: QImage) -> np.ndarray:
    conv = img.convertToFormat(QImage.Format_RGBA8888)
    buf = np.frombuffer(conv.constBits(), dtype=np.uint8, count=conv.sizeInBytes())
    return buf.reshape((conv.height(), conv.width(), 4)).copy()


class _GeometryPaintRecorder(QObject):
    def __init__(self, btn, wrap, win, vtk_widget=None):
        super().__init__()
        self.btn = btn
        self.wrap = wrap
        self.win = win
        self.vtk_widget = vtk_widget
        self.active = False
        self.moves_resizes = []
        self.paints = []
        self.vtk_events = []

    def eventFilter(self, obj, event):
        if not self.active:
            return False
        et = int(event.type())
        if obj in (self.btn, self.wrap):
            if et in (int(QEvent.Move), int(QEvent.Resize)):
                self.moves_resizes.append((obj.objectName(), et, obj.geometry().getRect()))
            elif et == int(QEvent.Paint):
                self.paints.append(
                    (
                        self.btn.geometry().getRect(),
                        self.btn.mapTo(self.win, QPoint(0, 0)).toTuple(),
                        self.wrap.geometry().getRect(),
                    )
                )
        elif self.vtk_widget is not None and obj is self.vtk_widget:
            if et in (int(QEvent.Move), int(QEvent.Resize), int(QEvent.Paint)):
                self.vtk_events.append((et, obj.geometry().getRect()))
        return False


def test_nested_collapsible_no_sibling_flicker():
    app = _app()
    scroll = stabilize_sidebar_scroll(QScrollArea())
    scroll.setWidgetResizable(True)
    inner = QWidget()
    outer = QVBoxLayout(inner)
    outer.setContentsMargins(6, 6, 6, 6)
    outer.setSpacing(5)

    acc = []
    sec_first, lay_first = BasePanel._collapsible_section("Data", outer, expanded=True, group=acc)
    lay_first.addWidget(QPushButton("Load"))
    sec_more, lay_more = BasePanel._collapsible_section("More", outer, expanded=False, group=acc)

    sec_rcf, lay_rcf = BasePanel._collapsible_section("RCF Film Overlay", lay_more)
    lay_rcf.addWidget(QPushButton("Load Film"))

    sec_trim, lay_trim = BasePanel._collapsible_section("Trim Contours", lay_more)
    note = QLabel("Clip all loaded structures to the axial slice range [From, To].")
    note.setWordWrap(True)
    lay_trim.addWidget(note)
    for idx in range(3):
        lay_trim.addWidget(QPushButton(f"Row {idx}"))

    outer.addStretch(1)
    scroll.setWidget(inner)
    scroll.resize(290, 210)
    scroll.show()
    _settle(app, 6)

    # Switching top-level accordion settles synchronously before processEvents()
    sec_more._section_btn.setChecked(True)
    more_y_immediate = sec_more.parentWidget().y()
    _settle(app, 6)
    assert sec_more.parentWidget().y() == more_y_immediate

    vsb = scroll.verticalScrollBar()
    assert vsb.maximum() == 0 and vsb.property("empty") is True
    assert int(_rgba(vsb.grab().toImage())[:, :, 3].max()) == 0

    rcf_btn = sec_rcf._section_btn
    rcf_wrap = rcf_btn.parentWidget()
    trim_btn = sec_trim._section_btn
    expected = (
        rcf_btn.geometry().getRect(),
        rcf_btn.mapTo(scroll, QPoint(0, 0)).toTuple(),
        rcf_wrap.geometry().getRect(),
    )
    img_before = _rgba(rcf_btn.grab().toImage())

    rec = _GeometryPaintRecorder(rcf_btn, rcf_wrap, scroll)
    app.installEventFilter(rec)
    try:
        for should_expand in (True, False):
            rec.moves_resizes.clear()
            rec.paints.clear()
            rec.active = True
            QTest.mouseClick(trim_btn, Qt.LeftButton)
            _settle(app, 6)
            rec.active = False

            assert trim_btn.isChecked() is should_expand
            assert (vsb.maximum() > 0) is should_expand
            assert vsb.property("empty") is (not should_expand)
            assert rec.moves_resizes == []
            assert all(p == expected for p in rec.paints)
            assert np.array_equal(img_before, _rgba(rcf_btn.grab().toImage()))
    finally:
        app.removeEventFilter(rec)
        scroll.close()


def test_ct_more_trim_contours_rcf_stability(tmp_path):
    app = _app()
    w = MainWindow()
    w.resize(1280, 760)
    w.show()
    ct = w.ct_panel
    ct.vtk_widget.Initialize()
    _settle(app, 6)
    w.navigate_to("ct")

    if os.path.isdir(CT_PATH):
        ct._load_path(CT_PATH)
    else:
        synth_ct = tmp_path / "synth_ct.nii.gz"
        sitk.WriteImage(sitk.Image([32, 32, 16], sitk.sitkInt16), str(synth_ct))
        ct._load_path(str(synth_ct))

    default_seg = os.path.join(os.path.dirname(CT_PATH), "testContours.nii.gz")
    if os.path.isdir(CT_PATH) and os.path.isfile(default_seg):
        ct._on_load_nifti_seg_path(default_seg)
    else:
        nx, ny, nz = ct.image.GetDimensions()
        seg_arr = np.zeros((nz, ny, nx), dtype=np.uint8)
        seg_arr[nz // 4 : 3 * nz // 4, ny // 4 : 3 * ny // 4, nx // 4 : 3 * nx // 4] = 1
        seg_img = sitk.GetImageFromArray(seg_arr)
        seg_img.SetSpacing(ct.image.GetSpacing())
        seg_img.SetOrigin(ct.image.GetOrigin())
        seg_path = tmp_path / "seg.nii.gz"
        sitk.WriteImage(seg_img, str(seg_path))
        ct._on_load_nifti_seg_path(str(seg_path))

    film_img = QImage(96, 96, QImage.Format_RGBA8888)
    film_img.fill(QColor(210, 70, 150, 255))
    film_path = tmp_path / "film.png"
    film_img.save(str(film_path))
    ct._on_load_rcf_image_path(str(film_path))
    _settle(app, 8)
    assert ct.rcf_actor is not None and ct.rcf_actor.GetVisibility() == 1

    more_body = ct.sections["more"]
    more_body._section_btn.setChecked(True)
    by_title = {
        b.property("_section_title"): b
        for b in more_body.findChildren(QToolButton, "sectionHeader")
    }
    rcf_btn = by_title["RCF Film Overlay"]
    rcf_wrap = rcf_btn.parentWidget()
    trim_btn = by_title["Trim Contours"]
    by_title["Orientation"].setChecked(True)
    by_title["Export"].setChecked(True)
    rcf_btn.setChecked(False)
    trim_btn.setChecked(False)
    _settle(app, 6)

    scroll = ct.findChild(QScrollArea)
    scroll.setMaximumHeight(scroll.widget().sizeHint().height() + 25)
    _settle(app, 6)

    expected = (
        rcf_btn.geometry().getRect(),
        rcf_btn.mapTo(w, QPoint(0, 0)).toTuple(),
        rcf_wrap.geometry().getRect(),
    )
    win_rect = QRect(rcf_btn.mapTo(w, QPoint(0, 0)), rcf_btn.size())
    hdr_before = _rgba(w.grab(win_rect).toImage())
    fb_before = _rgba(ct.vtk_widget.grabFramebuffer())

    rec = _GeometryPaintRecorder(rcf_btn, rcf_wrap, w, vtk_widget=ct.vtk_widget)
    app.installEventFilter(rec)
    try:
        for should_expand in (True, False):
            rec.moves_resizes.clear()
            rec.paints.clear()
            rec.vtk_events.clear()
            rec.active = True
            QTest.mouseClick(trim_btn, Qt.LeftButton)
            _settle(app, 6)
            rec.active = False

            assert trim_btn.isChecked() is should_expand
            assert rec.moves_resizes == []
            assert rec.vtk_events == []
            assert all(p == expected for p in rec.paints)
            assert np.array_equal(hdr_before, _rgba(w.grab(win_rect).toImage()))
            assert np.array_equal(fb_before, _rgba(ct.vtk_widget.grabFramebuffer()))

        ct._on_trim_contours()
        cam = ct.ren_coronal.GetActiveCamera()
        near, far = cam.GetClippingRange()
        dist = cam.GetDistance()
        assert abs(near - max(0.01, dist - 50.0)) < 1e-4
        assert abs(far - (dist + 50.0)) < 1e-4
    finally:
        app.removeEventFilter(rec)
        ct.cleanup()
        w.close()
