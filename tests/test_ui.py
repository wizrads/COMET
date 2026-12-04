"""Consolidated UI tests: dark clinical theme, centered tabs, sidebar accordion &
flicker stability, terminology & 300 px layout fit, and vector icon/logo rendering."""

from __future__ import annotations

import re

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np
import pytest

from _helpers import (
    FORBIDDEN_UI_SUBSTRINGS,
    write_rtdose_dcm,
    write_synthetic_nifti_ct,
    write_synthetic_nifti_seg,
)
from _qt import _app, _settle  # noqa: E402  (sets QT_API + QVTKRWIBase first)

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QIcon, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import icons
import session
import theme
from main_window import CenteredTabs, MainWindow, _CornerBalanceWidget
from panels.base import BasePanel, SIDEBAR_DEFAULT_WIDTH, set_sidebar_width, sidebar_width, stabilize_sidebar_scroll


EXPECTED_THEME_KEYS = {
    "bg", "bg_alt", "card", "card_hi", "border", "border_hi",
    "accent", "accent_hi", "accent_soft", "text", "muted", "disabled",
    "ready", "warn", "btn", "btn_hover", "btn_pressed", "primary_pressed",
    "sel", "scroll", "header_on", "title",
}


def _rgba(img: QImage) -> np.ndarray:
    conv = img.convertToFormat(QImage.Format_RGBA8888)
    buf = np.frombuffer(conv.constBits(), dtype=np.uint8, count=conv.sizeInBytes())
    return buf.reshape((conv.height(), conv.width(), 4)).copy()


def _pixmap_rgba(pix) -> np.ndarray:
    return _rgba(pix.toImage())


def _icon_rgba(icon: QIcon, size: QSize, mode: QIcon.Mode = QIcon.Normal) -> np.ndarray:
    pix = icon.pixmap(size, mode)
    assert not pix.isNull()
    return _pixmap_rgba(pix)


def _dominant_rgb(arr: np.ndarray) -> tuple[int, int, int]:
    alpha = arr[:, :, 3]
    hi = arr[alpha >= 160]
    if len(hi) == 0:
        hi = arr[alpha >= 60]
    assert len(hi) > 0, "Icon pixmap has no visible stroke pixels"
    med = np.median(hi[:, :3], axis=0)
    return int(round(med[0])), int(round(med[1])), int(round(med[2]))


def _assert_rgb_close(actual: tuple[int, int, int], expected_hex: str, tol: int = 3) -> None:
    qc = QColor(expected_hex)
    exp = (qc.red(), qc.green(), qc.blue())
    for ch_a, ch_e in zip(actual, exp):
        assert abs(ch_a - ch_e) <= tol, f"RGB {actual} != expected {exp} ({expected_hex})"


def _open_sections(ct) -> list[str]:
    return [k for k, b in ct.sections.items() if b._section_btn.isChecked()]


def _assert_tabs_centered(w: MainWindow, context: str) -> None:
    bar = w.tabs.tabBar()
    count = bar.count()
    assert count >= 5, f"{context}: unexpected tab count {count}"
    first_left = bar.mapTo(w, bar.tabRect(0).topLeft()).x()
    last_right = bar.mapTo(w, bar.tabRect(count - 1).topRight()).x() + 1
    last_right_margin = w.width() - last_right
    center_err = abs(bar.geometry().center().x() - w.tabs.rect().center().x())
    margin_err = abs(first_left - last_right_margin)
    assert center_err <= 2, f"{context}: center_err={center_err}"
    assert margin_err <= 2, f"{context}: margin_err={margin_err}"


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


@pytest.fixture(scope="module")
def main_win():
    app = _app()
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    yield w, app
    w.ct_panel.cleanup()
    w.close()


def test_dark_theme_qss_and_mpl_typography():
    app = _app()
    theme.apply_theme(app)
    assert EXPECTED_THEME_KEYS.issubset(theme.DARK.keys())
    assert theme.COLORS is theme.DARK
    assert theme.current_colors() is theme.DARK

    qss = theme._qss(theme.DARK)
    assert '"Arial"' in qss
    assert "letter-spacing" not in qss
    for selector in (
        "QToolButton#sectionHeader",
        "QSplitter::handle",
        "QPushButton#primaryButton",
        "QFrame#ctToolbar QPushButton",
        "QWidget#homeActionBar QPushButton",
    ):
        assert selector in qss

    fig = Figure(figsize=(4, 3))
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], label="PTV")
    ax.set_title("Dose Volume Histogram")
    ax.set_xlabel("Dose (Gy)")
    ax.legend()

    returned = theme.style_mpl(fig)
    assert returned == theme.DARK
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert ax.spines["bottom"].get_visible()
    assert ax.xaxis.label.get_color() == theme.DARK["text"]
    assert ax.title.get_color() == theme.DARK["text"]
    assert mpl.rcParams["font.family"] in (["sans-serif"], "sans-serif")
    assert mpl.rcParams["font.sans-serif"][0] == "Arial"
    assert ax.xaxis.label.get_fontfamily()[0] == "Arial"
    assert ax.title.get_fontfamily()[0] == "Arial"

    fig2 = Figure(figsize=(3, 2))
    ax2 = fig2.add_subplot(111)
    theme.style_mpl(fig2, axes=ax2, grid=False)
    assert not ax2.spines["top"].get_visible()


def test_main_window_screen_fit_home_qss_and_centered_tabs():
    app = _app()
    screen = QGuiApplication.screenAt(QCursor.pos()) or app.primaryScreen()
    assert screen is not None
    avail = screen.availableGeometry()

    w = MainWindow()
    try:
        assert w.size() == avail.size()
        assert callable(getattr(w, "toggle_fullscreen", None))
        view_labels = [
            a.text().replace("&", "").strip()
            for a in w._view_menu.actions()
            if not a.isSeparator()
        ]
        assert "Toggle Full Screen" in view_labels

        w.resize(1400, 900)
        w.show()
        _settle(app)

        hp = w.home_panel
        for box in (hp._recent_box, hp._status_box):
            assert box.height() <= box.sizeHint().height() + 4
        for lbl in (hp._ct_status, hp._struct_status, hp._ptv_status, hp._dose_status):
            assert lbl.styleSheet() == ""
        for _key, _text, chip in hp._step_chips:
            assert chip.styleSheet() == ""
            assert chip.objectName() in ("stepDone", "stepActive", "stepPending")
        for btns in hp._recent_btn_lists.values():
            for btn in btns:
                assert btn.styleSheet() == ""
        hp.update_stepper({"ct": True, "ptv": False})
        assert hp._step_chips[0][2].objectName() == "stepDone"
        assert hp._step_chips[1][2].objectName() == "stepActive"
        assert hp._step_chips[2][2].objectName() == "stepPending"
        assert w.ct_panel._sidebar_splitter.handleWidth() <= 5

        assert w.tabs.cornerWidget(Qt.TopLeftCorner) is w.brand_widget
        assert w.tabs.cornerWidget(Qt.TopRightCorner) is w.brand_balance_widget
        assert w.brand_balance_widget.testAttribute(Qt.WA_TransparentForMouseEvents)

        # Tab switching never knocks the tab bar off center
        for i in range(w.tabs.count()):
            w.tabs.setCurrentIndex(i)
            _settle(app, 2)
            _assert_tabs_centered(w, f"switch/tab{i}")

        ext_keys = list(w.extension_panels.keys())

        def _mount_only(*keys):
            for k in ext_keys:
                w.set_extension_mounted(k, k in keys)

        configs = [
            ("5_core", lambda: _mount_only(), 5),
            ("6_seg", lambda: _mount_only("seg"), 6),
            ("7_bio", lambda: _mount_only("seg", "bio"), 7),
        ]
        if len(ext_keys) > 2:
            configs.append(("all_ext", lambda: _mount_only(*ext_keys), 5 + len(ext_keys)))
        for win_w, win_h in ((1400, 900), (1512, 945)):
            w.resize(win_w, win_h)
            _settle(app)
            for name, setup_fn, expected_count in configs:
                setup_fn()
                _settle(app)
                assert w.tabs.count() == expected_count
                _assert_tabs_centered(w, f"{win_w}x{win_h}/{name}/pre")
                w.update_workflow_status()
                _settle(app)
                _assert_tabs_centered(w, f"{win_w}x{win_h}/{name}/post")
                w.tabs.setTabText(1, "✓ CT")
                _settle(app)
                _assert_tabs_centered(w, f"{win_w}x{win_h}/{name}/relabel")
    finally:
        w.ct_panel.cleanup()
        w.close()

    # Narrow window shrinks right balance widget to 0 without overlapping left corner
    tabs = CenteredTabs()
    left = QLabel("COMET")
    left.setFixedSize(77, 26)
    right = _CornerBalanceWidget()
    tabs.setCornerWidget(left, Qt.TopLeftCorner)
    tabs.setCornerWidget(right, Qt.TopRightCorner)
    for label in ("Home", "CT", "Collimator", "Monte Carlo", "DVH", "Auto-Seg"):
        tabs.addTab(QWidget(), label)
    tabs.resize(1200, 400)
    tabs.show()
    _settle(app)
    try:
        bar = tabs.tabBar()
        tab_w = bar.sizeHint().width()
        left_w = max(left.width(), left.sizeHint().width())
        assert right.width() > 0

        tabs.resize(tab_w + left_w + 20, 400)
        _settle(app)
        assert right.width() == max(0, tabs.width() - left_w - tab_w)
        assert bar.width() == tab_w
        assert bar.x() + 2 >= left.geometry().right() + 1

        tabs.resize(tab_w + left_w - 10, 400)
        _settle(app)
        assert right.width() == 0
        assert bar.x() + 2 >= left.geometry().right() + 1
    finally:
        tabs.close()


def test_accordion_nested_collapsible_and_rcf_trim_stability(tmp_path):
    app = _app()

    # Exclusive accordion group vs independent collapsibles
    host = QWidget()
    lay = QVBoxLayout(host)
    acc_group = []
    secs = [BasePanel._collapsible_section(f"S{i}", lay, group=acc_group) for i in range(3)]
    for b, _ in secs:
        b._section_btn.setChecked(True)
        assert [x[0]._section_btn.isChecked() for x in secs].count(True) == 1
    secs[1][0]._section_btn.setChecked(True)
    assert secs[0][0].isHidden() and secs[2][0].isHidden() and not secs[1][0].isHidden()

    host2 = QWidget()
    lay2 = QVBoxLayout(host2)
    indep = [BasePanel._collapsible_section(f"I{i}", lay2, group=None) for i in range(2)]
    for b, _ in indep:
        b._section_btn.setChecked(True)
    assert all(b._section_btn.isChecked() and not b.isHidden() for b, _ in indep)

    # Nested collapsible inside stabilized scroll area: zero sibling flicker/moves
    scroll = stabilize_sidebar_scroll(QScrollArea())
    scroll.setWidgetResizable(True)
    inner = QWidget()
    outer = QVBoxLayout(inner)
    outer.setContentsMargins(6, 6, 6, 6)
    outer.setSpacing(5)
    acc = []
    _, lay_first = BasePanel._collapsible_section("Data", outer, expanded=True, group=acc)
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

    # Live CT More -> Trim Contours + RCF film stability on synthetic CT/seg
    w = MainWindow()
    w.resize(1280, 760)
    w.show()
    ct = w.ct_panel
    ct.vtk_widget.Initialize()
    _settle(app, 6)
    w.navigate_to("ct")

    ct_path = write_synthetic_nifti_ct(tmp_path / "synth_ct.nii.gz", shape_zyx=(16, 32, 32))
    ct._load_path(str(ct_path))
    nx, ny, nz = ct.image.GetDimensions()
    seg_arr = np.zeros((nz, ny, nx), dtype=np.uint8)
    seg_arr[nz // 4 : 3 * nz // 4, ny // 4 : 3 * ny // 4, nx // 4 : 3 * nx // 4] = 1
    seg_path = write_synthetic_nifti_seg(
        tmp_path / "seg.nii.gz", seg_arr, ct.image.GetSpacing(), ct.image.GetOrigin()
    )
    ct._on_load_nifti_seg_path(str(seg_path))

    film_img = QImage(96, 96, QImage.Format_RGBA8888)
    film_img.fill(QColor(210, 70, 150, 255))
    film_path = tmp_path / "film.png"
    film_img.save(str(film_path))
    ct._on_load_rcf_image_path(str(film_path))
    _settle(app, 6)
    assert ct.rcf_actor is not None and ct.rcf_actor.GetVisibility() == 1

    more_body = ct.sections["more"]
    more_body._section_btn.setChecked(True)
    by_title = {
        b.property("_section_title"): b
        for b in more_body.findChildren(QToolButton, "sectionHeader")
    }
    rcf_btn2 = by_title["RCF Film Overlay"]
    rcf_wrap2 = rcf_btn2.parentWidget()
    trim_btn2 = by_title["Trim Contours"]
    by_title["Orientation"].setChecked(True)
    by_title["Export"].setChecked(True)
    rcf_btn2.setChecked(False)
    trim_btn2.setChecked(False)
    _settle(app, 6)

    ct_scroll = ct.findChild(QScrollArea)
    ct_scroll.setMaximumHeight(ct_scroll.widget().sizeHint().height() + 25)
    _settle(app, 6)

    expected2 = (
        rcf_btn2.geometry().getRect(),
        rcf_btn2.mapTo(w, QPoint(0, 0)).toTuple(),
        rcf_wrap2.geometry().getRect(),
    )
    win_rect = QRect(rcf_btn2.mapTo(w, QPoint(0, 0)), rcf_btn2.size())
    hdr_before = _rgba(w.grab(win_rect).toImage())
    fb_before = _rgba(ct.vtk_widget.grabFramebuffer())

    rec2 = _GeometryPaintRecorder(rcf_btn2, rcf_wrap2, w, vtk_widget=ct.vtk_widget)
    app.installEventFilter(rec2)
    try:
        for should_expand in (True, False):
            rec2.moves_resizes.clear()
            rec2.paints.clear()
            rec2.vtk_events.clear()
            rec2.active = True
            QTest.mouseClick(trim_btn2, Qt.LeftButton)
            _settle(app, 6)
            rec2.active = False

            assert trim_btn2.isChecked() is should_expand
            assert rec2.moves_resizes == []
            assert rec2.vtk_events == []
            assert all(p == expected2 for p in rec2.paints)
            assert np.array_equal(hdr_before, _rgba(w.grab(win_rect).toImage()))
            assert np.array_equal(fb_before, _rgba(ct.vtk_widget.grabFramebuffer()))

        ct._on_trim_contours()
        cam = ct.ren_coronal.GetActiveCamera()
        near, far = cam.GetClippingRange()
        dist = cam.GetDistance()
        assert abs(near - max(0.01, dist - 50.0)) < 1e-4
        assert abs(far - (dist + 50.0)) < 1e-4
    finally:
        app.removeEventFilter(rec2)
        ct.cleanup()
        w.close()


def test_ct_sidebar_auto_open_restore_guard_and_legacy_aliases(tmp_path, monkeypatch):
    app = _app()
    w = MainWindow()
    w.show()
    _settle(app)
    ct = w.ct_panel
    try:
        titles = [b._section_btn.text()[1:].strip() for b in ct.sections.values()]
        assert titles == ["Data", "View", "Structures", "Dose", "More"]
        assert _open_sections(ct) == ["data"]
        assert all(b.isHidden() for k, b in ct.sections.items() if k != "data")

        more_btns = ct.sections["more"].findChildren(QToolButton, "sectionHeader")
        assert len(more_btns) == 4
        for b in more_btns:
            b.setChecked(True)
        assert all(b.isChecked() for b in more_btns)

        # Synthetic CT, seg, and RT Dose auto-open View -> Structures -> Dose
        sp, org = (0.5, 0.5, 1.0), (-4.0, -4.0, 0.0)
        ct_path = write_synthetic_nifti_ct(tmp_path / "ct.nii.gz", (8, 16, 16), sp, org)
        seg_arr = np.zeros((8, 16, 16), dtype=np.uint8)
        seg_arr[2:6, 4:12, 4:12] = 1
        seg_path = write_synthetic_nifti_seg(tmp_path / "seg.nii.gz", seg_arr, sp, org)
        dose_path = write_rtdose_dcm(
            tmp_path / "dose_1.dcm",
            np.full((8, 16, 16), 2.5, dtype=np.float32),
            origin_lps=org,
            spacing_xyz=sp,
        )

        for load, path, key in (
            (ct._load_path, str(ct_path), "view"),
            (ct._on_load_nifti_seg_path, str(seg_path), "structures"),
            (ct._on_load_rtdose_path, str(dose_path), "dose"),
        ):
            load(path)
            _settle(app)
            assert _open_sections(ct) == [key]

        # MC _offer_dose_feedback opens Dose section
        mc = w.mc_panel
        mc._run_dir, mc._last_output_ts = str(tmp_path), None
        ct.open_section("data")
        monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
        mc._offer_dose_feedback()
        assert _open_sections(ct) == ["dose"]

        # Legacy study dose & normalization aliases restore cleanly
        session._apply_dose_state(ct, {"display": "Color wash", "isodose_body": "(none)"})
        assert ct.dose_display_combo.currentText() == "Color Wash"
        assert ct.isodose_body_combo.currentText() == "(None)"
        session._apply_dose_state(ct, {"display": "Isodose contours"})
        assert ct.dose_display_combo.currentText() == "Isodose Lines"
        session._apply_dose_state(ct, {"display": "Dose Rate – Wash"})
        assert ct.dose_display_combo.currentText() == "Dose Rate (Wash)"
        session._apply_normalization_state(ct, {"structure": "(none)", "normalized": False})
        assert ct.ref_structure_combo.currentText() == "(None)"

        # Bad YAML study resets _restoring flag
        bad = tmp_path / "bad.yaml"
        bad.write_text("- not a study\n", encoding="utf-8")
        with pytest.raises(ValueError):
            session.load_study(bad, w)
        assert ct._restoring is False
    finally:
        ct.cleanup()
        w.close()


def test_terminology_sweep_and_300px_sidebar_fit(main_win):
    w, app = main_win
    numeric_prefix = re.compile(r"^\d+\s*[·.]")

    # Zero forbidden substrings or non-ICRU "cc" across menus and all panels
    texts: list[tuple[str, str]] = []
    menus = [w._file_menu, w._view_menu, w._nav_menu]
    if getattr(w, "_extensions_menu", None) is not None:
        menus.append(w._extensions_menu)
    for menu in menus:
        for act in menu.actions():
            if not act.isSeparator():
                lbl = act.text().replace("&", "").strip()
                texts.append((f"Menu:{lbl}", lbl))
                if act.toolTip():
                    texts.append((f"MenuTip:{lbl}", act.toolTip()))

    panels_to_check = [
        ("home", w.home_panel),
        ("ct", w.ct_panel),
        ("cc", w.cc_panel),
        ("mc", w.mc_panel),
        ("dvh", w.dvh_panel),
        *list(getattr(w, "extension_panels", {}).items()),
    ]
    for panel_name, panel in panels_to_check:
        for hdr in panel.findChildren(QToolButton, "sectionHeader"):
            title = hdr.text()[1:].strip()
            assert not numeric_prefix.match(title), f"Numeric prefix in {panel_name}: {title!r}"
        for cls in (QPushButton, QLabel, QCheckBox, QRadioButton, QGroupBox):
            for widget in panel.findChildren(cls):
                raw = widget.title() if isinstance(widget, QGroupBox) else widget.text()
                t = raw.strip()
                if t:
                    texts.append((f"{panel_name}:{cls.__name__}:{widget.objectName()}", t))
                tip = widget.toolTip().strip()
                if tip:
                    texts.append((f"{panel_name}:{cls.__name__}:tip", tip))
        for combo in panel.findChildren(QComboBox):
            for idx in range(combo.count()):
                texts.append((f"{panel_name}:Combo:{combo.objectName()}", combo.itemText(idx)))

    for origin, text in texts:
        for bad in FORBIDDEN_UI_SUBSTRINGS:
            assert bad not in text, f"Forbidden substring {bad!r} in {origin}: {text!r}"
        assert not re.search(r"\bcc\b", text), f"Non-ICRU 'cc' unit in {origin}: {text!r}"

    # Home action buttons do not clip
    w.navigate_to("home")
    _settle(app)
    for btn in w.home_panel._action_btns:
        assert btn.sizeHint().width() <= btn.width() + 2

    # 300 px sidebar fit across CT, MC, CC, DVH, and Segmentation
    prev_width = sidebar_width()
    set_sidebar_width(SIDEBAR_DEFAULT_WIDTH)
    try:
        w.navigate_to("ct")
        _settle(app)
        zoom_btns = [b for b in w.ct_panel.findChildren(QPushButton) if b.objectName() == "compactButton"]
        assert len(zoom_btns) == 2
        for zb in zoom_btns:
            assert zb.width() >= zb.fontMetrics().horizontalAdvance(zb.text()) + 8

        for key, body in w.ct_panel.sections.items():
            w.ct_panel.open_section(key)
            if key == "more":
                for sub in body.findChildren(QToolButton, "sectionHeader"):
                    sub.setChecked(True)
            _settle(app)
            for btn in body.findChildren(QPushButton):
                if btn.isVisible():
                    assert btn.width() <= SIDEBAR_DEFAULT_WIDTH
                    assert btn.sizeHint().width() <= btn.width() + 2
            for lbl in body.findChildren(QLabel):
                if lbl.isVisible() and lbl.minimumWidth() == 80 and lbl.maximumWidth() == 80:
                    assert lbl.fontMetrics().horizontalAdvance(lbl.text()) <= 80

        w.navigate_to("mc")
        _settle(app)
        for sec in w.mc_panel.findChildren(QToolButton, "sectionHeader"):
            sec.setChecked(True)
        for rb in w.mc_panel.findChildren(QRadioButton):
            rb.setChecked(True)
            _settle(app)
            for btn in w.mc_panel.findChildren(QPushButton):
                if btn.isVisible() and btn not in (w.mc_panel._btn_run, w.mc_panel._btn_stop):
                    assert btn.width() <= SIDEBAR_DEFAULT_WIDTH
                    assert btn.sizeHint().width() <= btn.width() + 2

        for tab_key, panel in (("cc", w.cc_panel), ("dvh", w.dvh_panel), ("seg", w.extension_panels["seg"])):
            w.navigate_to(tab_key)
            _settle(app)
            for sec in panel.findChildren(QToolButton, "sectionHeader"):
                sec.setChecked(True)
            _settle(app)
            for btn in panel.findChildren(QPushButton):
                if btn.isVisible():
                    assert btn.width() <= SIDEBAR_DEFAULT_WIDTH
                    assert btn.sizeHint().width() <= btn.width() + 2
    finally:
        set_sidebar_width(prev_width)


def test_vector_icons_tinting_disabled_state_and_logo(main_win):
    w, app = main_win
    icons.clear_icon_cache()

    # Every registered vector glyph renders HiDPI (2x) with visible stroke and caches case-insensitively
    for name in icons.ICON_NAMES:
        for logical_sz, expected_px in ((16, 32), (14, 28)):
            pix = icons.render_icon_pixmap(name, "#e6e9ef", logical_sz)
            assert pix.devicePixelRatio() == 2.0
            assert (pix.width(), pix.height()) == (expected_px, expected_px)
            rgba = _pixmap_rgba(pix)
            nonzero = int(np.count_nonzero(rgba[:, :, 3] > 0))
            assert 20 <= nonzero < expected_px * expected_px, f"Glyph {name!r}@{logical_sz}: {nonzero} px"
        assert icons.get_icon(name, "#e6e9ef", 14) is icons.get_icon(name, "#E6E9EF", 14)

    # Menu actions carry dark-ink icons, and compact buttons stay icon-free
    dark_ink = theme.DARK["text"]
    for act in w._file_menu.actions():
        if not act.isSeparator() and not act.icon().isNull():
            assert act.isIconVisibleInMenu()
            _assert_rgb_close(_dominant_rgb(_icon_rgba(act.icon(), QSize(16, 16))), dark_ink)

    for btn in w.findChildren(QPushButton):
        if btn.objectName() == "compactButton" or btn.text() in (
            "+", "−", "Select…", "Folder…", "Flip X", "Flip Y", "Flip Z", "New…"
        ):
            assert btn.icon().isNull(), f"Compact button {btn.text()!r} must not carry an icon"

    # Dialog helper assigns icons to dynamic dialog/panel buttons
    dlg = QWidget()
    lay = QVBoxLayout(dlg)
    dyn_btns = [
        QPushButton(lbl)
        for lbl in ("Gamma Analysis…", "Line Profile", "Inspect Run File…", "Sync from Target (PTV)", "Load into CT & DVH")
    ]
    for b in dyn_btns:
        lay.addWidget(b)
    icons.apply_dialog_icons(dlg)
    for b in dyn_btns:
        assert not b.icon().isNull(), f"Dialog button {b.text()!r} missing icon"

    # Secondary (dark ink), primary (white), Stop (semantic red), and disabled (~38% alpha) tinting
    secondary_btns = [
        next(b for b in w.home_panel._action_btns if b.text() == "Save Study"),
        w.cc_panel.btn_to_mc,
        w.dvh_panel._btn_refresh,
        w.mc_panel._btn_preview,
    ]
    primary_btns = [
        next(b for b in w.home_panel._action_btns if b.objectName() == "primaryButton"),
        w.ct_panel.contour_draw_btn,
        w.cc_panel.btn_extract,
        w.mc_panel._btn_run,
        w.dvh_panel._btn_compute_drvh,
    ]
    for btn in secondary_btns:
        assert btn.objectName() != "primaryButton"
        _assert_rgb_close(_dominant_rgb(_icon_rgba(btn.icon(), btn.iconSize())), dark_ink)
    for btn in primary_btns:
        assert btn.objectName() == "primaryButton"
        _assert_rgb_close(_dominant_rgb(_icon_rgba(btn.icon(), btn.iconSize())), "#ffffff")
    _assert_rgb_close(
        _dominant_rgb(_icon_rgba(w.mc_panel._btn_stop.icon(), w.mc_panel._btn_stop.iconSize())),
        icons.STOP_ICON_HEX,
    )

    for btn in (secondary_btns[0], w.mc_panel._btn_run, w.mc_panel._btn_stop, w.ct_panel._btn_contour_undo):
        sz = btn.iconSize()
        normal_a = _icon_rgba(btn.icon(), sz, QIcon.Normal)[:, :, 3].astype(np.float64)
        disabled_a = _icon_rgba(btn.icon(), sz, QIcon.Disabled)[:, :, 3].astype(np.float64)
        assert normal_a.max() >= 245
        assert 0.33 <= disabled_a.max() / normal_a.max() <= 0.43
        assert 0.33 <= disabled_a.sum() / normal_a.sum() <= 0.43

    # Top navigation tab icons & collapsible section header icons
    assert w.tabs.count() >= 5
    assert w.tabs.iconSize() == QSize(16, 16)
    orig_idx = w.tabs.currentIndex()
    try:
        w.navigate_to("home")
        _settle(app)
        colors = theme.current_colors()
        for idx in range(w.tabs.count()):
            ico = w.tabs.tabIcon(idx)
            assert not ico.isNull()
            rgba = _icon_rgba(ico, QSize(16, 16))
            expected_hex = (
                colors["title"]
                if idx == w.tabs.currentIndex()
                else (colors["ready"] if w._tab_ready.get(idx) else colors["muted"])
            )
            _assert_rgb_close(_dominant_rgb(rgba), expected_hex)
    finally:
        w.tabs.setCurrentIndex(orig_idx)
        _settle(app)

    for panel in (w.ct_panel, w.cc_panel, w.mc_panel, w.dvh_panel, w.extension_panels["seg"]):
        headers = panel.findChildren(QToolButton, "sectionHeader")
        assert headers
        for hdr in headers:
            assert hdr.text()[:1] in ("▾", "▸")
            assert not hdr.icon().isNull()
            sz = hdr.iconSize()
            assert sz.width() >= 12 and sz.height() >= 12
            _assert_rgb_close(_dominant_rgb(_icon_rgba(hdr.icon(), sz)), dark_ink)

    # App logo transparency, isodose bands, flood-fill cleanup, and dock tile
    pix52 = icons.get_app_logo_pixmap(52)
    assert pix52 is icons.get_app_logo_pixmap(52)
    assert pix52.devicePixelRatio() == 2.0 and (pix52.width(), pix52.height()) == (104, 104)
    rgba = _pixmap_rgba(pix52)
    for cy, cx in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert rgba[cy, cx, 3] == 0
    opaque = rgba[:, :, 3] == 255
    r, g, b = (rgba[:, :, i].astype(int) for i in range(3))
    assert int(np.count_nonzero(opaque & (r > 200) & (g < 110) & (b < 110))) >= 25
    assert int(np.count_nonzero(opaque & (b > 200) & (r < 110))) >= 100

    synth = np.full((80, 80, 4), 255, dtype=np.uint8)
    yy, xx = np.ogrid[:80, :80]
    dist2 = (yy - 40) ** 2 + (xx - 40) ** 2
    synth[(dist2 <= 28 ** 2) & (dist2 >= 14 ** 2)] = [37, 99, 235, 255]
    cleaned = icons._prepare_logo_rgba(synth)
    c_mid = cleaned.shape[0] // 2
    assert cleaned[0, 0, 3] == 0 and tuple(cleaned[c_mid, c_mid]) == (255, 255, 255, 255)

    assert not icons.get_app_icon().isNull()
    tile = _pixmap_rgba(icons.get_app_tile_pixmap(128))
    assert tile.shape[:2] == (128, 128) and tile[0, 0, 3] == 0 and tile[20, 64, 3] == 255
    assert w.brand_logo_label.pixmap().size() == QSize(44, 44)
    assert w.home_panel._brand_logo.pixmap().size() == QSize(104, 104)
