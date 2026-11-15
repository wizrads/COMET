"""Tests for clinical vector icons, theme-aware re-tinting, and disabled states."""

from __future__ import annotations

import numpy as np
import pytest
from test_ui_smooth import _app, _settle  # sets QT_API / QVTKRWIBase first

from PySide6.QtCore import QSettings, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage
from PySide6.QtWidgets import QPushButton, QToolButton, QVBoxLayout, QWidget

import icons
import theme
from main_window import MainWindow


def _pixmap_rgba(pix) -> np.ndarray:
    """Return an ``(H, W, 4)`` non-premultiplied RGBA8888 uint8 array."""
    img = pix.toImage().convertToFormat(QImage.Format_RGBA8888)
    buf = np.frombuffer(img.constBits(), dtype=np.uint8)
    return buf.reshape(img.height(), img.width(), 4).copy()


def _icon_rgba(icon: QIcon, size: QSize, mode: QIcon.Mode = QIcon.Normal) -> np.ndarray:
    pix = icon.pixmap(size, mode)
    assert not pix.isNull()
    return _pixmap_rgba(pix)


def _dominant_rgb(arr: np.ndarray) -> tuple[int, int, int]:
    """Return median ``(R, G, B)`` across high-coverage stroke pixels."""
    alpha = arr[:, :, 3]
    hi = arr[alpha >= 160]
    if len(hi) == 0:
        hi = arr[alpha >= 60]
    assert len(hi) > 0, "Icon pixmap has no visible stroke pixels"
    med = np.median(hi[:, :3], axis=0)
    return int(round(med[0])), int(round(med[1])), int(round(med[2]))


def _hex_rgb(hex_color: str) -> tuple[int, int, int]:
    qc = QColor(hex_color)
    return qc.red(), qc.green(), qc.blue()


def _assert_rgb_close(actual: tuple[int, int, int], expected_hex: str, tol: int = 3) -> None:
    exp = _hex_rgb(expected_hex)
    for ch_a, ch_e in zip(actual, exp):
        assert abs(ch_a - ch_e) <= tol, f"RGB {actual} != expected {exp} ({expected_hex})"


@pytest.fixture(scope="module")
def main_win():
    app = _app()
    orig = theme.current_mode()
    theme.apply_theme(app, "dark")
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    yield w, app
    theme.apply_theme(app, orig)
    QSettings("FLASH_TPS", "CTViewer").setValue("theme_mode", orig)
    w.ct_panel.cleanup()
    w.close()


def test_all_vector_glyphs_render_hidpi_and_cache():
    _app()
    icons.clear_icon_cache()

    required = {
        "home", "data", "eye", "sliders", "beam", "phase_space", "chart",
        "trim", "orientation", "polygon",
        "save", "folder_open", "folder", "upload", "import_file", "export", "pdf", "csv", "edit",
        "ct", "structures", "dose", "film", "gamma", "ruler", "line_profile", "fit",
        "reset", "pin", "goto", "draw", "undo", "interpolate", "trash", "clear",
        "normalize", "target", "crosshair", "aperture", "send", "preview", "play", "stop",
        "refresh", "compute", "pulse", "sun", "moon",
    }
    assert required.issubset(set(icons.ICON_NAMES))

    for name in icons.ICON_NAMES:
        for logical_sz, expected_px in ((16, 32), (14, 28)):
            pix = icons.render_icon_pixmap(name, "#e6e9ef", logical_sz)
            assert pix.devicePixelRatio() == 2.0
            assert (pix.width(), pix.height()) == (expected_px, expected_px)
            rgba = _pixmap_rgba(pix)
            nonzero = int(np.count_nonzero(rgba[:, :, 3] > 0))
            assert 20 <= nonzero < expected_px * expected_px, (
                f"Glyph {name!r}@{logical_sz}px unexpected coverage: {nonzero} px"
            )

        ico_a = icons.get_icon(name, "#e6e9ef", 14)
        ico_b = icons.get_icon(name, "#E6E9EF", 14)
        assert ico_a is ico_b


def test_common_buttons_menus_and_theme_toggle_have_icons(main_win):
    w, app = main_win
    if theme.current_mode() != "dark":
        w._on_toggle_theme()
        _settle(app)

    # Top-bar theme toggle
    assert not w.theme_button.icon().isNull()
    assert w.theme_button.iconSize() == QSize(13, 13)
    assert w.theme_button.property("_icon_name") == "sun"
    assert int(np.count_nonzero(_icon_rgba(w.theme_button.icon(), QSize(13, 13))[:, :, 3] > 0)) > 20

    # File & View menu actions
    file_actions = {
        a.text().replace("&", "").strip(): a
        for a in w._file_menu.actions()
        if not a.isSeparator()
    }
    for label in (
        "Load CT…",
        "Load Structure Set…",
        "Load Segmentation…",
        "Load RT Dose…",
        "Export CT (NIfTI)…",
        "Export CT (DICOM)…",
        "Open Study…",
        "Save Study",
        "Save Study As…",
        "Set Studies Folder…",
    ):
        act = file_actions[label]
        assert not act.icon().isNull(), f"File menu action {label!r} missing icon"
        assert act.isIconVisibleInMenu()
        rgba = _icon_rgba(act.icon(), QSize(16, 16))
        assert int(np.count_nonzero(rgba[:, :, 3] > 0)) > 20

    view_actions = {
        a.text().replace("&", "").strip(): a
        for a in w._view_menu.actions()
        if not a.isSeparator()
    }
    for label in ("Switch Theme", "Reset Window/Level", "Toggle Rulers"):
        act = view_actions[label]
        assert not act.icon().isNull(), f"View menu action {label!r} missing icon"

    # Common buttons across all 5 tabs
    expected_by_panel = {
        "home": (
            w.home_panel,
            ("Open Study…", "Save Study", "Load CT…", "Load Structure Set…", "Load RT Dose…"),
        ),
        "ct": (
            w.ct_panel,
            (
                "Load CT…",
                "Load Structure Set…",
                "Load Segmentation…",
                "Load RT Dose…",
                "Fit",
                "Reset Window/Level",
                "Toggle Rulers (mm)",
                "Draw Contour",
                "Undo",
                "Clear Slice",
                "Interpolate Slices",
                "Export Mask (NIfTI)…",
                "Export Structure Set…",
                "Place Reference Point",
                "Normalize",
                "Load Film Image…",
                "Pin to Current Slice",
                "Go to Film Slice",
                "Reset",
                "Clear",
                "Export CT (NIfTI)…",
                "Export CT (DICOM)…",
            ),
        ),
        "cc": (
            w.cc_panel,
            ("Update BEV", "Export Aperture (.ap)…", "Send to Monte Carlo"),
        ),
        "mc": (
            w.mc_panel,
            (
                "Load Template…",
                "Load Parameter File…",
                "Open in Editor",
                "Load Phase Space…",
                "Load Aperture…",
                "Preview Geometry (Qt)",
                "Run Simulation",
                "Stop",
            ),
        ),
        "dvh": (
            w.dvh_panel,
            ("Refresh", "Compute DRVH", "Export CSV…", "Export PDF…", "Export DRVH CSV…"),
        ),
    }

    for tab_key, (panel, labels) in expected_by_panel.items():
        by_text: dict[str, list[QPushButton]] = {}
        for btn in panel.findChildren(QPushButton):
            by_text.setdefault(btn.text(), []).append(btn)
        for label in labels:
            assert label in by_text, f"{tab_key} missing expected button {label!r}"
            for btn in by_text[label]:
                assert not btn.icon().isNull(), f"{tab_key} button {label!r} has null icon"
                rgba = _icon_rgba(btn.icon(), btn.iconSize())
                assert int(np.count_nonzero(rgba[:, :, 3] > 0)) > 15

    # Home action bar uses 15x15; sidebar buttons use 14x14; CT toolbar Fit uses 13x13
    for btn in w.home_panel._action_btns:
        assert btn.iconSize() == QSize(15, 15)
    assert w.mc_panel._btn_run.iconSize() == QSize(14, 14)

    # Guard: ultra-compact & 3-across buttons stay icon-free so 300 px sidebars never clip
    for btn in w.findChildren(QPushButton):
        if btn.objectName() == "compactButton" or btn.text() in (
            "+", "−", "Select…", "Folder…", "Flip X", "Flip Y", "Flip Z", "New…"
        ):
            assert btn.icon().isNull(), f"Compact button {btn.text()!r} must not carry an icon"

    # Dialog helper covers dynamic/parallel buttons (Gamma, Line Profile, MC inspect/dose)
    dlg = QWidget()
    lay = QVBoxLayout(dlg)
    dynamic_labels = (
        "Gamma Analysis…",
        "Line Profile",
        "Inspect Run File…",
        "Load Dose Output…",
        "Start Drawing",
        "Stop Drawing",
        "Sync from Target (PTV)",
        "Output Folder…",
        "Open Output Folder",
        "Use Default Template",
        "Load into CT & DVH",
    )
    dyn_btns = [QPushButton(lbl) for lbl in dynamic_labels]
    for b in dyn_btns:
        lay.addWidget(b)
    icons.apply_dialog_icons(dlg)
    for b in dyn_btns:
        assert not b.icon().isNull(), f"Dialog button {b.text()!r} missing icon"
    by_lbl = {b.text(): b for b in dyn_btns}
    assert by_lbl["Sync from Target (PTV)"].property("_icon_name") == "crosshair"
    assert by_lbl["Output Folder…"].property("_icon_name") == "folder"
    assert by_lbl["Open Output Folder"].property("_icon_name") == "folder"
    assert by_lbl["Use Default Template"].property("_icon_name") == "refresh"
    assert by_lbl["Load into CT & DVH"].property("_icon_name") == "dose"


def test_theme_toggle_retints_secondary_icons_and_keeps_primary_white(main_win):
    w, app = main_win
    if theme.current_mode() != "dark":
        w._on_toggle_theme()
        _settle(app)

    dark_ink = theme.DARK["text"]
    light_ink = theme.LIGHT["text"]

    dvh_csv_btn = next(
        b for b in w.dvh_panel.findChildren(QPushButton) if b.text() == "Export CSV…"
    )
    secondary_btns = [
        next(b for b in w.home_panel._action_btns if b.text() == "Save Study"),
        next(b for b in w.home_panel._action_btns if b.text() == "Open Study…"),
        w.cc_panel.btn_to_mc,
        w.dvh_panel._btn_refresh,
        dvh_csv_btn,
        w.mc_panel._btn_preview,
    ]
    primary_btns = [
        next(b for b in w.home_panel._action_btns if b.objectName() == "primaryButton"),
        w.ct_panel.contour_draw_btn,
        w.ct_panel._btn_normalize,
        w.cc_panel.btn_extract,
        w.mc_panel._btn_run,
        w.dvh_panel._btn_compute_drvh,
    ]

    # Synthetic #primaryButton check for Save Study / Send to Monte Carlo labels as well
    synth_host = QWidget(w)
    synth_host.hide()
    synth_save = QPushButton("Save Study", synth_host)
    synth_save.setObjectName("primaryButton")
    synth_send = QPushButton("Send to Monte Carlo", synth_host)
    synth_send.setObjectName("primaryButton")
    icons.apply_dialog_icons(synth_host)

    try:
        # 1) Dark mode: secondary buttons use dark_ink (#e6e9ef), primary buttons use #ffffff
        assert w.theme_button.property("_icon_name") == "sun"
        _assert_rgb_close(
            _dominant_rgb(_icon_rgba(w.theme_button.icon(), w.theme_button.iconSize())),
            dark_ink,
        )
        for btn in secondary_btns:
            assert btn.objectName() != "primaryButton"
            _assert_rgb_close(_dominant_rgb(_icon_rgba(btn.icon(), btn.iconSize())), dark_ink)

        for btn in (*primary_btns, synth_save, synth_send):
            assert btn.objectName() == "primaryButton"
            _assert_rgb_close(_dominant_rgb(_icon_rgba(btn.icon(), btn.iconSize())), "#ffffff")

        # Stop button keeps semantic red
        _assert_rgb_close(
            _dominant_rgb(_icon_rgba(w.mc_panel._btn_stop.icon(), w.mc_panel._btn_stop.iconSize())),
            icons.STOP_ICON_HEX,
        )

        # 2) Toggle to Light mode: secondary buttons & menu actions re-tint to light_ink (#171a21)
        w._on_toggle_theme()
        _settle(app)
        assert theme.current_mode() == "light"
        assert w.theme_button.property("_icon_name") == "moon"
        _assert_rgb_close(
            _dominant_rgb(_icon_rgba(w.theme_button.icon(), w.theme_button.iconSize())),
            light_ink,
        )

        for btn in secondary_btns:
            _assert_rgb_close(_dominant_rgb(_icon_rgba(btn.icon(), btn.iconSize())), light_ink)

        for act in w._file_menu.actions():
            if not act.isSeparator() and not act.icon().isNull():
                _assert_rgb_close(_dominant_rgb(_icon_rgba(act.icon(), QSize(16, 16))), light_ink)

        # Primary buttons stay crisp white (#ffffff) in Light mode too
        for btn in (*primary_btns, synth_save, synth_send):
            _assert_rgb_close(_dominant_rgb(_icon_rgba(btn.icon(), btn.iconSize())), "#ffffff")

        # 3) Toggle back to Dark mode
        w._on_toggle_theme()
        _settle(app)
        assert theme.current_mode() == "dark"
        assert w.theme_button.property("_icon_name") == "sun"
        for btn in secondary_btns:
            _assert_rgb_close(_dominant_rgb(_icon_rgba(btn.icon(), btn.iconSize())), dark_ink)
        for btn in (*primary_btns, synth_save, synth_send):
            _assert_rgb_close(_dominant_rgb(_icon_rgba(btn.icon(), btn.iconSize())), "#ffffff")
    finally:
        synth_host.setParent(None)
        synth_host.deleteLater()


def test_disabled_icon_mode_renders_with_reduced_alpha(main_win):
    w, _app_inst = main_win

    sample_btns = [
        next(b for b in w.home_panel._action_btns if b.text() == "Save Study"),
        w.mc_panel._btn_run,
        w.mc_panel._btn_stop,
        w.cc_panel.btn_to_mc,
        w.ct_panel._btn_contour_undo,
        next(b for b in w.dvh_panel.findChildren(QPushButton) if b.text() == "Export CSV…"),
    ]

    for btn in sample_btns:
        sz = btn.iconSize()
        normal_a = _icon_rgba(btn.icon(), sz, QIcon.Normal)[:, :, 3].astype(np.float64)
        disabled_a = _icon_rgba(btn.icon(), sz, QIcon.Disabled)[:, :, 3].astype(np.float64)

        assert normal_a.max() >= 245, f"{btn.text()!r} Normal icon unexpectedly dim"
        assert disabled_a.max() < normal_a.max(), f"{btn.text()!r} Disabled icon did not dim"

        max_ratio = disabled_a.max() / normal_a.max()
        sum_ratio = disabled_a.sum() / normal_a.sum()
        assert 0.33 <= max_ratio <= 0.43, (
            f"{btn.text()!r} Disabled max alpha ratio {max_ratio:.3f} outside ~38% target"
        )
        assert 0.33 <= sum_ratio <= 0.43, (
            f"{btn.text()!r} Disabled total alpha ratio {sum_ratio:.3f} outside ~38% target"
        )


def test_top_navigation_tabs_have_theme_aware_icons(main_win):
    w, app = main_win
    assert w.tabs.count() == 6
    assert w.tabs.iconSize() == QSize(16, 16)

    orig_idx = w.tabs.currentIndex()
    try:
        w.navigate_to("home")
        _settle(app)
        for target_mode in ("dark", "light", "dark"):
            if theme.current_mode() != target_mode:
                w._on_toggle_theme()
                _settle(app)
            colors = theme.current_colors()
            for idx in range(w.tabs.count()):
                ico = w.tabs.tabIcon(idx)
                assert not ico.isNull(), f"Tab {idx} ({w.tabs.tabText(idx)!r}) missing icon"
                rgba = _icon_rgba(ico, QSize(16, 16))
                assert int(np.count_nonzero(rgba[:, :, 3] > 0)) > 20
                expected_hex = (
                    colors["ready"]
                    if w._tab_ready.get(idx)
                    else (colors["title"] if idx == w.tabs.currentIndex() else colors["muted"])
                )
                _assert_rgb_close(_dominant_rgb(rgba), expected_hex)
    finally:
        w.tabs.setCurrentIndex(orig_idx)
        _settle(app)


def test_all_collapsible_section_headers_have_real_icons(main_win):
    w, app = main_win
    panel_counts = (
        ("ct", w.ct_panel, 9),
        ("cc", w.cc_panel, 4),
        ("mc", w.mc_panel, 6),
        ("dvh", w.dvh_panel, 4),
        ("seg", w.extension_panels["seg"], 5),
    )

    for target_mode in ("dark", "light", "dark"):
        if theme.current_mode() != target_mode:
            w._on_toggle_theme()
            _settle(app)
        expected_ink = theme.current_colors()["text"]

        for name, panel, expected_n in panel_counts:
            headers = panel.findChildren(QToolButton, "sectionHeader")
            assert len(headers) == expected_n, (
                f"{name} expected {expected_n} sectionHeader buttons, got {len(headers)}"
            )
            for hdr in headers:
                assert hdr.text()[:1] in ("▾", "▸"), f"Unexpected prefix in {hdr.text()!r}"
                assert not hdr.icon().isNull(), f"{name} header {hdr.text()!r} missing icon"
                sz = hdr.iconSize()
                assert sz.width() >= 12 and sz.height() >= 12, (
                    f"{name} header {hdr.text()!r} still using tiny icon {sz}"
                )
                rgba = _icon_rgba(hdr.icon(), sz)
                assert int(np.count_nonzero(rgba[:, :, 3] > 0)) > 20
                _assert_rgb_close(_dominant_rgb(rgba), expected_ink)


def test_app_logo_pixmap_exterior_transparent_and_interior_bolt_white(main_win):
    w, _app_inst = main_win
    icons.clear_icon_cache()

    pix52 = icons.get_app_logo_pixmap(52)
    assert pix52 is icons.get_app_logo_pixmap(52)
    assert pix52.devicePixelRatio() == 2.0
    assert (pix52.width(), pix52.height()) == (104, 104)

    rgba = _pixmap_rgba(pix52)
    for cy, cx in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert rgba[cy, cx, 3] == 0, f"Corner {(cy, cx)} not transparent: {rgba[cy, cx]}"

    # Center region inside the diagonal FLASH lightning bolt stays 100% opaque white
    mid = rgba.shape[0] // 2
    patch = rgba[mid - 6 : mid + 7, mid - 6 : mid + 7]
    opaque_white = (
        (patch[:, :, 0] >= 245)
        & (patch[:, :, 1] >= 245)
        & (patch[:, :, 2] >= 245)
        & (patch[:, :, 3] == 255)
    )
    assert int(np.count_nonzero(opaque_white)) >= 25, (
        "Interior white FLASH lightning bolt pixels were not preserved opaque"
    )

    # Also verify border-seeded flood-fill when given a solid white exterior background
    synth = np.full((80, 80, 4), 255, dtype=np.uint8)
    yy, xx = np.ogrid[:80, :80]
    dist2 = (yy - 40) ** 2 + (xx - 40) ** 2
    ring = (dist2 <= 28 ** 2) & (dist2 >= 14 ** 2)
    synth[ring] = [37, 99, 235, 255]  # outer blue contour ring, center stays white (255,255,255,255)
    cleaned = icons._prepare_logo_rgba(synth)
    assert cleaned[0, 0, 3] == 0
    c_mid = cleaned.shape[0] // 2
    assert tuple(cleaned[c_mid, c_mid]) == (255, 255, 255, 255)

    assert not icons.get_app_icon().isNull()
    assert w.tabs.cornerWidget(Qt.TopLeftCorner) is w.brand_widget
    assert w.brand_logo_label.pixmap().size() == QSize(44, 44)
    assert w.home_panel._brand_logo.pixmap().size() == QSize(104, 104)
