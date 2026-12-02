"""Tests for minimalist dark clinical theme and style_mpl."""

from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QWidget
from test_ui_smooth import _app, _settle  # sets QT_API / QVTKRWIBase

import theme
from main_window import MainWindow, CenteredTabs, _CornerBalanceWidget


EXPECTED_KEYS = {
    "bg", "bg_alt", "card", "card_hi", "border", "border_hi",
    "accent", "accent_hi", "accent_soft", "text", "muted", "disabled",
    "ready", "warn", "btn", "btn_hover", "btn_pressed", "primary_pressed",
    "sel", "scroll", "header_on", "title",
}


def test_palette_keys_and_surfaces():
    assert EXPECTED_KEYS.issubset(theme.DARK.keys())
    assert not hasattr(theme, "LIGHT")
    assert not hasattr(theme, "toggle_theme")
    assert theme.COLORS is theme.DARK
    assert theme.current_colors() is theme.DARK
    assert theme.DARK["bg"] == "#0f1115"
    qss = theme._qss(theme.DARK)
    assert "letter-spacing" not in qss
    assert "sans-serif" not in qss.lower()
    assert "qlineargradient" not in qss
    assert "border-top-color" not in qss
    assert "themeToggle" not in qss
    assert "QToolButton#sectionHeader" in qss
    assert "QSplitter::handle" in qss
    assert "QPushButton#primaryButton" in qss
    assert "QFrame#ctToolbar QPushButton" in qss
    assert "QWidget#homeActionBar QPushButton" in qss


def test_style_mpl_dark():
    app = _app()
    theme.apply_theme(app)
    c = theme.current_colors()
    fig = Figure(figsize=(4, 3))
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], label="PTV")
    ax.legend()

    returned = theme.style_mpl(fig)
    assert returned == c
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert ax.spines["bottom"].get_visible()
    assert ax.xaxis.label.get_color() == c["text"]
    assert ax.title.get_color() == c["text"]

    # Explicit single-axes call with grid disabled
    fig2 = Figure(figsize=(3, 2))
    ax2 = fig2.add_subplot(111)
    theme.style_mpl(fig2, axes=ax2, grid=False)
    assert not ax2.spines["top"].get_visible()


def test_dark_only_main_window_has_no_theme_toggle():
    app = _app()
    theme.apply_theme(app)
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    try:
        assert not hasattr(w, "theme_button")
        assert not hasattr(w, "_on_toggle_theme")
        view_labels = [a.text().replace("&", "").strip() for a in w._view_menu.actions() if not a.isSeparator()]
        assert "Switch Theme" not in view_labels
        for box in (w.home_panel._recent_box, w.home_panel._status_box):
            assert box.height() <= box.sizeHint().height() + 4
    finally:
        w.ct_panel.cleanup()
        w.close()


def test_home_uses_qss_without_inline_stylesheets():
    app = _app()
    w = MainWindow()
    w.show()
    _settle(app)
    try:
        hp = w.home_panel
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
    finally:
        w.close()


def test_compact_top_bar_and_modern_buttons():
    app = _app()
    theme.apply_theme(app)
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    try:
        assert w.centralWidget().layout().contentsMargins().top() <= 2
        assert w.ct_panel._ct_toolbar.objectName() == "ctToolbar"
        assert w.ct_panel._ct_toolbar.styleSheet() == ""
        assert w.mc_panel._btn_run.objectName() == "primaryButton"
        assert w.cc_panel.btn_extract.objectName() == "primaryButton"
        assert w.dvh_panel._btn_compute_drvh.objectName() == "primaryButton"

        assert w.tabs.tabBar().height() <= 32

        w.navigate_to("home")
        _settle(app)
        for btn in w.home_panel._action_btns:
            assert btn.width() < 260
            assert btn.sizeHint().width() <= btn.width() + 2

        w.navigate_to("ct")
        _settle(app)
        assert w.ct_panel._ct_toolbar.height() <= 30
    finally:
        w.ct_panel.cleanup()
        w.close()


def _assert_tabs_centered(w: MainWindow, context: str) -> None:
    bar = w.tabs.tabBar()
    count = bar.count()
    assert count >= 5, f"{context}: unexpected tab count {count}"
    first_left = bar.mapTo(w, bar.tabRect(0).topLeft()).x()
    last_right = bar.mapTo(w, bar.tabRect(count - 1).topRight()).x() + 1
    last_right_margin = w.width() - last_right
    center_err = abs(bar.geometry().center().x() - w.tabs.rect().center().x())
    margin_err = abs(first_left - last_right_margin)
    assert center_err <= 2, (
        f"{context}: tabBar center={bar.geometry().center().x()} "
        f"vs tabs center={w.tabs.rect().center().x()} (err={center_err})"
    )
    assert margin_err <= 2, (
        f"{context}: first_left={first_left} vs last_right_margin={last_right_margin} "
        f"(err={margin_err})"
    )


def test_top_tab_bar_centered_across_sizes_and_tab_counts():
    app = _app()
    theme.apply_theme(app)
    w = MainWindow()
    w.show()
    _settle(app)
    try:
        assert w.tabs.cornerWidget(Qt.TopLeftCorner) is w.brand_widget
        assert w.tabs.cornerWidget(Qt.TopRightCorner) is w.brand_balance_widget
        assert w.brand_balance_widget.testAttribute(Qt.WA_TransparentForMouseEvents)

        configs = (
            ("5_core", lambda: (w.set_extension_mounted("bio", False), w.set_extension_mounted("seg", False)), 5),
            ("6_seg", lambda: (w.set_extension_mounted("bio", False), w.set_extension_mounted("seg", True)), 6),
            ("7_bio", lambda: (w.set_extension_mounted("seg", True), w.set_extension_mounted("bio", True)), 7),
        )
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


def test_centered_tabs_narrow_window_shrinks_right_balance():
    app = _app()
    theme.apply_theme(app)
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

        # Narrow enough that tab_w + 2 * left_w > tabs.width(), leaving partial balance space
        partial_w = tab_w + left_w + 20
        tabs.resize(partial_w, 400)
        _settle(app)
        assert right.width() == max(0, tabs.width() - left_w - tab_w)
        assert bar.width() == tab_w
        assert bar.x() + 2 >= left.geometry().right() + 1

        # Narrower still: balance shrinks to 0 without overlapping left corner
        tight_w = tab_w + left_w - 10
        tabs.resize(tight_w, 400)
        _settle(app)
        assert right.width() == 0
        assert bar.x() + 2 >= left.geometry().right() + 1
    finally:
        tabs.close()


def test_prone_mouse_3d_camera_and_body_clipping_all_modes(tmp_path):
    """Prone small-animal CTs orient dorsal (+Y) up in 3D, auto-select body clip on
    workspace import, and clip 2D wash, 2D isodose (post-smooth), and 3D dose volume."""
    import numpy as np
    import pytest
    from vtkmodules.util.numpy_support import vtk_to_numpy
    import utils

    app = _app()
    theme.apply_theme(app)

    nx, ny, nz = 40, 40, 60
    hu = np.full((nz, ny, nx), -1000.0, dtype=np.float32)
    z, y, x = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    body = (((x - 20.0) / 10.0) ** 2 + ((y - 20.0) / 8.0) ** 2 + ((z - 30.0) / 22.0) ** 2) <= 1.0
    spine = (((x - 20.0) / 2.5) ** 2 + ((y - 26.0) / 2.5) ** 2 + ((z - 30.0) / 20.0) ** 2) <= 1.0
    hu[body] = 40.0
    hu[spine] = 900.0

    ct_path = tmp_path / "prone_mouse.nii.gz"
    img_vtk = utils.arrays_to_vtk(hu, spacing=(1.0, 1.0, 1.0), origin=(-20.0, -20.0, -30.0))
    utils.save_nifti(img_vtk, [1, 0, 0], [0, 1, 0], [0, 0, 1], str(ct_path))

    w = MainWindow()
    w.resize(1100, 760)
    w.show()
    ct = w.ct_panel
    try:
        ct._load_path(str(ct_path))
        _settle(app)

        cam = ct.ren_3d.GetActiveCamera()
        vx, vy, vz = cam.GetViewUp()
        assert vy > 0.85, f"Expected dorsal (+Y) ViewUp for prone mouse, got {(vx, vy, vz)}"
        offset = np.asarray(cam.GetPosition(), dtype=float) - np.asarray(cam.GetFocalPoint(), dtype=float)
        dx, dy, dz = offset / np.linalg.norm(offset)
        assert dx < -0.4 and dy > 0.1, f"Expected right-dorsal 3D camera offset, got {(dx, dy, dz)}"

        imported = ct.workspace.import_structures({"body": body.astype(np.uint8)})
        assert imported == ["body"]
        assert ct.isodose_body_combo.currentText() == "body"

        ct._dose_raw = np.full((nz, ny, nx), 10.0, dtype=np.float32)
        ct._dose_dims = (nx, ny, nz)
        ct._dose_spacing = (1.0, 1.0, 1.0)
        ct._dose_origin_lps = np.array([-20.0, -20.0, -30.0], dtype=float)
        ct._rebuild_dose_vtk()
        ct._setup_dose_overlays()
        ct.dose_display_combo.setCurrentText("Color Wash")
        ct._update_dose_3d()
        _settle(app)

        # Unmasked raw and self.dose_image stay intact (for DVH & Film Gamma)
        assert float(ct._dose_raw.min()) == pytest.approx(10.0)
        raw_scalars = vtk_to_numpy(ct.dose_image.GetPointData().GetScalars()).reshape(nz, ny, nx)
        assert float(raw_scalars.min()) == pytest.approx(10.0)

        # 3D dose volume mapper uses body-clipped scalars (0 outside body)
        vol_input = ct.dose_volume_actor.GetMapper().GetInput()
        vol_arr = vtk_to_numpy(vol_input.GetPointData().GetScalars()).reshape(nz, ny, nx)
        assert float(vol_arr[~body].max()) == 0.0
        assert float(vol_arr[body].min()) == pytest.approx(10.0)

        # 2D wash stencil output zeroes exterior air
        wash_prod = ct._dose_color_maps["Axial"].GetInputConnection(0, 0).GetProducer()
        wash_prod.Update()
        w_out = wash_prod.GetOutput()
        w_dims = w_out.GetDimensions()
        w_arr = vtk_to_numpy(w_out.GetPointData().GetScalars()).reshape(w_dims[1], w_dims[0])
        assert float(w_arr[0, 0]) == 0.0
        assert float(w_arr[w_dims[1] // 2, w_dims[0] // 2]) == pytest.approx(10.0)

        # 2D isodose post-resample stencil preserves interior superficial dose without exterior spill
        ct.dose_display_combo.setCurrentText("Isodose Lines")
        ct.isodose_smooth_slider.setValue(20)
        _settle(app)
        pipe = ct._isodose_pipelines["Axial"]
        iso_prod = pipe["out_port"].GetProducer()
        iso_prod.Update()
        iso_out = iso_prod.GetOutput()
        i_dims = iso_out.GetDimensions()
        i_arr = vtk_to_numpy(iso_out.GetPointData().GetScalars()).reshape(i_dims[1], i_dims[0])
        assert float(i_arr[0, 0]) == 0.0
        assert float(i_arr[i_dims[1] // 2, i_dims[0] // 2]) == pytest.approx(10.0)
    finally:
        ct.cleanup()
        w.close()
