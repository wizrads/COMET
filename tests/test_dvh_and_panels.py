"""Regression and performance tests for DVH, Collimator, Monte Carlo, Profile, and PDF export.

Covers:
  - TPS-003: Unnormalized low-dose raw TOPAS grids plot non-empty DVH curves
    while >= 1 Gy clinical plans retain the 0.01 Gy sub-clinical floor.
  - TPS-004: Small nonzero dose statistics render cleanly in scientific notation
    instead of rounding to 0.000 in tables, profiles, and PDF exports.
  - Speed / caching: Structure checkbox toggles, tab re-entry, and dose-scale
    changes reuse cached resampled masks without re-running vtkImageReslice.
  - Collimator BEV: Boundary-touching masks close cleanly, DRR/contour caches
    avoid redundant volume scans, and Send to Monte Carlo activates position shift.
  - Theme switching: DVH, Collimator, Monte Carlo, and ProfileWindow live-update
    cleanly across dark and light modes via on_theme_changed().
"""

from __future__ import annotations

import os
from types import SimpleNamespace
import warnings

import matplotlib as mpl
import matplotlib.colors as mcolors
import numpy as np
import pytest
import vtk
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from vtk.util import numpy_support

from test_ui_smooth import REPO, _app, _settle  # sets QT_API / QVTKRWIBase first

import theme
import utils
from main_window import MainWindow
from panels.collimator import (
    _simplify_rdp,
    _simplify_vw,
    cross_section_loops_from_mask,
    cross_section_polygon_from_mask,
)
from panels.dvh import DOSE_THRESHOLD_GY, adaptive_dose_floor
from panels.figures import (
    DVH_X_PAD_FRAC,
    DVH_Y_BOTTOM_PCT,
    _build_drvh_figure,
    _build_dvh_figure,
    export_dvh_pdf,
    format_dose_stat,
)
from panels.profile_window import ProfileWindow


def _make_vtk_mask(dims, spacing, origin, x_sl, y_sl, z_sl):
    vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    vol[z_sl, y_sl, x_sl] = 1
    img = vtk.vtkImageData()
    img.SetDimensions(*dims)
    img.SetSpacing(*spacing)
    img.SetOrigin(*origin)
    img.GetPointData().SetScalars(
        numpy_support.numpy_to_vtk(
            np.ascontiguousarray(vol).ravel(),
            deep=True,
            array_type=vtk.VTK_UNSIGNED_CHAR,
        )
    )
    return img


def _make_vtk_ct(dims, spacing, origin):
    vol = np.linspace(-800, 600, dims[0] * dims[1] * dims[2], dtype=np.int16).reshape(
        dims[2], dims[1], dims[0]
    )
    img = vtk.vtkImageData()
    img.SetDimensions(*dims)
    img.SetSpacing(*spacing)
    img.SetOrigin(*origin)
    img.GetPointData().SetScalars(
        numpy_support.numpy_to_vtk(
            np.ascontiguousarray(vol).ravel(),
            deep=True,
            array_type=vtk.VTK_SHORT,
        )
    )
    return img


@pytest.fixture
def win():
    app = _app()
    w = MainWindow()
    w.show()
    _settle(app)
    yield w
    w.ct_panel.cleanup()
    w.close()


def test_adaptive_dose_floor_and_formatter():
    # TPS-003 floor scaling
    assert adaptive_dose_floor(0.0) == 0.0
    assert adaptive_dose_floor(30.0) == DOSE_THRESHOLD_GY
    assert adaptive_dose_floor(1.0) == DOSE_THRESHOLD_GY
    low_floor = adaptive_dose_floor(0.000531438)
    assert 0.0 < low_floor < 1e-6

    # TPS-004 adaptive formatting
    assert format_dose_stat(0.0) == "0.000"
    assert format_dose_stat(-0.0) == "0.000"
    assert format_dose_stat(0.000379371) == "3.79e-04"
    assert format_dose_stat(1.32645e-07) == "1.33e-07"
    assert format_dose_stat(0.01) == "0.010"
    assert format_dose_stat(30.0) == "30.000"


def test_low_dose_raw_topas_dvh_and_table_precision(win, tmp_path):
    """TPS-003 & TPS-004: sub-mGy raw TOPAS dose plots curves and formats stats."""
    ct = win.ct_panel
    dvh = win.dvh_panel

    dims = (24, 24, 16)
    spacing = (0.5, 0.5, 1.0)
    origin = (0.0, 0.0, 0.0)

    ptv_mask = _make_vtk_mask(dims, spacing, origin, slice(8, 16), slice(8, 16), slice(4, 12))
    oar_mask = _make_vtk_mask(dims, spacing, origin, slice(2, 8), slice(2, 8), slice(2, 10))
    ct.structures = {
        "PTV": {"vtk_mask": ptv_mask, "color": (1.0, 0.2, 0.2)},
        "Left_lung": {"vtk_mask": oar_mask, "color": (1.0, 1.0, 1.0)},
    }

    # Realistic sub-mGy raw 40-replay TOPAS dose (~0.38 - 0.53 mGy in PTV)
    rng = np.random.default_rng(42)
    dose_raw = np.zeros((dims[2], dims[1], dims[0]), dtype=np.float32)
    dose_raw[4:12, 8:16, 8:16] = rng.uniform(0.00037, 0.00053, size=(8, 8, 8)).astype(np.float32)
    dose_raw[2:10, 2:8, 2:8] = rng.uniform(0.0, 0.00012, size=(8, 6, 6)).astype(np.float32)

    ct._dose_raw = dose_raw
    ct._dose_origin_lps = origin
    ct._dose_spacing = spacing
    ct._dose_dims = dims
    ct.dose_scale_spin.blockSignals(True)
    ct.dose_scale_spin.setValue(1.0)
    ct.dose_scale_spin.blockSignals(False)

    assert dvh.load_from_ct() is True
    assert set(dvh._dvhs) == {"PTV", "Left_lung"}

    # TPS-003: Plot must actually draw curves instead of discarding everything < 0.01 Gy
    assert len(dvh._plot_data) == 2
    ax = dvh.figure.axes[0]
    line_labels = [ln.get_label() for ln in ax.lines if not ln.get_label().startswith("_")]
    assert line_labels == ["PTV", "Left_lung"]

    # Differential mode must also plot cleanly for low raw TOPAS dose
    dvh.dvh_type_combo.setCurrentIndex(1)
    assert len(dvh._plot_data) == 2
    dvh.dvh_type_combo.setCurrentIndex(0)

    # TPS-004: Table cells for PTV mean/max/D95/D50/D5 must not round to "0.000"
    assert dvh.metrics_table.rowCount() == 2
    ptv_cells = [dvh.metrics_table.item(0, col).text() for col in range(2, 8)]
    for text in ptv_cells:
        assert text != "0.000", f"small nonzero stat rounded to zero: {ptv_cells}"
        assert float(text) > 0.0

    # PDF export on low-dose raw TOPAS data succeeds and writes a valid file
    pdf_out = tmp_path / "raw_topas_dvh.pdf"
    export_dvh_pdf(str(pdf_out), dvh._dvhs, dvh._plot_data, title="Raw TOPAS")
    assert pdf_out.exists() and pdf_out.stat().st_size > 1000


def test_dvh_mask_caching_and_checkbox_toggling(win, monkeypatch):
    """Toggling checkboxes, re-showing tab, or rescaling dose avoids VTK mask re-resampling."""
    ct = win.ct_panel
    dvh = win.dvh_panel

    dims = (20, 20, 12)
    spacing = (0.5, 0.5, 1.0)
    origin = (0.0, 0.0, 0.0)
    ct.structures = {
        "ROI_A": {
            "vtk_mask": _make_vtk_mask(dims, spacing, origin, slice(4, 12), slice(4, 12), slice(2, 10)),
            "color": (0.2, 0.8, 0.4),
        },
        "ROI_B": {
            "vtk_mask": _make_vtk_mask(dims, spacing, origin, slice(8, 16), slice(8, 16), slice(2, 10)),
            "color": (0.3, 0.5, 1.0),
        },
    }
    ct._dose_raw = np.full((dims[2], dims[1], dims[0]), 2.5, dtype=np.float32)
    ct._dose_origin_lps = origin
    ct._dose_spacing = spacing
    ct._dose_dims = dims

    calls = []
    real_resample = utils.resample_mask_to_dose

    def _counted_resample(*args, **kwargs):
        calls.append(1)
        return real_resample(*args, **kwargs)

    monkeypatch.setattr(utils, "resample_mask_to_dose", _counted_resample)

    dvh.load_from_ct()
    assert len(calls) == 2

    # Uncheck ROI_A -> instant redraw, zero resample calls
    dvh.struct_list.item(0).setCheckState(Qt.Unchecked)
    assert len(calls) == 2
    assert [c["name"] for c in dvh._plot_data] == ["ROI_B"]
    assert dvh.metrics_table.rowCount() == 1

    # Re-enter DVH tab while ROI_A is unchecked -> zero resample calls, cache preserved
    dvh.load_from_ct()
    assert len(calls) == 2

    # Re-check ROI_A -> curve immediately reappears without needing Refresh!
    dvh.struct_list.item(0).setCheckState(Qt.Checked)
    assert len(calls) == 2
    assert [c["name"] for c in dvh._plot_data] == ["ROI_A", "ROI_B"]
    assert dvh.metrics_table.rowCount() == 2

    # Rescale dose (normalization) -> DVH recomputes numbers but reuses _mask_cache!
    ct.dose_scale_spin.blockSignals(True)
    ct.dose_scale_spin.setValue(10.0)
    ct.dose_scale_spin.blockSignals(False)
    dvh.load_from_ct()
    assert len(calls) == 2
    assert dvh._dvhs["ROI_A"]["mean"] == pytest.approx(25.0)

    # DRVH also reuses _mask_cache -> zero additional VTK resamples!
    dvh._recompute_drvh()
    assert len(calls) == 2
    assert set(dvh._drvhs) == {"ROI_A", "ROI_B"}


def test_collimator_boundary_closure_and_mc_handoff(win):
    """Boundary-touching masks close cleanly; Send to MC enables position override."""
    dims = (24, 24, 16)
    spacing = (0.5, 0.5, 1.0)
    origin = (-6.0, -6.0, -8.0)

    # Mask touches x=0 and z=0 boundaries
    edge_mask = _make_vtk_mask(dims, spacing, origin, slice(0, 8), slice(6, 14), slice(0, 8))
    pts = cross_section_polygon_from_mask(edge_mask, proj_axis_ijk=1)
    assert len(pts) >= 4

    ct = win.ct_panel
    cc = win.cc_panel
    mc = win.mc_panel

    ct.image = _make_vtk_ct(dims, spacing, origin)
    ct.F, ct.G, ct.N = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    ct.structures = {"Tumor": {"vtk_mask": edge_mask, "color": (1.0, 0.5, 0.1)}}
    ct.ptv_name = "Tumor"

    cc.sync_from_ct()
    assert len(cc.bev_points) >= 4
    assert cc._drr_cache is not None

    # Margin adjustment reuses DRR cache object
    cached_qimg = cc._drr_cache[1]
    cc.margin_spin.setValue(2.0)
    assert cc._drr_cache[1] is cached_qimg
    assert len(cc.bev_points) >= 4

    # Send to MC enables _apply_pos_cb and cleans up superseded temp .ap file
    mc._apply_pos_cb.setChecked(False)
    cc.push_cax_cb.setChecked(True)
    cc._on_send_to_mc()
    first_ap = cc._temp_ap_path
    assert first_ap and os.path.exists(first_ap)
    assert mc.aperture_sent is True
    assert mc._apply_pos_cb.isChecked() is True

    cc._on_send_to_mc()
    second_ap = cc._temp_ap_path
    assert second_ap and os.path.exists(second_ap)
    assert not os.path.exists(first_ap)
    os.unlink(second_ap)


def test_panels_survive_theme_toggle(win):
    """DVH, Collimator, Monte Carlo, and ProfileWindow update cleanly on dark/light switch."""
    app = _app()
    ct = win.ct_panel
    dvh = win.dvh_panel
    cc = win.cc_panel
    mc = win.mc_panel

    dims = (16, 16, 10)
    spacing = (0.5, 0.5, 1.0)
    origin = (0.0, 0.0, 0.0)
    ct.image = _make_vtk_ct(dims, spacing, origin)
    ct.F, ct.G, ct.N = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    ct.structures = {
        "PTV": {
            "vtk_mask": _make_vtk_mask(dims, spacing, origin, slice(4, 12), slice(4, 12), slice(2, 8)),
            "color": (1.0, 1.0, 1.0),
        }
    }
    ct.ptv_name = "PTV"
    ct._dose_raw = np.full((dims[2], dims[1], dims[0]), 0.00042, dtype=np.float32)
    ct._dose_origin_lps = origin
    ct._dose_spacing = spacing
    ct._dose_dims = dims

    dvh.load_from_ct()
    dvh._recompute_drvh()
    cc.sync_from_ct()

    profile = {
        "view": "Axial",
        "p0": (0.0, 0.0, 0.0),
        "p1": (5.0, 0.0, 0.0),
        "length_mm": 5.0,
        "distance": np.linspace(0.0, 5.0, 11),
        "points": [(x, 0.0, 0.0) for x in np.linspace(0.0, 5.0, 11)],
        "dose": np.linspace(0.0001, 0.0005, 11),
        "dose_label": "Dose (Gy)",
        "hu": np.linspace(-500.0, 200.0, 11),
    }
    prof_win = ProfileWindow(win, profile)
    prof_win._cb_hu.setChecked(True)

    try:
        for mode in ("light", "dark"):
            theme.apply_theme(app, mode)
            for p in (dvh, cc, mc, prof_win):
                p.on_theme_changed()
            cc.preview.grab()  # exercises BEVPreview.paintEvent in both modes
            _settle(app, 2)

            want_bg = mcolors.to_rgb(theme.current_colors()["bg"])
            want_card = mcolors.to_rgb(theme.current_colors()["card"])
            got_fig = dvh.figure.patch.get_facecolor()[:3]
            got_ax = dvh.figure.axes[0].get_facecolor()[:3]
            assert got_fig == pytest.approx(want_bg, abs=1e-2)
            assert got_ax == pytest.approx(want_card, abs=1e-2)
            assert "0.000" not in prof_win._stats_lbl.text()
    finally:
        prof_win.close()
        theme.apply_theme(app, "dark")


def test_real_topas_rtdose_unnormalized_dvh_not_blank(win):
    """End-to-end check on data/dose_20260504_155516.dcm at unnormalized scale 1.0."""
    ct_dir = os.path.join(REPO, "data", "MousePhantomCT")
    seg_path = os.path.join(REPO, "data", "testContours.nii.gz")
    dose_path = os.path.join(REPO, "data", "dose_20260504_155516.dcm")
    if not (os.path.isdir(ct_dir) and os.path.exists(seg_path) and os.path.exists(dose_path)):
        pytest.skip("shared test data not present")

    ct = win.ct_panel
    dvh = win.dvh_panel
    ct._load_path(ct_dir)
    ct._on_load_nifti_seg_path(seg_path)
    ct._on_load_rtdose_path(dose_path)

    assert dvh._dvhs
    assert len(dvh._plot_data) >= 1
    mean_cells = [
        dvh.metrics_table.item(r, 2).text()
        for r in range(dvh.metrics_table.rowCount())
    ]
    assert any(txt != "0.000" and float(txt) > 0.0 for txt in mean_cells)


def _icon_opaque_mean_luminance(action) -> float:
    img = action.icon().pixmap(24, 24).toImage()
    lums = []
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            if c.alpha() > 60:
                lums.append(0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue())
    assert lums, "expected non-empty toolbar icon"
    return float(np.mean(lums))


def test_clinical_typography_and_toolbar_icon_retinting(win):
    """Arial font stack, streamlined toolbar, light/dark icon tinting, and large stat formatting."""
    app = _app()
    dvh = win.dvh_panel

    assert mpl.rcParams["font.family"] == ["sans-serif"]
    assert mpl.rcParams["font.sans-serif"][0] == "Arial"
    assert mpl.rcParams["pdf.fonttype"] == 42
    assert mpl.rcParams["axes.unicode_minus"] is True

    # Large UHDR instantaneous dose rates format compactly in scientific notation
    assert format_dose_stat(1.08378e8, 1) == "1.08e+08"
    assert format_dose_stat(-2.5e6, 2) == "-2.50e+06"

    # Subplots and Customize actions are hidden on both DVH and DRVH toolbars
    for tb in (dvh.toolbar, dvh.drvh_toolbar):
        for act in tb.actions():
            txt = (act.text() or "").strip().lower()
            if txt in {"subplots", "customize"}:
                assert not act.isVisible()

    home_act = next(a for a in dvh.toolbar.actions() if (a.text() or "").strip().lower() == "home")

    try:
        theme.apply_theme(app, "dark")
        dvh.on_theme_changed()
        dark_lum = _icon_opaque_mean_luminance(home_act)

        theme.apply_theme(app, "light")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dvh.on_theme_changed()
        tight_warnings = [w for w in caught if "Tight layout not applied" in str(w.message)]
        assert not tight_warnings
        light_lum = _icon_opaque_mean_luminance(home_act)

        # Dark theme tints icons light; light theme tints icons dark charcoal
        assert dark_lum > 150.0
        assert light_lum < 90.0
    finally:
        theme.apply_theme(app, "dark")
        dvh.on_theme_changed()


def test_dvh_and_drvh_visual_craft_reactivity_and_interactions(win):
    """103.5% ceiling, spines, live DRVH, table-curve highlighting, hover crosshair, and wheel zoom."""
    ct = win.ct_panel
    dvh = win.dvh_panel

    dims = (20, 20, 12)
    spacing = (0.5, 0.5, 1.0)
    origin = (0.0, 0.0, 0.0)
    ct.structures = {
        "PTV": {
            "vtk_mask": _make_vtk_mask(dims, spacing, origin, slice(6, 14), slice(6, 14), slice(3, 9)),
            "color": (1.0, 0.25, 0.25),
        },
        "Lung": {
            "vtk_mask": _make_vtk_mask(dims, spacing, origin, slice(2, 8), slice(2, 8), slice(2, 8)),
            "color": (0.2, 0.85, 0.9),
        },
    }
    dose_raw = np.zeros((dims[2], dims[1], dims[0]), dtype=np.float32)
    dose_raw[3:9, 6:14, 6:14] = 22.0
    dose_raw[2:8, 2:8, 2:8] = 6.0
    ct._dose_raw = dose_raw
    ct._dose_origin_lps = origin
    ct._dose_spacing = spacing
    ct._dose_dims = dims
    ct.prescription_dose = 20.0
    ct.dose_scale_spin.blockSignals(True)
    ct.dose_scale_spin.setValue(1.0)
    ct.dose_scale_spin.blockSignals(False)

    win.navigate_to("dvh")
    assert dvh.load_from_ct() is True

    ax = dvh.figure.axes[0]
    assert ax.get_ylim() == pytest.approx((DVH_Y_BOTTOM_PCT, 103.5))
    assert list(ax.get_yticks()) == [0, 20, 40, 60, 80, 100]
    assert ax.get_xlim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax.get_xlim()[1])
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    leg = ax.get_legend()
    assert leg is not None and not leg.get_frame_on()

    # Switching to DRVH tab auto-computes DRVH without requiring Compute button click
    dvh._drvhs.clear()
    dvh._right_tabs.setCurrentIndex(1)
    assert set(dvh._drvhs) == {"PTV", "Lung"}
    ax_dr = dvh.drvh_figure.axes[0]
    assert ax_dr.get_ylim() == pytest.approx((DVH_Y_BOTTOM_PCT, 103.5))
    assert ax_dr.get_xlim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax_dr.get_xlim()[1])
    assert list(ax_dr.get_yticks()) == [0, 20, 40, 60, 80, 100]

    # Changing pulse count live-updates DRVH metrics
    mdr_1p = dvh._drvhs["PTV"]["mean_mdr"]
    dvh._n_pulses_spin.setValue(10)
    assert dvh._drvhs["PTV"]["mean_mdr"] < mdr_1p

    # Table row click highlights curve across both DVH and DRVH and toggles off on repeat click
    assert dvh.drvh_table is dvh.drvh_metrics_table
    dvh._on_table_row_clicked(dvh.metrics_table, 0, 0)
    assert dvh._highlighted_struct == "PTV"
    assert dvh._dvh_curve_lines["PTV"].get_linewidth() == pytest.approx(3.0)
    assert dvh._dvh_curve_lines["Lung"].get_alpha() == pytest.approx(0.40)
    assert dvh._drvh_curve_lines["PTV"].get_linewidth() == pytest.approx(3.0)

    dvh._on_table_row_clicked(dvh.metrics_table, 0, 0)
    assert dvh._highlighted_struct is None
    assert dvh._dvh_curve_lines["PTV"].get_linewidth() == pytest.approx(2.1)
    assert dvh._dvh_curve_lines["Lung"].get_alpha() == pytest.approx(1.0)

    # Hover crosshair shows exact interpolated readout and hides when leaving axes
    dvh._on_hover(SimpleNamespace(inaxes=ax, xdata=10.0, ydata=90.0))
    assert dvh._annot.get_visible() is True
    assert "PTV" in dvh._annot.get_text()
    dvh._on_hover(SimpleNamespace(inaxes=None, xdata=None, ydata=None))
    assert dvh._annot.get_visible() is False

    # Scroll-wheel zoom narrows xlim and double-click restores home limits
    full_xlim = ax.get_xlim()
    dvh._on_plot_scroll(
        SimpleNamespace(inaxes=ax, xdata=12.0, button="up"),
        dvh.figure,
        dvh.canvas,
        "dvh",
    )
    assert ax.get_xlim()[1] < full_xlim[1]
    dvh._on_plot_click(
        SimpleNamespace(inaxes=ax, dblclick=True),
        dvh.figure,
        dvh.canvas,
        "dvh",
    )
    assert ax.get_xlim() == pytest.approx(full_xlim)


def test_dvh_drvh_spine_clearance_and_zero_dose_step(win, tmp_path):
    """Partial zero-dose ROIs step crisply at x=0 with unclipped spine clearance, >=0 ticks, zoom preservation, and PDF export."""
    import matplotlib.pyplot as plt

    ct = win.ct_panel
    dvh = win.dvh_panel

    dims = (10, 10, 10)
    spacing = (0.5, 0.5, 1.0)
    origin = (0.0, 0.0, 0.0)
    # Two 100-voxel ROIs: CyanROI has 58% positive dose (42% exact 0), RedROI has 28% positive dose (72% exact 0)
    ct.structures = {
        "CyanROI": {
            "vtk_mask": _make_vtk_mask(dims, spacing, origin, slice(0, 10), slice(0, 10), slice(0, 1)),
            "color": (0.0, 0.95, 1.0),
        },
        "RedROI": {
            "vtk_mask": _make_vtk_mask(dims, spacing, origin, slice(0, 10), slice(0, 10), slice(2, 3)),
            "color": (1.0, 0.15, 0.15),
        },
    }
    dose_raw = np.zeros((dims[2], dims[1], dims[0]), dtype=np.float32)
    cyan_slice = np.zeros(100, dtype=np.float32)
    cyan_slice[:58] = np.linspace(2.0, 18.0, 58, dtype=np.float32)
    red_slice = np.zeros(100, dtype=np.float32)
    red_slice[:28] = np.linspace(1.5, 14.0, 28, dtype=np.float32)
    dose_raw[0] = cyan_slice.reshape(10, 10)
    dose_raw[2] = red_slice.reshape(10, 10)

    ct._dose_raw = dose_raw
    ct._dose_origin_lps = origin
    ct._dose_spacing = spacing
    ct._dose_dims = dims
    ct.prescription_dose = 20.0
    ct.dose_scale_spin.blockSignals(True)
    ct.dose_scale_spin.setValue(1.0)
    ct.dose_scale_spin.blockSignals(False)

    win.navigate_to("dvh")
    assert dvh.load_from_ct() is True
    dvh._recompute_drvh(switch_tab=False)

    # 1. Crisp vertical zero-dose & zero-rate step at 0.0 with ICRU 83 100% total-volume normalization
    for name, expected_pos_pct in (("CyanROI", 58.0), ("RedROI", 28.0)):
        c_dvh = dvh._dvhs[name]
        assert c_dvh["dose"][0] == 0.0
        assert 0.0 < c_dvh["dose"][1] <= c_dvh["max"] * 1e-7
        assert c_dvh["volume_pct"][0] == pytest.approx(100.0)
        assert c_dvh["volume_pct"][1] == pytest.approx(expected_pos_pct)
        assert c_dvh["volume_pct"][-1] == pytest.approx(0.0)

        c_drvh = dvh._drvhs[name]
        assert c_drvh["dr"][0] == 0.0
        assert 0.0 < c_drvh["dr"][1] <= c_drvh["max_mdr"] * 1e-7
        assert c_drvh["volume_pct"][0] == pytest.approx(100.0)
        assert c_drvh["volume_pct"][1] == pytest.approx(expected_pos_pct)
        assert c_drvh["volume_pct"][-1] == pytest.approx(0.0)

    def _assert_visible_ticks_nonnegative(axis_obj):
        x0, x1 = axis_obj.get_xlim()
        y0, y1 = axis_obj.get_ylim()
        vis_x = [t for t in axis_obj.get_xticks() if x0 - 1e-12 <= t <= x1 + 1e-12]
        vis_y = [t for t in axis_obj.get_yticks() if y0 - 1e-12 <= t <= y1 + 1e-12]
        assert vis_x and all(t >= -1e-12 for t in vis_x), f"negative visible xtick in {vis_x}"
        assert vis_y and all(t >= -1e-12 for t in vis_y), f"negative visible ytick in {vis_y}"

    # 2. Relative cumulative DVH & DRVH spine clearance and visible ticks >= 0
    ax = dvh.figure.axes[0]
    assert ax.get_xlim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax.get_xlim()[1])
    assert ax.get_ylim() == pytest.approx((DVH_Y_BOTTOM_PCT, 103.5))
    _assert_visible_ticks_nonnegative(ax)

    ax_dr = dvh.drvh_figure.axes[0]
    assert ax_dr.get_xlim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax_dr.get_xlim()[1])
    assert ax_dr.get_ylim() == pytest.approx((DVH_Y_BOTTOM_PCT, 103.5))
    _assert_visible_ticks_nonnegative(ax_dr)

    # 3. Wheel-zoom preserves exact 1.8% left spine clearance and restores home[0] on full zoom-out
    home_xlim = ax.get_xlim()
    for _ in range(4):
        dvh._on_plot_scroll(
            SimpleNamespace(inaxes=ax, xdata=0.0, button="up"),
            dvh.figure,
            dvh.canvas,
            "dvh",
        )
        zx0, zx1 = ax.get_xlim()
        assert zx0 == pytest.approx(-DVH_X_PAD_FRAC * zx1)
        _assert_visible_ticks_nonnegative(ax)
    for _ in range(8):
        dvh._on_plot_scroll(
            SimpleNamespace(inaxes=ax, xdata=0.0, button="down"),
            dvh.figure,
            dvh.canvas,
            "dvh",
        )
    assert ax.get_xlim() == pytest.approx(home_xlim)

    # 4. Absolute volume & Differential modes: spine clearance, >=0 ticks, no 0->eps gradient spike
    dvh.vol_axis_combo.setCurrentIndex(1)  # Absolute (cm³)
    ax_abs = dvh.figure.axes[0]
    assert ax_abs.get_xlim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax_abs.get_xlim()[1])
    assert ax_abs.get_ylim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax_abs.get_ylim()[1])
    _assert_visible_ticks_nonnegative(ax_abs)

    dvh.dvh_type_combo.setCurrentIndex(1)  # Differential
    ax_diff = dvh.figure.axes[0]
    assert ax_diff.get_xlim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax_diff.get_xlim()[1])
    assert ax_diff.get_ylim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax_diff.get_ylim()[1])
    _assert_visible_ticks_nonnegative(ax_diff)
    for curve in dvh._plot_data:
        assert curve["x"][0] >= DOSE_THRESHOLD_GY
        assert np.all(np.isfinite(curve["y"])) and float(np.max(np.abs(curve["y"]))) < 100.0

    # Restore relative cumulative mode and verify PDF builders + export_dvh_pdf
    dvh.vol_axis_combo.setCurrentIndex(0)
    dvh.dvh_type_combo.setCurrentIndex(0)

    fig_dvh = _build_dvh_figure(dvh._dvhs, dvh._plot_data, ylabel="Volume (%)")
    try:
        ax_pdf_dvh = fig_dvh.axes[0]
        assert ax_pdf_dvh.get_xlim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax_pdf_dvh.get_xlim()[1])
        assert ax_pdf_dvh.get_ylim() == pytest.approx((DVH_Y_BOTTOM_PCT, 103.5))
    finally:
        plt.close(fig_dvh)

    fig_dvh_abs = _build_dvh_figure(dvh._dvhs, dvh._plot_data, ylabel="Volume (cm³)")
    try:
        ax_pdf_abs = fig_dvh_abs.axes[0]
        assert ax_pdf_abs.get_xlim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax_pdf_abs.get_xlim()[1])
        assert ax_pdf_abs.get_ylim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax_pdf_abs.get_ylim()[1])
    finally:
        plt.close(fig_dvh_abs)

    fig_drvh = _build_drvh_figure(dvh._drvhs, dvh._drvh_plot_data, uhdr_threshold=40.0)
    try:
        ax_pdf_dr = fig_drvh.axes[0]
        assert ax_pdf_dr.get_xlim()[0] == pytest.approx(-DVH_X_PAD_FRAC * ax_pdf_dr.get_xlim()[1])
        assert ax_pdf_dr.get_ylim() == pytest.approx((DVH_Y_BOTTOM_PCT, 103.5))
    finally:
        plt.close(fig_drvh)

    pdf_out = tmp_path / "spine_clearance_dvh_drvh.pdf"
    export_dvh_pdf(
        str(pdf_out),
        dvh._dvhs,
        dvh._plot_data,
        drvhs=dvh._drvhs,
        drvh_plot_data=dvh._drvh_plot_data,
        uhdr_threshold=40.0,
        title="Spine Clearance QA",
    )
    assert pdf_out.exists() and pdf_out.stat().st_size > 2000


def test_collimator_rdp_vw_multiloop_and_bev_portal_interactions(win):
    """Pure-NumPy RDP/VW simplification, multi-loop contours, LPS orientation, and BEV zoom/pan/hover."""
    # Closed circle with 120 dense points simplifies cleanly under both pure-NumPy RDP and VW
    theta = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    ring = [(10.0 * float(np.cos(t)), 6.0 * float(np.sin(t))) for t in theta]
    ring.append(ring[0])
    rdp_pts = _simplify_rdp(ring, 0.25)
    vw_pts = _simplify_vw(ring, 0.25)
    assert 6 <= len(rdp_pts) < 60
    assert 6 <= len(vw_pts) < 80

    # Disconnected bilateral mask produces 2 distinct contour loops (no cross-loop jump chord)
    dims = (32, 16, 24)
    spacing = (0.5, 0.5, 0.5)
    origin = (-8.0, -4.0, -6.0)
    vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    vol[6:18, 4:12, 3:10] = 1
    vol[6:18, 4:12, 22:29] = 1
    two_island_mask = vtk.vtkImageData()
    two_island_mask.SetDimensions(*dims)
    two_island_mask.SetSpacing(*spacing)
    two_island_mask.SetOrigin(*origin)
    two_island_mask.GetPointData().SetScalars(
        numpy_support.numpy_to_vtk(vol.ravel(), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    )
    loops = cross_section_loops_from_mask(two_island_mask, proj_axis_ijk=1)
    assert len(loops) == 2

    ct = win.ct_panel
    cc = win.cc_panel
    ct.image = _make_vtk_ct(dims, spacing, origin)
    ct.F, ct.G, ct.N = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    ct.structures = {"Bilateral": {"vtk_mask": two_island_mask, "color": (0.2, 0.9, 1.0)}}
    ct.ptv_name = "Bilateral"

    win.navigate_to("cc")
    cc.sync_from_ct()
    assert len(cc.preview._original_loops) == 2
    assert cc.preview._orient_labels == {"L": "R", "R": "L", "T": "S", "B": "I"}

    # Switching simplify_combo across None -> RDP -> Visvalingam-Whyatt never crashes on NumPy 2.x
    for mode in ("None", "RDP", "Visvalingam-Whyatt"):
        cc.simplify_combo.setCurrentText(mode)
        assert len(cc.bev_points) >= 4

    # Interactive wheel zoom, drag pan, live cursor (X, Y) mm readout, and double-click reset
    prv = cc.preview
    prv.resize(520, 440)
    center = prv._portal_rect().center()
    wheel = QWheelEvent(
        center,
        prv.mapToGlobal(center.toPoint()),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.NoButton,
        Qt.NoModifier,
        Qt.NoScrollPhase,
        False,
    )
    prv.wheelEvent(wheel)
    assert prv._zoom > 1.0

    p0 = QPointF(center.x(), center.y())
    p1 = QPointF(center.x() + 24.0, center.y() - 16.0)
    press = QMouseEvent(QEvent.MouseButtonPress, p0, prv.mapToGlobal(p0.toPoint()), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    move = QMouseEvent(QEvent.MouseMove, p1, prv.mapToGlobal(p1.toPoint()), Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
    rel = QMouseEvent(QEvent.MouseButtonRelease, p1, prv.mapToGlobal(p1.toPoint()), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
    prv.mousePressEvent(press)
    prv.mouseMoveEvent(move)
    prv.mouseReleaseEvent(rel)
    assert prv._pan_mm != (0.0, 0.0)
    assert prv._hover_mm is not None
    assert not prv.grab().isNull()

    prv.reset_view()
    assert prv._zoom == pytest.approx(1.0)
    assert prv._pan_mm == (0.0, 0.0)


