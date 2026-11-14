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

import matplotlib.colors as mcolors
import numpy as np
import pytest
import vtk
from PySide6.QtCore import Qt
from vtk.util import numpy_support

from test_ui_smooth import REPO, _app, _settle  # sets QT_API / QVTKRWIBase first

import theme
import utils
from main_window import MainWindow
from panels.collimator import cross_section_polygon_from_mask
from panels.dvh import DOSE_THRESHOLD_GY, adaptive_dose_floor
from panels.figures import export_dvh_pdf, format_dose_stat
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

