"""Comprehensive physics, registration, UI, and export tests for 2D Film Gamma Analysis."""

from __future__ import annotations

import os
from pathlib import Path
import time

from matplotlib.backend_bases import MouseEvent
import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator
from scipy.special import erfc
import SimpleITK as sitk

from test_ui_smooth import _app, _settle  # noqa: E402  (sets QT_API + VTK base first)

from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QCheckBox,
    QComboBox,
    QLabel,
    QPushButton,
)

import theme  # noqa: E402
from main_window import MainWindow  # noqa: E402
from panels.gamma_window import (  # noqa: E402
    CAL_AUTO_FIT,
    CAL_POLYNOMIAL,
    CAL_RELATIVE,
    CHANNEL_BLUE,
    CHANNEL_GREEN,
    CHANNEL_LUMINANCE,
    CHANNEL_RAW,
    CHANNEL_RED,
    NORM_GLOBAL,
    NORM_LOCAL,
    PROFILE_X,
    PROFILE_Y,
    GammaWindow,
    _robust_ref_dose,
    extract_coronal_reference_dose,
)
import session  # noqa: E402
from test_tps_terminology import FORBIDDEN_UI_SUBSTRINGS as _BASE_FORBIDDEN_UI_SUBSTRINGS  # noqa: E402

FORBIDDEN_UI_SUBSTRINGS = (
    *_BASE_FORBIDDEN_UI_SUBSTRINGS,
    *(() if "→" in _BASE_FORBIDDEN_UI_SUBSTRINGS else ("→",)),
)


def _write_coronal_test_ct(
    path,
    shape_zyx=(64, 24, 64),
    spacing=(0.25, 0.40, 0.25),
    origin=(-7.875, -4.6, -7.875),
):
    """Write a canonical LPS small-animal CT phantom (~16 × 9.6 × 16 mm)."""
    arr = np.full(shape_zyx, -900, dtype=np.int16)
    arr[8:56, 4:20, 8:56] = 45
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    sitk.WriteImage(img, str(path))


def _install_asymmetric_flash_beam_dose(ct, peak_gy: float = 10.0):
    """Populate ct._dose_raw with a realistic collimated FLASH beam with off-axis lobe.

    Making the beam slightly asymmetric in both X (Left-Right) and Z (Inf-Sup)
    ensures any sign error in X/Y offset, Flip H, Flip V, or Rotation is caught.
    """
    dims = ct.image.GetDimensions()  # (nx, ny, nz)
    sp = ct.image.GetSpacing()
    ori = ct.image.GetOrigin()
    cx, cy, cz = ct.image.GetCenter()

    xs = (ori[0] + np.arange(dims[0], dtype=np.float64) * sp[0]) - cx
    ys = (ori[1] + np.arange(dims[1], dtype=np.float64) * sp[1]) - cy
    zs = (ori[2] + np.arange(dims[2], dtype=np.float64) * sp[2]) - cz
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")

    # Main 6 × 6 mm collimated field centered near phantom center + asymmetric corner lobe
    main_field = (
        0.25
        * erfc((np.abs(xx + 0.6) - 2.8) / 0.55)
        * erfc((np.abs(zz - 0.5) - 2.6) / 0.55)
    )
    lobe = 0.55 * np.exp(-(((xx - 1.8) ** 2 + (zz + 1.6) ** 2) / (2.0 * 0.95**2)))
    depth_falloff = np.exp(-0.015 * yy)
    dose_gy = peak_gy * np.clip(main_field + lobe, 0.0, 1.15) * depth_falloff

    # Store as raw unscaled MC Gy/history and set scale spinbox so Gy product = dose_gy
    raw_factor = 1.0e-5
    ct._dose_raw = (dose_gy * raw_factor).astype(np.float32)
    ct._dose_dims = dims
    ct._dose_spacing = sp
    ct._dose_origin_lps = np.array(ori, dtype=float)
    ct.dose_scale_spin.setValue(1.0 / raw_factor)
    ct._rebuild_dose_vtk()
    ct._setup_dose_overlays()


def _save_rgba_bottom_up_png(rgba_bottom_up: np.ndarray, path) -> str:
    """Save a bottom-up (H, W, 4) uint8 RGBA array to PNG (top-down on disk)."""
    top_down = np.ascontiguousarray(np.flipud(rgba_bottom_up), dtype=np.uint8)
    h, w, _ = top_down.shape
    qimg = QImage(top_down.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
    assert qimg.save(str(path))
    return str(path)


def _synthesize_ebt3_film_png(
    ct,
    out_path,
    *,
    pixel_size: float = 0.12,
    width: int = 121,
    height: int = 121,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    rotation_deg: float = 0.0,
    flip_h: bool = False,
    flip_v: bool = False,
    cal_a: float = 20.0,
    cal_b: float = 0.0,
    cal_n: float = 2.0,
) -> str:
    """Synthesize a realistic scanned EBT3 RGB film image from the Coronal RT Dose plane.

    Applies the exact forward ``vtkImageActor`` registration transform so that
    registering the saved PNG with ``(pixel_size, offset_x, offset_y, rotation_deg,
    flip_h, flip_v)`` aligns it back to the Coronal dose slice.
    """
    ref = extract_coronal_reference_dose(ct)
    rgi = RegularGridInterpolator(
        (ref["y_ref_mm"], ref["x_ref_mm"]),
        ref["dose_ref"],
        bounds_error=False,
        fill_value=0.0,
    )

    u = (np.arange(width, dtype=np.float64) - 0.5 * (width - 1)) * pixel_size
    v = (np.arange(height, dtype=np.float64) - 0.5 * (height - 1)) * pixel_size
    vv, uu = np.meshgrid(v, u, indexing="ij")

    sx = -1.0 if flip_h else 1.0
    sy = -1.0 if flip_v else 1.0
    th = np.deg2rad(rotation_deg)
    c_th, s_th = np.cos(th), np.sin(th)
    tx = ref["center_x"] + offset_x
    ty = ref["center_y"] + offset_y

    xw = tx + c_th * (sx * uu) - s_th * (sy * vv)
    yw = ty + s_th * (sx * uu) + c_th * (sy * vv)
    d_film = np.maximum(rgi((yw, xw)), 0.0)

    # Invert D = cal_a * netOD + cal_b * netOD^cal_n onto optical density
    od_lut = np.linspace(0.0, 1.5, 8000)
    d_lut = cal_a * od_lut + cal_b * np.power(od_lut, cal_n)
    net_od = np.interp(d_film, d_lut, od_lut)

    i0 = 242.0
    red = np.clip(np.round(i0 * np.power(10.0, -net_od)), 1, 255).astype(np.uint8)
    green = np.clip(np.round(i0 * np.power(10.0, -0.62 * net_od)), 1, 255).astype(np.uint8)
    blue = np.clip(np.round(i0 * np.power(10.0, -0.32 * net_od)), 1, 255).astype(np.uint8)
    alpha = np.full_like(red, 255, dtype=np.uint8)
    rgba_bu = np.stack([red, green, blue, alpha], axis=-1)
    return _save_rgba_bottom_up_png(rgba_bu, out_path)


@pytest.fixture
def film_ct_env(tmp_path):
    app = _app()
    ct_file = tmp_path / "coronal_phantom.nii.gz"
    _write_coronal_test_ct(ct_file)

    win = MainWindow()
    win.resize(1280, 840)
    win.show()
    win.navigate_to("ct")
    _settle(app)

    ct = win.ct_panel
    ct._load_path(str(ct_file))
    _settle(app, 6)
    _install_asymmetric_flash_beam_dose(ct, peak_gy=10.0)
    _settle(app, 4)

    yield app, win, ct, tmp_path

    if getattr(ct, "_gamma_window", None) is not None:
        ct._gamma_window.close()
    ct.cleanup()
    win.close()
    theme.apply_theme(app, "dark")
    _settle(app, 2)


def test_aligned_ebt3_film_high_pass_rate_and_4mm_shift_drops_sharply(film_ct_env):
    app, _win, ct, tmp_path = film_ct_env

    film_png = _synthesize_ebt3_film_png(
        ct, tmp_path / "ebt3_aligned.png", pixel_size=0.12, cal_a=20.0, cal_b=0.0
    )
    ct._on_load_rcf_image_path(film_png)
    assert ct.rcf_rgba is not None
    assert ct.rcf_rgba.shape == (121, 121, 4)
    assert ct.rcf_rgba.dtype == np.uint8

    ct.rcf_pixel_size_spin.setValue(0.12)
    ct.rcf_offset_x_spin.setValue(0.0)
    ct.rcf_offset_y_spin.setValue(0.0)
    ct.rcf_rotation_spin.setValue(0.0)
    ct._set_rcf_film_depth()

    # Even if Dose Rate wash is active in CT viewer, Gamma Analysis must extract pure Gy!
    ct._dose_rate_Ttotal = 0.004
    ct.dose_display_combo.setCurrentText("Dose Rate (Wash)")
    _settle(app)

    t0 = time.perf_counter()
    gw: GammaWindow = ct._on_open_rcf_gamma()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert gw is not None and gw.isVisible()
    assert gw.evaluated_points > 100
    assert gw.pass_rate >= 98.0, f"Expected >= 98% aligned pass rate, got {gw.pass_rate:.2f}%"
    assert gw.mean_gamma < 0.25
    # Verify reference dose stayed in Gy (~11.5 Gy peak), not divided by 0.004 s (~2866 Gy/s)
    assert float(np.nanmax(gw.last_result.dose_ref)) == pytest.approx(11.465, rel=0.05)
    assert dt_ms < 1500.0  # Window build + first compute

    # Pure recompute timing check (< 250 ms)
    t1 = time.perf_counter()
    gw.refresh_from_ct(force=True)
    recompute_ms = (time.perf_counter() - t1) * 1000.0
    assert recompute_ms < 250.0, f"Expected gamma recompute < 250 ms, took {recompute_ms:.1f} ms"

    # (b) Shifting rcf_offset_x_spin by +4.0 mm live-refreshes GammaWindow and drops pass rate < 70%
    ct.rcf_offset_x_spin.setValue(4.0)
    _settle(app)
    assert gw.pass_rate < 70.0, f"Expected < 70% pass rate after 4 mm shift, got {gw.pass_rate:.2f}%"
    assert gw.mean_gamma > 1.0

    # Restoring registration brings pass rate back >= 98%
    ct.rcf_offset_x_spin.setValue(0.0)
    _settle(app)
    assert gw.pass_rate >= 98.0

    # Clearing film clears rcf_rgba and updates open GammaWindow cleanly without error
    ct._clear_rcf_overlay()
    assert ct.rcf_rgba is None
    assert gw.last_result is None


def test_rotation_flips_channels_local_gamma_and_tg235_calibration(film_ct_env):
    app, _win, ct, tmp_path = film_ct_env

    # Synthesize a non-linear TG-235 EBT3 film (D = 9.5 * netOD + 14.0 * netOD^2.1)
    # rotated by +22.5 deg and flipped horizontally & vertically!
    film_png = _synthesize_ebt3_film_png(
        ct,
        tmp_path / "ebt3_rot_flip_poly.png",
        pixel_size=0.10,
        width=141,
        height=141,
        offset_x=1.2,
        offset_y=-0.8,
        rotation_deg=22.5,
        flip_h=True,
        flip_v=True,
        cal_a=9.5,
        cal_b=14.0,
        cal_n=2.1,
    )
    ct._on_load_rcf_image_path(film_png)
    ct.rcf_pixel_size_spin.setValue(0.10)
    ct.rcf_offset_x_spin.setValue(1.2)
    ct.rcf_offset_y_spin.setValue(-0.8)
    ct.rcf_rotation_spin.setValue(22.5)
    ct.rcf_flip_h_cb.setChecked(True)
    ct.rcf_flip_v_cb.setChecked(True)
    ct._set_rcf_film_depth()

    gw = ct._on_open_rcf_gamma()
    _settle(app)

    # Configure exact TG-235 polynomial calibration D = 9.5·netOD + 14.0·netOD^2.1
    gw.calibration_combo.setCurrentText(CAL_POLYNOMIAL)
    assert not gw._cal_params_widget.isHidden()
    gw.cal_a_spin.setValue(9.5)
    gw.cal_b_spin.setValue(14.0)
    gw.cal_n_spin.setValue(2.1)
    _settle(app)

    assert gw.pass_rate >= 98.0, (
        f"Expected >= 98% with exact rotation/flip/TG-235 calibration, got {gw.pass_rate:.2f}%"
    )

    # Wrong rotation sign (-22.5 deg on asymmetric beam) must drop pass rate markedly
    ct.rcf_rotation_spin.setValue(-22.5)
    _settle(app)
    assert gw.pass_rate < 80.0
    ct.rcf_rotation_spin.setValue(22.5)

    # Wrong Flip H or Flip V on asymmetric beam must also drop pass rate
    ct.rcf_flip_h_cb.setChecked(False)
    _settle(app)
    assert gw.pass_rate < 80.0
    ct.rcf_flip_h_cb.setChecked(True)

    ct.rcf_flip_v_cb.setChecked(False)
    _settle(app)
    assert gw.pass_rate < 85.0
    ct.rcf_flip_v_cb.setChecked(True)
    _settle(app)
    assert gw.pass_rate >= 98.0

    # Global vs Local gamma: introduce a 12% calibration under-response (cal_a=8.3, cal_b=12.0);
    # Local gamma must be stricter (higher mean gamma / lower pass rate) than Global in low-dose tails.
    gw.cal_a_spin.setValue(8.3)
    gw.cal_b_spin.setValue(12.0)
    gw.norm_type_combo.setCurrentText(NORM_GLOBAL)
    _settle(app)
    mean_global = gw.mean_gamma

    gw.norm_type_combo.setCurrentText(NORM_LOCAL)
    _settle(app)
    mean_local = gw.mean_gamma
    assert np.isfinite(mean_global) and np.isfinite(mean_local)
    assert mean_local > mean_global

    # Relative (% of Peak) and Auto Scale modes + all optical/raw channels compute cleanly
    gw.norm_type_combo.setCurrentText(NORM_GLOBAL)
    for cal_mode in (CAL_RELATIVE, CAL_AUTO_FIT):
        gw.calibration_combo.setCurrentText(cal_mode)
        _settle(app)
        assert gw.evaluated_points > 50
        assert np.isfinite(gw.pass_rate)

    for ch in (CHANNEL_GREEN, CHANNEL_BLUE, CHANNEL_LUMINANCE, CHANNEL_RAW, CHANNEL_RED):
        gw.channel_combo.setCurrentText(ch)
        _settle(app)
        assert gw.evaluated_points > 50
        assert np.isfinite(gw.pass_rate)

    # High-DPI scan downsampling guard (pixel_size = 0.03 mm/px < min(DTA/4, 0.20))
    ct.rcf_pixel_size_spin.setValue(0.03)
    t_hi = time.perf_counter()
    gw.refresh_from_ct(force=True)
    dt_hi_ms = (time.perf_counter() - t_hi) * 1000.0
    eval_dx = float(gw.last_result.x_eval_mm[1] - gw.last_result.x_eval_mm[0])
    assert eval_dx <= gw.dta_mm_spin.value() / 3.0 + 1e-6
    assert eval_dx >= 0.15  # Downsampled from 0.03 mm to ~0.20 mm
    assert dt_hi_ms < 250.0


def test_click_updates_1d_crosshair_theme_exports_and_terminology(film_ct_env):
    app, win, ct, tmp_path = film_ct_env

    film_png = _synthesize_ebt3_film_png(
        ct, tmp_path / "ebt3_click.png", pixel_size=0.12, cal_a=20.0, cal_b=0.0
    )
    ct._on_load_rcf_image_path(film_png)
    ct.rcf_pixel_size_spin.setValue(0.12)
    ct.rcf_offset_x_spin.setValue(0.0)
    ct.rcf_offset_y_spin.setValue(0.0)
    ct._set_rcf_film_depth()

    gw = ct._on_open_rcf_gamma()
    gw.canvas.draw()
    _settle(app)

    initial_xy = gw.crosshair_xy
    assert initial_xy is not None

    # Simulate clicking at (-2.1, +1.7) mm on the 2D Gamma Map (3rd 2D axes)
    ax_gamma = gw._2d_axes[2]
    disp_x, disp_y = ax_gamma.transData.transform((-2.1, 1.7))
    click_ev = MouseEvent(
        "button_press_event", gw.canvas, int(round(disp_x)), int(round(disp_y)), button=1
    )
    gw._on_canvas_click(click_ev)
    _settle(app)

    assert gw.crosshair_xy[0] == pytest.approx(-2.1, abs=0.08)
    assert gw.crosshair_xy[1] == pytest.approx(1.7, abs=0.08)
    assert gw.crosshair_xy != initial_xy
    assert f"Y = {gw.crosshair_xy[1]:.2f} mm" in gw._ax_prof.get_title()

    # Crosshair lines on all 3 2D maps moved to clicked (x, y)
    for hline, vline in gw._crosshair_lines:
        assert float(hline.get_ydata()[0]) == pytest.approx(gw.crosshair_xy[1], abs=1e-6)
        assert float(vline.get_xdata()[0]) == pytest.approx(gw.crosshair_xy[0], abs=1e-6)

    # Switch to vertical Y Profile -> title updates to clicked X coordinate
    gw.profile_axis_combo.setCurrentText(PROFILE_Y)
    _settle(app)
    assert f"X = {gw.crosshair_xy[0]:.2f} mm" in gw._ax_prof.get_title()
    assert gw._ax_prof.get_xlabel() == "Coronal Y (mm)"
    assert "→" not in gw._ax_prof.get_xlabel()
    gw.profile_axis_combo.setCurrentText(PROFILE_X)
    _settle(app)
    assert gw._ax_prof.get_xlabel() == "Coronal X (mm)"

    # Verify balanced 2-row clinical layout: 3 side-by-side 2D maps on top, full-width 1D profile below
    gw.canvas.draw()
    b_ref, b_film, b_gamma = [ax.get_position() for ax in gw._2d_axes]
    b_prof = gw._ax_prof.get_position()
    assert b_ref.x0 < b_film.x0 < b_gamma.x0
    assert abs(b_ref.y0 - b_film.y0) < 0.02 and abs(b_film.y0 - b_gamma.y0) < 0.02
    assert b_prof.y1 < b_ref.y0
    assert b_prof.width > 0.80  # Full-width bottom profile row

    # Theme toggle updates GammaWindow cleanly via QApplication.topLevelWidgets()
    win._on_toggle_theme()
    _settle(app)
    win._on_toggle_theme()
    _settle(app)

    # CSV and publication PDF exports produce valid non-empty files
    csv_out = tmp_path / "gamma_out.csv"
    pdf_out = tmp_path / "gamma_report.pdf"
    gw.export_gamma_csv(str(csv_out))
    gw.export_gamma_pdf(str(pdf_out))
    assert os.path.getsize(csv_out) > 250
    assert os.path.getsize(pdf_out) > 2000
    with open(pdf_out, "rb") as f:
        assert f.read(4) == b"%PDF"

    # Strict clinical TPS terminology & no-arrow check across GammaWindow title, axes, widgets & combos
    assert "→" in FORBIDDEN_UI_SUBSTRINGS
    for bad in FORBIDDEN_UI_SUBSTRINGS:
        assert bad not in gw.windowTitle(), f"Forbidden {bad!r} in windowTitle: {gw.windowTitle()!r}"
    for ax in [*gw._2d_axes, gw._ax_prof]:
        for axis_txt in (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()):
            assert "→" not in axis_txt, f"Arrow in GammaWindow axis text: {axis_txt!r}"
            for bad in FORBIDDEN_UI_SUBSTRINGS:
                assert bad not in axis_txt, f"Forbidden {bad!r} in GammaWindow axis text: {axis_txt!r}"
    for ax_2d in gw._2d_axes:
        assert ax_2d.get_xlabel() == "Coronal X (mm)"
        assert ax_2d.get_ylabel() == "Coronal Y (mm)"

    for cls in (QPushButton, QLabel, QCheckBox):
        for w_child in gw.findChildren(cls):
            for txt in (w_child.text().strip(), w_child.toolTip().strip()):
                if not txt:
                    continue
                for bad in FORBIDDEN_UI_SUBSTRINGS:
                    assert bad not in txt, f"Forbidden substring {bad!r} in GammaWindow: {txt!r}"
    for combo in gw.findChildren(QComboBox):
        for idx in range(combo.count()):
            item_txt = combo.itemText(idx)
            for bad in FORBIDDEN_UI_SUBSTRINGS:
                assert bad not in item_txt, f"Forbidden substring {bad!r} in combo: {item_txt!r}"
            tip = combo.toolTip().strip()
            if tip:
                for bad in FORBIDDEN_UI_SUBSTRINGS:
                    assert bad not in tip


def test_robust_ref_dose_exact_on_noiseless_and_rejects_air_spikes():
    """Verify _robust_ref_dose matches noiseless plateaus/peaks < 1% and rejects 75 Gy spikes."""
    yy, xx = np.meshgrid(
        np.linspace(-8.0, 8.0, 129),
        np.linspace(-8.0, 8.0, 129),
        indexing="ij",
    )
    # 1) Noiseless flat 2.00 Gy plateau
    flat = np.where((np.abs(xx) <= 3.5) & (np.abs(yy) <= 3.5), 2.00, 0.0)
    assert _robust_ref_dose(flat, 0.125, 0.125) == pytest.approx(2.00, rel=0.01)

    # 2) Noiseless 10.00 Gy 2D Gaussian beam
    gauss = 10.0 * np.exp(-((xx**2 + yy**2) / (2.0 * 2.2**2)))
    assert _robust_ref_dose(gauss, 0.125, 0.125) == pytest.approx(10.00, rel=0.01)

    # 3) Preclinical 2.00 Gy plateau corrupted by a 75.83 Gy out-of-body air spike
    #    and a 29.71 Gy single-voxel MC hit inside the field
    spiked = flat.copy()
    spiked[6, 120] = 75.83
    spiked[64, 64] = 29.71
    rob = _robust_ref_dose(spiked, 0.125, 0.125)
    assert 1.85 <= rob <= 2.25, f"Expected ~2.0 Gy robust reference dose, got {rob:.3f} Gy"


def _synthesize_rational_ebt3_film_from_dose_map(
    x_ref_mm: np.ndarray,
    y_ref_mm: np.ndarray,
    dose_clean_gy: np.ndarray,
    center_x: float,
    center_y: float,
    out_path,
    *,
    pixel_size: float = 0.12,
    width: int = 121,
    height: int = 121,
) -> str:
    """Synthesize a nonlinear rational-OD Gafchromic EBT3 film (od_r = 1.02*d/(2.5+d))."""
    rgi = RegularGridInterpolator(
        (y_ref_mm, x_ref_mm), dose_clean_gy, bounds_error=False, fill_value=0.0
    )
    u = (np.arange(width, dtype=np.float64) - 0.5 * (width - 1)) * pixel_size
    v = (np.arange(height, dtype=np.float64) - 0.5 * (height - 1)) * pixel_size
    vv, uu = np.meshgrid(v, u, indexing="ij")
    d_film = np.maximum(rgi((center_y + vv, center_x + uu)), 0.0)
    peak = max(float(np.max(d_film)), 1e-6)
    d_eq = 7.4 * (d_film / peak)

    od_r = 1.02 * d_eq / (2.5 + d_eq)
    od_g = 0.36 * d_eq / (3.7 + d_eq)
    od_b = 0.052 * d_eq / (5.5 + d_eq)

    red = np.clip(np.round(234.0 * np.power(10.0, -od_r)), 1, 255).astype(np.uint8)
    green = np.clip(np.round(212.0 * np.power(10.0, -od_g)), 1, 255).astype(np.uint8)
    blue = np.clip(np.round(144.0 * np.power(10.0, -od_b)), 1, 255).astype(np.uint8)
    alpha = np.full_like(red, 255, dtype=np.uint8)
    return _save_rgba_bottom_up_png(np.stack([red, green, blue, alpha], axis=-1), out_path)


def test_preclinical_noisy_mc_air_spike_body_mask_smoothing_and_spinbox_widths(film_ct_env):
    """Regression for #70: 75.83 Gy air DoseToMedium spike on a 2.0 Gy preclinical mouse plan."""
    app, _win, ct, tmp_path = film_ct_env

    # Register a canonical body contour mask (excluding peripheral low-density air)
    dims = ct.image.GetDimensions()  # (64, 24, 64)
    body_vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    body_vol[10:54, 4:20, 10:54] = 1
    seg_path = tmp_path / "mouse_body_seg.nii.gz"
    seg_img = sitk.GetImageFromArray(body_vol)
    seg_img.SetSpacing(ct.image.GetSpacing())
    seg_img.SetOrigin(ct.image.GetOrigin())
    sitk.WriteImage(seg_img, str(seg_path))
    ct._on_load_nifti_seg_path(str(seg_path))
    _settle(app, 4)
    body_name = next(iter(ct.structures.keys()))

    # Scale clean physical beam to ~2.0 Gy Rx plateau and synthesize nonlinear EBT3 film
    _install_asymmetric_flash_beam_dose(ct, peak_gy=2.0)
    clean_ref = extract_coronal_reference_dose(ct)
    from scipy import ndimage as _ndi

    physical_film_dose = _ndi.gaussian_filter(clean_ref["dose_ref"], sigma=2.4, mode="nearest")
    film_png = _synthesize_rational_ebt3_film_from_dose_map(
        clean_ref["x_ref_mm"],
        clean_ref["y_ref_mm"],
        physical_film_dose,
        clean_ref["center_x"],
        clean_ref["center_y"],
        tmp_path / "mouse_ebt3_rational.png",
        pixel_size=0.12,
    )

    # Corrupt _dose_raw with realistic low-history MC speckle + 75.83 Gy air spike outside body
    rng = np.random.default_rng(12345)
    scale = float(ct.dose_scale_spin.value())
    clean_3d_gy = ct._dose_raw.astype(np.float64).reshape(dims[2], dims[1], dims[0]) * scale
    noisy_3d_gy = rng.gamma(
        shape=np.maximum(clean_3d_gy * 25.0, 1e-6),
        scale=1.0 / 25.0,
    )
    noisy_3d_gy = np.where(clean_3d_gy > 0.02, noisy_3d_gy, 0.0)
    cor_idx = int(ct._slice_index_for_view("Coronal"))
    # Inject 75.83 Gy and 52.40 Gy single-electron air spikes OUTSIDE body mask on Coronal slice
    noisy_3d_gy[4, cor_idx, 59] = 75.83
    noisy_3d_gy[58, cor_idx, 6] = 52.40

    ct._dose_raw = (noisy_3d_gy.ravel() / scale).astype(np.float32)
    ct.prescription_dose_spin.setValue(2.0)
    ct.prescription_dose = 2.0
    ct.ref_point_anchor_value = 2.0 / scale
    ct.isodose_body_combo.setCurrentText(body_name)
    ct.isodose_smooth_slider.setValue(24)
    ct._rebuild_dose_vtk()
    ct._setup_dose_overlays()

    ct._on_load_rcf_image_path(film_png)
    ct.rcf_pixel_size_spin.setValue(0.12)
    ct.rcf_offset_x_spin.setValue(0.0)
    ct.rcf_offset_y_spin.setValue(0.0)
    ct._set_rcf_film_depth()
    _settle(app, 4)

    gw: GammaWindow = ct._on_open_rcf_gamma()
    _settle(app, 3)

    # 1) Spinbox clipping fix: all numeric criteria & conditioning spinboxes >= 78 px wide
    for spin in (gw.dd_spin, gw.dta_spin, gw.cutoff_spin, gw.smooth_mm_spin):
        assert spin.minimumWidth() >= 78
        assert spin.width() >= 78

    # 2) Synced from CT: body mask auto-checked and MC Gaussian smoothing > 0 mm
    assert gw.body_mask_cb.isChecked() is True
    assert gw.smooth_mm_spin.value() > 0.5
    assert gw.last_result is not None
    assert gw.last_result.use_body_mask is True
    assert gw.last_result.body_structure_name == body_name

    # Out-of-body 75.83 Gy air spike is completely eliminated and pass rate > 85%
    assert float(np.nanmax(gw.last_result.dose_ref)) < 4.0
    assert 1.8 <= gw.vmax_dose <= 4.0
    assert gw.pass_rate > 85.0, f"Expected > 85% conditioned MC pass rate, got {gw.pass_rate:.2f}%"
    # Initial crosshair landed inside central irradiated field (within 3.5 mm of phantom center)
    assert abs(gw.crosshair_xy[0] - clean_ref["center_x"]) < 3.5
    assert abs(gw.crosshair_xy[1] - clean_ref["center_y"]) < 3.5

    # 3) Even when unmasked & unsmoothed, global_norm, vmax_dose, and crosshair resist the 75.83 Gy spike!
    gw._crosshair_user_set = False
    gw.body_mask_cb.setChecked(False)
    gw.smooth_mm_spin.setValue(0.0)
    _settle(app, 2)

    assert float(np.nanmax(gw.last_result.dose_ref)) == pytest.approx(75.83, rel=0.02)
    assert gw.last_result.global_norm < 4.0, (
        f"Expected spike-resistant global_norm < 4 Gy, got {gw.last_result.global_norm:.2f} Gy"
    )
    assert gw.vmax_dose < 4.0, (
        f"Expected spike-resistant colorbar vmax_dose < 4 Gy, got {gw.vmax_dose:.2f} Gy"
    )
    for ax_2d in gw._2d_axes[:2]:
        assert ax_2d.get_images()[0].get_clim()[1] == pytest.approx(gw.vmax_dose)
    assert abs(gw.crosshair_xy[0] - clean_ref["center_x"]) < 3.5
    assert abs(gw.crosshair_xy[1] - clean_ref["center_y"]) < 3.5


_MOUSE_STUDY = Path(__file__).resolve().parent.parent / "studies" / "MousePhantomCT_test1.yaml"
_MOUSE_CT = Path(__file__).resolve().parent.parent / "data" / "MousePhantomCT"
_MOUSE_DOSE = Path(__file__).resolve().parent.parent / "data" / "dose_20260504_155516.dcm"
_MOUSE_SEG = Path(__file__).resolve().parent.parent / "data" / "testContours.nii.gz"
_SCRATCH_FILM = Path(
    "/Users/joeys/.gemini/antigravity-cli/brain/"
    "0934ba1d-1832-4b5b-b0fd-28875ab06f0d/scratch/mouse_rcf_film_example.png"
)


@pytest.mark.skipif(
    not (_MOUSE_STUDY.is_file() and _MOUSE_CT.exists() and _MOUSE_DOSE.is_file() and _MOUSE_SEG.is_file()),
    reason="Local MousePhantomCT TOPAS study data not present in data/",
)
def test_mouse_phantom_study_real_noisy_topas_dose_regression(tmp_path):
    """End-to-end regression on studies/MousePhantomCT_test1.yaml + 300 DPI EBT3 film."""
    app = _app()
    win = MainWindow()
    win.resize(1360, 860)
    win.show()
    _settle(app, 4)
    ct = win.ct_panel

    try:
        session.load_study(str(_MOUSE_STUDY), win)
        _settle(app, 8)

        ct.slice_coronal.blockSignals(True)
        ct.slice_coronal.setValue(256)
        ct.slice_coronal.blockSignals(False)
        if hasattr(ct, "_sync_ovl_slice"):
            ct._sync_ovl_slice("Coronal", 256)
        ct._on_slice_slider("Coronal", 256)
        _settle(app, 3)

        if _SCRATCH_FILM.is_file():
            film_path = str(_SCRATCH_FILM)
            px_mm = 0.0847
        else:
            ref = extract_coronal_reference_dose(ct)
            from panels.gamma_window import condition_coronal_reference_dose, extract_coronal_body_mask

            bmask, _ = extract_coronal_body_mask(ct, ref)
            cond = condition_coronal_reference_dose(
                ref["dose_ref"], ref["x_ref_mm"], ref["y_ref_mm"], body_mask=bmask, smooth_mm=1.8
            )
            px_mm = 0.15
            film_path = _synthesize_rational_ebt3_film_from_dose_map(
                ref["x_ref_mm"],
                ref["y_ref_mm"],
                cond,
                ref["center_x"],
                ref["center_y"],
                tmp_path / "mouse_study_ebt3.png",
                pixel_size=px_mm,
                width=321,
                height=521,
            )

        ct._on_load_rcf_image_path(film_path)
        ct.rcf_pixel_size_spin.setValue(px_mm)
        ct.rcf_offset_x_spin.setValue(0.0)
        ct.rcf_offset_y_spin.setValue(0.0)
        ct.rcf_rotation_spin.setValue(0.0)
        ct._set_rcf_film_depth()
        _settle(app, 4)

        gw: GammaWindow = ct._on_open_rcf_gamma()
        _settle(app, 4)

        assert gw.body_mask_cb.isChecked() is True
        assert gw.last_result.body_structure_name == "testContours_L1"
        assert gw.smooth_mm_spin.value() >= 1.0
        assert 2.0 <= gw.vmax_dose <= 4.0, (
            f"Expected 2-4 Gy display colorbar max on 2.0 Gy Rx mouse study, got {gw.vmax_dose:.2f} Gy"
        )
        assert gw.evaluated_points > 2000
        assert gw.pass_rate > 85.0, (
            f"Expected > 85% gamma pass rate on MousePhantomCT_test1, got {gw.pass_rate:.2f}%"
        )
        assert gw.mean_gamma < 0.65
    finally:
        if getattr(ct, "_gamma_window", None) is not None:
            ct._gamma_window.close()
        ct.cleanup()
        win.close()
        theme.apply_theme(app, "dark")
        _settle(app, 2)
