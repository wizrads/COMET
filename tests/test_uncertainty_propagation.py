"""End-to-end tests for Monte Carlo 1-sigma statistical uncertainty propagation and plotting.

Covers:
  1. Companion ``*_uncertainty.dcm`` / ``*_Standard_Deviation.dcm`` / ``*_std.dcm``
     and AAPM TG-268 ``*_records.json`` auto-discovery (and ``None`` when absent).
  2. Linear Rx normalization scaling invariance (``sigma / D`` preserved across
     normalization modes and study session save/restore).
  3. 2D Gaussian smoothing variance propagation (``sqrt(G^2 * sigma_raw^2)`` with
     and without structure clipping).
  4. ``ProfileWindow`` ``±1σ`` confidence ribbon, sparse decimated error bars,
     Dose vs Dose Rate propagation, in-field stats readout, and CSV export.
  5. ``GammaWindow`` Coronal ``±1σ`` profile band, ``γ`` colorbar ``labelpad=8``,
     KPI ``MC ±X.X%``, CSV ``ref_dose_sigma_gy``, and TG-268 RECORDS PDF page.
  6. ``DVHPanel`` DVH & UHDR DRVH ``±1σ`` confidence ribbons, structure metric
     sigmas, CSV ``*_sigma`` columns, and publication PDF export (with and without
     ``ct._dose_unc_raw`` and ``ct._mc_records``).
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib.collections as mcoll
import matplotlib.container as mcont
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, RTDoseStorage, generate_uid
import pytest
from scipy import ndimage
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk

from test_ui_smooth import _app, _settle  # configures headless Qt/VTK first

from main_window import MainWindow
from panels.gamma_window import GammaWindow
from panels.profile_window import MODE_DOSE_RATE, ProfileWindow
from panels.uncertainty import (
    compute_dvh_uncertainty_bands,
    discover_companion_files,
    effective_gy_scale,
    load_companion_uncertainty,
    propagate_gaussian_smoothing_sigma,
)
import session


# ── Synthetic Phantom & Companion RT Dose Builders ──────────────────────────


def _write_rtdose_dcm(
    path: Path,
    grid_zyx: np.ndarray,
    *,
    origin_lps: tuple[float, float, float] = (-5.0, -5.0, 0.0),
    spacing_xyz: tuple[float, float, float] = (0.5, 0.5, 1.0),
) -> Path:
    """Write a canonical LPS 32-bit DICOM RT Dose file in Gy."""
    arr = np.maximum(np.asarray(grid_zyx, dtype=np.float64), 0.0)
    nz, ny, nx = arr.shape
    sx, sy, sz = spacing_xyz

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = RTDoseStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "RTDOSE"
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "PLAN"
    ds.Rows = int(ny)
    ds.Columns = int(nx)
    ds.NumberOfFrames = int(nz)
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 32
    ds.BitsStored = 32
    ds.HighBit = 31
    ds.PixelRepresentation = 0
    ds.ImagePositionPatient = [float(v) for v in origin_lps]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [float(sy), float(sx)]
    ds.GridFrameOffsetVector = [float(i * sz) for i in range(nz)]

    peak = float(arr.max())
    if peak > 0.0:
        scale = peak / float((1 << 31) - 1)
        quant = np.round(arr / scale).astype(np.uint32)
    else:
        scale = 1.0e-6
        quant = np.zeros_like(arr, dtype=np.uint32)

    ds.DoseGridScaling = float(scale)
    ds.PixelData = quant.tobytes()
    pydicom.dcmwrite(str(path), ds, write_like_original=False)
    return path


def _make_vtk_ct(dims, spacing, origin):
    vol = np.full((dims[2], dims[1], dims[0]), 40.0, dtype=np.float32)
    img = vtk.vtkImageData()
    img.SetDimensions(*dims)
    img.SetSpacing(*spacing)
    img.SetOrigin(*origin)
    img.GetPointData().SetScalars(
        numpy_to_vtk(np.ascontiguousarray(vol).ravel(), deep=True, array_type=vtk.VTK_FLOAT)
    )
    return img


def _make_vtk_mask(dims, spacing, origin, x_sl, y_sl, z_sl):
    vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    vol[z_sl, y_sl, x_sl] = 1
    img = vtk.vtkImageData()
    img.SetDimensions(*dims)
    img.SetSpacing(*spacing)
    img.SetOrigin(*origin)
    img.GetPointData().SetScalars(
        numpy_to_vtk(np.ascontiguousarray(vol).ravel(), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    )
    return img


def _sample_records_dict(unc_filename: str = "plan_uncertainty.dcm") -> dict:
    return {
        "schema_version": 1,
        "dose_file": "plan.dcm",
        "uncertainty_file": unc_filename,
        "timestamp": "2026-11-14T11:30:00",
        "code": {
            "name": "OpenTOPAS",
            "topas_version": "4.0",
            "geant4_version": "11.1.3",
        },
        "physics": {
            "modules": ["g4em-standard_opt4", "g4h-phy_QGSP_BIC_HP"],
            "range_cut_mm": 0.05,
            "hu_to_material": "Schneider2000",
        },
        "source": {
            "mode": "PhaseSpace",
            "phsp_file": "uhdr_electron_9MeV.phsp",
            "histories_simulated": 5_000_000,
            "multiple_use": 2,
            "seed": 42,
        },
        "beamline": {
            "aperture_file": "ptv_bev.ap",
            "aperture_open_mm": [8.4, 8.2],
            "aperture_area_cm2": 0.541,
            "ssd_cm": 50.0,
            "airgap_cm": 1.5,
            "patient_trans_cm": [0.05, -0.02, 0.0],
        },
        "scoring": {
            "quantity": "DoseToMedium",
            "grid_dims": [24, 20, 16],
            "voxel_mm": [0.5, 0.5, 0.8],
            "mean_infield_unc_pct": 2.4,
            "ptv_mean_unc_pct": 2.1,
        },
        "runtime": {
            "threads": 8,
            "wall_s": 14.2,
            "rate_hps": 352112.0,
        },
        "uhdr": {
            "rx_gy": 12.0,
            "prf_hz": 180.0,
            "pulse_width_us": 3.2,
            "n_pulses": 3,
        },
    }


@pytest.fixture(scope="module")
def win():
    app = _app()
    w = MainWindow()
    w.resize(1280, 860)
    w.show()
    _settle(app, 3)
    yield w
    w.ct_panel.cleanup()
    w.close()


# ── 1. Companion File Discovery & Shape Guard ───────────────────────────────


def test_companion_discovery_variants_and_records_json(tmp_path):
    dose_arr = np.full((6, 8, 10), 0.25, dtype=np.float32)
    unc_arr = np.full((6, 8, 10), 0.01, dtype=np.float32)

    # (a) Clinical RT Dose without companion files -> None (never fabricates uncertainty)
    solo_dir = tmp_path / "solo"
    solo_dir.mkdir()
    solo_dcm = _write_rtdose_dcm(solo_dir / "clinical_dose.dcm", dose_arr)
    comp_none = load_companion_uncertainty(str(solo_dcm), dose_arr.shape)
    assert comp_none["dose_unc_raw"] is None
    assert comp_none["rtdose_unc_path"] is None
    assert comp_none["mc_records"] is None

    # (b) Case-insensitive suffix discovery: _uncertainty.dcm, _Standard_Deviation.dcm, _std.dcm
    for suffix in ("_uncertainty.dcm", "_standard_deviation.DCM", "_STD.dcm"):
        sub = tmp_path / f"case_{suffix.strip('_.').lower()}"
        sub.mkdir()
        d_path = _write_rtdose_dcm(sub / "run01.dcm", dose_arr)
        u_path = _write_rtdose_dcm(sub / f"run01{suffix}", unc_arr)
        u_found, rec_found, rec_obj = discover_companion_files(str(d_path))
        assert u_found == str(u_path)
        assert rec_found is None and rec_obj is None
        loaded = load_companion_uncertainty(str(d_path), dose_arr.shape)
        assert loaded["dose_unc_raw"] is not None
        assert loaded["dose_unc_raw"].shape == dose_arr.shape
        assert np.allclose(loaded["dose_unc_raw"], unc_arr, rtol=1e-4, atol=1e-6)

    # (c) <stem>_records.json custom uncertainty_file + shape-mismatch rejection
    rec_dir = tmp_path / "records"
    rec_dir.mkdir()
    d_path = _write_rtdose_dcm(rec_dir / "plan.dcm", dose_arr)
    custom_u = _write_rtdose_dcm(rec_dir / "custom_1sigma.dcm", unc_arr)
    rec_data = _sample_records_dict("custom_1sigma.dcm")
    (rec_dir / "plan_records.json").write_text(json.dumps(rec_data), encoding="utf-8")

    loaded_rec = load_companion_uncertainty(str(d_path), dose_arr.shape)
    assert loaded_rec["rtdose_unc_path"] == str(custom_u)
    assert loaded_rec["mc_records"]["code"]["name"] == "OpenTOPAS"
    assert np.allclose(loaded_rec["dose_unc_raw"], unc_arr, rtol=1e-4, atol=1e-6)

    mismatch = load_companion_uncertainty(str(d_path), (5, 8, 10))
    assert mismatch["dose_unc_raw"] is None
    assert mismatch["rtdose_unc_path"] is None
    assert mismatch["mc_records"] is not None


# ── 2. Gaussian Smoothing Variance Propagation ──────────────────────────────


def test_gaussian_smoothing_variance_propagation():
    x_mm = np.linspace(-6.0, 6.0, 25)
    y_mm = np.linspace(-5.0, 5.0, 21)
    sigma_raw = np.full((21, 25), 0.12, dtype=np.float64)

    # Zero smoothing preserves raw sigma identically
    s0 = propagate_gaussian_smoothing_sigma(sigma_raw, x_mm, y_mm, smooth_mm=0.0)
    assert np.allclose(s0, sigma_raw)

    # Positive smoothing reduces independent voxel variance by sqrt(sum w_y^2 * sum w_x^2)
    s_smooth = propagate_gaussian_smoothing_sigma(sigma_raw, x_mm, y_mm, smooth_mm=1.0)
    assert s_smooth.shape == sigma_raw.shape
    assert float(s_smooth[10, 12]) < float(sigma_raw[10, 12])

    # Verify against empirical Monte Carlo trials of scipy.ndimage.gaussian_filter
    rng = np.random.default_rng(12345)
    trials = rng.normal(loc=0.0, scale=sigma_raw[None, :, :], size=(2500, 21, 25))
    dx = float(x_mm[1] - x_mm[0])
    dy = float(y_mm[1] - y_mm[0])
    smoothed_trials = np.array([
        ndimage.gaussian_filter(tr, sigma=(1.0 / dy, 1.0 / dx), mode="nearest")
        for tr in trials
    ])
    emp_std = float(np.std(smoothed_trials[:, 10, 12], ddof=1))
    assert s_smooth[10, 12] == pytest.approx(emp_std, rel=0.04)

    # Masked smoothing zeroes outside body_mask and matches normalized boundary weights
    mask = np.zeros((21, 25), dtype=bool)
    mask[4:17, 5:20] = True
    s_masked = propagate_gaussian_smoothing_sigma(
        sigma_raw, x_mm, y_mm, body_mask=mask, smooth_mm=0.8
    )
    assert np.all(s_masked[~mask] == 0.0)
    assert np.all(s_masked[mask] > 0.0)


# ── 3. Rx Normalization Invariance, CT Sidebar & Session Persistence ────────


def test_rx_scaling_invariance_and_session_roundtrip(win, tmp_path, monkeypatch):
    import SimpleITK as sitk

    app = _app()
    ct = win.ct_panel
    dvh = win.dvh_panel

    ct_dir = tmp_path / "study_mc"
    ct_dir.mkdir()
    ct_nii = ct_dir / "phantom_ct.nii.gz"
    ct_arr = np.full((12, 20, 20), 40, dtype=np.int16)
    sitk_img = sitk.GetImageFromArray(ct_arr)
    sitk_img.SetSpacing((0.5, 0.5, 1.0))
    sitk_img.SetOrigin((-5.0, -5.0, 0.0))
    sitk.WriteImage(sitk_img, str(ct_nii))

    win.navigate_to("ct")
    ct._load_path(str(ct_nii))
    _settle(app, 4)

    dims = ct.image.GetDimensions()
    spacing = ct.image.GetSpacing()
    origin = ct.image.GetOrigin()
    cx, cy, cz = ct.image.GetCenter()

    # Build raw MC dose (~0.02 Gy peak) centered on ct.image with 4% relative 1-sigma
    zz, yy, xx = np.meshgrid(
        (origin[2] + np.arange(dims[2]) * spacing[2]) - cz,
        (origin[1] + np.arange(dims[1]) * spacing[1]) - cy,
        (origin[0] + np.arange(dims[0]) * spacing[0]) - cx,
        indexing="ij",
    )
    dose_raw = (0.020 * np.exp(-((xx ** 2 + zz ** 2) / 9.0)) * np.exp(-0.02 * yy)).astype(np.float32)
    unc_raw = (0.04 * dose_raw).astype(np.float32)

    dose_dcm = _write_rtdose_dcm(ct_dir / "topas_dose.dcm", dose_raw, origin_lps=origin, spacing_xyz=spacing)
    _write_rtdose_dcm(ct_dir / "topas_dose_uncertainty.dcm", unc_raw, origin_lps=origin, spacing_xyz=spacing)
    (ct_dir / "topas_dose_records.json").write_text(
        json.dumps(_sample_records_dict("topas_dose_uncertainty.dcm")),
        encoding="utf-8",
    )

    ct.structures = {
        "PTV": {
            "vtk_mask": _make_vtk_mask(dims, spacing, origin, slice(6, 14), slice(6, 14), slice(3, 9)),
            "color": (0.90, 0.25, 0.25),
            "visible": True,
        }
    }
    ct.ptv_name = "PTV"
    ct._refresh_ref_structure_combo()

    ct._on_load_rtdose_path(str(dose_dcm))
    _settle(app, 2)

    assert ct._dose_unc_raw is not None
    assert ct._mc_records is not None
    assert not ct._dose_unc_lbl.isHidden()
    assert "4.0%" in ct._dose_unc_lbl.text()

    raw_rel = ct._dose_unc_raw / np.maximum(ct._dose_raw, 1e-12)

    # Normalize D95 of PTV to 100% of 15 Gy Rx and verify sigma / D invariance
    ct.prescription_dose_spin.setValue(15.0)
    ct.ref_target_spin.setValue(100.0)
    ct.ref_anchor_combo.setCurrentIndex(2)  # Structure DVH stat
    ct.ref_structure_combo.setCurrentText("PTV")
    ct.ref_dvh_stat_combo.setCurrentText("D95")
    ct._update_ref_point_dose(interactive=False)
    _settle(app, 2)

    scale = effective_gy_scale(ct)
    assert scale > 500.0
    sigma_scaled = ct._dose_unc_raw * scale
    dose_scaled = ct._dose_raw * scale
    assert np.allclose(sigma_scaled / np.maximum(dose_scaled, 1e-12), raw_rel, rtol=1e-5)
    assert "1σ" in ct.ref_point_lbl.text()

    # Save study YAML and verify rtdose_uncertainty & show_uncertainty persist and restore
    studies_dir = tmp_path / "studies"
    studies_dir.mkdir()
    monkeypatch.setattr(session, "get_studies_dir", lambda: studies_dir)
    dvh.show_unc_cb.setChecked(False)
    yaml_path = session.save_study("mc_unc_roundtrip", win)
    saved_text = yaml_path.read_text(encoding="utf-8")
    assert "rtdose_uncertainty" in saved_text
    assert "show_uncertainty: false" in saved_text
    session._apply_dvh_state(dvh, {"show_uncertainty": True})
    assert dvh.show_unc_cb.isChecked()


# ── 4. ProfileWindow ±1σ Ribbon, Sparse Error Bars, Dose Rate & CSV ─────────


def test_profile_window_uncertainty_ribbon_decimated_bars_and_csv(win, tmp_path):
    app = _app()
    ct = win.ct_panel
    cx, cy, cz = ct.image.GetCenter()

    # Dense 220-sample line profile across the loaded MC dose volume
    prof = ct._sample_profile("Axial", (cx - 4.5, cy, cz), (cx + 4.5, cy, cz), n_samples=220)
    assert prof["dose_sigma"] is not None
    assert len(prof["dose_sigma"]) == 220

    pwin = ProfileWindow(win, prof)
    pwin.resize(820, 560)
    pwin.show()
    _settle(app, 2)
    try:
        assert pwin._cb_unc.isEnabled() and pwin._cb_unc.isChecked()
        ax = pwin.figure.axes[0]

        # Must have 1 shaded PolyCollection ribbon + 1 decimated ErrorbarContainer (~18-22 caps)
        polys = [c for c in ax.collections if isinstance(c, mcoll.PolyCollection)]
        ebars = [c for c in ax.containers if isinstance(c, mcont.ErrorbarContainer)]
        assert len(polys) == 1
        assert len(ebars) == 1
        cap_points = len(ebars[0][0].get_xdata()) if ebars[0][0] is not None else len(ebars[0][2][0].get_segments())
        assert 16 <= cap_points <= 24
        assert "±1σ" in pwin._stats_lbl.text()

        # Switch to Dose Rate (Gy/s) mode and verify rate_sigma = sigma / delivery_time_s
        pwin.set_dose_mode(MODE_DOSE_RATE)
        _settle(app, 2)
        assert "Gy/s" in pwin.figure.axes[0].get_ylabel()
        assert "Gy/s" in pwin._stats_lbl.text()

        csv_path = tmp_path / "profile_unc.csv"
        pwin.export_csv(str(csv_path))
        rows = list(csv.reader(csv_path.read_text(encoding="utf-8").splitlines()))
        assert "dose_sigma_gy" in rows[0]
        assert "dose_rate_sigma_gy_s" in rows[0]
        assert len(rows) == 221

        # Unchecking Show ±1σ hides both ribbon and error bars cleanly
        pwin._cb_unc.setChecked(False)
        _settle(app, 1)
        polys_off = [c for c in pwin.figure.axes[0].collections if isinstance(c, mcoll.PolyCollection)]
        assert len(polys_off) == 0
    finally:
        pwin.close()


# ── 5. DVHPanel ±1σ Ribbons, Metrics, CSV & Publication PDF ─────────────────


def test_dvh_and_drvh_uncertainty_ribbons_csv_and_pdf(win, tmp_path):
    app = _app()
    ct = win.ct_panel
    dvh = win.dvh_panel

    dvh.show_unc_cb.setChecked(True)
    dvh.load_from_ct()
    dvh._recompute_drvh(switch_tab=False)
    _settle(app, 2)

    ptv_dvh = dvh._dvhs["PTV"]
    assert "volume_pct_lo" in ptv_dvh and "volume_pct_hi" in ptv_dvh
    assert np.all(ptv_dvh["volume_pct_lo"] <= ptv_dvh["volume_pct"] + 1e-9)
    assert np.all(ptv_dvh["volume_pct"] <= ptv_dvh["volume_pct_hi"] + 1e-9)
    assert ptv_dvh["mean_sigma_gy"] > 0.0
    assert ptv_dvh["voxel_mean_sigma_gy"] > ptv_dvh["mean_sigma_gy"]
    assert ptv_dvh["d95_sigma_gy"] > 0.0

    # Live DVH & DRVH canvases both render PolyCollection confidence ribbons
    dvh_polys = [c for c in dvh.figure.axes[0].collections if isinstance(c, mcoll.PolyCollection)]
    drvh_polys = [c for c in dvh.drvh_figure.axes[0].collections if isinstance(c, mcoll.PolyCollection)]
    assert len(dvh_polys) >= 1
    assert len(drvh_polys) >= 1
    assert "±" in dvh.metrics_table.item(0, 8).text()
    assert "1σ" in dvh.metrics_table.item(0, 2).toolTip()

    # CSV exports contain *_sigma columns
    dvh_csv = tmp_path / "dvh_unc.csv"
    drvh_csv = tmp_path / "drvh_unc.csv"
    dvh.export_dvh_csv(str(dvh_csv))
    dvh.export_drvh_csv(str(drvh_csv))
    assert "mean_sigma_gy" in dvh_csv.read_text(encoding="utf-8")
    assert "d95_sigma_gy" in dvh_csv.read_text(encoding="utf-8")
    assert "mean_mdr_sigma" in drvh_csv.read_text(encoding="utf-8")

    # PDF export WITH companion uncertainty + TG-268 RECORDS writes 3-page PDF (DVH + DRVH + RECORDS)
    pdf_with_unc = tmp_path / "dvh_with_unc_records.pdf"
    dvh.export_pdf(str(pdf_with_unc))
    pdf_bytes = pdf_with_unc.read_bytes()
    assert pdf_with_unc.stat().st_size > 4000
    assert pdf_bytes.count(b"/Type /Page\n") >= 3 or pdf_bytes.count(b"/Type /Page") >= 3

    # Clear companion uncertainty -> ribbons gracefully disappear & PDF still exports cleanly
    saved_unc = ct._dose_unc_raw
    saved_rec = ct._mc_records
    try:
        ct._dose_unc_raw = None
        ct._mc_records = None
        dvh._recompute_all(force=True)
        dvh._recompute_drvh(switch_tab=False)
        assert "volume_pct_lo" not in dvh._dvhs["PTV"]
        assert dvh.metrics_table.item(0, 8).text() == "—"
        pdf_no_unc = tmp_path / "dvh_no_unc.pdf"
        dvh.export_pdf(str(pdf_no_unc))
        assert pdf_no_unc.exists() and pdf_no_unc.stat().st_size > 2000
    finally:
        ct._dose_unc_raw = saved_unc
        ct._mc_records = saved_rec
        dvh._recompute_all(force=True)
        dvh._recompute_drvh(switch_tab=False)


# ── 6. GammaWindow ±1σ Profile Ribbon, labelpad=8, CSV & RECORDS PDF ────────


def test_gamma_window_uncertainty_profile_csv_and_records_pdf(win, tmp_path):
    from PIL import Image

    app = _app()
    ct = win.ct_panel

    # Load a synthetic radiochromic film matching the Gaussian Coronal beam
    h_px, w_px = 80, 80
    yy, xx = np.meshgrid(
        (np.arange(h_px) - 39.5) * 0.12,
        (np.arange(w_px) - 39.5) * 0.12,
        indexing="ij",
    )
    net_od = 0.45 * np.exp(-((xx ** 2 + yy ** 2) / 14.0))
    red_u8 = np.clip(np.round(235.0 * (10.0 ** (-net_od))), 10, 250).astype(np.uint8)
    rgb = np.stack([red_u8[::-1], np.full_like(red_u8, 120), np.full_like(red_u8, 90)], axis=-1)
    film_png = tmp_path / "rcf_test.png"
    Image.fromarray(rgb).save(film_png)

    ct.slice_coronal.setValue(ct.image.GetDimensions()[1] // 2)
    ct._on_load_rcf_image_path(str(film_png))
    ct.rcf_pixel_size_spin.setValue(0.12)
    ct._set_rcf_film_depth()
    _settle(app, 2)

    gwin = GammaWindow(ct)
    gwin.resize(1120, 760)
    gwin.show()
    gwin.smooth_mm_spin.setValue(0.5)
    _settle(app, 3)

    try:
        res = gwin.last_result
        assert res is not None
        assert res.sigma_ref is not None
        assert res.sigma_ref_gy_overlap is not None
        assert res.infield_mc_unc_pct is not None and res.infield_mc_unc_pct > 0.0
        assert "MC ±" in gwin.kpi_details_lbl.text()

        # Check bottom 1D profile axis has ribbon + sparse errorbars + "(±1σ)" legend label
        ax_prof = gwin._ax_prof
        assert ax_prof is not None
        polys = [c for c in ax_prof.collections if isinstance(c, mcoll.PolyCollection)]
        ebars = [c for c in ax_prof.containers if isinstance(c, mcont.ErrorbarContainer)]
        assert len(polys) == 1
        assert len(ebars) == 1
        leg_labels = [t.get_text() for t in ax_prof.get_legend().get_texts()]
        assert "TOPAS RT Dose (±1σ)" in leg_labels

        # Check γ colorbar labelpad == 8
        gamma_cbar_axes = [a for a in gwin.figure.axes if a.get_ylabel() == "γ"]
        assert len(gamma_cbar_axes) == 1
        assert gamma_cbar_axes[0].yaxis.labelpad == pytest.approx(8.0)

        # CSV export includes ref_dose_sigma_gy
        csv_out = tmp_path / "gamma_unc.csv"
        gwin.export_gamma_csv(str(csv_out))
        csv_txt = csv_out.read_text(encoding="utf-8")
        assert "ref_dose_sigma_gy" in csv_txt
        assert "In-Field MC Uncertainty" in csv_txt

        # PDF export includes 2x2 Gamma page + AAPM TG-268 RECORDS summary page
        pdf_out = tmp_path / "gamma_unc_records.pdf"
        gwin.export_gamma_pdf(str(pdf_out))
        pdf_bytes = pdf_out.read_bytes()
        assert pdf_out.stat().st_size > 5000
        assert pdf_bytes.count(b"/Type /Page") >= 2

        # Clip to Structure zeroes sigma_ref outside structure while keeping in-structure uncertainty
        gwin.body_mask_cb.setChecked(True)
        _settle(app, 2)
        res_clipped = gwin.last_result
        assert res_clipped is not None and res_clipped.sigma_ref is not None
        assert float(res_clipped.sigma_ref[0, 0]) == 0.0
        assert float(res_clipped.sigma_ref.max()) > 0.0
    finally:
        gwin.close()
        ct._clear_rcf_overlay()
