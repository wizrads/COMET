"""Cross-tab Monte Carlo session save/restore, readiness, lifecycle, and live Gamma refresh tests."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, RTDoseStorage, generate_uid
import pytest
import SimpleITK as sitk
import yaml

from test_ui_smooth import _app, _settle  # noqa: E402  (sets QT_API + VTK base first)

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtGui import QCloseEvent  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402

import session  # noqa: E402
import theme  # noqa: E402
from main_window import MainWindow  # noqa: E402
from panels.gamma_window import CAL_POLYNOMIAL  # noqa: E402
from test_film_gamma import _synthesize_ebt3_film_png, _write_coronal_test_ct  # noqa: E402


def _write_synthetic_rtdose_dcm(
    path: Path,
    dose_zyx_gy: np.ndarray,
    *,
    spacing_xyz: tuple[float, float, float] = (0.25, 0.40, 0.25),
    origin_xyz: tuple[float, float, float] = (-7.875, -4.6, -7.875),
) -> Path:
    """Write a canonical LPS 3D DICOM RTDOSE file readable by ``_read_rtdose``."""
    nz, ny, nx = dose_zyx_gy.shape
    max_gy = max(float(np.max(dose_zyx_gy)), 1e-6)
    scaling = max_gy / 60000.0
    pix_u16 = np.clip(np.round(dose_zyx_gy / scaling), 0, 65535).astype(np.uint16)

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = RTDoseStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(path), Dataset(), file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "RTDOSE"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows = int(ny)
    ds.Columns = int(nx)
    ds.NumberOfFrames = str(int(nz))
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "PLAN"
    ds.DoseGridScaling = f"{scaling:.10g}"
    ds.ImagePositionPatient = [float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [float(spacing_xyz[1]), float(spacing_xyz[0])]
    ds.GridFrameOffsetVector = [float(k * spacing_xyz[2]) for k in range(nz)]
    ds.PixelData = pix_u16.tobytes()
    ds.save_as(str(path), write_like_original=False)
    return path


@pytest.fixture
def isolated_tps_env(tmp_path, monkeypatch):
    """Run MainWindow with isolated study/MC config files so user config is untouched."""
    studies_cfg = tmp_path / "viewer_config.yaml"
    studies_dir = tmp_path / "studies"
    studies_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(session, "_CONFIG_FILE", studies_cfg)
    session.set_studies_dir(studies_dir)

    mc_cfg_path = tmp_path / "mc_config.json"
    monkeypatch.setattr("panels.monte_carlo.MonteCarloPanel._CFG_PATH", mc_cfg_path)

    app = _app()
    theme.apply_theme(app)

    win = MainWindow()
    win.resize(1320, 860)
    win.show()
    _settle(app, 4)

    yield app, win, studies_dir, tmp_path

    if getattr(win.ct_panel, "_gamma_window", None) is not None:
        win.ct_panel._gamma_window.close()
    for proc_attr in ("topas_process", "preview_process"):
        proc = getattr(win.mc_panel, proc_attr, None)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)
    win.ct_panel.cleanup()
    win.close()
    _settle(app, 2)


def test_study_save_load_mc_full_roundtrip_and_temp_aperture_sidecar(isolated_tps_env):
    """Verify full MC session roundtrip + temp BEV .ap sidecar survival after /tmp deletion."""
    app, win, studies_dir, tmp_path = isolated_tps_env
    ct = win.ct_panel
    mc = win.mc_panel

    ct_file = tmp_path / "study_ct.nii.gz"
    _write_coronal_test_ct(ct_file)
    ct._load_path(str(ct_file))
    _settle(app, 5)

    # Prepare template, phase space (.phsp + .header), parameter file, and output dir
    tpl_file = tmp_path / "custom_phsp_template.txt"
    tpl_file.write_text(
        's:Ge/BeamCollimator/Type = "TsAperture"\n'
        '# PHASESPACE_FILE_PLACEHOLDER\n'
        '# HISTORIES_PLACEHOLDER\n',
        encoding="utf-8",
    )
    phsp_file = tmp_path / "ASCIIOutput_test.phsp"
    phsp_file.write_text("0.0 0.0 10.0 0.0 0.0 9.0 1 11 1 0\n", encoding="utf-8")
    (tmp_path / "ASCIIOutput_test.header").write_text(
        "TOPAS ASCII Phase Space\n"
        "Number of Original Histories: 1000000\n"
        "Number of Scored Particles: 178303\n",
        encoding="utf-8",
    )
    param_file = tmp_path / "fallback_param.txt"
    param_file.write_text('i:Ts/NumberOfThreads = 2\n', encoding="utf-8")
    out_dir = tmp_path / "mc_outputs"
    out_dir.mkdir()

    # Create a temporary custom BEV .ap file in tempfile.gettempdir() just like Collimator handoff
    ap_content = "4\n-0.300000 -0.300000\n0.300000 -0.300000\n0.300000 0.300000\n-0.300000 0.300000\n"
    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_bev.ap", delete=False, encoding="utf-8"
    ) as tf:
        tf.write(ap_content)
        temp_ap_path = Path(tf.name)

    try:
        mc._rb_phsp_mode.setChecked(True)
        mc.set_parameter_file(str(param_file), save=False)
        mc.set_template_file(str(tpl_file), save=False)
        mc.set_phsp_file(str(phsp_file), save=False)
        mc.set_num_histories(250_000, save=False)
        mc._override_hist_cb.setChecked(True)
        mc.set_num_threads(4, save=False)
        mc._apply_pos_cb.setChecked(True)
        mc._trans_x_spin.setValue(-0.245)
        mc._trans_y_spin.setValue(0.415)
        mc.set_output_dir(str(out_dir), save=False)
        mc.set_auto_load_dose(True, save=False)
        mc.set_aperture_file(str(temp_ap_path), silent=True, save=False)
        _settle(app, 3)

        saved_yaml = session.save_study("Preclinical MC Plan", win)
        assert saved_yaml.is_file()

        sidecar_ap = studies_dir / "Preclinical_MC_Plan_aperture.ap"
        assert sidecar_ap.is_file(), "Expected <safe>_aperture.ap sidecar next to study YAML"
        assert sidecar_ap.read_text(encoding="utf-8") == ap_content

        raw_yaml = yaml.safe_load(saved_yaml.read_text(encoding="utf-8"))
        assert raw_yaml["mc"]["aperture_sidecar"] == "Preclinical_MC_Plan_aperture.ap"
        assert raw_yaml["mc"]["beam_source"] == "phsp"
        assert raw_yaml["mc"]["histories"] == 250_000
        assert raw_yaml["mc"]["override_histories"] is True
        assert raw_yaml["mc"]["num_threads"] == 4
        assert raw_yaml["mc"]["apply_position"] is True
        assert raw_yaml["mc"]["trans_x"] == pytest.approx(-0.245)
        assert raw_yaml["mc"]["trans_y"] == pytest.approx(0.415)
        assert raw_yaml["mc"]["output_dir"] == str(out_dir)
        assert raw_yaml["mc"]["auto_load_dose"] is True
        assert raw_yaml["mc"]["aperture_sent"] is True

        # Delete the original temporary /tmp/*.ap file so ONLY the sidecar survives!
        temp_ap_path.unlink()
        assert not temp_ap_path.exists()

        # Scramble MC state completely before restoring the study
        mc._rb_param_mode.setChecked(True)
        mc.template_file = None
        mc.phsp_file = None
        mc.parameter_file = None
        mc.set_num_histories(100, save=False)
        mc._override_hist_cb.setChecked(False)
        mc.set_num_threads(1, save=False)
        mc._apply_pos_cb.setChecked(False)
        mc._trans_x_spin.setValue(0.0)
        mc._trans_y_spin.setValue(0.0)
        mc.output_dir = None
        mc.auto_load_dose = False
        mc.aperture_file = None
        mc.aperture_sent = False
        _settle(app, 2)

        session.load_study(saved_yaml, win)
        _settle(app, 6)

        assert mc.beam_source_mode == "phsp"
        assert mc._rb_phsp_mode.isChecked() is True
        assert mc.template_file == str(tpl_file)
        assert mc.phsp_file == str(phsp_file)
        assert mc.parameter_file == str(param_file)
        assert mc.num_histories == 250_000
        assert mc._override_hist_cb.isChecked() is True
        assert mc.num_threads == 4
        assert mc._apply_pos_cb.isChecked() is True
        assert mc._trans_x_spin.value() == pytest.approx(-0.245)
        assert mc._trans_y_spin.value() == pytest.approx(0.415)
        assert getattr(mc, "output_dir", None) == str(out_dir)
        assert mc.auto_load_dose is True
        assert mc._auto_load_dose_cb.isChecked() is True
        assert mc.aperture_sent is True
        assert mc.aperture_file == str(sidecar_ap)
        assert Path(mc.aperture_file).read_text(encoding="utf-8") == ap_content

        # Clearing aperture and re-saving must unlink the stale <safe>_aperture.ap sidecar
        mc.aperture_file = None
        mc.aperture_sent = False
        session.save_study("Preclinical MC Plan", win)
        assert not sidecar_ap.exists()
    finally:
        if temp_ap_path.exists():
            temp_ap_path.unlink()


def test_home_mc_workspace_status_and_main_window_mc_tab_readiness(isolated_tps_env):
    """Verify HomePanel._mc_status and MainWindow Monte Carlo ✓ tab readiness & tooltips."""
    app, win, _studies_dir, tmp_path = isolated_tps_env
    ct = win.ct_panel
    mc = win.mc_panel
    home = win.home_panel
    mc_idx = win._tab_index["mc"]

    # Force clean unconfigured starting state
    mc._rb_phsp_mode.setChecked(True)
    mc.topas_path = ""
    mc.phsp_file = None
    mc.aperture_file = None
    mc.aperture_sent = False
    home.refresh_status()
    _settle(app, 2)

    assert home._mc_status.text() == "Not configured"
    assert home._mc_status.objectName() == "statusEmpty"
    assert win.tabs.tabText(mc_idx) == "Monte Carlo"
    assert "CT" in win.tabs.tabToolTip(mc_idx)

    # Load CT + executable + template, still missing .phsp -> specific phsp tooltip
    ct_file = tmp_path / "ready_ct.nii.gz"
    _write_coronal_test_ct(ct_file)
    ct._load_path(str(ct_file))
    _settle(app, 4)

    fake_topas = tmp_path / "topas_exec"
    fake_topas.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(fake_topas, 0o755)
    tpl_file = tmp_path / "tpl.txt"
    tpl_file.write_text('# PHASESPACE_FILE_PLACEHOLDER\n', encoding="utf-8")

    mc.topas_path = str(fake_topas)
    mc.set_template_file(str(tpl_file), save=False)
    assert mc.is_ready_to_run() is False
    win.update_workflow_status()
    assert win.tabs.tabText(mc_idx) == "Monte Carlo"
    assert ".phsp" in win.tabs.tabToolTip(mc_idx)

    # Provide valid .phsp file (even WITHOUT aperture_sent!) -> Monte Carlo tab gets ✓!
    phsp_file = tmp_path / "ASCIIOutput_1M.phsp"
    phsp_file.write_text("0 0 0 0 0 1 1 11 1 0\n", encoding="utf-8")
    mc.set_phsp_file(str(phsp_file), save=False)
    assert mc.is_ready_to_run() is True
    win.update_workflow_status()
    _settle(app, 2)

    assert win.tabs.tabText(mc_idx) == "✓ Monte Carlo"
    assert win.tabs.tabToolTip(mc_idx) == "Ready to simulate"
    assert home._mc_status.text() == "Phase Space · ASCIIOutput_1M.phsp"
    assert home._mc_status.objectName() == "statusReady"

    # Adding an aperture appends "· Aperture ready"
    ap_file = tmp_path / "portal.ap"
    ap_file.write_text("3\n-0.2 -0.2\n0.2 -0.2\n0.0 0.2\n", encoding="utf-8")
    mc.set_aperture_file(str(ap_file), silent=True)
    _settle(app, 2)
    assert home._mc_status.text() == "Phase Space · ASCIIOutput_1M.phsp · Aperture ready"

    # Parameter mode readiness & status
    prm_file = tmp_path / "beam_model_aperture.txt"
    prm_file.write_text("i:Ts/Seed = 1\n", encoding="utf-8")
    mc.aperture_file = None
    mc.aperture_sent = False
    mc.parameter_file = str(prm_file)
    mc._rb_param_mode.setChecked(True)
    win.update_workflow_status()
    assert win.tabs.tabText(mc_idx) == "✓ Monte Carlo"
    assert home._mc_status.text() == "Parameter · beam_model_aperture.txt"

    # Running process status
    assert mc.is_running() is False
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    try:
        mc.topas_process = proc
        assert mc.is_running() is True
        home._refresh_mc_status()
        assert home._mc_status.text() == "Simulation running…"
        assert home._mc_status.objectName() == "statusReady"
        mc.stop_all_processes()
        assert mc.is_running() is False
    finally:
        mc.topas_process = None
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)


def test_close_event_guards_running_topas_and_terminates_all_processes(
    isolated_tps_env, monkeypatch
):
    """Verify MainWindow.closeEvent prompts when TOPAS is running and kills child processes on Yes."""
    _app_inst, win, _studies_dir, _tmp_path = isolated_tps_env
    mc = win.mc_panel

    topas_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    preview_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    mc.topas_process = topas_proc
    mc.preview_process = preview_proc

    prompts: list[tuple[str, str]] = []

    try:
        # 1) User clicks No -> close is cancelled and processes keep running
        def _choose_no(_parent, title, text, *_args, **_kwargs):
            prompts.append((title, text))
            return QMessageBox.No

        monkeypatch.setattr(QMessageBox, "question", _choose_no)
        ev_no = QCloseEvent()
        win.closeEvent(ev_no)
        assert not ev_no.isAccepted()
        assert len(prompts) == 1
        assert prompts[0][0] == "Simulation Running"
        assert topas_proc.poll() is None
        assert preview_proc.poll() is None

        # 2) User clicks Yes -> close is accepted and both processes are terminated cleanly
        monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.Yes)
        ev_yes = QCloseEvent()
        win.closeEvent(ev_yes)
        assert ev_yes.isAccepted()
        topas_proc.wait(timeout=3)
        preview_proc.wait(timeout=3)
        assert topas_proc.poll() is not None
        assert preview_proc.poll() is not None
    finally:
        for p in (topas_proc, preview_proc):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=2)
        mc.topas_process = None
        mc.preview_process = None


def test_live_gamma_window_refresh_on_rtdose_reload_scale_and_normalization(isolated_tps_env):
    """Verify loading a new RT Dose, scaling, or normalizing to Rx live-updates an open GammaWindow."""
    app, win, _studies_dir, tmp_path = isolated_tps_env
    ct = win.ct_panel

    ct_file = tmp_path / "live_gamma_ct.nii.gz"
    _write_coronal_test_ct(ct_file)
    ct._load_path(str(ct_file))
    _settle(app, 5)

    # Load a target structure for Structure Centroid normalization
    dims = ct.image.GetDimensions()  # (64, 24, 64)
    sp = ct.image.GetSpacing()
    ori = ct.image.GetOrigin()
    seg_arr = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    seg_arr[24:40, 8:16, 24:40] = 1
    seg_img = sitk.GetImageFromArray(seg_arr)
    seg_img.SetSpacing(sp)
    seg_img.SetOrigin(ori)
    seg_path = tmp_path / "target_seg.nii.gz"
    sitk.WriteImage(seg_img, str(seg_path))
    ct._on_load_nifti_seg_path(str(seg_path))
    _settle(app, 4)
    target_name = next(iter(ct.structures.keys()))

    # Build a 4.0 Gy Gaussian beam DICOM RTDOSE and a 2.0 Gy uncalibrated MC DICOM RTDOSE
    cx, cy, cz = ct.image.GetCenter()
    xs = (ori[0] + np.arange(dims[0], dtype=np.float64) * sp[0]) - cx
    ys = (ori[1] + np.arange(dims[1], dtype=np.float64) * sp[1]) - cy
    zs = (ori[2] + np.arange(dims[2], dtype=np.float64) * sp[2]) - cz
    zz, _yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    beam_unit = np.exp(-((xx**2 + zz**2) / (2.0 * 2.6**2)))

    dose_4gy_dcm = _write_synthetic_rtdose_dcm(
        tmp_path / "dose_4gy.dcm", 4.0 * beam_unit, spacing_xyz=sp, origin_xyz=ori
    )
    dose_2gy_dcm = _write_synthetic_rtdose_dcm(
        tmp_path / "dose_2gy.dcm", 2.0 * beam_unit, spacing_xyz=sp, origin_xyz=ori
    )

    # Synthesize a calibrated 4.0 Gy film (D = 10.0 * netOD) and register it on Coronal
    ct._on_load_rtdose_path(str(dose_4gy_dcm))
    _settle(app, 4)
    film_png = _synthesize_ebt3_film_png(
        ct, tmp_path / "film_4gy.png", pixel_size=0.15, cal_a=10.0, cal_b=0.0
    )

    # Now load the 2.0 Gy RTDOSE first and open GammaWindow with fixed TG-235 batch calibration
    ct._on_load_rtdose_path(str(dose_2gy_dcm))
    _settle(app, 4)
    ct._on_load_rcf_image_path(film_png)
    ct.rcf_pixel_size_spin.setValue(0.15)
    ct.rcf_offset_x_spin.setValue(0.0)
    ct.rcf_offset_y_spin.setValue(0.0)
    ct._set_rcf_film_depth()

    gw = ct._on_open_rcf_gamma()
    gw.calibration_combo.setCurrentText(CAL_POLYNOMIAL)
    gw.cal_a_spin.setValue(10.0)
    gw.cal_b_spin.setValue(0.0)
    _settle(app, 3)

    # 2.0 Gy RT Dose vs 4.0 Gy calibrated film fails 3% / 1 mm badly
    assert float(np.nanmax(gw.last_result.dose_ref)) == pytest.approx(2.0, rel=0.03)
    assert gw.pass_rate < 50.0
    assert gw.mean_gamma > 1.0

    # 1) Live refresh via dose_scale_spin (2.0x -> 4.0 Gy) without clicking Recompute!
    ct.dose_scale_spin.setValue(2.0)
    _settle(app, 3)
    assert float(np.nanmax(gw.last_result.dose_ref)) == pytest.approx(4.0, rel=0.03)
    assert gw.pass_rate >= 97.0
    assert gw.mean_gamma < 0.25

    # Reset scale back to 1.0 -> drops back to 2.0 Gy
    ct.dose_scale_spin.setValue(1.0)
    _settle(app, 3)
    assert float(np.nanmax(gw.last_result.dose_ref)) == pytest.approx(2.0, rel=0.03)
    assert gw.pass_rate < 50.0

    # 2) Live refresh via Dose Normalization to Rx = 4.0 Gy!
    ct.prescription_dose_spin.setValue(4.0)
    ct.ref_target_spin.setValue(100.0)
    ct.ref_anchor_combo.setCurrentText("Structure centroid")
    ct.ref_structure_combo.setCurrentText(target_name)
    ct.ref_point_radius_spin.setValue(0.5)
    ct._update_ref_point_dose(interactive=False)
    _settle(app, 3)
    assert float(np.nanmax(gw.last_result.dose_ref)) == pytest.approx(4.0, rel=0.08)
    assert gw.pass_rate >= 95.0

    # 3) Live refresh when loading a brand-new TOPAS RT Dose file via _on_load_rtdose_path!
    ct.ref_point_world = None
    ct.ref_point_anchor_value = None
    ct._clear_ref_point_markers()
    ct.ref_anchor_combo.setCurrentIndex(0)
    ct._on_load_rtdose_path(str(dose_2gy_dcm))
    _settle(app, 4)
    assert float(np.nanmax(gw.last_result.dose_ref)) == pytest.approx(2.0, rel=0.03)
    assert gw.pass_rate < 50.0

    ct._on_load_rtdose_path(str(dose_4gy_dcm))
    _settle(app, 4)
    assert float(np.nanmax(gw.last_result.dose_ref)) == pytest.approx(4.0, rel=0.03)
    assert gw.pass_rate >= 97.0


def test_halfway_save_resume_and_clean_study_switching(isolated_tps_env):
    """Verify halfway save/resume, imported mask persistence, study switching, Compute DRVH, and CT dose-rate sync."""
    app, win, studies_dir, tmp_path = isolated_tps_env
    ct = win.ct_panel
    cc = win.cc_panel
    mc = win.mc_panel
    dvh = win.dvh_panel
    seg = win.get_panel("seg")

    ct_file_a = tmp_path / "study_a_ct.nii.gz"
    ct_file_b = tmp_path / "study_b_ct.nii.gz"
    _write_coronal_test_ct(ct_file_a)
    _write_coronal_test_ct(ct_file_b)

    # ── 1a. Halfway stage: CT only ────────────────────────────────────────
    ct._load_path(str(ct_file_b))
    _settle(app, 4)
    study_ct_only_yaml = session.save_study("Halfway_CT_Only", win)
    assert study_ct_only_yaml.is_file()

    # ── 1b. Halfway stage: CT + drawn contour + unimported Segmentation mask, NO dose
    dims = ct.image.GetDimensions()
    sp = ct.image.GetSpacing()
    ori = ct.image.GetOrigin()
    zyx_shape = (dims[2], dims[1], dims[0])

    drawn_b = np.zeros(zyx_shape, dtype=np.uint8)
    drawn_b[18:30, 6:14, 18:30] = 1
    ct._contour_register_structure("Drawn_OAR_B", drawn_b, (0.9, 0.5, 0.1))

    if seg is not None:
        seg._sync_ct_volume()
        raw_mask_b = np.zeros(zyx_shape, dtype=np.uint8)
        raw_mask_b[20:36, 8:16, 20:36] = 1
        seg._apply_raw_results(
            {2: raw_mask_b},
            {2: {"name": "Lung_Seg_B", "color": (0.2, 0.8, 0.6)}},
            0.1,
        )

    study_b_yaml = session.save_study("Halfway_Study_B", win)
    assert study_b_yaml.is_file()

    # ── 1c. Halfway stage: CT + PTV + BEV aperture without dose ───────────
    ct.ptv_combo.setCurrentText("Drawn_OAR_B")
    cc.sync_from_ct()
    cc.margin_spin.setValue(1.0)
    cc._on_extract_bev(silent=True)
    assert len(cc.bev_points) >= 3
    study_bev_only_yaml = session.save_study("Halfway_BEV_Only", win)
    assert study_bev_only_yaml.is_file()

    # ── 1d. Halfway stage: completed MC output banner before loading dose ─
    cx_b, cy_b, cz_b = ct.image.GetCenter()
    xs_b = (ori[0] + np.arange(dims[0], dtype=np.float64) * sp[0]) - cx_b
    ys_b = (ori[1] + np.arange(dims[1], dtype=np.float64) * sp[1]) - cy_b
    zs_b = (ori[2] + np.arange(dims[2], dtype=np.float64) * sp[2]) - cz_b
    zz_b, _yy_b, xx_b = np.meshgrid(zs_b, ys_b, xs_b, indexing="ij")
    dose_b_dcm = _write_synthetic_rtdose_dcm(
        tmp_path / "dose_b_mc_unloaded.dcm",
        3.0 * np.exp(-((xx_b**2 + zz_b**2) / (2.0 * 2.5**2))),
        spacing_xyz=sp,
        origin_xyz=ori,
    )
    cc._on_send_to_mc()
    mc._update_last_dose_banner(str(dose_b_dcm))
    assert mc._result_bar.isVisible()
    assert ct._dose_raw is None
    study_mc_banner_yaml = session.save_study("Halfway_MC_Banner", win)
    assert study_mc_banner_yaml.is_file()

    # ── 2. Build Full Study A (CT + imported masks + BEV + MC + Dose + Film + Gamma + UHDR + Bio)
    ct._load_path(str(ct_file_a))
    _settle(app, 4)
    imp_ptv = np.zeros(zyx_shape, dtype=np.uint8)
    imp_ptv[24:40, 8:16, 24:40] = 1
    imp_lung = np.zeros(zyx_shape, dtype=np.uint8)
    imp_lung[10:22, 6:16, 10:22] = 1
    ct.workspace.import_structures(
        {"Mouse_PTV": imp_ptv, "Mouse_Lung": imp_lung},
        colors={"Mouse_PTV": (1.0, 0.2, 0.2), "Mouse_Lung": (0.2, 0.7, 1.0)},
        set_ptv="Mouse_PTV",
    )
    _settle(app, 3)

    cc.sync_from_ct()
    cc.margin_spin.setValue(1.5)
    cc._on_extract_bev(silent=True)
    assert len(cc.bev_points) >= 3
    cc._on_send_to_mc()
    assert mc.aperture_sent is True and mc.aperture_file is not None

    cx, cy, cz = ct.image.GetCenter()
    xs = (ori[0] + np.arange(dims[0], dtype=np.float64) * sp[0]) - cx
    ys = (ori[1] + np.arange(dims[1], dtype=np.float64) * sp[1]) - cy
    zs = (ori[2] + np.arange(dims[2], dtype=np.float64) * sp[2]) - cz
    zz, _yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    dose_a_dcm = _write_synthetic_rtdose_dcm(
        tmp_path / "dose_a_10gy.dcm",
        10.0 * np.exp(-((xx**2 + zz**2) / (2.0 * 3.0**2))),
        spacing_xyz=sp,
        origin_xyz=ori,
    )
    ct._on_load_rtdose_path(str(dose_a_dcm))
    mc._update_last_dose_banner(str(dose_a_dcm))
    _settle(app, 4)

    film_a_png = _synthesize_ebt3_film_png(
        ct, tmp_path / "film_a.png", pixel_size=0.15, cal_a=10.0, cal_b=0.0
    )
    ct._on_load_rcf_image_path(film_a_png)
    ct.rcf_pixel_size_spin.setValue(0.15)
    ct._set_rcf_film_depth()
    gw = ct._on_open_rcf_gamma()
    assert gw is not None and gw.isVisible()
    pw = ct._open_profile_window(
        "Coronal",
        (ori[0], cy, cz),
        (ori[0] + (dims[0] - 1) * sp[0], cy, cz),
    )
    assert pw is not None and pw.isVisible()
    mc.console_output.setPlainText("Study A simulated console output")

    # Verify Compute DRVH switches to DRVH sub-tab and syncs live with CT Dose Rate (Wash)
    dvh._right_tabs.setCurrentIndex(0)
    dvh._prf_spin.setValue(90.0)
    dvh._pulse_us_spin.setValue(3.2)
    dvh._n_pulses_spin.setValue(5)
    dvh._uhdr_spin.setValue(50.0)
    dvh._btn_compute_drvh.click()
    _settle(app, 3)
    assert dvh._right_tabs.currentIndex() == 1
    assert "Mouse_PTV" in dvh._drvhs

    ct.open_section("dose")
    ct.dose_display_combo.setCurrentText("Dose Rate (Wash)")
    _settle(app, 2)
    t_5p = 4.0 / 90.0 + 3.2e-6
    assert ct._dose_rate_Ttotal == pytest.approx(t_5p, rel=1e-4)
    max_rate_5p = ct._max_dose
    assert not ct._dr_timing_lbl.isHidden() and "5 pulses" in ct._dr_timing_lbl.text()

    # Changing Pulses in DVH live-updates CT Dose Rate overlay immediately!
    dvh._n_pulses_spin.setValue(9)
    _settle(app, 2)
    t_9p = 8.0 / 90.0 + 3.2e-6
    assert ct._dose_rate_Ttotal == pytest.approx(t_9p, rel=1e-4)
    assert ct._max_dose == pytest.approx(max_rate_5p * (t_5p / t_9p), rel=1e-3)

    if "bio" in getattr(win, "_extensions", {}):
        win.set_extension_mounted("bio", True)
        _settle(app, 2)

    study_a_yaml = tmp_path / "custom_folder" / "Full_Study_A.yaml"
    saved_a = session.save_study("Full_Study_A", win, out_path=study_a_yaml)
    assert saved_a == study_a_yaml and saved_a.is_file()

    # ── 3. Switch from Full Study A -> Halfway Study B: ZERO stale state may remain!
    session.load_study(study_b_yaml, win)
    _settle(app, 4)

    assert ct._gamma_window is None
    assert not gw.isVisible()
    assert getattr(ct, "_profile_windows", []) == []
    assert not pw.isVisible()
    assert ct._dose_raw is None and ct.dose_image is None
    assert ct.rcf_image_path is None
    assert ct.dose_display_combo.currentText() == "Off"
    assert ct._dose_scale_lbl.text() == "Dose Scale (×)"
    assert set(ct.structures.keys()) == {"Drawn_OAR_B"}
    assert cc.bev_points == []
    assert not cc.btn_export.isEnabled() and not cc.btn_to_mc.isEnabled()
    assert mc.aperture_file is None and mc.aperture_sent is False
    assert not mc._result_bar.isVisible()
    assert mc.console_output.toPlainText() == ""
    assert dvh._dvhs == {} and dvh._drvhs == {}
    assert dvh.metrics_table.rowCount() == 0
    assert dvh.drvh_metrics_table.rowCount() == 0
    assert dvh._status_lbl.text() == "No RT Dose loaded."
    assert dvh._right_tabs.currentIndex() == 0
    assert "bio" not in win._tab_index
    if "bio" in win.extension_panels:
        assert win.extension_panels["bio"]._results == {}
    if seg is not None:
        assert 2 in seg._post_masks and np.any(seg._post_masks[2])

    # ── 3b. Verify other halfway stages (CT only, BEV only, MC banner before dose)
    session.load_study(study_ct_only_yaml, win)
    _settle(app, 3)
    assert ct.image is not None and ct.structures == {} and ct._dose_raw is None
    assert cc.bev_points == [] and not mc._result_bar.isVisible()

    session.load_study(study_bev_only_yaml, win)
    _settle(app, 3)
    assert ct.ptv_name == "Drawn_OAR_B"
    assert len(cc.bev_points) >= 3 and cc.btn_to_mc.isEnabled()
    assert ct._dose_raw is None and not mc._result_bar.isVisible()

    session.load_study(study_mc_banner_yaml, win)
    _settle(app, 3)
    assert not mc._result_bar.isHidden()
    win.navigate_to("mc")
    _settle(app, 2)
    assert mc._result_bar.isVisible()
    assert mc.last_dose_output == str(dose_b_dcm)
    assert mc.aperture_sent is True and mc.aperture_file is not None
    assert ct._dose_raw is None and dvh._dvhs == {}

    # ── 4. Switch back from Halfway Study B -> Full Study A + re-save via _on_save_study
    session.load_study(study_a_yaml, win)
    _settle(app, 5)

    assert win._current_study_path == str(study_a_yaml.resolve())
    assert set(ct.structures.keys()) == {"Mouse_PTV", "Mouse_Lung"}
    assert ct.ptv_name == "Mouse_PTV"
    assert ct._dose_raw is not None and ct.rcf_image_path == str(film_a_png)
    assert ct.dose_display_combo.currentText() == "Dose Rate (Wash)"
    assert ct._dose_rate_Ttotal == pytest.approx(t_9p, rel=1e-4)
    assert len(cc.bev_points) >= 3
    assert mc.aperture_sent is True and mc.aperture_file is not None
    assert not mc._result_bar.isHidden()
    assert dvh._n_pulses_spin.value() == 9
    assert dvh._prf_spin.value() == pytest.approx(90.0)
    assert dvh._uhdr_spin.value() == pytest.approx(50.0)
    assert dvh._right_tabs.currentIndex() == 1
    assert set(dvh._drvhs.keys()) == {"Mouse_PTV", "Mouse_Lung"}
    if "bio" in getattr(win, "_extensions", {}):
        assert "bio" in win._tab_index

    # Overwrite Study A in-place twice via _on_save_study and verify imported masks survive multiple cycles!
    win._on_save_study()
    win._on_save_study()
    session.load_study(study_b_yaml, win)
    _settle(app, 3)
    session.load_study(study_a_yaml, win)
    _settle(app, 4)
    assert set(ct.structures.keys()) == {"Mouse_PTV", "Mouse_Lung"}
    win._on_save_study()
    session.load_study(study_a_yaml, win)
    _settle(app, 4)
    assert set(ct.structures.keys()) == {"Mouse_PTV", "Mouse_Lung"}

