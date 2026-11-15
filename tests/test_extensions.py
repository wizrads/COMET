"""Tests for WorkspaceAPI, plug-and-play extension panels, FLASHBiologyPanel,
study YAML persistence, and end-to-end mc_records + uncertainty integration.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import re

import matplotlib.collections as mcoll
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, RTDoseStorage, generate_uid
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QGroupBox,
    QLabel,
    QPushButton,
    QTabBar,
    QTabWidget,
    QTableWidget,
    QToolButton,
    QWidget,
)
import SimpleITK as sitk

from test_ui_smooth import _app, _settle  # configures Qt + QVTKRWIBase first

from extensions import load_extensions
from extensions.example_flash_biology import FLASHBiologyPanel
from main_window import MainWindow
from panels import WorkspaceAPI
from panels.base import set_sidebar_width, sidebar_width
from panels.mc_records import (
    build_companion_uncertainty_dcm,
    build_mc_records,
    save_mc_records,
)
from panels.uncertainty import discover_companion_files, load_companion_uncertainty
import session
import theme


def _write_rtdose_dcm(
    path: Path,
    grid_zyx: np.ndarray,
    *,
    origin_lps: tuple[float, float, float] = (-5.0, -5.0, 0.0),
    spacing_xyz: tuple[float, float, float] = (0.5, 0.5, 1.0),
    two_d_if_single_slice: bool = False,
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
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 32
    ds.BitsStored = 32
    ds.HighBit = 31
    ds.PixelRepresentation = 0
    ds.ImagePositionPatient = [float(v) for v in origin_lps]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [float(sy), float(sx)]
    if two_d_if_single_slice and nz == 1:
        ds.SliceThickness = float(sz)
    else:
        ds.NumberOfFrames = int(nz)
        ds.GridFrameOffsetVector = [float(i * sz) for i in range(nz)]

    peak = float(arr.max())
    scale = (peak / float((1 << 31) - 1)) if peak > 0.0 else 1.0e-6
    quant = np.round(arr / scale).astype(np.uint32) if peak > 0.0 else np.zeros_like(arr, dtype=np.uint32)
    if two_d_if_single_slice and nz == 1:
        quant = quant[0]

    ds.DoseGridScaling = float(scale)
    ds.PixelData = np.ascontiguousarray(quant).tobytes()
    pydicom.dcmwrite(str(path), ds, write_like_original=False)
    return path


def _write_synthetic_study_files(study_dir: Path) -> dict:
    """Create a phantom CT, 3-structure NIfTI segmentation, RT Dose, 1σ, and RECORDS."""
    study_dir.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = 10, 16, 16
    spacing_xyz = (0.5, 0.5, 1.0)
    origin_lps = (-4.0, -4.0, 0.0)

    # DICOM CT volume with realistic soft-tissue / bone HU values and non-zero LPS origin
    import utils

    hu = np.full((nz, ny, nx), 35, dtype=np.int16)
    hu[2:8, 4:12, 4:12] = 65
    ct_path = study_dir / "phantom_ct_dicom"
    utils.save_dicom(
        utils.arrays_to_vtk_image(hu, spacing_xyz, origin_lps),
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        str(ct_path),
    )

    # Segmentation with PTV, high-dose-rate normal tissue, and low-dose-rate OAR
    seg = np.zeros((nz, ny, nx), dtype=np.uint8)
    seg[3:7, 5:10, 5:10] = 1  # PTV_Tumor
    seg[3:7, 5:10, 10:14] = 2  # Brain_Normal (high dose rate >= 40 Gy/s)
    seg[1:4, 1:4, 1:4] = 3  # Lung_OAR (low dose rate < 40 Gy/s)
    seg_img = sitk.GetImageFromArray(seg)
    seg_img.SetSpacing(spacing_xyz)
    seg_img.SetOrigin(origin_lps)
    seg_path = study_dir / "structures.nii.gz"
    sitk.WriteImage(seg_img, str(seg_path))

    labels_csv = study_dir / "structures.labels.csv"
    labels_csv.write_text(
        "LabelValue,Name,Color_R,Color_G,Color_B\n"
        "1,PTV_Tumor,239,68,68\n"
        "2,Brain_Normal,59,130,246\n"
        "3,Lung_OAR,16,185,129\n",
        encoding="utf-8",
    )

    # Raw unscaled MC dose grid (around ~5 Gy in PTV, ~4 Gy in Brain, ~0.00005 Gy in Lung)
    dose_raw = np.full((nz, ny, nx), 0.00002, dtype=np.float64)
    yy, xx = np.meshgrid(np.linspace(-0.2, 0.2, ny), np.linspace(-0.2, 0.2, nx), indexing="ij")
    beam_profile = 1.0 - 0.15 * (xx * xx + yy * yy)
    dose_raw[3:7, 5:10, 5:10] = 5.0 * beam_profile[5:10, 5:10]
    dose_raw[3:7, 5:10, 10:14] = 4.0 * beam_profile[5:10, 10:14]
    dose_raw[1:4, 1:4, 1:4] = 0.00005  # 1 pulse @ 3.2 us -> 15.6 Gy/s (< 40 Gy/s)

    unc_raw = 0.03 * dose_raw  # 3% 1-sigma statistical uncertainty
    dose_path = _write_rtdose_dcm(
        study_dir / "mc_dose.dcm", dose_raw, origin_lps=origin_lps, spacing_xyz=spacing_xyz
    )
    unc_path = _write_rtdose_dcm(
        study_dir / "mc_dose_uncertainty.dcm",
        unc_raw,
        origin_lps=origin_lps,
        spacing_xyz=spacing_xyz,
    )
    records = {
        "schema_version": 1,
        "dose_file": dose_path.name,
        "uncertainty_file": unc_path.name,
        "code": {"name": "OpenTOPAS", "topas_version": "4.0", "geant4_version": "11.2"},
        "source": {"mode": "phsp", "histories_simulated": 2_000_000, "seed": 7},
    }
    save_mc_records(records, dose_path)

    return {
        "ct_path": ct_path,
        "seg_path": seg_path,
        "dose_path": dose_path,
        "unc_path": unc_path,
        "hu": hu,
        "spacing_xyz": spacing_xyz,
        "origin_lps": origin_lps,
        "dose_raw": dose_raw,
        "unc_raw": unc_raw,
        "records": records,
    }


def test_workspace_api_exact_arrays_structures_and_uhdr(tmp_path):
    app = _app()
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app, 3)

    try:
        # Default startup mounts the 5 core tabs plus auto_mount Segmentation
        assert w.tabs.count() == 6
        assert [w.tabs.tabText(i).removeprefix("✓ ") for i in range(w.tabs.count())] == [
            "Home", "CT", "Collimator", "Monte Carlo", "DVH", "Segmentation"
        ]
        assert isinstance(w.ct_panel.workspace, WorkspaceAPI)

        ws = w.home_panel.workspace
        assert not ws.has_ct
        assert not ws.has_dose
        assert not ws.has_uncertainty
        assert not ws.has_structures
        assert ws.ct_volume() is None
        assert ws.dose_array() is None
        assert ws.dose_uncertainty_array() is None
        assert ws.structure_names() == []
        assert ws.ptv_name is None
        assert ws.structure_dose("PTV_Tumor") is None
        assert ws.mc_records is None

        synth = _write_synthetic_study_files(tmp_path / "ws_case")
        ct = w.ct_panel
        ct._load_path(str(synth["ct_path"]))
        _settle(app, 3)
        ct._on_load_nifti_seg_path(str(synth["seg_path"]))
        _settle(app, 2)
        ct.ptv_combo.setCurrentText("PTV_Tumor")
        ct._on_load_rtdose_path(str(synth["dose_path"]))
        _settle(app, 3)

        # Apply prescription + explicit 2.5x normalization scale
        ct.prescription_dose_spin.setValue(12.5)
        ct.dose_scale_spin.setValue(2.5)
        _settle(app, 2)

        assert ws.has_ct and ws.has_dose and ws.has_uncertainty and ws.has_structures
        hu_zyx, sp_mm, org_mm = ws.ct_volume()
        assert hu_zyx.shape == synth["hu"].shape
        assert np.array_equal(hu_zyx, synth["hu"])
        assert sp_mm == pytest.approx(synth["spacing_xyz"])
        assert org_mm == pytest.approx(synth["origin_lps"])

        scaled_dose = ws.dose_array()
        scaled_unc = ws.dose_uncertainty_array()
        assert scaled_dose == pytest.approx(synth["dose_raw"] * 2.5, rel=1e-5, abs=1e-7)
        assert scaled_unc == pytest.approx(synth["unc_raw"] * 2.5, rel=1e-5, abs=1e-7)
        assert ws.prescription_gy == pytest.approx(12.5)
        assert ws.mc_records is not None
        assert ws.mc_records["source"]["histories_simulated"] == 2_000_000

        assert ws.structure_names() == ["PTV_Tumor", "Brain_Normal", "Lung_OAR"]
        assert ws.ptv_name == "PTV_Tumor"
        ptv_col = ws.structure_color("PTV_Tumor")
        assert ptv_col == pytest.approx((239 / 255.0, 68 / 255.0, 68 / 255.0), abs=1e-3)

        ptv_info = ws.structure_dose("PTV_Tumor")
        assert ptv_info is not None
        assert ptv_info["name"] == "PTV_Tumor"
        assert ptv_info["coverage"] == pytest.approx(1.0)
        expected_vox = 4 * 5 * 5  # z=3:7 (4), y=5:10 (5), x=5:10 (5) -> 100 voxels
        expected_cc = expected_vox * (0.5 * 0.5 * 1.0) / 1000.0
        assert ptv_info["volume_cc"] == pytest.approx(expected_cc)
        assert ptv_info["doses_gy"].size == expected_vox
        assert ptv_info["sigmas_gy"] == pytest.approx(0.03 * ptv_info["doses_gy"], rel=1e-4)

        # Live reactive UHDR parameter readout
        dvh = w.dvh_panel
        dvh._prf_spin.setValue(200.0)
        dvh._pulse_us_spin.setValue(4.0)
        dvh._n_pulses_spin.setValue(5)
        dvh._uhdr_spin.setValue(45.0)
        uhdr = ws.uhdr_params()
        assert uhdr["prf_hz"] == pytest.approx(200.0)
        assert uhdr["pulse_width_us"] == pytest.approx(4.0)
        assert uhdr["n_pulses"] == 5
        assert uhdr["delivery_time_s"] == pytest.approx((5 - 1) / 200.0 + 4.0e-6)
        assert uhdr["uhdr_threshold_gy_s"] == pytest.approx(45.0)

        ws.navigate_to("dvh")
        assert w.tabs.currentIndex() == w._tab_index["dvh"]
        ws.show_status("Workspace status verified", 2000)
        assert w.statusBar().currentMessage() == "Workspace status verified"
    finally:
        w.ct_panel.cleanup()
        w.close()


def test_extension_discovery_flash_biology_math_theme_and_session_roundtrip(tmp_path, monkeypatch):
    app = _app()
    orig_mode = theme.current_mode()
    theme.apply_theme(app, "dark")

    studies_dir = tmp_path / "studies"
    monkeypatch.setattr(session, "get_studies_dir", lambda: studies_dir)

    # 1. Verify CLI --examples parser support
    import main as main_mod

    qt_argv, use_vtk, enable_examples = main_mod.parse_cli_args(["main.py", "--examples"])
    assert qt_argv == ["main.py"]
    assert use_vtk is False
    assert enable_examples is True

    # 2. Custom auto_mount=True extension discovery from external folder
    custom_dir = tmp_path / "custom_ext"
    custom_dir.mkdir()
    (custom_dir / "sample_probe.py").write_text(
        "from PySide6.QtWidgets import QLabel, QVBoxLayout\n"
        "from panels.base import BasePanel\n\n"
        "class SampleProbePanel(BasePanel):\n"
        "    key = 'probe'\n"
        "    title = 'Dose Probe'\n"
        "    icon_name = 'chart'\n"
        "    auto_mount = True\n"
        "    def _build(self):\n"
        "        self.calls = 0\n"
        "        self.themes = 0\n"
        "        lay = QVBoxLayout(self)\n"
        "        self.lbl = QLabel('probe')\n"
        "        lay.addWidget(self.lbl)\n"
        "    def on_study_changed(self):\n"
        "        self.calls += 1\n"
        "    def on_theme_changed(self):\n"
        "        self.themes += 1\n",
        encoding="utf-8",
    )

    w = MainWindow(enable_examples=True)
    w.resize(1400, 900)
    w.show()
    _settle(app, 3)

    w_restored = None
    try:
        # enable_examples=True mounts FLASHBiologyPanel alongside Segmentation (7 tabs)
        assert "bio" in w.extension_panels
        bio = w.extension_panels["bio"]
        assert isinstance(bio, FLASHBiologyPanel)
        assert "bio" in w._tab_index
        assert w.tabs.count() == 7

        # Discover custom auto_mount=True extension
        loaded = load_extensions(w, directory=custom_dir)
        assert len(loaded) == 1
        probe = w.extension_panels["probe"]
        assert "probe" in w._tab_index
        assert w.tabs.count() == 8
        w.set_extension_mounted("probe", False)
        assert "probe" not in w._tab_index
        assert w.tabs.count() == 7

        # Toggle View -> Extensions -> FLASH Biology (Example) off and back on
        bio_act = next(
            a for a in w._extensions_menu.actions() if "FLASH Biology" in a.text()
        )
        assert bio_act.isCheckable() and bio_act.isChecked()
        bio_act.trigger()
        _settle(app, 2)
        assert "bio" not in w._tab_index
        assert w.tabs.count() == 6
        bio_act.trigger()
        _settle(app, 2)
        assert "bio" in w._tab_index
        assert w.tabs.count() == 7

        # Load synthetic study with PTV + normal-tissue UHDR + low-rate OAR + 1σ uncertainty
        synth = _write_synthetic_study_files(tmp_path / "bio_case")
        ct = w.ct_panel
        ct._load_path(str(synth["ct_path"]))
        _settle(app, 3)
        ct._on_load_nifti_seg_path(str(synth["seg_path"]))
        _settle(app, 2)
        ct.ptv_combo.setCurrentText("PTV_Tumor")
        ct._on_load_rtdose_path(str(synth["dose_path"]))
        _settle(app, 3)
        ct.dose_scale_spin.setValue(2.0)  # PTV ~10 Gy, Brain ~8 Gy, Lung ~0.0001 Gy
        w.dvh_panel._n_pulses_spin.setValue(1)
        w.dvh_panel._pulse_us_spin.setValue(3.2)
        w.dvh_panel._uhdr_spin.setValue(40.0)
        w.update_workflow_status()
        w.navigate_to("bio")
        _settle(app, 3)

        # Tab shows readiness checkmark
        bio_idx = w._tab_index["bio"]
        assert w.tabs.tabText(bio_idx) == "✓ FLASH Biology"

        # Verify exact LQ BED & EQD2 + FMF math
        bio.tumor_ab_spin.setValue(10.0)
        bio.normal_ab_spin.setValue(3.0)
        bio.normal_fmf_spin.setValue(0.70)
        bio.fractions_spin.setValue(2)
        _settle(app, 2)

        r_ptv = bio._results["PTV_Tumor"]
        r_brain = bio._results["Brain_Normal"]
        r_lung = bio._results["Lung_OAR"]

        # PTV keeps FMF = 1.00 even at UHDR
        ptv_d = bio.workspace.structure_dose("PTV_Tumor")["doses_gy"]
        exp_ptv_bed = ptv_d * (1.0 + (ptv_d / 2.0) / 10.0)
        exp_ptv_eqd2 = exp_ptv_bed / (1.0 + 2.0 / 10.0)
        assert r_ptv["eff_mean"] == pytest.approx(r_ptv["phys_mean"])
        assert r_ptv["bed_mean"] == pytest.approx(float(np.mean(exp_ptv_bed)))
        assert r_ptv["eqd2_mean"] == pytest.approx(float(np.mean(exp_ptv_eqd2)))
        assert r_ptv["bed_sigma"] > 0.0

        # Brain_Normal is 100% UHDR -> FMF = 0.70 applied
        brain_d = bio.workspace.structure_dose("Brain_Normal")["doses_gy"]
        brain_eff = 0.70 * brain_d
        exp_brain_bed = brain_eff * (1.0 + (brain_eff / 2.0) / 3.0)
        assert r_brain["uhdr_pct"] == pytest.approx(100.0)
        assert r_brain["eff_mean"] == pytest.approx(0.70 * r_brain["phys_mean"])
        assert r_brain["bed_mean"] == pytest.approx(float(np.mean(exp_brain_bed)))

        # Lung_OAR is 0% UHDR (< 40 Gy/s) -> FMF = 1.00
        assert r_lung["uhdr_pct"] == pytest.approx(0.0)
        assert r_lung["eff_mean"] == pytest.approx(r_lung["phys_mean"])

        # Verify ±1σ PolyCollection ribbons and BED vs EQD2 curve toggle
        ax = bio.figure.axes[0]
        polys = [c for c in ax.collections if isinstance(c, mcoll.PolyCollection)]
        assert len(polys) == 3
        assert ax.get_title() == "Cumulative FLASH BEDVH"

        bio.metric_combo.setCurrentText("EQD2 (Gy)")
        _settle(app, 2)
        assert bio.figure.axes[0].get_title() == "Cumulative FLASH EQD2-VH"

        bio.show_unc_cb.setChecked(False)
        _settle(app, 2)
        polys_off = [
            c for c in bio.figure.axes[0].collections if isinstance(c, mcoll.PolyCollection)
        ]
        assert len(polys_off) == 0
        bio.show_unc_cb.setChecked(True)

        # CSV export check
        csv_path = tmp_path / "flash_bio.csv"
        bio.export_csv(str(csv_path))
        rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
        assert [r["structure"] for r in rows] == ["PTV_Tumor", "Brain_Normal", "Lung_OAR"]
        assert float(rows[1]["uhdr_pct"]) == pytest.approx(100.0)
        assert float(rows[0]["bed_sigma_gy"]) > 0.0

        # Terminology & 300 px sidebar fit check on FLASHBiologyPanel
        orig_sb = sidebar_width()
        set_sidebar_width(300)
        _settle(app, 3)
        try:
            for btn in bio.findChildren(QPushButton):
                if btn.isVisible():
                    assert btn.sizeHint().width() <= btn.width() + 2
            texts = []
            for wdg in bio.findChildren(QWidget):
                if isinstance(
                    wdg,
                    (QLabel, QAbstractButton, QGroupBox, QComboBox, QTabWidget, QTabBar, QTableWidget, QToolButton),
                ):
                    if hasattr(wdg, "text") and callable(wdg.text):
                        texts.append(wdg.text())
                if isinstance(wdg, QComboBox):
                    texts.extend(wdg.itemText(i) for i in range(wdg.count()))
                if isinstance(wdg, QTableWidget):
                    texts.extend(
                        wdg.horizontalHeaderItem(c).text()
                        for c in range(wdg.columnCount())
                        if wdg.horizontalHeaderItem(c)
                    )
            for txt in texts:
                for bad in ("...", "->", "→", "(cc)"):
                    assert bad not in txt
                assert not re.search(r"\bcc\b", txt, flags=re.IGNORECASE)
        finally:
            set_sidebar_width(orig_sb)

        # Theme switch (Dark <-> Light)
        w._on_toggle_theme()
        _settle(app, 2)
        w._on_toggle_theme()
        _settle(app, 2)

        # Session YAML save & restore into a fresh MainWindow() (where bio starts unmounted)
        bio.normal_fmf_spin.setValue(0.65)
        bio.tumor_ab_spin.setValue(12.0)
        study_yaml = session.save_study("ext_bio_study", w)
        saved_dict = session.yaml.safe_load(study_yaml.read_text(encoding="utf-8"))
        assert "extensions" in saved_dict and "bio" in saved_dict["extensions"]
        assert saved_dict["extensions"]["bio"]["normal_fmf"] == pytest.approx(0.65)

        w_restored = MainWindow()  # default 5 tabs, bio unmounted
        w_restored.resize(1400, 900)
        w_restored.show()
        _settle(app, 3)
        assert "bio" not in w_restored._tab_index

        session.load_study(study_yaml, w_restored)
        _settle(app, 4)
        assert "bio" in w_restored._tab_index
        bio_r = w_restored.extension_panels["bio"]
        assert bio_r.normal_fmf_spin.value() == pytest.approx(0.65)
        assert bio_r.tumor_ab_spin.value() == pytest.approx(12.0)
        assert bio_r.fractions_spin.value() == 2
        assert bio_r.metric_combo.currentText() == "EQD2 (Gy)"
        assert len(bio_r._results) == 3
    finally:
        theme.apply_theme(app, orig_mode)
        QSettings("FLASH_TPS", "CTViewer").setValue("theme_mode", orig_mode)
        if w_restored is not None:
            w_restored.ct_panel.cleanup()
            w_restored.close()
        w.ct_panel.cleanup()
        w.close()


def test_mc_records_and_uncertainty_end_to_end_companion_pipeline(tmp_path):
    """Verify build_companion_uncertainty_dcm + save_mc_records -> discover_companion_files."""
    nz, ny, nx = 6, 8, 10
    n_histories = 2500
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    sum_zyx = 0.05 + 0.02 * zz + 0.01 * yy + 0.005 * xx
    per_hist_std_zyx = 0.0012 * (1.0 + 0.1 * zz)
    expected_sigma_zyx = math.sqrt(n_histories) * per_hist_std_zyx

    dose_dcm = _write_rtdose_dcm(tmp_path / "topas_run.dcm", sum_zyx)

    # Simulate TOPAS (nx, ny, nz) transposed + Y-flipped binary scorer output
    sum_topas = sum_zyx[:, ::-1, :].transpose(2, 1, 0).ravel()
    std_topas = per_hist_std_zyx[:, ::-1, :].transpose(2, 1, 0).ravel()
    bin_path = tmp_path / "topas_run_unc.bin"
    np.column_stack([sum_topas, std_topas]).astype(np.float64).tofile(bin_path)
    (tmp_path / "topas_run_unc.binheader").write_text("TOPAS binary header", encoding="utf-8")

    unc_dcm = build_companion_uncertainty_dcm(
        dose_dcm, bin_path, n_histories=n_histories, cleanup_binary=True
    )
    assert unc_dcm is not None and Path(unc_dcm).is_file()
    assert not bin_path.exists()

    composed = (
        'sv:Ph/Default/Modules = 1 "g4em-standard_opt4"\n'
        "d:Ph/Default/CutForAllParticles = 0.05 mm\n"
        "i:Ts/Seed = 99\n"
        's:Sc/DoseOnRTGrid/Quantity = "DoseToMedium"\n'
    )
    console = (
        "Tool for Particle Simulation (Version 4.0)\n"
        "Geant4 version Name: geant4-11-02 [MT]\n"
        "setting number of threads to: 8\n"
        "Total: User=9.2s Real=1.5s\n"
    )
    rec = build_mc_records(
        dose_dcm_path=dose_dcm,
        unc_dcm_path=unc_dcm,
        composed_text=composed,
        console_text=console,
        beam_source_mode="param",
        histories_simulated=n_histories,
        wall_s=1.5,
    )
    rec_path = save_mc_records(rec, dose_dcm)
    assert Path(rec_path).is_file()

    disc_unc, disc_rec_path, disc_rec = discover_companion_files(str(dose_dcm))
    assert Path(disc_unc) == Path(unc_dcm).resolve()
    assert Path(disc_rec_path) == Path(rec_path).resolve()
    assert disc_rec["code"]["topas_version"] == "4.0"
    assert disc_rec["source"]["seed"] == 99

    loaded = load_companion_uncertainty(str(dose_dcm), sum_zyx.shape)
    assert loaded["dose_unc_raw"] == pytest.approx(expected_sigma_zyx, rel=1e-5, abs=1e-7)
    assert loaded["mc_records"]["scoring"]["mean_infield_unc_pct"] is not None

    # Single-slice 2D RT Dose companion shape compatibility
    sum_1slice = sum_zyx[:1]
    std_1slice = per_hist_std_zyx[:1]
    dose_2d = _write_rtdose_dcm(
        tmp_path / "slice2d.dcm", sum_1slice, two_d_if_single_slice=True
    )
    bin_2d = tmp_path / "slice2d_unc.bin"
    np.column_stack([sum_1slice.ravel(), std_1slice.ravel()]).astype(np.float64).tofile(bin_2d)
    unc_2d = build_companion_uncertainty_dcm(dose_2d, bin_2d, n_histories=n_histories)
    assert unc_2d is not None
    loaded_3d = load_companion_uncertainty(str(dose_2d), (1, ny, nx))
    assert loaded_3d["dose_unc_raw"] is not None
    assert loaded_3d["dose_unc_raw"].shape == (1, ny, nx)
    assert loaded_3d["dose_unc_raw"] == pytest.approx(
        math.sqrt(n_histories) * std_1slice, rel=1e-5, abs=1e-7
    )
