"""Comprehensive unit, UI, and real OpenTOPAS integration tests for Monte Carlo & Collimator.

Covers:
  - ``panels/mc_helpers.py`` pure helpers: ``_set_topas`` changeable prefixes,
    ``inspect_ap_file`` & ``inspect_aperture_rmax_mm``, ``clamp_show_specific_slices``,
    ``resolve_template_relative_paths``, ``format_throughput_eta``, and
    ``inspect_dicom_dose``.
  - ``_compose_topas_text`` in ``phsp`` and ``param`` modes: multi-layer
    ``TsAperture`` injection, ``.header`` inspection & ``PhaseSpaceMultipleUse``
    recycling, ``RMax`` amber warnings, ``ShowSpecificSlices*`` CT clamping,
    ``Ge/Patient/RotX,Y,Z`` preservation, and Qt Geometry Preview settings.
  - Visual UX & layout invariants: always-visible pinned ``_exec_footer`` when
    all 6 sidebar sections are expanded, and middle-elided ``_ElidedValueLabel``
    readouts in ``Pre-Flight Summary`` with full tooltips and zero clipping.
  - Clean ``mc_runs/`` output composition (keeping ``data/topas_templates/``
    100% untouched) and ``Use Default Template`` reset button.
  - ``compute_ptv_cax_shift_mm`` and ``Sync from Target (PTV)`` exact mathematical
    agreement with ``CollimatorPanel.last_dicom_shift_mm`` (including reoriented CTs).
  - Lifecycle & session helpers (``is_ready_to_run``, ``is_running``,
    ``stop_all_processes``, ``set_output_dir``), smoothed live throughput/ETA,
    ``Last Simulation Output`` banner, ``Load into CT & DVH``, and ``Auto-load RT Dose``.
  - Real OpenTOPAS end-to-end simulation with ``ASCIIOutput_100hist.phsp`` +
    ``MousePhantomCT`` + extracted BEV ``.ap`` into ``tmp_path`` producing
    ``> 10,000`` non-zero scored dose voxels and loading into CT & DVH.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import pytest
import vtk
from vtk.util import numpy_support

from test_ui_smooth import REPO, _app, _settle  # sets QT_API / QVTKRWIBase first

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QFileDialog, QMessageBox, QScrollArea, QToolButton

from main_window import MainWindow
from panels.collimator import compute_ptv_cax_shift_mm
from panels.mc_helpers import (
    adaptive_history_count_interval,
    apply_adaptive_history_interval,
    clamp_show_specific_slices,
    compute_ct_half_lengths_cm,
    compute_ptv_preview_frame_cm,
    fast_dicom_box_half_lengths_cm,
    format_display_rate,
    format_throughput_eta,
    inject_companion_uncertainty_scorer,
    inspect_ap_file,
    inspect_aperture_rmax_mm,
    inspect_dicom_dose,
    resolve_template_relative_paths,
)
from panels.mc_records import (
    build_companion_uncertainty_dcm,
    build_mc_records,
    export_records_report,
    format_records_csv,
    format_records_markdown,
    load_mc_records_for_dose,
)
from panels.monte_carlo import (
    MonteCarloPanel,
    _find_aperture_components,
    _inspect_phsp_header,
    _parse_phsp_header,
    _set_topas,
)


DATA_DIR = Path(REPO) / "data"
PHSP_TEMPLATE = DATA_DIR / "topas_templates" / "phsp_template_default.txt"
BEAM_MODEL_PARAM = DATA_DIR / "beam_model_aperture.txt"
DOSE_SAMPLE = DATA_DIR / "dose_20260504_155516.dcm"
MOUSE_CT_DIR = DATA_DIR / "MousePhantomCT"
MOUSE_SEG_PATH = DATA_DIR / "testContours.nii.gz"
REAL_TOPAS_BIN = Path("/Users/joeys/shellScripts/topas")
REAL_PHSP_100 = Path(
    "/Users/joeys/.gemini/antigravity-cli/brain/"
    "0934ba1d-1832-4b5b-b0fd-28875ab06f0d/scratch/opt3_test/opt3/ASCIIOutput_100hist.phsp"
)


def _make_dummy_ct(dims=(16, 16, 10), spacing=(0.5, 0.5, 1.0), origin=(0.0, 0.0, 0.0)):
    vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.int16)
    img = vtk.vtkImageData()
    img.SetDimensions(*dims)
    img.SetSpacing(*spacing)
    img.SetOrigin(*origin)
    img.GetPointData().SetScalars(
        numpy_support.numpy_to_vtk(vol.ravel(), deep=True, array_type=vtk.VTK_SHORT)
    )
    return img


def _make_box_mask(
    dims=(32, 32, 20),
    spacing=(0.5, 0.5, 1.0),
    origin=(0.0, 0.0, 0.0),
    x_slice=slice(18, 26),
    y_slice=slice(10, 22),
    z_slice=slice(4, 11),
):
    arr = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    arr[z_slice, y_slice, x_slice] = 1
    mask = vtk.vtkImageData()
    mask.SetDimensions(*dims)
    mask.SetSpacing(*spacing)
    mask.SetOrigin(*origin)
    mask.GetPointData().SetScalars(
        numpy_support.numpy_to_vtk(arr.ravel(), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    )
    return mask


def _write_sample_ap(path: Path, half_w: float = 5.0, half_h: float = 5.0, closed: bool = False) -> Path:
    pts = [
        (-half_w, -half_h),
        (half_w, -half_h),
        (half_w, half_h),
        (-half_w, half_h),
    ]
    if closed:
        pts.append(pts[0])
    body = "\n".join(f"{x:.3f},{y:.3f}" for x, y in pts)
    path.write_text(f"{len(pts)}\n{body}\n", encoding="utf-8")
    return path


def _write_sample_phsp(tmp_path: Path, stem: str = "sample_beam", orig_hist: int = 100) -> Path:
    phsp = tmp_path / f"{stem}.phsp"
    hdr = tmp_path / f"{stem}.header"
    phsp.write_text("0.0 0.0 57.4 0.0 0.0 13.8 1.0 11 0 1\n", encoding="utf-8")
    hdr.write_text(
        "TOPAS ASCII Phase Space\n\n"
        f"Number of Original Histories: {orig_hist}\n"
        f"Number of Original Histories that Reached Phase Space: {orig_hist}\n"
        f"Number of Scored Particles: {orig_hist + 11}\n"
        "Maximum Kinetic Energy of e-: 9.152 MeV\n",
        encoding="utf-8",
    )
    return phsp


@pytest.fixture
def win(monkeypatch, tmp_path):
    cfg_file = tmp_path / "mc_config.json"
    monkeypatch.setattr(MonteCarloPanel, "_CFG_PATH", cfg_file)
    app = _app()
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    yield w, app
    w.mc_panel.stop_all_processes()
    w.ct_panel.cleanup()
    w.close()


def test_set_topas_changeable_prefixes_no_duplicates():
    raw = (
        "# s:Ge/Patient/DicomDirectory = \"CommentedOut\"\n"
        "sc:Ge/Patient/DicomDirectory = \"MousePhantomCT\"\n"
        "dc:Ge/Patient/TransX = 0 cm\n"
        "dc:Ge/Patient/TransZ = Ge/PhantomSSD + Ge/PatientHL cm\n"
        "sc:Ge/Aperture1/DrawingStyle = \"WireFrame\"\n"
        "ic:So/FLASHBeam/NumberOfHistoriesInRun = 1000\n"
        "bc:Ts/PauseBeforeQuit = \"False\"\n"
        "uc:Gr/ViewA/Zoom = 1.5\n"
        "svc:Ph/Default/Modules = 1 \"g4em-standard_opt0\"\n"
    )
    out = _set_topas(raw, "s:Ge/Patient/DicomDirectory", '"/tmp/exported"')
    out = _set_topas(out, "d:Ge/Patient/TransX", "0.2500 cm")
    out = _set_topas(out, "d:Ge/Patient/TransZ", "68.0 cm")
    out = _set_topas(out, "s:Ge/Aperture1/DrawingStyle", '"Solid"')
    out = _set_topas(out, "i:So/FLASHBeam/NumberOfHistoriesInRun", "20")
    out = _set_topas(out, "b:Ts/PauseBeforeQuit", '"True"')
    out = _set_topas(out, "u:Gr/ViewA/Zoom", "2.0")
    out = _set_topas(out, "sv:Ph/Default/Modules", '1 "g4em-standard_opt3"')
    out = _set_topas(out, "d:Ge/Patient/TransY", "-0.1250 cm")

    assert '# s:Ge/Patient/DicomDirectory = "CommentedOut"' in out
    assert 'sc:Ge/Patient/DicomDirectory = "/tmp/exported"' in out
    assert "dc:Ge/Patient/TransX = 0.2500 cm" in out
    assert "dc:Ge/Patient/TransZ = 68.0 cm" in out
    assert 'sc:Ge/Aperture1/DrawingStyle = "Solid"' in out
    assert "ic:So/FLASHBeam/NumberOfHistoriesInRun = 20" in out
    assert 'bc:Ts/PauseBeforeQuit = "True"' in out
    assert "uc:Gr/ViewA/Zoom = 2.0" in out
    assert 'svc:Ph/Default/Modules = 1 "g4em-standard_opt3"' in out
    assert "d:Ge/Patient/TransY = -0.1250 cm" in out

    for param in (
        "Ge/Patient/DicomDirectory",
        "Ge/Patient/TransX",
        "Ge/Patient/TransZ",
        "Ge/Aperture1/DrawingStyle",
        "So/FLASHBeam/NumberOfHistoriesInRun",
        "Ts/PauseBeforeQuit",
        "Gr/ViewA/Zoom",
        "Ph/Default/Modules",
    ):
        matches = re.findall(rf"^[ \t]*[sbidu]v?c?:[ \t]*{re.escape(param)}\b", out, re.M)
        assert len(matches) == 1, f"Duplicate parameter {param} in:\n{out}"


def test_mc_helpers_ap_rmax_slice_clamp_paths_throughput_and_dose(tmp_path):
    # 1. re-exported private names remain importable from panels.monte_carlo
    assert _find_aperture_components('s:Ge/ApA/Type = "TsAperture"\n') == ["ApA"]
    hdr_sample = _parse_phsp_header("Number of Original Histories: 250\n")
    assert hdr_sample == {"original_histories": 250}
    phsp_file = _write_sample_phsp(tmp_path, stem="hdr_check", orig_hist=120)
    hdr_disk = _inspect_phsp_header(str(phsp_file))
    assert hdr_disk is not None
    assert hdr_disk["original_histories"] == 120
    assert hdr_disk["max_kinetic_energy_mev"] == pytest.approx(9.152)

    # 2. inspect_ap_file (closed vs open polygons & malformed errors)
    ap_closed = _write_sample_ap(tmp_path / "closed.ap", half_w=7.0, half_h=9.0, closed=True)
    info = inspect_ap_file(ap_closed)
    assert info["point_count"] == 5
    assert info["unique_points"] == 4
    assert info["width_mm"] == pytest.approx(14.0)
    assert info["height_mm"] == pytest.approx(18.0)
    assert info["max_radius_mm"] == pytest.approx(np.hypot(7.0, 9.0))
    assert info["radius_cm"] == pytest.approx(np.hypot(7.0, 9.0) / 10.0)

    bad_ap = tmp_path / "bad.ap"
    bad_ap.write_text("3\n1.0,2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ended before all points"):
        inspect_ap_file(bad_ap)

    # 3. inspect_aperture_rmax_mm across units
    tpl_txt = (
        's:Ge/Aperture1/Type = "TsAperture"\n'
        "d:Ge/Aperture1/RMax = 6. cm\n"
        's:Ge/Aperture2/Type = "TsAperture"\n'
        "dc:Ge/Aperture2/RMax = 45.0 mm\n"
        "d:Ge/OtherCyl/RMax = 10.0 mm\n"
    )
    rmax = inspect_aperture_rmax_mm(tpl_txt)
    assert rmax == {"Aperture1": 60.0, "Aperture2": 45.0}

    # 4. clamp_show_specific_slices preserves -1/-2 and valid slices, clamps >= n_axis
    slice_txt = (
        "iv:Ge/Patient/ShowSpecificSlicesX = 1 -1 # center slice\n"
        "iv:Ge/Patient/ShowSpecificSlicesY = 2 0 15\n"
        "iv:Ge/Patient/ShowSpecificSlicesZ = 2 138 190 # hardcoded large CT\n"
    )
    clamped, notes = clamp_show_specific_slices(slice_txt, (32, 32, 20))
    assert "iv:Ge/Patient/ShowSpecificSlicesX = 1 -1 # center slice" in clamped
    assert "iv:Ge/Patient/ShowSpecificSlicesY = 2 0 15" in clamped
    assert "iv:Ge/Patient/ShowSpecificSlicesZ = 1 10 # hardcoded large CT" in clamped
    assert len(notes) == 1 and "ShowSpecificSlicesZ" in notes[0] and "clamped to" in notes[0]

    # 5. resolve_template_relative_paths resolves ../ includes & relative InputFile
    sub_tpl_dir = tmp_path / "data" / "topas_templates"
    sub_tpl_dir.mkdir(parents=True)
    schneider = tmp_path / "data" / "HUtoMaterialSchneider.txt"
    schneider.write_text("# materials\n", encoding="utf-8")
    rel_ap = tmp_path / "data" / "default_hole.ap"
    _write_sample_ap(rel_ap)

    rel_content = (
        "includeFile = ../HUtoMaterialSchneider.txt\n"
        's:Ge/Aperture1/InputFile = "../default_hole.ap"\n'
    )
    resolved = resolve_template_relative_paths(rel_content, sub_tpl_dir)
    assert schneider.resolve().as_posix() in resolved
    assert rel_ap.resolve().as_posix() in resolved

    # 6. format_throughput_eta
    assert format_throughput_eta(0, 1000, 2.0) == ""
    assert format_throughput_eta(50, 1000, 0.2) == ""
    eta_str = format_throughput_eta(450, 1000, 9.0, rate_hps=55.0)
    assert "55/s" in eta_str and "ETA 00:10" in eta_str

    # 7. inspect_dicom_dose
    if DOSE_SAMPLE.exists():
        d_info = inspect_dicom_dose(DOSE_SAMPLE)
        assert d_info is not None
        assert d_info["nonzero_voxels"] > 0
        assert d_info["max_gy"] > 0.0
        assert len(d_info["grid_dims"]) == 3


def test_compose_phsp_mode_header_recycle_and_apertures(win, tmp_path):
    w, _app_inst = win
    mc = w.mc_panel

    assert PHSP_TEMPLATE.exists(), "Expected phsp_template_default.txt to exist"
    tpl_bytes_before = PHSP_TEMPLATE.read_bytes()

    ap_file = _write_sample_ap(tmp_path / "custom_target.ap", half_w=7.1, half_h=9.3)
    phsp_file = _write_sample_phsp(tmp_path, stem="ASCIIOutput_100hist", orig_hist=100)

    mc._rb_phsp_mode.setChecked(True)
    mc.set_template_file(str(PHSP_TEMPLATE), save=False)
    mc.set_phsp_file(str(phsp_file), save=False)
    mc.set_aperture_file(str(ap_file), silent=True, save=False)
    mc.set_num_histories(100, save=False)

    assert "100 histories" in mc._lbl_phsp.text()
    assert "111 particles" in mc._lbl_phsp.text()
    assert "(4 pts · 14.2 × 18.6 mm)" in mc._lbl_aperture.text()
    assert "(4 pts · 14.2 × 18.6 mm)" in mc._pf_aperture.full_text()
    assert "⚠" not in mc._pf_aperture.full_text()

    composed_100 = mc._compose_topas_text(preview=False, dry_run=True)
    assert composed_100 is not None
    assert "i:So/PhaseSpaceSource/NumberOfHistoriesInRun = 100" in composed_100
    assert "i:So/PhaseSpaceSource/PhaseSpaceMultipleUse = 0" in composed_100
    assert 'sv:Ph/Default/Modules = 1 "g4em-standard_opt3"' in composed_100
    assert 'b:Sc/DoseOnCTGrid/DICOMOutput32BitsPerPixel = "True"' in composed_100
    assert "d:Ge/Patient/RotX                = 90. deg" in composed_100
    assert "d:Ge/Patient/RotZ                = 180. deg" in composed_100

    ap_posix = os.path.abspath(str(ap_file)).replace("\\", "/")
    for comp in ("Aperture1", "Aperture2", "Aperture3"):
        assert f's:Ge/{comp}/InputFile = "{ap_posix}"' in composed_100

    # Oversized aperture (>= RMax 60 mm in phsp_template_default.txt) triggers amber warning
    oversized_ap = _write_sample_ap(tmp_path / "oversized_human.ap", half_w=50.0, half_h=45.0)
    mc.set_aperture_file(str(oversized_ap), silent=True, save=False)
    assert "⚠" in mc._lbl_aperture.text()
    assert "RMax 60 mm" in mc._lbl_aperture.text()
    assert "⚠" in mc._pf_aperture.full_text()
    assert "RMax 60 mm" in mc._pf_aperture.full_text()

    # Requesting 1e5 histories on a 100-history .phsp injects PhaseSpaceMultipleUse = 1000
    mc.set_num_histories(100_000, save=False)
    assert "1,000× recycle" in mc._pf_runtime.full_text()
    composed_1e5 = mc._compose_topas_text(preview=False, dry_run=True)
    assert composed_1e5 is not None
    assert "i:So/PhaseSpaceSource/PhaseSpaceMultipleUse = 1000" in composed_1e5

    # Preview mode uses 20 histories, resets PhaseSpaceMultipleUse = 0, and emits valid Gr/QtPreview/Theta
    preview_txt = mc._compose_topas_text(preview=True, dry_run=True)
    assert preview_txt is not None
    assert "i:So/PhaseSpaceSource/NumberOfHistoriesInRun = 20" in preview_txt
    assert "Ts/NumberOfHistoriesInRun" not in preview_txt
    assert "i:So/PhaseSpaceSource/PhaseSpaceMultipleUse = 0" in preview_txt
    assert "dc:Gr/QtPreview/Theta = 90 deg" in preview_txt
    assert "dc:Gr/QtPreview/Phi = 0 deg" in preview_txt
    assert "GrQtPreviewA" not in preview_txt

    assert PHSP_TEMPLATE.read_bytes() == tpl_bytes_before


def test_compose_param_mode_slice_clamping_histories_threads_and_preview(win, tmp_path):
    w, _app_inst = win
    mc = w.mc_panel

    # Synthetic self-contained parameter file with hardcoded ShowSpecificSlicesZ = 1 138
    synth_param = tmp_path / "synth_beam_aperture.txt"
    synth_param.write_text(
        'i:So/FLASHBeam/NumberOfHistoriesInRun = 10000000\n'
        'i:Ts/NumberOfThreads = 4\n'
        's:Ge/Aperture1/Type = "TsAperture"\n'
        'sc:Ge/Aperture1/DrawingStyle = "WireFrame"\n'
        'd:Ge/Aperture1/RMax = 6.0 cm\n'
        's:Ge/Patient/Type = "TsDicomPatient"\n'
        's:Ge/Patient/DicomDirectory = "MousePhantomCT"\n'
        'dc:Ge/Patient/TransZ = Ge/PhantomSSD + Ge/PatientHL cm\n'
        'd:Ge/Patient/RotX = 90. deg\n'
        'd:Ge/Patient/RotY = 0. deg\n'
        'd:Ge/Patient/RotZ = 180. deg\n'
        'iv:Ge/Patient/ShowSpecificSlicesX = 1 -1\n'
        'iv:Ge/Patient/ShowSpecificSlicesZ = 1 138\n'
        's:Sc/DoseOnCTGrid/OutputFile = "dose_param"\n',
        encoding="utf-8",
    )
    orig_bytes = synth_param.read_bytes()

    # Load a smaller CT (dims = 24 x 24 x 20) where slice 138 would crash TsDicomPatient
    src_ct_dir = tmp_path / "small_dicom"
    src_ct_dir.mkdir()
    w.ct_panel.image = _make_dummy_ct(dims=(24, 24, 20))
    w.ct_panel.dicom_series_path = str(src_ct_dir)
    w.ct_panel.F, w.ct_panel.G, w.ct_panel.N = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]

    ap_file = _write_sample_ap(tmp_path / "ptv_portal.ap")
    mc._rb_param_mode.setChecked(True)
    mc.set_parameter_file(str(synth_param), save=False)
    mc.set_aperture_file(str(ap_file), silent=True, save=False)

    mc._apply_pos_cb.setChecked(True)
    mc._trans_x_spin.setValue(0.325)
    mc._trans_y_spin.setValue(-0.150)
    mc.set_num_threads(8, save=False)

    assert not mc._override_hist_cb.isChecked()
    mc._cb_sim_histories.setCurrentIndex(1)  # Quick (100)
    assert mc._override_hist_cb.isChecked()
    assert mc.num_histories == 100

    run_txt = mc._compose_topas_text(preview=False, dry_run=True)
    assert run_txt is not None
    assert "i:So/FLASHBeam/NumberOfHistoriesInRun = 100" in run_txt
    assert "i:Ts/NumberOfThreads = 8" in run_txt
    assert "d:Ge/Patient/TransX = 0.3250 cm" in run_txt
    assert "d:Ge/Patient/TransY = -0.1500 cm" in run_txt
    assert "iv:Ge/Patient/ShowSpecificSlicesX = 1 -1" in run_txt
    assert "iv:Ge/Patient/ShowSpecificSlicesZ = 1 10" in run_txt

    mc._override_hist_cb.setChecked(False)
    run_default_hist = mc._compose_topas_text(preview=False, dry_run=True)
    assert "i:So/FLASHBeam/NumberOfHistoriesInRun = 10000000" in run_default_hist

    prev_txt = mc._compose_topas_text(preview=True, dry_run=True)
    assert prev_txt is not None
    assert "i:So/FLASHBeam/NumberOfHistoriesInRun = 20" in prev_txt
    assert "Ts/NumberOfHistoriesInRun" not in prev_txt
    assert "i:Ts/NumberOfThreads = 1" in prev_txt
    assert 's:Ge/Patient/Type = "TsBox"' in prev_txt
    assert "ShowSpecificSlicesZ" not in prev_txt
    assert "TsDicomPatient" not in prev_txt

    minimal = 's:Ge/World/Material = "Air"\n'
    prev_fallback = MonteCarloPanel._apply_preview_settings(minimal)
    assert "So/PhaseSpaceSource/NumberOfHistoriesInRun = 20" in prev_fallback
    assert "dc:Gr/QtPreview/Theta = 90 deg" in prev_fallback

    assert synth_param.read_bytes() == orig_bytes


def test_clean_output_dir_and_use_default_template_reset(win, tmp_path):
    w, _app_inst = win
    mc = w.mc_panel

    # Default output_dir points to <repo>/mc_runs, never data/topas_templates
    assert Path(mc.output_dir) == (Path(REPO) / "mc_runs").resolve()

    templates_dir = PHSP_TEMPLATE.parent
    before_templates = set(os.listdir(templates_dir))

    custom_out = tmp_path / "isolated_mc_runs"
    mc.set_output_dir(str(custom_out), save=True)
    assert Path(mc.output_dir) == custom_out.resolve()
    assert f"Output: {custom_out.name}/" in mc._lbl_output_dir.text()

    phsp_file = _write_sample_phsp(tmp_path, stem="clean_run", orig_hist=100)
    mc._rb_phsp_mode.setChecked(True)
    mc.set_template_file(str(PHSP_TEMPLATE), save=False)
    mc.set_phsp_file(str(phsp_file), save=False)

    # When default template is active, "Use Default Template" is hidden
    assert not mc._btn_default_template.isVisibleTo(mc._phsp_template_widget)

    # Selecting a custom template reveals "Use Default Template"
    custom_tpl = tmp_path / "custom_phsp_tpl.txt"
    custom_tpl.write_text(PHSP_TEMPLATE.read_text(encoding="utf-8") + "\n# custom\n", encoding="utf-8")
    mc.set_template_file(str(custom_tpl), save=False)
    assert mc._btn_default_template.isVisibleTo(mc._phsp_template_widget)

    # Clicking "Use Default Template" restores phsp_template_default.txt and hides reset button
    mc._btn_default_template.click()
    assert Path(mc.template_file).resolve() == PHSP_TEMPLATE.resolve()
    assert not mc._btn_default_template.isVisibleTo(mc._phsp_template_widget)

    # Writing generated run and preview files puts them strictly in custom_out, leaving templates untouched
    run_txt = mc._compose_topas_text(preview=False, dry_run=True)
    prev_txt = mc._compose_topas_text(preview=True, dry_run=True)
    assert run_txt is not None and prev_txt is not None
    out_run = mc._write_generated(run_txt, "_run_20261114_120000.txt")
    out_prev = mc._write_generated(prev_txt, "_preview.txt")
    assert out_run is not None and out_run.parent == custom_out.resolve()
    assert out_prev is not None and out_prev.parent == custom_out.resolve()
    assert set(os.listdir(templates_dir)) == before_templates


def test_sync_from_target_ptv_matches_collimator_cax_shift(win):
    w, app = win
    ct = w.ct_panel
    cc = w.cc_panel
    mc = w.mc_panel

    dims = (40, 36, 24)
    spacing = (0.4, 0.4, 0.8)
    origin = (-8.0, -7.2, -9.6)
    ct.image = _make_dummy_ct(dims=dims, spacing=spacing, origin=origin)
    ct.F, ct.G, ct.N = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    mask = _make_box_mask(
        dims=dims,
        spacing=spacing,
        origin=origin,
        x_slice=slice(24, 33),
        y_slice=slice(12, 24),
        z_slice=slice(4, 11),
    )
    ct.structures = {"Lung_PTV": {"vtk_mask": mask, "color": (1.0, 0.2, 0.2)}}
    ct.ptv_name = "Lung_PTV"

    for flip_x in (1.0, -1.0):
        ct.F = [flip_x, 0.0, 0.0]
        w.navigate_to("cc")
        _settle(app)
        cc.sync_from_ct()
        cc._on_extract_bev(silent=True)
        expected_dx_mm, expected_dy_mm = cc.last_dicom_shift_mm

        helper_shift = compute_ptv_cax_shift_mm(ct)
        assert helper_shift is not None
        assert helper_shift[0] == pytest.approx(expected_dx_mm, abs=1e-9)
        assert helper_shift[1] == pytest.approx(expected_dy_mm, abs=1e-9)

        # Reset MC alignment, then click "Sync from Target (PTV)" directly in Monte Carlo
        w.navigate_to("mc")
        _settle(app)
        mc._apply_pos_cb.setChecked(False)
        mc._trans_x_spin.setValue(0.0)
        mc._trans_y_spin.setValue(0.0)

        assert mc.sync_cax_from_ptv(silent=True)
        assert mc._apply_pos_cb.isChecked()
        assert mc._pos_section_body.isVisible()
        assert mc._trans_x_spin.value() == pytest.approx(round(expected_dx_mm / 10.0, 3), abs=1e-6)
        assert mc._trans_y_spin.value() == pytest.approx(round(expected_dy_mm / 10.0, 3), abs=1e-6)
        assert "✓ Override" in mc._pf_cax.full_text()


def test_pinned_execution_footer_and_preflight_elision_no_clipping(win, tmp_path):
    w, app = win
    mc = w.mc_panel

    long_phsp = _write_sample_phsp(
        tmp_path,
        stem="VeryLongPreclinicalElectronBeamPhaseSpace_Run2026_100M_Histories",
        orig_hist=100,
    )
    ap_file = _write_sample_ap(
        tmp_path / "very_long_custom_collimator_aperture_mouse_lung_target.ap",
        half_w=6.5,
        half_h=8.2,
    )
    w.ct_panel.image = _make_dummy_ct(dims=(512, 512, 222))
    mc._rb_phsp_mode.setChecked(True)
    mc.set_template_file(str(PHSP_TEMPLATE), save=False)
    mc.set_phsp_file(str(long_phsp), save=False)
    mc.set_aperture_file(str(ap_file), silent=True, save=False)
    mc.set_num_histories(100_000, save=False)

    w.navigate_to("mc")
    _settle(app)

    # Expand ALL 6 collapsible sidebar sections simultaneously
    headers = mc.findChildren(QToolButton, "sectionHeader")
    assert len(headers) == 6
    for btn in headers:
        btn.setChecked(True)

    # Test both 1400x900 and compact 1060x800 geometries
    for width, height in ((1400, 900), (1060, 800)):
        w.resize(width, height)
        _settle(app, 6)

        # Execution footer widgets must NOT live inside the sidebar QScrollArea
        scroll = mc.findChild(QScrollArea)
        assert scroll is not None
        assert not scroll.isAncestorOf(mc._btn_run)
        assert not scroll.isAncestorOf(mc._btn_stop)

        # Run Simulation, Stop, and run-state label remain 100% visible inside mc.rect()
        for widget in (mc._btn_run, mc._btn_stop, mc._lbl_run_state):
            assert widget.isVisible()
            top_left = widget.mapTo(mc, QPoint(0, 0))
            bottom_right = widget.mapTo(mc, QPoint(widget.width(), widget.height()))
            assert top_left.y() >= 0
            assert bottom_right.y() <= mc.height(), (
                f"{widget} clipped off bottom at {width}x{height}: "
                f"bottom={bottom_right.y()} > panel_h={mc.height()}"
            )

        # All 6 Pre-Flight labels must fit within their allocated width with full tooltips
        for lbl in mc._pf_labels:
            assert lbl.isVisible()
            rendered_w = lbl.fontMetrics().horizontalAdvance(lbl.text())
            assert rendered_w <= lbl.width() + 2, (
                f"Pre-Flight label {lbl.text()!r} overflows width {lbl.width()} px ({rendered_w} px)"
            )
            assert "..." not in lbl.text()
            assert lbl.full_text()
            assert lbl.toolTip()

    assert long_phsp.name in mc._pf_source.full_text()
    assert long_phsp.name in mc._pf_source.toolTip()


def test_topas_env_search_paths_dyld_and_autodetect(win, tmp_path, monkeypatch):
    w, _app_inst = win
    mc = w.mc_panel

    monkeypatch.setenv("TOPAS_PARAMETER_PATH", "/custom/topas/params")
    extra_dir = tmp_path / "extra_inc"
    extra_dir.mkdir()

    mc._rb_phsp_mode.setChecked(True)
    mc.template_file = str(PHSP_TEMPLATE)

    fake_lib = tmp_path / "opentopas_lib"
    fake_lib.mkdir()
    monkeypatch.setattr(MonteCarloPanel, "_MACOS_DYLD_CANDIDATES", (str(fake_lib),))

    env = mc._topas_env(preview=True, extra_dirs=[extra_dir])
    param_paths = env["TOPAS_PARAMETER_PATH"].split(os.pathsep)
    assert str(extra_dir.resolve()) in param_paths
    assert os.path.abspath(str(mc._PROJECT_ROOT / "data")) in param_paths
    assert os.path.abspath(str(mc._PROJECT_ROOT)) in param_paths
    assert "/custom/topas/params" in param_paths
    assert env["QT_LOGGING_RULES"] == "qt.qpa.window=false"
    assert str(fake_lib) in env["DYLD_LIBRARY_PATH"].split(os.pathsep)

    fake_exe = tmp_path / "topas"
    fake_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_exe.chmod(0o755)
    monkeypatch.setattr("shutil.which", lambda name: str(fake_exe) if name == "topas" else None)
    assert MonteCarloPanel._detect_topas_executable() == str(fake_exe)


def test_inspect_run_file_dialog_and_preflight_reactivity(win, tmp_path, monkeypatch):
    w, app = win
    mc = w.mc_panel

    tpl_copy = tmp_path / "read_only_param.txt"
    tpl_copy.write_text(
        'i:So/TestBeam/NumberOfHistoriesInRun = 500\n'
        'i:Ts/NumberOfThreads = 4\n'
        's:Ge/Patient/Type = "TsDicomPatient"\n'
        's:Ge/Patient/DicomDirectory = "OrigDir"\n'
        's:Sc/DoseOnCTGrid/OutputFile = "dose_out"\n',
        encoding="utf-8",
    )
    mtime_before = tpl_copy.stat().st_mtime_ns

    info_calls = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: info_calls.append(a))
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *a, **k: (str(tpl_copy), "TOPAS files (*.txt)")
    )
    mc._rb_param_mode.setChecked(True)
    mc._on_select_param()
    assert not info_calls
    assert "read_only_param.txt" in mc._pf_source.full_text()

    mc.topas_path = ""
    mc._update_labels()
    mc._refresh_run_state()
    assert mc._btn_inspect_run.isEnabled()
    assert not mc.is_ready_to_run()

    dlg = mc._build_inspect_dialog(preview=False)
    assert dlg is not None
    try:
        txt_run = dlg._viewer.toPlainText()
        assert "i:So/TestBeam/NumberOfHistoriesInRun = 500" in txt_run
        assert "dose_" in txt_run

        dlg._preview_cb.setChecked(True)
        txt_prev = dlg._viewer.toPlainText()
        assert "i:So/TestBeam/NumberOfHistoriesInRun = 20" in txt_prev
        assert "dc:Gr/QtPreview/Theta = 90 deg" in txt_prev
    finally:
        dlg.close()

    assert tpl_copy.stat().st_mtime_ns == mtime_before

    w.navigate_to("home")
    _settle(app)
    w.ct_panel.image = _make_dummy_ct(dims=(32, 32, 16))
    w.ct_panel.F, w.ct_panel.G, w.ct_panel.N = [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    w.navigate_to("mc")
    _settle(app)
    assert "32×32×16" in mc._pf_ct.full_text()
    assert "reoriented" in mc._pf_ct.full_text()


def test_batched_streaming_throughput_eta_lifecycle_and_exit_states(win, tmp_path, monkeypatch):
    w, app = win
    mc = w.mc_panel
    w.ct_panel.image = _make_dummy_ct()

    fake_exe = tmp_path / "fake_topas"
    fake_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_exe.chmod(0o755)

    param_path = tmp_path / "stream_param.txt"
    param_path.write_text(
        'i:So/FLASHBeam/NumberOfHistoriesInRun = 100\n'
        's:Sc/DoseOnCTGrid/OutputFile = "dose_test"\n',
        encoding="utf-8",
    )

    mc.set_output_dir(str(tmp_path / "stream_out"), save=False)
    mc.topas_path = str(fake_exe)
    mc._rb_param_mode.setChecked(True)
    mc.set_parameter_file(str(param_path), save=False)
    mc._override_hist_cb.setChecked(False)
    assert mc.is_ready_to_run()

    r_fd, w_fd = os.pipe()
    r_stream = os.fdopen(r_fd, "r", encoding="utf-8", buffering=1)
    w_stream = os.fdopen(w_fd, "w", encoding="utf-8", buffering=1)

    class _PipeProc:
        pid = 42424

        def __init__(self):
            self.stdout = r_stream
            self.returncode = None
            self._done = False
            self.terminated = False

        def poll(self):
            return 0 if self._done else None

        def wait(self, timeout=None):
            self.returncode = 0
            self._done = True
            return 0

        def terminate(self):
            self.terminated = True
            self._done = True

        def kill(self):
            self.returncode = -9
            self._done = True

    pipe_proc = _PipeProc()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pipe_proc)

    mc._on_run_mc()
    _settle(app)
    assert mc.is_running()
    assert mc._lbl_state_badge.text() == "Running"

    # Backdate _sim_start_mono and seed an initial post-startup sample 1.2 s ago so
    # sliding-window transport throughput & ETA activate deterministically on the next chunk.
    now_ref = time.monotonic()
    mc._sim_start_mono = now_ref - 2.0
    mc._first_history_mono = now_ref - 1.2
    mc._history_samples.append((now_ref - 1.2, 10))
    mc._last_meta_update_mono = now_ref - 1.2

    burst = [f"Info line {i}\n" for i in range(600)]
    burst.append("G4WT0 > Begin processing for Run: 0, History: 0\n")
    burst.append("G4WT1 > Begin processing for Run: 0, History: 50\n")
    w_stream.write("".join(burst))
    w_stream.flush()

    deadline = time.monotonic() + 2.0
    while mc._current_history < 50 and time.monotonic() < deadline:
        mc._flush_console_buffer()
        app.processEvents()
        time.sleep(0.01)

    assert mc._current_run == 0
    assert mc._current_history == 50
    assert mc._progress_bar.maximum() == 1000
    assert mc._progress_bar.value() == 500
    assert "50 / 100 histories" in mc._lbl_progress_meta.text()
    assert "/s · ETA" in mc._lbl_progress_meta.text()

    w_stream.write("G4WT2 > Begin processing for Run: 0, History: 100\n")
    w_stream.close()

    deadline = time.monotonic() + 2.0
    while mc._lbl_state_badge.text() != "Completed" and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert not mc.is_running()
    assert mc._lbl_state_badge.text() == "Completed"
    assert mc._progress_bar.value() == 100
    log_text = mc.console_output.toPlainText()
    assert "Info line 599" in log_text
    assert "Simulation Completed Successfully" in log_text

    # stop_all_processes cleanly terminates active preview_process / topas_process
    dummy_prev = _PipeProc()
    mc.preview_process = dummy_prev
    mc.stop_all_processes()
    assert dummy_prev.terminated
    assert mc.preview_process is None

    mc._console_sig.emit("Direct status check")
    _settle(app)
    assert "Direct status check" in mc.console_output.toPlainText()

    class _FailProc:
        pid = 51515
        stdout = io.StringIO("Fatal TOPAS parameter error\n")
        returncode = 1

        def poll(self):
            return 1

        def wait(self):
            return 1

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: _FailProc())
    mc._on_run_mc()
    deadline = time.monotonic() + 2.0
    while mc._lbl_state_badge.text() != "Failed" and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert mc._lbl_state_badge.text() == "Failed"
    assert "Simulation Failed (exit 1)" in mc.console_output.toPlainText()


def test_offer_dose_feedback_result_bar_and_auto_load_handoff(win, tmp_path, monkeypatch):
    w, _app_inst = win
    mc = w.mc_panel
    ct = w.ct_panel
    ct.image = _make_dummy_ct()

    ts = "20261114_091500"
    dose_dcm = tmp_path / f"dose_{ts}_Run_0000.dcm"
    unc_dcm = tmp_path / f"dose_{ts}_Run_0000_Uncertainty.dcm"
    std_dcm = tmp_path / f"dose_{ts}_StdDev.dcm"

    if DOSE_SAMPLE.exists():
        payload = DOSE_SAMPLE.read_bytes()
    else:
        synth_dose = tmp_path / "_synth_sample.dcm"
        _write_synth_rtdose(synth_dose, np.ones((4, 4, 4), dtype=np.float32))
        payload = synth_dose.read_bytes()
        synth_dose.unlink()
    dose_dcm.write_bytes(payload)
    time.sleep(0.02)
    unc_dcm.write_bytes(payload)
    std_dcm.write_bytes(payload)

    loaded_paths: list[str] = []
    monkeypatch.setattr(ct, "_on_load_rtdose_path", lambda p: loaded_paths.append(p))

    # 1. Default auto_load_dose=False prompts QMessageBox.question and shows _result_bar
    assert not mc.auto_load_dose
    question_calls: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: (question_calls.append(a), QMessageBox.No)[1],
    )
    mc._run_dir = str(tmp_path)
    mc._last_output_ts = ts
    mc._offer_dose_feedback()

    assert len(question_calls) == 1
    assert loaded_paths == []
    assert mc._result_bar.isVisibleTo(mc)
    assert dose_dcm.name in mc._lbl_result_summary.full_text()

    # Clicking "Load into CT & DVH" loads mc.last_dose_output directly without file dialog
    assert mc._btn_load_last_dose.text() == "Load into CT & DVH"
    mc._btn_load_last_dose.click()
    assert loaded_paths == [str(dose_dcm)]
    assert ct.dose_display_combo.currentText() == "Color Wash"
    assert "displaying raw Gy" in mc.console_output.toPlainText()

    # 2. Enabling auto_load_dose loads automatically on completion without modal prompt
    mc.set_auto_load_dose(True, save=True)
    assert mc._auto_load_dose_cb.isChecked()
    assert mc._result_auto_load_cb.isChecked()
    mc._offer_dose_feedback()
    assert len(question_calls) == 1  # No new modal prompt!
    assert len(loaded_paths) == 2 and loaded_paths[-1] == str(dose_dcm)

    # 3. Manual "Load Dose Output…" button still loads chosen .dcm
    manual_dcm = tmp_path / "manual_topas_dose.dcm"
    manual_dcm.write_bytes(payload)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *a, **k: (str(manual_dcm), "DICOM (*.dcm)")
    )
    mc._on_load_dose_output()
    assert loaded_paths[-1] == str(manual_dcm)


def test_real_opentopas_phsp_bev_end_to_end(win, tmp_path):
    if not REAL_TOPAS_BIN.is_file():
        pytest.skip(f"OpenTOPAS binary not installed at {REAL_TOPAS_BIN}")
    if not REAL_PHSP_100.is_file():
        pytest.skip(f"Phase space fixture not present at {REAL_PHSP_100}")
    if not MOUSE_CT_DIR.is_dir() or not MOUSE_SEG_PATH.is_file():
        pytest.skip("MousePhantomCT / testContours.nii.gz fixtures not available")

    w, app = win
    ct = w.ct_panel
    cc = w.cc_panel
    mc = w.mc_panel
    dvh = w.dvh_panel

    templates_dir = PHSP_TEMPLATE.parent
    templates_before = set(os.listdir(templates_dir))

    # 1. Load real MousePhantomCT and NIfTI structures, select target structure as PTV
    ct._load_path(str(MOUSE_CT_DIR))
    _settle(app, 6)
    ct._on_load_nifti_seg_path(str(MOUSE_SEG_PATH))
    _settle(app, 6)

    target_idx = -1
    for idx in range(ct.ptv_combo.count()):
        txt = ct.ptv_combo.itemText(idx)
        if not txt.startswith("("):
            target_idx = idx
    assert target_idx >= 0, "Expected at least one structure in testContours.nii.gz"
    ct.ptv_combo.setCurrentIndex(target_idx)
    _settle(app, 4)

    # 2. Extract BEV aperture in Collimator and send aperture + CAX shift to Monte Carlo
    w.navigate_to("cc")
    _settle(app, 6)
    cc._on_extract_bev(silent=True)
    assert len(cc.bev_points) >= 3
    cax_shift_collimator = cc.last_dicom_shift_mm
    assert compute_ptv_cax_shift_mm(ct) == pytest.approx(cax_shift_collimator, abs=1e-9)

    cc._on_send_to_mc()
    _settle(app, 6)
    assert mc.aperture_sent
    assert os.path.isfile(mc.aperture_file)

    # 3. Configure real OpenTOPAS run into isolated tmp_path output directory
    run_out_dir = tmp_path / "real_opentopas_out"
    mc.topas_path = str(REAL_TOPAS_BIN)
    mc._rb_phsp_mode.setChecked(True)
    mc.set_template_file(str(PHSP_TEMPLATE), save=False)
    mc.set_phsp_file(str(REAL_PHSP_100), save=False)
    mc.set_num_histories(100, save=False)
    mc.set_num_threads(4, save=False)
    mc.set_output_dir(str(run_out_dir), save=False)
    mc.set_auto_load_dose(True, save=False)

    assert mc.is_ready_to_run()

    # 4. Run real OpenTOPAS simulation to completion
    mc._on_run_mc()
    deadline = time.monotonic() + 90.0
    while mc._lbl_state_badge.text() == "Running" and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.03)
    _settle(app, 10)

    assert mc._lbl_state_badge.text() == "Completed", (
        f"OpenTOPAS did not complete cleanly ({mc._lbl_state_badge.text()}):\n"
        f"{mc.console_output.toPlainText()[-1500:]}"
    )

    # 5. Verify data/topas_templates/ has ZERO new files and output lives in run_out_dir
    assert set(os.listdir(templates_dir)) == templates_before
    assert mc.last_dose_output is not None
    assert Path(mc.last_dose_output).resolve().parent == run_out_dir.resolve()
    assert mc.last_dose_summary is not None
    assert mc.last_dose_summary["nonzero_voxels"] > 10_000
    assert mc.last_dose_summary["max_gy"] > 0.0
    assert mc._result_bar.isVisibleTo(mc)

    # 5b. Verify companion 1-sigma uncertainty DICOM, binary cleanup, and TG-268 RECORDS sidecar
    assert mc.last_uncertainty_output is not None
    assert os.path.isfile(mc.last_uncertainty_output)
    assert mc.last_uncertainty_output.endswith("_uncertainty.dcm")
    assert list(run_out_dir.rglob("*.bin")) == []
    assert list(run_out_dir.rglob("*.binheader")) == []
    assert mc.last_records_output is not None and os.path.isfile(mc.last_records_output)
    assert mc.last_records is not None
    assert mc.last_records["schema_version"] == 1
    assert mc.last_records["uncertainty_file"] == Path(mc.last_uncertainty_output).name
    assert mc.last_records["scoring"]["mean_infield_unc_pct"] is not None
    assert mc.last_records["scoring"]["mean_infield_unc_pct"] > 0.0
    assert mc.last_records["scoring"]["ptv_mean_unc_pct"] is not None
    assert "±" in mc._lbl_result_summary.full_text()
    assert "1σ (≥50% Dmax)" in mc._lbl_result_summary.full_text()

    # 6. Verify auto-load populated CT dose_image and DVH curves
    assert ct.dose_image is not None
    assert ct._max_dose is not None and ct._max_dose > 0.0
    w.navigate_to("dvh")
    _settle(app, 8)
    assert dvh.metrics_table.rowCount() >= 1


def test_progress_1hz_throttle_startup_delay_eta_stability_and_adaptive_interval(
    win, tmp_path, monkeypatch
):
    w, _app_inst = win
    mc = w.mc_panel

    # (c) Adaptive Ts/ShowHistoryCountAtInterval scaling for large runs
    assert adaptive_history_count_interval(100) is None
    assert adaptive_history_count_interval(19_999) is None
    assert adaptive_history_count_interval(100_000) == 1_000
    assert adaptive_history_count_interval(1_000_000) == 10_000
    assert adaptive_history_count_interval(10_000_000) == 100_000
    assert format_display_rate(8259.0) == "8,300/s"
    assert format_display_rate(347.0) == "350/s"

    unchanged_small, step_small = apply_adaptive_history_interval(
        "i:Ts/ShowHistoryCountAtInterval = 100\n", 10_000
    )
    assert step_small is None and "ShowHistoryCountAtInterval = 100" in unchanged_small

    unchanged_zero, step_zero = apply_adaptive_history_interval(
        "i:Ts/ShowHistoryCountAtInterval = 0\n", 1_000_000
    )
    assert step_zero is None and "ShowHistoryCountAtInterval = 0" in unchanged_zero

    phsp_file = _write_sample_phsp(tmp_path, stem="phsp_1m", orig_hist=100)
    mc._rb_phsp_mode.setChecked(True)
    mc.set_template_file(str(PHSP_TEMPLATE), save=False)
    mc.set_phsp_file(str(phsp_file), save=False)
    mc.set_num_histories(1_000_000, save=False)
    composed_1m = mc._compose_topas_text(preview=False, dry_run=True)
    assert composed_1m is not None
    assert "i:Ts/ShowHistoryCountAtInterval = 10000" in composed_1m

    # Small (< 20,000) run preserves template's ShowHistoryCountAtInterval = 25
    mc.set_num_histories(100, save=False)
    composed_small = mc._compose_topas_text(preview=False, dry_run=True)
    assert composed_small is not None
    assert "i:Ts/ShowHistoryCountAtInterval = 25" in composed_small

    # (a) & (b): 1 Hz meta throttling + 15 s 0-history Geant4 startup + steady 10,000/s transport
    clock = [1000.0]
    monkeypatch.setattr("panels.monte_carlo.time.monotonic", lambda: clock[0])

    mc._sim_start_mono = clock[0]
    mc._target_histories = 1_000_000
    mc._current_history = 0
    mc._saw_history_line = False
    mc._current_run = 0
    mc._reset_progress_tracking()
    mc._set_run_badge("Running")
    mc._update_progress_widgets(force=True)
    assert "Elapsed 00:00 · 0 / 1,000,000 histories" in mc._lbl_progress_meta.text()

    # Simulate 15.0 seconds of 0-history DICOM / material initialization at 30 ms ticks
    for step_idx in range(1, 501):
        clock[0] = 1000.0 + 0.03 * step_idx
        mc._update_progress_widgets()
    assert abs(clock[0] - 1015.0) < 1e-6
    assert "0 / 1,000,000 histories" in mc._lbl_progress_meta.text()
    assert "/s" not in mc._lbl_progress_meta.text()

    # First positive history arrives at t = 15.1 s: immediate force update, no bogus startup-polluted ETA
    clock[0] = 1015.1
    mc._parse_progress_from_chunk("History count: 1,000\n")
    first_meta = mc._lbl_progress_meta.text()
    assert "1,000 / 1,000,000 histories" in first_meta
    assert "/s" not in first_meta

    # Rapid 30 ms chunks over the next 0.90 s: progress bar glides smoothly, _lbl_progress_meta stays frozen!
    seen_meta_within_second: set[str] = set()
    for k in range(1, 30):  # up to t = 15.1 + 0.87 = 15.97 s (< 1.0 s since 15.1)
        clock[0] = 1015.1 + 0.03 * k
        hist_val = 1_000 + k * 300
        mc._parse_progress_from_chunk(f"History count: {hist_val}\n")
        mc._update_progress_widgets()
        seen_meta_within_second.add(mc._lbl_progress_meta.text())

    assert seen_meta_within_second == {first_meta}
    assert mc._progress_bar.value() == int(round(1000.0 * (1_000 + 29 * 300) / 1_000_000))

    # Advance across 12 seconds of ~10,000/s transport (with slight +-3% jitter) at 30 ms ticks
    eta_seconds_series: list[int] = []
    meta_change_count = 0
    prev_meta = mc._lbl_progress_meta.text()
    jitter = (1.0, 1.03, 0.97, 1.02, 0.98, 1.01, 0.99, 1.02, 0.98, 1.0, 1.01, 0.99)
    cur_h = float(mc._current_history)
    base_t = clock[0]
    total_ticks = 400  # 12.0 s at 30 ms/tick
    for tick in range(1, total_ticks + 1):
        clock[0] = base_t + 0.03 * tick
        sec_bucket = min(len(jitter) - 1, int((0.03 * tick) // 1.0))
        cur_h += 300.0 * jitter[sec_bucket]  # ~10,000 histories/s
        mc._parse_progress_from_chunk(f"History count: {int(round(cur_h))}\n")
        mc._update_progress_widgets()
        cur_meta = mc._lbl_progress_meta.text()
        if cur_meta != prev_meta:
            meta_change_count += 1
            prev_meta = cur_meta
            m_eta = re.search(r"ETA (\d+):(\d+)", cur_meta)
            if m_eta:
                eta_seconds_series.append(int(m_eta.group(1)) * 60 + int(m_eta.group(2)))

    # Meta label updated at ~1 Hz (~12 times in 12 s, never 400 times!)
    assert 10 <= meta_change_count <= 14
    # Transport rate is ~10,000/s (NOT dragged down to ~4,800/s by the 15 s startup delay!)
    assert mc._smoothed_rate_hps is not None
    assert 9_500.0 <= mc._smoothed_rate_hps <= 10_500.0
    assert "10,000/s" in mc._lbl_progress_meta.text()
    # ETA counts down monotonically without bouncing upward
    assert len(eta_seconds_series) >= 10
    for earlier, later in zip(eta_seconds_series, eta_seconds_series[1:]):
        assert later <= earlier, f"ETA bounced upward: {eta_seconds_series}"
    assert eta_seconds_series[-1] < eta_seconds_series[0] - 8

    # force=True & completion update immediately even within < 1.0 s
    clock[0] += 0.15
    mc._parse_progress_from_chunk("History count: 250,000\n")
    assert "250,000 / 1,000,000" not in mc._lbl_progress_meta.text()  # throttled (< 1.0 s)
    mc._update_progress_widgets(force=True)
    assert "250,000 / 1,000,000" in mc._lbl_progress_meta.text()  # force=True immediate

    mc._on_sim_finished(0)
    assert mc._lbl_state_badge.text() == "Completed"
    assert "Completed in " in mc._lbl_progress_meta.text()
    assert "1,000,000 histories" in mc._lbl_progress_meta.text()


def _make_dummy_mask(dims, spacing, origin, x_slice, y_slice, z_slice):
    arr = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
    arr[z_slice, y_slice, x_slice] = 1
    mask = vtk.vtkImageData()
    mask.SetDimensions(*dims)
    mask.SetSpacing(*spacing)
    mask.SetOrigin(*origin)
    mask.GetPointData().SetScalars(
        numpy_support.numpy_to_vtk(arr.ravel(), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    )
    return mask


def _write_synth_rtdose(path: Path, dose_zyx: np.ndarray, spacing_xyz=(0.5, 0.5, 1.0), origin_xyz=(0.0, 0.0, 0.0)) -> Path:
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, RTDoseStorage, generate_uid

    nz, ny, nx = dose_zyx.shape
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = RTDoseStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPClassUID = RTDoseStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.Modality = "RTDOSE"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows = int(ny)
    ds.Columns = int(nx)
    ds.NumberOfFrames = int(nz)
    ds.PixelSpacing = [float(spacing_xyz[1]), float(spacing_xyz[0])]
    ds.SliceThickness = float(spacing_xyz[2])
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.ImagePositionPatient = [float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])]
    ds.FrameIncrementPointer = (0x3004, 0x000C)
    ds.GridFrameOffsetVector = [float(i * spacing_xyz[2]) for i in range(nz)]
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "PLAN"
    ds.BitsAllocated = 32
    ds.BitsStored = 32
    ds.HighBit = 31
    ds.PixelRepresentation = 0

    peak = float(np.max(dose_zyx)) if dose_zyx.size else 0.0
    max_uint = float((1 << 31) - 1)
    scale = (peak / max_uint) if peak > 0.0 else 1e-12
    scale_str = f"{scale:.8e}"
    eff_scale = float(scale_str)
    ds.DoseGridScaling = scale_str
    quant = np.rint(np.maximum(0.0, dose_zyx) / eff_scale).clip(0.0, max_uint).astype(np.uint32)
    ds.PixelData = np.ascontiguousarray(quant).tobytes()
    pydicom.dcmwrite(str(path), ds)
    return path


def test_instant_tsbox_preview_composition_and_subsecond_topas_startup(
    win, tmp_path, monkeypatch
):
    w, _app_inst = win
    mc = w.mc_panel
    ct = w.ct_panel

    # Guard against slow save_dicom export during preview=True even when CT is NIfTI/reoriented
    save_dicom_calls: list[str] = []
    monkeypatch.setattr(
        "utils.save_dicom",
        lambda *args, **kwargs: save_dicom_calls.append("called"),
    )

    ct_dims = (40, 30, 20)
    ct_sp = (0.5, 0.5, 1.0)  # -> 20 x 15 x 20 mm -> HL = (1.0, 0.75, 1.0) cm
    ct.image = _make_dummy_ct(dims=ct_dims, spacing=ct_sp, origin=(0.0, 0.0, 0.0))
    ct.dicom_series_path = None  # NIfTI-like (would trigger save_dicom in run mode!)
    ct.F, ct.G, ct.N = [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    ptv_mask = _make_dummy_mask(
        ct_dims, ct_sp, (0.0, 0.0, 0.0), slice(24, 34), slice(10, 20), slice(6, 14)
    )
    ct.structures = {"PTV_Tumor": {"vtk_mask": ptv_mask}}
    ct._ptv_name = "PTV_Tumor"

    phsp_src = REAL_PHSP_100 if REAL_PHSP_100.is_file() else _write_sample_phsp(tmp_path, stem="prev_phsp", orig_hist=100)
    ap_file = _write_sample_ap(tmp_path / "prev_portal.ap")
    preview_out_dir = tmp_path / "preview_runs"

    mc._rb_phsp_mode.setChecked(True)
    mc.set_template_file(str(PHSP_TEMPLATE), save=False)
    mc.set_phsp_file(str(phsp_src), save=False)
    mc.set_aperture_file(str(ap_file), silent=True, save=False)
    mc.set_output_dir(str(preview_out_dir), save=False)
    mc._apply_pos_cb.setChecked(True)
    mc._trans_x_spin.setValue(0.150)
    mc._trans_y_spin.setValue(-0.200)

    t0 = time.perf_counter()
    prev_txt = mc._compose_topas_text(preview=True, dry_run=False)
    compose_ms = (time.perf_counter() - t0) * 1000.0
    assert prev_txt is not None
    assert compose_ms < 100.0
    assert save_dicom_calls == []

    # TsDicomPatient, Schneider lookup, and 58M-voxel scorers are completely stripped
    assert "TsDicomPatient" not in prev_txt
    assert "Ge/Patient/DicomDirectory" not in prev_txt
    assert "ShowSpecificSlices" not in prev_txt
    assert "HUtoMaterialSchneider" not in prev_txt
    assert "Sc/DoseOnCTGrid" not in prev_txt
    assert "Sc/DoseOnCTGridUnc" not in prev_txt

    # Lightweight skyblue CT wireframe TsBox + preserved pose + red PTV TargetFrame
    assert 's:Ge/Patient/Type = "TsBox"' in prev_txt
    assert 's:Ge/Patient/Material = "G4_AIR"' in prev_txt
    assert "d:Ge/Patient/HLX = 1.0000 cm" in prev_txt
    assert "d:Ge/Patient/HLY = 0.7500 cm" in prev_txt
    assert "d:Ge/Patient/HLZ = 1.0000 cm" in prev_txt
    assert 's:Ge/Patient/DrawingStyle = "WireFrame"' in prev_txt
    assert 's:Ge/Patient/Color = "skyblue"' in prev_txt
    assert "d:Ge/Patient/TransX = 0.1500 cm" in prev_txt
    assert "d:Ge/Patient/TransY = -0.2000 cm" in prev_txt
    assert re.search(r"Ge/Patient/RotX\s*=\s*90\.", prev_txt)
    assert re.search(r"Ge/Patient/RotZ\s*=\s*180\.", prev_txt)
    assert 's:Ge/TargetFrame/Type = "TsBox"' in prev_txt
    assert 's:Ge/TargetFrame/Parent = "Patient"' in prev_txt
    assert 's:Ge/TargetFrame/DrawingStyle = "WireFrame"' in prev_txt
    assert 's:Ge/TargetFrame/Color = "red"' in prev_txt

    # Fast (< 50 ms) header-only fallback when ct.image is None and MousePhantomCT is on disk
    if MOUSE_CT_DIR.is_dir():
        t_hdr = time.perf_counter()
        hl_dcm = fast_dicom_box_half_lengths_cm(MOUSE_CT_DIR)
        hdr_ms = (time.perf_counter() - t_hdr) * 1000.0
        assert hl_dcm is not None
        assert hdr_ms < 50.0
        assert hl_dcm[0] == pytest.approx(512 * 0.129 / 20.0, rel=1e-3)
        assert hl_dcm[1] == pytest.approx(512 * 0.129 / 20.0, rel=1e-3)
        assert hl_dcm[2] == pytest.approx(222 * 0.600 / 20.0, rel=1e-2)

    # Template / default fallback when neither ct.image nor DicomDirectory exists
    hl_fallback = compute_ct_half_lengths_cm(None, 's:Ge/Patient/Type = "TsDicomPatient"\n')
    assert hl_fallback == pytest.approx((3.3, 3.3, 6.66))

    # Empirical real OpenTOPAS batch execution of composed TsBox + TargetFrame preview (< 1.5 s!)
    if REAL_TOPAS_BIN.is_file() and REAL_PHSP_100.is_file() and MOUSE_CT_DIR.is_dir():
        ct._load_path(str(MOUSE_CT_DIR))
        if MOUSE_SEG_PATH.is_file():
            ct._on_load_nifti_seg_path(str(MOUSE_SEG_PATH))
            for idx in range(ct.ptv_combo.count()):
                if not ct.ptv_combo.itemText(idx).startswith("("):
                    ct.ptv_combo.setCurrentIndex(idx)
                    break
        real_prev = mc._compose_topas_text(preview=True, dry_run=True)
        assert real_prev is not None
        batch_prev = _set_topas(real_prev, "b:Ts/UseQt", '"False"')
        batch_prev = _set_topas(batch_prev, "b:Ts/PauseBeforeQuit", '"False"')
        batch_prev = re.sub(r"^[ \t]*[sbidu]v?c?:[ \t]*Gr/[^\n]*\n?", "", batch_prev, flags=re.MULTILINE)
        prev_file = preview_out_dir / "fast_preview_batch.txt"
        preview_out_dir.mkdir(parents=True, exist_ok=True)
        prev_file.write_text(batch_prev, encoding="utf-8")

        env = mc._topas_env(preview=False, extra_dirs=[str(preview_out_dir)])
        t_run = time.perf_counter()
        res = subprocess.run(
            [str(REAL_TOPAS_BIN), str(prev_file)],
            cwd=str(preview_out_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        run_s = time.perf_counter() - t_run
        combined_out = (res.stdout + res.stderr).lower()
        assert res.returncode == 0, f"Preview batch failed:\n{res.stdout}\n{res.stderr}"
        assert "overlap is detected" not in combined_out
        assert "geomvol1002" not in combined_out
        assert run_s < 1.5, f"Expected instant (< 1.5 s) TsBox preview, took {run_s:.3f} s"


def test_companion_uncertainty_dcm_exact_sqrt_n_scaling_alignment_and_cleanup(tmp_path):
    import pydicom

    # 1. Companion scorer injected in run mode (preview=False) and absent in preview=True
    tpl_text = PHSP_TEMPLATE.read_text(encoding="utf-8")
    injected = inject_companion_uncertainty_scorer(tpl_text, "20261114_120000")
    assert 's:Sc/DoseOnCTGridUnc/OutputType = "binary"' in injected
    assert 's:Sc/DoseOnCTGridUnc/OutputFile = "dose_unc_20261114_120000"' in injected
    assert 'sv:Sc/DoseOnCTGridUnc/Report = 2 "Sum" "Standard_Deviation"' in injected
    # Idempotent if called twice
    assert inject_companion_uncertainty_scorer(injected, "20261114_120000") == injected

    # 2. Asymmetric 3D grid (nz=5, ny=6, nx=7) with exact sqrt(N) * s_per_history check
    rng = np.random.default_rng(42)
    nz, ny, nx = 5, 6, 7
    dose_zyx = rng.uniform(0.05, 4.5, size=(nz, ny, nx)).astype(np.float64)
    dose_zyx[0, 0, :] = 0.0  # include zero-dose margin voxels
    std_per_hist_zyx = (0.012 * dose_zyx + 1e-5 * (dose_zyx > 0)).astype(np.float64)
    n_histories = 400  # sqrt(400) == 20.0 exactly

    dose_dcm = _write_synth_rtdose(
        tmp_path / "dose_20261114_120000_Run_0000.dcm",
        dose_zyx,
        spacing_xyz=(0.25, 0.30, 0.60),
        origin_xyz=(-5.0, -6.0, 10.0),
    )
    ds_ref = pydicom.dcmread(str(dose_dcm))
    quant_dose_zyx = ds_ref.pixel_array.astype(np.float64) * float(ds_ref.DoseGridScaling)

    # Write transposed + Z/X-flipped binary scorer to prove _align_binary_to_dicom recovers exact orientation
    sum_flipped_xyz = quant_dose_zyx[::-1, :, ::-1].transpose(2, 1, 0)
    std_flipped_xyz = std_per_hist_zyx[::-1, :, ::-1].transpose(2, 1, 0)
    interleaved = np.column_stack((sum_flipped_xyz.ravel(), std_flipped_xyz.ravel()))

    bin_path = tmp_path / "dose_unc_20261114_120000_Run_0000.bin"
    hdr_path = tmp_path / "dose_unc_20261114_120000_Run_0000.binheader"
    interleaved.astype(np.float64).tofile(str(bin_path))
    hdr_path.write_text("# synthetic TOPAS binary header\n", encoding="utf-8")

    unc_path = build_companion_uncertainty_dcm(dose_dcm, bin_path, n_histories=n_histories)
    assert unc_path is not None
    assert Path(unc_path) == tmp_path / "dose_20261114_120000_Run_0000_uncertainty.dcm"
    assert Path(unc_path).is_file()
    # Temporary .bin and .binheader cleaned up automatically
    assert not bin_path.exists()
    assert not hdr_path.exists()

    unc_ds = pydicom.dcmread(unc_path)
    assert unc_ds.SeriesDescription == "TOPAS 1-Sigma Statistical Uncertainty (Gy)"
    assert unc_ds.SOPInstanceUID != ds_ref.SOPInstanceUID
    assert unc_ds.SeriesInstanceUID != ds_ref.SeriesInstanceUID
    assert int(unc_ds.BitsAllocated) == 32
    assert int(unc_ds.BitsStored) == 32
    assert int(unc_ds.HighBit) == 31
    assert int(unc_ds.PixelRepresentation) == 0
    assert list(unc_ds.ImagePositionPatient) == list(ds_ref.ImagePositionPatient)
    assert list(unc_ds.PixelSpacing) == list(ds_ref.PixelSpacing)
    assert list(unc_ds.GridFrameOffsetVector) == list(ds_ref.GridFrameOffsetVector)

    sigma_rec = unc_ds.pixel_array.astype(np.float64) * float(unc_ds.DoseGridScaling)
    expected_sigma = 20.0 * std_per_hist_zyx
    assert np.allclose(sigma_rec, expected_sigma, rtol=1e-6, atol=1e-11)

    # 3. Zero-dose / zero-uncertainty edge case does not divide by zero
    zero_dcm = _write_synth_rtdose(tmp_path / "zero_dose.dcm", np.zeros((3, 4, 4), dtype=np.float64))
    zero_bin = tmp_path / "zero_unc.bin"
    np.zeros((3 * 4 * 4, 2), dtype=np.float64).tofile(str(zero_bin))
    zero_unc_dcm = build_companion_uncertainty_dcm(zero_dcm, zero_bin, n_histories=100)
    assert zero_unc_dcm is not None and os.path.isfile(zero_unc_dcm)
    z_ds = pydicom.dcmread(zero_unc_dcm)
    assert float(z_ds.DoseGridScaling) == pytest.approx(1e-12)
    assert int(np.max(z_ds.pixel_array)) == 0


def test_tg268_records_sidecar_uncertainty_banner_and_report_export(
    win, tmp_path, monkeypatch
):
    w, app = win
    mc = w.mc_panel
    ct = w.ct_panel
    dvh = w.dvh_panel

    # Configure CT + PTV mask + UHDR prescription parameters
    dims = (8, 8, 6)
    spacing = (0.5, 0.5, 1.0)
    origin = (0.0, 0.0, 0.0)
    ct.image = _make_dummy_ct(dims=dims, spacing=spacing, origin=origin)
    ct.F, ct.G, ct.N = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    ptv_mask = _make_dummy_mask(dims, spacing, origin, slice(2, 6), slice(2, 6), slice(1, 5))
    ct.structures = {"PTV": {"vtk_mask": ptv_mask}}
    ct._ptv_name = "PTV"
    ct.prescription_dose_spin.setValue(12.0)
    dvh._prf_spin.setValue(180.0)
    dvh._pulse_us_spin.setValue(3.2)
    dvh._n_pulses_spin.setValue(4)
    dvh._uhdr_spin.setValue(40.0)

    run_dir = tmp_path / "records_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    phsp_file = _write_sample_phsp(tmp_path, stem="tg268_phsp", orig_hist=100)
    ap_file = _write_sample_ap(tmp_path / "tg268_portal.ap")

    mc._rb_phsp_mode.setChecked(True)
    mc.set_template_file(str(PHSP_TEMPLATE), save=False)
    mc.set_phsp_file(str(phsp_file), save=False)
    mc.set_aperture_file(str(ap_file), silent=True, save=False)
    mc.set_num_histories(2500, save=False)
    mc.set_output_dir(str(run_dir), save=False)
    mc.set_auto_load_dose(False, save=False)

    composed = mc._compose_topas_text(preview=False, dry_run=False)
    assert composed is not None
    ts = mc._last_output_ts
    assert ts is not None

    # Create synthetic scored DICOM + companion binary output matching N = 2500 (sqrt(N) = 50)
    nz, ny, nx = dims[2], dims[1], dims[0]
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    dose_zyx = np.exp(-((xx - 3.5) ** 2 + (yy - 3.5) ** 2) / 6.0) * (1.0 + 0.1 * zz)
    # Set 2.5% relative 1-sigma uncertainty -> std_per_history = 0.025 * dose / sqrt(2500)
    std_per_hist = (0.025 * dose_zyx) / 50.0
    dose_path = _write_synth_rtdose(
        run_dir / f"dose_{ts}_Run_0000.dcm",
        dose_zyx,
        spacing_xyz=spacing,
        origin_xyz=origin,
    )
    import pydicom

    ds_written = pydicom.dcmread(str(dose_path))
    quant_zyx = ds_written.pixel_array.astype(np.float64) * float(ds_written.DoseGridScaling)
    bin_path = run_dir / f"dose_unc_{ts}_Run_0000.bin"
    np.column_stack((quant_zyx.ravel(), std_per_hist.ravel())).astype(np.float64).tofile(
        str(bin_path)
    )
    (run_dir / f"dose_unc_{ts}_Run_0000.binheader").write_text("# header\n", encoding="utf-8")

    mc.console_output.setPlainText(
        "Welcome to TOPAS, Tool for Particle Simulation (Version 4.2.p3)\n"
        "Geant4 version Name: geant4-11-03-patch-02 [MT] (25-April-2025)\n"
        "TOPAS is setting number of threads to: 8\n"
        "Initialization: User=1.20s Real=0.45s Sys=0.10s\n"
        "Execution: User=9.60s Real=1.25s Sys=0.05s\n"
        "Total: User=10.80s Real=1.70s Sys=0.15s\n"
    )
    mc._last_composed_run_text = composed
    mc._run_dir = str(run_dir)
    mc._current_history = 2500
    mc._target_histories = 2500
    mc._last_wall_s = 1.72
    mc._last_rate_hps = 2000.0

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    mc._offer_dose_feedback()
    _settle(app, 4)

    # Verify uncertainty DICOM + RECORDS JSON sidecar schema
    assert mc.last_uncertainty_output is not None and os.path.isfile(mc.last_uncertainty_output)
    assert not bin_path.exists()
    assert mc.last_records_output is not None and os.path.isfile(mc.last_records_output)
    rec = load_mc_records_for_dose(dose_path)
    assert rec is not None
    for top_key in (
        "schema_version",
        "dose_file",
        "uncertainty_file",
        "timestamp",
        "code",
        "physics",
        "source",
        "beamline",
        "scoring",
        "runtime",
        "uhdr",
    ):
        assert top_key in rec

    assert rec["schema_version"] == 1
    assert rec["code"]["name"] == "OpenTOPAS"
    assert rec["code"]["topas_version"] == "4.2.p3"
    assert "geant4-11-03-patch-02" in rec["code"]["geant4_version"]
    assert rec["physics"]["modules"] == ["g4em-standard_opt3"]
    assert "Schneider" in rec["physics"]["hu_to_material"]
    assert rec["source"]["mode"] == "phsp"
    assert rec["source"]["histories_simulated"] == 2500
    assert rec["source"]["multiple_use"] == 25
    assert rec["beamline"]["aperture_file"] == "tg268_portal.ap"
    assert rec["beamline"]["aperture_vertices"] == 4
    assert len(rec["beamline"]["aperture_layers"]) == 3
    assert rec["scoring"]["grid_dims"] == [8, 8, 6]
    assert rec["scoring"]["dicom_32bit"] is True
    assert rec["scoring"]["mean_infield_unc_pct"] == pytest.approx(2.5, abs=0.05)
    assert rec["scoring"]["ptv_mean_unc_pct"] == pytest.approx(2.5, abs=0.05)
    assert rec["runtime"]["threads"] == 8
    assert rec["runtime"]["init_s"] == pytest.approx(0.45)
    assert rec["runtime"]["transport_s"] == pytest.approx(1.25)
    assert rec["uhdr"]["rx_gy"] == pytest.approx(12.0)
    assert rec["uhdr"]["prf_hz"] == pytest.approx(180.0)
    assert rec["uhdr"]["n_pulses"] == 4

    # Verify Last Simulation Output banner shows ±2.5% 1σ (≥50% Dmax) & Export Report… fits 300 px
    w.navigate_to("mc")
    _settle(app, 4)
    assert "±2.5% 1σ (≥50% Dmax)" in mc._lbl_result_summary.full_text()
    assert "Target (PTV) mean uncertainty: ±2.5% 1σ" in mc._lbl_result_summary.toolTip()
    assert mc._btn_export_report.text() == "Export Report…"
    assert mc._btn_export_report.width() <= 300
    assert mc._btn_export_report.sizeHint().width() <= mc._btn_export_report.width() + 2

    # Export both Markdown (.md) and CSV (.csv) reports and verify TG-268 content + zero forbidden strings
    md_out = tmp_path / "tg268_report.md"
    csv_out = tmp_path / "tg268_report.csv"
    assert mc._on_export_report(str(md_out)) == str(md_out)
    assert mc._on_export_report(str(csv_out)) == str(csv_out)

    md_text = md_out.read_text(encoding="utf-8")
    csv_text = csv_out.read_text(encoding="utf-8")
    assert "AAPM TG-268 RECORDS" in md_text
    assert "## Draft Manuscript Methods Paragraph" in md_text
    assert r"\begin{tabular}" in md_text
    assert "OpenTOPAS 4.2.p3" in md_text
    assert "±2.50%" in md_text
    assert "tg268_summary,Code and Version" in csv_text

    for payload in (md_text, csv_text, json.dumps(rec)):
        for forbidden in ("→", "->", "..."):
            assert forbidden not in payload, f"Forbidden {forbidden!r} found in report output"
        assert not re.search(r"\bcc\b", payload)

