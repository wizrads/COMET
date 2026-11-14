"""Comprehensive unit and integration tests for ``panels/monte_carlo.py``.

Covers:
  - ``_set_topas`` changeable parameter prefixes (``dc:``, ``sc:``, ``ic:``,
    ``bc:``, ``uc:``, ``svc:``) updated in-place without duplicate lines.
  - ``_compose_topas_text`` in both ``phsp`` (``phsp_template_default.txt``) and
    ``param`` (``beam_model_aperture.txt``) modes: multi-layer ``TsAperture``
    injection, ``.header`` inspection & ``PhaseSpaceMultipleUse`` recycling,
    ``Ge/Patient/RotX,Y,Z`` preservation, one-click histories & CPU threads
    overrides, and Qt Geometry Preview settings (valid ``So/<Source>/NumberOfHistoriesInRun = 20``
    and ``dc:Gr/QtPreview/Theta = 90 deg``).
  - ``_topas_env`` ``TOPAS_PARAMETER_PATH``, ``DYLD_LIBRARY_PATH``, and
    executable auto-detection.
  - ``Inspect Run File…`` read-only dialog without TOPAS installed and without
    mutating source templates, plus live Pre-Flight Summary updates on ``showEvent``.
  - High-speed batched stdout streaming, OpenTOPAS ``G4WT* > ... Run: 0, History: N``
    progress parsing, and exit-code handling.
  - ``_offer_dose_feedback`` excluding ``*_Uncertainty.dcm`` / ``*_StdDev.dcm``
    files and ``Load Dose Output…`` handoff to CT and DVH.
"""

from __future__ import annotations

import io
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

from PySide6.QtWidgets import QFileDialog, QMessageBox

from main_window import MainWindow
from panels.monte_carlo import MonteCarloPanel, _set_topas


DATA_DIR = Path(REPO) / "data"
PHSP_TEMPLATE = DATA_DIR / "topas_templates" / "phsp_template_default.txt"
BEAM_MODEL_PARAM = DATA_DIR / "beam_model_aperture.txt"
DOSE_SAMPLE = DATA_DIR / "dose_20260504_155516.dcm"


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


def _write_sample_ap(path: Path) -> Path:
    path.write_text(
        "4\n-5.000,-5.000\n5.000,-5.000\n5.000,5.000\n-5.000,5.000\n",
        encoding="utf-8",
    )
    return path


def _write_sample_phsp(tmp_path: Path, stem: str = "sample_beam", orig_hist: int = 100) -> Path:
    phsp = tmp_path / f"{stem}.phsp"
    hdr = tmp_path / f"{stem}.header"
    phsp.write_text("0.0 0.0 57.4 0.0 0.0 13.8 1.0 11 0 1\n", encoding="utf-8")
    hdr.write_text(
        "TOPAS ASCII Phase Space\n\n"
        f"Number of Original Histories: {orig_hist}\n"
        f"Number of Original Histories that Reached Phase Space: {orig_hist}\n"
        f"Number of Scored Particles: {orig_hist + 11}\n",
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

    # Zero duplicate active parameter declarations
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


def test_compose_phsp_mode_header_recycle_and_apertures(win, tmp_path):
    w, _app_inst = win
    mc = w.mc_panel

    assert PHSP_TEMPLATE.exists(), "Expected phsp_template_default.txt to exist"
    tpl_bytes_before = PHSP_TEMPLATE.read_bytes()

    ap_file = _write_sample_ap(tmp_path / "custom_target.ap")
    phsp_file = _write_sample_phsp(tmp_path, stem="ASCIIOutput_100hist", orig_hist=100)

    mc._rb_phsp_mode.setChecked(True)
    mc.template_file = str(PHSP_TEMPLATE)
    mc.set_phsp_file(str(phsp_file))
    mc.set_aperture_file(str(ap_file), silent=True)
    mc.set_num_histories(100)

    assert "100 histories" in mc._lbl_phsp.text()
    assert "111 particles" in mc._lbl_phsp.text()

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

    # Requesting 1e5 histories on a 100-history .phsp injects PhaseSpaceMultipleUse = 1000
    mc.set_num_histories(100_000)
    assert "1,000× recycle" in mc._pf_runtime.text()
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

    # Source template was never modified
    assert PHSP_TEMPLATE.read_bytes() == tpl_bytes_before


def test_compose_param_mode_histories_threads_and_preview(win, tmp_path):
    if not BEAM_MODEL_PARAM.exists():
        pytest.skip("beam_model_aperture.txt not available")

    w, _app_inst = win
    mc = w.mc_panel
    orig_bytes = BEAM_MODEL_PARAM.read_bytes()

    ap_file = _write_sample_ap(tmp_path / "ptv_portal.ap")
    mc._rb_param_mode.setChecked(True)
    mc.parameter_file = str(BEAM_MODEL_PARAM)
    mc._update_labels()
    mc._refresh_run_state()
    mc.set_aperture_file(str(ap_file), silent=True)

    # Override patient position + threads + one-click histories preset
    mc._apply_pos_cb.setChecked(True)
    mc._trans_x_spin.setValue(0.325)
    mc._trans_y_spin.setValue(-0.150)
    mc.set_num_threads(8)

    # Selecting "Quick (100)" (index 1) in _cb_sim_histories auto-checks _override_hist_cb
    assert not mc._override_hist_cb.isChecked()
    mc._cb_sim_histories.setCurrentIndex(1)
    assert mc._override_hist_cb.isChecked()
    assert mc.num_histories == 100

    run_txt = mc._compose_topas_text(preview=False, dry_run=True)
    assert run_txt is not None
    assert "i:So/FLASHBeam/NumberOfHistoriesInRun = 100" in run_txt
    assert "i:Ts/NumberOfThreads = 8" in run_txt
    assert "d:Ge/Patient/TransX = 0.3250 cm" in run_txt
    assert "d:Ge/Patient/TransY = -0.1500 cm" in run_txt
    assert "dc:Ge/Patient/TransZ   = Ge/PhantomSSD + Ge/PatientHL cm" in run_txt
    assert "d:Ge/Patient/RotX     = 90. deg" in run_txt
    assert "d:Ge/Patient/RotY     = 0. deg" in run_txt
    assert "d:Ge/Patient/RotZ     = 180. deg" in run_txt

    ap_posix = os.path.abspath(str(ap_file)).replace("\\", "/")
    for comp in ("Aperture1", "Aperture2", "Aperture3"):
        assert f's:Ge/{comp}/InputFile = "{ap_posix}"' in run_txt
        assert f'sc:Ge/{comp}/DrawingStyle   = "WireFrame"' in run_txt

    # Unchecking _override_hist_cb preserves template 10,000,000 histories
    mc._override_hist_cb.setChecked(False)
    run_default_hist = mc._compose_topas_text(preview=False, dry_run=True)
    assert "i:So/FLASHBeam/NumberOfHistoriesInRun = 10000000" in run_default_hist

    # Preview mode keeps So/FLASHBeam/NumberOfHistoriesInRun = 20 (never Ts/NumberOfHistoriesInRun)
    prev_txt = mc._compose_topas_text(preview=True, dry_run=True)
    assert prev_txt is not None
    assert "i:So/FLASHBeam/NumberOfHistoriesInRun = 20" in prev_txt
    assert "Ts/NumberOfHistoriesInRun" not in prev_txt
    assert "i:Ts/NumberOfThreads = 1" in prev_txt

    # Fallback check when no So/.../NumberOfHistoriesInRun line exists at all
    minimal = 's:Ge/World/Material = "Air"\n'
    prev_fallback = MonteCarloPanel._apply_preview_settings(minimal)
    assert "So/PhaseSpaceSource/NumberOfHistoriesInRun = 20" in prev_fallback
    assert "dc:Gr/QtPreview/Theta = 90 deg" in prev_fallback

    assert BEAM_MODEL_PARAM.read_bytes() == orig_bytes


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

    # Auto-detect TOPAS executable via shutil.which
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

    # Selecting parameter file must NOT open a modal QMessageBox.information popup
    info_calls = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: info_calls.append(a))
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *a, **k: (str(tpl_copy), "TOPAS files (*.txt)")
    )
    mc._rb_param_mode.setChecked(True)
    mc._on_select_param()
    assert not info_calls
    assert "read_only_param.txt" in mc._pf_source.text()

    # Inspect Run File works even without TOPAS installed (topas_path == "")
    mc.topas_path = ""
    mc._update_labels()
    mc._refresh_run_state()
    assert mc._btn_inspect_run.isEnabled()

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

    # Navigating to Monte Carlo triggers showEvent and refreshes CT Volume readiness
    w.navigate_to("home")
    _settle(app)
    w.ct_panel.image = _make_dummy_ct(dims=(32, 32, 16))
    w.ct_panel.F, w.ct_panel.G, w.ct_panel.N = [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    w.navigate_to("mc")
    _settle(app)
    assert "32×32×16" in mc._pf_ct.text()
    assert "reoriented" in mc._pf_ct.text()


def test_batched_streaming_progress_parsing_and_exit_states(win, tmp_path, monkeypatch):
    w, app = win
    mc = w.mc_panel

    fake_exe = tmp_path / "fake_topas"
    fake_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_exe.chmod(0o755)

    param_path = tmp_path / "stream_param.txt"
    param_path.write_text(
        'i:So/FLASHBeam/NumberOfHistoriesInRun = 100\n'
        's:Sc/DoseOnCTGrid/OutputFile = "dose_test"\n',
        encoding="utf-8",
    )

    mc.topas_path = str(fake_exe)
    mc._rb_param_mode.setChecked(True)
    mc.parameter_file = str(param_path)
    mc._override_hist_cb.setChecked(False)
    mc._update_labels()
    mc._refresh_run_state()

    r_fd, w_fd = os.pipe()
    r_stream = os.fdopen(r_fd, "r", encoding="utf-8", buffering=1)
    w_stream = os.fdopen(w_fd, "w", encoding="utf-8", buffering=1)

    class _PipeProc:
        pid = 42424

        def __init__(self):
            self.stdout = r_stream
            self.returncode = None
            self._done = False

        def poll(self):
            return 0 if self._done else None

        def wait(self):
            self.returncode = 0
            self._done = True
            return 0

        def kill(self):
            self.returncode = -9
            self._done = True

    pipe_proc = _PipeProc()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pipe_proc)

    mc._on_run_mc()
    _settle(app)
    assert mc._lbl_state_badge.text() == "Running"

    # Stream 600 burst lines + OpenTOPAS multi-threaded history progress mid-run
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

    # Finish remaining lines and close pipe -> process completes with rc = 0
    w_stream.write("G4WT2 > Begin processing for Run: 0, History: 100\n")
    w_stream.close()

    deadline = time.monotonic() + 2.0
    while mc._lbl_state_badge.text() != "Completed" and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert mc._lbl_state_badge.text() == "Completed"
    assert mc._progress_bar.value() == 100
    log_text = mc.console_output.toPlainText()
    assert "Info line 599" in log_text
    assert "Simulation Completed Successfully" in log_text

    # Direct _console_sig emission still works for unit tests and status notices
    mc._console_sig.emit("Direct status check")
    _settle(app)
    assert "Direct status check" in mc.console_output.toPlainText()

    # Non-zero exit transitions state badge to Failed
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


def test_offer_dose_feedback_excludes_uncertainty_and_manual_load(win, tmp_path, monkeypatch):
    w, _app_inst = win
    mc = w.mc_panel
    ct = w.ct_panel
    ct.image = _make_dummy_ct()

    ts = "20261114_091500"
    dose_dcm = tmp_path / f"dose_{ts}_Run_0000.dcm"
    unc_dcm = tmp_path / f"dose_{ts}_Run_0000_Uncertainty.dcm"
    std_dcm = tmp_path / f"dose_{ts}_StdDev.dcm"

    payload = DOSE_SAMPLE.read_bytes() if DOSE_SAMPLE.exists() else b"DICM"
    dose_dcm.write_bytes(payload)
    time.sleep(0.02)
    # Write Uncertainty and StdDev AFTER dose_dcm so they have newer mtimes
    unc_dcm.write_bytes(payload)
    std_dcm.write_bytes(payload)

    loaded_paths: list[str] = []
    monkeypatch.setattr(ct, "_on_load_rtdose_path", lambda p: loaded_paths.append(p))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)

    mc._run_dir = str(tmp_path)
    mc._last_output_ts = ts
    mc._offer_dose_feedback()

    assert loaded_paths == [str(dose_dcm)]
    assert ct.dose_display_combo.currentText() == "Color Wash"

    # Manual "Load Dose Output…" button loads chosen .dcm into CT & DVH
    manual_dcm = tmp_path / "manual_topas_dose.dcm"
    manual_dcm.write_bytes(payload)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *a, **k: (str(manual_dcm), "DICOM (*.dcm)")
    )
    mc._on_load_dose_output()
    assert loaded_paths[-1] == str(manual_dcm)
