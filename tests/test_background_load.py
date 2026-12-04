"""Tests for background I/O, non-VTK array readers, busy guard, and study roundtrip."""

import os
import sys
import threading
import time

import numpy as np
import pytest
import vtk
from vtk.util import numpy_support

from _helpers import (
    write_rtdose_dcm,
    write_synthetic_dicom_ct,
    write_synthetic_nifti_seg,
)
from _qt import _app, _settle  # noqa: E402  (sets QT_API / QVTKRWIBase)

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import session  # noqa: E402
import utils  # noqa: E402
from main_window import MainWindow  # noqa: E402
from panels.ct.background import run_off_ui  # noqa: E402


def _make_tiny_study_files(root):
    shape_zyx = (10, 16, 16)
    sp, org = (0.5, 0.5, 1.0), (-4.0, -4.0, 0.0)
    ct_dir = write_synthetic_dicom_ct(root / "synth_ct_dcm", shape_zyx, sp, org)
    seg_arr = np.zeros(shape_zyx, dtype=np.uint8)
    seg_arr[2:8, 3:8, 3:8] = 1
    seg_arr[2:8, 9:14, 9:14] = 2
    seg_path = write_synthetic_nifti_seg(root / "synth_seg.nii.gz", seg_arr, sp, org)
    dose_arr = np.full(shape_zyx, 2.0e-4, dtype=np.float32)
    dose_arr[2:8, 3:8, 3:8] = 5.0e-4
    dose_path = write_rtdose_dcm(root / "synth_dose.dcm", dose_arr, origin_lps=org, spacing_xyz=sp)
    return str(ct_dir), str(seg_path), str(dose_path)


def _contains_vtk_object(obj):
    if isinstance(obj, vtk.vtkObjectBase):
        return True
    if isinstance(obj, (list, tuple)):
        return any(_contains_vtk_object(x) for x in obj)
    if isinstance(obj, dict):
        return any(_contains_vtk_object(v) for v in obj.values())
    return False


def test_run_off_ui_pumps_timers_and_reraises():
    _app()
    ui_tid = threading.get_ident()
    ticks = []
    enough_ticks = threading.Event()

    def _on_tick():
        ticks.append(1)
        if len(ticks) >= 2:
            enough_ticks.set()

    timer = QTimer()
    timer.setTimerType(Qt.PreciseTimer)
    timer.setInterval(10)
    timer.timeout.connect(_on_tick)
    timer.start()
    try:
        def slow_worker(x, scale=1):
            enough_ticks.wait(timeout=2.0)
            return threading.get_ident(), x * scale

        worker_tid, val = run_off_ui(slow_worker, 21, scale=2)
    finally:
        timer.stop()

    assert val == 42
    assert worker_tid != ui_tid
    assert len(ticks) >= 2, f"Qt event loop did not pump timers during run_off_ui ({len(ticks)})"

    # Instant workers must never hang in loop.exec().
    instant = [run_off_ui(lambda v: v + 1, i) for i in range(40)]
    assert instant == list(range(1, 41))

    # Worker exceptions must re-raise on the caller thread.
    def boom():
        raise ValueError("corrupt header")

    with pytest.raises(ValueError, match="corrupt header"):
        run_off_ui(boom)


def test_read_dicom_arrays_zero_vtk_and_matches_vtk_wrapper(tmp_path, monkeypatch):
    ct_path, seg_path, _ = _make_tiny_study_files(tmp_path)
    real_vtk = utils.vtk
    monkeypatch.setattr(utils, "vtk", None)
    dic_out = utils.read_dicom_arrays(ct_path)
    nii_out = utils.read_nifti_arrays(seg_path)
    monkeypatch.setattr(utils, "vtk", real_vtk)

    assert not _contains_vtk_object(dic_out)
    assert not _contains_vtk_object(nii_out)

    arr, spacing, origin, F, G, N = dic_out
    vtk_img, F2, G2, N2 = utils.read_dicom_to_vtk(ct_path)

    assert (F, G, N) == (F2, G2, N2)
    assert vtk_img.GetDimensions() == (arr.shape[2], arr.shape[1], arr.shape[0])
    assert vtk_img.GetSpacing() == pytest.approx(spacing)
    assert vtk_img.GetOrigin() == pytest.approx(origin)
    scalars = numpy_support.vtk_to_numpy(
        vtk_img.GetPointData().GetScalars()
    ).reshape(arr.shape)
    assert np.array_equal(arr, scalars)

    axis = utils.make_ruler_axis()
    assert axis.GetProperty().GetColor() == pytest.approx((0.72, 0.76, 0.82))

    # Adaptive 1-2-5 ruler ticks across zoomed preclinical (<20 mm) and large FOVs.
    left = utils.make_ruler_axis()
    utils.update_rulers(axis, left, (0.0, 3.0, 0.0, 12.0, 0.0, 1.0))
    lo_x, hi_x = axis.GetRange()
    hi_y, lo_y = left.GetRange()
    assert lo_x < hi_x
    assert lo_y < hi_y
    assert axis.GetLabelFormat() == "%.1f"
    assert left.GetLabelFormat() == "%.0f"
    assert 4 <= axis.GetNumberOfLabels() <= 9
    assert 4 <= left.GetNumberOfLabels() <= 9


def test_reentrant_load_refused_and_failed_read_preserves_scene(tmp_path, monkeypatch):
    ct_path, seg_path, dose_path = _make_tiny_study_files(tmp_path)
    app = _app()
    while QApplication.overrideCursor() is not None:
        QApplication.restoreOverrideCursor()

    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a))

    w = MainWindow()
    ct = w.ct_panel
    hook_events = []
    ct._on_busy_changed = lambda b, t: hook_events.append((b, t))

    real_read = utils.read_dicom_arrays
    read_calls = []
    reentrant_results = []
    release_read = threading.Event()

    def delayed_read(path):
        read_calls.append(path)
        release_read.wait(timeout=2.0)
        return real_read(path)

    monkeypatch.setattr(utils, "read_dicom_arrays", delayed_read)

    def attempt_reentrant():
        try:
            reentrant_results.append(ct.busy)
            reentrant_results.append(QApplication.overrideCursor() is not None)
            reentrant_results.append(ct._load_path(ct_path))
            reentrant_results.append(ct._on_load_nifti_seg_path(seg_path))
            reentrant_results.append(ct._on_load_rtdose_path(dose_path))
            reentrant_results.append(ct._on_load_rtstruct_path("ignored.dcm"))
            reentrant_results.append(ct._on_load_rcf_image_path("ignored.png"))
            ct._on_load()
            ct._on_load_nifti_seg()
            ct._on_load_rtdose()
        finally:
            release_read.set()

    QTimer.singleShot(15, attempt_reentrant)
    ct._load_path(ct_path)
    monkeypatch.setattr(utils, "read_dicom_arrays", real_read)
    _settle(app)

    assert read_calls == [ct_path]
    assert reentrant_results == [True, True, None, None, None, None, None]
    assert ct.busy is False
    assert QApplication.overrideCursor() is None
    assert hook_events == [(True, "Loading CT…"), (False, None)]

    # Populate full scene (CT + seg + dose), then verify failed reads keep it intact.
    ct._on_load_nifti_seg_path(seg_path)
    ct._on_load_rtdose_path(dose_path)
    _settle(app)

    prev_image = ct.image
    prev_dims = ct.image.GetDimensions()
    prev_structs = set(ct.structures)
    prev_dose = ct.dose_image
    prev_max_dose = ct._max_dose

    empty_dir = tmp_path / "empty_dicom"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        ct._load_path(str(empty_dir))

    assert ct.busy is False
    assert QApplication.overrideCursor() is None
    assert ct.image is prev_image
    assert ct.image.GetDimensions() == prev_dims
    assert set(ct.structures) == prev_structs
    assert ct.dose_image is prev_dose
    assert ct._max_dose == pytest.approx(prev_max_dose)

    bad_nii = tmp_path / "corrupt.nii.gz"
    bad_nii.write_bytes(b"not a valid nifti")
    ct._on_load_nifti_seg_path(str(bad_nii))

    bad_dose = tmp_path / "corrupt_dose.dcm"
    bad_dose.write_bytes(b"not a valid dicom")
    ct._on_load_rtdose_path(str(bad_dose))

    assert ct.busy is False
    assert QApplication.overrideCursor() is None
    assert set(ct.structures) == prev_structs
    assert ct.dose_image is prev_dose
    assert ct._max_dose == pytest.approx(prev_max_dose)
    assert len(errors) == 2

    # Loading a fresh CT clears _dose_raw and dose grid metadata for DVHPanel.
    assert ct._dose_raw is not None
    ct._load_path(ct_path)
    assert ct._dose_raw is None
    assert ct._dose_dims is None
    assert ct._dose_spacing is None
    assert ct._dose_origin_lps is None
    assert ct._dose_iop is None

    ct.cleanup()
    w.close()


def test_session_save_and_restore_roundtrip(tmp_path, monkeypatch):
    ct_path, seg_path, dose_path = _make_tiny_study_files(tmp_path)
    app = _app()
    monkeypatch.setattr(session, "_CONFIG_FILE", tmp_path / "config.yaml")
    session.set_studies_dir(tmp_path / "studies")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a))

    film_path = tmp_path / "film.png"
    film_img = QImage(48, 36, QImage.Format_RGBA8888)
    film_img.fill(QColor(210, 50, 90, 200))
    assert film_img.save(str(film_path))

    w1 = MainWindow()
    ct1 = w1.ct_panel
    ct1._load_path(ct_path)
    ct1._on_load_nifti_seg_path(seg_path)
    ct1._on_load_rtdose_path(dose_path)
    _settle(app)

    # Toggle the first structure hidden so mixed visibility is tested.
    ct1._on_struct_item_clicked(ct1.struct_list.item(0))
    want_vis = {name: info["visible"] for name, info in ct1.structures.items()}
    assert False in want_vis.values() and True in want_vis.values()

    # Normalize dose via DVH Mean.
    first_struct = sorted(ct1.structures)[0]
    ct1.ref_anchor_combo.setCurrentIndex(2)
    ct1.ref_structure_combo.setCurrentText(first_struct)
    ct1.ref_dvh_stat_combo.setCurrentText("Mean")
    ct1.ref_target_spin.setValue(95.0)
    ct1.prescription_dose_spin.setValue(2.0)
    ct1._update_ref_point_dose(interactive=False)
    want_scale = ct1.dose_scale_spin.value()
    want_max_dose = ct1._max_dose

    # Move Coronal view to slice 6, load RCF film at depth 6, and register it.
    ct1.slice_coronal.setValue(6)
    ct1._on_slice_slider("Coronal", 6)
    ct1._on_load_rcf_image_path(str(film_path))
    ct1.rcf_pixel_size_spin.setValue(0.18)
    ct1.rcf_offset_x_spin.setValue(4.25)
    ct1.rcf_offset_y_spin.setValue(-3.5)
    ct1.rcf_rotation_spin.setValue(12.5)
    ct1.rcf_opacity_slider.setValue(68)
    ct1.rcf_show_cb.setChecked(True)
    _settle(app)

    assert ct1.rcf_film_coronal_index == 6
    assert bool(ct1.rcf_actor.GetVisibility()) is True

    study_path = session.save_study("Roundtrip Study", w1)
    ct1.cleanup()
    w1.close()

    w2 = MainWindow()
    ct2 = w2.ct_panel
    session.load_study(study_path, w2)
    _settle(app, 10)

    assert not warnings, f"Unexpected restore warnings: {warnings}"
    assert ct2._restoring is False
    assert ct2.busy is False
    assert {n: s["visible"] for n, s in ct2.structures.items()} == want_vis
    assert ct2.dose_scale_spin.value() == pytest.approx(want_scale, rel=1e-9)
    assert ct2._max_dose == pytest.approx(want_max_dose, rel=1e-9)

    assert ct2.rcf_film_coronal_index == 6
    assert ct2.slice_coronal.value() == 6
    assert ct2.rcf_pixel_size_spin.value() == pytest.approx(0.18)
    assert ct2.rcf_offset_x_spin.value() == pytest.approx(4.25)
    assert ct2.rcf_offset_y_spin.value() == pytest.approx(-3.5)
    assert ct2.rcf_rotation_spin.value() == pytest.approx(12.5)
    assert ct2.rcf_opacity_slider.value() == 68
    assert ct2.rcf_show_cb.isChecked() is True
    assert bool(ct2.rcf_actor.GetVisibility()) is True

    # Stepping away from film depth hides the film; jumping back shows it again.
    ct2.slice_coronal.setValue(2)
    ct2._on_slice_slider("Coronal", 2)
    assert bool(ct2.rcf_actor.GetVisibility()) is False
    ct2._go_to_rcf_film_depth()
    assert bool(ct2.rcf_actor.GetVisibility()) is True

    ct2.cleanup()
    w2.close()
