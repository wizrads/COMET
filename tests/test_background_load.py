"""Loads run their read step off the UI thread (run_off_ui) behind a busy strip.

Callers still see a synchronous call, a second load is refused while one is
running, a failed read leaves the UI usable, and study restore still works.
"""

import os
import time

import numpy as np
import pytest

from test_ui_smooth import REPO, _app, _settle  # noqa: E402  (sets up Qt/VTK)

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import session  # noqa: E402
import utils  # noqa: E402
from main_window import MainWindow  # noqa: E402
from panels.ct.background import run_off_ui  # noqa: E402

DATA = os.path.join(REPO, "data")
CT = os.path.join(DATA, "MousePhantomCT")
SEG = os.path.join(DATA, "testContours.nii.gz")
DOSE = os.path.join(DATA, "dose_20260504_155516.dcm")


def _window():
    app = _app()
    w = MainWindow()
    return app, w, w.ct_panel


def _close(w):
    w.ct_panel.cleanup()
    w.close()


def test_run_off_ui_returns_and_pumps_events():
    app = _app()
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(20)
    assert run_off_ui(lambda: (time.sleep(0.3), 42)[1]) == 42
    timer.stop()
    assert len(ticks) >= 3


def test_run_off_ui_reraises():
    _app()

    def boom():
        raise ValueError("x")

    with pytest.raises(ValueError, match="x"):
        run_off_ui(boom)


def test_run_off_ui_fast_worker():
    app = _app()
    hung = []
    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(lambda: (hung.append(1), app.exit()))
    watchdog.start(5000)
    for i in range(50):
        assert run_off_ui(lambda i=i: i) == i
    watchdog.stop()
    assert not hung


def test_readers_make_no_vtk():
    arr, spacing, origin, F, G, N = out = utils.read_dicom_arrays(CT)
    assert not any("vtk" in type(v).__module__.lower() for v in out)
    assert isinstance(arr, np.ndarray)
    img, F0, G0, N0 = utils.read_dicom_to_vtk(CT)
    assert img.GetDimensions() == (arr.shape[2], arr.shape[1], arr.shape[0])
    assert img.GetSpacing() == pytest.approx(spacing)
    assert img.GetOrigin() == pytest.approx(origin)
    assert (F, G, N) == (F0, G0, N0)


def test_dicom_load_identical():
    app, w, ct = _window()
    ct._load_path(CT)
    img, F, G, N = utils.read_dicom_to_vtk(CT)
    assert ct.image.GetDimensions() == img.GetDimensions()
    assert ct.image.GetSpacing() == img.GetSpacing()
    assert ct.image.GetOrigin() == img.GetOrigin()
    assert (list(ct.F), list(ct.G), list(ct.N)) == (list(F), list(G), list(N))
    assert not ct.busy and ct._busy_strip.isHidden()
    _close(w)


def test_second_load_refused_while_busy(monkeypatch):
    app, w, ct = _window()
    w.show()
    real = utils.read_dicom_arrays
    monkeypatch.setattr(utils, "read_dicom_arrays",
                        lambda p: (time.sleep(0.6), real(p))[1])
    home = w.home_panel
    seen = {}

    def mid_load():
        recents = [b for bs in home._recent_btn_lists.values() for b in bs]
        seen["busy"] = ct.busy and not ct._busy_strip.isHidden()
        seen["enabled"] = [b for b in ct._load_buttons + recents + home._action_btns
                           if b.isEnabled()]
        seen["actions"] = [a.text() for a in w._load_actions if a.isEnabled()]
        before = (ct.image, ct.dose_image, dict(ct.structures), ct.rcf_image_path)
        seen["returns"] = [
            ct._load_path(CT),
            ct._on_load_rtdose_path(DOSE),
            ct._on_load_rtstruct_path(DOSE),
            ct._on_load_nifti_seg_path(SEG),
            ct._on_load_rcf_image_path(SEG),
        ]
        seen["same"] = before == (ct.image, ct.dose_image, dict(ct.structures),
                                  ct.rcf_image_path)

    QTimer.singleShot(200, mid_load)
    ct._load_path(CT)
    assert seen["busy"]
    assert seen["enabled"] == []
    assert seen["actions"] == []
    assert seen["returns"] == [None] * 5
    assert seen["same"]
    assert not ct.busy and ct._busy_strip.isHidden()
    assert all(b.isEnabled() for b in ct._load_buttons + home._action_btns)
    _close(w)


def test_failed_read_restores_ui(tmp_path):
    app, w, ct = _window()
    w.show()
    seen = []

    def close_dialog():   # a real modal error box: record what is under it
        box = QApplication.activeModalWidget()
        seen.append((type(box).__name__, QApplication.overrideCursor(),
                     ct.busy, ct._busy_strip.isHidden()))
        box.done(0)

    QTimer.singleShot(300, close_dialog)
    ct._on_load_rtdose_path("/nonexistent.dcm")
    assert seen == [("QMessageBox", None, False, True)]
    assert QApplication.overrideCursor() is None
    assert w.statusBar().currentMessage() != "Loading dose…"
    assert not ct.busy and ct._busy_strip.isHidden()
    assert all(b.isEnabled() for b in ct._load_buttons)

    ct._load_path(CT)
    image, views = ct.image, dict(ct.views)
    with pytest.raises(FileNotFoundError):
        ct._load_path(str(tmp_path))
    assert not ct.busy
    assert ct.image is image and ct.views == views
    _close(w)


def test_study_restore_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(session, "get_studies_dir", lambda: tmp_path)
    film = QImage(40, 30, QImage.Format_RGB32)
    film.fill(QColor("red"))
    film_path = str(tmp_path / "film.png")
    assert film.save(film_path)

    app, w, ct = _window()
    ct._load_path(CT)
    ct._on_load_nifti_seg_path(SEG)
    ct._on_load_rtdose_path(DOSE)
    ct._on_load_rcf_image_path(film_path)
    _settle(app)
    ct.slice_coronal.setValue(ct.slice_coronal.value() + 10)
    ct._set_rcf_film_depth()
    ct.rcf_offset_x_spin.setValue(3.0)
    first = sorted(ct.structures)[0]
    ct.ref_anchor_combo.setCurrentIndex(2)
    ct.ref_structure_combo.setCurrentText(first)
    ct.ref_dvh_stat_combo.setCurrentText("Mean")
    ct.ref_target_spin.setValue(95.0)
    ct.prescription_dose_spin.setValue(2.0)
    ct._update_ref_point_dose(interactive=False)
    want = (ct.rcf_image_path, ct.rcf_film_coronal_index,
            ct.rcf_actor.GetVisibility(), ct.rcf_offset_x_spin.value(),
            ct.dose_scale_spin.value(), ct._max_dose, sorted(ct.structures))
    path = session.save_study("bg_roundtrip", w)
    _close(w)

    w2 = MainWindow()
    ct2 = w2.ct_panel
    session.load_study(path, w2)
    _settle(app)
    got = (ct2.rcf_image_path, ct2.rcf_film_coronal_index,
           ct2.rcf_actor.GetVisibility(), ct2.rcf_offset_x_spin.value(),
           ct2.dose_scale_spin.value(), ct2._max_dose, sorted(ct2.structures))
    assert got[:4] == want[:4]
    assert got[4] == pytest.approx(want[4], rel=1e-9)
    assert got[5] == pytest.approx(want[5], rel=1e-9)
    assert got[6] == want[6]
    assert not ct2.busy
    _close(w2)
