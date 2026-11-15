"""Regression tests for deferred spinbox typing on Dose Scale and Dose Normalization."""

from __future__ import annotations

import numpy as np
import pytest

from test_ui_smooth import _app, _settle  # noqa: E402  (sets QT_API + VTK base first)

from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

import session  # noqa: E402
import theme  # noqa: E402
from main_window import MainWindow  # noqa: E402
from panels.ct.dose import DoseMixin  # noqa: E402


@pytest.fixture
def ct_with_spy(tmp_path, monkeypatch):
    """Create an isolated CTViewerPanel with tiny synthetic dose and call spies."""
    monkeypatch.setattr(session, "_CONFIG_FILE", tmp_path / "viewer_config.yaml")
    studies_dir = tmp_path / "studies"
    studies_dir.mkdir(parents=True, exist_ok=True)
    session.set_studies_dir(studies_dir)
    monkeypatch.setattr(
        "panels.monte_carlo.MonteCarloPanel._CFG_PATH", tmp_path / "mc_config.json"
    )

    scale_calls: list[float] = []
    rebuild_calls: list[int] = []
    orig_on_scale = DoseMixin._on_dose_scale_changed
    orig_rebuild = DoseMixin._rebuild_dose_vtk

    def _spy_on_scale(self, value):
        scale_calls.append(float(value))
        return orig_on_scale(self, value)

    def _spy_rebuild(self):
        rebuild_calls.append(1)
        return orig_rebuild(self)

    monkeypatch.setattr(DoseMixin, "_on_dose_scale_changed", _spy_on_scale)
    monkeypatch.setattr(DoseMixin, "_rebuild_dose_vtk", _spy_rebuild)

    app = _app()
    orig_theme = theme.current_mode()

    win = MainWindow()
    win.show()
    ct = win.ct_panel
    ct.open_section("dose")
    _settle(app, 3)

    # Tiny 8x8x8 synthetic dose grid so _rebuild_dose_vtk runs real logic instantly
    ct._dose_raw = np.full((8, 8, 8), 0.02, dtype=np.float32)
    ct._dose_dims = (8, 8, 8)
    ct._dose_spacing = (1.0, 1.0, 1.0)
    ct._dose_origin_lps = (0.0, 0.0, 0.0)
    ct._rebuild_dose_vtk()

    scale_calls.clear()
    rebuild_calls.clear()

    yield app, win, ct, scale_calls, rebuild_calls

    ct.cleanup()
    win.close()
    theme.apply_theme(app, orig_theme)
    QSettings("FLASH_TPS", "CTViewer").setValue("theme_mode", orig_theme)
    _settle(app, 2)


def test_dose_scale_spin_defers_typing_and_commits_once_on_idle(ct_with_spy):
    """(a) Zero rebuilds while typing '125.5'; (b) auto-commits once after idle window."""
    _app_inst, _win, ct, scale_calls, rebuild_calls = ct_with_spy
    spin = ct.dose_scale_spin
    le = spin.lineEdit()
    assert le is not None
    assert spin.keyboardTracking() is False
    assert spin._typing_idle_timer.isSingleShot() is True
    assert spin._typing_idle_timer.interval() == 550

    le.setFocus()
    le.selectAll()
    QTest.keyClicks(le, "125.5")

    # (a) Zero _on_dose_scale_changed / _rebuild_dose_vtk calls during character entry
    assert scale_calls == []
    assert rebuild_calls == []
    assert spin.value() == pytest.approx(1.0)
    assert spin._typing_idle_timer.isActive() is True

    # (b) Waiting past the 550 ms idle window commits 125.5 and rebuilds exactly once
    QTest.qWait(620)
    assert spin._typing_idle_timer.isActive() is False
    assert spin.value() == pytest.approx(125.5)
    assert len(scale_calls) == 1
    assert scale_calls[0] == pytest.approx(125.5)
    assert len(rebuild_calls) == 1
    assert ct._applied_dose_scale == pytest.approx(125.5)

    # Subsequent Enter after idle-commit must not double-fire
    QTest.keyClick(le, Qt.Key_Return)
    assert len(scale_calls) == 1
    assert len(rebuild_calls) == 1


def test_dose_scale_spin_trailing_dot_and_return_commit(ct_with_spy):
    """(c) Trailing dot '42.' does not snap mid-entry; Return commits immediately (0 ms)."""
    _app_inst, _win, ct, scale_calls, rebuild_calls = ct_with_spy
    spin = ct.dose_scale_spin
    le = spin.lineEdit()

    le.setFocus()
    le.selectAll()
    QTest.keyClicks(le, "42.")
    assert scale_calls == []
    assert rebuild_calls == []

    # Even after the full idle window elapses, incomplete '42.' must NOT snap to 42.000
    QTest.qWait(620)
    assert scale_calls == []
    assert rebuild_calls == []
    assert spin.cleanText().strip() == "42."
    assert spin.value() == pytest.approx(1.0)

    # Re-type '42.' so the idle timer is actively running, then press Return -> 0 ms commit
    le.selectAll()
    QTest.keyClicks(le, "42.")
    assert spin._typing_idle_timer.isActive() is True
    assert scale_calls == []

    QTest.keyClick(le, Qt.Key_Return)
    assert spin._typing_idle_timer.isActive() is False
    assert spin.value() == pytest.approx(42.0)
    assert len(scale_calls) == 1
    assert scale_calls[0] == pytest.approx(42.0)
    assert len(rebuild_calls) == 1

    # Also verify an 11-char scale like '7830733.856' fires 0 times mid-typing, 1 time on idle
    scale_calls.clear()
    rebuild_calls.clear()
    spin._typing_idle_timer.setInterval(60)
    le.selectAll()
    QTest.keyClicks(le, "7830733.856")
    assert scale_calls == []
    assert rebuild_calls == []
    QTest.qWait(110)
    assert spin.value() == pytest.approx(7830733.856)
    assert len(scale_calls) == 1
    assert len(rebuild_calls) == 1


def test_dose_scale_spin_programmatic_set_value_is_synchronous(ct_with_spy):
    """(d) Programmatic setValue(3.5) updates and emits synchronously with zero wait."""
    _app_inst, _win, ct, scale_calls, rebuild_calls = ct_with_spy
    spin = ct.dose_scale_spin

    spin.setValue(3.5)
    assert spin.value() == pytest.approx(3.5)
    assert len(scale_calls) == 1
    assert scale_calls[0] == pytest.approx(3.5)
    assert len(rebuild_calls) == 1
    assert spin._typing_idle_timer.isActive() is False


def test_normalization_spinboxes_defer_typing_and_flush_on_normalize(ct_with_spy):
    """Normalization spinboxes defer per-digit valueChanged and flush cleanly on Normalize."""
    _app_inst, _win, ct, _scale_calls, _rebuild_calls = ct_with_spy

    for spin in (
        ct.prescription_dose_spin,
        ct.ref_target_spin,
        ct.ref_point_radius_spin,
    ):
        assert spin.keyboardTracking() is False
        assert spin._typing_idle_timer.isSingleShot() is True
        assert spin._typing_idle_timer.interval() == 550
        spin._typing_idle_timer.setInterval(60)

    rx_events: list[float] = []
    tgt_events: list[float] = []
    rad_events: list[float] = []
    ct.prescription_dose_spin.valueChanged.connect(rx_events.append)
    ct.ref_target_spin.valueChanged.connect(tgt_events.append)
    ct.ref_point_radius_spin.valueChanged.connect(rad_events.append)

    for spin, typed, want, bucket in (
        (ct.prescription_dose_spin, "12.5", 12.5, rx_events),
        (ct.ref_target_spin, "95.5", 95.5, tgt_events),
        (ct.ref_point_radius_spin, "0.45", 0.45, rad_events),
    ):
        le = spin.lineEdit()
        le.setFocus()
        le.selectAll()
        QTest.keyClicks(le, typed)
        assert bucket == []
        QTest.qWait(110)
        assert len(bucket) == 1
        assert bucket[0] == pytest.approx(want)
        assert spin.value() == pytest.approx(want)

    # Clicking Normalize immediately after typing Rx (before idle timeout) still flushes Rx
    ct.ref_anchor_combo.setCurrentIndex(0)  # Click point
    ct.ref_point_world = (3.0, 3.0, 3.0)
    ct._compute_ref_point_voxel()
    ct.ref_target_spin.setValue(100.0)
    ct.prescription_dose_spin._typing_idle_timer.setInterval(550)
    rx_le = ct.prescription_dose_spin.lineEdit()
    rx_le.setFocus()
    rx_le.selectAll()
    QTest.keyClicks(rx_le, "8.0")
    assert ct.prescription_dose_spin._typing_idle_timer.isActive() is True

    ct._update_ref_point_dose(interactive=False)
    assert ct.prescription_dose == pytest.approx(8.0)
    assert ct.dose_scale_spin.value() == pytest.approx(8.0 / 0.02)
