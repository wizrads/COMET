"""UI regressions: tab bar stays centered, CT views redraw when shown.

1. The tab bar used to be centered by hand only on resize, so Qt's own
   re-layout (tab switch, "CT" -> "✓ CT" relabel, first show) snapped it back
   to the left and it visibly jumped.
2. A CT loaded while the CT tab is hidden is rendered into a tiny (200x60)
   frame; without a redraw on show, that frame is stretched across the panel.

Needs PySide6 + VTK and a display (macOS). Run directly
(``python tests/test_ui_smooth.py``) or under pytest.
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ["QT_API"] = "pyside6"

import vtkmodules.qt  # noqa: E402

vtkmodules.qt.QVTKRWIBase = "QOpenGLWidget"

from PySide6.QtWidgets import QApplication  # noqa: E402

from main_window import MainWindow  # noqa: E402
from theme import apply_theme  # noqa: E402

CT_PATH = os.path.join(REPO, "data", "MousePhantomCT")


def _app():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    return app


def _settle(app, n=5):
    for _ in range(n):
        app.processEvents()


def _bar_center_offset(w):
    """Pixels between the tab bar's center and the tab strip's center
    (excluding the corner widget)."""
    bar = w.tabs.tabBar()
    corner = w.tabs.cornerWidget()
    avail = w.tabs.width() - (corner.width() if corner else 0)
    return abs((bar.x() + bar.width() / 2) - avail / 2)


def test_tab_bar_stays_centered():
    app = _app()
    w = MainWindow()
    w.show()
    _settle(app)
    offsets = {"shown": _bar_center_offset(w)}
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        _settle(app)
        offsets[f"tab{i}"] = _bar_center_offset(w)
    w.tabs.setTabText(1, "✓ CT")   # what a CT load does
    _settle(app)
    offsets["relabel"] = _bar_center_offset(w)
    w.close()
    # Allow for the corner widget making exact centering impossible.
    tol = (w.tabs.cornerWidget().width() if w.tabs.cornerWidget() else 0) / 2 + 2
    bad = {k: v for k, v in offsets.items() if v > tol}
    assert not bad, f"tab bar off-center (px): {bad}"


def test_ct_views_redraw_when_tab_shown():
    app = _app()
    w = MainWindow()
    w.show()
    w.ct_panel.vtk_widget.Initialize()
    _settle(app)
    w.tabs.setCurrentIndex(0)                 # load while CT tab is hidden
    _settle(app)
    tmp_dir = None
    if os.path.isdir(CT_PATH):
        w.ct_panel._load_path(CT_PATH)
    else:
        import tempfile
        import SimpleITK as sitk

        tmp_dir = tempfile.TemporaryDirectory()
        synth_ct = os.path.join(tmp_dir.name, "synth_ct.nii.gz")
        sitk.WriteImage(sitk.Image([16, 16, 8], sitk.sitkInt16), synth_ct)
        w.ct_panel._load_path(synth_ct)
    _settle(app)

    rw = w.ct_panel.render_window
    vw = w.ct_panel.vtk_widget
    sizes = []                      # render-window size at every render
    tag = rw.AddObserver("EndEvent", lambda *_: sizes.append(tuple(rw.GetSize())))
    try:
        w.tabs.setCurrentIndex(w.tabs.indexOf(w.ct_panel))
        _settle(app, 10)
        dpr = vw.devicePixelRatioF()
        expected = (round(vw.width() * dpr), round(vw.height() * dpr))
    finally:
        rw.RemoveObserver(tag)
    w.ct_panel.cleanup()
    w.close()
    if tmp_dir is not None:
        tmp_dir.cleanup()
    assert sizes, "CT views were not redrawn when the CT tab became visible"
    assert sizes[-1] == expected, (
        f"last redraw at {sizes[-1]}, but the visible view is {expected}: "
        f"a stale small frame is being stretched (all renders: {sizes})"
    )


if __name__ == "__main__":
    test_tab_bar_stays_centered()
    test_ct_views_redraw_when_tab_shown()
    print("ok")
