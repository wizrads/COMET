"""Layout density: no letter-spacing; Home boxes hug their content."""

from test_ui_smooth import _app, _settle  # also sets up QT_API / QVTKRWIBase

import theme
from main_window import MainWindow


def test_no_letter_spacing():
    assert all("letter-spacing" not in theme._qss(c) for c in (theme.DARK, theme.LIGHT))


def test_home_boxes_fit_content():
    app = _app()
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    for box in (w.home_panel._recent_box, w.home_panel._status_box):
        assert box.height() <= box.sizeHint().height() + 4
