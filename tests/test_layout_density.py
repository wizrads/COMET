"""Layout density: no letter-spacing; Home boxes hug their content."""

from test_ui_smooth import _app, _settle  # also sets up QT_API / QVTKRWIBase

from PySide6.QtWidgets import QVBoxLayout, QWidget

import theme
from main_window import MainWindow
from panels.base import BasePanel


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
    w.close()


def _sections(n, group):
    _app()
    host = QWidget()
    lay = QVBoxLayout(host)
    return host, [BasePanel._collapsible_section(f"S{i}", lay, group=group) for i in range(n)]


def test_accordion_one_open():
    host, secs = _sections(3, [])
    for b, _ in secs:
        b._section_btn.setChecked(True)
        assert [x[0]._section_btn.isChecked() for x in secs].count(True) == 1
    secs[1][0]._section_btn.setChecked(True)
    assert secs[0][0].isHidden() and secs[2][0].isHidden() and not secs[1][0].isHidden()


def test_no_group_independent():
    host, secs = _sections(2, None)
    for b, _ in secs:
        b._section_btn.setChecked(True)
    assert all(b._section_btn.isChecked() and not b.isHidden() for b, _ in secs)


def test_sidebar_density():
    host, ((_, layout),) = _sections(1, None)
    m = layout.contentsMargins()
    assert (m.left(), m.top(), m.right(), m.bottom()) == (6, 4, 6, 6)
    assert layout.spacing() == 4
