"""Tests for minimalist dark clinical theme and style_mpl."""

from matplotlib.figure import Figure
from test_ui_smooth import _app, _settle  # sets QT_API / QVTKRWIBase

import theme
from main_window import MainWindow
from panels.ai import AIPanel


EXPECTED_KEYS = {
    "bg", "bg_alt", "card", "card_hi", "border", "border_hi",
    "accent", "accent_hi", "accent_soft", "text", "muted", "disabled",
    "ready", "warn", "btn", "btn_hover", "btn_pressed", "primary_pressed",
    "sel", "scroll", "header_on", "title",
}


def test_palette_keys_and_surfaces():
    assert EXPECTED_KEYS.issubset(theme.DARK.keys())
    assert not hasattr(theme, "LIGHT")
    assert not hasattr(theme, "toggle_theme")
    assert theme.COLORS is theme.DARK
    assert theme.current_colors() is theme.DARK
    assert theme.DARK["bg"] == "#0f1115"
    qss = theme._qss(theme.DARK)
    assert "letter-spacing" not in qss
    assert "sans-serif" not in qss.lower()
    assert "qlineargradient" not in qss
    assert "border-top-color" not in qss
    assert "themeToggle" not in qss
    assert "QToolButton#sectionHeader" in qss
    assert "QSplitter::handle" in qss
    assert "QPushButton#primaryButton" in qss
    assert "QFrame#ctToolbar QPushButton" in qss
    assert "QWidget#homeActionBar QPushButton" in qss


def test_style_mpl_dark():
    app = _app()
    theme.apply_theme(app)
    c = theme.current_colors()
    fig = Figure(figsize=(4, 3))
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], label="PTV")
    ax.legend()

    returned = theme.style_mpl(fig)
    assert returned == c
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert ax.spines["bottom"].get_visible()
    assert ax.xaxis.label.get_color() == c["text"]
    assert ax.title.get_color() == c["text"]

    # Explicit single-axes call with grid disabled
    fig2 = Figure(figsize=(3, 2))
    ax2 = fig2.add_subplot(111)
    theme.style_mpl(fig2, axes=ax2, grid=False)
    assert not ax2.spines["top"].get_visible()


def test_dark_only_main_window_has_no_theme_toggle():
    app = _app()
    theme.apply_theme(app)
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    try:
        assert not hasattr(w, "theme_button")
        assert not hasattr(w, "_on_toggle_theme")
        view_labels = [a.text().replace("&", "").strip() for a in w._view_menu.actions() if not a.isSeparator()]
        assert "Switch Theme" not in view_labels
        for box in (w.home_panel._recent_box, w.home_panel._status_box):
            assert box.height() <= box.sizeHint().height() + 4
    finally:
        w.ct_panel.cleanup()
        w.close()


def test_home_and_ai_use_qss_without_inline_stylesheets():
    app = _app()
    w = MainWindow()
    w.show()
    _settle(app)
    try:
        hp = w.home_panel
        for lbl in (hp._ct_status, hp._struct_status, hp._ptv_status, hp._dose_status):
            assert lbl.styleSheet() == ""
        for _key, _text, chip in hp._step_chips:
            assert chip.styleSheet() == ""
            assert chip.objectName() in ("stepDone", "stepActive", "stepPending")
        for btns in hp._recent_btn_lists.values():
            for btn in btns:
                assert btn.styleSheet() == ""

        hp.update_stepper({"ct": True, "ptv": False})
        assert hp._step_chips[0][2].objectName() == "stepDone"
        assert hp._step_chips[1][2].objectName() == "stepActive"
        assert hp._step_chips[2][2].objectName() == "stepPending"

        ai = AIPanel(w)
        for child in ai.findChildren(type(hp._ct_status)):
            assert child.styleSheet() == ""

        assert w.ct_panel._sidebar_splitter.handleWidth() <= 5
    finally:
        w.close()


def test_compact_top_bar_and_modern_buttons():
    app = _app()
    theme.apply_theme(app)
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    try:
        assert w.centralWidget().layout().contentsMargins().top() <= 2
        assert w.ct_panel._ct_toolbar.objectName() == "ctToolbar"
        assert w.ct_panel._ct_toolbar.styleSheet() == ""
        assert w.mc_panel._btn_run.objectName() == "primaryButton"
        assert w.cc_panel.btn_extract.objectName() == "primaryButton"
        assert w.dvh_panel._btn_compute_drvh.objectName() == "primaryButton"

        assert w.tabs.tabBar().height() <= 32

        w.navigate_to("home")
        _settle(app)
        for btn in w.home_panel._action_btns:
            assert btn.width() < 260
            assert btn.sizeHint().width() <= btn.width() + 2

        w.navigate_to("ct")
        _settle(app)
        assert w.ct_panel._ct_toolbar.height() <= 30
    finally:
        w.ct_panel.cleanup()
        w.close()
