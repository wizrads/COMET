"""Tests for minimalist clinical theme, style_mpl, and shell theme notifications."""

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
    assert set(theme.DARK.keys()) == set(theme.LIGHT.keys())
    assert theme.COLORS is theme.DARK
    assert theme.DARK["bg"] == "#0f1115"
    assert theme.LIGHT["bg"] == "#f7f8fa"
    for c in (theme.DARK, theme.LIGHT):
        qss = theme._qss(c)
        assert "letter-spacing" not in qss
        assert "QToolButton#sectionHeader" in qss
        assert "QSplitter::handle" in qss


def test_style_mpl_dark_and_light():
    app = _app()
    orig = theme.current_mode()
    try:
        for mode in ("dark", "light"):
            theme.apply_theme(app, mode)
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
    finally:
        theme.apply_theme(app, orig)


def test_theme_toggle_clean_labels_and_panel_hooks():
    app = _app()
    orig = theme.current_mode()
    theme.apply_theme(app, "dark")
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    try:
        assert w.theme_button.text() == "Light"

        called = []
        for name in ("ct_panel", "cc_panel", "mc_panel", "dvh_panel"):
            panel = getattr(w, name)
            setattr(panel, "on_theme_changed", lambda n=name: called.append(n))

        w._on_toggle_theme()
        _settle(app)
        assert theme.current_mode() == "light"
        assert w.theme_button.text() == "Dark"
        assert set(called) == {"ct_panel", "cc_panel", "mc_panel", "dvh_panel"}

        for box in (w.home_panel._recent_box, w.home_panel._status_box):
            assert box.height() <= box.sizeHint().height() + 4
    finally:
        theme.apply_theme(app, orig)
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
