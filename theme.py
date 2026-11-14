"""FLASH TPS — minimalist clinical theme with dark and light modes.

Call :func:`apply_theme` on the QApplication right after creation;
:func:`toggle_theme` switches between dark and light modes and persists the
choice via QSettings. Panels and plots can read :func:`current_colors` or call
:func:`style_mpl` to style Matplotlib figures cleanly.
"""

from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QPalette

# ── Palettes ────────────────────────────────────────────────────────────────
DARK = {
    "bg":              "#0f1115",
    "bg_alt":          "#15181e",
    "card":            "#171a21",
    "card_hi":         "#1e222b",
    "border":          "#262b36",
    "border_hi":       "#323846",
    "accent":          "#3b82f6",
    "accent_hi":       "#60a5fa",
    "accent_soft":     "#60a5fa",
    "text":            "#e6e9ef",
    "muted":           "#8a92a0",
    "disabled":        "#555c68",
    "ready":           "#34d399",
    "warn":            "#f59e0b",
    "btn":             "#1c2029",
    "btn_hover":       "#242934",
    "btn_pressed":     "#161920",
    "primary_pressed": "#2563eb",
    "sel":             "#222938",
    "scroll":          "#2e3442",
    "header_on":       "#1b1f28",
    "title":           "#f1f3f7",
}

LIGHT = {
    "bg":              "#f7f8fa",
    "bg_alt":          "#ffffff",
    "card":            "#ffffff",
    "card_hi":         "#f0f2f6",
    "border":          "#e2e6ee",
    "border_hi":       "#cfd5e2",
    "accent":          "#2563eb",
    "accent_hi":       "#3b82f6",
    "accent_soft":     "#2563eb",
    "text":            "#171a21",
    "muted":           "#636c7a",
    "disabled":        "#9ba3b0",
    "ready":           "#16a34a",
    "warn":            "#b45309",
    "btn":             "#f2f4f8",
    "btn_hover":       "#e8ecf2",
    "btn_pressed":     "#dfe4ec",
    "primary_pressed": "#1d4ed8",
    "sel":             "#e6effd",
    "scroll":          "#c8cfd9",
    "header_on":       "#ecedf2",
    "title":           "#111318",
}

# Backward-compat alias (dark palette).
COLORS = DARK

_SETTINGS_ORG = "FLASH TPS"
_SETTINGS_APP = "FLASH TPS"
_state = {"mode": "dark"}


def current_mode():
    return _state["mode"]


def current_colors():
    return LIGHT if _state["mode"] == "light" else DARK


def _rgba(hex_color, alpha):
    col = QColor(hex_color)
    return f"rgba({col.red()}, {col.green()}, {col.blue()}, {alpha})"


def _qss(c):
    ready_tint = _rgba(c["ready"], 0.12)
    accent_tint = _rgba(c["accent"], 0.14)
    muted_tint = _rgba(c["muted"], 0.10)

    return f"""
/* ── Base ─────────────────────────────────────────────────────────────── */
QMainWindow, QDialog {{
    background: {c['bg']};
}}
QWidget {{
    color: {c['text']};
    font-family: "Arial", "Helvetica Neue", "Helvetica", sans-serif;
    font-size: 13px;
}}
QLabel {{
    background: transparent;
}}
QLabel#appTitle {{
    color: {c['title']};
}}
QLabel#appSubtitle {{
    color: {c['muted']};
    font-size: 12px;
    font-weight: 500;
}}
QLabel#mutedLabel {{
    color: {c['muted']};
    font-size: 11px;
}}
QLabel#fieldLabel {{
    color: {c['muted']};
    font-weight: 500;
}}
QLabel#columnHeader {{
    color: {c['muted']};
    font-size: 12px;
    font-weight: 600;
    padding: 0 4px 2px 4px;
}}
QLabel#statusReady {{
    color: {c['ready']};
    font-weight: 600;
}}
QLabel#statusEmpty {{
    color: {c['muted']};
}}
QLabel#stepDone {{
    background: {ready_tint};
    color: {c['ready']};
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 500;
}}
QLabel#stepActive {{
    background: {accent_tint};
    color: {c['accent_soft']};
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
}}
QLabel#stepPending {{
    background: {muted_tint};
    color: {c['muted']};
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 500;
}}
QFrame#separator, QFrame[frameShape="4"] {{
    background: {c['border']};
    border: none;
    max-height: 1px;
}}
QToolTip {{
    background: {c['card_hi']};
    color: {c['text']};
    border: 1px solid {c['border_hi']};
    border-radius: 4px;
    padding: 4px 8px;
}}
QStatusBar {{
    background: {c['bg']};
    color: {c['muted']};
    border-top: 1px solid {c['border']};
    font-size: 12px;
}}
QMenuBar {{
    background: {c['bg']};
}}
QMenuBar::item {{
    padding: 4px 8px;
    border-radius: 4px;
}}
QMenuBar::item:selected {{
    background: {c['card_hi']};
}}
QMenu {{
    background: {c['card']};
    border: 1px solid {c['border_hi']};
    padding: 4px;
}}
QMenu::item {{
    padding: 5px 24px 5px 12px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background: {c['accent']};
    color: #ffffff;
}}
QMenu::separator {{
    height: 1px;
    background: {c['border']};
    margin: 4px 6px;
}}
QToolBar {{
    background: {c['bg']};
    border: none;
    border-top: 1px solid {c['border']};
    spacing: 4px;
    padding: 2px 4px;
}}

/* ── Tabs ─────────────────────────────────────────────────────────────── */
QTabWidget::pane {{
    border: none;
    border-top: 1px solid {c['border']};
    background: {c['bg']};
}}
QTabWidget::tab-bar {{
    alignment: center;
}}
QTabBar::tab {{
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 7px 18px;
    margin: 0 2px;
    font-weight: 500;
    font-size: 13px;
}}
QTabBar::tab:hover:!selected {{
    background: transparent;
    border-bottom: 2px solid {c['border_hi']};
}}
QTabBar::tab:selected {{
    background: transparent;
    border-bottom: 2px solid {c['accent']};
}}

/* ── Buttons ──────────────────────────────────────────────────────────── */
QPushButton {{
    background: {c['btn']};
    border: 1px solid {c['border_hi']};
    border-radius: 5px;
    padding: 4px 12px;
    min-height: 18px;
}}
QPushButton:hover {{
    background: {c['btn_hover']};
    border-color: {c['border_hi']};
}}
QPushButton:pressed {{
    background: {c['btn_pressed']};
}}
QPushButton:checked {{
    background: {c['accent']};
    border-color: {c['accent']};
    color: #ffffff;
}}
QPushButton:disabled {{
    color: {c['disabled']};
    background: {c['card']};
    border-color: {c['border']};
}}
QPushButton#primaryButton {{
    background: {c['accent']};
    border: 1px solid {c['accent']};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton#primaryButton:hover {{
    background: {c['accent_hi']};
    border-color: {c['accent_hi']};
}}
QPushButton#primaryButton:pressed {{
    background: {c['primary_pressed']};
    border-color: {c['primary_pressed']};
}}
QPushButton#primaryButton:disabled {{
    color: {c['disabled']};
    background: {c['card']};
    border-color: {c['border']};
}}
QPushButton#compactButton {{
    padding: 4px 0px;
}}
QPushButton#recentItem {{
    background: transparent;
    border: none;
    border-radius: 4px;
    padding: 3px 6px;
    min-height: 16px;
    text-align: left;
    color: {c['text']};
}}
QPushButton#recentItem:hover {{
    background: {c['card_hi']};
    color: {c['accent_soft']};
}}

/* ── Corner theme toggle ──────────────────────────────────────────────── */
QToolButton#themeToggle {{
    background: transparent;
    border: 1px solid {c['border']};
    border-radius: 5px;
    padding: 3px 10px;
    margin: 2px 10px 4px 10px;
    color: {c['muted']};
    font-size: 12px;
    font-weight: 500;
}}
QToolButton#themeToggle:hover {{
    background: {c['card_hi']};
    border-color: {c['border_hi']};
    color: {c['text']};
}}
QToolButton#themeToggle:pressed {{
    background: {c['btn_pressed']};
}}

/* ── Collapsible sidebar sections ─────────────────────────────────────── */
QToolButton#sectionHeader {{
    background: {c['card']};
    border: 1px solid {c['border']};
    border-radius: 5px;
    padding: 5px 10px;
    font-weight: 600;
    color: {c['text']};
    text-align: left;
}}
QToolButton#sectionHeader:hover {{
    background: {c['card_hi']};
    border-color: {c['border_hi']};
}}
QToolButton#sectionHeader:checked {{
    background: {c['header_on']};
    color: {c['text']};
    border-color: {c['border']};
    border-bottom-left-radius: 0;
    border-bottom-right-radius: 0;
}}
QWidget#sectionBody {{
    background: {c['card']};
    border: 1px solid {c['border']};
    border-top: none;
    border-bottom-left-radius: 5px;
    border-bottom-right-radius: 5px;
}}

/* ── Group boxes ──────────────────────────────────────────────────────── */
QGroupBox {{
    background: {c['card']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    margin-top: 22px;
    padding: 8px 10px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 2px;
    top: 2px;
    padding: 0;
    color: {c['muted']};
    font-size: 12px;
    font-weight: 600;
}}

/* ── Inputs ───────────────────────────────────────────────────────────── */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background: {c['bg_alt']};
    border: 1px solid {c['border_hi']};
    border-radius: 4px;
    padding: 3px 6px;
    min-height: 18px;
    selection-background-color: {c['accent']};
    selection-color: #ffffff;
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
    border-color: {c['accent']};
}}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {{
    color: {c['disabled']};
    background: {c['card']};
    border-color: {c['border']};
}}
QComboBox QAbstractItemView {{
    background: {c['card']};
    border: 1px solid {c['border_hi']};
    selection-background-color: {c['accent']};
    selection-color: #ffffff;
}}

/* ── Sliders ──────────────────────────────────────────────────────────── */
QSlider {{
    background: transparent;
    min-height: 18px;
}}
QSlider::groove:horizontal {{
    height: 3px;
    background: {c['border_hi']};
    border-radius: 1px;
}}
QSlider::sub-page:horizontal {{
    background: {c['accent']};
    border-radius: 1px;
}}
QSlider::handle:horizontal {{
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 6px;
    background: {c['accent']};
}}
QSlider::handle:horizontal:hover {{
    background: {c['accent_hi']};
}}
QSlider::sub-page:horizontal:disabled {{
    background: {c['border']};
}}
QSlider::handle:horizontal:disabled {{
    background: {c['disabled']};
}}

/* ── Checkboxes / radios ──────────────────────────────────────────────── */
QCheckBox, QRadioButton {{
    spacing: 6px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {c['border_hi']};
    border-radius: 3px;
    background: {c['bg_alt']};
}}
QCheckBox::indicator:checked {{
    background: {c['accent']};
    border-color: {c['accent']};
}}
QRadioButton::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {c['border_hi']};
    border-radius: 7px;
    background: {c['bg_alt']};
}}
QRadioButton::indicator:checked {{
    background: {c['accent']};
    border: 3px solid {c['bg_alt']};
}}

/* ── Lists / tables ───────────────────────────────────────────────────── */
QListWidget {{
    background: {c['bg_alt']};
    border: 1px solid {c['border']};
    border-radius: 5px;
    outline: none;
}}
QListWidget::item {{
    padding: 3px 6px;
    border-radius: 3px;
}}
QListWidget::item:hover {{
    background: {c['card_hi']};
}}
QListWidget::item:selected {{
    background: {c['sel']};
    color: {c['text']};
}}
QTableWidget, QTableView {{
    background: {c['card']};
    alternate-background-color: {c['bg_alt']};
    gridline-color: {c['border']};
    border: 1px solid {c['border']};
    border-radius: 5px;
    selection-background-color: {c['sel']};
    selection-color: {c['text']};
    outline: none;
}}
QTableCornerButton::section {{
    background: {c['bg_alt']};
    border: none;
    border-bottom: 1px solid {c['border']};
}}
QHeaderView::section {{
    background: {c['bg_alt']};
    color: {c['muted']};
    border: none;
    border-bottom: 1px solid {c['border']};
    border-right: 1px solid {c['border']};
    padding: 4px 6px;
    font-size: 12px;
    font-weight: 600;
}}

/* ── Scroll areas / bars ──────────────────────────────────────────────── */
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {c['scroll']};
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: {c['muted']};
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 6px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {c['scroll']};
    border-radius: 3px;
    min-width: 24px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {c['muted']};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}

/* ── Splitters / progress / text ──────────────────────────────────────── */
QSplitter::handle {{
    background: {c['border']};
    image: none;
}}
QSplitter::handle:horizontal {{
    width: 5px;
    margin: 0 2px;
}}
QSplitter::handle:vertical {{
    height: 5px;
    margin: 2px 0;
}}
QSplitter::handle:hover, QSplitter::handle:pressed {{
    background: {c['accent']};
}}
QProgressBar {{
    background: {c['bg_alt']};
    border: 1px solid {c['border']};
    border-radius: 4px;
    text-align: center;
}}
QProgressBar::chunk {{
    background: {c['accent']};
    border-radius: 3px;
}}
QPlainTextEdit, QTextEdit {{
    background: {c['bg_alt']};
    border: 1px solid {c['border']};
    border-radius: 5px;
    font-family: "SF Mono", "Menlo", "Monaco", "Consolas", monospace;
    selection-background-color: {c['accent']};
    selection-color: #ffffff;
}}
"""


_CLINICAL_SANS = ["Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"]


def style_mpl(fig, axes=None, grid=True):
    """Style a Matplotlib Figure and Axes using the active clinical palette."""
    import matplotlib as mpl

    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = list(_CLINICAL_SANS)
    mpl.rcParams["axes.unicode_minus"] = True

    c = current_colors()
    fig.patch.set_facecolor(c["bg"])

    if axes is None:
        ax_list = list(fig.axes)
    elif hasattr(axes, "spines"):
        ax_list = [axes]
    elif hasattr(axes, "flat"):
        ax_list = list(axes.flat)
    else:
        ax_list = list(axes)

    for ax in ax_list:
        ax.set_facecolor(c["card"])
        for side, spine in ax.spines.items():
            if side in ("top", "right"):
                spine.set_visible(False)
            else:
                spine.set_visible(True)
                spine.set_color(c["border_hi"])
                spine.set_linewidth(0.8)
        ax.tick_params(colors=c["muted"], which="both")
        ax.xaxis.label.set_color(c["text"])
        ax.yaxis.label.set_color(c["text"])
        ax.title.set_color(c["text"])
        for lbl in (
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
            ax.xaxis.label,
            ax.yaxis.label,
            ax.title,
        ):
            lbl.set_fontfamily(_CLINICAL_SANS)
        if grid:
            ax.grid(True, color=c["border"], linewidth=0.6, alpha=0.7)
        leg = ax.get_legend()
        if leg is not None:
            frame = leg.get_frame()
            frame.set_facecolor(c["card_hi"])
            frame.set_edgecolor(c["border"])
            for txt in leg.get_texts():
                txt.set_color(c["text"])
                txt.set_fontfamily(_CLINICAL_SANS)
    return c


def apply_theme(app, mode=None):
    """Apply the FLASH TPS clinical theme (``"dark"`` or ``"light"``)."""
    if mode is None:
        mode = QSettings(_SETTINGS_ORG, _SETTINGS_APP).value("theme_mode", "dark")
    if mode not in ("dark", "light"):
        mode = "dark"
    _state["mode"] = mode

    app.setStyle("Fusion")

    c = current_colors()
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(c["bg"]))
    pal.setColor(QPalette.WindowText, QColor(c["text"]))
    pal.setColor(QPalette.Base, QColor(c["bg_alt"]))
    pal.setColor(QPalette.AlternateBase, QColor(c["card"]))
    pal.setColor(QPalette.Text, QColor(c["text"]))
    pal.setColor(QPalette.Button, QColor(c["btn"]))
    pal.setColor(QPalette.ButtonText, QColor(c["text"]))
    pal.setColor(QPalette.BrightText, QColor("#ffffff"))
    pal.setColor(QPalette.Highlight, QColor(c["accent"]))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ToolTipBase, QColor(c["card_hi"]))
    pal.setColor(QPalette.ToolTipText, QColor(c["text"]))
    pal.setColor(QPalette.Link, QColor(c["accent_soft"]))
    pal.setColor(QPalette.PlaceholderText, QColor(c["disabled"]))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor(c["disabled"]))
    app.setPalette(pal)
    app.setStyleSheet(_qss(c))


def toggle_theme(app):
    """Switch between dark and light mode, persist, and return the new mode."""
    new_mode = "light" if _state["mode"] == "dark" else "dark"
    apply_theme(app, new_mode)
    QSettings(_SETTINGS_ORG, _SETTINGS_APP).setValue("theme_mode", new_mode)
    return new_mode
