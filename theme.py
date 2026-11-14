"""FLASH TPS — application-wide blue theme with day / night modes.

Call :func:`apply_theme` on the QApplication right after it is created;
:func:`toggle_theme` flips between night (dark) and day (light). The chosen
mode persists via QSettings. Panels that need inline styles should call
:func:`current_colors` for the active palette.
"""

from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QPalette

# ── Palettes ────────────────────────────────────────────────────────────────
DARK = {
    "bg":          "#0f141d",   # window background
    "bg_alt":      "#131a26",   # inputs / lists / toolbar
    "card":        "#161d29",   # group-box / section body
    "card_hi":     "#1a2332",   # section header / hover surfaces
    "border":      "#263143",   # subtle border
    "border_hi":   "#2e3b52",   # input border
    "accent":      "#2f6fed",   # primary blue
    "accent_hi":   "#3b82f6",   # hover blue
    "accent_soft": "#6ea8ff",   # blue text / links / titles
    "text":        "#dfe6f1",
    "muted":       "#8b98ad",
    "disabled":    "#5d6b80",
    "ready":       "#4ade80",   # green — step complete / tab ready
    "warn":        "#f59e0b",
    # surfaces used by the QSS
    "btn":         "#1d2735",
    "btn_hover":   "#243247",
    "btn_pressed": "#1a2436",
    "primary_pressed": "#285fd0",
    "sel":         "#24324a",
    "scroll":      "#2a3547",
    "header_on":   "#1d2b44",
    "title":       "#eaf1fc",
}

LIGHT = {
    "bg":          "#f2f5fa",
    "bg_alt":      "#ffffff",
    "card":        "#ffffff",
    "card_hi":     "#e7eefa",
    "border":      "#d4dcea",
    "border_hi":   "#bfcbdf",
    "accent":      "#2f6fed",
    "accent_hi":   "#3b82f6",
    "accent_soft": "#2456b3",
    "text":        "#1c2534",
    "muted":       "#64748b",
    "disabled":    "#9aa7ba",
    "ready":       "#16a34a",
    "warn":        "#b45309",
    "btn":         "#e9eef7",
    "btn_hover":   "#dbe6f7",
    "btn_pressed": "#cdd9ee",
    "primary_pressed": "#285fd0",
    "sel":         "#d6e3fa",
    "scroll":      "#c2cddf",
    "header_on":   "#dce7fa",
    "title":       "#13223f",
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


def _qss(c):
    return f"""
/* ── Base ─────────────────────────────────────────────────────────────── */
QMainWindow, QDialog {{
    background: {c['bg']};
}}
QWidget {{
    color: {c['text']};
    font-size: 13px;
}}
QLabel {{
    background: transparent;
}}
QLabel#appTitle {{
    color: {c['title']};
    letter-spacing: 1px;
}}
QLabel#appSubtitle {{
    color: {c['accent_soft']};
    font-size: 13px;
    letter-spacing: 3px;
    font-weight: 600;
}}
QLabel#mutedLabel {{
    color: {c['muted']};
    font-size: 11px;
}}
QToolTip {{
    background: {c['card_hi']};
    color: {c['text']};
    border: 1px solid {c['border_hi']};
    padding: 4px 6px;
}}
QStatusBar {{
    background: {c['bg']};
    color: {c['muted']};
    border-top: 1px solid {c['border']};
}}
QMenuBar {{
    background: {c['bg']};
}}
QMenuBar::item:selected {{
    background: {c['card_hi']};
}}
QMenu {{
    background: {c['card']};
    border: 1px solid {c['border_hi']};
}}
QMenu::item {{
    padding: 4px 24px 4px 12px;
}}
QMenu::item:selected {{
    background: {c['accent']};
    color: white;
}}

/* ── Tabs ─────────────────────────────────────────────────────────────── */
QTabWidget::pane {{
    border: none;
    border-top: 1px solid {c['border']};
}}
QTabWidget::tab-bar {{
    alignment: center;
}}
QTabBar::tab {{
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 7px 20px;
    margin: 0 3px;
    font-weight: 600;
    font-size: 13px;
}}
QTabBar::tab:hover:!selected {{
    background: {c['card_hi']};
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}}
QTabBar::tab:selected {{
    background: {c['card_hi']};
    border-bottom: 2px solid {c['accent_hi']};
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}}

/* ── Buttons ──────────────────────────────────────────────────────────── */
QPushButton {{
    background: {c['btn']};
    border: 1px solid {c['border_hi']};
    border-radius: 6px;
    padding: 5px 12px;
    min-height: 18px;
}}
QPushButton:hover {{
    background: {c['btn_hover']};
    border-color: {c['accent_hi']};
}}
QPushButton:pressed {{
    background: {c['btn_pressed']};
}}
QPushButton:checked {{
    background: {c['accent']};
    border-color: {c['accent_hi']};
    color: white;
}}
QPushButton:disabled {{
    color: {c['disabled']};
    background: {c['card']};
    border-color: {c['border']};
}}
QPushButton#primaryButton {{
    background: {c['accent']};
    border: 1px solid {c['accent']};
    color: white;
    font-weight: 600;
}}
QPushButton#primaryButton:hover {{
    background: {c['accent_hi']};
    border-color: {c['accent_hi']};
}}
QPushButton#primaryButton:pressed {{
    background: {c['primary_pressed']};
}}

/* ── Day / night toggle (tab-strip corner widget) ─────────────────────── */
QToolButton#themeToggle {{
    background: {c['card_hi']};
    border: 1px solid {c['border_hi']};
    border-radius: 12px;
    padding: 4px 12px;
    margin: 2px 10px 4px 10px;
    color: {c['accent_soft']};
    font-weight: 600;
}}
QToolButton#themeToggle:hover {{
    background: {c['header_on']};
    border-color: {c['accent_hi']};
}}
QToolButton#themeToggle:pressed {{
    background: {c['btn_pressed']};
}}

/* ── Collapsible sidebar sections ─────────────────────────────────────── */
QToolButton#sectionHeader {{
    background: {c['card_hi']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 6px 10px;
    font-weight: 600;
    color: {c['accent_soft']};
    text-align: left;
}}
QToolButton#sectionHeader:hover {{
    border-color: {c['accent_hi']};
}}
QToolButton#sectionHeader:checked {{
    background: {c['header_on']};
    color: {c['accent_soft']};
    border-bottom-left-radius: 0;
    border-bottom-right-radius: 0;
}}
QWidget#sectionBody {{
    background: {c['card']};
    border: 1px solid {c['border']};
    border-top: none;
    border-bottom-left-radius: 6px;
    border-bottom-right-radius: 6px;
}}

/* ── Group boxes (cards) ──────────────────────────────────────────────── */
QGroupBox {{
    background: {c['card']};
    border: 1px solid {c['border']};
    border-radius: 10px;
    margin-top: 14px;
    padding: 12px 12px 12px 12px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: {c['accent_soft']};
}}

/* ── Inputs ───────────────────────────────────────────────────────────── */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background: {c['bg_alt']};
    border: 1px solid {c['border_hi']};
    border-radius: 5px;
    padding: 3px 6px;
    selection-background-color: {c['accent']};
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
    border-color: {c['accent_hi']};
}}
QComboBox QAbstractItemView {{
    background: {c['card']};
    border: 1px solid {c['border_hi']};
    selection-background-color: {c['accent']};
    selection-color: white;
}}

/* ── Sliders ──────────────────────────────────────────────────────────── */
QSlider {{
    background: transparent;
    min-height: 20px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {c['border']};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {c['accent_hi']};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: {c['accent_hi']};
}}
QSlider::handle:horizontal:hover {{
    background: {c['accent']};
}}
QSlider::sub-page:horizontal:disabled {{
    background: {c['border']};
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
    border-radius: 4px;
    background: {c['bg_alt']};
}}
QCheckBox::indicator:checked {{
    background: {c['accent']};
    border-color: {c['accent_hi']};
}}
QRadioButton::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {c['border_hi']};
    border-radius: 8px;
    background: {c['bg_alt']};
}}
QRadioButton::indicator:checked {{
    background: {c['accent']};
    border: 3px solid {c['bg_alt']};
    outline: 1px solid {c['accent_hi']};
}}

/* ── Lists / tables ───────────────────────────────────────────────────── */
QListWidget {{
    background: {c['bg']};
    border: 1px solid {c['border_hi']};
    border-radius: 6px;
    outline: none;
}}
QListWidget::item {{
    padding: 3px 6px;
    border-radius: 4px;
}}
QListWidget::item:hover {{
    background: {c['card_hi']};
}}
QListWidget::item:selected {{
    background: {c['sel']};
    color: {c['text']};
}}
QTableWidget, QTableView {{
    background: {c['bg']};
    gridline-color: {c['border']};
    border: 1px solid {c['border']};
    border-radius: 6px;
}}
QHeaderView::section {{
    background: {c['card']};
    border: none;
    border-bottom: 1px solid {c['border']};
    padding: 4px 6px;
    font-weight: 600;
}}

/* ── Scroll areas / bars ──────────────────────────────────────────────── */
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {c['scroll']};
    border-radius: 5px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: {c['accent_hi']};
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {c['scroll']};
    border-radius: 5px;
    min-width: 24px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {c['accent_hi']};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}

/* ── Misc ─────────────────────────────────────────────────────────────── */
QSplitter::handle {{
    background: {c['border']};
}}
QSplitter::handle:horizontal {{
    width: 6px;
    margin: 0;
    image: none;
}}
QSplitter::handle:vertical {{
    height: 6px;
}}
QSplitter::handle:hover, QSplitter::handle:pressed {{
    background: {c['accent_hi']};
}}
QProgressBar {{
    background: {c['bg_alt']};
    border: 1px solid {c['border']};
    border-radius: 5px;
    text-align: center;
}}
QProgressBar::chunk {{
    background: {c['accent']};
    border-radius: 4px;
}}
QPlainTextEdit, QTextEdit {{
    background: {c['bg']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    selection-background-color: {c['accent']};
}}
"""


def apply_theme(app, mode=None):
    """Apply the FLASH TPS blue theme (``"dark"`` or ``"light"``).

    ``mode=None`` restores the last mode saved in QSettings (default dark).
    """
    if mode is None:
        settings = QSettings(_SETTINGS_ORG, _SETTINGS_APP)
        mode = settings.value("theme_mode", "dark")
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
    """Flip day ↔ night, persist the choice, and return the new mode."""
    new_mode = "light" if _state["mode"] == "dark" else "dark"
    apply_theme(app, new_mode)
    QSettings(_SETTINGS_ORG, _SETTINGS_APP).setValue("theme_mode", new_mode)
    return new_mode
