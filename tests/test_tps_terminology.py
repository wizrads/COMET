"""Clinical TPS terminology, typography, visual QA, and 300 px sidebar fit tests.

Covers all five application tabs (``Home``, ``CT``, ``Collimator``,
``Monte Carlo``, ``DVH``), menus, and legacy study-restore aliases.
"""

import os
import re

import matplotlib as mpl
from matplotlib.figure import Figure
import pytest

from test_ui_smooth import CT_PATH, REPO, _app, _settle  # sets QT_API / VTK base first

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QLabel,
    QPushButton,
    QRadioButton,
    QToolButton,
)

import theme
from main_window import MainWindow
from panels.base import SIDEBAR_DEFAULT_WIDTH, set_sidebar_width, sidebar_width

SEG_PATH = os.path.join(REPO, "data", "testContours.nii.gz")
DOSE_PATH = os.path.join(REPO, "data", "dose_20260504_155516.dcm")

FORBIDDEN_UI_SUBSTRINGS = (
    "RTStruct",
    "RT Structs",
    "RTSTRUCT",
    "RTDose",
    "NIfTI Seg",
    "Color wash",
    "...",
    "->",
    "→",
    "(cc)",
)


@pytest.fixture(scope="module")
def main_win():
    app = _app()
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    _settle(app)
    yield w, app
    w.ct_panel.cleanup()
    w.close()


def _strip_accel(text: str) -> str:
    return text.replace("&", "").strip()


def test_clinical_sans_serif_typography():
    qss = theme._qss(theme.DARK)
    assert '"Arial"' in qss
    assert "letter-spacing" not in qss

    fig = Figure()
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], label="PTV")
    ax.set_title("Dose Volume Histogram")
    ax.set_xlabel("Dose (Gy)")
    ax.set_ylabel("Volume (%)")
    ax.legend()
    theme.style_mpl(fig, ax)

    assert mpl.rcParams["font.family"] == ["sans-serif"] or mpl.rcParams["font.family"] == "sans-serif"
    assert mpl.rcParams["font.sans-serif"][0] == "Arial"
    assert ax.xaxis.label.get_fontfamily()[0] == "Arial"
    assert ax.title.get_fontfamily()[0] == "Arial"


def test_tabs_and_menus_use_standard_tps_names(main_win):
    w, _ = main_win
    tab_labels = [
        w.tabs.tabText(i).removeprefix("✓ ").strip()
        for i in range(w.tabs.count())
    ]
    assert tab_labels == ["Home", "CT", "Collimator", "Monte Carlo", "DVH", "Segmentation"]
    assert w.cc_panel.title == "Collimator"
    assert w.mc_panel.title == "Monte Carlo"
    assert w.dvh_panel.title == "DVH"

    nav_labels = [_strip_accel(a.text()) for a in w._nav_menu.actions() if not a.isSeparator()]
    assert nav_labels == ["Home", "CT", "Collimator", "Monte Carlo", "DVH", "Segmentation"]

    file_labels = [_strip_accel(a.text()) for a in w._file_menu.actions() if not a.isSeparator()]
    for expected in (
        "Load CT…",
        "Load Structure Set…",
        "Load Segmentation…",
        "Load RT Dose…",
        "Export CT (NIfTI)…",
        "Export CT (DICOM)…",
        "Open Study…",
        "Save Study",
        "Save Study As…",
    ):
        assert expected in file_labels


def test_section_headers_have_no_numeric_prefixes(main_win):
    w, _ = main_win
    numeric_prefix = re.compile(r"^\d+\s*[·.]")

    ct_titles = [b._section_btn.text()[1:].strip() for b in w.ct_panel.sections.values()]
    assert ct_titles == ["Data", "View", "Structures", "Dose", "More"]

    more_titles = [
        btn.text()[1:].strip()
        for btn in w.ct_panel.sections["more"].findChildren(QToolButton, "sectionHeader")
    ]
    assert more_titles == ["RCF Film Overlay", "Trim Contours", "Orientation", "Export"]

    cc_titles = [
        btn.text()[1:].strip()
        for btn in w.cc_panel.findChildren(QToolButton, "sectionHeader")
    ]
    assert cc_titles == ["Target (PTV)", "Aperture", "Central Axis (CAX)", "Export"]

    mc_titles = [
        btn.text()[1:].strip()
        for btn in w.mc_panel.findChildren(QToolButton, "sectionHeader")
    ]
    assert mc_titles == [
        "Beam Source",
        "Phase Space",
        "Aperture",
        "Patient Alignment",
        "Geometry Preview",
        "Simulation",
    ]

    dvh_titles = [
        btn.text()[1:].strip()
        for btn in w.dvh_panel.findChildren(QToolButton, "sectionHeader")
    ]
    assert dvh_titles == ["Structures", "Display", "Dose Rate (DRVH)", "Export"]

    for title in ct_titles + more_titles + cc_titles + mc_titles + dvh_titles:
        assert not numeric_prefix.match(title), f"Numeric prefix remaining in {title!r}"


def test_owned_widgets_have_consistent_terminology_and_ellipsis(main_win):
    w, _ = main_win
    texts: list[tuple[str, str]] = []

    menus = [w._file_menu, w._view_menu, w._nav_menu]
    if getattr(w, "_extensions_menu", None) is not None:
        menus.append(w._extensions_menu)
    for menu in menus:
        for act in menu.actions():
            if not act.isSeparator():
                texts.append((f"Menu:{_strip_accel(act.text())}", _strip_accel(act.text())))
                if act.toolTip():
                    texts.append((f"MenuTip:{_strip_accel(act.text())}", act.toolTip()))

    panels_to_check = [
        ("home", w.home_panel),
        ("ct", w.ct_panel),
        ("cc", w.cc_panel),
        ("mc", w.mc_panel),
        ("dvh", w.dvh_panel),
        *list(getattr(w, "extension_panels", {}).items()),
    ]
    for panel_name, panel in panels_to_check:
        for cls in (QPushButton, QLabel, QCheckBox, QRadioButton, QGroupBox):
            for widget in panel.findChildren(cls):
                raw = widget.title() if isinstance(widget, QGroupBox) else widget.text()
                t = raw.strip()
                if t:
                    texts.append((f"{panel_name}:{cls.__name__}:{widget.objectName()}", t))
                tip = widget.toolTip().strip()
                if tip:
                    texts.append((f"{panel_name}:{cls.__name__}:tip", tip))
        for combo in panel.findChildren(QComboBox):
            for idx in range(combo.count()):
                texts.append((f"{panel_name}:Combo:{combo.objectName()}", combo.itemText(idx)))

    for origin, text in texts:
        for bad in FORBIDDEN_UI_SUBSTRINGS:
            assert bad not in text, f"Forbidden substring {bad!r} in {origin}: {text!r}"
        assert not re.search(r"\bcc\b", text), f"Non-ICRU 'cc' unit in {origin}: {text!r}"

    # Immediate actions must NOT carry dialog ellipsis; dialog openers MUST carry '…'
    ct_btns = {b.text(): b for b in w.ct_panel.findChildren(QPushButton)}
    mc_btns = {b.text(): b for b in w.mc_panel.findChildren(QPushButton)}
    home_btns = {b.text(): b for b in w.home_panel.findChildren(QPushButton)}

    for dialog_btn in (
        "Load CT…",
        "Load Structure Set…",
        "Load Segmentation…",
        "Load RT Dose…",
        "Export CT (NIfTI)…",
        "Export CT (DICOM)…",
        "Load Film Image…",
        "Export Mask (NIfTI)…",
        "Export Structure Set…",
    ):
        assert dialog_btn in ct_btns

    for immediate_btn in (
        "Reset Window/Level",
        "Toggle Rulers (mm)",
        "Undo",
        "Clear Slice",
        "Interpolate Slices",
        "Normalize",
        "Pin to Current Slice",
        "Go to Film Slice",
        "Reset",
        "Clear",
        "Apply Offset",
    ):
        assert immediate_btn in ct_btns

    assert "Run Simulation" in mc_btns and "Stop" in mc_btns
    assert "Load Phase Space…" in mc_btns and "Load Aperture…" in mc_btns
    assert "Save Study" in home_btns and "Open Study…" in home_btns

    cc_btns = {b.text(): b for b in w.cc_panel.findChildren(QPushButton)}
    dvh_btns = {b.text(): b for b in w.dvh_panel.findChildren(QPushButton)}
    assert "Update BEV" in cc_btns and "Send to Monte Carlo" in cc_btns
    assert "Export Aperture (.ap)…" in cc_btns
    assert "Refresh" in dvh_btns and "Compute DRVH" in dvh_btns
    assert "Export CSV…" in dvh_btns and "Export PDF…" in dvh_btns and "Export DRVH CSV…" in dvh_btns
    if "bio" in getattr(w, "extension_panels", {}):
        bio_btns = {b.text(): b for b in w.extension_panels["bio"].findChildren(QPushButton)}
        assert "Recompute" in bio_btns and "Export CSV\u2026" in bio_btns


def test_sidebar_buttons_and_labels_fit_at_300px(main_win):
    w, app = main_win
    prev_width = sidebar_width()
    set_sidebar_width(SIDEBAR_DEFAULT_WIDTH)
    try:
        # Check CT tab toolbar zoom buttons & sidebar buttons/labels
        w.navigate_to("ct")
        _settle(app)

        zoom_btns = [
            b for b in w.ct_panel.findChildren(QPushButton)
            if b.objectName() == "compactButton"
        ]
        assert len(zoom_btns) == 2
        for zb in zoom_btns:
            glyph_w = zb.fontMetrics().horizontalAdvance(zb.text())
            assert zb.width() >= glyph_w + 8, f"Zoom button {zb.text()!r} too narrow ({zb.width()} px)"

        for key, body in w.ct_panel.sections.items():
            w.ct_panel.open_section(key)
            if key == "more":
                for sub in body.findChildren(QToolButton, "sectionHeader"):
                    sub.setChecked(True)
            _settle(app)
            for btn in body.findChildren(QPushButton):
                if btn.isVisible():
                    assert btn.width() <= SIDEBAR_DEFAULT_WIDTH, (
                        f"CT button {btn.text()!r} exceeds {SIDEBAR_DEFAULT_WIDTH} px ({btn.width()})"
                    )
                    assert btn.sizeHint().width() <= btn.width() + 2, (
                        f"CT button {btn.text()!r} clips: hint={btn.sizeHint().width()} > width={btn.width()}"
                    )
            for lbl in body.findChildren(QLabel):
                if lbl.isVisible() and lbl.minimumWidth() == 80 and lbl.maximumWidth() == 80:
                    text_w = lbl.fontMetrics().horizontalAdvance(lbl.text())
                    assert text_w <= 80, f"80 px row label {lbl.text()!r} overflows ({text_w} px)"

        # Check Monte Carlo tab 300 px sidebar buttons in both beam modes
        w.navigate_to("mc")
        _settle(app)
        for sec in w.mc_panel.findChildren(QToolButton, "sectionHeader"):
            sec.setChecked(True)
        for rb in w.mc_panel.findChildren(QRadioButton):
            rb.setChecked(True)
            _settle(app)
            for btn in w.mc_panel.findChildren(QPushButton):
                if btn.isVisible() and btn not in (w.mc_panel._btn_run, w.mc_panel._btn_stop):
                    assert btn.width() <= SIDEBAR_DEFAULT_WIDTH, (
                        f"MC button {btn.text()!r} exceeds {SIDEBAR_DEFAULT_WIDTH} px ({btn.width()})"
                    )
                    assert btn.sizeHint().width() <= btn.width() + 2, (
                        f"MC button {btn.text()!r} clips: hint={btn.sizeHint().width()} > width={btn.width()}"
                    )

        # Check Collimator, DVH, and Segmentation tab 300 px sidebar buttons
        for tab_key, panel in (("cc", w.cc_panel), ("dvh", w.dvh_panel), ("seg", w.extension_panels["seg"])):
            w.navigate_to(tab_key)
            _settle(app)
            for sec in panel.findChildren(QToolButton, "sectionHeader"):
                sec.setChecked(True)
            _settle(app)
            for btn in panel.findChildren(QPushButton):
                if btn.isVisible():
                    assert btn.width() <= SIDEBAR_DEFAULT_WIDTH, (
                        f"{tab_key} button {btn.text()!r} exceeds {SIDEBAR_DEFAULT_WIDTH} px ({btn.width()})"
                    )
                    assert btn.sizeHint().width() <= btn.width() + 2, (
                        f"{tab_key} button {btn.text()!r} clips: hint={btn.sizeHint().width()} > width={btn.width()}"
                    )
    finally:
        set_sidebar_width(prev_width)


@pytest.mark.skipif(
    not (os.path.isdir(CT_PATH) and os.path.isfile(SEG_PATH) and os.path.isfile(DOSE_PATH)),
    reason="Local MousePhantomCT/testContours/RTDOSE fixtures not present in data/",
)
def test_ruler_titles_disabled_and_isodose_label_tracks_normalization(main_win):
    w, app = main_win
    ct = w.ct_panel
    w.navigate_to("ct")
    ct._load_path(CT_PATH)
    _settle(app)

    # Bug #4 (#32): MPR ruler axes must not show redundant 'mm' titles that collide at corners
    for view_name, v in ct.views.items():
        assert not v["bottom_axis"].GetTitleVisibility(), f"{view_name} bottom ruler title visible"
        assert not v["left_axis"].GetTitleVisibility(), f"{view_name} left ruler title visible"

    # Bug #5 (#32): _isodose_label reflects % of max before normalization, % of Rx after, and Gy/s for dose rate
    ct._on_load_nifti_seg_path(SEG_PATH)
    ct._on_load_rtdose_path(DOSE_PATH)
    _settle(app)

    assert not ct._is_dose_normalized()
    assert ct._isodose_label.text() == "Isodose Levels (% of max)"

    ct.dose_display_combo.setCurrentText("Dose Rate (Isodose)")
    _settle(app)
    assert ct._isodose_label.text() == "Dose Rate Levels (Gy/s)"

    ct.dose_display_combo.setCurrentText("Isodose Lines")
    ct.prescription_dose_spin.setValue(10.0)
    ct.ref_anchor_combo.setCurrentIndex(2)  # Structure DVH stat
    for idx in range(ct.ref_structure_combo.count()):
        if not ct.ref_structure_combo.itemText(idx).startswith("("):
            ct.ref_structure_combo.setCurrentIndex(idx)
            break
    ct.ref_dvh_stat_combo.setCurrentText("Mean")
    ct._update_ref_point_dose(interactive=False)
    _settle(app)

    assert ct._is_dose_normalized()
    assert ct._isodose_label.text() == "Isodose Levels (% of Rx)"


def test_legacy_study_dose_aliases_restore_cleanly(main_win):
    import session

    w, _ = main_win
    ct = w.ct_panel
    if getattr(ct, "_rtdose_path", None) is None:
        if os.path.isdir(CT_PATH) and os.path.isfile(DOSE_PATH):
            ct._load_path(CT_PATH)
            ct._on_load_rtdose_path(DOSE_PATH)
        else:
            pytest.skip("Local MousePhantomCT/RTDOSE fixtures not present in data/")

    session._apply_dose_state(
        ct,
        {
            "display": "Color wash",
            "isodose_body": "(none)",
        },
    )
    assert ct.dose_display_combo.currentText() == "Color Wash"
    assert ct.isodose_body_combo.currentText() == "(None)"

    session._apply_dose_state(ct, {"display": "Isodose contours"})
    assert ct.dose_display_combo.currentText() == "Isodose Lines"

    session._apply_dose_state(ct, {"display": "Dose Rate – Wash"})
    assert ct.dose_display_combo.currentText() == "Dose Rate (Wash)"

    session._apply_normalization_state(ct, {"structure": "(none)", "normalized": False})
    assert ct.ref_structure_combo.currentText() == "(None)"
