"""FLASH TPS — main window shell.

Hosts the tab strip, menu bar, status bar, and the shared
:class:`utils.RecentFilesManager`. Holds references to the six panels
(``home_panel``, ``ct_panel``, ``cc_panel``, ``mc_panel``, ``dvh_panel``,
``ai_panel``) so panels can talk to each other through ``self.app.<panel>``.

Tab navigation flows through :meth:`MainWindow.navigate_to` so panels never
need to know tab indices.
"""

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QMainWindow,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from panels import (
    CollimatorPanel,
    CTViewerPanel,
    DVHPanel,
    HomePanel,
    MonteCarloPanel,
)
from panels.ct_viewer import PRESET_KEYS, WINDOWING_PRESETS
from utils import RecentFilesManager


# ---------------------------------------------------------------------------
# Qt message filter — suppresses noisy macOS Qt warnings
# ---------------------------------------------------------------------------

_PREVIOUS_QT_MESSAGE_HANDLER = None
_SUPPRESSED_QT_WARNINGS = (
    "qt.qpa.drawing: Layer-backing is always enabled.",
    "QPainter::begin: Paint device returned engine == 0, type: 1",
)


def qt_message_filter(mode, context, message):
    if any(fragment in message for fragment in _SUPPRESSED_QT_WARNINGS):
        return
    if _PREVIOUS_QT_MESSAGE_HANDLER is not None:
        _PREVIOUS_QT_MESSAGE_HANDLER(mode, context, message)
        return
    print(message, file=sys.stderr)


def install_qt_message_filter(handler):
    """Stash the previous handler so qt_message_filter can chain to it."""
    global _PREVIOUS_QT_MESSAGE_HANDLER
    _PREVIOUS_QT_MESSAGE_HANDLER = handler



def activate_macos_app():
    """Force the Qt app to the foreground on macOS."""
    try:
        import ctypes
        import ctypes.util

        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_msgSend.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        NSApp = objc.objc_msgSend(
            objc.objc_getClass(b"NSApplication"),
            objc.sel_registerName(b"sharedApplication"),
        )
        objc.objc_msgSend(
            NSApp, objc.sel_registerName(b"activateIgnoringOtherApps:"), True
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Centered tab widget — native QTabWidget look with the bar manually centered
# ---------------------------------------------------------------------------


class CenteredTabs(QTabWidget):
    """Native-styled :class:`QTabWidget` with the tab bar centered."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDocumentMode(False)
        self.tabBar().setExpanding(False)
        self.tabBar().setUsesScrollButtons(False)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._center_tab_bar()

    def tabInserted(self, index):
        super().tabInserted(index)
        self._center_tab_bar()

    def tabRemoved(self, index):
        super().tabRemoved(index)
        self._center_tab_bar()

    def _center_tab_bar(self):
        bar = self.tabBar()
        bar.adjustSize()
        bar_w = bar.sizeHint().width()
        # Keep the centered bar clear of the corner widget (theme toggle).
        corner = self.cornerWidget(Qt.TopRightCorner)
        corner_w = corner.sizeHint().width() if corner is not None else 0
        avail = max(0, self.width() - corner_w)
        x = max(0, (avail - bar_w) // 2)
        bar.move(x, bar.y())


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    """Top-level FLASH TPS window."""

    # Tab order mirrors the FLASH TPS reference UI.
    _TAB_ORDER = ("home", "ct", "cc", "mc", "dvh")

    _NAV_LABELS = {
        "home": "Home",
        "ct":   "CT",
        "cc":   "Collimator",
        "mc":   "Monte Carlo",
        "dvh":  "DVH",
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FLASH TPS")
        self.resize(1400, 900)

        self.recents = RecentFilesManager(max_items=10)
        self._current_study_path = None   # set after save or load; enables quick re-save

        self._build_ui()
        self._build_menubar()
        self.update_workflow_status()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        self.tabs = CenteredTabs()

        # Light / night toggle — lives in the tab strip's top-right corner, so
        # it is visible and clickable from every tab.
        self.theme_button = QToolButton()
        self.theme_button.setObjectName("themeToggle")
        self.theme_button.setAutoRaise(True)
        self.theme_button.setCursor(Qt.PointingHandCursor)
        self.theme_button.setFocusPolicy(Qt.NoFocus)
        self.theme_button.clicked.connect(self._on_toggle_theme)
        self.tabs.setCornerWidget(self.theme_button, Qt.TopRightCorner)
        self._refresh_theme_button()

        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 14, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.tabs)
        self.setCentralWidget(central)

        # CT panel must exist before HomePanel — HomePanel.refresh_status reads ct_panel state.
        self.ct_panel = CTViewerPanel(self)
        self.home_panel = HomePanel(self)
        self.cc_panel = CollimatorPanel(self)
        self.mc_panel = MonteCarloPanel(self)
        self.dvh_panel = DVHPanel(self)

        panels = {
            "home": self.home_panel,
            "ct":   self.ct_panel,
            "cc":   self.cc_panel,
            "mc":   self.mc_panel,
            "dvh":  self.dvh_panel,
        }

        self._tab_index = {}
        for key in self._TAB_ORDER:
            panel = panels[key]
            label = panel.title if hasattr(panel, "title") and panel.title else key.upper()
            self._tab_index[key] = self.tabs.addTab(panel, label)

    def _build_menubar(self):
        mb = self.menuBar()
        ct = self.ct_panel

        file_menu = mb.addMenu("File")

        act = QAction("Open CT…", self)
        act.setShortcut(QKeySequence("Ctrl+L"))
        act.triggered.connect(ct._on_load)
        file_menu.addAction(act)

        file_menu.addSeparator()

        act = QAction("Load NIfTI Seg…", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+N"))
        act.triggered.connect(ct._on_load_nifti_seg)
        file_menu.addAction(act)

        act = QAction("Load RTStruct…", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+R"))
        act.triggered.connect(ct._on_load_rtstruct)
        file_menu.addAction(act)

        act = QAction("Load RTDose…", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+D"))
        act.triggered.connect(ct._on_load_rtdose)
        file_menu.addAction(act)

        file_menu.addSeparator()

        act = QAction("Save NIfTI", self)
        act.setShortcut(QKeySequence("Ctrl+S"))
        act.triggered.connect(ct._on_save_nifti)
        file_menu.addAction(act)

        act = QAction("Save DICOM", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+S"))
        act.triggered.connect(ct._on_save_dicom)
        file_menu.addAction(act)

        file_menu.addSeparator()

        act = QAction("Save Study", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+W"))
        act.triggered.connect(self._on_save_study)
        file_menu.addAction(act)

        act = QAction("Save Study As…", self)
        act.triggered.connect(self._on_save_study_as)
        file_menu.addAction(act)

        act = QAction("Open Study…", self)
        act.setShortcut(QKeySequence("Ctrl+Shift+O"))
        act.triggered.connect(self._on_open_study)
        file_menu.addAction(act)

        act = QAction("Set Studies Folder…", self)
        act.triggered.connect(self._on_set_studies_folder)
        file_menu.addAction(act)

        file_menu.addSeparator()

        act = QAction("Quit", self)
        act.setShortcut(QKeySequence("Ctrl+Q"))
        act.triggered.connect(self.close)
        file_menu.addAction(act)

        view_menu = mb.addMenu("View")
        for key, name in PRESET_KEYS.items():
            wl, ww = WINDOWING_PRESETS[name]
            act = QAction(name, self)
            act.setShortcut(QKeySequence(key))
            act.triggered.connect(
                lambda _checked=False, lvl=wl, w=ww: ct._apply_preset(lvl, w)
            )
            view_menu.addAction(act)

        view_menu.addSeparator()
        act = QAction("Toggle Light / Dark Mode", self)
        act.setShortcut(QKeySequence("Ctrl+D"))
        act.triggered.connect(self._on_toggle_theme)
        view_menu.addAction(act)

        view_menu.addSeparator()
        act = QAction("Reset Windowing", self)
        act.setShortcut(QKeySequence("R"))
        act.triggered.connect(ct._on_reset_windowing)
        view_menu.addAction(act)

        act = QAction("Toggle Rulers", self)
        act.setShortcut(QKeySequence("T"))
        act.triggered.connect(ct._on_toggle_rulers)
        view_menu.addAction(act)

        nav_menu = mb.addMenu("Navigate")
        for shortcut_idx, key in enumerate(self._TAB_ORDER):
            act = QAction(self._NAV_LABELS[key], self)
            act.setShortcut(QKeySequence(f"Ctrl+{shortcut_idx + 1}"))
            act.triggered.connect(
                lambda _checked=False, k=key: self.navigate_to(k)
            )
            nav_menu.addAction(act)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _refresh_theme_button(self):
        """Label the corner toggle with the mode it will switch *to*."""
        btn = getattr(self, "theme_button", None)
        if btn is None:
            return
        import theme

        going_light = theme.current_mode() == "dark"
        btn.setText("☀  Light" if going_light else "☾  Dark")
        btn.setToolTip(
            f"Switch to {'light' if going_light else 'dark'} mode  (Ctrl+D)"
        )

    def _on_toggle_theme(self):
        from PySide6.QtWidgets import QApplication
        import theme

        mode = theme.toggle_theme(QApplication.instance())
        self._refresh_theme_button()
        # Repaint state-dependent inline styles (home status, tab colors).
        self.home_panel.refresh_status()
        self.update_workflow_status()
        self.statusBar().showMessage(
            f"{'Light' if mode == 'light' else 'Dark'} mode"
        )

    def update_workflow_status(self):
        """Turn tab labels green (with a check mark) once each step has the
        data it needs, so the user can see they may proceed.

        Readiness rules (mirrors the planning workflow):
          - CT: a CT volume is loaded
          - Collimator: contours are loaded AND a PTV was chosen in the CT tab
          - Monte Carlo: a BEV aperture has been extracted in the Collimator tab
          - DVH: dose grid and at least one structure are loaded
        """
        if not hasattr(self, "_tab_index"):
            return
        from PySide6.QtGui import QColor

        try:
            import theme
            ready_color = QColor(theme.current_colors()["ready"])
        except Exception:
            ready_color = QColor("#4ade80")

        ct = self.ct_panel
        cc = getattr(self, "cc_panel", None)
        mc = getattr(self, "mc_panel", None)

        has_ct = getattr(ct, "image", None) is not None
        has_dose = getattr(ct, "dose_image", None) is not None
        has_struct = bool(getattr(ct, "structures", {}))
        ptv = getattr(ct, "ptv_name", None)
        has_ptv = bool(ptv) and ptv in getattr(ct, "structures", {})
        has_bev = bool(getattr(cc, "bev_points", None)) and \
            len(cc.bev_points) >= 3
        # The MC step only counts as reached once the aperture was actually
        # pushed across with "Send to Monte Carlo →" in the Collimator tab.
        aperture_sent = bool(getattr(mc, "aperture_sent", False))
        normalized = getattr(ct, "ref_point_anchor_value", None) is not None

        # Central workflow state — Home stepper and panels read this.
        self.workflow_state = {
            "ct":    has_ct,
            "ptv":   has_struct and has_ptv,
            "bev":   has_bev,
            "dose":  has_dose,
            "norm":  has_dose and normalized,
            "dvh":   has_dose and has_struct,
        }

        if not has_struct:
            cc_hint = "Load contours (RTStruct / NIfTI seg) in the CT tab"
        elif not has_ptv:
            cc_hint = "Select a PTV in the CT tab (Contours section)"
        else:
            cc_hint = ""

        readiness = {
            "ct":  (has_ct, "Load a CT volume to complete this step"),
            "cc":  (has_struct and has_ptv, cc_hint),
            "mc":  (aperture_sent,
                    "Send the aperture to Monte Carlo from the Collimator tab"
                    if has_bev else
                    "Extract a BEV aperture in the Collimator tab, then "
                    "click 'Send to Monte Carlo →'"),
            "dvh": (has_dose and has_struct,
                    "Requires dose + structures"
                    if not (has_dose or has_struct) else
                    ("Requires structures" if has_dose else
                     "Requires a dose grid (run Monte Carlo or load RTDose)")),
        }

        bar = self.tabs.tabBar()
        for key, (ok, hint) in readiness.items():
            idx = self._tab_index.get(key)
            if idx is None:
                continue
            label = self._NAV_LABELS.get(key, key.upper())
            if ok:
                self.tabs.setTabText(idx, f"✓ {label}")
                bar.setTabTextColor(idx, ready_color)
                self.tabs.setTabToolTip(idx, "Ready")
            else:
                self.tabs.setTabText(idx, label)
                bar.setTabTextColor(idx, QColor())   # default text color
                self.tabs.setTabToolTip(idx, hint)
        self.tabs._center_tab_bar()

        # Keep the Home stepper in sync (guard: home may not exist yet).
        home = getattr(self, "home_panel", None)
        if home is not None and hasattr(home, "update_stepper"):
            home.update_stepper(self.workflow_state)

    def navigate_to(self, key):
        """Switch to a tab by key (``home`` / ``ct`` / ``cc`` / ``mc`` / ``dvh`` / ``ai``).

        Forces the pending Qt layout / show events to drain before returning
        so callers (e.g. the CT panel's _load_path) can rely on the target
        widget having its final geometry — this avoids the transient
        mis-sized initial render.
        """
        from PySide6.QtWidgets import QApplication

        if key in self._tab_index:
            self.tabs.setCurrentIndex(self._tab_index[key])
            QApplication.processEvents()

    # ------------------------------------------------------------------
    # Study save / open
    # ------------------------------------------------------------------

    def _on_save_study(self):
        """Quick save — overwrites the current study file if one is open,
        otherwise falls through to Save As to pick a title first."""
        from PySide6.QtWidgets import QMessageBox
        import session as _session

        if getattr(self.ct_panel, "image", None) is None:
            QMessageBox.information(self, "Save Study", "Load a CT scan first.")
            return

        if not self._current_study_path:
            self._on_save_study_as()
            return

        from pathlib import Path
        import yaml

        try:
            title = (yaml.safe_load(Path(self._current_study_path).read_text()) or {}).get(
                "title", Path(self._current_study_path).stem
            )
        except Exception:
            title = Path(self._current_study_path).stem
        try:
            out = _session.save_study(title, self)
        except Exception as exc:
            QMessageBox.critical(self, "Save Study", f"Could not save study:\n{exc}")
            return
        self._current_study_path = str(out)
        self.statusBar().showMessage(f"Study saved: {out}")

    def _on_save_study_as(self):
        """Save study with a new title — always prompts."""
        from pathlib import Path
        from PySide6.QtWidgets import QInputDialog, QMessageBox
        import session as _session

        ct = self.ct_panel
        if getattr(ct, "image", None) is None:
            QMessageBox.information(self, "Save Study", "Load a CT scan first.")
            return

        source = getattr(ct, "ct_path", None) or getattr(ct, "dicom_series_path", None)
        default_title = Path(source).name.replace(".nii.gz", "") if source else ""
        title, ok = QInputDialog.getText(self, "Save Study As", "Study title:", text=default_title)
        if not ok or not title.strip():
            return

        try:
            out = _session.save_study(title.strip(), self)
            self._current_study_path = str(out)
            self.setWindowTitle(f"FLASH TPS — {title.strip()}")
            self.statusBar().showMessage(f"Study saved: {out}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Study", f"Could not save study:\n{exc}")

    def _on_open_study(self):
        from PySide6.QtWidgets import QFileDialog
        import session as _session

        studies_dir = str(_session.get_studies_dir())
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Study", studies_dir, "Study files (*.yaml);;All files (*)"
        )
        if not path:
            return
        try:
            _session.load_study(path, self)
            self._current_study_path = path
        except Exception as exc:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Open Study", f"Could not load study:\n{exc}")

    def _on_set_studies_folder(self):
        from PySide6.QtWidgets import QFileDialog
        import session as _session

        current = str(_session.get_studies_dir())
        chosen = QFileDialog.getExistingDirectory(self, "Set Studies Folder", current)
        if not chosen:
            return
        _session.set_studies_dir(chosen)
        self.statusBar().showMessage(f"Studies folder: {chosen}")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def closeEvent(self, event):
        try:
            self.ct_panel.cleanup()
        except Exception:
            pass
        event.accept()
