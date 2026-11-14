"""FLASH TPS — main window shell."""

from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
import yaml

from panels import (
    CollimatorPanel,
    CTViewerPanel,
    DVHPanel,
    HomePanel,
    MonteCarloPanel,
)
from panels.ct_viewer import PRESET_KEYS, WINDOWING_PRESETS
import icons
import session as _session
import theme
from utils import RecentFilesManager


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
    """Bring the Qt application to the foreground on macOS."""
    try:
        import ctypes
        import ctypes.util

        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_msgSend.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        ns_app = objc.objc_msgSend(
            objc.objc_getClass(b"NSApplication"),
            objc.sel_registerName(b"sharedApplication"),
        )
        objc.objc_msgSend(
            ns_app, objc.sel_registerName(b"activateIgnoringOtherApps:"), True
        )
    except Exception:
        pass


class CenteredTabs(QTabWidget):
    """QTabWidget with centered tab strip styled via ``theme._qss``."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDocumentMode(False)
        self.tabBar().setExpanding(False)
        self.tabBar().setUsesScrollButtons(False)


class MainWindow(QMainWindow):
    """Top-level FLASH TPS window."""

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
        self._current_study_path = None

        self._build_ui()
        self._build_menubar()
        self.update_workflow_status()
        icons.apply_window_icons(self)

    def _build_ui(self):
        self.tabs = CenteredTabs()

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
        outer.setContentsMargins(0, 1, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.tabs)
        self.setCentralWidget(central)

        # CT panel must exist before HomePanel because refresh_status reads ct_panel.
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
        self._tab_ready = {}
        for key in self._TAB_ORDER:
            panel = panels[key]
            label = self._NAV_LABELS.get(key) or getattr(panel, "title", None) or key.upper()
            self._tab_index[key] = self.tabs.addTab(panel, label)
        self.tabs.currentChanged.connect(lambda _idx: self._sync_tab_text_colors())

    def _add_action(self, menu, label, slot, shortcut=None):
        act = QAction(label, self)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    def _build_menubar(self):
        mb = self.menuBar()
        ct = self.ct_panel

        self._file_menu = file_menu = mb.addMenu("File")
        a_open_ct = self._add_action(file_menu, "Load CT…", ct._on_load, "Ctrl+L")
        file_menu.addSeparator()
        a_rt = self._add_action(file_menu, "Load Structure Set…", ct._on_load_rtstruct, "Ctrl+Shift+R")
        a_seg = self._add_action(file_menu, "Load Segmentation…", ct._on_load_nifti_seg, "Ctrl+Shift+N")
        a_dose = self._add_action(file_menu, "Load RT Dose…", ct._on_load_rtdose, "Ctrl+Shift+D")
        file_menu.addSeparator()
        self._add_action(file_menu, "Export CT (NIfTI)…", ct._on_save_nifti, "Ctrl+S")
        self._add_action(file_menu, "Export CT (DICOM)…", ct._on_save_dicom, "Ctrl+Shift+S")
        file_menu.addSeparator()
        a_study = self._add_action(file_menu, "Open Study…", self._on_open_study, "Ctrl+Shift+O")
        a_save_study = self._add_action(file_menu, "Save Study", self._on_save_study, "Ctrl+Shift+W")
        a_save_study_as = self._add_action(file_menu, "Save Study As…", self._on_save_study_as)
        self._add_action(file_menu, "Set Studies Folder…", self._on_set_studies_folder)
        file_menu.addSeparator()
        self._add_action(file_menu, "Quit", self.close, "Ctrl+Q")

        self._load_actions = [
            a_open_ct, a_seg, a_rt, a_dose, a_save_study, a_save_study_as, a_study,
        ]
        if hasattr(ct, "busy_changed"):
            ct.busy_changed.connect(
                lambda busy: [a.setEnabled(not busy) for a in self._load_actions]
            )

        self._view_menu = view_menu = mb.addMenu("View")
        for key, name in PRESET_KEYS.items():
            wl, ww = WINDOWING_PRESETS[name]
            self._add_action(
                view_menu,
                name,
                lambda _checked=False, lvl=wl, w=ww: ct._apply_preset(lvl, w),
                key,
            )
        view_menu.addSeparator()
        self._add_action(view_menu, "Switch Theme", self._on_toggle_theme, "Ctrl+D")
        view_menu.addSeparator()
        self._add_action(view_menu, "Reset Window/Level", ct._on_reset_windowing, "R")
        self._add_action(view_menu, "Toggle Rulers", ct._on_toggle_rulers, "T")

        self._nav_menu = nav_menu = mb.addMenu("Navigate")
        for idx, key in enumerate(self._TAB_ORDER):
            self._add_action(
                nav_menu,
                self._NAV_LABELS[key],
                lambda _checked=False, k=key: self.navigate_to(k),
                f"Ctrl+{idx + 1}",
            )

    def _refresh_theme_button(self):
        """Label the corner toggle with the mode it will switch to."""
        btn = getattr(self, "theme_button", None)
        if btn is None:
            return
        going_light = theme.current_mode() == "dark"
        btn.setText("Light" if going_light else "Dark")
        btn.setToolTip(f"Switch to {'light' if going_light else 'dark'} mode (Ctrl+D)")
        icons.apply_theme_button_icon(btn)

    def _on_toggle_theme(self):
        mode = theme.toggle_theme(QApplication.instance())
        self._refresh_theme_button()
        self.home_panel.refresh_status()
        self.update_workflow_status()
        for attr in ("home_panel", "ct_panel", "cc_panel", "mc_panel", "dvh_panel", "ai_panel"):
            panel = getattr(self, attr, None)
            if panel is not None and hasattr(panel, "on_theme_changed"):
                panel.on_theme_changed()
        icons.apply_window_icons(self)
        for tl in QApplication.topLevelWidgets():
            if tl is not self:
                if hasattr(tl, "on_theme_changed"):
                    tl.on_theme_changed()
                icons.apply_dialog_icons(tl)
        self.statusBar().showMessage(f"{'Light' if mode == 'light' else 'Dark'} mode")

    def update_workflow_status(self):
        """Update tab readiness indicators and sync the Home workflow stepper."""
        if not hasattr(self, "_tab_index"):
            return

        ct = self.ct_panel
        cc = getattr(self, "cc_panel", None)
        mc = getattr(self, "mc_panel", None)

        has_ct = getattr(ct, "image", None) is not None
        has_dose = getattr(ct, "dose_image", None) is not None
        has_struct = bool(getattr(ct, "structures", {}))
        ptv = getattr(ct, "ptv_name", None)
        has_ptv = bool(ptv) and ptv in getattr(ct, "structures", {})
        has_bev = bool(getattr(cc, "bev_points", None)) and len(cc.bev_points) >= 3
        aperture_sent = bool(getattr(mc, "aperture_sent", False))
        normalized = getattr(ct, "ref_point_anchor_value", None) is not None

        self.workflow_state = {
            "ct":   has_ct,
            "ptv":  has_struct and has_ptv,
            "bev":  has_bev,
            "dose": has_dose,
            "norm": has_dose and normalized,
            "dvh":  has_dose and has_struct,
        }

        if not has_struct:
            cc_hint = "Load a Structure Set or Segmentation in the CT tab"
        elif not has_ptv:
            cc_hint = "Select a Target (PTV) in the CT tab"
        else:
            cc_hint = ""

        readiness = {
            "ct":  (has_ct, "Load a CT volume to begin"),
            "cc":  (has_struct and has_ptv, cc_hint),
            "mc":  (
                aperture_sent,
                "Send the BEV aperture to Monte Carlo from the Collimator tab"
                if has_bev
                else "Generate a BEV aperture in the Collimator tab, then send to Monte Carlo",
            ),
            "dvh": (
                has_dose and has_struct,
                "Requires RT Dose and Structures"
                if not (has_dose or has_struct)
                else ("Requires Structures" if has_dose else "Requires RT Dose"),
            ),
        }

        self._tab_ready = {}
        for key, (ok, hint) in readiness.items():
            idx = self._tab_index.get(key)
            if idx is None:
                continue
            self._tab_ready[idx] = bool(ok)
            label = self._NAV_LABELS.get(key, key.upper())
            if ok:
                self.tabs.setTabText(idx, f"✓ {label}")
                self.tabs.setTabToolTip(idx, "Ready")
            else:
                self.tabs.setTabText(idx, label)
                self.tabs.setTabToolTip(idx, hint)
        self._sync_tab_text_colors()

        home = getattr(self, "home_panel", None)
        if home is not None and hasattr(home, "update_stepper"):
            home.update_stepper(self.workflow_state)

    def _sync_tab_text_colors(self):
        if not hasattr(self, "_tab_index"):
            return
        c = theme.current_colors()
        ready_color = QColor(c["ready"])
        active_color = QColor(c["title"])
        muted_color = QColor(c["muted"])
        bar = self.tabs.tabBar()
        cur = self.tabs.currentIndex()
        ready_map = getattr(self, "_tab_ready", {})
        for idx in range(self.tabs.count()):
            if ready_map.get(idx):
                bar.setTabTextColor(idx, ready_color)
            elif idx == cur:
                bar.setTabTextColor(idx, active_color)
            else:
                bar.setTabTextColor(idx, muted_color)

    def navigate_to(self, key):
        """Switch to a tab by key and settle pending layout events."""
        if key in self._tab_index:
            self.tabs.setCurrentIndex(self._tab_index[key])
            QApplication.processEvents()

    def _on_save_study(self):
        if getattr(self.ct_panel, "image", None) is None:
            QMessageBox.information(self, "No CT Loaded", "Load a CT volume first.")
            return
        if not self._current_study_path:
            self._on_save_study_as()
            return

        study_file = Path(self._current_study_path)
        try:
            title = (yaml.safe_load(study_file.read_text()) or {}).get("title", study_file.stem)
        except Exception:
            title = study_file.stem
        try:
            out = _session.save_study(title, self)
        except Exception as exc:
            QMessageBox.critical(self, "Save Study", f"Could not save study:\n{exc}")
            return
        self._current_study_path = str(out)
        self.statusBar().showMessage(f"Study saved: {out}")

    def _on_save_study_as(self):
        ct = self.ct_panel
        if getattr(ct, "image", None) is None:
            QMessageBox.information(self, "No CT Loaded", "Load a CT volume first.")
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
            QMessageBox.critical(self, "Open Study", f"Could not load study:\n{exc}")

    def _on_set_studies_folder(self):
        current = str(_session.get_studies_dir())
        chosen = QFileDialog.getExistingDirectory(self, "Set Studies Folder", current)
        if not chosen:
            return
        _session.set_studies_dir(chosen)
        self.statusBar().showMessage(f"Studies folder: {chosen}")

    def closeEvent(self, event):
        if getattr(self.ct_panel, "busy", False):
            event.ignore()
            return
        try:
            self.ct_panel.cleanup()
        except Exception:
            pass
        event.accept()
