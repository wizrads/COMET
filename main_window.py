"""FLASH TPS — main application window."""

from pathlib import Path
import sys

from PySide6.QtCore import QBuffer, QByteArray, QEvent, QIODevice, QSize, Qt
from PySide6.QtGui import QAction, QColor, QCursor, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStyle,
    QStyleOptionTabWidgetFrame,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
import yaml

from extensions import load_extensions
import icons
from panels import (
    CollimatorPanel,
    CTViewerPanel,
    DVHPanel,
    HomePanel,
    MonteCarloPanel,
)
from panels.ct_viewer import PRESET_KEYS, WINDOWING_PRESETS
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
    """Save the previous Qt message handler so ``qt_message_filter`` chains to it."""
    global _PREVIOUS_QT_MESSAGE_HANDLER
    _PREVIOUS_QT_MESSAGE_HANDLER = handler


def _macos_objc_bridge():
    """Load Objective-C runtime functions needed for macOS Dock and window focus."""
    import ctypes
    import ctypes.util

    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    get_class = objc.objc_getClass
    get_class.argtypes = [ctypes.c_char_p]
    get_class.restype = ctypes.c_void_p

    sel_reg = objc.sel_registerName
    sel_reg.argtypes = [ctypes.c_char_p]
    sel_reg.restype = ctypes.c_void_p

    msg0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    return objc, get_class, sel_reg, msg0


def set_macos_dock_icon() -> bool:
    """Set the macOS Dock icon from the cropped transparent FLASH emblem."""
    if sys.platform != "darwin":
        return False
    try:
        import ctypes

        pix = icons.get_app_logo_pixmap(256)
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QIODevice.WriteOnly)
        pix.toImage().save(buf, "PNG")
        raw = bytes(ba)
        if not raw:
            return False

        objc, get_class, sel_reg, msg0 = _macos_objc_bridge()
        msg1_ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", objc))
        msg_bytes = ctypes.CFUNCTYPE(
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_ulong,
        )(("objc_msgSend", objc))

        ns_app = msg0(get_class(b"NSApplication"), sel_reg(b"sharedApplication"))
        ns_data = msg_bytes(
            get_class(b"NSData"), sel_reg(b"dataWithBytes:length:"), raw, len(raw)
        )
        ns_img_alloc = msg0(get_class(b"NSImage"), sel_reg(b"alloc"))
        ns_img = msg1_ptr(ns_img_alloc, sel_reg(b"initWithData:"), ns_data)
        if ns_app and ns_img:
            msg1_ptr(ns_app, sel_reg(b"setApplicationIconImage:"), ns_img)
            return True
    except Exception:
        pass
    return False


def activate_macos_app():
    """Set the macOS Dock icon and bring the Qt application to the foreground."""
    set_macos_dock_icon()
    if sys.platform != "darwin":
        return
    try:
        import ctypes

        objc, get_class, sel_reg, msg0 = _macos_objc_bridge()
        msg_bool = ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool
        )(("objc_msgSend", objc))
        ns_app = msg0(get_class(b"NSApplication"), sel_reg(b"sharedApplication"))
        if ns_app:
            msg_bool(ns_app, sel_reg(b"activateIgnoringOtherApps:"), True)
    except Exception:
        pass


class _CornerBalanceWidget(QWidget):
    """Transparent right-corner spacer whose sizeHint tracks the target size."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._target_size = QSize(0, 1)
        self.setObjectName("topBarBrandBalance")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)

    def set_target_size(self, width: int, height: int) -> bool:
        target = QSize(max(0, int(width)), max(1, int(height)))
        if target == self._target_size and self.size() == target:
            return False
        self._target_size = target
        self.setFixedSize(target)
        self.updateGeometry()
        return True

    def sizeHint(self) -> QSize:
        return self._target_size

    def minimumSizeHint(self) -> QSize:
        return self._target_size


class CenteredTabs(QTabWidget):
    """QTabWidget with centered tab strip styled via ``theme._qss``."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._syncing_balance = False
        self._observed_left_corner = None
        self.setDocumentMode(False)
        self.tabBar().setExpanding(False)
        self.tabBar().setUsesScrollButtons(False)
        self.tabBar().installEventFilter(self)

    def setCornerWidget(self, widget, corner=Qt.TopRightCorner):
        if corner == Qt.TopLeftCorner and self._observed_left_corner is not widget:
            if self._observed_left_corner is not None:
                self._observed_left_corner.removeEventFilter(self)
            self._observed_left_corner = widget
            if widget is not None:
                widget.installEventFilter(self)
        super().setCornerWidget(widget, corner)
        self._sync_corner_balance()

    def _sync_corner_balance(self) -> None:
        if self._syncing_balance:
            return
        left = self.cornerWidget(Qt.TopLeftCorner)
        right = self.cornerWidget(Qt.TopRightCorner)
        if left is None or right is None or not hasattr(right, "set_target_size"):
            return

        self._syncing_balance = True
        try:
            left_sh = left.sizeHint()
            left_w = max(left.width() if left.isVisible() else 0, left_sh.width(), 0)
            left_h = max(left.height() if left.isVisible() else 0, left_sh.height(), 1)
            tab_w = max(self.tabBar().sizeHint().width(), 0)
            avail_w = self.width()

            if avail_w <= 0 or avail_w >= tab_w + 2 * left_w:
                target_w = left_w
                if avail_w > 0:
                    opt = QStyleOptionTabWidgetFrame()
                    self.initStyleOption(opt)
                    opt.leftCornerWidgetSize = QSize(left_w, left_h)
                    opt.rightCornerWidgetSize = QSize(left_w, left_h)
                    se = self.style().subElementRect(
                        QStyle.SE_TabWidgetTabBar, opt, self
                    )
                    if se.isValid() and se.width() > 0:
                        left_space = se.x()
                        right_space = avail_w - (se.x() + se.width())
                        asym = right_space - left_space
                        if abs(asym) <= 8:
                            target_w = max(0, left_w - asym)
            else:
                target_w = max(0, avail_w - left_w - tab_w)

            right.set_target_size(target_w, left_h)
        finally:
            self._syncing_balance = False

    def resizeEvent(self, event):
        self._sync_corner_balance()
        super().resizeEvent(event)

    def showEvent(self, event):
        self._sync_corner_balance()
        super().showEvent(event)
        self._sync_corner_balance()

    def tabInserted(self, index):
        super().tabInserted(index)
        self._sync_corner_balance()

    def tabRemoved(self, index):
        super().tabRemoved(index)
        self._sync_corner_balance()

    def eventFilter(self, obj, event):
        if obj is self._observed_left_corner and event.type() in (
            QEvent.Resize,
            QEvent.LayoutRequest,
            QEvent.Show,
            QEvent.FontChange,
            QEvent.StyleChange,
        ):
            self._sync_corner_balance()
        elif obj is self.tabBar() and event.type() in (
            QEvent.Resize,
            QEvent.LayoutRequest,
            QEvent.FontChange,
            QEvent.StyleChange,
        ):
            self._sync_corner_balance()
        return super().eventFilter(obj, event)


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

    def __init__(self, *, enable_examples: bool = False):
        super().__init__()
        self.setWindowTitle("FLASH TPS")
        self.fit_to_screen()

        self.recents = RecentFilesManager(max_items=10)
        self._current_study_path = None
        self._extensions: dict[str, dict] = {}
        self._extension_icons: dict[str, str] = {}
        self._updating_workflow = False

        self._build_ui()
        self._build_menubar()
        load_extensions(self, enable_examples=enable_examples)
        self.update_workflow_status()
        icons.apply_window_icons(self)

    def fit_to_screen(self) -> None:
        """Position and size the window to fill the active screen's available work area."""
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.isValid():
                if self.windowHandle() is not None:
                    self.windowHandle().setScreen(screen)
                self.move(avail.topLeft())
                self.resize(avail.size())
                return
        self.resize(1400, 900)

    def toggle_fullscreen(self) -> None:
        """Toggle between native full screen and a screen-filling desktop window."""
        if self.isFullScreen():
            self.showNormal()
            self.fit_to_screen()
        else:
            self.showFullScreen()

    def _build_ui(self):
        self.tabs = CenteredTabs()

        self.brand_widget = QWidget()
        self.brand_widget.setObjectName("topBarBrand")
        self.brand_widget.setToolTip("FLASH Treatment Planning System")
        brand_layout = QHBoxLayout(self.brand_widget)
        brand_layout.setContentsMargins(8, 2, 2, 2)
        brand_layout.setSpacing(5)
        self.brand_logo_label = QLabel()
        self.brand_logo_label.setFixedSize(icons.TOPBAR_LOGO_SIZE, icons.TOPBAR_LOGO_SIZE)
        self.brand_logo_label.setAlignment(Qt.AlignCenter)
        self.brand_logo_label.setPixmap(icons.get_app_logo_pixmap(icons.TOPBAR_LOGO_SIZE))
        brand_layout.addWidget(self.brand_logo_label)
        self.brand_text_label = QLabel("FLASH")
        self.brand_text_label.setObjectName("topBarBrandText")
        brand_layout.addWidget(self.brand_text_label)
        self.tabs.setCornerWidget(self.brand_widget, Qt.TopLeftCorner)

        self.brand_balance_widget = _CornerBalanceWidget()
        self.tabs.setCornerWidget(self.brand_balance_widget, Qt.TopRightCorner)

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

        self._core_panels = {
            "home": self.home_panel,
            "ct":   self.ct_panel,
            "cc":   self.cc_panel,
            "mc":   self.mc_panel,
            "dvh":  self.dvh_panel,
        }

        self._tab_index = {}
        self._tab_ready = {}
        for key in self._TAB_ORDER:
            panel = self._core_panels[key]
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
        self._add_action(view_menu, "Reset Window/Level", ct._on_reset_windowing, "R")
        self._add_action(view_menu, "Toggle Rulers", ct._on_toggle_rulers, "T")
        self._add_action(
            view_menu,
            "Toggle Full Screen",
            self.toggle_fullscreen,
            "Ctrl+Meta+F" if sys.platform == "darwin" else "F11",
        )
        view_menu.addSeparator()
        self._extensions_menu = view_menu.addMenu("Extensions")
        self._extensions_menu.menuAction().setVisible(False)

        self._nav_menu = nav_menu = mb.addMenu("Navigate")
        for idx, key in enumerate(self._TAB_ORDER):
            self._add_action(
                nav_menu,
                self._NAV_LABELS[key],
                lambda _checked=False, k=key: self.navigate_to(k),
                f"Ctrl+{idx + 1}",
            )

    # ── Extension Panel Registration & Live Mounting ─────────────────────

    @property
    def extension_panels(self) -> dict:
        """Dictionary of registered extension panels keyed by ``panel.key``."""
        return {k: entry["panel"] for k, entry in self._extensions.items()}

    def get_panel(self, key: str):
        """Return a core or registered extension panel by ``key``, or ``None``."""
        if key in self._core_panels:
            return self._core_panels[key]
        entry = self._extensions.get(key)
        return entry["panel"] if entry is not None else None

    def _rebuild_tab_index(self) -> None:
        widget_to_key = {p: k for k, p in self._core_panels.items()}
        for k, entry in self._extensions.items():
            widget_to_key[entry["panel"]] = k
        self._tab_index = {}
        for idx in range(self.tabs.count()):
            key = widget_to_key.get(self.tabs.widget(idx))
            if key is not None:
                self._tab_index[key] = idx

    def register_panel(
        self,
        panel_cls_or_instance,
        *,
        key: str | None = None,
        label: str | None = None,
        icon_name: str | None = None,
        mount: bool = True,
    ):
        """Register an extension ``BasePanel`` subclass or instance."""
        panel = (
            panel_cls_or_instance(self)
            if isinstance(panel_cls_or_instance, type)
            else panel_cls_or_instance
        )
        ext_key = (
            key
            or getattr(panel, "key", "")
            or panel.__class__.__name__.lower().removesuffix("panel")
        ).strip()
        if not ext_key:
            raise ValueError("Extension panel key must be non-empty.")
        if ext_key in self._TAB_ORDER:
            raise ValueError(f"Key {ext_key!r} is reserved for a core tab.")

        tab_label = (label or getattr(panel, "title", "") or ext_key.upper()).strip()
        ico = (icon_name or getattr(panel, "icon_name", "sliders") or "sliders").strip()
        if ico not in icons.ICON_NAMES:
            ico = "sliders"

        is_example = not bool(getattr(panel, "auto_mount", True))
        toggle_label = f"{tab_label} (Example)" if is_example else tab_label

        existing = self._extensions.get(ext_key)
        if existing is not None:
            self.set_extension_mounted(ext_key, False)
            if existing.get("toggle_action") is not None and hasattr(self, "_extensions_menu"):
                self._extensions_menu.removeAction(existing["toggle_action"])

        toggle_act = None
        if hasattr(self, "_extensions_menu"):
            toggle_act = QAction(toggle_label, self)
            toggle_act.setCheckable(True)
            toggle_act.setChecked(False)
            toggle_act.toggled.connect(
                lambda checked, k=ext_key: self.set_extension_mounted(k, checked)
            )
            self._extensions_menu.addAction(toggle_act)
            self._extensions_menu.menuAction().setVisible(True)

        nav_act = QAction(tab_label, self)
        nav_act.setProperty("_ext_icon_name", ico)
        nav_act.triggered.connect(lambda _checked=False, k=ext_key: self.navigate_to(k))

        self._extensions[ext_key] = {
            "key": ext_key,
            "panel": panel,
            "label": tab_label,
            "icon_name": ico,
            "mounted": False,
            "toggle_action": toggle_act,
            "nav_action": nav_act,
        }
        self._extension_icons[ext_key] = ico
        icons.apply_dialog_icons(panel)
        self.set_extension_mounted(ext_key, bool(mount))
        return panel

    def set_extension_mounted(self, key: str, mounted: bool) -> bool:
        """Mount or unmount a registered extension tab live."""
        if key not in self._extensions:
            raise KeyError(f"Unknown extension panel: {key!r}")
        entry = self._extensions[key]
        panel = entry["panel"]
        want = bool(mounted)

        if want and key not in self._tab_index:
            self.tabs.addTab(panel, entry["label"])
            self._rebuild_tab_index()
            if hasattr(self, "_nav_menu") and entry["nav_action"] not in self._nav_menu.actions():
                tab_num = self._tab_index[key] + 1
                entry["nav_action"].setShortcut(
                    QKeySequence(f"Ctrl+{tab_num}") if tab_num <= 9 else QKeySequence()
                )
                self._nav_menu.addAction(entry["nav_action"])
        elif not want and key in self._tab_index:
            self.tabs.removeTab(self._tab_index[key])
            self._rebuild_tab_index()
            if hasattr(self, "_nav_menu") and entry["nav_action"] in self._nav_menu.actions():
                self._nav_menu.removeAction(entry["nav_action"])

        entry["mounted"] = key in self._tab_index
        if not entry["mounted"]:
            panel.setParent(self)
            panel.hide()

        toggle_act = entry.get("toggle_action")
        if toggle_act is not None and toggle_act.isChecked() != entry["mounted"]:
            toggle_act.blockSignals(True)
            toggle_act.setChecked(entry["mounted"])
            toggle_act.blockSignals(False)

        if entry["mounted"] and hasattr(panel, "on_study_changed"):
            panel.on_study_changed()

        self.update_workflow_status()
        icons.apply_window_icons(self)
        return entry["mounted"]

    # ── Workflow Status ──────────────────────────────────────────────────

    def update_workflow_status(self):
        """Update tab readiness indicators, notify extensions, and sync Home."""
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

        mc_mode = getattr(mc, "beam_source_mode", "param") if mc is not None else "param"
        topas_p = getattr(mc, "topas_path", None) if mc is not None else None
        topas_ok = bool(topas_p and Path(topas_p).is_file())
        tpl_ok = False
        phsp_ok = False
        prm_ok = False
        if mc is not None:
            if mc_mode == "phsp":
                tpl_p = getattr(mc, "template_file", None)
                phsp_p = getattr(mc, "phsp_file", None)
                tpl_ok = bool(tpl_p and Path(tpl_p).is_file())
                phsp_ok = bool(phsp_p and Path(phsp_p).is_file())
                src_ok = tpl_ok and phsp_ok
            else:
                prm_p = getattr(mc, "parameter_file", None)
                prm_ok = bool(prm_p and Path(prm_p).is_file())
                src_ok = prm_ok
        else:
            src_ok = False

        if mc is not None and hasattr(mc, "is_ready_to_run"):
            mc_ready = bool(mc.is_ready_to_run()) or aperture_sent
        else:
            mc_ready = (has_ct and topas_ok and src_ok) or aperture_sent

        if not has_ct:
            mc_hint = "Load a CT volume in the CT tab"
        elif mc_mode == "phsp" and not tpl_ok:
            mc_hint = "Select a TOPAS template file in the Monte Carlo tab"
        elif mc_mode == "phsp" and not phsp_ok:
            mc_hint = "Select a phase space (.phsp) file in the Monte Carlo tab"
        elif mc_mode != "phsp" and not prm_ok:
            mc_hint = "Select a TOPAS parameter file in the Monte Carlo tab"
        elif not topas_ok:
            mc_hint = "Configure the TOPAS executable in the Monte Carlo tab"
        elif has_bev:
            mc_hint = "Send the BEV aperture to Monte Carlo from the Collimator tab"
        else:
            mc_hint = "Generate a BEV aperture in the Collimator tab, then send to Monte Carlo"

        readiness = {
            "ct":  (has_ct, "Ready", "Load a CT volume to begin"),
            "cc":  (has_struct and has_ptv, "Ready", cc_hint),
            "mc":  (mc_ready, "Ready to simulate", mc_hint),
            "dvh": (
                has_dose and has_struct,
                "Ready",
                "Requires RT Dose and Structures"
                if not (has_dose or has_struct)
                else ("Requires Structures" if has_dose else "Requires RT Dose"),
            ),
        }

        if not self._updating_workflow:
            self._updating_workflow = True
            try:
                for entry in self._extensions.values():
                    if entry["mounted"] and hasattr(entry["panel"], "on_study_changed"):
                        entry["panel"].on_study_changed()
            finally:
                self._updating_workflow = False

        for ext_key, entry in self._extensions.items():
            if not entry["mounted"]:
                continue
            ext_panel = entry["panel"]
            ready_info = (
                ext_panel.is_ready() if hasattr(ext_panel, "is_ready") else None
            )
            if isinstance(ready_info, tuple) and len(ready_info) == 2:
                ok = bool(ready_info[0])
                tip = str(ready_info[1] or ("Ready" if ok else ""))
                readiness[ext_key] = (ok, tip or "Ready", tip)
            else:
                idx = self._tab_index.get(ext_key)
                if idx is not None:
                    self.tabs.setTabText(idx, entry["label"])

        self._tab_ready = {}
        for key, (ok, ready_tip, hint) in readiness.items():
            idx = self._tab_index.get(key)
            if idx is None:
                continue
            self._tab_ready[idx] = bool(ok)
            label = (
                self._NAV_LABELS.get(key)
                or self._extensions.get(key, {}).get("label")
                or key.upper()
            )
            if ok:
                self.tabs.setTabText(idx, f"✓ {label}")
                self.tabs.setTabToolTip(idx, ready_tip)
            else:
                self.tabs.setTabText(idx, label)
                self.tabs.setTabToolTip(idx, hint)
        self._sync_tab_text_colors()

        home = getattr(self, "home_panel", None)
        if home is not None:
            if hasattr(home, "update_stepper"):
                home.update_stepper(self.workflow_state)
            if hasattr(home, "_refresh_mc_status"):
                home._refresh_mc_status()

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
            if idx == cur:
                bar.setTabTextColor(idx, active_color)
            elif ready_map.get(idx):
                bar.setTabTextColor(idx, ready_color)
            else:
                bar.setTabTextColor(idx, muted_color)
        icons.apply_tab_icons(self, c)
        self.tabs._sync_corner_balance()

    def navigate_to(self, key):
        """Switch to a tab by key and settle pending layout events."""
        if key in self._tab_index:
            self.tabs.setCurrentIndex(self._tab_index[key])
            QApplication.processEvents()

    # ── Study Save / Open Actions ────────────────────────────────────────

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
            out = _session.save_study(title, self, out_path=study_file)
        except Exception as exc:
            QMessageBox.critical(self, "Save Study", f"Could not save study:\n{exc}")
            return
        self._current_study_path = str(out.resolve())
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
            self._current_study_path = str(out.resolve())
            self.setWindowTitle(f"FLASH TPS — {title.strip()}")
            self.statusBar().showMessage(f"Study saved: {out}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Study", f"Could not save study:\n{exc}")

    def _on_open_study(self):
        if getattr(self.ct_panel, "busy", False):
            return
        mc = getattr(self, "mc_panel", None)
        topas_proc = getattr(mc, "topas_process", None) if mc is not None else None
        mc_running = bool(
            (topas_proc is not None and topas_proc.poll() is None)
            or (mc is not None and hasattr(mc, "is_running") and mc.is_running())
        )
        if mc_running:
            ans = QMessageBox.question(
                self,
                "Simulation Running",
                "A TOPAS Monte Carlo simulation is currently running.\n\n"
                "Stop the simulation and open another study?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
            if mc is not None and hasattr(mc, "stop_all_processes"):
                mc.stop_all_processes()

        studies_dir = str(_session.get_studies_dir())
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Study", studies_dir, "Study files (*.yaml);;All files (*)"
        )
        if not path:
            return
        try:
            _session.load_study(path, self)
            self._current_study_path = str(Path(path).resolve())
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

        mc = getattr(self, "mc_panel", None)
        topas_proc = getattr(mc, "topas_process", None) if mc is not None else None
        mc_running = bool(
            (topas_proc is not None and topas_proc.poll() is None)
            or (mc is not None and hasattr(mc, "is_running") and mc.is_running())
        )
        if mc_running:
            ans = QMessageBox.question(
                self,
                "Simulation Running",
                "A TOPAS Monte Carlo simulation is currently running.\n\n"
                "Stop the simulation and quit FLASH TPS?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                event.ignore()
                return

        if mc is not None:
            if hasattr(mc, "stop_all_processes"):
                try:
                    mc.stop_all_processes()
                except Exception:
                    pass
            for proc_attr in ("topas_process", "preview_process"):
                proc = getattr(mc, proc_attr, None)
                if proc is not None and proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=1.5)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass

        try:
            self.ct_panel.cleanup()
        except Exception:
            pass
        event.accept()
