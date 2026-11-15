"""Shared base class and UI helpers for application panels."""

from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt, QTimer
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import icons
from panels.workspace import WorkspaceAPI

SIDEBAR_MIN_WIDTH = 200
SIDEBAR_MAX_WIDTH = 900
SIDEBAR_DEFAULT_WIDTH = 300
_CONTENT_MIN_WIDTH = 180

_SETTINGS_ORG = "FLASH TPS"
_SETTINGS_APP = "FLASH TPS"

_sidebar_state = {"width": None}
_sidebar_splitters = []


def _clamp_sidebar(width):
    return max(SIDEBAR_MIN_WIDTH, min(SIDEBAR_MAX_WIDTH, int(width)))


def sidebar_width():
    """Current shared sidebar width in pixels (restored from QSettings once)."""
    if _sidebar_state["width"] is None:
        try:
            stored = QSettings(_SETTINGS_ORG, _SETTINGS_APP).value(
                "sidebar_width", SIDEBAR_DEFAULT_WIDTH
            )
            width = int(stored)
        except (TypeError, ValueError):
            width = SIDEBAR_DEFAULT_WIDTH
        _sidebar_state["width"] = _clamp_sidebar(width)
    return _sidebar_state["width"]


def _apply_sidebar_width(splitter, index, width):
    """Resize one registered splitter so its sidebar is ``width`` px wide."""
    try:
        sizes = splitter.sizes()
    except RuntimeError:
        return
    if len(sizes) != 2:
        return
    total = sum(sizes) or splitter.width()
    if total <= 0:
        return
    width = min(_clamp_sidebar(width), max(0, total - _CONTENT_MIN_WIDTH))
    new_sizes = [0, 0]
    new_sizes[index] = width
    new_sizes[1 - index] = total - width
    splitter.blockSignals(True)
    splitter.setSizes(new_sizes)
    splitter.blockSignals(False)


def set_sidebar_width(width, source=None):
    """Record a new shared sidebar width and mirror it onto every panel."""
    width = _clamp_sidebar(width)
    _sidebar_state["width"] = width
    QSettings(_SETTINGS_ORG, _SETTINGS_APP).setValue("sidebar_width", width)
    for splitter, index in list(_sidebar_splitters):
        if splitter is source:
            continue
        _apply_sidebar_width(splitter, index, width)


def stabilize_sidebar_scroll(scroll: QScrollArea) -> QScrollArea:
    """Keep a sidebar ``QScrollArea`` viewport width constant across toggles.

    Reserves the thin vertical scrollbar gutter at all times so expanding a
    collapsible section never shrinks sibling headers by the scrollbar width,
    while marking ``empty="true"`` on the scrollbar when there is no overflow
    so ``theme._qss`` keeps the idle handle transparent.
    """
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
    vsb = scroll.verticalScrollBar()

    def _sync_empty(lo, hi, bar=vsb):
        empty = hi <= lo
        if bar.property("empty") != empty:
            bar.setProperty("empty", empty)
            style = bar.style()
            if style is not None:
                style.unpolish(bar)
                style.polish(bar)
            bar.update()

    _sync_empty(vsb.minimum(), vsb.maximum())
    vsb.rangeChanged.connect(_sync_empty)
    return scroll


def _find_collapsible_root(widget: QWidget) -> QWidget | None:
    """Return the enclosing sidebar ``QScrollArea`` or local container widget."""
    top = None
    cur = widget.parentWidget()
    while cur is not None:
        if isinstance(cur, QScrollArea):
            return cur
        if isinstance(cur, (QSplitter, QTabWidget, QMainWindow)):
            break
        top = cur
        if cur.isWindow():
            break
        cur = cur.parentWidget()
    return top


def _settle_collapsible_layouts(leaves: list[QWidget], root: QWidget) -> None:
    """Synchronously settle collapsible ``leaves`` and ancestors up to ``root``."""
    top_down = []
    seen = set()
    for leaf in leaves:
        chain = []
        cur = leaf
        while cur is not None:
            chain.append(cur)
            if cur is root:
                break
            cur = cur.parentWidget()
        for w in reversed(chain):
            if w not in seen:
                seen.add(w)
                top_down.append(w)
    bottom_up = list(reversed(top_down))

    scroll_widget = root.widget() if isinstance(root, QScrollArea) else None
    for _ in range(2):
        for w in bottom_up:
            lay = w.layout()
            if lay is not None:
                lay.invalidate()
            w.updateGeometry()
        if scroll_widget is not None:
            QCoreApplication.sendEvent(scroll_widget, QEvent(QEvent.LayoutRequest))
        QCoreApplication.sendEvent(root, QEvent(QEvent.LayoutRequest))
        for w in top_down:
            lay = w.layout()
            if lay is not None:
                lay.activate()
    for w in bottom_up:
        QCoreApplication.removePostedEvents(w, int(QEvent.LayoutRequest))


def register_sidebar_splitter(splitter, sidebar_index):
    """Join ``splitter`` to the app-wide sidebar-width group."""
    _sidebar_splitters.append((splitter, sidebar_index))

    def _on_moved(_pos, _handle, s=splitter, i=sidebar_index):
        sizes = s.sizes()
        if len(sizes) > i:
            set_sidebar_width(sizes[i], source=s)

    splitter.splitterMoved.connect(_on_moved)
    _apply_sidebar_width(splitter, sidebar_index, sidebar_width())


class NoScrollDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox that only responds to wheel events when focused."""

    def __init__(self, parent=None, **kwargs):
        super().__init__(parent, **kwargs)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class NoScrollSpinBox(QSpinBox):
    """QSpinBox that only responds to wheel events when focused."""

    def __init__(self, parent=None, **kwargs):
        super().__init__(parent, **kwargs)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class BasePanel(QWidget):
    """Base class for core and extension panels.

    Subclasses set ``key``, ``title``, ``icon_name``, and ``auto_mount``, build
    their widgets in ``_build()``, and read study data via ``self.workspace``.
    """

    key: str = ""
    title: str = "Panel"
    icon_name: str = "sliders"
    auto_mount: bool = True

    def __init__(self, app):
        super().__init__(app if isinstance(app, QWidget) else None)
        self.app = app
        self.workspace = WorkspaceAPI(app)
        self._build()

    def _build(self):
        raise NotImplementedError

    def on_study_changed(self) -> None:
        """Called when the loaded CT, structures, target PTV, or dose updates."""

    def on_theme_changed(self) -> None:
        """Called when the application switches between Dark and Light modes."""

    def is_ready(self) -> tuple[bool, str] | None:
        """Return ``(ok, tooltip)`` for the tab readiness checkmark, or ``None``."""
        return None

    def save_state(self) -> dict:
        """Return a YAML-safe dictionary of panel settings for Save Study."""
        return {}

    def load_state(self, state: dict) -> None:
        """Restore panel settings previously returned by ``save_state()``."""

    def _make_sidebar_splitter(self, content, sidebar, sidebar_side="right"):
        """Return a draggable horizontal splitter with synchronized sidebar width."""
        sidebar.setMinimumWidth(SIDEBAR_MIN_WIDTH)
        sidebar.setMaximumWidth(SIDEBAR_MAX_WIDTH)
        if isinstance(sidebar, QScrollArea):
            stabilize_sidebar_scroll(sidebar)
        else:
            for sc in sidebar.findChildren(QScrollArea):
                stabilize_sidebar_scroll(sc)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setObjectName("panelSplitter")
        splitter.setHandleWidth(5)
        splitter.setChildrenCollapsible(False)

        if sidebar_side == "left":
            splitter.addWidget(sidebar)
            splitter.addWidget(content)
            index = 0
        else:
            splitter.addWidget(content)
            splitter.addWidget(sidebar)
            index = 1

        splitter.setStretchFactor(1 - index, 1)
        splitter.setStretchFactor(index, 0)

        self._sidebar_splitter = splitter
        self._sidebar_index = index
        register_sidebar_splitter(splitter, index)
        return splitter

    def showEvent(self, event):
        super().showEvent(event)
        splitter = getattr(self, "_sidebar_splitter", None)
        if splitter is not None:
            index = getattr(self, "_sidebar_index", 1)
            QTimer.singleShot(
                0,
                lambda s=splitter, i=index: _apply_sidebar_width(s, i, sidebar_width()),
            )

    @staticmethod
    def _collapsible_section(title, parent_layout, expanded=False, group=None):
        """Add a themed collapsible section (optional accordion ``group`` list)."""
        wrap = QWidget()
        wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        wrap_layout = QVBoxLayout(wrap)
        wrap_layout.setContentsMargins(0, 0, 0, 0)
        wrap_layout.setSpacing(0)
        wrap_layout.setAlignment(Qt.AlignTop)

        btn = QToolButton()
        btn.setObjectName("sectionHeader")
        btn.setProperty("_section_title", title)
        btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        btn.setText(f"{'▾' if expanded else '▸'}  {title}")
        icons.apply_section_header_icon(btn)
        btn.setCheckable(True)
        btn.setChecked(expanded)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        wrap_layout.addWidget(btn)

        body = QWidget()
        body.setObjectName("sectionBody")
        body.setAttribute(Qt.WA_StyledBackground, True)
        body.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        body._section_btn = btn
        btn._section_body = body
        body.setVisible(expanded)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(6, 4, 6, 6)
        body_layout.setSpacing(4)
        body_layout.setAlignment(Qt.AlignTop)
        wrap_layout.addWidget(body)

        parent_layout.addWidget(wrap)

        def _toggle(checked):
            root = _find_collapsible_root(wrap)
            settle = (
                root is not None
                and root.isVisible()
                and not getattr(root, "_in_collapsible_toggle", False)
            )
            leaves = [body]
            if settle:
                root._in_collapsible_toggle = True
            try:
                if checked and group is not None:
                    for other in group:
                        if other is not btn and other.isChecked():
                            other_body = getattr(other, "_section_body", None)
                            leaves.append(other_body or other.parentWidget())
                            other.setChecked(False)
                body.setVisible(checked)
                btn.setText(f"{'▾' if checked else '▸'}  {title}")
                if settle:
                    _settle_collapsible_layouts(leaves, root)
            finally:
                if settle:
                    root._in_collapsible_toggle = False

        if group is not None:
            group.append(btn)
        btn.toggled.connect(_toggle)
        return body, body_layout

    @staticmethod
    def _separator():
        line = QFrame()
        line.setObjectName("separator")
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Plain)
        return line

    @staticmethod
    def _make_slider(lo, hi, val):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        return s

    @staticmethod
    def _labeled_slider(label, slider):
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(80)
        row.addWidget(lbl)
        row.addWidget(slider)
        return row
