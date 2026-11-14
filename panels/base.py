"""Shared base class and UI helpers for app panels.

Every panel:
- Subclasses ``BasePanel`` (a ``QWidget``).
- Receives the main window as ``self.app`` so it can read shared state
  (``app.recents``, ``app.ct_panel``, ``app.statusBar()``, ``app.navigate_to(i)``).
- Implements ``_build()`` to construct its UI.

The helper methods (``_collapsible_section``, ``_separator``, ``_make_slider``,
``_labeled_slider``) give every panel a consistent look without forcing a
specific layout.
"""

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Shared sidebar width — every panel's options pane is the same width
# ---------------------------------------------------------------------------
#
# Panels build their content/sidebar split through
# :meth:`BasePanel._make_sidebar_splitter`, which registers the splitter here.
# Dragging any handle writes the new width into ``_sidebar_state`` and pushes
# it to every other registered splitter, so the sidebar stays the same width
# on all tabs. The value persists across sessions via QSettings.

SIDEBAR_MIN_WIDTH = 200
SIDEBAR_MAX_WIDTH = 900
SIDEBAR_DEFAULT_WIDTH = 300
_CONTENT_MIN_WIDTH = 180          # never let a drag swallow the main view

_SETTINGS_ORG = "FLASH TPS"
_SETTINGS_APP = "FLASH TPS"

_sidebar_state = {"width": None}
_sidebar_splitters = []           # list of (QSplitter, sidebar_index)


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
    except RuntimeError:          # underlying C++ object already deleted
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
    """QDoubleSpinBox that only responds to wheel events when it has focus.

    The default focus policy for QDoubleSpinBox is Qt.WheelFocus, which means
    a wheel event grants focus to the widget *before* wheelEvent fires — so
    hasFocus() is always True by the time we check it.  Setting StrongFocus
    prevents the wheel from granting focus, making the check reliable.

    Result: scrolling the sidebar scrolls normally; only after clicking into a
    spinbox does scrolling change its value.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class NoScrollSpinBox(QSpinBox):
    """QSpinBox equivalent of NoScrollDoubleSpinBox."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class BasePanel(QWidget):
    """Base class for panels. Override ``_build()`` to construct UI."""

    title = "Panel"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self._build()

    def _build(self):
        """Subclasses override this to build their UI."""
        raise NotImplementedError

    # ── Shared content / sidebar split ───────────────────────────────────

    def _make_sidebar_splitter(self, content, sidebar, sidebar_side="right"):
        """Return a draggable :class:`QSplitter` holding ``content`` + ``sidebar``.

        The handle is draggable in every panel and all panels share one
        sidebar width — dragging here resizes the options pane on every other
        tab too (see the module-level sidebar-width group).
        """
        sidebar.setMinimumWidth(SIDEBAR_MIN_WIDTH)
        sidebar.setMaximumWidth(SIDEBAR_MAX_WIDTH)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setObjectName("panelSplitter")
        splitter.setHandleWidth(6)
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
        """Re-apply the shared sidebar width — a hidden tab has no usable
        geometry, so its splitter can only be sized once it is shown."""
        super().showEvent(event)
        splitter = getattr(self, "_sidebar_splitter", None)
        if splitter is not None:
            index = getattr(self, "_sidebar_index", 1)
            QTimer.singleShot(
                0,
                lambda s=splitter, i=index: _apply_sidebar_width(
                    s, i, sidebar_width()
                ),
            )

    # ── Common UI helpers ────────────────────────────────────────────────

    @staticmethod
    def _collapsible_section(title, parent_layout, expanded=False, group=None):
        """Add a uniform card-style collapsible section to parent_layout.

        Header (QToolButton, objectName ``sectionHeader``) and body
        (QWidget, objectName ``sectionBody``) are styled by the global
        theme stylesheet so every section looks identical.

        Pass a caller-owned list as ``group`` to make sections sharing it an
        accordion (opening one closes the others).

        Returns ``(body_widget, body_layout)`` so the caller can populate it.
        """
        wrap = QWidget()
        wrap_layout = QVBoxLayout(wrap)
        wrap_layout.setContentsMargins(0, 0, 0, 0)
        wrap_layout.setSpacing(0)

        btn = QToolButton()
        btn.setObjectName("sectionHeader")
        btn.setText(f"{'▼' if expanded else '▶'}  {title}")
        btn.setCheckable(True)
        btn.setChecked(expanded)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        wrap_layout.addWidget(btn)

        body = QWidget()
        body.setObjectName("sectionBody")
        body._section_btn = btn   # lets callers expand/collapse programmatically
        body.setVisible(expanded)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(6, 4, 6, 6)
        body_layout.setSpacing(4)
        wrap_layout.addWidget(body)

        parent_layout.addWidget(wrap)

        def _toggle(checked):
            body.setVisible(checked)
            btn.setText(f"{'▼' if checked else '▶'}  {title}")
            if checked and group is not None:
                for other in group:
                    if other is not btn:
                        other.setChecked(False)

        if group is not None:
            group.append(btn)
        btn.toggled.connect(_toggle)
        return body, body_layout

    @staticmethod
    def _separator():
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        return line

    @staticmethod
    def _make_slider(lo, hi, val):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        s.setAutoFillBackground(True)
        return s

    @staticmethod
    def _labeled_slider(label, slider):
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(80)
        row.addWidget(lbl)
        row.addWidget(slider)
        return row
