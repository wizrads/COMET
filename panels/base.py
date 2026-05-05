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

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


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

    # ── Common UI helpers ────────────────────────────────────────────────

    @staticmethod
    def _collapsible_section(title, parent_layout):
        """Add a toggle button + collapsible body widget to parent_layout.

        Returns ``(body_widget, body_layout)`` so the caller can populate it.
        """
        btn = QToolButton()
        btn.setText(f"▶  {title}")
        btn.setCheckable(True)
        btn.setChecked(False)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        btn.setStyleSheet("QToolButton { text-align: left; font-weight: bold; }")
        parent_layout.addWidget(btn)

        body = QWidget()
        body.setVisible(False)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(8, 0, 8, 4)
        body_layout.setSpacing(4)
        parent_layout.addWidget(body)

        def _toggle(checked):
            body.setVisible(checked)
            btn.setText(f"{'▼' if checked else '▶'}  {title}")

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
