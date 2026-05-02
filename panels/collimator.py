"""Collimator panel — placeholder until the wxPython source is ported."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout

from panels.base import BasePanel


class CollimatorPanel(BasePanel):
    title = "CC"

    def _build(self):
        layout = QVBoxLayout(self)
        label = QLabel("Collimator — coming soon")
        label.setAlignment(Qt.AlignCenter)
        f = label.font()
        f.setPointSize(18)
        label.setFont(f)
        label.setStyleSheet("color: gray;")
        layout.addStretch()
        layout.addWidget(label)
        layout.addStretch()
