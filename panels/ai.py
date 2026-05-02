"""AI panel — placeholder for future model integration."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout

from panels.base import BasePanel


class AIPanel(BasePanel):
    title = "AI"

    def _build(self):
        layout = QVBoxLayout(self)
        label = QLabel("AI Panel — coming soon")
        label.setAlignment(Qt.AlignCenter)
        f = label.font()
        f.setPointSize(18)
        label.setFont(f)
        label.setStyleSheet("color: gray;")
        layout.addStretch()
        layout.addWidget(label)
        layout.addStretch()
