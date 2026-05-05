"""DVH panel — placeholder until the wxPython source is ported.

TODO: when DVH is implemented, read dose values from
``CTViewerPanel.dose_image`` (the normalized VTK volume — already includes
the dose-scale spinner and the reference-point/normalization scale factor)
so the displayed DVH automatically reflects ref-point normalization.
The raw, un-normalized array lives at ``CTViewerPanel._dose_raw``.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout

from panels.base import BasePanel


class DVHPanel(BasePanel):
    title = "DVH"

    def _build(self):
        layout = QVBoxLayout(self)
        label = QLabel("DVH — coming soon")
        label.setAlignment(Qt.AlignCenter)
        f = label.font()
        f.setPointSize(18)
        label.setFont(f)
        label.setStyleSheet("color: gray;")
        layout.addStretch()
        layout.addWidget(label)
        layout.addStretch()
