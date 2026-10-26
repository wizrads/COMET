"""Line-profile window for the CT viewer.

Opened when the user drags a profile line across an MPR view: plots dose
(and optionally CT number) against distance along that line, with the full
matplotlib navigation toolbar — pan, zoom, configure, save image — plus CSV
export of the sampled values.
"""

import csv

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

DOSE_COLOR = "#2f6fed"
HU_COLOR = "#b45309"


class ProfileWindow(QDialog):
    """Non-modal dose / HU profile plot along a line drawn on an MPR view."""

    def __init__(self, parent, profile):
        """``profile`` is the dict produced by CTViewerPanel._sample_profile."""
        super().__init__(parent)
        self.setWindowTitle(f"Line Profile — {profile['view']}")
        self.setWindowFlag(Qt.Window, True)      # own title bar, stays open
        self.resize(760, 520)
        self._profile = profile

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        p0, p1 = profile["p0"], profile["p1"]
        header = QLabel(
            f"{profile['view']} · length {profile['length_mm']:.2f} mm · "
            f"{len(profile['distance'])} samples\n"
            f"from ({p0[0]:.1f}, {p0[1]:.1f}, {p0[2]:.1f}) "
            f"to ({p1[0]:.1f}, {p1[1]:.1f}, {p1[2]:.1f}) mm LPS"
        )
        header.setObjectName("mutedLabel")
        layout.addWidget(header)

        self.figure = Figure(figsize=(7, 4), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

        row = QHBoxLayout()
        self._cb_hu = QCheckBox("Show CT number (HU)")
        self._cb_hu.setChecked(profile.get("dose") is None)
        self._cb_hu.setEnabled(profile.get("hu") is not None)
        self._cb_hu.toggled.connect(self._replot)
        row.addWidget(self._cb_hu)

        self._cb_markers = QCheckBox("Markers")
        self._cb_markers.toggled.connect(self._replot)
        row.addWidget(self._cb_markers)
        row.addStretch()

        btn_csv = QPushButton("Export CSV…")
        btn_csv.clicked.connect(self._on_export_csv)
        row.addWidget(btn_csv)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        row.addWidget(btn_close)
        layout.addLayout(row)

        self._stats_lbl = QLabel("")
        self._stats_lbl.setWordWrap(True)
        layout.addWidget(self._stats_lbl)

        self._replot()

    # ------------------------------------------------------------------

    def _replot(self):
        p = self._profile
        x = np.asarray(p["distance"])
        dose = p.get("dose")
        hu = p.get("hu")
        style = "-o" if self._cb_markers.isChecked() else "-"

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        lines, labels = [], []

        if dose is not None:
            (ln,) = ax.plot(x, dose, style, color=DOSE_COLOR, linewidth=1.8,
                            markersize=3, label=p["dose_label"])
            ax.set_ylabel(p["dose_label"], color=DOSE_COLOR)
            ax.tick_params(axis="y", labelcolor=DOSE_COLOR)
            lines.append(ln)
            labels.append(p["dose_label"])
        else:
            ax.set_ylabel("CT number (HU)")

        if hu is not None and self._cb_hu.isChecked():
            ax_hu = ax.twinx() if dose is not None else ax
            (ln,) = ax_hu.plot(x, hu, style, color=HU_COLOR, linewidth=1.2,
                               markersize=3, alpha=0.85, label="CT number (HU)")
            ax_hu.set_ylabel("CT number (HU)", color=HU_COLOR)
            ax_hu.tick_params(axis="y", labelcolor=HU_COLOR)
            lines.append(ln)
            labels.append("CT number (HU)")

        ax.set_xlabel("Distance along line (mm)")
        ax.set_xlim(float(x[0]), float(x[-1]))
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        ax.spines["top"].set_visible(False)
        if len(lines) > 1:
            ax.legend(lines, labels, loc="best", fontsize=9, frameon=False)
        self.canvas.draw_idle()

        bits = []
        if dose is not None:
            d = np.asarray(dose)
            bits.append(
                f"{p['dose_label']}: max {d.max():.3f}, mean {d.mean():.3f}, "
                f"min {d.min():.3f}"
            )
        if hu is not None:
            h = np.asarray(hu)
            bits.append(f"HU: max {h.max():.0f}, mean {h.mean():.0f}, min {h.min():.0f}")
        self._stats_lbl.setText("   •   ".join(bits))

    def _on_export_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export profile", "line_profile.csv",
            "CSV (*.csv);;All files (*)",
        )
        if not path:
            return
        p = self._profile
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                head = ["distance_mm", "x_mm", "y_mm", "z_mm"]
                if p.get("dose") is not None:
                    head.append(p["dose_label"])
                if p.get("hu") is not None:
                    head.append("HU")
                w.writerow(head)
                for i, dist in enumerate(p["distance"]):
                    pt = p["points"][i]
                    row = [f"{dist:.4f}", f"{pt[0]:.4f}", f"{pt[1]:.4f}", f"{pt[2]:.4f}"]
                    if p.get("dose") is not None:
                        row.append(f"{p['dose'][i]:.6f}")
                    if p.get("hu") is not None:
                        row.append(f"{p['hu'][i]:.2f}")
                    w.writerow(row)
        except OSError as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not write:\n{exc}")
            return
        self._stats_lbl.setText(f"Exported → {path}")
