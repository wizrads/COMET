"""DVH panel — dose-volume histograms via dicompyler-core.

Pulls structures + retained pydicom Datasets from CTViewerPanel on tab
show. Uses ``dicompylercore.dvhcalc.get_dvh(rtstruct_ds, dose_ds, roi_number)``
for RTSTRUCT-loaded structures (contour-based DVH, more accurate) and a
numpy ``vtkImageReslice`` → ``np.histogram`` fallback for NIfTI seg
structures (no RTSTRUCT to feed dicompyler-core). Both paths produce a
``dicompylercore.dvh.DVH`` object so the plot + metrics code is uniform.

The effective dose scale (``dose_scale_spin × ref_dose_scale_factor``,
both folded into ``dose_scale_spin`` after the Reference Point feature)
is applied by multiplying the DVH bins. Relative-dose mode reuses the
prescription value.
"""

import csv

import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from dicompylercore import dvhcalc
from dicompylercore.dvh import DVH

from panels.base import BasePanel


class DVHPanel(BasePanel):
    """Dose-volume histogram plot + per-structure metrics."""

    title = "DVH"

    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Left sidebar (controls) ───────────────────────────────────
        sb_widget = QWidget()
        sb_widget.setFixedWidth(260)
        sb = QVBoxLayout(sb_widget)
        sb.setContentsMargins(8, 8, 8, 8)

        sb.addWidget(QLabel("Structures"))
        self.struct_list = QListWidget()
        self.struct_list.itemChanged.connect(self._on_selection_changed)
        sb.addWidget(self.struct_list, 1)

        sb.addWidget(QLabel("Dose axis"))
        self.dose_axis_combo = QComboBox()
        self.dose_axis_combo.addItems(["Absolute (Gy)", "Relative (% of Rx)"])
        self.dose_axis_combo.currentIndexChanged.connect(self._refresh_plot)
        sb.addWidget(self.dose_axis_combo)

        sb.addWidget(QLabel("Volume axis"))
        self.vol_axis_combo = QComboBox()
        self.vol_axis_combo.addItems(["Relative (%)", "Absolute (cm³)"])
        self.vol_axis_combo.currentIndexChanged.connect(self._refresh_plot)
        sb.addWidget(self.vol_axis_combo)

        sb.addWidget(QLabel("DVH type"))
        self.dvh_type_combo = QComboBox()
        self.dvh_type_combo.addItems(["Cumulative", "Differential"])
        self.dvh_type_combo.currentIndexChanged.connect(self._refresh_plot)
        sb.addWidget(self.dvh_type_combo)

        self._btn_refresh = QPushButton("Refresh")
        self._btn_refresh.setToolTip(
            "Recompute DVHs (auto-runs when you switch to this tab)."
        )
        self._btn_refresh.clicked.connect(self._recompute_all)
        sb.addWidget(self._btn_refresh)

        self._btn_export = QPushButton("Export CSV…")
        self._btn_export.clicked.connect(self._on_export_csv)
        sb.addWidget(self._btn_export)

        self._status_lbl = QLabel("")
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setStyleSheet("color: #888; font-size: 11px;")
        sb.addWidget(self._status_lbl)

        root.addWidget(sb_widget)

        # ── Right (plot + metrics table) ──────────────────────────────
        right = QSplitter(Qt.Vertical)
        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        right.addWidget(self.canvas)

        self.metrics_table = QTableWidget(0, 7)
        self.metrics_table.setHorizontalHeaderLabels([
            "Structure", "Volume (cm³)", "Mean (Gy)", "Max (Gy)",
            "D95 (Gy)", "D2cc (Gy)", "V_Rx (cm³)",
        ])
        self.metrics_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.metrics_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch
        )
        right.addWidget(self.metrics_table)
        right.setSizes([600, 220])
        root.addWidget(right, 1)

        self._dvhs = {}              # structure name → DVH (post-scaling)
        self._block_refresh = False

    # ── Lifecycle ────────────────────────────────────────────────────

    def showEvent(self, event):
        super().showEvent(event)
        # Pull fresh state from the CT viewer every time the user lands
        # on this tab — cheap to compute on small phantoms.
        self._populate_structure_list()
        self._recompute_all()

    # ── Structure list ───────────────────────────────────────────────

    def _populate_structure_list(self):
        ct = self.app.ct_panel
        self._block_refresh = True
        # Preserve check state of structures still present.
        prev_checked = set()
        had_any = self.struct_list.count() > 0
        for i in range(self.struct_list.count()):
            it = self.struct_list.item(i)
            if it.checkState() == Qt.Checked:
                prev_checked.add(it.text())
        self.struct_list.clear()
        for name, s in ct.structures.items():
            it = QListWidgetItem(name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            # First time we see a structure → check it. After that, only
            # remember explicit user toggles.
            checked = name in prev_checked or not had_any
            it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            r, g, b = (int(c * 255) for c in s.get("color", (1, 1, 1)))
            pix = QPixmap(16, 16)
            pix.fill(QColor(r, g, b))
            it.setIcon(QIcon(pix))
            self.struct_list.addItem(it)
        self._block_refresh = False

    def _on_selection_changed(self, _item):
        if self._block_refresh:
            return
        # Toggling visibility is just a plot/metric refresh — no recompute.
        self._refresh_plot()
        self._refresh_metrics_table()

    def _selected_structure_names(self):
        return [
            self.struct_list.item(i).text()
            for i in range(self.struct_list.count())
            if self.struct_list.item(i).checkState() == Qt.Checked
        ]

    # ── DVH computation ──────────────────────────────────────────────

    def _recompute_all(self):
        ct = self.app.ct_panel
        if not getattr(ct, "_dose_ds", None) or not hasattr(ct, "_dose_raw"):
            self._dvhs = {}
            self._status_lbl.setText("Load an RTDose to see DVHs.")
            self._refresh_plot()
            self._refresh_metrics_table()
            return
        eff_scale = float(ct.dose_scale_spin.value())
        rx = float(ct.prescription_dose) if ct.prescription_dose > 0 else 1.0

        new_dvhs = {}
        skipped = []
        for name in self._selected_structure_names():
            s = ct.structures.get(name)
            if not s:
                continue
            try:
                if s.get("roi_number") is not None and ct._rtstruct_ds is not None:
                    raw = dvhcalc.get_dvh(
                        ct._rtstruct_ds, ct._dose_ds, s["roi_number"]
                    )
                else:
                    raw = self._compute_dvh_from_mask(name, ct)
                if raw is None or raw.counts.size == 0:
                    skipped.append(name)
                    continue
                # Apply the effective scale (dose_scale_spin already includes
                # the ref-point fold-in) to the bin edges. Counts are volumes,
                # they don't change.
                bins = np.asarray(raw.bins, dtype=np.float64) * eff_scale
                color = s.get("color", (1, 1, 1))
                new_dvhs[name] = DVH(
                    counts=np.asarray(raw.counts, dtype=np.float64),
                    bins=bins,
                    dvh_type="cumulative",
                    dose_units="Gy", volume_units="cm3",
                    rx_dose=rx, name=name, color=tuple(color),
                )
            except Exception as exc:
                skipped.append(f"{name} ({exc.__class__.__name__})")
        self._dvhs = new_dvhs
        msg = f"{len(new_dvhs)} DVH(s) computed"
        if skipped:
            msg += f"  •  skipped: {', '.join(skipped[:3])}"
            if len(skipped) > 3:
                msg += f" +{len(skipped) - 3} more"
        self._status_lbl.setText(msg)
        self._refresh_plot()
        self._refresh_metrics_table()

    def _compute_dvh_from_mask(self, name, ct):
        """Mask-based DVH for NIfTI structures (no RTSTRUCT). Resamples the
        structure mask onto the dose grid via vtkImageReslice (nearest
        neighbour), histograms `_dose_raw` inside the mask, converts the
        differential histogram into a cumulative DVH, and wraps in
        dicompylercore.dvh.DVH. Reuses the same pattern as
        CTViewerPanel._compute_dvh_stat."""
        s = ct.structures[name]
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return None
        reslicer = vtk.vtkImageReslice()
        reslicer.SetInputData(mask_vtk)
        reslicer.SetOutputOrigin(*ct._dose_origin_lps)
        reslicer.SetOutputSpacing(*ct._dose_spacing)
        reslicer.SetOutputExtent(
            0, ct._dose_dims[0] - 1,
            0, ct._dose_dims[1] - 1,
            0, ct._dose_dims[2] - 1,
        )
        reslicer.SetInterpolationModeToNearestNeighbor()
        reslicer.Update()
        mask_arr = vtk_to_numpy(reslicer.GetOutput().GetPointData().GetScalars())
        mask_arr = mask_arr.reshape(
            (ct._dose_dims[2], ct._dose_dims[1], ct._dose_dims[0])
        ).astype(bool)
        if not mask_arr.any():
            return None
        values = ct._dose_raw[mask_arr]
        voxel_volume_cc = (
            ct._dose_spacing[0] * ct._dose_spacing[1] * ct._dose_spacing[2]
            / 1000.0    # mm³ → cm³
        )
        rx = float(ct.prescription_dose) if ct.prescription_dose > 0 else 1.0
        max_dose = max(float(values.max()) * 1.05, rx * 1.5, 1e-3)
        n_bins = 1000
        diff_counts, edges = np.histogram(
            values, bins=n_bins, range=(0.0, max_dose)
        )
        diff_counts = diff_counts.astype(np.float64) * voxel_volume_cc
        # Cumulative DVH: volume receiving ≥ each dose bin lower edge.
        cum_counts = np.cumsum(diff_counts[::-1])[::-1]
        return DVH(
            counts=cum_counts, bins=edges,
            dvh_type="cumulative",
            dose_units="Gy", volume_units="cm3",
            name=name,
        )

    # ── Plot ─────────────────────────────────────────────────────────

    def _refresh_plot(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ct = self.app.ct_panel
        rx = float(ct.prescription_dose) if hasattr(ct, "prescription_dose") else 1.0
        rel_dose = self.dose_axis_combo.currentIndex() == 1
        rel_vol = self.vol_axis_combo.currentIndex() == 0
        differential = self.dvh_type_combo.currentIndex() == 1
        any_drawn = False
        for name in self._selected_structure_names():
            d = self._dvhs.get(name)
            if d is None:
                continue
            d_view = d.differential if differential else d
            x = np.asarray(d_view.bincenters, dtype=np.float64)
            if rel_vol and d_view.volume > 0:
                y = 100.0 * np.asarray(d_view.counts, dtype=np.float64) / d_view.volume
            else:
                y = np.asarray(d_view.counts, dtype=np.float64)
            if rel_dose and rx > 0:
                x = 100.0 * x / rx
            ax.plot(x, y, color=d.color, label=name, linewidth=1.6)
            any_drawn = True
        ax.set_xlabel("Dose (% of Rx)" if rel_dose else "Dose (Gy)")
        ax.set_ylabel("Volume (%)" if rel_vol else "Volume (cm³)")
        ax.grid(True, alpha=0.3)
        ax.set_title("Differential DVH" if differential else "Cumulative DVH",
                     fontsize=11)
        if any_drawn:
            ax.legend(loc="best", fontsize=9)
            if rx > 0:
                ax.axvline(100.0 if rel_dose else rx,
                           color="gray", linestyle="--",
                           linewidth=0.8, alpha=0.6)
        else:
            ax.text(0.5, 0.5,
                    "No DVH data — load CT + RTStruct + RTDose\n"
                    "and switch to the DVH tab.",
                    ha="center", va="center", fontsize=11,
                    color="gray", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
        self.figure.tight_layout()
        self.canvas.draw_idle()

    # ── Metrics table ────────────────────────────────────────────────

    def _refresh_metrics_table(self):
        ct = self.app.ct_panel
        rx = float(ct.prescription_dose) if hasattr(ct, "prescription_dose") else 0.0
        names = [n for n in self._selected_structure_names() if n in self._dvhs]
        self.metrics_table.setRowCount(len(names))
        for r, name in enumerate(names):
            d = self._dvhs[name]
            row = [
                name,
                f"{float(d.volume):.2f}",
                f"{float(d.mean):.3f}",
                f"{float(d.max):.3f}",
                self._safe_dose_constraint(d, 95.0),       # D95
                self._safe_d2cc(d),                         # D2cc
                self._safe_volume_at_dose(d, rx) if rx > 0 else "—",
            ]
            for c, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                if c == 0:
                    r0, g0, b0 = (int(c0 * 255) for c0 in d.color)
                    item.setForeground(QColor(r0, g0, b0))
                self.metrics_table.setItem(r, c, item)

    def _safe_dose_constraint(self, dvh, volume_pct):
        """D{volume_pct}: dose received by at least volume_pct% of the
        structure volume, in Gy."""
        try:
            return f"{float(dvh.dose_constraint(volume_pct, 'Relative').value):.3f}"
        except Exception:
            return "—"

    def _safe_d2cc(self, dvh):
        """D2cc: dose received by the hottest 2 cm³ of the structure."""
        try:
            return f"{float(dvh.dose_constraint(2.0, 'cm3').value):.3f}"
        except Exception:
            return "—"

    def _safe_volume_at_dose(self, dvh, dose_gy):
        """Volume receiving ≥ dose_gy, in cm³."""
        try:
            return f"{float(dvh.volume_constraint(dose_gy, 'Gy').value):.2f}"
        except Exception:
            return "—"

    # ── Export ───────────────────────────────────────────────────────

    def _on_export_csv(self):
        if not self._dvhs:
            QMessageBox.information(self, "No DVHs", "Nothing to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export DVH CSV", "dvh.csv", "CSV (*.csv)"
        )
        if not path:
            return
        try:
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                for name, d in self._dvhs.items():
                    w.writerow([f"{name} dose (Gy)", f"{name} volume (cm³)"])
                    centers = np.asarray(d.bincenters, dtype=np.float64)
                    counts = np.asarray(d.counts, dtype=np.float64)
                    for b, v in zip(centers, counts):
                        w.writerow([f"{b:.4f}", f"{v:.4f}"])
                    w.writerow([])
        except OSError as exc:
            QMessageBox.critical(
                self, "Export failed", f"Could not write CSV:\n{exc}"
            )
            return
        self.app.statusBar().showMessage(f"DVH exported: {path}")
