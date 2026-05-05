"""DVH panel — dose-volume histograms.

Strategy (after iteration): compute DVH curves directly from the same
dose array the CT viewer displays — `CTViewerPanel._dose_raw × dose_scale_spin`
(the scale spinner already includes the Reference Point fold-in).
This guarantees DVH dose values *literally equal* the doses shown in
the wash and isodose contours; there's no separate code path that can
drift out of sync.

The contour-based DVH from `dicompylercore.dvhcalc.get_dvh` was tried
first but has a subtle pitfall: it bins against the **raw** RTDose
file, and our normalization can multiply the eff_scale by 10⁴–10⁷
when the Reference Point lands on a near-zero raw voxel. Multiplying
the resulting bin edges by such a scale gives mathematically correct
but visually unreadable curves. The mask-based approach used here
sidesteps that — bin edges are derived from the scaled data itself.

Architecture borrowed from `to_refactor/dvh_panel.py` (the wxPython
predecessor): pre-computed `{dose, volume_pct, color, …}` per
structure, plot dose-vs-volume directly, side stats panel.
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

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure

from panels.base import BasePanel


DOSE_THRESHOLD_GY = 0.01    # ignore bins below this in plots (suppresses noise)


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

        plot_container = QWidget()
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(0)
        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        plot_layout.addWidget(self.canvas, 1)
        self.toolbar = NavigationToolbar2QT(self.canvas, plot_container)
        plot_layout.addWidget(self.toolbar)
        right.addWidget(plot_container)

        self.metrics_table = QTableWidget(0, 8)
        self.metrics_table.setHorizontalHeaderLabels([
            "Structure", "Volume (cm³)",
            "Mean (Gy)", "Max (Gy)", "Min (Gy)",
            "D95 (Gy)", "D50 (Gy)", "D5 (Gy)",
        ])
        self.metrics_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.metrics_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch
        )
        right.addWidget(self.metrics_table)
        right.setSizes([600, 200])
        root.addWidget(right, 1)

        # State
        self._dvhs = {}              # name → dict(dose, volume_pct, volume_cc, stats…)
        self._block_refresh = False

        # Hover annotation (set up after first plot)
        self._annot = None
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)

    # ── Lifecycle ────────────────────────────────────────────────────

    def showEvent(self, event):
        super().showEvent(event)
        self._populate_structure_list()
        self._recompute_all()

    # ── Structure list ───────────────────────────────────────────────

    def _populate_structure_list(self):
        ct = self.app.ct_panel
        self._block_refresh = True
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
        self._refresh_plot()
        self._refresh_metrics_table()

    def _selected_structure_names(self):
        return [
            self.struct_list.item(i).text()
            for i in range(self.struct_list.count())
            if self.struct_list.item(i).checkState() == Qt.Checked
        ]

    # ── DVH computation (mask-based, on the *scaled* dose) ──────────

    def _recompute_all(self):
        ct = self.app.ct_panel
        if not hasattr(ct, "_dose_raw") or ct._dose_raw is None:
            self._dvhs = {}
            self._status_lbl.setText("Load an RTDose to see DVHs.")
            self._refresh_plot()
            self._refresh_metrics_table()
            return
        eff_scale = float(ct.dose_scale_spin.value())
        new_dvhs = {}
        skipped = []
        for name in self._selected_structure_names():
            try:
                dvh = self._compute_dvh(name, ct, eff_scale)
            except Exception as exc:
                skipped.append(f"{name} ({exc.__class__.__name__})")
                continue
            if dvh is None:
                skipped.append(name)
                continue
            new_dvhs[name] = dvh
        self._dvhs = new_dvhs
        msg = f"{len(new_dvhs)} DVH(s) computed (eff scale ×{eff_scale:.3f})"
        if skipped:
            msg += f"  •  skipped: {', '.join(skipped[:3])}"
            if len(skipped) > 3:
                msg += f" +{len(skipped) - 3} more"
        self._status_lbl.setText(msg)
        self._refresh_plot()
        self._refresh_metrics_table()

    def _compute_dvh(self, name, ct, eff_scale):
        """Compute a cumulative DVH for one structure against the
        currently-scaled dose. Returns a dict with dose/volume curves
        and pre-computed statistics, or None if no overlap."""
        s = ct.structures[name]
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return None

        # 1) Resample structure mask onto the dose grid (nearest neighbour).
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
        mask = vtk_to_numpy(reslicer.GetOutput().GetPointData().GetScalars())
        mask = mask.reshape(
            (ct._dose_dims[2], ct._dose_dims[1], ct._dose_dims[0])
        ).astype(bool)
        if not mask.any():
            return None

        # 2) Sample the *scaled* dose inside the mask.
        values = ct._dose_raw[mask].astype(np.float64) * eff_scale
        n_voxels = int(values.size)
        voxel_cc = (
            ct._dose_spacing[0] * ct._dose_spacing[1] * ct._dose_spacing[2]
            / 1000.0    # mm³ → cm³
        )
        volume_cc = n_voxels * voxel_cc

        v_max = float(values.max())
        v_min = float(values.min())
        v_mean = float(values.mean())

        if v_max <= 0:
            # Structure receives no dose at all — flat zero DVH.
            return {
                "dose": np.array([0.0, 1e-9]),
                "volume_pct": np.array([100.0, 100.0]),
                "volume_cc": volume_cc,
                "mean": 0.0, "max": 0.0, "min": 0.0,
                "D95": 0.0, "D50": 0.0, "D5": 0.0,
                "color": tuple(s.get("color", (1, 1, 1))),
            }

        # 3) Cumulative DVH on a dense, scaled-dose-driven bin grid.
        n_bins = 1024
        bin_edges = np.linspace(0.0, v_max * 1.02, n_bins + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        diff_counts, _ = np.histogram(values, bins=bin_edges)
        # cum_counts[i] = # voxels with dose ≥ bin_edges[i] (lower edge).
        cum_counts = np.concatenate([
            np.cumsum(diff_counts[::-1])[::-1],
            [0.0],
        ])
        # Use the lower edges so the curve starts at (0, 100 %).
        dose_curve = bin_edges
        volume_pct = 100.0 * cum_counts / max(n_voxels, 1)

        # 4) Dose statistics — computed from raw voxel values (more
        #    accurate than the binned cumulative curve).
        d95 = float(np.percentile(values, 5.0))   # dose received by ≥ 95 % of vol
        d50 = float(np.percentile(values, 50.0))
        d5 = float(np.percentile(values, 95.0))   # dose received by ≥ 5 % of vol

        return {
            "dose": dose_curve,
            "volume_pct": volume_pct,
            "volume_cc": volume_cc,
            "mean": v_mean, "max": v_max, "min": v_min,
            "D95": d95, "D50": d50, "D5": d5,
            "color": tuple(s.get("color", (1, 1, 1))),
        }

    # ── Plot ─────────────────────────────────────────────────────────

    def _refresh_plot(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ct = self.app.ct_panel
        rx = float(ct.prescription_dose) if hasattr(ct, "prescription_dose") else 0.0
        rel_dose = self.dose_axis_combo.currentIndex() == 1
        rel_vol = self.vol_axis_combo.currentIndex() == 0
        differential = self.dvh_type_combo.currentIndex() == 1

        any_drawn = False
        max_meaningful_dose = 0.0
        self._plot_data = []   # for hover tooltips
        for name in self._selected_structure_names():
            d = self._dvhs.get(name)
            if d is None:
                continue
            x = d["dose"]
            if differential:
                # Differential = -d(volume_pct)/d(dose). Use np.gradient.
                if x.size < 2:
                    continue
                y = -np.gradient(d["volume_pct"], x)
                # Express as cm³/Gy if abs volume.
                if not rel_vol:
                    y = y * d["volume_cc"] / 100.0
            else:
                y = d["volume_pct"]
                if not rel_vol:
                    y = y * d["volume_cc"] / 100.0
            # Suppress near-zero dose noise (mirrors the older framework).
            mask = x >= DOSE_THRESHOLD_GY
            xp, yp = x[mask], y[mask]
            if xp.size == 0:
                continue
            x_disp = (100.0 * xp / rx) if (rel_dose and rx > 0) else xp
            ax.plot(x_disp, yp, color=d["color"], linewidth=2.0, label=name)
            any_drawn = True
            max_meaningful_dose = max(max_meaningful_dose, float(xp.max()))
            self._plot_data.append({
                "name": name, "x": xp, "y": yp,
                "x_disp": x_disp, "color": d["color"],
            })

        ax.set_xlabel("Dose (% of Rx)" if rel_dose else "Dose (Gy)", fontsize=12)
        ax.set_ylabel(
            ("Volume (%)" if rel_vol else "Volume (cm³)") +
            ("/Gy" if differential else ""),
            fontsize=12,
        )
        ax.set_title(
            "Differential DVH" if differential else "Cumulative DVH",
            fontsize=13,
        )
        ax.grid(True, alpha=0.35)
        ax.tick_params(axis="both", labelsize=10)

        if any_drawn:
            ax.legend(loc="upper right", fontsize=9, framealpha=0.85)
            # X-axis: matches old framework — based on actual data range,
            # not Rx-anchored. Pad ×1.02.
            x_max = max_meaningful_dose * 1.02
            if rel_dose and rx > 0:
                x_max = 100.0 * x_max / rx
            if x_max > 0:
                ax.set_xlim(0, x_max)
            # Volume axis: relative → 0..101 (old framework convention).
            if rel_vol and not differential:
                ax.set_ylim(-1, 101)
            else:
                ax.set_ylim(bottom=0)
            # Prescription line.
            if rx > 0:
                ax.axvline(
                    100.0 if rel_dose else rx,
                    color="red", linestyle="--",
                    linewidth=1.0, alpha=0.6,
                    label="_nolegend_",
                )
        else:
            ax.text(
                0.5, 0.5,
                "No DVH data\n\nLoad CT, structures, and RTDose to see histograms.",
                ha="center", va="center", fontsize=12,
                color="gray", transform=ax.transAxes,
            )
            ax.set_xticks([]); ax.set_yticks([])

        # Hover annotation — fresh per redraw.
        self._annot = ax.annotate(
            "", xy=(0, 0), xytext=(10, 10),
            textcoords="offset points",
            bbox=dict(boxstyle="round", fc="lightyellow", alpha=0.95),
            arrowprops=dict(arrowstyle="->"),
            fontsize=9,
        )
        self._annot.set_visible(False)

        self.figure.tight_layout()
        self.canvas.draw_idle()

    # ── Metrics table ────────────────────────────────────────────────

    def _refresh_metrics_table(self):
        names = [n for n in self._selected_structure_names() if n in self._dvhs]
        self.metrics_table.setRowCount(len(names))
        for r, name in enumerate(names):
            d = self._dvhs[name]
            row = [
                name,
                f"{d['volume_cc']:.2f}",
                f"{d['mean']:.3f}",
                f"{d['max']:.3f}",
                f"{d['min']:.3f}",
                f"{d['D95']:.3f}",
                f"{d['D50']:.3f}",
                f"{d['D5']:.3f}",
            ]
            for c, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                if c == 0:
                    cr, cg, cb = (int(v * 255) for v in d["color"])
                    item.setForeground(QColor(cr, cg, cb))
                self.metrics_table.setItem(r, c, item)

    # ── Hover tooltip ────────────────────────────────────────────────

    def _on_hover(self, event):
        if not getattr(self, "_plot_data", None) or self._annot is None:
            return
        ax = self.figure.axes[0] if self.figure.axes else None
        if ax is None or event.inaxes is not ax:
            if self._annot.get_visible():
                self._annot.set_visible(False)
                self.canvas.draw_idle()
            return
        # Find closest sample across all curves in NORMALISED screen
        # coordinates so x and y range differences don't bias selection.
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        x_rng = max(x1 - x0, 1e-9)
        y_rng = max(y1 - y0, 1e-9)
        best = None
        for c in self._plot_data:
            xs = np.asarray(c["x_disp"], dtype=np.float64)
            ys = np.asarray(c["y"], dtype=np.float64)
            if xs.size == 0:
                continue
            dx = (xs - event.xdata) / x_rng
            dy = (ys - event.ydata) / y_rng
            d2 = dx * dx + dy * dy
            i = int(np.argmin(d2))
            if best is None or d2[i] < best[0]:
                best = (d2[i], c, i)
        if best is None or best[0] > 0.0004:    # ~2 % normalised distance
            if self._annot.get_visible():
                self._annot.set_visible(False)
                self.canvas.draw_idle()
            return
        _, c, i = best
        x = float(c["x_disp"][i])
        y = float(c["y"][i])
        self._annot.xy = (x, y)
        rel_dose = self.dose_axis_combo.currentIndex() == 1
        rel_vol = self.vol_axis_combo.currentIndex() == 0
        x_unit = "% of Rx" if rel_dose else "Gy"
        y_unit = "%" if rel_vol else "cm³"
        self._annot.set_text(
            f"{c['name']}\nDose: {x:.3f} {x_unit}\nVolume: {y:.2f} {y_unit}"
        )
        self._annot.set_visible(True)
        self.canvas.draw_idle()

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
                    w.writerow([f"{name} dose (Gy)", f"{name} volume (%)"])
                    for x, y in zip(d["dose"], d["volume_pct"]):
                        w.writerow([f"{x:.4f}", f"{y:.4f}"])
                    w.writerow([])
        except OSError as exc:
            QMessageBox.critical(
                self, "Export failed", f"Could not write CSV:\n{exc}"
            )
            return
        self.app.statusBar().showMessage(f"DVH exported: {path}")
