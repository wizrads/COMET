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
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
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

import utils
from panels.base import BasePanel, NoScrollDoubleSpinBox, NoScrollSpinBox


DOSE_THRESHOLD_GY = 0.01    # ignore bins below this in plots (suppresses noise)

# Amber, readable on both light and dark table backgrounds.
_COVERAGE_WARN_COLOR = QColor(200, 120, 0)


def _coverage_text(fraction):
    """Dose-grid coverage for the metrics tables (TPS-008)."""
    if fraction is None:
        return "n/a"
    return f"{100.0 * fraction:.1f} %"


def _mark_coverage(item, fraction, is_coverage_cell=False):
    """Flag a truncated ROI: every cell in the row gets the explanation as a
    tooltip, and the coverage cell itself is coloured."""
    if fraction is None or fraction >= utils.DOSE_COVERAGE_WARN_THRESHOLD:
        return
    item.setToolTip(
        f"Only {100.0 * fraction:.1f} % of this structure lies inside the dose "
        "grid.\nThe values in this row describe the covered part only — the "
        "volume is understated and the dose statistics may be biased."
    )
    if is_coverage_cell:
        item.setForeground(_COVERAGE_WARN_COLOR)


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

        self._btn_export_pdf = QPushButton("Export PDF…")
        self._btn_export_pdf.setToolTip("Export publication-quality DVH figure as PDF.")
        self._btn_export_pdf.clicked.connect(self._on_export_pdf)
        sb.addWidget(self._btn_export_pdf)

        self._btn_export_drvh_csv = QPushButton("Export DRVH CSV…")
        self._btn_export_drvh_csv.setToolTip("Export dose rate histogram curves and metrics as CSV.")
        self._btn_export_drvh_csv.clicked.connect(self._on_export_drvh_csv)
        sb.addWidget(self._btn_export_drvh_csv)

        self._status_lbl = QLabel("")
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setStyleSheet("color: #888; font-size: 11px;")
        sb.addWidget(self._status_lbl)

        # ── DRVH controls ─────────────────────────────────────────────
        drvh_box = QGroupBox("Dose Rate (DRVH)")
        drvh_vbox = QVBoxLayout(drvh_box)
        drvh_vbox.setContentsMargins(8, 8, 8, 8)
        drvh_vbox.setSpacing(4)

        # Machine preset selector
        _PRESETS = [
            ("TrueBeam 9 MeV FLASH",  180.0, 3.2),
            ("TrueBeam 6 MeV FLASH",  180.0, 3.2),
            ("TrueBeam 12 MeV",       120.0, 3.2),
            ("TrueBeam 16 MeV",        90.0, 3.2),
            ("Custom",                  None, None),
        ]
        self._machine_presets = _PRESETS
        self._preset_combo = QComboBox()
        for label, *_ in _PRESETS:
            self._preset_combo.addItem(label)
        self._preset_combo.currentIndexChanged.connect(self._on_machine_preset_changed)
        drvh_vbox.addWidget(self._preset_combo)

        drvh_form_widget = QWidget()
        drvh_form = QFormLayout(drvh_form_widget)
        drvh_form.setContentsMargins(0, 0, 0, 0)
        drvh_form.setSpacing(4)
        drvh_vbox.addWidget(drvh_form_widget)

        self._prf_spin = NoScrollDoubleSpinBox()
        self._prf_spin.setRange(0.1, 10000.0)
        self._prf_spin.setDecimals(1)
        self._prf_spin.setSingleStep(1.0)
        self._prf_spin.setValue(180.0)             # TrueBeam FLASH 9 MeV default
        self._prf_spin.setMaximumWidth(110)
        drvh_form.addRow("Rep. Freq. (Hz):", self._prf_spin)

        self._pulse_us_spin = NoScrollDoubleSpinBox()
        self._pulse_us_spin.setRange(0.01, 10000.0)   # 0.01 µs – 10 ms
        self._pulse_us_spin.setDecimals(2)
        self._pulse_us_spin.setSingleStep(0.1)
        self._pulse_us_spin.setValue(3.2)              # TrueBeam nominal pulse width
        self._pulse_us_spin.setMaximumWidth(110)
        drvh_form.addRow("Pulse Duration (µs):", self._pulse_us_spin)

        self._n_pulses_spin = NoScrollSpinBox()
        self._n_pulses_spin.setRange(1, 100000)
        self._n_pulses_spin.setValue(1)
        self._n_pulses_spin.setMaximumWidth(110)
        drvh_form.addRow("No. Pulses:", self._n_pulses_spin)

        self._uhdr_spin = NoScrollDoubleSpinBox()
        self._uhdr_spin.setRange(0.1, 10000.0)
        self._uhdr_spin.setDecimals(1)
        self._uhdr_spin.setSingleStep(1.0)
        self._uhdr_spin.setValue(40.0)
        self._uhdr_spin.setMaximumWidth(110)
        drvh_form.addRow("UHDR Threshold (Gy/s):", self._uhdr_spin)

        self._btn_compute_drvh = QPushButton("Compute DRVH")
        self._btn_compute_drvh.clicked.connect(self._recompute_drvh)
        drvh_form.addRow(self._btn_compute_drvh)

        self._drvh_status_lbl = QLabel("")
        self._drvh_status_lbl.setWordWrap(True)
        self._drvh_status_lbl.setStyleSheet("color: #888; font-size: 11px;")
        drvh_form.addRow(self._drvh_status_lbl)

        sb.addWidget(drvh_box)
        # Lock PRF + τ spinners for the initial non-Custom preset.
        self._on_machine_preset_changed(0)

        root.addWidget(sb_widget)

        # ── Right: tabbed DVH / DRVH views ───────────────────────────
        self._right_tabs = QTabWidget()

        # -- DVH tab --
        dvh_tab = QWidget()
        dvh_tab_layout = QVBoxLayout(dvh_tab)
        dvh_tab_layout.setContentsMargins(0, 0, 0, 0)
        dvh_splitter = QSplitter(Qt.Vertical)

        plot_container = QWidget()
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(0)
        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        plot_layout.addWidget(self.canvas, 1)
        self.toolbar = NavigationToolbar2QT(self.canvas, plot_container)
        plot_layout.addWidget(self.toolbar)
        dvh_splitter.addWidget(plot_container)

        self.metrics_table = QTableWidget(0, 9)
        self.metrics_table.setHorizontalHeaderLabels([
            "Structure", "Volume (cm³)",
            "Mean (Gy)", "Max (Gy)", "Min (Gy)",
            "D95 (Gy)", "D50 (Gy)", "D5 (Gy)", "Dose cov.",
        ])
        self.metrics_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.metrics_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        dvh_splitter.addWidget(self.metrics_table)
        dvh_splitter.setSizes([600, 200])
        dvh_tab_layout.addWidget(dvh_splitter)
        self._right_tabs.addTab(dvh_tab, "DVH")

        # -- DRVH tab --
        drvh_tab = QWidget()
        drvh_tab_layout = QVBoxLayout(drvh_tab)
        drvh_tab_layout.setContentsMargins(0, 0, 0, 0)
        drvh_splitter = QSplitter(Qt.Vertical)

        drvh_plot_container = QWidget()
        drvh_plot_layout = QVBoxLayout(drvh_plot_container)
        drvh_plot_layout.setContentsMargins(0, 0, 0, 0)
        drvh_plot_layout.setSpacing(0)
        self.drvh_figure = Figure(figsize=(8, 5))
        self.drvh_canvas = FigureCanvasQTAgg(self.drvh_figure)
        drvh_plot_layout.addWidget(self.drvh_canvas, 1)
        self.drvh_toolbar = NavigationToolbar2QT(self.drvh_canvas, drvh_plot_container)
        drvh_plot_layout.addWidget(self.drvh_toolbar)
        drvh_splitter.addWidget(drvh_plot_container)

        self.drvh_metrics_table = QTableWidget(0, 11)
        self.drvh_metrics_table.setHorizontalHeaderLabels([
            "Structure", "Vol (cm³)",
            "MDR_mean (Gy/s)", "MDR_max (Gy/s)",
            "MDR95 (Gy/s)", "MDR50 (Gy/s)", "MDR5 (Gy/s)", "V_UHDR (%)",
            "DPP_mean (Gy)", "IDR_mean (Gy/s)", "Dose cov.",
        ])
        self.drvh_metrics_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.drvh_metrics_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.drvh_metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        drvh_splitter.addWidget(self.drvh_metrics_table)
        drvh_splitter.setSizes([600, 200])
        drvh_tab_layout.addWidget(drvh_splitter)
        self._right_tabs.addTab(drvh_tab, "DRVH")

        root.addWidget(self._right_tabs, 1)

        # State
        self._dvhs = {}              # name → dict(dose, volume_pct, volume_cc, stats…)
        self._drvhs = {}             # name → dict(dr, volume_pct, volume_cc, dr stats…)
        self._drvh_plot_data = []
        self._block_refresh = False

        # Hover annotations (set up after first plot)
        self._annot = None
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self._drvh_annot = None
        self.drvh_canvas.mpl_connect("motion_notify_event", self._on_drvh_hover)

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

    # ── Machine preset ────────────────────────────────────────────────

    def _on_machine_preset_changed(self, index):
        _, prf, tau = self._machine_presets[index]
        is_custom = prf is None
        if not is_custom:
            self._prf_spin.blockSignals(True)
            self._pulse_us_spin.blockSignals(True)
            self._prf_spin.setValue(prf)
            self._pulse_us_spin.setValue(tau)
            self._prf_spin.blockSignals(False)
            self._pulse_us_spin.blockSignals(False)
        self._prf_spin.setEnabled(is_custom)
        self._pulse_us_spin.setEnabled(is_custom)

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

    @staticmethod
    def _coverage(ct, mask_vtk):
        """Fraction of the structure lying inside the dose grid (TPS-008).

        A cropped TOPAS scorer truncates the mask during resampling, so the
        DVH below may describe only part of the ROI.
        """
        try:
            fraction, _, _ = utils.dose_grid_coverage(
                mask_vtk, ct._dose_origin_lps, ct._dose_spacing, ct._dose_dims
            )
        except Exception:
            return None
        return fraction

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
        coverage = self._coverage(ct, mask_vtk)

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
                "coverage": coverage,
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
            "coverage": coverage,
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
        title = "Differential DVH" if differential else "Cumulative DVH"
        truncated = [
            n for n in self._selected_structure_names()
            if (self._dvhs.get(n, {}).get("coverage") is not None
                and self._dvhs[n]["coverage"] < utils.DOSE_COVERAGE_WARN_THRESHOLD)
        ]
        if truncated:
            # A partly-scored ROI still plots a perfectly plausible curve, so
            # say so on the figure rather than only in the metrics table.
            listed = ", ".join(
                f"{n} {100.0 * self._dvhs[n]['coverage']:.0f} %" for n in truncated[:3]
            )
            if len(truncated) > 3:
                listed += f", +{len(truncated) - 3} more"
            ax.set_title(title, fontsize=13)
            ax.text(
                0.5, 1.005,
                f"⚠ outside the dose grid in part — {listed}",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9, color="#c87800",
            )
        else:
            ax.set_title(title, fontsize=13)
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
                _coverage_text(d.get("coverage")),
            ]
            for c, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                if c == 0:
                    cr, cg, cb = (int(v * 255) for v in d["color"])
                    item.setForeground(QColor(cr, cg, cb))
                _mark_coverage(item, d.get("coverage"), is_coverage_cell=(c == len(row) - 1))
                self.metrics_table.setItem(r, c, item)

    # ── DRVH computation ──────────────────────────────────────────────

    def _recompute_drvh(self):
        ct = self.app.ct_panel
        if not hasattr(ct, "_dose_raw") or ct._dose_raw is None:
            self._drvhs = {}
            self._drvh_plot_data = []
            self._drvh_status_lbl.setText("Load an RTDose first.")
            self._refresh_drvh_plot()
            self._refresh_drvh_metrics_table()
            return
        eff_scale = float(ct.dose_scale_spin.value())
        prf = self._prf_spin.value()          # Hz
        pulse_s = self._pulse_us_spin.value() / 1_000_000.0   # µs → s
        n_pulses = self._n_pulses_spin.value()
        uhdr = self._uhdr_spin.value()

        # Total irradiation time: from first pulse start to last pulse end
        # T_total = (N_p - 1)/PRF + τ  (consensus formula, PMID 32539182)
        T_total = max((n_pulses - 1) / prf + pulse_s, 1e-12) if n_pulses > 0 else pulse_s

        # Push T_total to CT panel so "Dose Rate" display mode can use it
        if hasattr(ct, "_dose_rate_Ttotal"):
            ct._dose_rate_Ttotal = T_total

        new_drvhs = {}
        skipped = []
        for name in self._selected_structure_names():
            try:
                d = self._compute_drvh(name, ct, eff_scale, pulse_s, n_pulses, T_total, uhdr)
            except Exception as exc:
                skipped.append(f"{name} ({exc.__class__.__name__})")
                continue
            if d is None:
                skipped.append(name)
                continue
            new_drvhs[name] = d
        self._drvhs = new_drvhs
        dpp_mean = (eff_scale * float(ct._dose_raw.mean())) / n_pulses if n_pulses > 0 else 0
        msg = (f"{len(new_drvhs)} DRVH(s) — MDR threshold {uhdr:.0f} Gy/s | "
               f"PRF {prf:.0f} Hz, τ {pulse_s*1e6:.2f} µs, Np {n_pulses} | "
               f"T_total {T_total*1000:.1f} ms")
        if skipped:
            msg += f"  •  skipped: {', '.join(skipped[:3])}"
        self._drvh_status_lbl.setText(msg)
        self._refresh_drvh_plot()
        self._refresh_drvh_metrics_table()
        self._right_tabs.setCurrentIndex(1)

    def _compute_drvh(self, name, ct, eff_scale, pulse_s, n_pulses, T_total, uhdr_threshold):
        """Compute DRVH for one structure using mean dose rate (MDR).

        MDR (Gy/s) = D_total / T_total
        T_total = (N_p - 1)/PRF + τ  (consensus formula)
        IDR (Gy/s) = DPP / τ = (D_total/N_p) / τ  (reported separately)
        DPP (Gy)   = D_total / N_p

        UHDR threshold (≥40 Gy/s by convention) is applied to MDR.
        Returns dict or None.
        """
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
        mask = vtk_to_numpy(reslicer.GetOutput().GetPointData().GetScalars())
        mask = mask.reshape((ct._dose_dims[2], ct._dose_dims[1], ct._dose_dims[0])) > 0

        dose_values = ct._dose_raw[mask].astype(np.float64) * eff_scale
        if dose_values.size == 0:
            return None

        sx, sy, sz = ct._dose_spacing
        voxel_cc = (sx * sy * sz) / 1000.0
        volume_cc = float(mask.sum()) * voxel_cc

        # MDR: mean dose rate over the total irradiation time
        mdr_values = dose_values / T_total   # Gy/s
        # IDR and DPP for reporting (not histogrammed)
        idr_mean = float(dose_values.mean()) / n_pulses / max(pulse_s, 1e-12)
        dpp_mean = float(dose_values.mean()) / n_pulses

        v_max = float(mdr_values.max())
        if v_max < 1e-9:
            return None
        bins = np.linspace(0.0, v_max * 1.02, 1025)
        counts, _ = np.histogram(mdr_values, bins=bins)
        cum = np.cumsum(counts[::-1])[::-1]
        total_count = cum[0] if cum[0] > 0 else 1
        volume_pct = cum / total_count * 100.0

        uhdr_mask = mdr_values >= uhdr_threshold
        v_uhdr_pct = float(uhdr_mask.sum()) / mdr_values.size * 100.0

        return {
            "dr": bins[:-1],            # MDR axis (Gy/s)
            "volume_pct": volume_pct,
            "volume_cc": volume_cc,
            "mean_mdr": float(mdr_values.mean()),
            "max_mdr": float(mdr_values.max()),
            "MDR95": float(np.percentile(mdr_values, 5.0)),
            "MDR50": float(np.percentile(mdr_values, 50.0)),
            "MDR5": float(np.percentile(mdr_values, 95.0)),
            "idr_mean": idr_mean,       # Instantaneous DR (Gy/s)
            "dpp_mean": dpp_mean,       # Dose per pulse (Gy)
            "v_uhdr_pct": v_uhdr_pct,   # V_UHDR (%)
            "coverage": self._coverage(ct, mask_vtk),
            "color": s.get("color", (1, 1, 1)),
        }

    def _refresh_drvh_plot(self):
        self.drvh_figure.clear()
        ax = self.drvh_figure.add_subplot(111)
        uhdr = self._uhdr_spin.value()
        self._drvh_plot_data = []
        names = [n for n in self._selected_structure_names() if n in self._drvhs]
        for name in names:
            d = self._drvhs[name]
            xs = d["dr"]
            ys = d["volume_pct"]
            color = tuple(d["color"])
            v_uhdr = d["v_uhdr_pct"]
            label = f"{name} (V_UHDR={v_uhdr:.0f}%)"
            ax.plot(xs, ys, color=color, label=label, linewidth=1.8)
            self._drvh_plot_data.append({"name": name, "x_disp": xs, "y": ys, "color": d["color"]})

        if names:
            ax.axvline(uhdr, color="red", linestyle="--", linewidth=1.2,
                       label=f"UHDR ({uhdr:.0f} Gy/s)")
            x_max = ax.get_xlim()[1]
            if x_max > uhdr:
                ax.axvspan(uhdr, x_max, alpha=0.12, color="red")

        ax.set_xlabel("Dose Rate (Gy/s)")
        ax.set_ylabel("Volume (%)")
        ax.set_xlim(left=0)
        ax.set_ylim(0, 105)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if names:
            ax.legend(loc="upper right", fontsize=8, frameon=False)

        # Hover annotation — fresh per redraw.
        self._drvh_annot = ax.annotate(
            "", xy=(0, 0), xytext=(10, 10),
            textcoords="offset points",
            bbox=dict(boxstyle="round", fc="lightyellow", alpha=0.95),
            arrowprops=dict(arrowstyle="->"),
            fontsize=9,
        )
        self._drvh_annot.set_visible(False)

        self.drvh_figure.tight_layout()
        self.drvh_canvas.draw_idle()

    def _refresh_drvh_metrics_table(self):
        names = [n for n in self._selected_structure_names() if n in self._drvhs]
        self.drvh_metrics_table.setRowCount(len(names))
        for r, name in enumerate(names):
            d = self._drvhs[name]
            row = [
                name,
                f"{d['volume_cc']:.2f}",
                f"{d['mean_mdr']:.2f}",
                f"{d['max_mdr']:.2f}",
                f"{d['MDR95']:.2f}",
                f"{d['MDR50']:.2f}",
                f"{d['MDR5']:.2f}",
                f"{d['v_uhdr_pct']:.1f}",
                f"{d['dpp_mean']:.4f}",
                f"{d['idr_mean']:.1f}",
                _coverage_text(d.get("coverage")),
            ]
            for c, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                if c == 0:
                    cr, cg, cb = (int(v * 255) for v in d["color"])
                    item.setForeground(QColor(cr, cg, cb))
                _mark_coverage(item, d.get("coverage"), is_coverage_cell=(c == len(row) - 1))
                self.drvh_metrics_table.setItem(r, c, item)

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

    def _on_drvh_hover(self, event):
        if not getattr(self, "_drvh_plot_data", None) or self._drvh_annot is None:
            return
        ax = self.drvh_figure.axes[0] if self.drvh_figure.axes else None
        if ax is None or event.inaxes is not ax:
            if self._drvh_annot.get_visible():
                self._drvh_annot.set_visible(False)
                self.drvh_canvas.draw_idle()
            return
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        x_rng = max(x1 - x0, 1e-9)
        y_rng = max(y1 - y0, 1e-9)
        best = None
        for c in self._drvh_plot_data:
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
        if best is None or best[0] > 0.0004:
            if self._drvh_annot.get_visible():
                self._drvh_annot.set_visible(False)
                self.drvh_canvas.draw_idle()
            return
        _, c, i = best
        x = float(c["x_disp"][i])
        y = float(c["y"][i])
        self._drvh_annot.xy = (x, y)
        self._drvh_annot.set_text(
            f"{c['name']}\nDR: {x:.1f} Gy/s\nVolume: {y:.1f} %"
        )
        self._drvh_annot.set_visible(True)
        self.drvh_canvas.draw_idle()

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
                    # An exported curve outlives the panel that flagged it, so
                    # the coverage caveat travels with the data (TPS-008).
                    cov = d.get("coverage")
                    if cov is not None and cov < utils.DOSE_COVERAGE_WARN_THRESHOLD:
                        w.writerow([
                            f"# WARNING: only {100.0 * cov:.1f}% of '{name}' is "
                            "inside the dose grid; this curve describes the "
                            "covered part only"
                        ])
                    for x, y in zip(d["dose"], d["volume_pct"]):
                        w.writerow([f"{x:.4f}", f"{y:.4f}"])
                    w.writerow([])
        except OSError as exc:
            QMessageBox.critical(
                self, "Export failed", f"Could not write CSV:\n{exc}"
            )
            return
        self.app.statusBar().showMessage(f"DVH exported: {path}")

    def _on_export_pdf(self):
        if not self._dvhs:
            QMessageBox.information(self, "No DVHs", "Nothing to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export DVH PDF", "dvh.pdf", "PDF (*.pdf)"
        )
        if not path:
            return
        try:
            from panels.figures import export_dvh_pdf
            title = getattr(self.app, "_current_study_path", None)
            if title:
                from pathlib import Path as _Path
                import yaml as _yaml
                try:
                    title = (_yaml.safe_load(_Path(title).read_text()) or {}).get(
                        "title", _Path(title).stem
                    )
                except Exception:
                    title = _Path(title).stem
            export_dvh_pdf(
                path, self._dvhs, self._plot_data,
                drvhs=self._drvhs,
                drvh_plot_data=self._drvh_plot_data,
                uhdr_threshold=self._uhdr_spin.value(),
                title=title or "",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", f"Could not write PDF:\n{exc}")
            return
        self.app.statusBar().showMessage(f"DVH PDF exported: {path}")

    def _on_export_drvh_csv(self):
        if not self._drvhs:
            QMessageBox.information(self, "No DRVH", "Compute DRVH first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export DRVH CSV", "drvh.csv", "CSV (*.csv)"
        )
        if not path:
            return
        prf = self._prf_spin.value()
        tau_us = self._pulse_us_spin.value()
        n_p = self._n_pulses_spin.value()
        uhdr = self._uhdr_spin.value()
        T_total = max((n_p - 1) / prf + tau_us / 1_000_000.0, 1e-12)
        try:
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["# DRVH export — FLASH TPS"])
                w.writerow(["# PRF (Hz)", prf])
                w.writerow(["# Pulse duration (µs)", tau_us])
                w.writerow(["# N pulses", n_p])
                w.writerow([f"# T_irr (ms)", f"{T_total * 1000:.4f}"])
                w.writerow([f"# UHDR threshold (Gy/s)", uhdr])
                w.writerow([])
                for name, d in self._drvhs.items():
                    w.writerow([f"{name} DR (Gy/s)", f"{name} volume (%)"])
                    cov = d.get("coverage")
                    if cov is not None and cov < utils.DOSE_COVERAGE_WARN_THRESHOLD:
                        w.writerow([
                            f"# WARNING: only {100.0 * cov:.1f}% of '{name}' is "
                            "inside the dose grid; this curve describes the "
                            "covered part only"
                        ])
                    for x, y in zip(d["dr"], d["volume_pct"]):
                        w.writerow([f"{x:.4f}", f"{y:.4f}"])
                    w.writerow([])
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", f"Could not write CSV:\n{exc}")
            return
        self.app.statusBar().showMessage(f"DRVH exported: {path}")
