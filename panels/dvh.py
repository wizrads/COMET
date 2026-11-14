"""DVH panel — dose-volume and dose-rate-volume histograms.

Computes DVH and DRVH curves directly from the scaled dose array displayed
by the CT viewer (``CTViewerPanel._dose_raw * dose_scale_spin``) so histogram
values always match the MPR color wash and isodose contours. Resampled VTK
structure masks and per-structure curves are cached so checkbox toggles,
axis switches, hover readouts, and theme switches redraw instantaneously.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import theme
import utils
from panels.base import BasePanel, NoScrollDoubleSpinBox, NoScrollSpinBox
from panels.figures import (
    UHDR_GREEN,
    apply_mpl_theme,
    export_dvh_pdf,
    format_dose_stat,
    format_volume_cc,
    legible_color,
    style_mpl_toolbar,
)

DOSE_THRESHOLD_GY = 0.01  # sub-clinical noise floor for clinical (>= 1 Gy) plans

_COVERAGE_TIP = (
    "Part of this structure lies outside the dose grid; this row "
    "describes the covered part only."
)


def adaptive_dose_floor(max_scaled_dose: float) -> float:
    """Noise-suppression floor (Gy) scaled to the active dose range (TPS-003).

    Clinical doses (``>= 1 Gy``) keep the ``0.01 Gy`` sub-clinical floor;
    unnormalized low-dose Monte Carlo runs scale the floor to ``0.1 %`` of
    the maximum dose so valid sub-cGy DVH curves never plot blank.
    """
    top = float(max_scaled_dose)
    if top <= 0.0:
        return 0.0
    if top >= 1.0:
        return DOSE_THRESHOLD_GY
    return min(DOSE_THRESHOLD_GY, top * 1e-3)


class DVHPanel(BasePanel):
    """Dose-volume and dose-rate-volume histogram plots + metrics tables."""

    title = "DVH"

    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Sidebar (right) ──────────────────────────────────────────────
        sb_widget = QWidget()
        sb = QVBoxLayout(sb_widget)
        sb.setContentsMargins(8, 8, 8, 8)
        sb.setSpacing(6)

        _, sec_struct = self._collapsible_section("Structures", sb, expanded=True)
        self.struct_list = QListWidget()
        self.struct_list.setMinimumHeight(110)
        self.struct_list.itemChanged.connect(self._on_selection_changed)
        sec_struct.addWidget(self.struct_list)

        self._btn_refresh = QPushButton("Refresh")
        self._btn_refresh.setToolTip("Recompute DVHs from the current CT dose grid.")
        self._btn_refresh.clicked.connect(lambda: self._recompute_all(force=True))
        sec_struct.addWidget(self._btn_refresh)

        self._status_lbl = QLabel("")
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setObjectName("mutedLabel")
        sec_struct.addWidget(self._status_lbl)

        _, sec_disp = self._collapsible_section("Display", sb, expanded=True)
        disp_form = QFormLayout()
        disp_form.setContentsMargins(0, 0, 0, 0)
        disp_form.setSpacing(4)

        self.dose_axis_combo = QComboBox()
        self.dose_axis_combo.addItems(["Absolute (Gy)", "Relative (% of Rx)"])
        self.dose_axis_combo.currentIndexChanged.connect(self._refresh_plot)
        disp_form.addRow("Dose axis:", self.dose_axis_combo)

        self.vol_axis_combo = QComboBox()
        self.vol_axis_combo.addItems(["Relative (%)", "Absolute (cm³)"])
        self.vol_axis_combo.currentIndexChanged.connect(self._refresh_plot)
        disp_form.addRow("Volume axis:", self.vol_axis_combo)

        self.dvh_type_combo = QComboBox()
        self.dvh_type_combo.addItems(["Cumulative", "Differential"])
        self.dvh_type_combo.currentIndexChanged.connect(self._refresh_plot)
        disp_form.addRow("DVH type:", self.dvh_type_combo)
        sec_disp.addLayout(disp_form)

        _, sec_drvh = self._collapsible_section("Dose Rate (DRVH)", sb, expanded=True)
        drvh_form = QFormLayout()
        drvh_form.setContentsMargins(0, 0, 0, 0)
        drvh_form.setSpacing(4)

        self._prf_spin = NoScrollDoubleSpinBox()
        self._prf_spin.setRange(0.1, 10000.0)
        self._prf_spin.setDecimals(1)
        self._prf_spin.setSingleStep(1.0)
        self._prf_spin.setValue(180.0)
        self._prf_spin.setMaximumWidth(110)
        self._prf_spin.setToolTip(
            "Pulse repetition frequency in T = (Pulses − 1) / PRF + τ "
            "(used when Pulses > 1)."
        )
        drvh_form.addRow("Rep. Freq. (Hz):", self._prf_spin)

        self._pulse_us_spin = NoScrollDoubleSpinBox()
        self._pulse_us_spin.setRange(0.01, 10000.0)
        self._pulse_us_spin.setDecimals(2)
        self._pulse_us_spin.setSingleStep(0.1)
        self._pulse_us_spin.setValue(3.2)
        self._pulse_us_spin.setMaximumWidth(110)
        drvh_form.addRow("Pulse (µs):", self._pulse_us_spin)

        self._n_pulses_spin = NoScrollSpinBox()
        self._n_pulses_spin.setRange(1, 100000)
        self._n_pulses_spin.setValue(1)
        self._n_pulses_spin.setMaximumWidth(110)
        self._n_pulses_spin.setToolTip(
            "Number of beam pulses; T = (Pulses − 1) / PRF + τ "
            "(for 1 pulse, T = τ so MDR = IDR = Dose / τ)."
        )
        drvh_form.addRow("Pulses:", self._n_pulses_spin)

        self._uhdr_spin = NoScrollDoubleSpinBox()
        self._uhdr_spin.setRange(0.1, 10000.0)
        self._uhdr_spin.setDecimals(1)
        self._uhdr_spin.setSingleStep(1.0)
        self._uhdr_spin.setValue(40.0)
        self._uhdr_spin.setMaximumWidth(110)
        drvh_form.addRow("UHDR (Gy/s):", self._uhdr_spin)
        sec_drvh.addLayout(drvh_form)

        self._btn_compute_drvh = QPushButton("Compute DRVH")
        self._btn_compute_drvh.setObjectName("primaryButton")
        self._btn_compute_drvh.clicked.connect(
            lambda: self._recompute_drvh(switch_tab=True)
        )
        sec_drvh.addWidget(self._btn_compute_drvh)

        self._drvh_status_lbl = QLabel("")
        self._drvh_status_lbl.setWordWrap(True)
        self._drvh_status_lbl.setObjectName("mutedLabel")
        sec_drvh.addWidget(self._drvh_status_lbl)

        _, sec_exp = self._collapsible_section("Export", sb, expanded=True)
        exp_row = QHBoxLayout()
        exp_row.setSpacing(4)
        self._btn_export = QPushButton("DVH CSV…")
        self._btn_export.clicked.connect(self._on_export_csv)
        exp_row.addWidget(self._btn_export)

        self._btn_export_pdf = QPushButton("PDF…")
        self._btn_export_pdf.setToolTip("Export publication-quality DVH/DRVH PDF.")
        self._btn_export_pdf.clicked.connect(self._on_export_pdf)
        exp_row.addWidget(self._btn_export_pdf)
        sec_exp.addLayout(exp_row)

        self._btn_export_drvh_csv = QPushButton("Export DRVH CSV…")
        self._btn_export_drvh_csv.setToolTip("Export dose-rate histogram curves as CSV.")
        self._btn_export_drvh_csv.clicked.connect(self._on_export_drvh_csv)
        sec_exp.addWidget(self._btn_export_drvh_csv)

        sb.addStretch(1)

        # ── Content area: DVH / DRVH tabs (left) ─────────────────────────
        self._right_tabs = QTabWidget()

        dvh_tab, self.figure, self.canvas, self.toolbar, self.metrics_table = (
            self._build_plot_tab([
                "Structure", "Volume (cm³)",
                "Mean (Gy)", "Max (Gy)", "Min (Gy)",
                "D95 (Gy)", "D50 (Gy)", "D5 (Gy)", "Dose cov.",
            ])
        )
        self._right_tabs.addTab(dvh_tab, "DVH")

        (
            drvh_tab,
            self.drvh_figure,
            self.drvh_canvas,
            self.drvh_toolbar,
            self.drvh_metrics_table,
        ) = self._build_plot_tab([
            "Structure", "Vol (cm³)",
            "MDR_mean (Gy/s)", "MDR_max (Gy/s)",
            "MDR95 (Gy/s)", "MDR50 (Gy/s)", "MDR5 (Gy/s)", "V_UHDR (%)",
            "DPP_mean (Gy)", "IDR_mean (Gy/s)", "Dose cov.",
        ])
        self._right_tabs.addTab(drvh_tab, "DRVH")

        sb_scroll = QScrollArea()
        sb_scroll.setWidget(sb_widget)
        sb_scroll.setWidgetResizable(True)
        sb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        root.addWidget(
            self._make_sidebar_splitter(
                self._right_tabs, sb_scroll, sidebar_side="right"
            )
        )

        # State & caches
        self._dvhs = {}
        self._drvhs = {}
        self._plot_data = []
        self._drvh_plot_data = []
        self._mask_cache = {}
        self._dvh_cache_key = None
        self._block_refresh = False
        self._hover_state = {"dvh": None, "drvh": None}

        self._annot = None
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self._drvh_annot = None
        self.drvh_canvas.mpl_connect("motion_notify_event", self._on_drvh_hover)

        self._style_toolbars()
        self._refresh_plot()
        self._refresh_drvh_plot()

    @staticmethod
    def _build_plot_tab(headers: list[str]):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Vertical)

        plot_container = QWidget()
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(0)
        fig = Figure(figsize=(8, 5))
        canvas = FigureCanvasQTAgg(fig)
        toolbar = NavigationToolbar2QT(canvas, plot_container)
        plot_layout.addWidget(canvas, 1)
        plot_layout.addWidget(toolbar)
        splitter.addWidget(plot_container)

        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        splitter.addWidget(table)
        splitter.setSizes([580, 210])

        layout.addWidget(splitter)
        return tab, fig, canvas, toolbar, table

    def _style_toolbars(self):
        c = theme.current_colors()
        style_mpl_toolbar(self.toolbar, self.canvas, c)
        style_mpl_toolbar(self.drvh_toolbar, self.drvh_canvas, c)

    def on_theme_changed(self):
        """Live-update plots, toolbars, and tables when dark/light mode changes."""
        self._style_toolbars()
        self._refresh_plot()
        self._refresh_metrics_table()
        self._refresh_drvh_plot()
        self._refresh_drvh_metrics_table()

    # ── Lifecycle & public hooks ─────────────────────────────────────────

    def showEvent(self, event):
        super().showEvent(event)
        self._populate_structure_list()
        self._recompute_all(force=False)

    def load_from_ct(self):
        """Pull current CT dose + structures and compute DVHs immediately."""
        self._populate_structure_list()
        self._recompute_all(force=False)
        return bool(self._dvhs)

    # ── Structure list ───────────────────────────────────────────────────

    def _populate_structure_list(self):
        ct = self.app.ct_panel
        self._block_refresh = True
        prev_state = {
            self.struct_list.item(i).text(): (
                self.struct_list.item(i).checkState() == Qt.Checked
            )
            for i in range(self.struct_list.count())
        }
        self.struct_list.clear()
        for name, s in ct.structures.items():
            it = QListWidgetItem(name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            checked = prev_state.get(name, True)
            it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            r, g, b = (int(c * 255) for c in s.get("color", (1, 1, 1)))
            pix = QPixmap(14, 14)
            pix.fill(QColor(r, g, b))
            it.setIcon(QIcon(pix))
            self.struct_list.addItem(it)
        self._block_refresh = False

    def _on_selection_changed(self, _item):
        if self._block_refresh:
            return
        self._refresh_plot()
        self._refresh_metrics_table()
        if self._drvhs:
            self._refresh_drvh_plot()
            self._refresh_drvh_metrics_table()

    def _selected_structure_names(self):
        return [
            self.struct_list.item(i).text()
            for i in range(self.struct_list.count())
            if self.struct_list.item(i).checkState() == Qt.Checked
        ]

    # ── Cached mask resampling & DVH computation ─────────────────────────

    def _get_resampled_mask(self, name, mask_vtk, ct):
        scalars = mask_vtk.GetPointData().GetScalars()
        s_mtime = int(scalars.GetMTime()) if scalars is not None else 0
        key = (
            id(mask_vtk),
            int(mask_vtk.GetMTime()),
            s_mtime,
            tuple(float(v) for v in ct._dose_origin_lps),
            tuple(float(v) for v in ct._dose_spacing),
            tuple(int(v) for v in ct._dose_dims),
        )
        cached = self._mask_cache.get(name)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        mask, coverage = utils.resample_mask_to_dose(
            mask_vtk, ct._dose_origin_lps, ct._dose_spacing, ct._dose_dims
        )
        self._mask_cache[name] = (key, mask, float(coverage))
        return mask, float(coverage)

    def _build_cache_key(self, ct, eff_scale: float):
        dose_raw = ct._dose_raw
        if dose_raw.size == 0:
            probe = 0.0
        elif dose_raw.size <= 4_000_000:
            probe = float(dose_raw.sum())
        else:
            probe = float(dose_raw[::4, ::4, ::4].sum())
        struct_sig = []
        for n, s in ct.structures.items():
            m = s.get("vtk_mask")
            sc = m.GetPointData().GetScalars() if m is not None else None
            struct_sig.append((
                n,
                id(m),
                int(m.GetMTime()) if m is not None else 0,
                int(sc.GetMTime()) if sc is not None else 0,
                tuple(float(v) for v in s.get("color", (1, 1, 1))),
            ))
        return (
            id(dose_raw),
            dose_raw.shape,
            probe,
            eff_scale,
            tuple(float(v) for v in ct._dose_origin_lps),
            tuple(float(v) for v in ct._dose_spacing),
            tuple(int(v) for v in ct._dose_dims),
            tuple(struct_sig),
        )

    def _recompute_all(self, force: bool = False):
        ct = self.app.ct_panel
        if getattr(ct, "_dose_raw", None) is None:
            self._dvhs = {}
            self._drvhs = {}
            self._drvh_plot_data = []
            self._dvh_cache_key = None
            self._mask_cache.clear()
            self._status_lbl.setText("Load an RTDose to view DVHs.")
            self._refresh_plot()
            self._refresh_metrics_table()
            self._refresh_drvh_plot()
            self._refresh_drvh_metrics_table()
            return

        if force:
            self._mask_cache.clear()
        else:
            stale = set(self._mask_cache) - set(ct.structures)
            for k in stale:
                self._mask_cache.pop(k, None)

        eff_scale = (
            float(ct.dose_scale_spin.value())
            if hasattr(ct, "dose_scale_spin")
            else 1.0
        )
        cache_key = self._build_cache_key(ct, eff_scale)
        if not force and cache_key == self._dvh_cache_key:
            self._refresh_plot()
            self._refresh_metrics_table()
            return

        new_dvhs = {}
        skipped = []
        for name in ct.structures:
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
        self._dvh_cache_key = cache_key
        scale_txt = format_dose_stat(eff_scale) if eff_scale < 0.01 else f"{eff_scale:.3f}"
        msg = f"{len(new_dvhs)} DVH(s) · scale ×{scale_txt}"
        if skipped:
            msg += f" · skipped: {', '.join(skipped[:3])}"
            if len(skipped) > 3:
                msg += f" +{len(skipped) - 3}"
        self._status_lbl.setText(msg)
        self._refresh_plot()
        self._refresh_metrics_table()
        if self._drvhs:
            self._recompute_drvh(switch_tab=False)

    def _compute_dvh(self, name, ct, eff_scale: float):
        """Compute cumulative DVH and statistics for one structure."""
        s = ct.structures[name]
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return None

        mask, coverage = self._get_resampled_mask(name, mask_vtk, ct)
        if not mask.any():
            return None

        values = ct._dose_raw[mask].astype(np.float64) * eff_scale
        n_voxels = int(values.size)
        sx, sy, sz = ct._dose_spacing
        volume_cc = n_voxels * (float(sx) * float(sy) * float(sz) / 1000.0)

        v_max = float(values.max())
        v_min = float(values.min())
        v_mean = float(values.mean())
        color = tuple(float(v) for v in s.get("color", (1, 1, 1)))

        if v_max <= 0.0:
            return {
                "dose": np.array([0.0, 1e-9]),
                "volume_pct": np.array([100.0, 100.0]),
                "volume_cc": volume_cc,
                "mean": 0.0, "max": 0.0, "min": 0.0,
                "D95": 0.0, "D50": 0.0, "D5": 0.0,
                "coverage": coverage,
                "color": color,
            }

        n_bins = 1024
        bin_edges = np.linspace(0.0, v_max * 1.02, n_bins + 1)
        diff_counts, _ = np.histogram(values, bins=bin_edges)
        cum_counts = np.concatenate([np.cumsum(diff_counts[::-1])[::-1], [0.0]])
        volume_pct = 100.0 * cum_counts / max(n_voxels, 1)

        d95, d50, d5 = (float(v) for v in np.percentile(values, [5.0, 50.0, 95.0]))
        return {
            "dose": bin_edges,
            "volume_pct": volume_pct,
            "volume_cc": volume_cc,
            "mean": v_mean, "max": v_max, "min": v_min,
            "D95": d95, "D50": d50, "D5": d5,
            "coverage": coverage,
            "color": color,
        }

    # ── DVH plot & metrics table ─────────────────────────────────────────

    @staticmethod
    def _make_annot(ax, c: dict):
        annot = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(10, 10),
            textcoords="offset points",
            color=c["text"],
            bbox=dict(
                boxstyle="round,pad=0.4",
                fc=c["card_hi"],
                ec=c["border_hi"],
                lw=0.8,
                alpha=0.95,
            ),
            arrowprops=dict(arrowstyle="->", color=c["muted"], lw=0.8),
            fontsize=8.5,
        )
        annot.set_visible(False)
        return annot

    def _refresh_plot(self):
        c = theme.current_colors()
        is_light = theme.current_mode() == "light"

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        apply_mpl_theme(self.figure, ax, c)

        ct = self.app.ct_panel
        rx = float(getattr(ct, "prescription_dose", 0.0) or 0.0)
        rel_dose = self.dose_axis_combo.currentIndex() == 1
        use_rel_dose = rel_dose and rx > 0
        rel_vol = self.vol_axis_combo.currentIndex() == 0
        differential = self.dvh_type_combo.currentIndex() == 1

        selected = [n for n in self._selected_structure_names() if n in self._dvhs]
        max_scaled_dose = max(
            (self._dvhs[n]["max"] for n in selected), default=0.0
        )
        dose_floor = adaptive_dose_floor(max_scaled_dose)

        any_drawn = False
        max_meaningful_dose = 0.0
        self._plot_data = []

        for name in selected:
            d = self._dvhs[name]
            if d["max"] <= 0.0:
                continue
            x = d["dose"]
            if differential:
                if x.size < 2:
                    continue
                y = -np.gradient(d["volume_pct"], x)
                if not rel_vol:
                    y = y * d["volume_cc"] / 100.0
            else:
                y = d["volume_pct"]
                if not rel_vol:
                    y = y * d["volume_cc"] / 100.0

            mask = x >= dose_floor
            xp, yp = x[mask], y[mask]
            if xp.size == 0:
                continue
            x_disp = (100.0 * xp / rx) if use_rel_dose else xp
            color = legible_color(d["color"], light_bg=is_light)
            ax.plot(x_disp, yp, color=color, linewidth=1.9, label=name)
            any_drawn = True
            max_meaningful_dose = max(max_meaningful_dose, float(xp.max()))
            self._plot_data.append({
                "name": name,
                "x": xp,
                "y": yp,
                "x_disp": x_disp,
                "color": d["color"],
            })

        ax.set_xlabel("Dose (% of Rx)" if use_rel_dose else "Dose (Gy)", fontsize=10.5)
        ax.set_ylabel(
            ("Volume (%)" if rel_vol else "Volume (cm³)")
            + ("/Gy" if differential else ""),
            fontsize=10.5,
        )
        ax.set_title(
            "Differential DVH" if differential else "Cumulative DVH",
            fontsize=11.5,
            pad=8,
        )

        if any_drawn:
            leg = ax.legend(loc="upper right", fontsize=8.5, frameon=False)
            for txt in leg.get_texts():
                txt.set_color(c["text"])

            x_max = max_meaningful_dose * 1.02
            if use_rel_dose:
                x_max = 100.0 * x_max / rx
            if x_max > 0:
                ax.set_xlim(0.0, x_max)
            if rel_vol and not differential:
                ax.set_ylim(-1.0, 102.0)
            else:
                ax.set_ylim(bottom=0.0)
            if rx > 0 and (use_rel_dose or rx <= max_meaningful_dose * 1.5):
                ax.axvline(
                    100.0 if use_rel_dose else rx,
                    color=c["warn"],
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.7,
                    label="_nolegend_",
                )
        else:
            ax.text(
                0.5, 0.5,
                "No DVH data\nLoad CT, structures, and RTDose to view histograms.",
                ha="center", va="center",
                fontsize=11,
                color=c["muted"],
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])

        self._annot = self._make_annot(ax, c)
        self._hover_state["dvh"] = None
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _populate_table(self, table: QTableWidget, names: list[str], source: dict, row_fn):
        c = theme.current_colors()
        is_light = theme.current_mode() == "light"
        warn_qcolor = QColor(c["warn"])

        table.setRowCount(len(names))
        for r, name in enumerate(names):
            d = source[name]
            vals = row_fn(name, d)
            for col, val in enumerate(vals):
                item = QTableWidgetItem(str(val))
                if col == 0:
                    cr, cg, cb = (
                        int(v * 255)
                        for v in legible_color(d["color"], light_bg=is_light)
                    )
                    item.setForeground(QColor(cr, cg, cb))
                elif col == len(vals) - 1 and d["coverage"] < utils.DOSE_COVERAGE_WARN_THRESHOLD:
                    item.setForeground(warn_qcolor)
                    item.setToolTip(_COVERAGE_TIP)
                table.setItem(r, col, item)

    def _refresh_metrics_table(self):
        names = [n for n in self._selected_structure_names() if n in self._dvhs]
        self._populate_table(
            self.metrics_table,
            names,
            self._dvhs,
            lambda name, d: [
                name,
                format_volume_cc(d["volume_cc"]),
                format_dose_stat(d["mean"], 3),
                format_dose_stat(d["max"], 3),
                format_dose_stat(d["min"], 3),
                format_dose_stat(d["D95"], 3),
                format_dose_stat(d["D50"], 3),
                format_dose_stat(d["D5"], 3),
                f"{100.0 * d['coverage']:.1f} %",
            ],
        )

    # ── DRVH computation, plot & table ───────────────────────────────────

    def _recompute_drvh(self, switch_tab: bool = True):
        ct = self.app.ct_panel
        if getattr(ct, "_dose_raw", None) is None:
            self._drvhs = {}
            self._drvh_plot_data = []
            self._drvh_status_lbl.setText("Load an RTDose first.")
            self._refresh_drvh_plot()
            self._refresh_drvh_metrics_table()
            return

        eff_scale = (
            float(ct.dose_scale_spin.value())
            if hasattr(ct, "dose_scale_spin")
            else 1.0
        )
        prf = self._prf_spin.value()
        pulse_s = self._pulse_us_spin.value() / 1_000_000.0
        n_pulses = self._n_pulses_spin.value()
        uhdr = self._uhdr_spin.value()

        # Consensus total irradiation time: T_total = (N_p - 1)/PRF + tau
        T_total = max((n_pulses - 1) / prf + pulse_s, 1e-12) if n_pulses > 0 else pulse_s
        if hasattr(ct, "_dose_rate_Ttotal"):
            ct._dose_rate_Ttotal = T_total

        new_drvhs = {}
        skipped = []
        for name in ct.structures:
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
        if T_total < 1e-3:
            t_txt = f"{T_total * 1e6:.2f} µs"
        elif T_total < 1.0:
            t_txt = f"{T_total * 1e3:.2f} ms"
        else:
            t_txt = f"{T_total:.3f} s"
        msg = (
            f"{len(new_drvhs)} DRVH(s) · UHDR {uhdr:.0f} Gy/s · "
            f"PRF {prf:.0f} Hz, τ {pulse_s * 1e6:.2f} µs, Np {n_pulses} "
            f"(T {t_txt})"
        )
        if skipped:
            msg += f" · skipped: {', '.join(skipped[:3])}"
        self._drvh_status_lbl.setText(msg)
        self._refresh_drvh_plot()
        self._refresh_drvh_metrics_table()
        if switch_tab:
            self._right_tabs.setCurrentIndex(1)

    def _compute_drvh(self, name, ct, eff_scale, pulse_s, n_pulses, T_total, uhdr_threshold):
        """Compute mean-dose-rate histogram (MDR = D_total / T_total) for one ROI."""
        s = ct.structures[name]
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return None

        mask, coverage = self._get_resampled_mask(name, mask_vtk, ct)
        if not mask.any():
            return None

        dose_values = ct._dose_raw[mask].astype(np.float64) * eff_scale
        if dose_values.size == 0:
            return None

        sx, sy, sz = ct._dose_spacing
        volume_cc = float(mask.sum()) * (float(sx) * float(sy) * float(sz) / 1000.0)
        mdr_values = dose_values / T_total
        dpp_mean = float(dose_values.mean()) / max(n_pulses, 1)
        idr_mean = dpp_mean / max(pulse_s, 1e-12)

        v_max = float(mdr_values.max())
        color = tuple(float(v) for v in s.get("color", (1, 1, 1)))
        if v_max <= 0.0:
            return None

        bins = np.linspace(0.0, v_max * 1.02, 1025)
        counts, _ = np.histogram(mdr_values, bins=bins)
        cum = np.cumsum(counts[::-1])[::-1]
        volume_pct = cum / max(int(cum[0]), 1) * 100.0
        v_uhdr_pct = float((mdr_values >= uhdr_threshold).sum()) / mdr_values.size * 100.0
        mdr95, mdr50, mdr5 = (
            float(v) for v in np.percentile(mdr_values, [5.0, 50.0, 95.0])
        )

        return {
            "dr": bins[:-1],
            "volume_pct": volume_pct,
            "volume_cc": volume_cc,
            "mean_mdr": float(mdr_values.mean()),
            "max_mdr": v_max,
            "MDR95": mdr95,
            "MDR50": mdr50,
            "MDR5": mdr5,
            "idr_mean": idr_mean,
            "dpp_mean": dpp_mean,
            "v_uhdr_pct": v_uhdr_pct,
            "coverage": coverage,
            "color": color,
        }

    def _refresh_drvh_plot(self):
        c = theme.current_colors()
        is_light = theme.current_mode() == "light"

        self.drvh_figure.clear()
        ax = self.drvh_figure.add_subplot(111)
        apply_mpl_theme(self.drvh_figure, ax, c)

        uhdr = self._uhdr_spin.value()
        self._drvh_plot_data = []
        names = [n for n in self._selected_structure_names() if n in self._drvhs]

        for name in names:
            d = self._drvhs[name]
            xs, ys = d["dr"], d["volume_pct"]
            color = legible_color(d["color"], light_bg=is_light)
            label = f"{name} (V_UHDR={d['v_uhdr_pct']:.0f}%)"
            ax.plot(xs, ys, color=color, label=label, linewidth=1.8)
            self._drvh_plot_data.append({
                "name": name, "x_disp": xs, "y": ys, "color": d["color"],
            })

        ax.set_xlabel("Dose Rate (Gy/s)", fontsize=10.5)
        ax.set_ylabel("Volume (%)", fontsize=10.5)
        ax.set_title("Dose-Rate Volume Histogram (MDR)", fontsize=11.5, pad=8)

        if names:
            ax.axvline(
                uhdr,
                color=UHDR_GREEN,
                linestyle="--",
                linewidth=1.2,
                label=f"UHDR ({uhdr:.0f} Gy/s)",
            )
            x_max = ax.get_xlim()[1]
            if x_max > uhdr:
                ax.axvspan(uhdr, x_max, alpha=0.12, color=UHDR_GREEN)
            ax.set_xlim(left=0.0)
            ax.set_ylim(-1.0, 102.0)
            leg = ax.legend(loc="upper right", fontsize=8.5, frameon=False)
            for txt in leg.get_texts():
                txt.set_color(c["text"])
        else:
            ax.text(
                0.5, 0.5,
                "No DRVH data\nClick Compute DRVH in the sidebar to evaluate dose rates.",
                ha="center", va="center",
                fontsize=11,
                color=c["muted"],
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])

        self._drvh_annot = self._make_annot(ax, c)
        self._hover_state["drvh"] = None
        self.drvh_figure.tight_layout()
        self.drvh_canvas.draw_idle()

    def _refresh_drvh_metrics_table(self):
        names = [n for n in self._selected_structure_names() if n in self._drvhs]
        self._populate_table(
            self.drvh_metrics_table,
            names,
            self._drvhs,
            lambda name, d: [
                name,
                format_volume_cc(d["volume_cc"]),
                format_dose_stat(d["mean_mdr"], 2),
                format_dose_stat(d["max_mdr"], 2),
                format_dose_stat(d["MDR95"], 2),
                format_dose_stat(d["MDR50"], 2),
                format_dose_stat(d["MDR5"], 2),
                f"{d['v_uhdr_pct']:.1f}",
                format_dose_stat(d["dpp_mean"], 4),
                format_dose_stat(d["idr_mean"], 1),
                f"{100.0 * d['coverage']:.1f} %",
            ],
        )

    # ── Hover tooltips ───────────────────────────────────────────────────

    def _update_hover(self, event, fig, canvas, annot, plot_data, key: str, fmt_fn):
        if not plot_data or annot is None or not fig.axes:
            return
        ax = fig.axes[0]
        if event.inaxes is not ax or event.xdata is None or event.ydata is None:
            if annot.get_visible():
                annot.set_visible(False)
                self._hover_state[key] = None
                canvas.draw_idle()
            return

        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        x_rng = max(x1 - x0, 1e-12)
        y_rng = max(y1 - y0, 1e-12)

        best = None
        for c in plot_data:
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
            if annot.get_visible():
                annot.set_visible(False)
                self._hover_state[key] = None
                canvas.draw_idle()
            return

        _, curve, idx = best
        token = (curve["name"], idx)
        if self._hover_state[key] == token and annot.get_visible():
            return
        self._hover_state[key] = token
        x = float(curve["x_disp"][idx])
        y = float(curve["y"][idx])
        annot.xy = (x, y)
        annot.set_text(fmt_fn(curve["name"], x, y))
        annot.set_visible(True)
        canvas.draw_idle()

    def _on_hover(self, event):
        rx = float(getattr(self.app.ct_panel, "prescription_dose", 0.0) or 0.0)
        use_rel_dose = (self.dose_axis_combo.currentIndex() == 1) and rx > 0
        rel_vol = self.vol_axis_combo.currentIndex() == 0
        x_unit = "% of Rx" if use_rel_dose else "Gy"
        y_unit = "%" if rel_vol else "cm³"

        def _fmt(name, x, y):
            x_txt = f"{x:.2f}" if use_rel_dose else format_dose_stat(x, 3)
            return f"{name}\nDose: {x_txt} {x_unit}\nVolume: {y:.2f} {y_unit}"

        self._update_hover(
            event, self.figure, self.canvas, self._annot, self._plot_data, "dvh", _fmt
        )

    def _on_drvh_hover(self, event):
        def _fmt(name, x, y):
            return f"{name}\nDR: {format_dose_stat(x, 1)} Gy/s\nVolume: {y:.1f} %"

        self._update_hover(
            event,
            self.drvh_figure,
            self.drvh_canvas,
            self._drvh_annot,
            self._drvh_plot_data,
            "drvh",
            _fmt,
        )

    # ── Export ───────────────────────────────────────────────────────────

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
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                for name, d in self._dvhs.items():
                    w.writerow([f"{name} dose (Gy)", f"{name} volume (%)"])
                    for x, y in zip(d["dose"], d["volume_pct"]):
                        w.writerow([f"{x:.6g}", f"{y:.4f}"])
                    w.writerow([])
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", f"Could not write CSV:\n{exc}")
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
            title = getattr(self.app, "_current_study_path", None)
            if title:
                import yaml

                p = Path(title)
                try:
                    title = (yaml.safe_load(p.read_text()) or {}).get("title", p.stem)
                except Exception:
                    title = p.stem
            rx = float(getattr(self.app.ct_panel, "prescription_dose", 0.0) or 0.0)
            use_rel_dose = (self.dose_axis_combo.currentIndex() == 1) and rx > 0
            rel_vol = self.vol_axis_combo.currentIndex() == 0
            differential = self.dvh_type_combo.currentIndex() == 1
            xlabel = "Dose (% of Rx)" if use_rel_dose else "Dose (Gy)"
            ylabel = ("Volume (%)" if rel_vol else "Volume (cm³)") + (
                "/Gy" if differential else ""
            )
            selected_dvhs = {
                n: self._dvhs[n]
                for n in self._selected_structure_names()
                if n in self._dvhs
            } or self._dvhs
            selected_drvhs = {
                n: self._drvhs[n]
                for n in self._selected_structure_names()
                if n in self._drvhs
            } or self._drvhs
            export_dvh_pdf(
                path,
                selected_dvhs,
                self._plot_data,
                drvhs=selected_drvhs,
                drvh_plot_data=self._drvh_plot_data,
                uhdr_threshold=self._uhdr_spin.value(),
                title=title or "",
                xlabel=xlabel,
                ylabel=ylabel,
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
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["# DRVH export — FLASH TPS"])
                w.writerow(["# PRF (Hz)", prf])
                w.writerow(["# Pulse duration (us)", tau_us])
                w.writerow(["# N pulses", n_p])
                w.writerow(["# T_irr (ms)", f"{T_total * 1000:.4f}"])
                w.writerow(["# UHDR threshold (Gy/s)", uhdr])
                w.writerow([])
                for name, d in self._drvhs.items():
                    w.writerow([f"{name} DR (Gy/s)", f"{name} volume (%)"])
                    for x, y in zip(d["dr"], d["volume_pct"]):
                        w.writerow([f"{x:.6g}", f"{y:.4f}"])
                    w.writerow([])
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", f"Could not write CSV:\n{exc}")
            return
        self.app.statusBar().showMessage(f"DRVH exported: {path}")
