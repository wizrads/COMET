"""DVH panel — dose-volume and dose-rate-volume histograms.

Computes DVH and DRVH curves directly from the scaled dose array displayed
by the CT viewer (``CTViewerPanel._dose_raw * dose_scale_spin``) so histogram
values always match the MPR color wash and isodose contours. Resampled VTK
structure masks and per-structure curves are cached so checkbox toggles,
axis switches, table-row curve highlighting, live DRVH parameter edits,
crosshair hover readouts, and theme switches redraw instantaneously.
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
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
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
    CLINICAL_FONT_STACK,
    DVH_X_PAD_FRAC,
    DVH_Y_BOTTOM_PCT,
    UHDR_GREEN,
    apply_mpl_theme,
    export_dvh_pdf,
    format_dose_stat,
    format_volume_cc,
    legible_color,
    safe_tight_layout,
    style_mpl_toolbar,
)
from panels.uncertainty import (
    compute_dvh_uncertainty_bands,
    effective_gy_scale,
    infield_uncertainty_summary,
)

DOSE_THRESHOLD_GY = 0.01  # sub-clinical noise floor for clinical (>= 1 Gy) plans

_COVERAGE_TIP = (
    "Part of this structure lies outside the scored dose grid; "
    "statistics reflect the covered volume fraction only."
)

_DVH_COLUMNS = [
    ("Structure", "Evaluated structure (ROI) — click row to highlight curve"),
    ("Vol (cm³)", "Evaluated structure volume inside the dose grid (cm³)"),
    ("Mean (Gy)", "Mean structure dose (Gy)"),
    ("Max (Gy)", "Maximum structure point dose (Gy)"),
    ("Min (Gy)", "Minimum structure point dose (Gy)"),
    ("D95 (Gy)", "Dose covering 95% of structure volume (Gy)"),
    ("D50 (Gy)", "Median dose covering 50% of structure volume (Gy)"),
    ("D5 (Gy)", "Near-maximum dose covering 5% of structure volume (Gy)"),
    ("MC ±1σ", "Mean voxel Monte Carlo 1-sigma statistical uncertainty (Gy)"),
    ("Coverage", "Fraction of structure volume inside the scored dose grid (%)"),
]

_DRVH_COLUMNS = [
    ("Structure", "Evaluated structure (ROI) — click row to highlight curve"),
    ("Vol (cm³)", "Evaluated structure volume inside the dose grid (cm³)"),
    ("Mean (Gy/s)", "Mean dose rate MDR = Dose / T_total (Gy/s)"),
    ("Max (Gy/s)", "Maximum dose rate (Gy/s)"),
    ("DR95 (Gy/s)", "Dose rate covering 95% of structure volume (Gy/s)"),
    ("DR50 (Gy/s)", "Median dose rate covering 50% of structure volume (Gy/s)"),
    ("DR5 (Gy/s)", "Near-maximum dose rate covering 5% of structure volume (Gy/s)"),
    ("UHDR (%)", "Structure volume fraction receiving at least the UHDR threshold (%)"),
    ("DPP (Gy)", "Mean dose per pulse (Gy/pulse)"),
    ("IDR (Gy/s)", "Mean instantaneous intra-pulse dose rate (Gy/s)"),
    ("MC ±1σ", "Mean voxel Monte Carlo 1-sigma dose-rate uncertainty (Gy/s)"),
    ("Coverage", "Fraction of structure volume inside the scored dose grid (%)"),
]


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


def _make_swatch_icon(rgb: tuple[float, float, float], border_hex: str, size: int = 12) -> QIcon:
    """Render a crisp antialiased rounded color swatch icon."""
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing, True)
    r, g, b = (int(round(max(0.0, min(1.0, float(v))) * 255)) for v in rgb[:3])
    painter.setBrush(QBrush(QColor(r, g, b)))
    painter.setPen(QPen(QColor(border_hex), 0.9))
    painter.drawRoundedRect(QRectF(1.0, 1.0, size - 2.0, size - 2.0), 2.5, 2.5)
    painter.end()
    return QIcon(pix)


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
        self._btn_refresh.setToolTip("Recompute histograms from the current CT dose grid.")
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
        disp_form.addRow("Histogram:", self.dvh_type_combo)
        sec_disp.addLayout(disp_form)

        self.show_unc_cb = QCheckBox("Show ±1σ bands")
        self.show_unc_cb.setChecked(True)
        self.show_unc_cb.setToolTip(
            "Show Monte Carlo 1-sigma statistical confidence ribbons when companion uncertainty is loaded."
        )
        self.show_unc_cb.toggled.connect(self._on_unc_bands_toggled)
        sec_disp.addWidget(self.show_unc_cb)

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
        drvh_form.addRow("PRF (Hz):", self._prf_spin)

        self._pulse_us_spin = NoScrollDoubleSpinBox()
        self._pulse_us_spin.setRange(0.01, 10000.0)
        self._pulse_us_spin.setDecimals(2)
        self._pulse_us_spin.setSingleStep(0.1)
        self._pulse_us_spin.setValue(3.2)
        self._pulse_us_spin.setMaximumWidth(110)
        self._pulse_us_spin.setToolTip("Single-pulse duration τ (µs).")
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
        self._uhdr_spin.setToolTip("FLASH ultra-high dose-rate threshold (Gy/s).")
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
        self._btn_export = QPushButton("Export CSV…")
        self._btn_export.setToolTip("Export DVH curves as CSV.")
        self._btn_export.clicked.connect(self._on_export_csv)
        exp_row.addWidget(self._btn_export)

        self._btn_export_pdf = QPushButton("Export PDF…")
        self._btn_export_pdf.setToolTip("Export publication-quality DVH and DRVH PDF.")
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
            self._build_plot_tab(_DVH_COLUMNS)
        )
        self._right_tabs.addTab(dvh_tab, "DVH")

        (
            drvh_tab,
            self.drvh_figure,
            self.drvh_canvas,
            self.drvh_toolbar,
            self.drvh_metrics_table,
        ) = self._build_plot_tab(_DRVH_COLUMNS)
        self.drvh_table = self.drvh_metrics_table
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
        self._highlighted_struct: str | None = None
        self._hover_state = {"dvh": None, "drvh": None}
        self._home_limits = {"dvh": None, "drvh": None}
        self._dvh_curve_lines: dict[str, object] = {}
        self._drvh_curve_lines: dict[str, object] = {}
        self._dvh_band_polys: dict[str, object] = {}
        self._drvh_band_polys: dict[str, object] = {}

        self._annot = None
        self._dvh_crosshair = None
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.canvas.mpl_connect(
            "scroll_event",
            lambda ev: self._on_plot_scroll(ev, self.figure, self.canvas, "dvh"),
        )
        self.canvas.mpl_connect(
            "button_press_event",
            lambda ev: self._on_plot_click(ev, self.figure, self.canvas, "dvh"),
        )

        self._drvh_annot = None
        self._drvh_crosshair = None
        self.drvh_canvas.mpl_connect("motion_notify_event", self._on_drvh_hover)
        self.drvh_canvas.mpl_connect(
            "scroll_event",
            lambda ev: self._on_plot_scroll(ev, self.drvh_figure, self.drvh_canvas, "drvh"),
        )
        self.drvh_canvas.mpl_connect(
            "button_press_event",
            lambda ev: self._on_plot_click(ev, self.drvh_figure, self.drvh_canvas, "drvh"),
        )

        # Table <-> curve interactive highlighting
        self.metrics_table.cellClicked.connect(
            lambda r, c: self._on_table_row_clicked(self.metrics_table, r, c)
        )
        self.drvh_metrics_table.cellClicked.connect(
            lambda r, c: self._on_table_row_clicked(self.drvh_metrics_table, r, c)
        )

        # Live reactive DRVH updates
        for spin in (
            self._prf_spin,
            self._pulse_us_spin,
            self._n_pulses_spin,
            self._uhdr_spin,
        ):
            spin.valueChanged.connect(self._on_drvh_params_changed)
        self._right_tabs.currentChanged.connect(self._on_tab_changed)

        self._style_toolbars()
        self._refresh_plot()
        self._refresh_drvh_plot()

    @staticmethod
    def _build_plot_tab(columns: list[tuple[str, str]]):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Vertical)

        plot_container = QWidget()
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(0)
        fig = Figure(figsize=(8.0, 5.0))
        canvas = FigureCanvasQTAgg(fig)
        toolbar = NavigationToolbar2QT(canvas, plot_container)
        plot_layout.addWidget(canvas, 1)
        plot_layout.addWidget(toolbar)
        splitter.addWidget(plot_container)

        table = QTableWidget(0, len(columns))
        for col, (label, tip) in enumerate(columns):
            hdr_item = QTableWidgetItem(label)
            hdr_item.setToolTip(tip)
            hdr_item.setTextAlignment(
                (Qt.AlignLeft | Qt.AlignVCenter)
                if col == 0
                else (Qt.AlignRight | Qt.AlignVCenter)
            )
            table.setHorizontalHeaderItem(col, hdr_item)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setWordWrap(False)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(26)

        hdr = table.horizontalHeader()
        hdr.setMinimumSectionSize(52)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for col in range(1, len(columns)):
            hdr.setSectionResizeMode(col, QHeaderView.Stretch)

        splitter.addWidget(table)
        splitter.setSizes([580, 210])

        layout.addWidget(splitter)
        return tab, fig, canvas, toolbar, table

    def _style_toolbars(self):
        c = theme.current_colors()
        style_mpl_toolbar(self.toolbar, self.canvas, c)
        style_mpl_toolbar(self.drvh_toolbar, self.drvh_canvas, c)

    def on_theme_changed(self):
        """Live-update plots, toolbars, swatches, and tables when theme toggles."""
        self._style_toolbars()
        self._populate_structure_list()
        self._refresh_plot()
        self._refresh_metrics_table()
        self._refresh_drvh_plot()
        self._refresh_drvh_metrics_table()

    # ── Lifecycle & public hooks ─────────────────────────────────────────

    def showEvent(self, event):
        super().showEvent(event)
        self._populate_structure_list()
        self._recompute_all(force=False)
        if self._right_tabs.currentIndex() == 1 and not self._drvhs:
            self._maybe_auto_compute_drvh()

    def load_from_ct(self):
        """Pull current CT dose + structures and compute DVHs immediately."""
        self._populate_structure_list()
        self._recompute_all(force=False)
        return bool(self._dvhs)

    def _maybe_auto_compute_drvh(self):
        ct = self.app.ct_panel
        if getattr(ct, "_dose_raw", None) is not None and ct.structures:
            self._recompute_drvh(switch_tab=False)

    def _on_drvh_params_changed(self, *_args):
        ct = self.app.ct_panel
        if getattr(ct, "_dose_raw", None) is not None and ct.structures:
            self._recompute_drvh(switch_tab=False)

    def _on_tab_changed(self, idx: int):
        if idx == 1 and not self._drvhs:
            self._maybe_auto_compute_drvh()

    # ── Structure list & table-curve highlighting ────────────────────────

    def _populate_structure_list(self):
        ct = self.app.ct_panel
        c = theme.current_colors()
        is_light = theme.current_mode() == "light"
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
            rgb = legible_color(s.get("color", (1, 1, 1)), light_bg=is_light)
            it.setIcon(_make_swatch_icon(rgb, c["border_hi"], size=13))
            self.struct_list.addItem(it)
        self._block_refresh = False

    def _on_selection_changed(self, _item):
        if self._block_refresh:
            return
        selected = set(self._selected_structure_names())
        if self._highlighted_struct and self._highlighted_struct not in selected:
            self._highlighted_struct = None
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

    def _on_table_row_clicked(self, table: QTableWidget, row: int, _col: int):
        item = table.item(row, 0)
        if item is None:
            return
        name = item.data(Qt.UserRole) or item.text()
        if self._highlighted_struct == name:
            self._highlighted_struct = None
        else:
            self._highlighted_struct = name
        self._sync_table_highlight_selection()
        self._apply_curve_highlight()

    def _sync_table_highlight_selection(self):
        target = self._highlighted_struct
        for tbl in (self.metrics_table, self.drvh_metrics_table):
            tbl.blockSignals(True)
            tbl.clearSelection()
            if target:
                for r in range(tbl.rowCount()):
                    it = tbl.item(r, 0)
                    if it is not None and (it.data(Qt.UserRole) or it.text()) == target:
                        tbl.selectRow(r)
                        break
            tbl.blockSignals(False)

    def _on_unc_bands_toggled(self, _checked=False):
        self._refresh_plot()
        self._refresh_drvh_plot()

    def _apply_curve_highlight(self):
        target = self._highlighted_struct
        for line_map, band_map, fig, canvas in (
            (self._dvh_curve_lines, self._dvh_band_polys, self.figure, self.canvas),
            (self._drvh_curve_lines, self._drvh_band_polys, self.drvh_figure, self.drvh_canvas),
        ):
            if not line_map:
                continue
            active = target in line_map
            for name, ln in line_map.items():
                band = band_map.get(name)
                if not active:
                    ln.set_linewidth(2.1)
                    ln.set_alpha(1.0)
                    ln.set_zorder(3)
                    if band is not None:
                        band.set_alpha(0.18)
                elif name == target:
                    ln.set_linewidth(3.0)
                    ln.set_alpha(1.0)
                    ln.set_zorder(4)
                    if band is not None:
                        band.set_alpha(0.22)
                else:
                    ln.set_linewidth(1.75)
                    ln.set_alpha(0.40)
                    ln.set_zorder(2)
                    if band is not None:
                        band.set_alpha(0.06)
            if fig.axes:
                leg = fig.axes[0].get_legend()
                if leg is not None:
                    for txt in leg.get_texts():
                        lbl = txt.get_text()
                        is_match = active and (lbl == target or lbl.startswith(f"{target}  ("))
                        txt.set_alpha(
                            1.0
                            if (not active or is_match or lbl.startswith(("UHDR", "Rx (")))
                            else 0.55
                        )
            canvas.draw_idle()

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
            id(getattr(ct, "_dose_unc_raw", None)),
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
            self._highlighted_struct = None
            self._mask_cache.clear()
            self._status_lbl.setText("No RT Dose loaded.")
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

        eff_scale = effective_gy_scale(ct)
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
        if self._highlighted_struct and self._highlighted_struct not in new_dvhs:
            self._highlighted_struct = None
        scale_txt = format_dose_stat(eff_scale) if eff_scale < 0.01 else f"{eff_scale:.3f}"
        msg = f"{len(new_dvhs)} structure(s) · scale ×{scale_txt}"
        unc_raw = getattr(ct, "_dose_unc_raw", None)
        if unc_raw is not None and unc_raw.shape == ct._dose_raw.shape:
            unc_sum = infield_uncertainty_summary(ct._dose_raw * eff_scale, unc_raw * eff_scale)
            if unc_sum is not None:
                msg += f" · MC ±{unc_sum[1]:.1f}% (1σ)"
            else:
                msg += " · MC 1σ"
        if skipped:
            msg += f" · skipped: {', '.join(skipped[:3])}"
            if len(skipped) > 3:
                msg += f" +{len(skipped) - 3}"
        self._status_lbl.setText(msg)
        self._refresh_plot()
        self._refresh_metrics_table()
        if self._drvhs or self._right_tabs.currentIndex() == 1:
            self._recompute_drvh(switch_tab=False)

    def _compute_dvh(self, name, ct, eff_scale: float):
        """Compute cumulative DVH, statistics, and optional ±1σ bands for one structure."""
        s = ct.structures[name]
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return None

        mask, coverage = self._get_resampled_mask(name, mask_vtk, ct)
        if not mask.any():
            return None

        values = ct._dose_raw[mask].astype(np.float64) * eff_scale
        unc_raw = getattr(ct, "_dose_unc_raw", None)
        has_unc = unc_raw is not None and unc_raw.shape == ct._dose_raw.shape
        unc_vals = (
            np.maximum(unc_raw[mask].astype(np.float64) * eff_scale, 0.0)
            if has_unc
            else None
        )

        n_voxels = int(values.size)
        sx, sy, sz = ct._dose_spacing
        volume_cc = n_voxels * (float(sx) * float(sy) * float(sz) / 1000.0)

        v_max = float(values.max())
        v_min = float(values.min())
        v_mean = float(values.mean())
        color = tuple(float(v) for v in s.get("color", (1, 1, 1)))

        if v_max <= 0.0:
            res = {
                "dose": np.array([0.0, 1e-9]),
                "volume_pct": np.array([100.0, 100.0]),
                "volume_cc": volume_cc,
                "mean": 0.0, "max": 0.0, "min": 0.0,
                "D95": 0.0, "D50": 0.0, "D5": 0.0,
                "coverage": coverage,
                "color": color,
            }
            if unc_vals is not None:
                res.update({
                    "volume_pct_lo": np.array([100.0, 100.0]),
                    "volume_pct_hi": np.array([100.0, 100.0]),
                    "mean_sigma_gy": 0.0,
                    "voxel_mean_sigma_gy": float(np.mean(unc_vals)),
                    "d95_sigma_gy": 0.0,
                    "d50_sigma_gy": 0.0,
                    "d5_sigma_gy": 0.0,
                })
            return res

        n_bins = 1024
        pos_vals = values[values > 0.0]
        edge_max = float((values + unc_vals).max()) if unc_vals is not None else v_max
        eps = min(edge_max * 1e-7, 0.5 * float(pos_vals.min()))
        pos_edges = np.linspace(eps, edge_max * 1.02, n_bins + 1)
        diff_counts, _ = np.histogram(pos_vals, bins=pos_edges)
        pos_cum = np.concatenate([np.cumsum(diff_counts[::-1])[::-1], [0]])
        dose = np.concatenate([[0.0], pos_edges])
        volume_pct = 100.0 * np.concatenate([[n_voxels], pos_cum]) / max(n_voxels, 1)

        d95, d50, d5 = (float(v) for v in np.percentile(values, [5.0, 50.0, 95.0]))
        out = {
            "dose": dose,
            "volume_pct": volume_pct,
            "volume_cc": volume_cc,
            "mean": v_mean, "max": v_max, "min": v_min,
            "D95": d95, "D50": d50, "D5": d5,
            "coverage": coverage,
            "color": color,
        }
        if unc_vals is not None:
            bands = compute_dvh_uncertainty_bands(values, unc_vals, pos_edges)
            out.update({
                "volume_pct_lo": bands["volume_pct_lo"],
                "volume_pct_hi": bands["volume_pct_hi"],
                "mean_sigma_gy": bands["mean_sigma"],
                "voxel_mean_sigma_gy": bands["voxel_mean_sigma"],
                "d95_sigma_gy": bands["p95_sigma"],
                "d50_sigma_gy": bands["p50_sigma"],
                "d5_sigma_gy": bands["p5_sigma"],
            })
        return out

    # ── DVH plot & metrics table ─────────────────────────────────────────

    @staticmethod
    def _make_crosshair_and_annot(ax, c: dict):
        vline = ax.axvline(
            0.0,
            color=c["muted"],
            linewidth=0.75,
            linestyle=":",
            alpha=0.75,
            visible=False,
            zorder=5,
            label="_nolegend_",
        )
        hline = ax.axhline(
            0.0,
            color=c["muted"],
            linewidth=0.75,
            linestyle=":",
            alpha=0.75,
            visible=False,
            zorder=5,
            label="_nolegend_",
        )
        (dot,) = ax.plot(
            [0.0],
            [0.0],
            "o",
            markersize=4.5,
            color=c["accent"],
            markeredgecolor=c["card"],
            markeredgewidth=1.0,
            visible=False,
            zorder=6,
            label="_nolegend_",
        )
        annot = ax.annotate(
            "",
            xy=(0.0, 0.0),
            xytext=(12, 10),
            textcoords="offset points",
            color=c["text"],
            fontfamily=CLINICAL_FONT_STACK,
            fontsize=10.0,
            fontweight="normal",
            bbox=dict(
                boxstyle="round,pad=0.4",
                fc=c["card_hi"],
                ec=c["border_hi"],
                lw=0.8,
                alpha=0.96,
            ),
            zorder=7,
        )
        annot.set_visible(False)
        return (vline, hline, dot), annot

    def _refresh_plot(self):
        c = theme.current_colors()
        is_light = theme.current_mode() == "light"

        self.figure.clear()
        ax = self.figure.add_subplot(111)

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
        max_y_val = 0.0
        self._plot_data = []
        self._dvh_curve_lines = {}
        self._dvh_band_polys = {}
        active_hl = self._highlighted_struct if self._highlighted_struct in selected else None
        show_unc = hasattr(self, "show_unc_cb") and self.show_unc_cb.isChecked()

        for name in selected:
            d = self._dvhs[name]
            if d["max"] <= 0.0:
                continue
            x = d["dose"]
            y_lo = None
            y_hi = None
            if differential:
                mask = x >= dose_floor
                xp = x[mask]
                if xp.size < 2:
                    continue
                yp = -np.gradient(d["volume_pct"][mask], xp)
                if not rel_vol:
                    yp = yp * d["volume_cc"] / 100.0
                max_meaningful_dose = max(max_meaningful_dose, float(xp.max()))
            else:
                if d["max"] < dose_floor:
                    continue
                xp = x
                yp = d["volume_pct"]
                vol_scale = 1.0 if rel_vol else (d["volume_cc"] / 100.0)
                if not rel_vol:
                    yp = yp * vol_scale
                if show_unc and "volume_pct_lo" in d and "volume_pct_hi" in d:
                    y_lo = d["volume_pct_lo"] * vol_scale
                    y_hi = d["volume_pct_hi"] * vol_scale
                above = x[x >= dose_floor]
                if above.size > 0:
                    max_meaningful_dose = max(max_meaningful_dose, float(above.max()))

            x_disp = (100.0 * xp / rx) if use_rel_dose else xp
            color = legible_color(d["color"], light_bg=is_light)
            lw = 3.0 if active_hl == name else (1.75 if active_hl else 2.1)
            alpha = 1.0 if (not active_hl or active_hl == name) else 0.40
            zord = 4 if active_hl == name else (2 if active_hl else 3)
            if y_lo is not None and y_hi is not None:
                b_alpha = 0.22 if active_hl == name else (0.06 if active_hl else 0.18)
                poly = ax.fill_between(
                    x_disp,
                    y_lo,
                    y_hi,
                    color=color,
                    alpha=b_alpha,
                    linewidth=0,
                    zorder=max(zord - 1, 1),
                    label="_nolegend_",
                )
                self._dvh_band_polys[name] = poly
                max_y_val = max(max_y_val, float(y_hi.max()))
            (ln,) = ax.plot(
                x_disp,
                yp,
                color=color,
                linewidth=lw,
                alpha=alpha,
                zorder=zord,
                solid_capstyle="round",
                solid_joinstyle="round",
                label=name,
            )
            self._dvh_curve_lines[name] = ln
            any_drawn = True
            max_y_val = max(max_y_val, float(yp.max()))
            entry = {
                "name": name,
                "x": xp,
                "y": yp,
                "x_disp": x_disp,
                "color": d["color"],
                "plot_color": color,
            }
            if y_lo is not None and y_hi is not None:
                entry["y_lo"] = y_lo
                entry["y_hi"] = y_hi
            self._plot_data.append(entry)

        ax.set_xlabel("Dose (% of Rx)" if use_rel_dose else "Dose (Gy)", fontsize=11.5)
        ax.set_ylabel(
            ("Volume (%)" if rel_vol else "Volume (cm³)")
            + ("/Gy" if differential else ""),
            fontsize=11.5,
        )
        ax.set_title(
            "Differential DVH" if differential else "Cumulative DVH",
            fontsize=12.5,
            pad=8,
        )

        if any_drawn:
            show_rx = rx > 0 and not differential and (use_rel_dose or rx <= max_meaningful_dose * 1.45)
            x_ref = max(max_meaningful_dose, rx if (show_rx and not use_rel_dose) else 0.0)
            x_max = x_ref * 1.05
            if use_rel_dose:
                x_max = max(100.0 * max_meaningful_dose / rx, 100.0 if show_rx else 0.0) * 1.05
            x_top = x_max if x_max > 0 else 1.0
            x_lim = (-DVH_X_PAD_FRAC * x_top, x_top)
            ax.set_xlim(*x_lim)

            if rel_vol and not differential:
                y_lim = (DVH_Y_BOTTOM_PCT, 103.5)
                ax.set_ylim(*y_lim)
                ax.set_yticks([0, 20, 40, 60, 80, 100])
            else:
                y_top = max(max_y_val * 1.06, 1e-6)
                y_lim = (-DVH_X_PAD_FRAC * y_top, y_top)
                ax.set_ylim(*y_lim)
            self._home_limits["dvh"] = (x_lim, y_lim)

            if show_rx:
                rx_x = 100.0 if use_rel_dose else rx
                rx_lbl = "Rx (100%)" if use_rel_dose else f"Rx ({rx:g} Gy)"
                ax.axvline(
                    rx_x,
                    color=c["warn"],
                    linestyle=(0, (4, 3)),
                    linewidth=1.1,
                    alpha=0.78,
                    zorder=1,
                    label=rx_lbl,
                )
                if rx_x <= 0.62 * x_lim[1]:
                    ax.text(
                        rx_x,
                        0.965,
                        " Rx ",
                        transform=ax.get_xaxis_transform(),
                        color=c["warn"],
                        fontsize=10.0,
                        fontweight="normal",
                        ha="left",
                        va="top",
                        zorder=2,
                    )

            leg = ax.legend(
                loc="upper right",
                fontsize=10.0,
                frameon=False,
                labelspacing=0.38,
                handlelength=1.8,
            )
            for txt in leg.get_texts():
                txt.set_color(c["text"])
                txt.set_fontweight("normal")
                lbl = txt.get_text()
                if active_hl and lbl != active_hl and not lbl.startswith("Rx ("):
                    txt.set_alpha(0.55)
        else:
            self._home_limits["dvh"] = None
            ax.text(
                0.5,
                0.5,
                "No DVH data\nLoad CT, structures, and RT Dose to view histograms.",
                ha="center",
                va="center",
                fontsize=11.0,
                fontweight="normal",
                color=c["muted"],
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])

        apply_mpl_theme(self.figure, ax, c)
        self._dvh_crosshair, self._annot = self._make_crosshair_and_annot(ax, c)
        self._hover_state["dvh"] = None
        safe_tight_layout(self.figure, self.canvas, pad=0.85)
        self.canvas.draw_idle()

    def _populate_table(
        self,
        table: QTableWidget,
        names: list[str],
        source: dict,
        row_fn,
        tip_fn=None,
    ):
        c = theme.current_colors()
        is_light = theme.current_mode() == "light"
        warn_qcolor = QColor(c["warn"])
        text_qcolor = QColor(c["text"])

        table.blockSignals(True)
        table.setRowCount(len(names))
        for r, name in enumerate(names):
            d = source[name]
            vals = row_fn(name, d)
            tips = tip_fn(name, d) if tip_fn is not None else {}
            rgb = legible_color(d["color"], light_bg=is_light)
            for col, val in enumerate(vals):
                item = QTableWidgetItem(str(val))
                if col == 0:
                    item.setData(Qt.UserRole, name)
                    item.setIcon(_make_swatch_icon(rgb, c["border_hi"], size=11))
                    item.setForeground(text_qcolor)
                    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                    item.setToolTip(f"{name} — click to highlight curve")
                else:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    if col in tips:
                        item.setToolTip(tips[col])
                    if col == len(vals) - 1 and d["coverage"] < utils.DOSE_COVERAGE_WARN_THRESHOLD:
                        item.setForeground(warn_qcolor)
                        item.setToolTip(_COVERAGE_TIP)
                table.setItem(r, col, item)
        table.blockSignals(False)
        self._sync_table_highlight_selection()

    def _refresh_metrics_table(self):
        names = [n for n in self._selected_structure_names() if n in self._dvhs]

        def _dvh_tips(_name: str, d: dict) -> dict[int, str]:
            if "voxel_mean_sigma_gy" not in d:
                return {}
            return {
                2: f"Mean 1σ (SEM): ±{format_dose_stat(d['mean_sigma_gy'], 3)} Gy (voxel 1σ: ±{format_dose_stat(d['voxel_mean_sigma_gy'], 3)} Gy)",
                5: f"D95 1σ: ±{format_dose_stat(d['d95_sigma_gy'], 3)} Gy",
                6: f"D50 1σ: ±{format_dose_stat(d['d50_sigma_gy'], 3)} Gy",
                7: f"D5 1σ: ±{format_dose_stat(d['d5_sigma_gy'], 3)} Gy",
                8: (
                    f"Mean voxel 1σ: ±{format_dose_stat(d['voxel_mean_sigma_gy'], 3)} Gy · "
                    f"Mean SEM: ±{format_dose_stat(d['mean_sigma_gy'], 3)} Gy · "
                    f"D95 ±{format_dose_stat(d['d95_sigma_gy'], 3)} Gy"
                ),
            }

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
                (
                    f"±{format_dose_stat(d['voxel_mean_sigma_gy'], 2)}"
                    if "voxel_mean_sigma_gy" in d
                    else "—"
                ),
                f"{100.0 * d['coverage']:.1f}%",
            ],
            tip_fn=_dvh_tips,
        )

    # ── DRVH computation, plot & table ───────────────────────────────────

    def _recompute_drvh(self, switch_tab: bool = True):
        ct = self.app.ct_panel
        if getattr(ct, "_dose_raw", None) is None:
            self._drvhs = {}
            self._drvh_plot_data = []
            self._drvh_status_lbl.setText("No RT Dose loaded.")
            self._refresh_drvh_plot()
            self._refresh_drvh_metrics_table()
            return

        eff_scale = effective_gy_scale(ct)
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
            f"UHDR ≥ {uhdr:g} Gy/s · PRF {prf:g} Hz · τ {pulse_s * 1e6:.2f} µs · "
            f"{n_pulses} pulse{'s' if n_pulses != 1 else ''} (T = {t_txt})"
        )
        if skipped:
            msg += f" · skipped: {', '.join(skipped[:3])}"
        self._drvh_status_lbl.setText(msg)
        self._refresh_drvh_plot()
        self._refresh_drvh_metrics_table()
        if switch_tab:
            self._right_tabs.setCurrentIndex(1)

    def _compute_drvh(self, name, ct, eff_scale, pulse_s, n_pulses, T_total, uhdr_threshold):
        """Compute mean-dose-rate histogram (MDR = D_total / T_total) and optional ±1σ bands."""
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

        unc_raw = getattr(ct, "_dose_unc_raw", None)
        has_unc = unc_raw is not None and unc_raw.shape == ct._dose_raw.shape
        unc_mdr = (
            np.maximum((unc_raw[mask].astype(np.float64) * eff_scale) / T_total, 0.0)
            if has_unc
            else None
        )

        sx, sy, sz = ct._dose_spacing
        volume_cc = float(mask.sum()) * (float(sx) * float(sy) * float(sz) / 1000.0)
        mdr_values = dose_values / T_total
        dpp_mean = float(dose_values.mean()) / max(n_pulses, 1)
        idr_mean = dpp_mean / max(pulse_s, 1e-12)

        v_max = float(mdr_values.max())
        color = tuple(float(v) for v in s.get("color", (1, 1, 1)))
        if v_max <= 0.0:
            return None

        pos_dr = mdr_values[mdr_values > 0.0]
        edge_max = float((mdr_values + unc_mdr).max()) if unc_mdr is not None else v_max
        eps = min(edge_max * 1e-7, 0.5 * float(pos_dr.min()))
        pos_edges = np.linspace(eps, edge_max * 1.02, 1025)
        counts, _ = np.histogram(pos_dr, bins=pos_edges)
        pos_cum = np.concatenate([np.cumsum(counts[::-1])[::-1], [0]])
        dr = np.concatenate([[0.0], pos_edges])
        volume_pct = 100.0 * np.concatenate([[mdr_values.size], pos_cum]) / max(mdr_values.size, 1)
        v_uhdr_pct = float((mdr_values >= uhdr_threshold).sum()) / mdr_values.size * 100.0
        mdr95, mdr50, mdr5 = (
            float(v) for v in np.percentile(mdr_values, [5.0, 50.0, 95.0])
        )

        out = {
            "dr": dr,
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
        if unc_mdr is not None:
            bands = compute_dvh_uncertainty_bands(mdr_values, unc_mdr, pos_edges)
            out.update({
                "volume_pct_lo": bands["volume_pct_lo"],
                "volume_pct_hi": bands["volume_pct_hi"],
                "mean_mdr_sigma": bands["mean_sigma"],
                "voxel_mean_mdr_sigma": bands["voxel_mean_sigma"],
                "mdr95_sigma": bands["p95_sigma"],
                "mdr50_sigma": bands["p50_sigma"],
                "mdr5_sigma": bands["p5_sigma"],
            })
        return out

    def _refresh_drvh_plot(self):
        c = theme.current_colors()
        is_light = theme.current_mode() == "light"

        self.drvh_figure.clear()
        ax = self.drvh_figure.add_subplot(111)

        uhdr = self._uhdr_spin.value()
        self._drvh_plot_data = []
        self._drvh_curve_lines = {}
        self._drvh_band_polys = {}
        names = [n for n in self._selected_structure_names() if n in self._drvhs]
        active_hl = self._highlighted_struct if self._highlighted_struct in names else None
        show_unc = hasattr(self, "show_unc_cb") and self.show_unc_cb.isChecked()

        max_dr = 0.0
        for name in names:
            d = self._drvhs[name]
            xs, ys = d["dr"], d["volume_pct"]
            color = legible_color(d["color"], light_bg=is_light)
            lw = 3.0 if active_hl == name else (1.75 if active_hl else 2.1)
            alpha = 1.0 if (not active_hl or active_hl == name) else 0.40
            zord = 4 if active_hl == name else (2 if active_hl else 3)
            label = f"{name}  ({d['v_uhdr_pct']:.0f}% ≥ UHDR)"
            y_lo = None
            y_hi = None
            if show_unc and "volume_pct_lo" in d and "volume_pct_hi" in d:
                y_lo = d["volume_pct_lo"]
                y_hi = d["volume_pct_hi"]
                b_alpha = 0.22 if active_hl == name else (0.06 if active_hl else 0.18)
                poly = ax.fill_between(
                    xs,
                    y_lo,
                    y_hi,
                    color=color,
                    alpha=b_alpha,
                    linewidth=0,
                    zorder=max(zord - 1, 1),
                    label="_nolegend_",
                )
                self._drvh_band_polys[name] = poly
                max_dr = max(max_dr, float(xs[-1]))
            (ln,) = ax.plot(
                xs,
                ys,
                color=color,
                label=label,
                linewidth=lw,
                alpha=alpha,
                zorder=zord,
                solid_capstyle="round",
                solid_joinstyle="round",
            )
            self._drvh_curve_lines[name] = ln
            max_dr = max(max_dr, float(d["max_mdr"]))
            entry = {
                "name": name,
                "x_disp": xs,
                "y": ys,
                "color": d["color"],
                "plot_color": color,
            }
            if y_lo is not None and y_hi is not None:
                entry["y_lo"] = y_lo
                entry["y_hi"] = y_hi
            self._drvh_plot_data.append(entry)

        ax.set_xlabel("Dose Rate (Gy/s)", fontsize=11.5)
        ax.set_ylabel("Volume (%)", fontsize=11.5)
        ax.set_title("Dose-Rate Volume Histogram (DRVH)", fontsize=12.5, pad=8)

        if names:
            x_top = (
                max(max_dr, uhdr * 1.08) * 1.05
                if max_dr >= uhdr * 0.25
                else (max_dr * 1.05 if max_dr > 0 else uhdr * 1.2)
            )
            x_top = x_top if x_top > 0 else 1.0
            x_lim = (-DVH_X_PAD_FRAC * x_top, x_top)
            y_lim = (DVH_Y_BOTTOM_PCT, 103.5)
            ax.set_xlim(*x_lim)
            ax.set_ylim(*y_lim)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            self._home_limits["drvh"] = (x_lim, y_lim)

            if x_top >= uhdr:
                ax.axvline(
                    uhdr,
                    color=UHDR_GREEN,
                    linestyle=(0, (4, 3)),
                    linewidth=1.25,
                    zorder=1,
                    label=f"UHDR ({uhdr:g} Gy/s)",
                )
                if x_top > uhdr:
                    ax.axvspan(
                        uhdr,
                        x_top,
                        alpha=0.08 if is_light else 0.11,
                        color=UHDR_GREEN,
                        lw=0,
                        zorder=0,
                    )
                    curve_ys_at_uhdr = [
                        float(np.interp(uhdr, c_item["x_disp"], c_item["y"]))
                        for c_item in self._drvh_plot_data
                        if len(c_item["x_disp"]) > 0 and uhdr <= float(c_item["x_disp"][-1])
                    ]
                    top_busy = any(yv > 88.0 for yv in curve_ys_at_uhdr)
                    ax.text(
                        uhdr,
                        0.915 if top_busy else 0.965,
                        f" FLASH ≥ {uhdr:g} Gy/s ",
                        transform=ax.get_xaxis_transform(),
                        color=UHDR_GREEN,
                        fontsize=10.0,
                        fontweight="normal",
                        ha="left" if uhdr < 0.55 * x_top else "right",
                        va="top",
                        zorder=2,
                    )

            leg = ax.legend(
                loc="upper right",
                fontsize=10.0,
                frameon=False,
                labelspacing=0.38,
                handlelength=1.8,
            )
            for txt in leg.get_texts():
                txt.set_color(c["text"])
                txt.set_fontweight("normal")
                lbl = txt.get_text()
                if active_hl and not (lbl.startswith(f"{active_hl}  (") or lbl.startswith("UHDR")):
                    txt.set_alpha(0.55)
        else:
            self._home_limits["drvh"] = None
            ax.text(
                0.5,
                0.5,
                "No DRVH data\nLoad CT, structures, and RT Dose to evaluate FLASH dose rates.",
                ha="center",
                va="center",
                fontsize=11.0,
                fontweight="normal",
                color=c["muted"],
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])

        apply_mpl_theme(self.drvh_figure, ax, c)
        self._drvh_crosshair, self._drvh_annot = self._make_crosshair_and_annot(ax, c)
        self._hover_state["drvh"] = None
        safe_tight_layout(self.drvh_figure, self.drvh_canvas, pad=0.85)
        self.drvh_canvas.draw_idle()

    def _refresh_drvh_metrics_table(self):
        names = [n for n in self._selected_structure_names() if n in self._drvhs]

        def _drvh_tips(_name: str, d: dict) -> dict[int, str]:
            if "voxel_mean_mdr_sigma" not in d:
                return {}
            return {
                2: (
                    f"Mean 1σ (SEM): ±{format_dose_stat(d['mean_mdr_sigma'], 2)} Gy/s "
                    f"(voxel 1σ: ±{format_dose_stat(d['voxel_mean_mdr_sigma'], 2)} Gy/s)"
                ),
                4: f"DR95 1σ: ±{format_dose_stat(d['mdr95_sigma'], 2)} Gy/s",
                5: f"DR50 1σ: ±{format_dose_stat(d['mdr50_sigma'], 2)} Gy/s",
                6: f"DR5 1σ: ±{format_dose_stat(d['mdr5_sigma'], 2)} Gy/s",
                10: (
                    f"Mean voxel 1σ: ±{format_dose_stat(d['voxel_mean_mdr_sigma'], 2)} Gy/s · "
                    f"Mean SEM: ±{format_dose_stat(d['mean_mdr_sigma'], 2)} Gy/s"
                ),
            }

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
                (
                    f"±{format_dose_stat(d['voxel_mean_mdr_sigma'], 2)}"
                    if "voxel_mean_mdr_sigma" in d
                    else "—"
                ),
                f"{100.0 * d['coverage']:.1f}%",
            ],
            tip_fn=_drvh_tips,
        )

    # ── Interactive scroll zoom, reset & crosshair hover ─────────────────

    def _on_plot_scroll(self, event, fig, canvas, key: str):
        home = self._home_limits.get(key)
        if not fig.axes or event.xdata is None or home is None:
            return
        ax = fig.axes[0]
        if event.inaxes is not ax:
            return
        x0, x1 = ax.get_xlim()
        span = x1 - x0
        full_x0, full_x1 = home[0]
        full_span = full_x1 - full_x0
        if span <= 0 or full_span <= 0:
            return
        factor = 0.84 if event.button == "up" else (1.0 / 0.84)
        new_span = min(max(span * factor, full_span * 0.03), full_span)
        min_x0 = -(DVH_X_PAD_FRAC / (1.0 + DVH_X_PAD_FRAC)) * new_span
        rel = (event.xdata - x0) / span
        nx0 = max(min_x0, event.xdata - rel * new_span)
        nx1 = min(full_x1, nx0 + new_span)
        nx0 = max(min_x0, nx1 - new_span)
        ax.set_xlim(nx0, nx1)
        canvas.draw_idle()

    def _on_plot_click(self, event, fig, canvas, key: str):
        home = self._home_limits.get(key)
        if event.dblclick and home is not None and fig.axes:
            ax = fig.axes[0]
            ax.set_xlim(*home[0])
            ax.set_ylim(*home[1])
            canvas.draw_idle()

    def _update_hover(self, event, fig, canvas, crosshair, annot, plot_data, key: str, fmt_fn):
        if not plot_data or annot is None or crosshair is None or not fig.axes:
            return
        ax = fig.axes[0]
        vline, hline, dot = crosshair
        if event.inaxes is not ax or event.xdata is None or event.ydata is None:
            if annot.get_visible():
                vline.set_visible(False)
                hline.set_visible(False)
                dot.set_visible(False)
                annot.set_visible(False)
                self._hover_state[key] = None
                canvas.draw_idle()
            return

        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        y_rng = max(y1 - y0, 1e-12)
        xq = max(0.0, float(event.xdata))

        best = None
        for curve in plot_data:
            xs = np.asarray(curve["x_disp"], dtype=np.float64)
            ys = np.asarray(curve["y"], dtype=np.float64)
            if xs.size == 0 or xq > float(xs[-1]) * 1.02:
                continue
            xc = min(xq, float(xs[-1]))
            yc = float(np.interp(xc, xs, ys))
            dy = abs(yc - float(event.ydata)) / y_rng
            if self._highlighted_struct == curve["name"]:
                dy *= 0.65
            if best is None or dy < best[0]:
                best = (dy, curve, xc, yc)

        if best is None:
            if annot.get_visible():
                vline.set_visible(False)
                hline.set_visible(False)
                dot.set_visible(False)
                annot.set_visible(False)
                self._hover_state[key] = None
                canvas.draw_idle()
            return

        _, curve, xc, yc = best
        token = (curve["name"], round(xc, 6), round(yc, 4))
        if self._hover_state[key] == token and annot.get_visible():
            return
        self._hover_state[key] = token

        dx_pt = -126 if (x1 > x0 and (xc - x0) / (x1 - x0) > 0.64) else 12
        dy_pt = -48 if (y1 > y0 and (yc - y0) / (y1 - y0) > 0.74) else 10

        vline.set_xdata([xc, xc])
        hline.set_ydata([yc, yc])
        dot.set_data([xc], [yc])
        if "plot_color" in curve:
            dot.set_color(curve["plot_color"])
        annot.xy = (xc, yc)
        annot.set_position((dx_pt, dy_pt))
        annot.set_text(fmt_fn(curve["name"], xc, yc))
        vline.set_visible(True)
        hline.set_visible(True)
        dot.set_visible(True)
        annot.set_visible(True)
        canvas.draw_idle()

    def _on_hover(self, event):
        rx = float(getattr(self.app.ct_panel, "prescription_dose", 0.0) or 0.0)
        use_rel_dose = (self.dose_axis_combo.currentIndex() == 1) and rx > 0
        rel_vol = self.vol_axis_combo.currentIndex() == 0
        differential = self.dvh_type_combo.currentIndex() == 1
        x_unit = "% Rx" if use_rel_dose else "Gy"
        y_unit = ("%" if rel_vol else "cm³") + ("/Gy" if differential else "")

        def _fmt(name, x, y):
            x_txt = f"{x:.1f}" if use_rel_dose else format_dose_stat(x, 3)
            y_txt = f"{y:.1f}" if rel_vol and not differential else format_volume_cc(y)
            return f"{name}\nDose: {x_txt} {x_unit}\nVolume: {y_txt} {y_unit}"

        self._update_hover(
            event,
            self.figure,
            self.canvas,
            self._dvh_crosshair,
            self._annot,
            self._plot_data,
            "dvh",
            _fmt,
        )

    def _on_drvh_hover(self, event):
        def _fmt(name, x, y):
            return f"{name}\nDose Rate: {format_dose_stat(x, 1)} Gy/s\nVolume: {y:.1f}%"

        self._update_hover(
            event,
            self.drvh_figure,
            self.drvh_canvas,
            self._drvh_crosshair,
            self._drvh_annot,
            self._drvh_plot_data,
            "drvh",
            _fmt,
        )

    # ── Export ───────────────────────────────────────────────────────────

    def export_dvh_csv(self, path: str):
        """Write cumulative DVH curves and optional 1-sigma uncertainty metrics to ``path``."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            has_any_unc = any("mean_sigma_gy" in d for d in self._dvhs.values())
            if has_any_unc:
                w.writerow([
                    "# structure",
                    "mean_gy",
                    "mean_sigma_gy",
                    "voxel_mean_sigma_gy",
                    "d95_gy",
                    "d95_sigma_gy",
                    "d50_gy",
                    "d50_sigma_gy",
                    "d5_gy",
                    "d5_sigma_gy",
                ])
                for name, d in self._dvhs.items():
                    w.writerow([
                        f"# {name}",
                        f"{d['mean']:.6g}",
                        f"{d.get('mean_sigma_gy', 0.0):.6g}",
                        f"{d.get('voxel_mean_sigma_gy', 0.0):.6g}",
                        f"{d['D95']:.6g}",
                        f"{d.get('d95_sigma_gy', 0.0):.6g}",
                        f"{d['D50']:.6g}",
                        f"{d.get('d50_sigma_gy', 0.0):.6g}",
                        f"{d['D5']:.6g}",
                        f"{d.get('d5_sigma_gy', 0.0):.6g}",
                    ])
                w.writerow([])

            for name, d in self._dvhs.items():
                if "volume_pct_lo" in d and "volume_pct_hi" in d:
                    w.writerow([
                        f"{name} dose (Gy)",
                        f"{name} volume (%)",
                        f"{name} volume_lo_sigma (%)",
                        f"{name} volume_hi_sigma (%)",
                    ])
                    for x, y, y_lo, y_hi in zip(
                        d["dose"], d["volume_pct"], d["volume_pct_lo"], d["volume_pct_hi"]
                    ):
                        w.writerow([f"{x:.6g}", f"{y:.4f}", f"{y_lo:.4f}", f"{y_hi:.4f}"])
                else:
                    w.writerow([f"{name} dose (Gy)", f"{name} volume (%)"])
                    for x, y in zip(d["dose"], d["volume_pct"]):
                        w.writerow([f"{x:.6g}", f"{y:.4f}"])
                w.writerow([])

    def _on_export_csv(self):
        if not self._dvhs:
            QMessageBox.information(self, "No DVH Data", "Nothing to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export DVH CSV", "dvh.csv", "CSV (*.csv)"
        )
        if not path:
            return
        try:
            self.export_dvh_csv(path)
        except OSError as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not write CSV:\n{exc}")
            return
        self.app.statusBar().showMessage(f"DVH exported: {path}")

    def export_pdf(self, path: str):
        """Write publication DVH / DRVH / TG-268 RECORDS PDF report to ``path``."""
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
            mc_records=getattr(self.app.ct_panel, "_mc_records", None),
        )

    def _on_export_pdf(self):
        if not self._dvhs:
            QMessageBox.information(self, "No DVH Data", "Nothing to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export DVH PDF", "dvh.pdf", "PDF (*.pdf)"
        )
        if not path:
            return
        try:
            self.export_pdf(path)
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not write PDF:\n{exc}")
            return
        self.app.statusBar().showMessage(f"DVH PDF exported: {path}")

    def export_drvh_csv(self, path: str):
        """Write DRVH curves and optional 1-sigma uncertainty columns to ``path``."""
        prf = self._prf_spin.value()
        tau_us = self._pulse_us_spin.value()
        n_p = self._n_pulses_spin.value()
        uhdr = self._uhdr_spin.value()
        T_total = max((n_p - 1) / prf + tau_us / 1_000_000.0, 1e-12)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["# DRVH export — FLASH TPS"])
            w.writerow(["# PRF (Hz)", prf])
            w.writerow(["# Pulse duration (us)", tau_us])
            w.writerow(["# N pulses", n_p])
            w.writerow(["# T_irr (ms)", f"{T_total * 1000:.4f}"])
            w.writerow(["# UHDR threshold (Gy/s)", uhdr])
            has_any_unc = any("mean_mdr_sigma" in d for d in self._drvhs.values())
            if has_any_unc:
                w.writerow([
                    "# structure",
                    "mean_mdr_gy_s",
                    "mean_mdr_sigma",
                    "voxel_mean_mdr_sigma",
                    "mdr95_sigma",
                    "mdr50_sigma",
                    "mdr5_sigma",
                ])
                for name, d in self._drvhs.items():
                    w.writerow([
                        f"# {name}",
                        f"{d['mean_mdr']:.6g}",
                        f"{d.get('mean_mdr_sigma', 0.0):.6g}",
                        f"{d.get('voxel_mean_mdr_sigma', 0.0):.6g}",
                        f"{d.get('mdr95_sigma', 0.0):.6g}",
                        f"{d.get('mdr50_sigma', 0.0):.6g}",
                        f"{d.get('mdr5_sigma', 0.0):.6g}",
                    ])
            w.writerow([])
            for name, d in self._drvhs.items():
                if "volume_pct_lo" in d and "volume_pct_hi" in d:
                    w.writerow([
                        f"{name} DR (Gy/s)",
                        f"{name} volume (%)",
                        f"{name} volume_lo_sigma (%)",
                        f"{name} volume_hi_sigma (%)",
                    ])
                    for x, y, y_lo, y_hi in zip(
                        d["dr"], d["volume_pct"], d["volume_pct_lo"], d["volume_pct_hi"]
                    ):
                        w.writerow([f"{x:.6g}", f"{y:.4f}", f"{y_lo:.4f}", f"{y_hi:.4f}"])
                else:
                    w.writerow([f"{name} DR (Gy/s)", f"{name} volume (%)"])
                    for x, y in zip(d["dr"], d["volume_pct"]):
                        w.writerow([f"{x:.6g}", f"{y:.4f}"])
                w.writerow([])

    def _on_export_drvh_csv(self):
        if not self._drvhs:
            QMessageBox.information(self, "No DRVH Data", "Compute DRVH first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export DRVH CSV", "drvh.csv", "CSV (*.csv)"
        )
        if not path:
            return
        try:
            self.export_drvh_csv(path)
        except OSError as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not write CSV:\n{exc}")
            return
        self.app.statusBar().showMessage(f"DRVH exported: {path}")
