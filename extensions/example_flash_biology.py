"""Example extension panel: FLASH Radiobiological Effective Dose (BED & EQD2).

Demonstrates how to build a FLASH TPS tab using only ``BasePanel``,
``self.workspace`` (``WorkspaceAPI``), and ``panels.figures``. Enable from the
``View`` menu under ``Extensions`` or launch with ``python main.py --examples``.
"""

from __future__ import annotations

import csv

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout,
    QHeaderView, QLabel, QPushButton, QScrollArea, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from panels.base import BasePanel, NoScrollDoubleSpinBox, NoScrollSpinBox
from panels.figures import (
    DVH_X_PAD_FRAC, DVH_Y_BOTTOM_PCT, apply_mpl_theme, format_dose_stat,
    format_volume_cc, legible_color, safe_tight_layout, style_mpl_toolbar,
)

_COLUMNS = (
    "Structure", "Vol (cm³)", "Phys Mean (Gy)", "UHDR (%)",
    "FLASH Eff Mean (Gy)", "BED (Gy)", "EQD2 (Gy)", "MC ±1σ",
)


def _cumulative_pct(values: np.ndarray, pos_edges: np.ndarray) -> np.ndarray:
    """Cumulative volume percentage receiving at least ``[0.0, *pos_edges]`` Gy."""
    pos = np.sort(values[values > 0.0])
    if pos.size == 0 or values.size == 0:
        return np.concatenate([[100.0], np.zeros(pos_edges.size, dtype=np.float64)])
    counts = pos.size - np.searchsorted(pos, pos_edges, side="left")
    return 100.0 * np.concatenate([[values.size], counts]).astype(np.float64) / float(values.size)


class FLASHBiologyPanel(BasePanel):
    """Linear-Quadratic BED and EQD2 evaluation with dose-rate FLASH sparing (FMF)."""

    key = "bio"
    title = "FLASH Biology"
    icon_name = "dose"
    auto_mount = False

    def _build(self) -> None:
        self._results: dict[str, dict] = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # Left pane: cumulative BEDVH / EQD2-VH plot above comparison table
        content = QSplitter(Qt.Vertical)
        plot_box = QWidget()
        plot_lay = QVBoxLayout(plot_box)
        plot_lay.setContentsMargins(0, 0, 0, 0)
        plot_lay.setSpacing(0)
        self.figure = Figure(figsize=(8.0, 4.8))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, plot_box)
        plot_lay.addWidget(self.canvas, 1)
        plot_lay.addWidget(self.toolbar)
        content.addWidget(plot_box)

        self.table = QTableWidget(0, len(_COLUMNS))
        for col, name in enumerate(_COLUMNS):
            hdr_it = QTableWidgetItem(name)
            hdr_it.setTextAlignment((Qt.AlignLeft if col == 0 else Qt.AlignRight) | Qt.AlignVCenter)
            self.table.setHorizontalHeaderItem(col, hdr_it)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for col in range(1, len(_COLUMNS)):
            hdr.setSectionResizeMode(col, QHeaderView.Stretch)
        content.addWidget(self.table)
        content.setSizes([560, 220])

        # Right sidebar: LQ + FMF model controls, display options, CSV export
        sb_inner = QWidget()
        sb = QVBoxLayout(sb_inner)
        sb.setContentsMargins(8, 8, 8, 8)
        sb.setSpacing(6)

        _, sec_model = self._collapsible_section("Radiobiology", sb, expanded=True)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.tumor_ab_spin = self._spin(0.5, 50.0, 10.0, 1, 0.5)
        self.normal_ab_spin = self._spin(0.5, 50.0, 3.0, 1, 0.5)
        self.normal_fmf_spin = self._spin(0.10, 1.50, 0.70, 2, 0.05)
        self.fractions_spin = NoScrollSpinBox()
        self.fractions_spin.setRange(1, 100)
        self.fractions_spin.setValue(1)
        self.fractions_spin.setMaximumWidth(88)
        self.fractions_spin.valueChanged.connect(self.recompute)
        form.addRow("Tumor α/β (Gy):", self.tumor_ab_spin)
        form.addRow("Normal Tissue α/β (Gy):", self.normal_ab_spin)
        form.addRow("Normal Tissue FMF:", self.normal_fmf_spin)
        form.addRow("Fractions:", self.fractions_spin)
        sec_model.addLayout(form)

        self.btn_recompute = QPushButton("Recompute", objectName="primaryButton")
        self.btn_recompute.clicked.connect(self.recompute)
        sec_model.addWidget(self.btn_recompute)
        self.summary_lbl = QLabel("", wordWrap=True, objectName="mutedLabel")
        sec_model.addWidget(self.summary_lbl)

        _, sec_disp = self._collapsible_section("Display", sb, expanded=True)
        disp_form = QFormLayout()
        disp_form.setContentsMargins(0, 0, 0, 0)
        self.metric_combo = QComboBox()
        self.metric_combo.addItems(["BED (Gy)", "EQD2 (Gy)"])
        self.metric_combo.currentIndexChanged.connect(self._refresh_view)
        disp_form.addRow("Curve:", self.metric_combo)
        sec_disp.addLayout(disp_form)
        self.show_unc_cb = QCheckBox("Show ±1σ bands", checked=True)
        self.show_unc_cb.toggled.connect(self._refresh_view)
        sec_disp.addWidget(self.show_unc_cb)

        _, sec_exp = self._collapsible_section("Export", sb, expanded=True)
        self.btn_export_csv = QPushButton("Export CSV…")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        sec_exp.addWidget(self.btn_export_csv)
        sb.addStretch(1)

        scroll = QScrollArea(widgetResizable=True, horizontalScrollBarPolicy=Qt.ScrollBarAlwaysOff)
        scroll.setWidget(sb_inner)
        root.addWidget(self._make_sidebar_splitter(content, scroll, sidebar_side="right"))
        style_mpl_toolbar(self.toolbar, self.canvas)
        self._refresh_view()

    def _spin(self, lo: float, hi: float, val: float, dec: int, step: float):
        sp = NoScrollDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(dec)
        sp.setSingleStep(step)
        sp.setValue(val)
        sp.setMaximumWidth(88)
        sp.valueChanged.connect(self.recompute)
        return sp

    def recompute(self) -> None:
        """Compute voxelwise FLASH effective dose, LQ BED, EQD2, and ±1σ bounds."""
        self._results.clear()
        ws = self.workspace
        if not (ws.has_dose and ws.has_structures):
            self.summary_lbl.setText("Waiting for structures and RT Dose.")
            self._refresh_view()
            return

        uhdr = ws.uhdr_params()
        t_total = max(float(uhdr["delivery_time_s"]), 1.0e-12)
        thresh = float(uhdr["uhdr_threshold_gy_s"])
        ptv = ws.ptv_name
        n_frac = max(1, int(self.fractions_spin.value()))
        tumor_ab, normal_ab = float(self.tumor_ab_spin.value()), float(self.normal_ab_spin.value())
        normal_fmf = float(self.normal_fmf_spin.value())

        # Target PTV keeps FMF = 1.00; normal-tissue voxels at >= UHDR threshold use normal_fmf
        for name in ws.structure_names():
            info = ws.structure_dose(name)
            if info is None:
                continue
            doses, sigmas = info["doses_gy"], info["sigmas_gy"]
            is_ptv = name == ptv
            ab = tumor_ab if is_ptv else normal_ab
            uhdr_mask = (doses / t_total) >= thresh
            fmf = np.ones_like(doses) if is_ptv else np.where(uhdr_mask, normal_fmf, 1.0)

            def _lq(d_gy: np.ndarray):
                d_eff = d_gy * fmf
                bed = d_eff * (1.0 + (d_eff / n_frac) / ab)
                return d_eff, bed, bed / (1.0 + 2.0 / ab)

            d_eff, bed, eqd2 = _lq(doses)
            entry = {
                "color": info["color"], "is_ptv": is_ptv, "volume_cc": info["volume_cc"],
                "phys_mean": float(np.mean(doses)), "uhdr_pct": 100.0 * float(np.mean(uhdr_mask)),
                "eff_mean": float(np.mean(d_eff)), "bed_mean": float(np.mean(bed)),
                "eqd2_mean": float(np.mean(eqd2)), "bed_vals": bed, "eqd2_vals": eqd2,
                "bed_lo": None, "bed_hi": None, "bed_sigma": None,
                "eqd2_lo": None, "eqd2_hi": None, "eqd2_sigma": None,
            }
            if sigmas is not None:
                _, bed_lo, eqd2_lo = _lq(np.maximum(0.0, doses - sigmas))
                _, bed_hi, eqd2_hi = _lq(doses + sigmas)
                entry.update({
                    "bed_lo": bed_lo, "bed_hi": bed_hi, "bed_sigma": 0.5 * float(np.mean(bed_hi - bed_lo)),
                    "eqd2_lo": eqd2_lo, "eqd2_hi": eqd2_hi, "eqd2_sigma": 0.5 * float(np.mean(eqd2_hi - eqd2_lo)),
                })
            self._results[name] = entry

        ptv_note = f"PTV: {ptv}" if ptv else "No PTV selected (all normal tissue)"
        self.summary_lbl.setText(f"UHDR ≥ {thresh:g} Gy/s · T = {t_total * 1e3:.3g} ms · {ptv_note}")
        self._refresh_view()

    def _refresh_view(self) -> None:
        is_eqd2 = self.metric_combo.currentIndex() == 1
        pfx = "eqd2" if is_eqd2 else "bed"
        show_unc = self.show_unc_cb.isChecked()

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        c = apply_mpl_theme(self.figure, ax)
        is_light = int(c["bg"].lstrip("#")[:2], 16) > 128

        max_x = 0.0
        for name, r in self._results.items():
            vals, hi_vals = r[f"{pfx}_vals"], r[f"{pfx}_hi"]
            top = float(np.max(hi_vals if (show_unc and hi_vals is not None) else vals))
            if top <= 0.0:
                continue
            pos_edges = np.linspace(top * 1e-5, top * 1.02, 256)
            xs = np.concatenate([[0.0], pos_edges])
            col = legible_color(r["color"], light_bg=is_light)
            if show_unc and r[f"{pfx}_lo"] is not None:
                ax.fill_between(xs, _cumulative_pct(r[f"{pfx}_lo"], pos_edges),
                                _cumulative_pct(r[f"{pfx}_hi"], pos_edges),
                                color=col, alpha=0.18, lw=0, label="_nolegend_")
            tag = "PTV" if r["is_ptv"] else f"{r['uhdr_pct']:.0f}% UHDR"
            ax.plot(xs, _cumulative_pct(vals, pos_edges), color=col, lw=2.1, label=f"{name} ({tag})")
            max_x = max(max_x, float(xs[-1]))

        ax.set_xlabel("FLASH Effective EQD2 (Gy)" if is_eqd2 else "FLASH Effective BED (Gy)")
        ax.set_ylabel("Volume (%)")
        ax.set_title("Cumulative FLASH EQD2-VH" if is_eqd2 else "Cumulative FLASH BEDVH", pad=8)
        x_top = max_x * 1.04 if max_x > 0.0 else 10.0
        ax.set_xlim(-DVH_X_PAD_FRAC * x_top, x_top)
        ax.set_ylim(DVH_Y_BOTTOM_PCT, 103.5)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        if max_x > 0.0:
            ax.legend(loc="upper right", frameon=False, labelcolor=c["text"])
        else:
            ax.text(0.5, 0.5, "Load structures and RT Dose to compute FLASH BED and EQD2",
                    ha="center", va="center", transform=ax.transAxes, color=c["muted"])
        safe_tight_layout(self.figure, self.canvas)
        self.canvas.draw_idle()

        self.table.setRowCount(len(self._results))
        for row_idx, (name, r) in enumerate(self._results.items()):
            sig = r[f"{pfx}_sigma"]
            cells = (
                name, format_volume_cc(r["volume_cc"]), format_dose_stat(r["phys_mean"], 2),
                f"{r['uhdr_pct']:.1f}", format_dose_stat(r["eff_mean"], 2),
                format_dose_stat(r["bed_mean"], 2), format_dose_stat(r["eqd2_mean"], 2),
                f"±{format_dose_stat(sig, 2)}" if sig is not None else "—",
            )
            for col_idx, txt in enumerate(cells):
                it = QTableWidgetItem(txt)
                it.setTextAlignment((Qt.AlignLeft if col_idx == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                self.table.setItem(row_idx, col_idx, it)

    def export_csv(self, path: str) -> None:
        """Write structure FLASH BED and EQD2 metrics to ``path``."""
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["structure", "is_ptv", "volume_cm3", "phys_mean_gy", "uhdr_pct",
                        "flash_eff_mean_gy", "bed_mean_gy", "eqd2_mean_gy", "bed_sigma_gy", "eqd2_sigma_gy"])
            for name, r in self._results.items():
                w.writerow([
                    name, r["is_ptv"], f"{r['volume_cc']:.6g}", f"{r['phys_mean']:.6g}",
                    f"{r['uhdr_pct']:.2f}", f"{r['eff_mean']:.6g}", f"{r['bed_mean']:.6g}",
                    f"{r['eqd2_mean']:.6g}", "" if r["bed_sigma"] is None else f"{r['bed_sigma']:.6g}",
                    "" if r["eqd2_sigma"] is None else f"{r['eqd2_sigma']:.6g}",
                ])

    def _on_export_csv(self) -> None:
        if self._results:
            path, _ = QFileDialog.getSaveFileName(self, "Export FLASH Biology CSV", "flash_biology.csv", "CSV (*.csv)")
            if path:
                self.export_csv(path)
                self.workspace.show_status(f"Exported FLASH biology CSV: {path}")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.recompute()

    def is_ready(self) -> tuple[bool, str]:
        ok = self.workspace.has_dose and self.workspace.has_structures
        return ok, ("Ready" if ok else "Requires RT Dose and Structures")

    def on_study_changed(self) -> None:
        if self.isVisible():
            self.recompute()

    def on_theme_changed(self) -> None:
        style_mpl_toolbar(self.toolbar, self.canvas)
        self._refresh_view()

    def save_state(self) -> dict:
        return {
            "metric": self.metric_combo.currentText(),
            "tumor_alpha_beta": float(self.tumor_ab_spin.value()),
            "normal_alpha_beta": float(self.normal_ab_spin.value()),
            "normal_fmf": float(self.normal_fmf_spin.value()),
            "fractions": int(self.fractions_spin.value()),
            "show_uncertainty": bool(self.show_unc_cb.isChecked()),
        }

    def load_state(self, state: dict) -> None:
        for widget, setter, k in (
            (self.metric_combo, "setCurrentText", "metric"),
            (self.tumor_ab_spin, "setValue", "tumor_alpha_beta"),
            (self.normal_ab_spin, "setValue", "normal_alpha_beta"),
            (self.normal_fmf_spin, "setValue", "normal_fmf"),
            (self.fractions_spin, "setValue", "fractions"),
            (self.show_unc_cb, "setChecked", "show_uncertainty"),
        ):
            if k in state and state[k] is not None:
                widget.blockSignals(True)
                getattr(widget, setter)(state[k])
                widget.blockSignals(False)
        self.recompute()
