"""Line-profile window for the CT viewer.

Opened when the user drags a profile line across an MPR view: plots dose or
UHDR dose rate (with optional Monte Carlo 1-sigma confidence ribbon and sparse
error bars) and CT number against distance along that line, with interactive
crosshair readout, scroll-wheel zoom, Matplotlib navigation toolbar, and CSV
export of the sampled values.
"""

from __future__ import annotations

import csv
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

import theme
from panels.figures import (
    CLINICAL_FONT_STACK,
    apply_mpl_theme,
    format_dose_stat,
    safe_tight_layout,
    style_mpl_toolbar,
)
from panels.uncertainty import (
    decimated_errorbar_indices,
    infield_uncertainty_summary,
)

MODE_DOSE = "Dose (Gy)"
MODE_DOSE_RATE = "Dose Rate (Gy/s)"


class ProfileWindow(QDialog):
    """Non-modal dose / dose-rate / HU profile plot along a 3D line."""

    def __init__(self, parent, profile: dict[str, Any]):
        """``profile`` is the dict produced by ``CTViewerPanel._sample_profile``."""
        super().__init__(parent)
        self.setWindowTitle(f"Line Profile — {profile['view']}")
        self.setWindowFlag(Qt.Window, True)
        self.resize(800, 550)
        self._profile = profile
        self._home_xlim: tuple[float, float] | None = None
        self._hover_artists = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        p0, p1 = profile["p0"], profile["p1"]
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        header = QLabel(
            f"{profile['view']}  ·  Length {profile['length_mm']:.2f} mm  ·  "
            f"{len(profile['distance'])} samples    "
            f"({p0[0]:.1f}, {p0[1]:.1f}, {p0[2]:.1f}) to "
            f"({p1[0]:.1f}, {p1[1]:.1f}, {p1[2]:.1f}) mm LPS"
        )
        header.setObjectName("mutedLabel")
        top_row.addWidget(header, 1)

        t_deliv = profile.get("delivery_time_s")
        has_deliv = t_deliv is not None and float(t_deliv) > 0.0
        init_rate = "Gy/s" in str(profile.get("dose_label", "")) or profile.get("mode") == "dose_rate"

        self._mode_combo = QComboBox()
        self._mode_combo.addItems([MODE_DOSE, MODE_DOSE_RATE])
        self._mode_combo.setCurrentIndex(1 if init_rate else 0)
        self._mode_combo.setToolTip("Switch vertical axis between Dose (Gy) and UHDR Dose Rate (Gy/s).")
        can_switch_mode = profile.get("dose") is not None and (has_deliv or init_rate)
        self._mode_combo.setVisible(can_switch_mode)
        self._mode_combo.setEnabled(can_switch_mode)
        self._mode_combo.currentIndexChanged.connect(self._replot)
        top_row.addWidget(self._mode_combo)

        has_sigma = (
            profile.get("dose_sigma") is not None
            or profile.get("dose_sigma_gy") is not None
            or profile.get("dose_rate_sigma") is not None
        )
        self._cb_unc = QCheckBox("Show ±1σ")
        self._cb_unc.setChecked(True)
        self._cb_unc.setEnabled(has_sigma)
        self._cb_unc.setToolTip("Show Monte Carlo 1-sigma confidence ribbon and sparse error bars.")
        self._cb_unc.toggled.connect(self._replot)
        top_row.addWidget(self._cb_unc)
        layout.addLayout(top_row)

        self.figure = Figure(figsize=(7.5, 4.4))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        style_mpl_toolbar(self.toolbar, self.canvas)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.toolbar)

        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_click)

        row = QHBoxLayout()
        self._cb_hu = QCheckBox("CT Number (HU)")
        self._cb_hu.setChecked(profile.get("dose") is None)
        self._cb_hu.setEnabled(profile.get("hu") is not None)
        self._cb_hu.toggled.connect(self._replot)
        row.addWidget(self._cb_hu)

        self._cb_markers = QCheckBox("Sample markers")
        self._cb_markers.toggled.connect(self._replot)
        row.addWidget(self._cb_markers)
        row.addStretch()

        self.export_csv_btn = QPushButton("Export CSV…")
        self.export_csv_btn.setToolTip("Export sampled line profile and 1-sigma uncertainty to CSV.")
        self.export_csv_btn.clicked.connect(self._on_export_csv)
        row.addWidget(self.export_csv_btn)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        row.addWidget(btn_close)
        layout.addLayout(row)

        self._stats_lbl = QLabel("")
        self._stats_lbl.setWordWrap(True)
        self._stats_lbl.setObjectName("mutedLabel")
        layout.addWidget(self._stats_lbl)

        self._replot()

    # ── Mode & Uncertainty Resolution ────────────────────────────────────

    def set_dose_mode(self, mode: str):
        """Switch between ``'dose'`` (Gy) and ``'dose_rate'`` (Gy/s)."""
        want_rate = mode in ("dose_rate", MODE_DOSE_RATE)
        self._mode_combo.setCurrentIndex(1 if want_rate else 0)

    def _is_rate_mode(self) -> bool:
        if self._mode_combo.isEnabled():
            return self._mode_combo.currentIndex() == 1
        return "Gy/s" in str(self._profile.get("dose_label", ""))

    def _resolved_series(self) -> tuple[
        np.ndarray | None,
        np.ndarray | None,
        str,
        np.ndarray | None,
        np.ndarray | None,
        float | None,
    ]:
        """Return ``(y_plot, sigma_plot, y_label, dose_gy, sigma_gy, delivery_time_s)``."""
        p = self._profile
        raw_dose = p.get("dose")
        if raw_dose is None and p.get("dose_gy") is None:
            return None, None, MODE_DOSE, None, None, None

        t_raw = p.get("delivery_time_s")
        t_s = float(t_raw) if (t_raw is not None and float(t_raw) > 0.0) else None
        input_is_rate = "Gy/s" in str(p.get("dose_label", ""))

        if p.get("dose_gy") is not None:
            dose_gy = np.asarray(p["dose_gy"], dtype=float)
        elif input_is_rate and t_s is not None:
            dose_gy = np.asarray(raw_dose, dtype=float) * t_s
        elif not input_is_rate and raw_dose is not None:
            dose_gy = np.asarray(raw_dose, dtype=float)
        else:
            dose_gy = None

        if p.get("dose_sigma_gy") is not None:
            sigma_gy = np.asarray(p["dose_sigma_gy"], dtype=float)
        elif p.get("dose_sigma") is not None:
            sigma_gy = np.asarray(p["dose_sigma"], dtype=float)
        else:
            sigma_gy = None

        is_rate = self._is_rate_mode()
        if is_rate:
            y_label = MODE_DOSE_RATE
            if dose_gy is not None and t_s is not None:
                y_arr = dose_gy / t_s
            else:
                y_arr = np.asarray(raw_dose, dtype=float)

            if p.get("dose_rate_sigma") is not None:
                s_arr = np.asarray(p["dose_rate_sigma"], dtype=float)
            elif sigma_gy is not None and t_s is not None:
                s_arr = sigma_gy / t_s
            elif sigma_gy is not None and input_is_rate and t_s is None:
                s_arr = sigma_gy
            else:
                s_arr = None
        else:
            y_label = str(p.get("dose_label") or MODE_DOSE)
            if "Gy/s" in y_label:
                y_label = MODE_DOSE
            y_arr = dose_gy if dose_gy is not None else np.asarray(raw_dose, dtype=float)
            s_arr = sigma_gy

        return y_arr, s_arr, y_label, dose_gy, sigma_gy, t_s

    def on_theme_changed(self):
        """Refresh plot and toolbar colors when light/dark mode toggles."""
        style_mpl_toolbar(self.toolbar, self.canvas)
        self._replot()

    # ── Plotting & Readouts ──────────────────────────────────────────────

    def _replot(self):
        c = theme.current_colors()
        dose_color = c["accent_hi"] if theme.current_mode() == "dark" else c["accent"]
        hu_color = c["warn"]

        p = self._profile
        x = np.asarray(p["distance"], dtype=float)
        d_arr, s_arr, y_label, _dose_gy, _sigma_gy, _t_s = self._resolved_series()
        hu = p.get("hu")
        style = "-o" if self._cb_markers.isChecked() else "-"
        show_unc = (
            d_arr is not None
            and s_arr is not None
            and s_arr.shape == d_arr.shape
            and self._cb_unc.isChecked()
        )

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        apply_mpl_theme(self.figure, ax, c)
        lines, labels = [], []

        if d_arr is not None:
            curve_lbl = f"{y_label} (±1σ)" if show_unc else y_label
            if show_unc:
                s_pos = np.maximum(s_arr, 0.0)
                y_lo = np.maximum(0.0, d_arr - s_pos)
                y_hi = d_arr + s_pos
                ax.fill_between(
                    x,
                    y_lo,
                    y_hi,
                    color=dose_color,
                    alpha=0.22,
                    linewidth=0,
                    zorder=2,
                    label="_nolegend_",
                )
                idx = decimated_errorbar_indices(len(x), target_bars=20)
                if idx.size > 0:
                    ax.errorbar(
                        x[idx],
                        d_arr[idx],
                        yerr=[d_arr[idx] - y_lo[idx], y_hi[idx] - d_arr[idx]],
                        fmt="none",
                        ecolor=dose_color,
                        capsize=2.5,
                        elinewidth=0.9,
                        alpha=0.75,
                        zorder=3,
                        label="_nolegend_",
                    )
                d_min, d_max = float(y_lo.min()), float(y_hi.max())
            else:
                d_min, d_max = float(d_arr.min()), float(d_arr.max())

            (ln,) = ax.plot(
                x,
                d_arr,
                style,
                color=dose_color,
                linewidth=2.1,
                markersize=3.2,
                solid_capstyle="round",
                zorder=4,
                label=curve_lbl,
            )
            ax.set_ylabel(y_label, color=dose_color, fontsize=11.5, fontweight="bold")
            ax.tick_params(axis="y", labelcolor=dose_color, labelsize=11.0)
            for lbl in ax.get_yticklabels():
                lbl.set_fontweight("normal")
            span = max(d_max - d_min, max(abs(d_max) * 0.08, 1e-9))
            ax.set_ylim(
                max(0.0, d_min - 0.04 * span) if d_min >= 0 else d_min - 0.06 * span,
                d_max + 0.07 * span,
            )
            lines.append(ln)
            labels.append(curve_lbl)
        else:
            ax.set_ylabel("CT Number (HU)", fontsize=11.5, fontweight="bold")

        if hu is not None and self._cb_hu.isChecked():
            h_arr = np.asarray(hu, dtype=float)
            if d_arr is not None:
                ax_hu = ax.twinx()
                ax_hu.patch.set_visible(False)
                ax_hu.spines["top"].set_visible(False)
                ax_hu.spines["left"].set_visible(False)
                ax_hu.spines["bottom"].set_visible(False)
                ax_hu.spines["right"].set_visible(True)
                ax_hu.spines["right"].set_color(c["border_hi"])
                ax_hu.spines["right"].set_linewidth(0.85)
                ax_hu.grid(False)
            else:
                ax_hu = ax
            (ln,) = ax_hu.plot(
                x,
                h_arr,
                style,
                color=hu_color,
                linewidth=1.55 if d_arr is not None else 2.1,
                markersize=3.0,
                alpha=0.90,
                solid_capstyle="round",
                label="CT Number (HU)",
            )
            ax_hu.set_ylabel("CT Number (HU)", color=hu_color, fontsize=11.5, fontweight="bold")
            ax_hu.tick_params(axis="y", colors=c["muted"], labelcolor=hu_color, labelsize=11.0)
            for lbl in ax_hu.get_yticklabels():
                lbl.set_fontfamily(CLINICAL_FONT_STACK)
                lbl.set_fontweight("normal")
            lines.append(ln)
            labels.append("CT Number (HU)")

        ax.set_xlabel("Distance (mm)", fontsize=11.5, fontweight="bold")
        if x.size > 1 and float(x[-1]) > float(x[0]):
            self._home_xlim = (float(x[0]), float(x[-1]))
            ax.set_xlim(*self._home_xlim)
        else:
            self._home_xlim = None

        if len(lines) > 1 or show_unc:
            leg = ax.legend(lines, labels, loc="upper right", fontsize=10.0, frameon=False)
            for txt in leg.get_texts():
                txt.set_color(c["text"])
                txt.set_fontweight("normal")

        vline = ax.axvline(
            0.0, color=c["muted"], lw=0.75, ls=":", alpha=0.75, visible=False, zorder=5, label="_nolegend_"
        )
        hline = ax.axhline(
            0.0, color=c["muted"], lw=0.75, ls=":", alpha=0.75, visible=False, zorder=5, label="_nolegend_"
        )
        (dot,) = ax.plot(
            [0.0], [0.0], "o", ms=4.5, color=dose_color if d_arr is not None else hu_color,
            mec=c["card"], mew=1.0, visible=False, zorder=6, label="_nolegend_",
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
                boxstyle="round,pad=0.38",
                fc=c["card_hi"],
                ec=c["border_hi"],
                lw=0.8,
                alpha=0.96,
            ),
            zorder=7,
        )
        annot.set_visible(False)
        self._hover_artists = (ax, vline, hline, dot, annot)

        safe_tight_layout(self.figure, self.canvas, pad=0.8)
        self.canvas.draw_idle()

        bits = []
        if d_arr is not None:
            bits.append(
                f"{y_label}: max {format_dose_stat(d_arr.max())}, "
                f"mean {format_dose_stat(d_arr.mean())}, min {format_dose_stat(d_arr.min())}"
            )
            if s_arr is not None and s_arr.shape == d_arr.shape:
                summary = infield_uncertainty_summary(d_arr, s_arr, threshold_frac=0.50)
                if summary is not None:
                    mean_sig, mean_pct = summary
                    short_u = "Gy/s" if self._is_rate_mode() else "Gy"
                    bits.append(
                        f"In-field (±1σ): ±{format_dose_stat(mean_sig)} {short_u} / {mean_pct:.1f}%"
                    )
        if hu is not None:
            h = np.asarray(hu, dtype=float)
            bits.append(f"HU: max {h.max():.0f}, mean {h.mean():.0f}, min {h.min():.0f}")
        self._stats_lbl.setText("   ·   ".join(bits))

    def _on_hover(self, event):
        if self._hover_artists is None:
            return
        ax, vline, hline, dot, annot = self._hover_artists
        p = self._profile
        x = np.asarray(p["distance"], dtype=float)
        if event.inaxes not in self.figure.axes or event.xdata is None or x.size < 2:
            if annot.get_visible():
                vline.set_visible(False)
                hline.set_visible(False)
                dot.set_visible(False)
                annot.set_visible(False)
                self.canvas.draw_idle()
            return

        xq = float(np.clip(event.xdata, float(x[0]), float(x[-1])))
        d_arr, s_arr, y_label, _d_gy, _s_gy, _t_s = self._resolved_series()
        hu = p.get("hu")
        rows = [f"Distance: {xq:.2f} mm"]

        if d_arr is not None:
            yq = float(np.interp(xq, x, d_arr))
            if s_arr is not None and s_arr.shape == d_arr.shape and self._cb_unc.isChecked():
                sq = float(np.interp(xq, x, s_arr))
                rows.append(f"{y_label}: {format_dose_stat(yq, 3)} ± {format_dose_stat(sq, 2)}")
            else:
                rows.append(f"{y_label}: {format_dose_stat(yq, 3)}")
            if hu is not None and self._cb_hu.isChecked():
                hq = float(np.interp(xq, x, np.asarray(hu, dtype=float)))
                rows.append(f"HU: {hq:.0f}")
        elif hu is not None:
            yq = float(np.interp(xq, x, np.asarray(hu, dtype=float)))
            rows.append(f"HU: {yq:.0f}")
        else:
            return

        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        dx_pt = -132 if (x1 > x0 and (xq - x0) / (x1 - x0) > 0.65) else 12
        dy_pt = -48 if (y1 > y0 and (yq - y0) / (y1 - y0) > 0.75) else 10

        vline.set_xdata([xq, xq])
        hline.set_ydata([yq, yq])
        dot.set_data([xq], [yq])
        annot.xy = (xq, yq)
        annot.set_position((dx_pt, dy_pt))
        annot.set_text("\n".join(rows))
        vline.set_visible(True)
        hline.set_visible(True)
        dot.set_visible(True)
        annot.set_visible(True)
        self.canvas.draw_idle()

    def _on_scroll(self, event):
        if not self.figure.axes or event.xdata is None or self._home_xlim is None:
            return
        ax = self.figure.axes[0]
        x0, x1 = ax.get_xlim()
        span = x1 - x0
        if span <= 0:
            return
        factor = 0.84 if event.button == "up" else (1.0 / 0.84)
        full_lo, full_hi = self._home_xlim
        new_span = min(max(span * factor, (full_hi - full_lo) * 0.04), full_hi - full_lo)
        rel = (event.xdata - x0) / span
        nx0 = max(full_lo, event.xdata - rel * new_span)
        nx1 = min(full_hi, nx0 + new_span)
        nx0 = max(full_lo, nx1 - new_span)
        ax.set_xlim(nx0, nx1)
        self.canvas.draw_idle()

    def _on_click(self, event):
        if event.dblclick and self._home_xlim is not None and self.figure.axes:
            self.figure.axes[0].set_xlim(*self._home_xlim)
            self.canvas.draw_idle()

    def export_csv(self, path: str):
        """Write the sampled 1D line profile and 1-sigma uncertainty columns to ``path``."""
        p = self._profile
        d_arr, s_arr, y_label, dose_gy, sigma_gy, t_s = self._resolved_series()
        is_rate = self._is_rate_mode()

        rate_vals: np.ndarray | None = None
        rate_sig_vals: np.ndarray | None = None
        if t_s is not None and dose_gy is not None:
            rate_vals = dose_gy / t_s
            if sigma_gy is not None:
                rate_sig_vals = sigma_gy / t_s
        elif is_rate and d_arr is not None:
            rate_vals = d_arr
            rate_sig_vals = s_arr

        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            head = ["distance_mm", "x_mm", "y_mm", "z_mm"]
            if d_arr is not None:
                head.append(y_label)
            if sigma_gy is not None:
                head.append("dose_sigma_gy")
            if rate_vals is not None and not is_rate:
                head.append("dose_rate_gy_s")
            if rate_sig_vals is not None:
                head.append("dose_rate_sigma_gy_s")
            if p.get("hu") is not None:
                head.append("HU")
            w.writerow(head)

            for i, dist in enumerate(p["distance"]):
                pt = p["points"][i]
                row = [f"{dist:.4f}", f"{pt[0]:.4f}", f"{pt[1]:.4f}", f"{pt[2]:.4f}"]
                if d_arr is not None:
                    row.append(f"{d_arr[i]:.6g}")
                if sigma_gy is not None:
                    row.append(f"{sigma_gy[i]:.6g}")
                if rate_vals is not None and not is_rate:
                    row.append(f"{rate_vals[i]:.6g}")
                if rate_sig_vals is not None:
                    row.append(f"{rate_sig_vals[i]:.6g}")
                if p.get("hu") is not None:
                    row.append(f"{p['hu'][i]:.2f}")
                w.writerow(row)

    def _on_export_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Line Profile", "line_profile.csv",
            "CSV (*.csv);;All files (*)",
        )
        if not path:
            return
        try:
            self.export_csv(path)
        except OSError as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not write:\n{exc}")
            return
        self._stats_lbl.setText(f"Exported: {path}")
