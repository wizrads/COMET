"""Publication-quality figure export and shared Matplotlib styling for FLASH TPS.

Provides:
  - Standard clinical sans-serif Matplotlib typography (Arial / Helvetica)
    configured at module import and enforced across live GUI plots and PDF exports.
  - Shared dose/rate and volume number formatting (:func:`format_dose_stat`,
    :func:`format_volume_cc`) preserving both sub-cGy raw Monte Carlo values
    (TPS-004) and high single-pulse UHDR rates without cell overflow.
  - Theme-aware Matplotlib figure/axes/toolbar styling (:func:`apply_mpl_theme`,
    :func:`style_mpl_toolbar`, :func:`safe_tight_layout`, :func:`legible_color`)
    with re-tinted toolbar icons for dark and light modes.
  - Multi-page publication PDF export (:func:`export_dvh_pdf`) with white canvas
    and embedded TrueType fonts regardless of active GUI theme.
"""

from __future__ import annotations

import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

import theme

# Shared with panels/dvh.py — UHDR (FLASH) zone marker colour and spine-clearance padding.
UHDR_GREEN = "#16a34a"
DVH_X_PAD_FRAC = 0.018
DVH_Y_BOTTOM_PCT = -2.0

CLINICAL_FONT_STACK = ["Arial", "Helvetica", "Helvetica Neue", "DejaVu Sans"]

GUI_RC = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
    "font.family": "sans-serif",
    "font.sans-serif": CLINICAL_FONT_STACK,
    "font.size": 11.0,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 11.0,
    "ytick.labelsize": 11.0,
    "legend.fontsize": 10.5,
    "lines.linewidth": 2.1,
    "lines.antialiased": True,
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

# Enforce clean Arial/Helvetica clinical typography across all live GUI figures.
mpl.rcParams.update(GUI_RC)

_PUB_RC = {
    **GUI_RC,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.titlesize": 13.0,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.0,
    "axes.edgecolor": "#1f2937",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
}


def configure_mpl_typography() -> None:
    """Ensure Matplotlib rcParams keep standard clinical Arial/Helvetica fonts."""
    mpl.rcParams.update(GUI_RC)


def format_dose_stat(value: float, decimals: int = 3) -> str:
    """Format a dose or dose-rate number cleanly across orders of magnitude.

    Exact zero renders as fixed-point ``0.000``; small nonzero values
    (``0 < |v| < 0.01``) and large UHDR values (``|v| >= 1e5``) use compact
    scientific notation so sub-cGy raw TOPAS statistics never round to ``0.000``
    (TPS-004) and single-pulse FLASH rates never overflow table columns.
    """
    val = float(value)
    if not np.isfinite(val) or val == 0.0:
        return f"{0.0:.{decimals}f}"
    if abs(val) < 0.01 or abs(val) >= 1e5:
        return f"{val:.2e}"
    return f"{val:.{decimals}f}"


def format_volume_cc(value: float) -> str:
    """Format an ROI volume in cm³ cleanly across clinical and mouse scales.

    Mouse hippocampi (~0.02 cm³), optic nerves (~0.002 cm³), and sub-mm³
    structures preserve significant digits instead of collapsing to ``0.00``.
    """
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        return "0.000"
    if val >= 0.1:
        return f"{val:.2f}"
    if val >= 0.01:
        return f"{val:.3f}"
    if val >= 1e-4:
        return f"{val:.4f}"
    return f"{val:.2e}"


def legible_color(rgb, light_bg: bool) -> tuple[float, float, float]:
    """Adjust near-white or near-black ROI colors so curves/labels stay legible."""
    if not rgb:
        return (0.15, 0.39, 0.92) if light_bg else (0.38, 0.65, 0.98)
    r, g, b = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    spread = max(r, g, b) - min(r, g, b)
    if light_bg and lum > 0.76:
        if spread < 0.08:
            return (0.22, 0.27, 0.35)
        scale = 0.66 / max(lum, 1e-6)
        return (min(r * scale, 1.0), min(g * scale, 1.0), min(b * scale, 1.0))
    if not light_bg and lum < 0.20:
        if spread < 0.08:
            return (0.80, 0.84, 0.90)
        boost = 0.30 / max(lum, 1e-6)
        return (min(r * boost, 1.0), min(g * boost, 1.0), min(b * boost, 1.0))
    return (r, g, b)


def apply_mpl_theme(fig, axes=None, colors: dict | None = None) -> dict:
    """Style a Matplotlib figure and axes using the active FLASH TPS palette."""
    configure_mpl_typography()
    c = colors or theme.current_colors()
    if hasattr(theme, "style_mpl"):
        try:
            theme.style_mpl(fig, axes, grid=False)
        except TypeError:
            try:
                theme.style_mpl(fig, axes)
            except Exception:
                pass
        except Exception:
            pass

    fig.patch.set_facecolor(c["bg"])
    if axes is None:
        axes_list = list(fig.axes)
    elif isinstance(axes, (list, tuple)):
        axes_list = list(axes)
    else:
        axes_list = [axes]

    for ax in axes_list:
        ax.set_facecolor(c["card"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color(c["border_hi"])
            ax.spines[side].set_linewidth(0.85)
        ax.tick_params(axis="both", which="both", colors=c["muted"], labelsize=11.0)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontfamily(CLINICAL_FONT_STACK)
            lbl.set_fontweight("normal")
        ax.xaxis.label.set_color(c["text"])
        ax.xaxis.label.set_fontfamily(CLINICAL_FONT_STACK)
        ax.xaxis.label.set_fontweight("bold")
        ax.yaxis.label.set_color(c["text"])
        ax.yaxis.label.set_fontfamily(CLINICAL_FONT_STACK)
        ax.yaxis.label.set_fontweight("bold")
        ax.title.set_color(c["text"])
        ax.title.set_fontfamily(CLINICAL_FONT_STACK)
        ax.title.set_fontweight("bold")

        # Faint horizontal reference lines only (no 2D cage grid).
        ax.grid(False)
        ax.yaxis.grid(
            True,
            which="major",
            color=c["border_hi"],
            linestyle="-",
            linewidth=0.6,
            alpha=0.35,
            zorder=0,
        )
        ax.set_axisbelow(True)
    return c


def _tint_pixmap(base_pm: QPixmap, color: QColor) -> QPixmap:
    """Return a copy of ``base_pm`` tinted to ``color`` preserving alpha & DPR."""
    tinted = QPixmap(base_pm.size())
    tinted.setDevicePixelRatio(base_pm.devicePixelRatio())
    tinted.fill(Qt.transparent)
    painter = QPainter(tinted)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
    painter.drawPixmap(0, 0, base_pm)
    painter.setCompositionMode(QPainter.CompositionMode_SourceIn)
    painter.fillRect(tinted.rect(), color)
    painter.end()
    return tinted


def style_mpl_toolbar(toolbar, canvas=None, colors: dict | None = None) -> None:
    """Streamline and theme NavigationToolbar2QT with crisp re-tinted icons."""
    c = colors or theme.current_colors()
    if canvas is not None:
        canvas.setStyleSheet(f"background-color: {c['bg']}; border: none;")
    if toolbar is None:
        return

    icon_color = QColor(c["text"])
    hidden_names = {"subplots", "customize"}

    prev_visible_non_sep = False
    visible_seps = []
    for act in toolbar.actions():
        label = (act.text() or "").strip().lower()
        if label in hidden_names:
            act.setVisible(False)
            continue

        if act.isSeparator():
            if not prev_visible_non_sep:
                act.setVisible(False)
            else:
                act.setVisible(True)
                visible_seps.append(act)
                prev_visible_non_sep = False
            continue

        prev_visible_non_sep = True
        icon = act.icon()
        if icon.isNull():
            continue
        base_pm = act.property("_base_pixmap")
        if not isinstance(base_pm, QPixmap) or base_pm.isNull():
            base_pm = icon.pixmap(24, 24)
            if not base_pm.isNull():
                act.setProperty("_base_pixmap", base_pm)
        if isinstance(base_pm, QPixmap) and not base_pm.isNull():
            act.setIcon(QIcon(_tint_pixmap(base_pm, icon_color)))

    # Hide trailing separator if the last visible action before the coord label was hidden.
    non_sep_tail = False
    for act in reversed(toolbar.actions()):
        if not act.isVisible():
            continue
        if act.isSeparator():
            if not non_sep_tail:
                act.setVisible(False)
            break
        if (act.text() or "").strip() or not act.icon().isNull():
            non_sep_tail = True
            break

    toolbar.setStyleSheet(
        f"QToolBar {{ background: {c['bg_alt']}; border: none; "
        f"border-top: 1px solid {c['border']}; spacing: 2px; padding: 2px 6px; }}"
        f"QToolButton {{ background: transparent; border: 1px solid transparent; "
        f"border-radius: 4px; padding: 2px; }}"
        f"QToolButton:hover {{ background: {c['card_hi']}; border-color: {c['border_hi']}; }}"
        f"QToolButton:checked {{ background: {c['sel']}; border-color: {c['accent']}; }}"
        f"QLabel {{ color: {c['muted']}; font-family: \"Arial\", \"Helvetica Neue\", \"Helvetica\"; "
        f"font-size: 11px; padding-left: 6px; }}"
    )


def safe_tight_layout(fig, canvas=None, pad: float = 0.85) -> None:
    """Apply tight_layout without emitting warnings when a canvas is hidden/tiny."""
    if canvas is not None and (canvas.width() < 220 or canvas.height() < 160):
        fig.subplots_adjust(left=0.11, right=0.97, top=0.90, bottom=0.15)
        return
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Tight layout not applied.*", category=UserWarning)
        try:
            fig.tight_layout(pad=pad)
        except Exception:
            fig.subplots_adjust(left=0.11, right=0.97, top=0.90, bottom=0.15)


def _make_stats_table(ax, col_labels, rows):
    """Render a clean publication statistics table into a hidden axes."""
    ax.axis("off")
    if not rows:
        return
    row_colors = [
        ["#f8fafc" if i % 2 == 0 else "#ffffff"] * len(col_labels)
        for i in range(len(rows))
    ]
    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="right",
        loc="center",
        cellColours=row_colors,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.35)
    for (r, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#dce2ec")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_text_props(
                fontweight="bold",
                color="#111827",
                ha="left" if col == 0 else "right",
            )
            cell.set_facecolor("#eef2f7")
        else:
            cell.set_text_props(
                fontweight="normal",
                color="#1f2937",
                ha="left" if col == 0 else "right",
            )


def _build_dvh_figure(
    dvhs,
    plot_data,
    title="",
    xlabel="Dose (Gy)",
    ylabel="Volume (%)",
):
    fig = plt.figure(figsize=(10.0, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.68, 0.32], hspace=0.38)
    ax_dvh = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])

    max_x = 0.0
    max_y = 0.0
    for curve in plot_data:
        xs = np.asarray(curve["x_disp"], dtype=float)
        ys = np.asarray(curve["y"], dtype=float)
        mask = xs >= 0.0
        if not mask.any():
            continue
        color = legible_color(curve.get("color"), light_bg=True)
        if curve.get("y_lo") is not None and curve.get("y_hi") is not None:
            y_lo = np.asarray(curve["y_lo"], dtype=float)[mask]
            y_hi = np.asarray(curve["y_hi"], dtype=float)[mask]
            ax_dvh.fill_between(
                xs[mask],
                y_lo,
                y_hi,
                color=color,
                alpha=0.18,
                linewidth=0,
                zorder=2,
                label="_nolegend_",
            )
            max_y = max(max_y, float(y_hi.max()))
        ax_dvh.plot(
            xs[mask],
            ys[mask],
            color=color,
            linewidth=2.1,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
            label=curve["name"],
        )
        max_x = max(max_x, float(xs[mask].max()))
        max_y = max(max_y, float(ys[mask].max()))

    ax_dvh.set_xlabel(xlabel)
    ax_dvh.set_ylabel(ylabel)
    x_top = max_x * 1.05 if max_x > 0 else 1.0
    ax_dvh.set_xlim(-DVH_X_PAD_FRAC * x_top, x_top)
    if ylabel == "Volume (%)":
        ax_dvh.set_ylim(DVH_Y_BOTTOM_PCT, 103.5)
        ax_dvh.set_yticks([0, 20, 40, 60, 80, 100])
    else:
        y_top = max(max_y * 1.06, 1e-6)
        ax_dvh.set_ylim(-DVH_X_PAD_FRAC * y_top, y_top)
    ax_dvh.spines["top"].set_visible(False)
    ax_dvh.spines["right"].set_visible(False)
    ax_dvh.grid(False)
    ax_dvh.yaxis.grid(
        True, which="major", linestyle="-", linewidth=0.6,
        color="#cbd5e1", alpha=0.45, zorder=0,
    )
    ax_dvh.set_axisbelow(True)
    if plot_data:
        ax_dvh.legend(loc="upper right", frameon=False, borderaxespad=0.3, labelspacing=0.38)
    ax_dvh.set_title(title or "Cumulative DVH", pad=8)

    has_unc = any(
        "voxel_mean_sigma_gy" in d or "mean_sigma_gy" in d for d in dvhs.values()
    )
    col_labels = [
        "Structure", "Volume (cm³)", "Mean (Gy)",
        "Max (Gy)", "D95 (Gy)", "D50 (Gy)", "D5 (Gy)",
    ]
    if has_unc:
        col_labels.append("MC ±1σ (Gy)")
    rows = []
    for name, d in dvhs.items():
        row = [
            name,
            format_volume_cc(d["volume_cc"]),
            format_dose_stat(d["mean"], 2),
            format_dose_stat(d["max"], 2),
            format_dose_stat(d["D95"], 2),
            format_dose_stat(d["D50"], 2),
            format_dose_stat(d["D5"], 2),
        ]
        if has_unc:
            sig = d.get("voxel_mean_sigma_gy", d.get("mean_sigma_gy"))
            row.append(f"±{format_dose_stat(sig, 2)}" if sig is not None else "—")
        rows.append(row)
    _make_stats_table(ax_tbl, col_labels, rows)
    return fig


def _build_drvh_figure(drvhs, drvh_plot_data, uhdr_threshold=40.0, title=""):
    fig = plt.figure(figsize=(10.0, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.68, 0.32], hspace=0.38)
    ax_dr = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])

    max_x = 0.0
    for curve in drvh_plot_data:
        xs = np.asarray(curve["x_disp"], dtype=float)
        ys = np.asarray(curve["y"], dtype=float)
        if xs.size == 0:
            continue
        color = legible_color(curve.get("color"), light_bg=True)
        name = curve["name"]
        d = drvhs.get(name, {})
        uhdr_pct = d.get("v_uhdr_pct", 0.0)
        if curve.get("y_lo") is not None and curve.get("y_hi") is not None:
            y_lo = np.asarray(curve["y_lo"], dtype=float)
            y_hi = np.asarray(curve["y_hi"], dtype=float)
            ax_dr.fill_between(
                xs,
                y_lo,
                y_hi,
                color=color,
                alpha=0.18,
                linewidth=0,
                zorder=2,
                label="_nolegend_",
            )
        ax_dr.plot(
            xs,
            ys,
            color=color,
            linewidth=2.1,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
            label=f"{name} ({uhdr_pct:.0f}% ≥ UHDR)",
        )
        max_x = max(max_x, float(xs.max()))

    x_top = (
        max(max_x, uhdr_threshold * 1.08) * 1.05
        if max_x >= uhdr_threshold * 0.25
        else (max_x * 1.05 if max_x > 0 else uhdr_threshold * 1.2)
    )
    x_top = x_top if x_top > 0 else 1.0
    ax_dr.set_xlim(-DVH_X_PAD_FRAC * x_top, x_top)
    ax_dr.set_ylim(DVH_Y_BOTTOM_PCT, 103.5)
    ax_dr.set_yticks([0, 20, 40, 60, 80, 100])

    if drvh_plot_data and x_top >= uhdr_threshold:
        ax_dr.axvline(
            uhdr_threshold,
            color=UHDR_GREEN,
            linestyle=(0, (4, 3)),
            linewidth=1.25,
            zorder=1,
            label=f"UHDR ({uhdr_threshold:g} Gy/s)",
        )
        if x_top > uhdr_threshold:
            ax_dr.axvspan(uhdr_threshold, x_top, alpha=0.09, color=UHDR_GREEN, lw=0, zorder=0)

    ax_dr.set_xlabel("Dose Rate (Gy/s)")
    ax_dr.set_ylabel("Volume (%)")
    ax_dr.spines["top"].set_visible(False)
    ax_dr.spines["right"].set_visible(False)
    ax_dr.grid(False)
    ax_dr.yaxis.grid(
        True, which="major", linestyle="-", linewidth=0.6,
        color="#cbd5e1", alpha=0.45, zorder=0,
    )
    ax_dr.set_axisbelow(True)
    if drvh_plot_data:
        ax_dr.legend(loc="upper right", frameon=False, borderaxespad=0.3, labelspacing=0.38)
    hdr = f"Dose-Rate Volume Histogram (UHDR ≥ {uhdr_threshold:g} Gy/s)"
    ax_dr.set_title((f"{title} · " if title else "") + hdr, pad=8)

    has_unc = any(
        "voxel_mean_mdr_sigma" in d or "mean_mdr_sigma" in d for d in drvhs.values()
    )
    col_labels = [
        "Structure", "Volume (cm³)", "Mean (Gy/s)", "Max (Gy/s)",
        "DR95 (Gy/s)", "DR50 (Gy/s)", "DR5 (Gy/s)", "UHDR (%)",
    ]
    if has_unc:
        col_labels.append("MC ±1σ (Gy/s)")
    rows = []
    for name, d in drvhs.items():
        row = [
            name,
            format_volume_cc(d["volume_cc"]),
            format_dose_stat(d["mean_mdr"], 2),
            format_dose_stat(d["max_mdr"], 2),
            format_dose_stat(d["MDR95"], 2),
            format_dose_stat(d["MDR50"], 2),
            format_dose_stat(d["MDR5"], 2),
            f"{d['v_uhdr_pct']:.1f}",
        ]
        if has_unc:
            sig = d.get("voxel_mean_mdr_sigma", d.get("mean_mdr_sigma"))
            row.append(f"±{format_dose_stat(sig, 2)}" if sig is not None else "—")
        rows.append(row)
    _make_stats_table(ax_tbl, col_labels, rows)
    return fig


def build_mc_records_figure(
    mc_records: dict,
    *,
    title: str = "",
    extra_rows: list[tuple[str, str]] | None = None,
    figsize: tuple[float, float] = (10.0, 6.2),
):
    """Render a white-canvas AAPM TG-268 RECORDS simulation summary page."""
    from panels.uncertainty import format_records_summary_rows

    rec_rows = format_records_summary_rows(mc_records)
    rows = [list(r) for r in (extra_rows or [])] + [list(r) for r in rec_rows]
    if not rows:
        return None

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111)
    ax.axis("off")

    hdr = "Monte Carlo Simulation Parameters (AAPM TG-268 RECORDS)"
    ax.set_title(
        (f"{title} · " if title else "") + hdr,
        fontsize=12.5,
        fontweight="bold",
        color="#111827",
        pad=14,
    )

    row_colors = [
        ["#f8fafc" if i % 2 == 0 else "#ffffff", "#f8fafc" if i % 2 == 0 else "#ffffff"]
        for i in range(len(rows))
    ]
    tbl = ax.table(
        cellText=rows,
        colLabels=["Simulation Parameter", "Reported Value"],
        colWidths=[0.32, 0.68],
        cellLoc="left",
        loc="upper center",
        cellColours=row_colors,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.0)
    tbl.scale(1.0, 1.55)
    for (r, _col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#dce2ec")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_text_props(fontweight="bold", color="#111827", ha="left")
            cell.set_facecolor("#eef2f7")
        else:
            cell.set_text_props(fontweight="normal", color="#1f2937", ha="left")
    return fig


def export_dvh_pdf(
    path: str,
    dvhs: dict,
    plot_data: list,
    drvhs: dict = None,
    drvh_plot_data: list = None,
    uhdr_threshold: float = 40.0,
    title: str = "",
    xlabel: str = "Dose (Gy)",
    ylabel: str = "Volume (%)",
    mc_records: dict | None = None,
) -> None:
    """Write a publication-ready multi-page PDF of DVH, optional DRVH, and TG-268 RECORDS."""
    if not dvhs or not plot_data:
        raise ValueError("No DVH data to export.")

    with mpl.rc_context(_PUB_RC):
        with PdfPages(path) as pdf:
            fig1 = _build_dvh_figure(
                dvhs, plot_data, title=title, xlabel=xlabel, ylabel=ylabel
            )
            pdf.savefig(fig1, bbox_inches="tight", pad_inches=0.06)
            plt.close(fig1)

            if drvhs and drvh_plot_data:
                fig2 = _build_drvh_figure(
                    drvhs,
                    drvh_plot_data,
                    uhdr_threshold=uhdr_threshold,
                    title=title,
                )
                pdf.savefig(fig2, bbox_inches="tight", pad_inches=0.06)
                plt.close(fig2)

            if mc_records:
                fig3 = build_mc_records_figure(mc_records, title=title)
                if fig3 is not None:
                    pdf.savefig(fig3, bbox_inches="tight", pad_inches=0.08)
                    plt.close(fig3)
