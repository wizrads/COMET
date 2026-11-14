"""Publication-quality figure export and shared Matplotlib styling for FLASH TPS.

Provides:
  - Shared dose/rate number formatting (:func:`format_dose_stat`) that preserves
    small nonzero raw Monte Carlo values (TPS-004).
  - Theme-aware Matplotlib figure/axes/toolbar styling (:func:`apply_mpl_theme`,
    :func:`style_mpl_toolbar`, :func:`legible_color`) for dark and light modes.
  - Multi-page publication PDF export (:func:`export_dvh_pdf`) with white canvas
    and embedded TrueType fonts regardless of active GUI theme.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

import theme

# Shared with panels/dvh.py — UHDR (FLASH) zone marker colour.
UHDR_GREEN = "#2e8b57"

_PUB_RC = {
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,          # TrueType embedding for journal submission
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "normal",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "lines.linewidth": 1.9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#1f2937",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
}


def format_dose_stat(value: float, decimals: int = 3) -> str:
    """Format a dose or dose-rate number cleanly across orders of magnitude.

    Exact zero renders as fixed-point ``0.000``; small nonzero values
    (``0 < |v| < 0.01``) use compact scientific notation so valid sub-cGy
    raw TOPAS statistics never appear as ``0.000`` (TPS-004).
    """
    val = float(value)
    if val == 0.0:
        return f"{0.0:.{decimals}f}"
    if abs(val) < 0.01:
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
        return (0.20, 0.45, 0.85) if light_bg else (0.45, 0.70, 1.0)
    r, g, b = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    spread = max(r, g, b) - min(r, g, b)
    if light_bg and lum > 0.78:
        if spread < 0.08:
            return (0.24, 0.29, 0.37)
        scale = 0.68 / max(lum, 1e-6)
        return (min(r * scale, 1.0), min(g * scale, 1.0), min(b * scale, 1.0))
    if not light_bg and lum < 0.18:
        if spread < 0.08:
            return (0.78, 0.82, 0.88)
        boost = 0.28 / max(lum, 1e-6)
        return (min(r * boost, 1.0), min(g * boost, 1.0), min(b * boost, 1.0))
    return (r, g, b)


def apply_mpl_theme(fig, axes=None, colors: dict | None = None) -> dict:
    """Style a Matplotlib figure and axes using the active FLASH TPS palette."""
    c = colors or theme.current_colors()
    if hasattr(theme, "style_mpl"):
        try:
            theme.style_mpl(fig, axes)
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
            ax.spines[side].set_color(c["border_hi"])
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(axis="both", colors=c["muted"], labelsize=9.5)
        ax.xaxis.label.set_color(c["text"])
        ax.yaxis.label.set_color(c["text"])
        ax.title.set_color(c["text"])
        ax.grid(True, color=c["border"], linestyle="-", linewidth=0.6, alpha=0.65)
    return c


def style_mpl_toolbar(toolbar, canvas=None, colors: dict | None = None) -> None:
    """Apply minimal theme-matching surface styling to NavigationToolbar2QT."""
    c = colors or theme.current_colors()
    if canvas is not None:
        canvas.setStyleSheet(f"background-color: {c['bg']}; border: none;")
    if toolbar is None:
        return
    toolbar.setStyleSheet(
        f"QToolBar {{ background: {c['bg_alt']}; border: none; "
        f"border-top: 1px solid {c['border']}; spacing: 2px; padding: 2px 4px; }}"
        f"QToolButton {{ background: transparent; border: 1px solid transparent; "
        f"border-radius: 4px; padding: 2px; }}"
        f"QToolButton:hover {{ background: {c['card_hi']}; border-color: {c['border_hi']}; }}"
        f"QToolButton:checked {{ background: {c['sel']}; border-color: {c['accent']}; }}"
        f"QLabel {{ color: {c['muted']}; font-size: 11px; padding-left: 4px; }}"
    )


def _make_stats_table(ax, col_labels, rows):
    """Render a clean publication statistics table into a hidden axes."""
    ax.axis("off")
    if not rows:
        return
    row_colors = [
        ["#f8f9fb" if i % 2 == 0 else "#ffffff"] * len(col_labels)
        for i in range(len(rows))
    ]
    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        cellColours=row_colors,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.3)
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d8dee9")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_text_props(fontweight="bold", color="#111827")
            cell.set_facecolor("#eef1f6")


def _build_dvh_figure(
    dvhs,
    plot_data,
    title="",
    xlabel="Dose (Gy)",
    ylabel="Volume (%)",
):
    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.68, 0.32], hspace=0.42)
    ax_dvh = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])

    for curve in plot_data:
        xs = np.asarray(curve["x_disp"])
        ys = np.asarray(curve["y"])
        mask = xs >= 0.0
        color = legible_color(curve.get("color"), light_bg=True)
        ax_dvh.plot(xs[mask], ys[mask], color=color, label=curve["name"])

    ax_dvh.set_xlabel(xlabel)
    ax_dvh.set_ylabel(ylabel)
    ax_dvh.set_xlim(left=0)
    if ylabel == "Volume (%)":
        ax_dvh.set_ylim(0, 105)
        ax_dvh.yaxis.set_major_locator(mpl.ticker.MultipleLocator(20))
    else:
        ax_dvh.set_ylim(bottom=0)
    ax_dvh.grid(axis="both", which="major", linestyle="--", linewidth=0.5,
                color="#d0d7e2", alpha=0.8)
    ax_dvh.legend(loc="upper right", frameon=False, borderaxespad=0.3)
    if title:
        ax_dvh.set_title(title, pad=6)

    col_labels = [
        "Structure", "Vol (cm³)", "Mean (Gy)",
        "Max (Gy)", "D95 (Gy)", "D50 (Gy)", "D5 (Gy)",
    ]
    rows = [
        [
            name,
            format_volume_cc(d["volume_cc"]),
            format_dose_stat(d["mean"], 2),
            format_dose_stat(d["max"], 2),
            format_dose_stat(d["D95"], 2),
            format_dose_stat(d["D50"], 2),
            format_dose_stat(d["D5"], 2),
        ]
        for name, d in dvhs.items()
    ]
    _make_stats_table(ax_tbl, col_labels, rows)
    return fig


def _build_drvh_figure(drvhs, drvh_plot_data, uhdr_threshold=40.0, title=""):
    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.68, 0.32], hspace=0.42)
    ax_dr = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])

    for curve in drvh_plot_data:
        xs = np.asarray(curve["x_disp"])
        ys = np.asarray(curve["y"])
        color = legible_color(curve.get("color"), light_bg=True)
        name = curve["name"]
        d = drvhs.get(name, {})
        uhdr_pct = d.get("v_uhdr_pct", 0.0)
        ax_dr.plot(xs, ys, color=color, label=f"{name} (V_UHDR={uhdr_pct:.0f}%)")

    if drvh_plot_data:
        ax_dr.axvline(uhdr_threshold, color=UHDR_GREEN, linestyle="--",
                      linewidth=1.2, label=f"UHDR ({uhdr_threshold:.0f} Gy/s)")
        xlim = ax_dr.get_xlim()
        if xlim[1] > uhdr_threshold:
            ax_dr.axvspan(uhdr_threshold, xlim[1], alpha=0.14, color=UHDR_GREEN)

    ax_dr.set_xlabel("Dose Rate (Gy/s)")
    ax_dr.set_ylabel("Volume (%)")
    ax_dr.set_xlim(left=0)
    ax_dr.set_ylim(0, 105)
    ax_dr.yaxis.set_major_locator(mpl.ticker.MultipleLocator(20))
    ax_dr.grid(axis="both", which="major", linestyle="--", linewidth=0.5,
               color="#d0d7e2", alpha=0.8)
    ax_dr.legend(loc="upper right", frameon=False, borderaxespad=0.3)
    hdr = f"Dose Rate — UHDR threshold {uhdr_threshold:.0f} Gy/s"
    ax_dr.set_title((f"{title} — " if title else "") + hdr, pad=6)

    col_labels = [
        "Structure", "Vol (cm³)", "MDR_mean (Gy/s)", "MDR_max (Gy/s)",
        "MDR95 (Gy/s)", "MDR50 (Gy/s)", "MDR5 (Gy/s)", "V_UHDR (%)",
    ]
    rows = [
        [
            name,
            format_volume_cc(d["volume_cc"]),
            format_dose_stat(d["mean_mdr"], 2),
            format_dose_stat(d["max_mdr"], 2),
            format_dose_stat(d["MDR95"], 2),
            format_dose_stat(d["MDR50"], 2),
            format_dose_stat(d["MDR5"], 2),
            f"{d['v_uhdr_pct']:.1f}",
        ]
        for name, d in drvhs.items()
    ]
    _make_stats_table(ax_tbl, col_labels, rows)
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
) -> None:
    """Write a publication-ready multi-page PDF of DVH and optional DRVH views."""
    if not dvhs or not plot_data:
        raise ValueError("No DVH data to export.")

    with mpl.rc_context(_PUB_RC):
        with PdfPages(path) as pdf:
            fig1 = _build_dvh_figure(
                dvhs, plot_data, title=title, xlabel=xlabel, ylabel=ylabel
            )
            pdf.savefig(fig1, bbox_inches="tight")
            plt.close(fig1)

            if drvhs and drvh_plot_data:
                fig2 = _build_drvh_figure(
                    drvhs,
                    drvh_plot_data,
                    uhdr_threshold=uhdr_threshold,
                    title=title,
                )
                pdf.savefig(fig2, bbox_inches="tight")
                plt.close(fig2)
