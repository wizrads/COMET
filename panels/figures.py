"""Publication-quality figure export for FLASH TPS.

Provides multi-page PDF export:
  - Page 1: DVH curves + statistics table
  - Page 2 (optional): DRVH curves + dose-rate statistics table with UHDR region
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

# Shared with panels/dvh.py — UHDR (FLASH) zone marker colour.
UHDR_GREEN = "#2e8b57"

# --------------------------------------------------------------------------
# Publication rcParams — applied locally so they don't bleed into the
# interactive DVH plot that lives inside the Qt canvas.
# --------------------------------------------------------------------------
_PUB_RC = {
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,          # TrueType embedding — required for Nature PDF
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "black",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
}


def _make_stats_table(ax, col_labels, rows):
    """Render a styled table into a hidden axes."""
    ax.axis("off")
    row_colors = [
        ["#f0f0f0" if i % 2 == 0 else "white"] * len(col_labels)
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
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#e0e0e0")


def _build_dvh_figure(dvhs, plot_data, title=""):
    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.68, 0.32], hspace=0.45)
    ax_dvh = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])

    for curve in plot_data:
        xs = np.asarray(curve["x_disp"])
        ys = np.asarray(curve["y"])
        mask = xs >= 0.0
        color = tuple(curve["color"]) if curve["color"] else None
        ax_dvh.plot(xs[mask], ys[mask], color=color, label=curve["name"])

    ax_dvh.set_xlabel("Dose (Gy)")
    ax_dvh.set_ylabel("Volume (%)")
    ax_dvh.set_xlim(left=0)
    ax_dvh.set_ylim(0, 105)
    ax_dvh.yaxis.set_major_locator(mpl.ticker.MultipleLocator(20))
    ax_dvh.grid(axis="both", which="major", linestyle="--", linewidth=0.5,
                color="#cccccc", alpha=0.8)
    ax_dvh.legend(loc="upper right", frameon=False, borderaxespad=0.3)
    if title:
        ax_dvh.set_title(title, pad=6)

    col_labels = ["Structure", "Vol (cm³)", "Mean (Gy)",
                  "Max (Gy)", "D95 (Gy)", "D50 (Gy)", "D5 (Gy)"]
    rows = [
        [name, f"{d['volume_cc']:.2f}", f"{d['mean']:.2f}", f"{d['max']:.2f}",
         f"{d['D95']:.2f}", f"{d['D50']:.2f}", f"{d['D5']:.2f}"]
        for name, d in dvhs.items()
    ]
    _make_stats_table(ax_tbl, col_labels, rows)
    return fig


def _build_drvh_figure(drvhs, drvh_plot_data, uhdr_threshold=40.0, title=""):
    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.68, 0.32], hspace=0.45)
    ax_dr = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])

    for curve in drvh_plot_data:
        xs = np.asarray(curve["x_disp"])
        ys = np.asarray(curve["y"])
        color = tuple(curve["color"]) if curve["color"] else None
        name = curve["name"]
        d = drvhs.get(name, {})
        uhdr_pct = d.get("v_uhdr_pct", 0.0)
        label = f"{name} (V_UHDR={uhdr_pct:.0f}%)"
        ax_dr.plot(xs, ys, color=color, label=label)

    if drvh_plot_data:
        # Matches the interactive DRVH plot: the UHDR zone is shaded green.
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
               color="#cccccc", alpha=0.8)
    ax_dr.legend(loc="upper right", frameon=False, borderaxespad=0.3)
    hdr = f"Dose Rate — UHDR threshold {uhdr_threshold:.0f} Gy/s"
    ax_dr.set_title((f"{title} — " if title else "") + hdr, pad=6)

    col_labels = ["Structure", "Vol (cm³)", "MDR_mean (Gy/s)", "MDR_max (Gy/s)",
                  "MDR95 (Gy/s)", "MDR50 (Gy/s)", "MDR5 (Gy/s)", "V_UHDR (%)"]
    rows = [
        [name, f"{d['volume_cc']:.2f}", f"{d['mean_mdr']:.2f}", f"{d['max_mdr']:.2f}",
         f"{d['MDR95']:.2f}", f"{d['MDR50']:.2f}", f"{d['MDR5']:.2f}",
         f"{d['v_uhdr_pct']:.1f}"]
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
) -> None:
    """Write a publication-ready PDF.

    Page 1: DVH curves + statistics table.
    Page 2 (if drvhs provided): DRVH curves + dose-rate table with UHDR region.
    """
    if not dvhs or not plot_data:
        raise ValueError("No DVH data to export.")

    with mpl.rc_context(_PUB_RC):
        with PdfPages(path) as pdf:
            fig1 = _build_dvh_figure(dvhs, plot_data, title=title)
            pdf.savefig(fig1, bbox_inches="tight")
            plt.close(fig1)

            if drvhs and drvh_plot_data:
                fig2 = _build_drvh_figure(
                    drvhs, drvh_plot_data,
                    uhdr_threshold=uhdr_threshold,
                    title=title,
                )
                pdf.savefig(fig2, bbox_inches="tight")
                plt.close(fig2)
