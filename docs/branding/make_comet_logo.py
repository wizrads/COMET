"""COMET logo: an isodose distribution shaped like a brush stroke / comet.

A Gaussian dose spot moves along a gentle arc. Its width swells, then tapers
to a point (the brush lift). Its weight scales as 1/width, so the dose along
the stroke fades smoothly and every isodose line ends in a point.
Run from the repo root: python docs/branding/make_comet_logo.py   -> rewrites icon.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GREEN, YELLOW, RED = "#399EE9", "#48B569", "#F5C242", "#E84134"
LEVELS = [0.10, 0.30, 0.55, 0.80]          # fraction of max dose
COLORS = [BLUE, GREEN, YELLOW, RED]

x = np.linspace(-3.5, 3.5, 1400)
X, Y = np.meshgrid(x, x)


def stroke(angle=45, L=2.8, smin=0.02, smax=0.22, start=0.2, shape=0.7,
           tau=1.4, curve=0.18, steps=400):
    a = np.deg2rad(angle)
    u = X * np.cos(a) + Y * np.sin(a)
    v = -X * np.sin(a) + Y * np.cos(a)
    d = np.zeros_like(X)
    ts = np.linspace(0, L, steps)
    dt = ts[1] - ts[0]
    for t in ts:
        sg = smin + (smax - smin) * np.sin(np.pi * (start + (1 - start) * t / L)) ** shape
        w = np.exp(-t / tau) * smax / sg
        d += dt * w * np.exp(-((u + t) ** 2 + (v - curve * t**2) ** 2) / (2 * sg**2))
    return d / d.max()


def render(dose, out, style="fill", size=1024, margin=0.05):
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    s = size / 1024
    if style == "fill":
        ax.contourf(X, Y, dose, levels=LEVELS + [1.01], colors=COLORS)
        ax.contour(X, Y, dose, levels=LEVELS[1:], colors="white", linewidths=7 * s)
    else:
        ax.contour(X, Y, dose, levels=LEVELS, colors=COLORS, linewidths=14 * s)
    inside = dose >= LEVELS[0]
    xs, ys = X[inside], Y[inside]
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(np.ptp(xs), np.ptp(ys)) / 2 / (1 - 2 * margin)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    fig.savefig(out, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    from pathlib import Path
    render(stroke(), Path(__file__).resolve().parents[2] / "icon.png")
