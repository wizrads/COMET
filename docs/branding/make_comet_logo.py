"""COMET logo: an isodose distribution shaped like a brush stroke / comet.

A Gaussian dose spot moves along a gentle arc. Its width swells, then tapers
to a point (the brush lift). Its weight scales as 1/width, so the dose along
the stroke fades smoothly and every isodose line ends in a point.
Run from the repo root: python docs/branding/make_comet_logo.py
  -> rewrites icon.png (transparent emblem for the top bar and Home),
     app_icon.png (Dock / taskbar tile), and docs/branding/comet.icns + comet.ico.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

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


def app_tile(emblem_png, out_png, size=1024):
    """App icon tile: the emblem on a dark rounded square (macOS icon grid:
    824 px tile with 100 px margins on a 1024 canvas)."""
    from PIL import Image, ImageDraw

    s = size / 1024
    tile, margin, radius = round(824 * s), round(100 * s), round(185 * s)
    # Vertical gradient matching the app's dark clinical theme.
    top, bottom = np.array([36, 43, 58]), np.array([14, 17, 24])
    t = np.linspace(0, 1, tile)[:, None, None]
    grad = (top + (bottom - top) * t).repeat(tile, axis=1).astype(np.uint8)
    bg = Image.fromarray(np.dstack([grad, np.full((tile, tile, 1), 255, np.uint8)]))
    mask = Image.new("L", (tile, tile), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, tile - 1, tile - 1), radius, fill=255)
    bg.putalpha(mask)
    ImageDraw.Draw(bg).rounded_rectangle((1, 1, tile - 2, tile - 2), radius - 1,
                                         outline=(255, 255, 255, 26), width=max(1, round(3 * s)))
    em = Image.open(emblem_png).convert("RGBA")
    em = em.crop(em.getbbox())
    fit = 0.80 * tile
    k = fit / max(em.size)
    em = em.resize((round(em.width * k), round(em.height * k)), Image.LANCZOS)
    bg.alpha_composite(em, ((tile - em.width) // 2, (tile - em.height) // 2))
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.alpha_composite(bg, (margin, margin))
    canvas.save(out_png)
    return canvas, bg


def export_icns_ico(canvas, tile, out_dir):
    """comet.icns (macOS, via iconutil) and comet.ico (Windows, tile without margins)."""
    import shutil
    import subprocess
    import tempfile
    from PIL import Image

    tile.save(out_dir / "comet.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    if shutil.which("iconutil"):
        with tempfile.TemporaryDirectory() as tmp:
            iconset = Path(tmp) / "comet.iconset"
            iconset.mkdir()
            for base in (16, 32, 128, 256, 512):
                for scale in (1, 2):
                    px = base * scale
                    name = f"icon_{base}x{base}{'@2x' if scale == 2 else ''}.png"
                    canvas.resize((px, px), Image.LANCZOS).save(iconset / name)
            subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out_dir / "comet.icns")],
                           check=True)


if __name__ == "__main__":
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    render(stroke(), root / "icon.png")
    canvas, tile = app_tile(root / "icon.png", root / "app_icon.png")
    export_icns_ico(canvas, tile, Path(__file__).resolve().parent)
