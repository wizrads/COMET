"""COMET wordmark: the isodose comet emblem (icon.png) next to the name.

Run from the repo root:
    python docs/branding/make_wordmark.py            # writes the final logos
    python docs/branding/make_wordmark.py --fonts    # typeface comparison sheet
Outputs go to docs/branding/. Fonts are macOS system fonts; the text is
rasterized into the PNGs, so the fonts themselves are not redistributed.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
NAME = "COMET"

INK_LIGHT = (30, 41, 59, 255)       # slate text for light backgrounds
INK_DARK = (241, 245, 249, 255)     # near-white text for dark backgrounds

SYS = "/System/Library/Fonts"
FONTS = {
    "Futura Medium": (f"{SYS}/Supplemental/Futura.ttc", 0),
    "Avenir Next Demi Bold": (f"{SYS}/Avenir Next.ttc", 2),
    "Avenir Next Medium": (f"{SYS}/Avenir Next.ttc", 5),
    "Gill Sans Light": (f"{SYS}/Supplemental/GillSans.ttc", 7),
    "Optima Regular": (f"{SYS}/Supplemental/Optima.ttc", 0),
}
FINAL_FONT = "Avenir Next Medium"


def emblem() -> Image.Image:
    """icon.png cropped tightly to its visible pixels."""
    im = Image.open(ROOT / "icon.png").convert("RGBA")
    a = np.array(im)[:, :, 3]
    ys, xs = np.where(a > 4)
    return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def text_image(text, font_key, cap_height, ink, tracking=0.18):
    """Render text with letter spacing (tracking as a fraction of cap height),
    cropped to the glyph ink, so layout can align on true cap height."""
    path, idx = FONTS[font_key]
    probe = ImageFont.truetype(path, 400, index=idx)
    l, t, r, b = probe.getbbox("H")
    size = round(400 * cap_height / (b - t))
    font = ImageFont.truetype(path, size, index=idx)
    gap = tracking * cap_height
    widths = [font.getlength(ch) for ch in text]
    W = int(sum(widths) + gap * (len(text) - 1) + size)
    H = int(size * 2)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    x = size * 0.1
    for ch, w in zip(text, widths):
        d.text((x, size * 0.3), ch, font=font, fill=ink)
        x += w + gap
    return canvas.crop(canvas.getbbox())


def lockup(font_key, ink, layout="horizontal", height=600, pad=0.10):
    """Emblem + name. Horizontal: name to the right, centred on the emblem.
    Stacked: name centred under the emblem."""
    em = emblem()
    if layout == "horizontal":
        em = em.resize((round(em.width * height / em.height), height), Image.LANCZOS)
        txt = text_image(NAME, font_key, cap_height=0.42 * height, ink=ink)
        gap = round(0.16 * height)
        W, H = em.width + gap + txt.width, height
        out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        out.alpha_composite(em, (0, 0))
        out.alpha_composite(txt, (em.width + gap, (H - txt.height) // 2))
    else:
        ew = round(height * 1.6)
        em = em.resize((ew, round(em.height * ew / em.width)), Image.LANCZOS)
        txt = text_image(NAME, font_key, cap_height=0.24 * height, ink=ink, tracking=0.30)
        gap = round(0.12 * height)
        W = max(em.width, txt.width)
        H = em.height + gap + txt.height
        out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        out.alpha_composite(em, ((W - em.width) // 2, 0))
        out.alpha_composite(txt, ((W - txt.width) // 2, em.height + gap))
    p = round(pad * out.height)
    framed = Image.new("RGBA", (out.width + 2 * p, out.height + 2 * p), (0, 0, 0, 0))
    framed.alpha_composite(out, (p, p))
    return framed


def on(bg, im):
    base = Image.new("RGBA", im.size, bg)
    base.alpha_composite(im)
    return base


def font_sheet():
    rows = []
    for key in FONTS:
        light = on((255, 255, 255, 255), lockup(key, INK_LIGHT, height=220))
        dark = on((24, 24, 28, 255), lockup(key, INK_DARK, height=220))
        row = Image.new("RGBA", (light.width + dark.width + 40, light.height + 50), (255, 255, 255, 255))
        ImageDraw.Draw(row).text((10, 8), key, fill=(90, 90, 90, 255),
                                 font=ImageFont.truetype(f"{SYS}/Avenir Next.ttc", 26, index=5))
        row.alpha_composite(light, (0, 50))
        row.alpha_composite(dark, (light.width + 40, 50))
        rows.append(row)
    W = max(r.width for r in rows)
    sheet = Image.new("RGBA", (W, sum(r.height for r in rows)), (255, 255, 255, 255))
    y = 0
    for r in rows:
        sheet.alpha_composite(r, (0, y))
        y += r.height
    sheet.save(OUT_DIR / "wordmark_fonts.png")


def finals(font_key=FINAL_FONT):
    for layout in ("horizontal", "stacked"):
        lockup(font_key, INK_LIGHT, layout).save(OUT_DIR / f"comet_logo_{layout}.png")
        lockup(font_key, INK_DARK, layout).save(OUT_DIR / f"comet_logo_{layout}_dark.png")


if __name__ == "__main__":
    if "--fonts" in sys.argv:
        font_sheet()
    else:
        finals(sys.argv[1] if len(sys.argv) > 1 else FINAL_FONT)
