"""Writes figures/social-preview.jpg, the 1280 x 640 card that GitHub shows where the repository is
linked (Settings, Social preview), laid out as the cards of the other repositories of the author.

    pixi exec --spec pillow --spec numpy --spec pypdfium2 python scripts/social_preview.py

The band at the bottom is a slice of figures/fig_map_real.png as wide as the region of the real
instance, with the warehouses in the accent of the card, the sellers in a light tone of it and the
lines in ink. The card takes Montserrat from the TeX installation and draws the white logo of
figures/utdt_logo_white.pdf in ink.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
INK, INK2, ACCENT = "#2b2b2d", "#5e5e63", "#820a32"
# Colors of fig_map_real.png (tab:red for the sellers and tab:blue for the warehouses, both drawn over
# white) and the colors that replace them.
SELLER, WAREHOUSE = (214, 39, 40), (31, 119, 180)
NEW_SELLER, NEW_WAREHOUSE, NEW_LINE = (196, 128, 151), (130, 10, 50), (43, 43, 45)


def pdf_page(path: Path, width: int, fill=(255, 255, 255, 255)) -> Image.Image:
    import pypdfium2 as pdfium
    page = pdfium.PdfDocument(str(path))[0]
    return page.render(scale=width / page.get_size()[0], fill_color=fill).to_pil()


def font_dir() -> Path:
    """Folder of the Montserrat fonts of the TeX installation, where kpsewhich finds them or in
    the TinyTeX tree of the home directory."""
    tool = shutil.which("kpsewhich")
    if tool:
        found = subprocess.run([tool, "Montserrat-Regular.otf"], capture_output=True, text=True).stdout.strip()
        if found:
            return Path(found).parent
    for tree in (Path.home() / ".local" / "share" / "TinyTeX", Path.home() / ".TinyTeX"):
        folder = tree / "texmf-dist" / "fonts" / "opentype" / "public" / "montserrat"
        if any(folder.glob("Montserrat-*.otf")):
            return folder
    raise SystemExit("Montserrat was not found (tlmgr install montserrat)")


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_dir() / f"Montserrat-{weight}.otf"), size)


def recolor(rgb: np.ndarray) -> np.ndarray:
    """The map with new colors. Each pixel is read as white covered by a warehouse, a seller or a
    gray line with some opacity, which the new color keeps."""
    p = rgb.astype(float)
    chroma = p.max(axis=2) - p.min(axis=2)
    warehouse = (chroma >= 6) & (p[..., 2] > p[..., 0])
    seller = (chroma >= 6) & ~warehouse
    line = ~(warehouse | seller)
    opacity = np.where(warehouse, (255 - p[..., 0]) / (255 - WAREHOUSE[0]),
                       np.where(seller, (255 - p[..., 1]) / (255 - SELLER[1]), (255 - p.mean(axis=2)) / 255))
    opacity = np.clip(opacity, 0, 1)[..., None]
    color = (warehouse[..., None] * np.array(NEW_WAREHOUSE) + seller[..., None] * np.array(NEW_SELLER)
             + line[..., None] * np.array(NEW_LINE))
    return np.round(255 - opacity * (255 - color)).astype(np.uint8)


def band(width: int, height: int, fade: int) -> Image.Image:
    """A slice of the map around the median row of its points, as wide as the points it holds and
    scaled to width x height, with the top and bottom edges fading into white."""
    rgb = np.asarray(Image.open(FIGURES / "fig_map_real.png").convert("RGB"))
    chroma = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2)
    ys, xs = np.nonzero(chroma >= 30)
    middle, x0, x1 = int(np.median(ys)), xs.min(), xs.max()
    for _ in range(4):
        rows = round((x1 - x0) * height / width)
        top = middle - rows // 2
        inside = (ys >= top) & (ys < top + rows)
        x0, x1 = xs[inside].min() - 8, xs[inside].max() + 8
    rows = round((x1 - x0) * height / width)
    top = middle - rows // 2
    im = Image.fromarray(recolor(rgb[top:top + rows, x0:x1])).resize((width, height), Image.LANCZOS)
    ramp = np.ones(height)
    ramp[:fade], ramp[-fade:] = np.linspace(0, 1, fade), np.linspace(1, 0, fade)
    mask = Image.fromarray(np.round(np.tile(ramp[:, None], (1, width)) * 255).astype(np.uint8))
    out = Image.new("RGB", (width, height), "white")
    out.paste(im, mask=mask)
    return out


def card() -> Image.Image:
    """The social card, with the title and the author over the band of the map."""
    canvas = Image.new("RGB", (1280, 640), "white")
    draw = ImageDraw.Draw(canvas)
    left, right = 46, 1234
    draw.text((left, 70), "Generalized assignment", font=font("Bold", 58), fill=INK)
    draw.text((left, 134), "for first-mile logistics", font=font("Bold", 58), fill=ACCENT)
    draw.rectangle((left, 214, left + 236, 218), fill=ACCENT)
    for k, line in enumerate(("Heuristics, lower bounds and exact methods for assigning sellers to warehouses",
                              "of limited capacity, with an extension to single-source facility location")):
        draw.text((left, 234 + 22 * k), line, font=font("Regular", 16), fill=INK2)
    logo = pdf_page(FIGURES / "utdt_logo_white.pdf", 304, (0, 0, 0, 0)).getchannel("A")
    canvas.paste(INK, (right - logo.width, 92, right, 92 + logo.height), logo)
    for k, line in enumerate(("Algorithm Design and", "Computational Applications in Business")):
        draw.text((right, 150 + 22 * k), line, font=font("Regular", 16), fill=INK2, anchor="ra")
    draw.text((right, 206), "Lucas Allara", font=font("SemiBold", 22), fill=ACCENT, anchor="ra")
    draw.text((right, 236), "December 2026", font=font("Regular", 16), fill=INK2, anchor="ra")
    draw.text((640, 306), "Real instance, 1100 sellers and 310 warehouses", font=font("SemiBold", 16),
              fill=INK, anchor="ma")
    strip = band(right - left, 270, 36)
    canvas.paste(strip, (left, 336))
    return canvas


def main():
    path = FIGURES / "social-preview.jpg"
    card().save(path, quality=90, optimize=True, progressive=True)
    print(f"{path.relative_to(ROOT)}: 1280 x 640, {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
