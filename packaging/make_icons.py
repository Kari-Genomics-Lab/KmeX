"""Generate platform icon files (.ico for Windows, .icns for macOS, square .png
for Linux / runtime window icon) from assets/kmex_logo.png.

Run from the project root:  python packaging/make_icons.py
"""
import os
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "assets", "kmex_logo.png")
OUT = os.path.join(ROOT, "assets", "icons")


def square(img, size=1024):
    """Pad the (non-square) logo onto a transparent square canvas and resize."""
    side = max(img.size)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def main():
    os.makedirs(OUT, exist_ok=True)
    img = square(Image.open(SRC).convert("RGBA"))
    img.save(os.path.join(OUT, "kmex.png"))
    img.resize((256, 256), Image.Resampling.LANCZOS).save(os.path.join(OUT, "kmex_256.png"))
    img.save(os.path.join(OUT, "kmex.ico"),
             sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    img.save(os.path.join(OUT, "kmex.icns"))
    print("Icons written to", OUT)


if __name__ == "__main__":
    main()
