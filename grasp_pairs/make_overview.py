#!/usr/bin/env python
"""Montage all pair posters into one 3x3 overview grid."""
import glob
import os

from PIL import Image, ImageDraw

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
CW = 500  # cell width

posters = sorted(glob.glob(os.path.join(OUT, "*_poster.jpg")))
assert posters, "no posters found"
cells = []
for p in posters:
    im = Image.open(p)
    h = int(im.height * CW / im.width)
    cells.append((os.path.basename(p).replace("_poster.jpg", ""), im.resize((CW, h))))
ch = max(h for _, im in cells for h in [im.height])
grid = Image.new("RGB", (CW * 3 + 16, (ch + 18) * 3 + 8), "white")
dr = ImageDraw.Draw(grid)
for i, (name, im) in enumerate(cells):
    x = (i % 3) * (CW + 4)
    y = (i // 3) * (ch + 18)
    dr.text((x + 4, y + 2), name, fill=(20, 20, 20))
    grid.paste(im, (x, y + 16))
out = os.path.join(OUT, "overview_posters.jpg")
grid.save(out, quality=88)
print("saved", out, grid.size, f"({len(cells)} posters)")
