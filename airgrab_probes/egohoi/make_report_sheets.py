#!/usr/bin/env python3
"""Build per-clip comparison sheets: rows = orig/perturb1/2/3 (with overlay),
cols = frames [0, 20, 45, 75]. Save to outputs/report_sheets/."""
import os
import cv2
import numpy as np
import imageio.v2 as imageio

E = os.environ.get("EGOHOI_ROOT", "../EgoHOI")
FRAMES = [0, 20, 45, 75]
ROWS = [("orig", "original"), ("perturb1", "shift35"), ("perturb2", "shift70"), ("perturb3", "shift105")]
clips = [f"clip-{c}" for c in ("001947","001981","002159","002232","002322","002362","002503","002881")]

outdir = os.path.join(E, "outputs", "report_sheets")
os.makedirs(outdir, exist_ok=True)

for clip in clips:
    rows = []
    for tag, _ in ROWS:
        p = os.path.join(E, "outputs", "overlay", tag, f"{clip}.mp4")
        if not os.path.isfile(p):
            continue
        r = imageio.get_reader(p)
        cells = []
        for fidx in FRAMES:
            fr = r.get_data(min(fidx, r.count_frames() - 1)).copy()
            cv2.putText(fr, f"{tag} f{fidx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(fr, f"{tag} f{fidx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            cells.append(fr)
        r.close()
        rows.append(np.concatenate(cells, axis=1))
    sheet = np.concatenate(rows, axis=0)
    out = os.path.join(outdir, f"{clip}_compare.jpg")
    cv2.imwrite(out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("sheet ->", out)
