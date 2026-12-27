"""Build per-sample visual grids for the air-grab experiment:
rows = baseline / p1 / p2 / p3, cols = three timestamps.
"""
import cv2
import numpy as np
import os

ROOT = os.environ.get("HAND2WORLD_ROOT", "..")
SAMPLES = ["phone_use", "waffleiron_use", "espressomachine_grab", "microwave_grab", "mixer_use"]


def grid_for(sample):
    nf = 161 if sample in ("phone_use", "waffleiron_use") else 81
    ts = [int(nf * 0.35), int(nf * 0.65), nf - 3]
    base_name = (f"{sample}_ar.mp4" if nf == 161
                 else "espressomachine_grab_bidir_ourtest.mp4" if sample == "espressomachine_grab"
                 else f"{sample}_bidirectional.mp4")
    vids = [("base", f"{ROOT}/outputs_our_run/{base_name}")]
    vids += [(k, f"{ROOT}/outputs_perturb/{sample}_airgrab_{k}.mp4") for k in ("p1", "p2", "p3", "p4", "p5")]
    cells = []
    for tag, path in vids:
        if not os.path.exists(path):
            cells.append(np.zeros((240, 336, 3), np.uint8))
            continue
        cap = cv2.VideoCapture(path)
        row = []
        for t in ts:
            cap.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok, fr = cap.read()
            if not ok:
                fr = np.zeros((480, 672, 3), np.uint8)
            row.append(fr)
        cap.release()
        cells.append(np.concatenate(row, axis=1))
    grid = np.concatenate(cells, axis=0)
    out = f"{ROOT}/outputs_perturb/{sample}_airgrab_grid.png"
    cv2.imwrite(out, cv2.resize(grid, (grid.shape[1] // 2, int(grid.shape[0] // 2.5))))
    print("grid:", out, f"(rows=base,p1..p5  cols=t={ts})")


if __name__ == "__main__":
    for s in SAMPLES:
        grid_for(s)
