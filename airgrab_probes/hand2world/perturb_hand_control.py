"""Perturb hand control videos: push each hand radially away from the object
center so the model receives an 'air-grab' control (hand never reaches the
object). Hands are segmented by the xray render's red/blue coloring and
shifted independently; a linear ramp-in over the first RAMP frames avoids a
discontinuity against the scene image at frame 0.

Usage:
    python tools/perturb_hand_control.py            # all samples, all MAGS
    # then feed perturbed_controls/<sample>_<tag>.mp4 as `hand_video` in the
    # predict.py item JSON (everything else unchanged).

Outputs: perturbed_controls/<sample>_<tag>.mp4
Previews: perturbed_controls/preview/*.png (override dir with AIRGRAB_PREVIEW_DIR)
"""
import cv2
import numpy as np
import os

ROOT = os.environ.get("HAND2WORLD_ROOT", "..")
OUT = os.path.join(ROOT, "perturbed_controls")
PREVIEW_DIR = os.environ.get("AIRGRAB_PREVIEW_DIR", os.path.join(OUT, "preview"))
os.makedirs(OUT, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

# object center (full-res 672x480) estimated from each scene_image
OBJ_CENTER = {
    "phone_use": (330, 350),
    "waffleiron_use": (340, 320),
    "espressomachine_grab": (350, 220),
    "microwave_grab": (300, 240),
    "mixer_use": (350, 290),
}
MAGS = {"p1": 30, "p2": 60, "p3": 90, "p4": 120, "p5": 150}
RAMP = 8  # linear ramp-in over first N frames


def hand_masks(fr):
    r, g, b = fr[:, :, 2].astype(int), fr[:, :, 1].astype(int), fr[:, :, 0].astype(int)
    red = (r > 90) & (r > b + 30) & (r > g + 30)
    blue = (b > 90) & (b > r + 30) & (b > g + 30)
    return red, blue


def shift_masked(fr, mask, dx, dy):
    if mask.sum() == 0 or (dx == 0 and dy == 0):
        return np.zeros_like(fr)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    m3 = np.repeat(mask[:, :, None], 3, axis=2)
    shifted = cv2.warpAffine(fr * m3.astype(np.uint8), M, (fr.shape[1], fr.shape[0]),
                             flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return shifted


def centroid(mask):
    m = cv2.moments(mask.astype(np.uint8))
    if m["m00"] < 1:
        return None
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def perturb(sample, tag, mag):
    src = f"{ROOT}/examples/{sample}/hand_video.mp4"
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    obj = np.array(OBJ_CENTER[sample], dtype=np.float64)
    frames_out = []
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        ramp = min(1.0, i / RAMP)
        out = np.zeros_like(fr)
        for mask in hand_masks(fr):
            c = centroid(mask)
            if c is None:
                continue
            v = c - obj
            n = np.linalg.norm(v)
            if n < 1e-3:
                continue
            d = mag * ramp  # constant shift direction per hand, magnitude ramped
            dx, dy = (v / n) * d
            out |= shift_masked(fr, mask, dx, dy)
        if out.sum() == 0:  # no hands detected (e.g. ambiguous colors) -> keep frame
            out = fr
        frames_out.append(out)
        i += 1
    cap.release()

    dst = os.path.join(OUT, f"{sample}_{tag}.mp4")
    wtr = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames_out:
        wtr.write(f)
    wtr.release()
    print(f"{dst}  ({len(frames_out)} frames, mag={mag}px)")
    return frames_out


def preview(sample, per_tag, path_out):
    caps = [cv2.VideoCapture(f"{OUT}/{sample}_{t}.mp4") for t in MAGS]
    cells = []
    for t in [1, 30, 80]:
        row = []
        for c in caps:
            c.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok, fr = c.read()
            row.append(fr)
        cells.append(np.concatenate(row, axis=1))
    grid = np.concatenate(cells, axis=0)
    cv2.imwrite(path_out, cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2)))
    print("preview:", path_out)


if __name__ == "__main__":
    for sample in OBJ_CENTER:
        frames = {t: perturb(sample, t, m) for t, m in MAGS.items()}
    preview("espressomachine_grab", MAGS, os.path.join(PREVIEW_DIR, "perturb_espresso.png"))
    preview("phone_use", MAGS, os.path.join(PREVIEW_DIR, "perturb_phone.png"))
