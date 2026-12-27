#!/usr/bin/env python3
"""Reference-style hand control perturbation (follows Hand2World
tools/perturb_hand_control.py):

- direction per hand: (hand centroid - FIXED per-clip object center), per frame
- magnitude: constant MAG (480-space), linear ramp-in over first RAMP frames
  so frame 0 exactly matches the I2V conditioning image
- hands segmented as per-frame connected components (white render on black)

Generates perturb_exp/perturb1/ (MAG=35). Lightweight frame-boundary clamp
kept so the signal does not slide out of view.
"""
import os, json
import cv2
import numpy as np

SRC = os.path.join(os.environ.get("EGOHOI_ROOT", "../EgoHOI"), "examples/val")
OUT = os.path.join(os.environ.get("EGOHOI_ASSETS_ROOT", "../EgoHOI_assets"), "perturb_exp")
GROUPS = {"perturb1": 35.0}          # magnitude in 480-space
RAMP = 8                             # linear ramp-in over first N frames
SCALE = 1408.0 / 480.0
SRC_SIZE = 1408
MIN_AREA = 2000


def centroid(mask):
    m = cv2.moments(mask.astype(np.uint8))
    if m["m00"] < 1:
        return None
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]], dtype=np.float64)


def main():
    clips = [c[:-4] for c in sorted(os.listdir(os.path.join(SRC, "videos"))) if c.endswith(".mp4")]
    meta = {}
    for gname in GROUPS:
        os.makedirs(os.path.join(OUT, gname), exist_ok=True)

    for clip in clips:
        pose_dir = os.path.join(SRC, "saved_pose", clip)
        obj_dir = os.path.join(SRC, "obj_mask", clip)
        pose_frames = sorted(os.listdir(pose_dir))
        obj_frames = sorted(os.listdir(obj_dir))

        # FIXED per-clip object center: mean of per-frame centroids
        cs = []
        for f in obj_frames:
            m = cv2.imread(os.path.join(obj_dir, f), 0)
            c = centroid(m > 10)
            if c is not None:
                cs.append(c)
        obj_center = np.mean(np.stack(cs), axis=0)
        print(f"{clip}: fixed object center (480-space) = "
              f"[{obj_center[0]/SCALE:.1f}, {obj_center[1]/SCALE:.1f}]")

        for gname, mag480 in GROUPS.items():
            gdir = os.path.join(OUT, gname, clip)
            os.makedirs(gdir, exist_ok=True)
            mag_src = mag480 * SCALE
            for i, fname in enumerate(pose_frames):
                img = cv2.imread(os.path.join(pose_dir, fname))
                ramp = min(1.0, i / RAMP)
                d_mag = mag_src * ramp
                if d_mag <= 0:
                    # ramp not started: keep the source file byte-exact
                    import shutil
                    shutil.copyfile(os.path.join(pose_dir, fname), os.path.join(gdir, fname))
                    continue
                bin_ = (img.max(2) > 10).astype(np.uint8)
                n_lbl, labels, stats, cents = cv2.connectedComponentsWithStats(bin_, connectivity=8)
                out = img.copy()
                moved = False
                for k in range(1, n_lbl):
                    if stats[k, cv2.CC_STAT_AREA] < MIN_AREA:
                        continue
                    c = np.array(cents[k], dtype=np.float64)
                    v = c - obj_center
                    n = np.linalg.norm(v)
                    if n < 1e-3 or d_mag <= 0:
                        continue
                    u = v / n
                    dx, dy = float(u[0] * d_mag), float(u[1] * d_mag)
                    # light clamp: keep component bbox inside the frame
                    x, y, w, h = stats[k, :4].astype(np.float64)
                    eps = 1e-6
                    t_max = np.inf
                    if dx > eps:
                        t_max = min(t_max, (SRC_SIZE - x - w) / dx)
                    elif dx < -eps:
                        t_max = min(t_max, -x / dx)
                    if dy > eps:
                        t_max = min(t_max, (SRC_SIZE - y - h) / dy)
                    elif dy < -eps:
                        t_max = min(t_max, -y / dy)
                    s = min(1.0, max(t_max, 0.0))
                    dx, dy = dx * s, dy * s
                    comp = (labels == k)
                    out[comp] = 0
                    comp_img = img * comp[:, :, None]
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    warped = cv2.warpAffine(comp_img, M, (img.shape[1], img.shape[0]),
                                            flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                    out = np.maximum(out, warped)
                    moved = True
                if not moved:
                    out = img  # no hands detected -> keep frame (reference behavior)
                cv2.imwrite(os.path.join(gdir, fname), out, [cv2.IMWRITE_JPEG_QUALITY, 97])
            meta.setdefault(clip, {})[gname] = {
                "magnitude_px_480": mag480, "ramp_frames": RAMP,
                "object_center_480": [round(float(obj_center[0]) / SCALE, 1),
                                      round(float(obj_center[1]) / SCALE, 1)],
            }
            print(f"{clip}/{gname}: {len(pose_frames)} frames, mag={mag480}px, ramp={RAMP}")

    with open(os.path.join(OUT, "perturb_meta_ref.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
