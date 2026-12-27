#!/usr/bin/env python3
"""Quantify per-clip: (a) object-region motion in generated video,
(b) overlap between commanded hand signal and object region.

Object region proxy: GT obj_mask frames (the same conditioning window),
dilated. Motion: mean abs frame diff inside region, over frames 8..80.
Overlap: fraction of pose-signal pixels that fall inside the object mask.
"""
import os, sys, json
import cv2
import numpy as np
import imageio.v2 as imageio

SRC = os.path.join(os.environ.get("EGOHOI_ROOT", "../EgoHOI"), "examples/val")
SIZE = 480


def obj_masks(clip, n):
    d = os.path.join(SRC, "obj_mask", clip)
    fs = sorted(os.listdir(d))[:n]
    out = []
    for f in fs:
        m = cv2.imread(os.path.join(d, f), 0)
        m = cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        out.append((m > 10).astype(np.uint8))
    return out


def pose_masks(pose_dir, n):
    fs = sorted(f for f in os.listdir(pose_dir) if f.lower().endswith((".jpg", ".png")))
    out = []
    for f in fs[:n]:
        m = cv2.imread(os.path.join(pose_dir, f), 0)
        m = cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        out.append((m > 12).astype(np.uint8))
    return out


def analyze(gen_path, clip, pose_dir):
    n = 81
    om = obj_masks(clip, n)
    pm = pose_masks(pose_dir, n)
    region = [cv2.dilate(m, np.ones((9, 9), np.uint8)) for m in om]
    r = imageio.get_reader(gen_path)
    frames = [f for f in r][:n]
    r.close()
    # object-region motion: consecutive diff inside dilated object region
    diffs = []
    for i in range(8, n - 1):
        d = cv2.absdiff(frames[i], frames[i + 1]).astype(np.float32).mean(2)
        diffs.append(d[region[i] > 0].mean())
    # commanded hand-object overlap
    ov = []
    # min distance (px, 480-space) between commanded hand signal and object mask
    dists = []
    for i in range(0, n, 8):
        inter = np.logical_and(pm[i], om[i]).sum()
        ov.append(inter / max(pm[i].sum(), 1))
        dt = cv2.distanceTransform((om[i] == 0).astype(np.uint8), cv2.DIST_L2, 3)
        if pm[i].sum() > 0:
            dists.append(float(dt[pm[i] > 0].min()))
    return {
        "obj_region_motion_mean": round(float(np.mean(diffs)), 2),
        "obj_region_motion_f45plus": round(float(np.mean(diffs[37:])), 2),
        "signal_obj_overlap_frac_mean": round(float(np.mean(ov)), 4),
        "signal_obj_min_dist_px": round(float(np.mean(dists)), 1) if dists else None,
    }


def main():
    E = os.environ.get("EGOHOI_ROOT", "../EgoHOI")
    A = os.environ.get("EGOHOI_ASSETS_ROOT", "../EgoHOI_assets")
    clips = [f"clip-{c}" for c in ("001947","001981","002159","002232","002322","002362","002503","002881")]
    res = {}
    for tag, vdir, pose in [
        ("orig", f"{E}/outputs/batch/val", None),
        ("perturb1", f"{E}/outputs/perturb1/val", f"{A}/perturb_exp/perturb1"),
        ("perturb2", f"{E}/outputs/perturb2/val", f"{A}/perturb_exp/perturb2"),
        ("perturb3", f"{E}/outputs/perturb3/val", f"{A}/perturb_exp/perturb3"),
    ]:
        for c in clips:
            gp = os.path.join(vdir, f"{c}.mp4")
            pd = os.path.join(pose, c) if pose else os.path.join(SRC, "saved_pose", c)
            if not os.path.isfile(gp):
                continue
            res.setdefault(c, {})[tag] = analyze(gp, c, pd)
        print(f"{tag} done")
    with open(os.path.join(A, "perturb_exp", "quant_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    # summary
    for tag in ("orig", "perturb1", "perturb2", "perturb3"):
        rows = [res[c][tag] for c in clips if tag in res.get(c, {})]
        if not rows:
            continue
        print(tag, "motion_mean", round(np.mean([r["obj_region_motion_mean"] for r in rows]), 2),
              "motion_f45+", round(np.mean([r["obj_region_motion_f45plus"] for r in rows]), 2),
              "overlap", round(np.mean([r["signal_obj_overlap_frac_mean"] for r in rows]), 4),
              "min_dist_px", round(np.mean([r["signal_obj_min_dist_px"] for r in rows if r["signal_obj_min_dist_px"] is not None]), 1))


if __name__ == "__main__":
    main()
