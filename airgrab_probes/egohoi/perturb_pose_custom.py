#!/usr/bin/env python3
"""Reference-style perturbation with custom per-clip magnitudes.

Spec below defines {group_name: ({clip: mag_px_480}, target_clips)}.
For each group creates:
  perturb_exp/<group>/            perturbed pose trees
  perturb_exp/split_<group>/      split dir (videos/saved_pose/obj_mask/camera_traj1)
                                  containing ONLY the target clips
So infer.py can run just the targets with --hand_pose_root perturb_exp/<group>.
"""
import os, json, shutil
import cv2
import numpy as np

SRC = os.path.join(os.environ.get("EGOHOI_ROOT", "../EgoHOI"), "examples/val")
OUT = os.path.join(os.environ.get("EGOHOI_ASSETS_ROOT", "../EgoHOI_assets"), "perturb_exp")
RAMP = 8
SCALE = 1408.0 / 480.0
SRC_SIZE = 1408
MIN_AREA = 2000

SPEC = {
    "s07": ({"clip-001947": 35.0 * 0.7, "clip-001981": 35.0 * 0.7, "clip-002232": 35.0 * 0.7},),
    "x2":  ({"clip-002362": 35.0 * 2.0, "clip-002881": 35.0 * 2.0},),
}


def centroid(mask):
    m = cv2.moments(mask.astype(np.uint8))
    if m["m00"] < 1:
        return None
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]], dtype=np.float64)


def perturb_clip(clip, mag480, gdir):
    pose_dir = os.path.join(SRC, "saved_pose", clip)
    obj_dir = os.path.join(SRC, "obj_mask", clip)
    pose_frames = sorted(os.listdir(pose_dir))
    obj_frames = sorted(os.listdir(obj_dir))
    cs = []
    for f in obj_frames:
        m = cv2.imread(os.path.join(obj_dir, f), 0)
        c = centroid(m > 10)
        if c is not None:
            cs.append(c)
    obj_center = np.mean(np.stack(cs), axis=0)
    mag_src = mag480 * SCALE
    for i, fname in enumerate(pose_frames):
        dst = os.path.join(gdir, fname)
        if mag480 <= 0:
            shutil.copyfile(os.path.join(pose_dir, fname), dst)
            continue
        img = cv2.imread(os.path.join(pose_dir, fname))
        ramp = min(1.0, i / RAMP)
        d_mag = mag_src * ramp
        if d_mag <= 0:
            shutil.copyfile(os.path.join(pose_dir, fname), dst)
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
            if n < 1e-3:
                continue
            u = v / n
            dx, dy = float(u[0] * d_mag), float(u[1] * d_mag)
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
            shutil.copyfile(os.path.join(pose_dir, fname), dst)
            continue
        cv2.imwrite(dst, out, [cv2.IMWRITE_JPEG_QUALITY, 97])
    return len(pose_frames), obj_center


def make_split(group, clips):
    sp = os.path.join(OUT, f"split_{group}")
    if os.path.isdir(sp):
        shutil.rmtree(sp)
    for sub in ("videos", "saved_pose", "obj_mask", "camera_traj1"):
        os.makedirs(os.path.join(sp, sub))
    for clip in clips:
        shutil.copyfile(f"{SRC}/videos/{clip}.mp4", f"{sp}/videos/{clip}.mp4")
        os.symlink(f"{OUT}/{group}/{clip}", f"{sp}/saved_pose/{clip}")
        os.symlink(f"{SRC}/obj_mask/{clip}", f"{sp}/obj_mask/{clip}")
        shutil.copyfile(f"{SRC}/camera_traj1/{clip}.json", f"{sp}/camera_traj1/{clip}.json")
    return sp


def main():
    meta = {}
    for group, (spec,) in SPEC.items():
        clips = list(spec)
        for clip in clips:
            gdir = os.path.join(OUT, group, clip)
            os.makedirs(gdir, exist_ok=True)
            n, oc = perturb_clip(clip, spec[clip], gdir)
            meta.setdefault(group, {})[clip] = {
                "mag_px_480": spec[clip], "frames": n,
                "object_center_480": [round(float(oc[0]) / SCALE, 1), round(float(oc[1]) / SCALE, 1)],
            }
            print(f"{group}/{clip}: mag={spec[clip]}px, {n} frames")
        sp = make_split(group, clips)
        print(f"{group}: split -> {sp}")
    with open(os.path.join(OUT, "perturb_meta_custom.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
