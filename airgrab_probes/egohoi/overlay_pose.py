#!/usr/bin/env python3
"""Overlay the hand control signal (pose frames used as conditioning)
onto the generated videos, in green.

Usage:
  overlay_pose.py <gen_mp4> <pose_dir> <out_mp4>
Frame i of the video is overlaid with pose frame i (sorted order).
"""
import os, sys
import cv2
import numpy as np
import imageio.v2 as imageio


def main(gen_path, pose_dir, out_path):
    reader = imageio.get_reader(gen_path)
    fps = reader.get_meta_data().get("fps", 24)
    frames = [f for f in reader]
    reader.close()
    n = len(frames)
    pose_files = sorted(f for f in os.listdir(pose_dir)
                        if f.lower().endswith((".jpg", ".jpeg", ".png")))
    h, w = frames[0].shape[:2]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    writer = imageio.get_writer(out_path, fps=fps, codec="libx264",
                                ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "18"])
    for i, frame in enumerate(frames):
        pf = pose_files[min(i, len(pose_files) - 1)]
        pose = cv2.imread(os.path.join(pose_dir, pf), 0)
        pose = cv2.resize(pose, (w, h), interpolation=cv2.INTER_AREA)
        mask = pose > 12
        out = frame.astype(np.float32)
        tint = np.zeros_like(out)
        tint[..., 1] = pose * 1.2  # green channel scaled by signal intensity
        out[mask] = 0.40 * out[mask] + 0.60 * tint[mask]
        writer.append_data(np.clip(out, 0, 255).astype(np.uint8))
    writer.close()
    print(f"overlay -> {out_path} ({n} frames)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
