"""Convert DexYCB `color_*.jpg` sequences into `video.mp4` clips.

Writes `{output_root}/{subject}/{session}/{camera}/video.mp4` for every camera
sequence of the selected split. Existing videos are skipped, so the script can
be re-run after an interruption.

    python appearance_gen/utils/dexycb_to_videos.py --split all --num_workers 16
    python appearance_gen/utils/dexycb_to_videos.py --split val --limit 4      # quick check
"""
import argparse
import json
import os
import sys
from functools import partial
from multiprocessing import Pool

import cv2
from tqdm import tqdm


def list_keys(raw_root):
    """All `{subject}/{session}/{camera}` keys that contain colour frames, sorted."""
    keys = []
    for subject in sorted(d for d in os.listdir(raw_root) if "subject" in d):
        for session in sorted(os.listdir(os.path.join(raw_root, subject))):
            session_dir = os.path.join(raw_root, subject, session)
            if not os.path.isdir(session_dir):
                continue
            for cam in sorted(os.listdir(session_dir)):
                if os.path.exists(os.path.join(session_dir, cam, "color_000000.jpg")):
                    keys.append(f"{subject}/{session}/{cam}")
    return keys


def split_keys(raw_root, keys_json, split):
    """Keys of the DexYCB s0 `train` / `val` split, or `all`."""
    with open(keys_json) as f:
        val_keys = json.load(f)
    if split == "val":
        return val_keys
    keys = list_keys(raw_root)
    if split == "train":
        val_set = set(val_keys)
        keys = [k for k in keys if k not in val_set]
    return keys


def images_to_video(image_folder, output_video_path, fps=30):
    """Encode the sorted `color_*.jpg` frames of one folder. Returns True on success."""
    if not os.path.isdir(image_folder):
        print(f"[error] missing directory: {image_folder}")
        return False
    images = sorted(f for f in os.listdir(image_folder)
                    if f.startswith("color_") and f.endswith(".jpg"))
    first = cv2.imread(os.path.join(image_folder, images[0])) if images else None
    if first is None:
        print(f"[error] no readable color_*.jpg in {image_folder}")
        return False

    height, width = first.shape[:2]
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
    # Write to a temporary name so that an interrupted run never leaves a truncated video.mp4
    tmp_path = output_video_path[:-len(".mp4")] + ".tmp.mp4"
    writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    ok = writer.isOpened()
    for name in images:
        frame = cv2.imread(os.path.join(image_folder, name))
        if frame is None:  # dropping a frame would misalign the video with its labels
            print(f"[error] unreadable frame: {os.path.join(image_folder, name)}")
            ok = False
            break
        writer.write(frame)
    writer.release()
    if not ok:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return False
    os.replace(tmp_path, output_video_path)
    return True


def convert_key(key, input_root, output_root, fps):
    return images_to_video(os.path.join(input_root, key),
                           os.path.join(output_root, key, "video.mp4"), fps)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input_root", default="data/dexycb", help="raw DexYCB root")
    p.add_argument("--output_root", default="data/dexycb_videos")
    p.add_argument("--keys_json", default="splits/dexycb_s0_val_keys.json", help="s0 validation keys")
    p.add_argument("--split", choices=["all", "train", "val"], default="all")
    p.add_argument("--limit", type=int, default=0, help="only the first N clips of the split (0 = all)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--num_workers", type=int, default=16)
    args = p.parse_args()

    if not os.path.isdir(args.input_root):
        sys.exit(f"[error] DexYCB root not found: {args.input_root}")

    keys = split_keys(args.input_root, args.keys_json, args.split)
    if args.limit > 0:
        keys = keys[:args.limit]
    todo = [k for k in keys
            if not os.path.exists(os.path.join(args.output_root, k, "video.mp4"))]
    print(f"[{args.split}] {len(keys)} clips, {len(keys) - len(todo)} already converted, {len(todo)} to do")
    if not todo:
        return

    fn = partial(convert_key, input_root=args.input_root, output_root=args.output_root, fps=args.fps)
    with Pool(max(1, min(args.num_workers, len(todo)))) as pool:
        n_ok = sum(tqdm(pool.imap_unordered(fn, todo), total=len(todo), desc="videos"))
    print(f"[{args.split}] converted {n_ok}/{len(todo)}")
    if n_ok != len(todo):
        sys.exit(1)


if __name__ == "__main__":
    main()
