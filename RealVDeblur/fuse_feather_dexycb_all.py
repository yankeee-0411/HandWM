"""DexYCB 全量手部 feather 合成：原视频 + 仅手部 200x200 窗口替换为去模糊结果（20px 高斯羽化）。

输入：data/dexycb_videos/<...>/video.mp4（原） + data/dexycb_videos_deblur/<...>/video.mp4（去模糊）
     + data/dexycb/<...>/labels_XXXXXX.npz（joint_2d，帧号与视频帧逐帧对应）
输出：data/dexycb_videos_deblur_feather/<...>/video.mp4（libx264 CRF18 15fps）

手出视野帧（joint_2d 全 -1）输出原帧。断点续跑：目标存在且帧数=原视频则跳过。
CPU 多进程（ffmpeg 编码为主要开销）。
"""
import argparse
import subprocess
import traceback
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "data" / "dexycb_videos"
DEBLUR_ROOT = PROJECT_ROOT / "data" / "dexycb_videos_deblur"
LABELS_ROOT = PROJECT_ROOT / "data" / "dexycb"
DST_ROOT = PROJECT_ROOT / "data" / "dexycb_videos_deblur_feather"

CROP_SIZE = 200
FEATHER_KSIZE = 41  # 边缘约 20px 渐变
IMG_H, IMG_W = 480, 640


def build_feather_mask():
    """内部 1、边缘 0 的画布经高斯模糊得羽化 mask（直接模糊全 1 图会退化为全 1）。"""
    mask = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    mask[20:CROP_SIZE - 20, 20:CROP_SIZE - 20] = 1.0
    return cv2.GaussianBlur(mask, (FEATHER_KSIZE, FEATHER_KSIZE), 0)


FEATHER_MASK = build_feather_mask()[:, :, None]  # (H,W,1)


def hand_window(j2d):
    valid = j2d[j2d[:, 0] >= 0]
    if len(valid) == 0:
        return None
    cx, cy = valid[:, 0].mean(), valid[:, 1].mean()
    x0 = int(np.clip(round(cx - CROP_SIZE / 2), 0, IMG_W - CROP_SIZE))
    y0 = int(np.clip(round(cy - CROP_SIZE / 2), 0, IMG_H - CROP_SIZE))
    return x0, y0


def read_video_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def video_frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def process_video(src):
    """单视频：读两路帧 -> 逐帧手部羽化替换 -> ffmpeg 写 H264。返回 (src, n) 或抛异常。"""
    src = Path(src)
    rel = src.relative_to(SRC_ROOT)          # <subject>/<session>/<cam>/video.mp4
    dst = DST_ROOT / rel
    deblur = DEBLUR_ROOT / rel
    labels_dir = LABELS_ROOT / rel.parent    # data/dexycb/<subject>/<session>/<cam>/
    if dst.exists() and video_frame_count(dst) == video_frame_count(src) > 0:
        return str(src), -1  # 已完成，跳过
    orig = read_video_frames(src)
    deblur_frames = read_video_frames(deblur)
    if len(orig) != len(deblur_frames):
        raise RuntimeError(f"{rel}: 帧数不一致 orig={len(orig)} deblur={len(deblur_frames)}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{IMG_W}x{IMG_H}", "-r", "15",
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t, frame in enumerate(orig):
        lf = labels_dir / f"labels_{t:06d}.npz"
        win = hand_window(np.load(lf)["joint_2d"][0]) if lf.exists() else None
        if win is None:
            out = frame
        else:
            x0, y0 = win
            patch = deblur_frames[t][y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE]
            m = FEATHER_MASK
            blended = frame[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE].astype(np.float32) * (1 - m) \
                + patch.astype(np.float32) * m
            out = frame.copy()
            out[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE] = blended.round().astype(np.uint8)
        proc.stdin.write(out.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg 编码失败: {rel}")
    tmp.replace(dst)
    return str(src), len(orig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    args = parser.parse_args()

    videos = sorted(SRC_ROOT.glob("*/*/*/video.mp4"))
    todo = []
    for v in videos:
        rel = v.relative_to(SRC_ROOT)
        if (DEBLUR_ROOT / rel).exists():  # 去模糊已就绪的才处理
            todo.append(str(v))
    mine = todo[args.shard_idx:: args.num_shards]
    print(f"{len(todo)}/{len(videos)} 个去模糊就绪，本分片 {len(mine)}", flush=True)

    err_path = PROJECT_ROOT / "logs" / f"fuse_feather_shard{args.shard_idx}.err"
    done = 0
    with Pool(args.workers) as pool:
        for src, n in pool.imap_unordered(process_video, mine, chunksize=4):
            if n >= 0:
                done += 1
                if done % 50 == 0:
                    print(f"[{done}/{len(mine)}] {src}", flush=True)
    print(f"shard {args.shard_idx} finished: {done}", flush=True)


if __name__ == "__main__":
    main()
