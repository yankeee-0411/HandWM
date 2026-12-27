"""DexYCB 全量 8000 视频去模糊（分片并行，输出与源同构的 H264 mp4）。

data/dexycb_videos/<subject>/<session>/<cam>/video.mp4
  -> data/dexycb_videos_deblur/<subject>/<session>/<cam>/video.mp4 (libx264 CRF18 15fps)

断点续跑：目标 mp4 存在且帧数与源一致（ffprobe）则跳过。
单视频失败写 logs/deblur_all_shard<i>.err 并继续。
"""
import argparse
import subprocess
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

from model.src.realvdeblur_pipeline import RealVDeblurPipeline
from utils.data_load import load_media_list

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "data" / "dexycb_videos"
DST_ROOT = PROJECT_ROOT / "data" / "dexycb_videos_deblur"
LOG_DIR = PROJECT_ROOT / "logs"


def probe_frames(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-count_frames", "-show_entries", "stream=nb_read_frames",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    try:
        return int(out.stdout.strip())
    except ValueError:
        return -1


def src_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def write_video_ffmpeg(path, frames_iter, fps=15):
    """逐帧流式写 H264；frames_iter 产出 (H,W,3) BGR uint8。返回写入帧数。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x480", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    for frame in frames_iter:
        proc.stdin.write(frame.tobytes())
        n += 1
    proc.stdin.close()
    if proc.wait() != 0 or n == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg 编码失败: {path}")
    tmp.replace(path)
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")  # 配合 CUDA_VISIBLE_DEVICES
    args = parser.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    err_path = LOG_DIR / f"deblur_all_shard{args.shard_idx}.err"

    videos = sorted(SRC_ROOT.glob("*/*/*/video.mp4"))
    mine = videos[args.shard_idx:: args.num_shards]
    print(f"shard {args.shard_idx}/{args.num_shards}: {len(mine)} videos", flush=True)

    pipeline = RealVDeblurPipeline(
        wan_model_dir=PROJECT_ROOT / "checkpoints" / "Wan2.1-T2V-1.3B",
        torch_dtype=torch.bfloat16,
        device=args.device,
    ).eval()
    loaded = pipeline.load_checkpoint(PROJECT_ROOT / "checkpoints" / "realvdeblur_dmd.safetensors")
    if not all(loaded.values()):
        raise RuntimeError(f"Incomplete checkpoint: {loaded}")

    done = 0
    for i, src in enumerate(mine):
        dst = DST_ROOT / src.relative_to(SRC_ROOT)
        try:
            if dst.exists() and probe_frames(dst) == src_frames(src) > 0:
                continue
            blur_video, frame_names, height, width = load_media_list(src, stride=1)

            def gen():
                for frame in restored:  # noqa: F821 restored 生成后闭包引用
                    yield cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)

            restored = pipeline(
                blur_video=blur_video, seed=0, height=height, width=width,
                num_frames=len(blur_video), num_inference_steps=1,
            )
            n = write_video_ffmpeg(dst, gen())
            done += 1
            if done % 10 == 0 or i >= len(mine) - 1:
                print(f"[{i+1}/{len(mine)}] {src.relative_to(SRC_ROOT)} -> {n} frames",
                      flush=True)
        except Exception:
            with open(err_path, "a") as f:
                f.write(f"{src}\n{traceback.format_exc()}\n")
    print(f"shard {args.shard_idx} finished: {done} processed", flush=True)


if __name__ == "__main__":
    main()
