"""为 deblur-GT 参照评测生成 gt/ 目录（DexYCB s0 val 1600 个）。

背景：edge_feather 模型训练 GT 为 deblur 后视频（data/dexycb_videos_deblur_feather/），
而推理脚本 run_infer_dexycb_val_edge.sh 的 --video_column 指向未 deblur 原始视频，
故现存 eval_dir/gt/ 是原始 GT。本脚本从 deblur_feather 视频复刻同一预处理链路，
产出同规格 gt_XXXX.mp4 供换 GT 口径评测（generated/ 复用，无需重推理）。

预处理口径（复刻 training/dataset.py:_preprocess_video 推理实例化参数
frame_buckets=[49], height_buckets=[480], width_buckets=[720]）：
  1. decord 读全视频，frame_indices = list(range(0, N, N // 49))[:49]
  2. permute(0,3,1,2) 成 (C,H,W) 后逐帧 resize 到 [480, 720]（640->720 拉宽）
  3. imageio 写 mp4，fps=15（与 demo_run_dexycb.py 一致）

用法:
  python scripts/dexycb/prepare_eval_gt_deblur.py \
      --eval_dir eval_res/20260828_154702_dexycb_edge_feather/checkpoint-8000_deblur_gt
幂等：已存在的 gt_XXXX.mp4 跳过。
"""
import argparse
import os
import sys
from multiprocessing import Pool

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..', '..'))

ORIG_PREFIX = "data/dexycb_videos/"
DEBLUR_ROOT = "data/dexycb_videos_deblur_feather/"


def process_one(task):
    idx, deblur_path, out_path = task
    if os.path.exists(out_path):
        return idx, "skip"
    import decord
    import imageio
    import numpy as np
    import torch
    from torchvision.transforms.functional import resize

    vr = decord.VideoReader(deblur_path)
    n = len(vr)
    frame_indices = list(range(0, n, n // 49))[:49]
    frames = vr.get_batch(frame_indices).asnumpy()  # (T,H,W,C) uint8
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float()  # (T,C,H,W)，同 dataset.py
    out = torch.stack([resize(f, [480, 720]) for f in frames]).permute(0, 2, 3, 1).numpy().astype(np.uint8)
    with imageio.get_writer(out_path, fps=15) as writer:
        for frame in out:
            writer.append_data(frame)
    return idx, "done"


def main():
    p = argparse.ArgumentParser(description="生成 deblur-GT 参照评测的 gt/ 目录")
    p.add_argument("--videos_file", default="data/dexycb_val_filelist/videos.txt")
    p.add_argument("--eval_dir", required=True, help="输出目录，gt 写到 {eval_dir}/gt/")
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()

    gt_dir = os.path.join(args.eval_dir, "gt")
    os.makedirs(gt_dir, exist_ok=True)

    vids = [ln.strip() for ln in open(args.videos_file) if ln.strip()]
    tasks, missing = [], []
    for idx, v in enumerate(vids):
        assert v.startswith(ORIG_PREFIX), f"非预期路径前缀: {v}"
        deblur_path = DEBLUR_ROOT + v[len(ORIG_PREFIX):]
        if not os.path.exists(deblur_path):
            missing.append(deblur_path)
            continue
        tasks.append((idx, deblur_path, os.path.join(gt_dir, f"gt_{idx:04d}.mp4")))
    if missing:
        sys.exit(f"[error] deblur 视频缺 {len(missing)} 个: {missing[:3]} ...")
    print(f"{len(tasks)} 个样本 -> {gt_dir}（workers={args.workers}）")

    n_done = 0
    with Pool(args.workers) as pool:
        for i, (idx, status) in enumerate(pool.imap_unordered(process_one, tasks)):
            n_done += status == "done"
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(tasks)}（新产出 {n_done}）", flush=True)
    print(f"完成：新产出 {n_done}，跳过 {len(tasks) - n_done}")


if __name__ == "__main__":
    main()
