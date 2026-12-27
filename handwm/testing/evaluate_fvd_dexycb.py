"""DexYCB 验证集 FVD 评测（cd-fvd, I3D 2048 维口径）。

输入：eval_dir 下 generated/generated_XXXX.mp4 与 gt/gt_XXXX.mp4，交集索引。
输出：FVD 写入 {eval_dir}/metrics.json 的 "fvd" 字段。

内存控制：1449×49×480×720×3 ≈ 73GB uint8，不能整集载入；
分批读视频 -> 喂 FVD 特征（cdfvd 的 FeatureStats 支持 append 累积，最后算 Fréchet）。
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))

from decord import VideoReader
from tqdm import tqdm


def collect_indices(eval_dir):
    import glob
    def idxs(pattern):
        out = set()
        for p in glob.glob(pattern):
            m = re.search(r"(\d{4})\.mp4$", p)
            if m:
                out.add(int(m.group(1)))
        return out
    gen = idxs(os.path.join(eval_dir, "generated", "generated_*.mp4"))
    gt = idxs(os.path.join(eval_dir, "gt", "gt_*.mp4"))
    return sorted(gen & gt)


def load_side(eval_dir, indices, side):
    """side: 'generated'|'gt' -> (B,T,H,W,3) uint8，帧数截到该批最小值。"""
    prefix = side
    vids = []
    t_min = None
    for idx in indices:
        vr = VideoReader(os.path.join(eval_dir, side, f"{prefix}_{idx:04d}.mp4"))
        frames = vr.get_batch(list(range(len(vr)))).asnumpy()
        t_min = frames.shape[0] if t_min is None else min(t_min, frames.shape[0])
        vids.append(frames)
    return np.stack([v[:t_min] for v in vids], axis=0)


def main():
    parser = argparse.ArgumentParser(description="DexYCB FVD (cd-fvd i3d)")
    parser.add_argument("--eval_dir", type=str, required=True)
    parser.add_argument("--batch_videos", type=int, default=16)
    parser.add_argument("--i3d_ckpt", type=str, default="ckpts/eval_cache/cdfvd/i3d_pretrained_400.pt",
                        help="I3D 权重（离线缓存，训练机不联网也能跑）")
    parser.add_argument("--max_samples", type=int, default=-1, help="子集冒烟用；-1=全部")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    from cdfvd.fvd import cdfvd, get_i3d_logits
    from cdfvd.utils.metric_utils import FeatureStats

    indices = collect_indices(args.eval_dir)
    if args.max_samples > 0:
        indices = indices[:args.max_samples]
    print(f"FVD 样本数: {len(indices)}")

    fvd_calculator = cdfvd(model="i3d", n_real="full", n_fake="full",
                           ckpt_path=args.i3d_ckpt, device=args.device)
    i3d = fvd_calculator.model
    real_stats = FeatureStats(capture_mean_cov=True)
    fake_stats = FeatureStats(capture_mean_cov=True)

    for s in tqdm(range(0, len(indices), args.batch_videos), desc="fvd batches"):
        batch_idx = indices[s:s + args.batch_videos]
        gen = load_side(args.eval_dir, batch_idx, "generated")
        gt = load_side(args.eval_dir, batch_idx, "gt")
        get_i3d_logits(fake_stats, i3d, gen, device=args.device,
                       model_dtype=fvd_calculator.model_dtype)
        get_i3d_logits(real_stats, i3d, gt, device=args.device,
                       model_dtype=fvd_calculator.model_dtype)
        del gen, gt

    fvd = fvd_calculator.compute_fvd_from_stats(fake_stats, real_stats)
    print(f"FVD = {fvd:.4f}")

    summary_path = os.path.join(args.eval_dir, "metrics.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
    summary["fvd"] = float(fvd)
    summary["fvd_num_samples"] = len(indices)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"已写入 {summary_path}")


if __name__ == "__main__":
    main()
