"""无参考 IQA（NR-IQA）手部局部评测：CPBD / MUSIQ / MANIQA，GT vs GT_deblur sanity check。

动机：DexYCB GT 含运动模糊，参照式指标（LPIPS/FID）系统性惩罚更锐利的生成结果。
先在 GT 原始 vs GT 去模糊（feather）两套手部 crop 上验证 NR-IQA 方向性：
去模糊 GT 应显著更「清晰/高质量」。通过后才用于 generated 评分。

窗口与帧对齐复刻 evaluate_metrics_dexycb_hand.py（GT joint_2d 定位、200x200、
frame_indices = range(0, N, N//49)[:49]）。GT 参照对：
  orig:    eval_dir/gt/gt_XXXX.mp4          （原始模糊 GT）
  deblur:  eval_dir/gt_deblur/gt_XXXX.mp4   （feather 去模糊 GT，prepare_eval_gt_deblur.py 产物）
  若 gt_deblur/ 不存在，用 --gt_root 覆盖。

指标（pyiqa）：
  cpbd    纯锐度（边缘宽度 vs JNB），0~1 越大越清晰
  musiq   多尺度 transformer NR-IQA，MOS 标度
  maniqa  跨尺度注意力 NR-IQA（KonIQ），MOS 标度
三模型对同一帧批（B,3,200,200）各打分，逐样本取有效帧均值。

用法（PAM env）:
  python testing/evaluate_nriqa_dexycb_hand.py --eval_dir eval_res/demo_dexycb_val \
      --gt_dir gt --tag gt_orig
  python testing/evaluate_nriqa_dexycb_hand.py --eval_dir <edge_feather_eval_dir> \
      --gt_dir gt --tag gt_orig            # generated 直接评: --gt_dir generated
输出: {eval_dir}/metrics_nriqa/{tag}/per_sample.csv + {tag}.json（存在即跳过，断点续跑）
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))

from decord import VideoReader
from tqdm import tqdm

from evaluate_metrics_dexycb_hand import hand_windows, load_lines, load_video


def collect_indices(eval_dir, gt_dir):
    out = set()
    for p in glob.glob(os.path.join(eval_dir, gt_dir, "*_*.mp4")):
        m = re.search(r"(\d{4})\.mp4$", p)
        if m:
            out.add(int(m.group(1)))
    return sorted(out)


class NRIQABench:
    """无参考指标组：pyiqa 的 musiq/maniqa + 自实现 CPBD（pyiqa 0.1.16 无 cpbd）。

    权重离线优先：PYIQA_WEIGHT_DIR（默认 ckpts/eval_cache/pyiqa）存在对应文件时
    经 pyiqa 的 cache 机制指向本地（download_util.DEFAULT_CACHE_DIR），避免联网。
    """

    WEIGHT_DIR = os.path.join("ckpts", "eval_cache", "pyiqa")
    WEIGHTS = {
        "musiq": "musiq_koniq_ckpt-e95806b9.pth",
        "maniqa": "ckpt_koniq10k.pt",
    }

    def __init__(self, device):
        import pyiqa
        from pyiqa.utils import download_util

        local_dir = os.path.abspath(self.WEIGHT_DIR)
        if all(os.path.exists(os.path.join(local_dir, fn)) for fn in self.WEIGHTS.values()):
            download_util.DEFAULT_CACHE_DIR = local_dir  # load_file_from_url 走此缓存
        self.device = device
        self.metrics = {
            "musiq": pyiqa.create_metric("musiq", device=device),
            "maniqa": pyiqa.create_metric("maniqa", device=device),
        }

    @torch.no_grad()
    def _cpbd(self, frames_hwc):
        """CPBD (Narvekar & Karam 2009/2011) 自实现，向量化版。

        gray -> Sobel 边缘强度/方向 -> 边缘像素上估计边缘宽度
        -> 宽度 vs JNB 阈值 beta(c)=sqrt(c/(1+c)) 的概率累积。
        与官方 MATLAB 单实现（JNB阈值、宽度估计）同口径，返回每帧分数 (0,1]。
        """
        import cv2
        x = torch.from_numpy(frames_hwc).permute(0, 3, 1, 2).to(self.device)
        gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).cpu().numpy()
        scores = []
        for g in gray:
            gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)
            thresh = 3 * mag.max() ** 0.6 / 20.0  # 常用自适应边缘阈值
            edge = mag > max(thresh, 1e-8)
            if not edge.any():
                scores.append(1.0)
                continue
            c = np.clip(mag[edge], 1e-3, None)          # 局部对比度
            width = np.sqrt(2.0) / (c ** 0.5)           # 边缘宽度 ~ 1/sqrt(c)（JNB 模型）
            beta = np.sqrt(c / (1 + c))                 # JNB 宽度阈值
            # CPBD = P(width <= beta) 的解析累积（Narvekar TIP'11 Eq.9-11）
            d1, d2 = beta - width, beta + width
            erf1 = np.vectorize(math.erf)(d1 / np.sqrt(2))
            erf2 = np.vectorize(math.erf)(d2 / np.sqrt(2))
            p = 1 - 0.5 * (erf2 - erf1)
            scores.append(float(np.mean(p)))
        return np.array(scores)

    @torch.no_grad()
    def __call__(self, frames_hwc, batch_frames=8):
        """(T,H,W,3) uint8 -> {metric: [T] numpy}；MANIQA 自注意力 O(n^2)，须分批。"""
        t = frames_hwc.shape[0]
        out = {m: [] for m in ["cpbd", *self.metrics]}
        for s in range(0, t, batch_frames):
            chunk = frames_hwc[s : s + batch_frames]
            x = torch.from_numpy(chunk).permute(0, 3, 1, 2).float() / 255.0
            out["cpbd"].append(self._cpbd(chunk))
            for name, fn in self.metrics.items():
                out[name].append(fn(x).flatten().cpu().numpy())
        return {m: np.concatenate(v) for m, v in out.items()}


def main():
    p = argparse.ArgumentParser(description="NR-IQA 手部 crop 评测 (CPBD/MUSIQ/MANIQA)")
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--gt_dir", default="gt", help="评测对象目录名（gt / gt_deblur / generated）")
    p.add_argument("--tag", required=True, help="结果标签（gt_orig / gt_deblur / gen_xxx）")
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help=">0 时只评前 N 个样本（pilot）")
    p.add_argument("--aggregate", action="store_true",
                   help="不评测，只汇总已有 sample_*.json 为 summary.json/per_sample.csv")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--labels_file", default="data/dexycb_val_filelist/labels.txt")
    p.add_argument("--videos_file", default="data/dexycb_val_filelist/videos.txt")
    args = p.parse_args()

    out_dir = os.path.join(args.eval_dir, "metrics_nriqa", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    if args.aggregate:  # 只汇总，不加载模型/GPU
        aggregate(out_dir)
        return

    indices = collect_indices(args.eval_dir, args.gt_dir)
    if args.limit:
        indices = indices[: args.limit]
    indices = indices[args.shard_idx :: args.num_shards]

    # 目录内文件前缀（gt/gt_deblur -> gt_XXXX, generated -> generated_XXXX）
    prefix = os.path.basename(
        glob.glob(os.path.join(args.eval_dir, args.gt_dir, "*_0000.mp4"))[0]
    ).rsplit("_", 1)[0]

    labels_lines = load_lines(args.labels_file)
    videos_lines = load_lines(args.videos_file)
    bench = NRIQABench(args.device)

    for idx in tqdm(indices, desc=f"nriqa[{args.tag}] shard{args.shard_idx}"):
        out_json = os.path.join(out_dir, f"sample_{idx:04d}.json")
        if os.path.exists(out_json):
            continue
        frames = load_video(os.path.join(args.eval_dir, args.gt_dir, f"{prefix}_{idx:04d}.mp4"))
        windows = hand_windows(idx, frames.shape[0], 200, labels_lines, videos_lines)
        keep = [t for t, w in enumerate(windows) if w is not None]
        if not keep:
            json.dump({"idx": idx, "cpbd": None,
                       **{m: None for m in bench.metrics}}, open(out_json, "w"))
            continue
        crops = []
        for t in keep:
            x0, y0 = windows[t]
            crops.append(frames[t, y0:y0 + 200, x0:x0 + 200])
        scores = bench(np.stack(crops))
        rec = {"idx": idx}
        for m, vals in scores.items():
            rec[m] = float(np.mean(vals))
        json.dump(rec, open(out_json, "w"))

    # 分片 worker 到此结束（per-sample JSON 已落盘），汇总由 --aggregate 单独跑


def aggregate(out_dir):
    """合并全部 sample_*.json -> summary.json / per_sample.csv。"""
    files = sorted(glob.glob(os.path.join(out_dir, "sample_*.json")))
    if not files:
        print("no samples to aggregate")
        return
    rows = [json.load(open(f)) for f in files]
    metric_names = ["cpbd", "musiq", "maniqa"]
    agg = {}
    for m in metric_names:
        vals = [r[m] for r in rows if r.get(m) is not None]
        if vals:
            agg[m] = float(np.mean(vals))
    agg["num_samples"] = len(rows)
    json.dump(agg, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    with open(os.path.join(out_dir, "per_sample.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["idx", *metric_names])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
