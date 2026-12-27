"""为「混合 deblur-GT 参照评测」生成 gt/ 目录（DexYCB s0 val 1600 个）。

与 prepare_eval_gt_deblur.py（全量替换 deblur）的差异: 按训练集同规则、同比例只替换
一部分 GT——由 val 集的 deblur 差距排名（rank_deblur_gap_train.py --split val 产物）
取 top-N（默认 640 = 1600 x 2560/6400，与训练集 40% 比例一致），top-N 样本的 gt 取
deblur_feather 视频复刻预处理，其余 gt 直接复用原始视频同预处理。

预处理口径与 prepare_eval_gt_deblur.py 逐位一致（49 帧采样 -> resize 480x720 -> fps=15）。

用法:
  python scripts/dexycb/prepare_eval_gt_deblur_mix.py \
      --eval_dir eval_res/<run>/checkpoint-8000_deblur_gt_mix \
      --selection_csv data/deblur_gap_val/ranking.csv --top 640
幂等：已存在的 gt_XXXX.mp4 跳过。
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..', '..'))

ORIG_PREFIX = "data/dexycb_videos/"
DEBLUR_ROOT = "data/dexycb_videos_deblur_feather/"


def process_one(task):
    idx, src_path, out_path = task
    if os.path.exists(out_path):
        return idx, "skip"
    import decord
    import imageio
    import numpy as np
    import torch
    from torchvision.transforms.functional import resize

    vr = decord.VideoReader(src_path)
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
    p = argparse.ArgumentParser(description="生成混合 deblur-GT 参照评测的 gt/ 目录（同比例替换）")
    p.add_argument("--videos_file", default="data/dexycb_val_filelist/videos.txt")
    p.add_argument("--eval_dir", required=True, help="输出目录，gt 写到 {eval_dir}/gt/")
    p.add_argument("--selection_csv", default="data/deblur_gap_val/ranking.csv",
                   help="val 集 deblur 差距排名（rank_deblur_gap_train.py --split val 产物）")
    p.add_argument("--top", type=int, default=640,
                   help="替换为 deblur GT 的样本数（默认 640 = 1600 x 训练集比例 2560/6400）")
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()

    with open(args.selection_csv) as f:
        ranked_keys = [r["key"] for r in csv.DictReader(f)]  # 已按 dz_joint 降序
    top_keys = set(ranked_keys[:args.top])
    print("selection: top-{} / ranked {}".format(min(args.top, len(ranked_keys)), len(ranked_keys)))

    gt_dir = os.path.join(args.eval_dir, "gt")
    os.makedirs(gt_dir, exist_ok=True)

    vids = [ln.strip() for ln in open(args.videos_file) if ln.strip()]
    tasks, missing = [], []
    n_deblur = 0
    for idx, v in enumerate(vids):
        assert v.startswith(ORIG_PREFIX), f"非预期路径前缀: {v}"
        rel = v[len(ORIG_PREFIX):]
        key = rel.rsplit("/", 1)[0]
        src = (DEBLUR_ROOT + rel) if key in top_keys else v
        n_deblur += key in top_keys
        if not os.path.exists(src):
            missing.append(src)
            continue
        tasks.append((idx, src, os.path.join(gt_dir, f"gt_{idx:04d}.mp4")))
    if missing:
        sys.exit(f"[error] 源视频缺 {len(missing)} 个: {missing[:3]} ...")
    print(f"{len(tasks)} 个样本（deblur {n_deblur} + 原始 {len(tasks) - n_deblur}）-> {gt_dir}（workers={args.workers}）")

    n_done = 0
    with Pool(args.workers) as pool:
        for i, (idx, status) in enumerate(pool.imap_unordered(process_one, tasks)):
            n_done += status == "done"
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(tasks)}（新产出 {n_done}）", flush=True)
    print(f"完成：新产出 {n_done}，跳过 {len(tasks) - n_done}")


if __name__ == "__main__":
    main()
