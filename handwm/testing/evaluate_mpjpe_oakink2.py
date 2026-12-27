"""OakInk2 验证集 MPJPE 评测（双手口径）：HaMeR(gen) 双口径根对齐手部姿态误差（mm）。

运行环境：hamer3 env（无 decord，用 cv2 读视频）。fork 自 evaluate_mpjpe_dexycb.py，差异：
  1. 双手：labels npz 的 kpts_rh/lh + valid_rh/lh + j3d_rh/lh 逐手独立评测（rh/lh/mean 三值），
     替代 DexYCB 的 meta.yml mano_sides 单手口径；
  2. 坐标：GT 视频与 kpts 均为 848x480 原生系；生成视频 720x480，bbox x 方向按 720/848 缩放；
  3. 帧对齐：单位视频恒为 49 帧（frame_indices = 恒等），保留通用采样公式以防口径变化。
口径同 DexYCB：
  mpjpe    = HaMeR(gen) vs HaMeR(GT 原视频)
  mpjpe_gt = HaMeR(gen) vs GT joint_3d（cam 系，米）
输入：--eval_dir 下 generated/generated_XXXX.mp4（XXXX = data/oakink2_val_filelist 各列行号）；
  --labels_file data/oakink2_val_filelist/labels.txt；--videos_file .../gt_videos.txt。
每侧 bbox：该侧有效关节 min/max 中心方形，边长 L = max(w,h,min_box,256/rescale_factor)。
输出：{eval_dir}/metrics_mpjpe/shard_i/sample_XXXX.json（存在即跳，断点续跑）+
  --aggregate 汇总 per_sample.csv 与 metrics_mpjpe.json（含 mpjpe_rh/lh/mean）。

多卡：--num_shards N --shard_idx i。注意 HaMeR MANO 路径相对 hamer repo cwd，加载时临时 chdir。
"""
import argparse
import glob
import json
import os
import re
import sys

import cv2
import numpy as np
import torch
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))

HAMER_INPUT_SIZE = 256
IMG_W, IMG_H = 848, 480  # OakInk2 原生分辨率


def collect_indices(eval_dir):
    out = set()
    for p in glob.glob(os.path.join(eval_dir, "generated", "generated_*.mp4")):
        m = re.search(r"(\d{4})\.mp4$", p)
        if m:
            out.add(int(m.group(1)))
    return sorted(out)


def read_video_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"{path}: 读不到任何帧")
    return np.stack(frames)


def video_frame_count(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def load_lines(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_labels(idx, labels_lines):
    """样本 idx 的 labels 目录（行号=样本索引）。"""
    return labels_lines[idx]


def boxes_masks_gt(label, side, min_box):
    """单帧单侧 GT 方形 bbox（848x480 原生坐标）+ 关节有效掩码 + GT joint_3d。

    返回 (box[4] | None, mask (21,), gt3d (21,3))。该侧该帧全无效返回 (None, None, None)。
    """
    k2d = label[f"kpts_{side}"]            # (21,2) 848x480 原生
    mask = label[f"valid_{side}"]          # (21,) bool
    gt3d = label[f"j3d_{side}"]            # (21,3) cam 系米
    if not mask.any():
        return None, None, None
    valid = k2d[mask]
    x0, y0 = valid.min(axis=0)
    x1, y1 = valid.max(axis=0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    L = max(x1 - x0, y1 - y0, min_box, HAMER_INPUT_SIZE / 2.5)
    box = np.array([cx - L / 2, cy - L / 2, cx + L / 2, cy + L / 2], dtype=np.float32)
    return box, mask, gt3d


def load_hamer_model(hamer_root, checkpoint, device):
    cwd = os.getcwd()
    os.chdir(hamer_root)
    try:
        sys.path.insert(0, hamer_root)
        from hamer.models import load_hamer
        if checkpoint is None:
            model, model_cfg = load_hamer()
        else:
            model, model_cfg = load_hamer(checkpoint)
    finally:
        os.chdir(cwd)
    return model.to(device).eval(), model_cfg


def infer_sample(model, model_cfg, frames, boxes, right, device, batch_size, rescale_factor):
    """HaMeR 逐帧推理，返回 (V,21,3) 米、OpenPose 序、左手已反镜像。"""
    from torch.utils.data._utils.collate import default_collate
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.utils import recursive_to

    right_arr = np.array([float(right)], dtype=np.float32)
    items = []
    for t in range(len(boxes)):
        ds = ViTDetDataset(model_cfg, frames[t], boxes[t][None], right_arr,
                           rescale_factor=rescale_factor)
        items.append(ds[0])
    preds = []
    for s in range(0, len(items), batch_size):
        batch = recursive_to(default_collate(items[s:s + batch_size]), device)
        with torch.no_grad():
            out = model(batch)
        kp = out["pred_keypoints_3d"].clone()
        kp[..., 0] *= (2 * batch["right"] - 1)[:, None]
        preds.append(kp.cpu().numpy())
    return np.concatenate(preds)


def masked_mpjpe_per_frame(pred, ref, masks):
    """根对齐后对每帧有效关节算平均 L2（mm），返回 (V,)。"""
    errs = []
    for i, mask in enumerate(masks):
        if mask.sum() < 2:
            errs.append(np.nan)
            continue
        root_pred = pred[i, 0] if mask[0] else pred[i][mask].mean(axis=0)
        root_ref = ref[i, 0] if mask[0] else ref[i][mask].mean(axis=0)
        d = np.linalg.norm((pred[i] - root_pred) - (ref[i] - root_ref), axis=-1)
        errs.append(d[mask].mean() * 1000.0)
    return np.array(errs)


def run_shard(args):
    device = torch.device(args.device)
    indices = collect_indices(args.eval_dir)[args.shard_idx::args.num_shards]
    out_dir = os.path.join(args.eval_dir, "metrics_mpjpe", f"shard_{args.shard_idx}")
    os.makedirs(out_dir, exist_ok=True)

    labels_lines = load_lines(args.labels_file)
    videos_lines = load_lines(args.videos_file)

    model, model_cfg = load_hamer_model(args.hamer_root, args.checkpoint, device)

    for idx in tqdm(indices, desc=f"shard {args.shard_idx}"):
        out_path = os.path.join(out_dir, f"sample_{idx:04d}.json")
        if os.path.exists(out_path):
            continue
        gen = read_video_frames(os.path.join(args.eval_dir, "generated", f"generated_{idx:04d}.mp4"))
        gt = read_video_frames(videos_lines[idx])  # 单位视频 848x480 原生
        x_scale_gen = gen.shape[2] / float(IMG_W)  # 848 -> W(gen)
        result = {"idx": idx, "num_frames": int(gen.shape[0])}
        # 逐侧独立评测：每帧每侧 (box, mask, gt3d)；整帧双侧皆无则跳
        per_side = {"rh": {"e_b": [], "e_a": [], "t": []}, "lh": {"e_b": [], "e_a": [], "t": []}}
        n_frames = min(gen.shape[0], gt.shape[0])
        for t in range(n_frames):
            label = np.load(os.path.join(load_labels(idx, labels_lines),
                                         f"labels_{t:06d}.npz"))
            for side, right in (("rh", True), ("lh", False)):
                box, mask, gt3d = boxes_masks_gt(label, side, args.min_box)
                if box is None:
                    continue
                box_gen = box.copy()
                box_gen[[0, 2]] *= x_scale_gen
                pred_gen = infer_sample(model, model_cfg, gen[t:t + 1], box_gen[None],
                                        right, device, args.batch_size, args.rescale_factor)
                pred_gt = infer_sample(model, model_cfg, gt[t:t + 1], box[None],
                                       right, device, args.batch_size, args.rescale_factor)
                per_side[side]["e_b"].append(masked_mpjpe_per_frame(pred_gen, pred_gt, mask[None])[0])
                per_side[side]["e_a"].append(masked_mpjpe_per_frame(pred_gen, gt3d[None], mask[None])[0])
                per_side[side]["t"].append(t)
        def _mean(vals):
            vals = [v for v in vals if not np.isnan(v)]
            return float(np.mean(vals)) if vals else None
        side_stats = {}
        for side in ("rh", "lh"):
            e_b, e_a, t_arr = per_side[side]["e_b"], per_side[side]["e_a"], np.array(per_side[side]["t"])
            side_stats[side] = {"mpjpe": _mean(e_b), "mpjpe_gt": _mean(e_a),
                                "num_valid_frames": len(e_b)}
            fi = np.where(t_arr == 0)[0]  # 帧 0 = I2V 条件帧（=GT 图）sanity
            side_stats[side]["mpjpe_frame0"] = (float(e_b[fi[0]]) if len(fi) and not np.isnan(e_b[fi[0]]) else None)
            side_stats[side]["mpjpe_gt_frame0"] = (float(e_a[fi[0]]) if len(fi) and not np.isnan(e_a[fi[0]]) else None)
        valid_sides = [s for s in ("rh", "lh") if side_stats[s]["mpjpe"] is not None]
        result["side_stats"] = side_stats
        result["side"] = "/".join(valid_sides) if valid_sides else None
        for key in ("mpjpe", "mpjpe_gt"):
            vals = [side_stats[s][key] for s in valid_sides]
            result[key] = float(np.mean(vals)) if vals else None
            f0 = [side_stats[s][key + "_frame0"] for s in valid_sides
                  if side_stats[s][key + "_frame0"] is not None]
            result[key + "_frame0"] = float(np.mean(f0)) if f0 else None
        with open(out_path, "w") as f:
            json.dump(result, f)
    print(f"shard {args.shard_idx} 完成: {len(indices)} 样本 -> {out_dir}")


def run_aggregate(args):
    samples = []
    for p in sorted(glob.glob(os.path.join(args.eval_dir, "metrics_mpjpe", "shard_*", "sample_*.json"))):
        with open(p) as f:
            samples.append(json.load(f))
    if not samples:
        print(f"[error] {args.eval_dir}/metrics_mpjpe/ 下无 per-sample 结果，先跑分片评测")
        sys.exit(1)
    samples.sort(key=lambda s: s["idx"])
    keys = ["mpjpe", "mpjpe_gt"]
    csv_path = os.path.join(args.eval_dir, "metrics_mpjpe", "per_sample.csv")
    with open(csv_path, "w") as f:
        f.write("idx,side,num_frames," + ",".join(
            [k for k in keys] + [f"{k}_{s}" for k in keys for s in ("rh", "lh")]) + "\n")
        for s in samples:
            row = [s.get(k, "") for k in keys]
            row += [(s.get("side_stats", {}).get(sd, {}) or {}).get(k, "") for k in keys for sd in ("rh", "lh")]
            f.write(f"{s['idx']},{s.get('side','')},{s.get('num_frames','')}," + ",".join(str(v) for v in row) + "\n")
    summary_path = os.path.join(args.eval_dir, "metrics_mpjpe.json")
    summary = {"num_samples": len(samples)}
    for k in keys:
        vals = [s[k] for s in samples if s.get(k) is not None]
        summary[k] = float(np.mean(vals)) if vals else None
    for side in ("rh", "lh"):
        sub = [s["side_stats"][side]["mpjpe"] for s in samples
               if side in s.get("side_stats", {}) and s["side_stats"][side]["mpjpe"] is not None]
        summary[f"mpjpe_{side}"] = float(np.mean(sub)) if sub else None
        summary[f"num_samples_{side}"] = len(sub)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"汇总 {len(samples)} 样本 -> {summary_path}")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="OakInk2 MPJPE 评测: HaMeR 双手双口径根对齐 (per-sample, shardable)")
    parser.add_argument("--eval_dir", type=str, required=True, help="含 generated/ 的目录")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--labels_file", type=str, default="data/oakink2_val_filelist/labels.txt")
    parser.add_argument("--videos_file", type=str, default="data/oakink2_val_filelist/gt_videos.txt")
    parser.add_argument("--hamer_root", type=str, default="../hamer")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--rescale_factor", type=float, default=2.5)
    parser.add_argument("--min_box", type=float, default=40, help="bbox 最小边长（848x480 像素）")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()

    if args.aggregate:
        run_aggregate(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
