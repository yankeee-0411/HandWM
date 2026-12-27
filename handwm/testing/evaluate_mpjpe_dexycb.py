"""DexYCB 验证集 MPJPE 评测：HaMeR 从生成视频估 3D 手关节，双口径算根对齐误差（mm）。

运行环境：hamer3 env（无 decord，用 cv2 读视频）。
口径（双字段，均逐帧根对齐后对有效关节平均）：
  mpjpe     = HaMeR(gen) vs HaMeR(GT 原视频)：消掉 HaMeR 与 DexYCB 标注的固有差异
              （同一张 GT 图上 HaMeR vs joint_3d 仍 ~20mm），衡量生成视频还原 GT 手部动作的纯度；
  mpjpe_gt  = HaMeR(gen) vs DexYCB GT joint_3d：直接对数据集标注，含估计器固有误差，数值偏高。
输入：eval_dir 下 generated/generated_XXXX.mp4（XXXX 为样本索引，与
     data/dexycb_val_filelist/videos.txt 行号对应）。GT 原视频为 videos_file 第 idx 行
     （640x480，生成视频为 720x480，x 方向 640->720 拉伸）。
     GT 标注：labels_file 第 idx 行的目录下 labels_XXXXXX.npz，joint_2d (1,21,2) 为 640x480
     像素坐标（出视野关节为 -1）；joint_3d (1,21,3) 为米（相机系）。经真内参重投影验证，
     joint_3d 与 joint_2d 恒等同序，且与 HaMeR pred_keypoints_3d 的 OpenPose 序一致——
     三者直接按下标配对，无需重排。手性读 data/dexycb/{subj}/{sess}/meta.yml 的
     mano_sides[0]（单手，左/右）。帧对齐复刻 training/dataset.py 的采样：
     frame_indices = list(range(0, N, N//49))[:49]，N 为原视频帧数。
crop：不用 ViTPose —— GT joint_2d 有效关节 min/max 成 bbox，中心扩展为方形，边长
     L = max(骨架宽, 骨架高, min_box)；再经 rescale_factor(2.5) 外扩后不小于 HaMeR 输入
     尺寸 256px（即 L >= 256/rescale_factor ~ 102px），保证整只手（含手掌）入框且小手
     不被过度上采样。出视野关节逐个排除在误差统计外（帧内部分 -1 时只算有效关节；
     腕关节出视野则用有效关节质心做根）；整帧全 -1 跳过。
左手：ViTDetDataset 对左手翻转 crop，输出 x *= (2*right-1) 反镜像（与 demo.py 对 verts 同法）。
输出：每样本 {eval_dir}/metrics_mpjpe/shard_{i}/sample_{XXXX}.json（存在即跳过，断点续跑）：
     {idx, side, num_frames, num_valid_frames, mpjpe, mpjpe_gt, mpjpe_frame0, mpjpe_gt_frame0,
      frame_ids, mpjpe_per_frame, mpjpe_gt_per_frame（逐帧，与 frame_ids 对齐，仅有效帧）}
     帧 0 是 I2V 条件帧（=GT 图像），frame0 值可作 sanity：mpjpe_frame0 正常几~十几 mm，
     mpjpe_gt_frame0 约十几~二十 mm（HaMeR 固有误差下限）。--aggregate 汇总为
     {eval_dir}/metrics_mpjpe/per_sample.csv 与 {eval_dir}/metrics_mpjpe.json（独立文件，
     不读写 metrics.json）。

多卡：--num_shards N --shard_idx i，样本索引按 indices[i::N] 均分（与手部局部评测一致）。
注意：HaMeR 的 MANO 路径相对 hamer repo 的 cwd（./_DATA），加载时临时 chdir 到 hamer_root。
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
import yaml
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))

# crop 边长下限对应的 HaMeR 输入尺寸（bbox_size = rescale_factor * L >= 256 -> 小手不过度上采样）
HAMER_INPUT_SIZE = 256


def collect_indices(eval_dir):
    """generated 下的索引（升序）。"""
    out = set()
    for p in glob.glob(os.path.join(eval_dir, "generated", "generated_*.mp4")):
        m = re.search(r"(\d{4})\.mp4$", p)
        if m:
            out.add(int(m.group(1)))
    return sorted(out)


def read_video_frames(path):
    """cv2 读视频为 (T,H,W,3) uint8 BGR（hamer3 无 decord）。"""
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
    """视频总帧数，与 dataset.py 用 len(VideoReader) 一致。"""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def load_lines(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_side(idx, labels_lines):
    """样本 idx 的手性：labels 路径形如 data/dexycb/{subj}/{sess}/{cam}，读 meta.yml mano_sides[0]。"""
    parts = labels_lines[idx].rstrip("/").split("/")
    session_dir = os.path.join(*parts[:-1])
    with open(os.path.join(session_dir, "meta.yml")) as f:
        meta = yaml.safe_load(f)
    return meta["mano_sides"][0]


def boxes_masks_gt(idx, num_frames, labels_lines, videos_lines, min_box):
    """逐帧 GT 方形 bbox（原生 640x480 坐标）+ 关节有效掩码 + GT joint_3d。

    返回 (boxes (V,4), masks list[(21,) bool], gt3d (V,21,3), frame_ids list)。
    整帧全 -1（手完全出视野）跳过。bbox：有效关节 min/max 的中心扩展为方形，边长
    L = max(宽, 高, min_box, HAMER_INPUT_SIZE/rescale_factor)，保证整手入框且
    rescale 后不小于 HaMeR 输入尺寸（调用方无需再缩）。
    """
    video_n = video_frame_count(videos_lines[idx])  # 原视频帧数，与 dataset.py 一致
    frame_indices = list(range(0, video_n, video_n // 49))[:49]
    labels_dir = labels_lines[idx]
    boxes, masks, gt3d, frame_ids = [], [], [], []
    for t in range(min(num_frames, len(frame_indices))):
        label = np.load(os.path.join(labels_dir, f"labels_{frame_indices[t]:06d}.npz"))
        j2d = label["joint_2d"][0]  # (21,2) 640x480 坐标，-1 为出视野
        mask = j2d[:, 0] >= 0
        if not mask.any():
            continue
        valid = j2d[mask]
        x0, y0 = valid.min(axis=0)
        x1, y1 = valid.max(axis=0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        L = max(x1 - x0, y1 - y0, min_box)
        boxes.append([cx - L / 2, cy - L / 2, cx + L / 2, cy + L / 2])
        masks.append(mask)
        gt3d.append(label["joint_3d"][0])
        frame_ids.append(t)
    return np.array(boxes, dtype=np.float32), masks, np.stack(gt3d), frame_ids


def load_hamer_model(hamer_root, checkpoint, device):
    """加载 HaMeR；ckpt 与 MANO 路径相对 hamer repo 的 cwd，临时 chdir 后恢复。"""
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
    """HaMeR 逐帧推理，返回 (V,21,3) 米、OpenPose 序（=DexYCB GT 序）、左手已反镜像。

    ViTDetDataset 绑定单张 self.img_cv2，故逐帧构建、取 ds[0]，default_collate 组 batch。
    frames 与 boxes 逐条对应（同一坐标系）。调用方保证 rescale_factor*box 边长 >= 256。
    """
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
        kp = out["pred_keypoints_3d"].clone()                # (B,21,3) OpenPose 序 = GT 序
        kp[..., 0] *= (2 * batch["right"] - 1)[:, None]      # 左手反镜像
        preds.append(kp.cpu().numpy())
    return np.concatenate(preds)


def masked_mpjpe_per_frame(pred, ref, masks):
    """根对齐后对每帧有效关节算平均 L2（mm），返回 (V,) 与各帧根定义。

    根 = 腕（index 0）；腕出视野时用该帧有效关节质心。关节误差只累计 mask 为真的关节。
    """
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


# ---------------- 主流程 ----------------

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
        gt = read_video_frames(videos_lines[idx])  # 原视频，帧号与 frame_indices 对齐
        side = load_side(idx, labels_lines)
        boxes, masks, gt3d, frame_ids = boxes_masks_gt(idx, gen.shape[0], labels_lines,
                                                       videos_lines, args.min_box)
        result = {"idx": idx, "side": side, "num_frames": int(gen.shape[0]),
                  "num_valid_frames": len(frame_ids)}
        if len(frame_ids) > 0:
            video_n = video_frame_count(videos_lines[idx])
            frame_indices = list(range(0, video_n, video_n // 49))[:49]
            raw_ids = [frame_indices[t] for t in frame_ids]
            boxes_gen = boxes.copy()
            boxes_gen[:, [0, 2]] *= gen.shape[2] / 640.0   # 生成视频 x 方向 640->W 拉伸
            right = side == "right"
            pred_gen = infer_sample(model, model_cfg, gen[frame_ids], boxes_gen, right,
                                    device, args.batch_size, args.rescale_factor)
            pred_gt = infer_sample(model, model_cfg, gt[raw_ids], boxes, right,
                                   device, args.batch_size, args.rescale_factor)
            # 口径 B：vs HaMeR(GT 原视频)；口径 A：vs DexYCB GT joint_3d
            e_b = masked_mpjpe_per_frame(pred_gen, pred_gt, masks)
            e_a = masked_mpjpe_per_frame(pred_gen, gt3d, masks)
            result["mpjpe"] = float(np.nanmean(e_b))
            result["mpjpe_gt"] = float(np.nanmean(e_a))
            fi = frame_ids.index(0) if 0 in frame_ids else None
            result["mpjpe_frame0"] = None if fi is None or np.isnan(e_b[fi]) else float(e_b[fi])
            result["mpjpe_gt_frame0"] = None if fi is None or np.isnan(e_a[fi]) else float(e_a[fi])
            # 逐帧误差（与 frame_ids 对齐，仅有效帧；None=该帧有效关节 <2 无法根对齐）
            result["frame_ids"] = frame_ids
            result["mpjpe_per_frame"] = [None if np.isnan(v) else float(v) for v in e_b]
            result["mpjpe_gt_per_frame"] = [None if np.isnan(v) else float(v) for v in e_a]
        else:
            for k in ("mpjpe", "mpjpe_gt", "mpjpe_frame0", "mpjpe_gt_frame0"):
                result[k] = None
            result["frame_ids"] = []
            result["mpjpe_per_frame"] = []
            result["mpjpe_gt_per_frame"] = []
        with open(out_path, "w") as f:
            json.dump(result, f)
    print(f"shard {args.shard_idx} 完成: {len(indices)} 样本 -> {out_dir}")


def run_aggregate(args):
    """汇总所有 shard 的 per-sample JSON -> metrics_mpjpe/per_sample.csv + metrics_mpjpe.json。"""
    samples = []
    for p in sorted(glob.glob(os.path.join(args.eval_dir, "metrics_mpjpe", "shard_*", "sample_*.json"))):
        with open(p) as f:
            samples.append(json.load(f))
    if not samples:
        print(f"[error] {args.eval_dir}/metrics_mpjpe/ 下无 per-sample 结果，先跑分片评测")
        sys.exit(1)
    samples.sort(key=lambda s: s["idx"])
    keys = ["mpjpe", "mpjpe_gt", "mpjpe_frame0", "mpjpe_gt_frame0"]
    csv_path = os.path.join(args.eval_dir, "metrics_mpjpe", "per_sample.csv")
    with open(csv_path, "w") as f:
        f.write("idx,side,num_frames,num_valid_frames," + ",".join(keys) + "\n")
        for s in samples:
            f.write(f"{s['idx']},{s.get('side','')},{s.get('num_frames','')},{s.get('num_valid_frames','')}," +
                    ",".join(f"{s.get(k, '')}" for k in keys) + "\n")
    summary_path = os.path.join(args.eval_dir, "metrics_mpjpe.json")
    summary = {"num_samples": len(samples)}
    for k in keys:
        vals = [s[k] for s in samples if s.get(k) is not None]
        summary[k] = float(np.mean(vals)) if vals else None
    for side in ("left", "right"):
        sub = [s["mpjpe"] for s in samples if s.get("side") == side and s.get("mpjpe") is not None]
        summary[f"mpjpe_{side}"] = float(np.mean(sub)) if sub else None
        summary[f"num_samples_{side}"] = len(sub)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"汇总 {len(samples)} 样本 -> {summary_path}")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="DexYCB MPJPE 评测: HaMeR(GT bbox, 无 ViTPose) 双口径根对齐手部姿态误差 (per-sample, shardable)")
    parser.add_argument("--eval_dir", type=str, required=True, help="含 generated/ 的目录")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--labels_file", type=str, default="data/dexycb_val_filelist/labels.txt",
                        help="每行一个 labels 目录，行号=样本索引")
    parser.add_argument("--videos_file", type=str, default="data/dexycb_val_filelist/videos.txt",
                        help="每行一个原视频路径，行号=样本索引")
    parser.add_argument("--hamer_root", type=str, default="../hamer")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="hamer ckpt 绝对路径，默认 hamer.ckpt")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--rescale_factor", type=float, default=2.5,
                        help="bbox 外扩系数；GT 骨架框不含手掌体积偏小，取 ViTDetDataset 默认 2.5")
    parser.add_argument("--min_box", type=float, default=40,
                        help="bbox 最小边长（640x480 像素）；另自动保证外扩后不小于 HaMeR 输入 256px")
    parser.add_argument("--aggregate", action="store_true", help="汇总 per-sample JSON 出 CSV+summary")
    args = parser.parse_args()

    if args.aggregate:
        run_aggregate(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
