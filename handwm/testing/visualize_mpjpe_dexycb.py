"""可视化 MPJPE 最好/最差样本：gen/GT 原视频各叠 HaMeR 预测骨架（绿）与 DexYCB GT joint_2d（红）。

运行环境：hamer3 env。排名来自 {eval_dir}/metrics_mpjpe/shard_*/sample_*.json，
按 mpjpe 升/降序各取 --num_top 个（过滤 num_valid_frames < --min_valid 的样本，防小样本偶然值）。
输出 {eval_dir}/mpjpe_vis/：
  best{i}_{idx:04d}_{mm:.1f}mm.mp4 / worst{i}_{idx:04d}_{mm:.1f}mm.mp4：
    上行 gen 叠加（resize 前 720x480），下行 GT 原视频叠加（640x480 画完骨架后拉到 720 宽对齐）；
    绿 = HaMeR 在该行视频上的预测（官方口径投影回原图：cam_crop_to_full + 图心光心透视），
    红 = DexYCB GT joint_2d（gen 行按 640->720 拉缩；表示参考姿态，未必与生成内容吻合）；
    左上角标 eval 帧号与该帧 MPJPE（手出视野帧无骨架，标 invalid）。
  contact_sheet.png：每样本取 3 个分布帧的 gen 行 bbox 局部放大横向拼图，worst 在上。
用法:
  CUDA_VISIBLE_DEVICES=0 python \
      testing/visualize_mpjpe_dexycb.py --eval_dir eval_res/demo_dexycb_val
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))

from testing.evaluate_mpjpe_dexycb import (boxes_masks_gt, load_hamer_model, load_lines, load_side,
                                           masked_mpjpe_per_frame, read_video_frames,
                                           video_frame_count)

# DexYCB/MANO 原生 21 关节的手骨连接（官方定义见 dex-ycb-toolkit/dex_ycb_toolkit/dex_ycb.py
# 的 _MANO_JOINT_CONNECT：0=腕；1-4 拇指、5-8 食指、9-12 中指、13-16 无名指、17-20 小指）。
# joint_3d/joint_2d 与 HaMeR pred_keypoints_3d 同为该序，画骨架与误差计算均恒等对齐。
MANO_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4),
              (0, 5), (5, 6), (6, 7), (7, 8),
              (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16),
              (0, 17), (17, 18), (18, 19), (19, 20)]


def rank_samples(eval_dir, num_top, min_valid):
    """按 mpjpe 排名，返回 (best, worst) 各 num_top 个样本 dict（升序/降序）。"""
    samples = []
    for p in glob.glob(os.path.join(eval_dir, "metrics_mpjpe", "shard_*", "sample_*.json")):
        with open(p) as f:
            s = json.load(f)
        if s.get("mpjpe") is not None and s.get("num_valid_frames", 0) >= min_valid:
            samples.append(s)
    samples.sort(key=lambda s: s["mpjpe"])
    best = samples[:num_top]
    worst = sorted(samples[-num_top:], key=lambda s: -s["mpjpe"])
    return best, worst


def joint2d_for(idx, frame_ids, labels_lines, videos_lines):
    """取 frame_ids 各帧的 GT joint_2d（(21,2) 640x480，出视野关节为 -1）。"""
    video_n = video_frame_count(videos_lines[idx])
    frame_indices = list(range(0, video_n, video_n // 49))[:49]
    out = []
    for t in frame_ids:
        label = np.load(os.path.join(labels_lines[idx], f"labels_{frame_indices[t]:06d}.npz"))
        out.append(label["joint_2d"][0])
    return out


def infer_with_2d(model, model_cfg, frames, boxes, right, device, batch_size, rescale_factor):
    """HaMeR 推理，返回 (kp3d (V,21,3) OpenPose 序(=GT 序)已反镜像, kp2d (V,21,2) 原图像素坐标)。

    2D 复刻 demo.py 官方口径：cam_crop_to_full 把 crop 弱透视相机转全图平移，
    再 perspective_projection（focal = FOCAL_LENGTH/IMAGE_SIZE*max(W,H)，光心=图中心）。
    """
    from hamer.utils.geometry import perspective_projection
    from hamer.utils.renderer import cam_crop_to_full
    from torch.utils.data._utils.collate import default_collate
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.utils import recursive_to

    right_arr = np.array([float(right)], dtype=np.float32)
    items = [ViTDetDataset(model_cfg, frames[t], boxes[t][None], right_arr,
                           rescale_factor=rescale_factor)[0] for t in range(len(boxes))]
    kp3d_list, kp2d_list = [], []
    for s in range(0, len(items), batch_size):
        batch = recursive_to(default_collate(items[s:s + batch_size]), device)
        with torch.no_grad():
            out = model(batch)
        mult = 2 * batch["right"] - 1                       # (B,)
        kp = out["pred_keypoints_3d"].clone()               # OpenPose 序 = DexYCB GT 序
        kp[..., 0] *= mult[:, None]
        pred_cam = out["pred_cam"].clone()
        pred_cam[:, 1] *= mult
        img_size = batch["img_size"].float()                # (B,2) W,H
        scaled_focal = (model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE
                        * img_size.max(dim=1).values)       # (B,)，同视频各帧同尺寸
        cam_t_full = cam_crop_to_full(pred_cam, batch["box_center"].float(),
                                      batch["box_size"].float(), img_size, scaled_focal)
        center = torch.stack([img_size[:, 0] / 2, img_size[:, 1] / 2], dim=1)
        kp2d = perspective_projection(kp, translation=cam_t_full,
                                      focal_length=scaled_focal[:, None].repeat(1, 2),
                                      camera_center=center)
        kp3d_list.append(kp.cpu().numpy())
        kp2d_list.append(kp2d.cpu().numpy())
    return np.concatenate(kp3d_list), np.concatenate(kp2d_list)


def draw_skeleton(img, pts, color):
    """画 21 关节骨架。pts (21,2) 像素坐标，出视野点 (-1,-1) 跳过。"""
    for a, b in MANO_EDGES:
        pa, pb = pts[a], pts[b]
        if pa[0] < 0 or pb[0] < 0:
            continue
        cv2.line(img, tuple(pa.astype(int)), tuple(pb.astype(int)), color, 2)
    for p in pts:
        if p[0] >= 0:
            cv2.circle(img, tuple(p.astype(int)), 3, color, -1)


def visualize_sample(sample, model, model_cfg, args, device, labels_lines, videos_lines):
    idx, side = sample["idx"], sample["side"]
    gen = read_video_frames(os.path.join(args.eval_dir, "generated", f"generated_{idx:04d}.mp4"))
    gt = read_video_frames(videos_lines[idx])
    right = side == "right"
    boxes, masks, gt3d, fids = boxes_masks_gt(idx, gen.shape[0], labels_lines, videos_lines, args.min_box)
    video_n = video_frame_count(videos_lines[idx])
    raw_ids = [list(range(0, video_n, video_n // 49))[:49][t] for t in fids]
    boxes_gen = boxes.copy()
    boxes_gen[:, [0, 2]] *= gen.shape[2] / 640.0
    j2ds = joint2d_for(idx, fids, labels_lines, videos_lines)

    pg3d, pg2d = infer_with_2d(model, model_cfg, gen[fids], boxes_gen, right, device,
                               args.batch_size, args.rescale_factor)
    pt3d, pt2d = infer_with_2d(model, model_cfg, gt[raw_ids], boxes, right, device,
                               args.batch_size, args.rescale_factor)
    per_frame = masked_mpjpe_per_frame(pg3d, pt3d, masks)
    e_gt = masked_mpjpe_per_frame(pg3d, gt3d, masks)

    tag = f"{sample['tag']}{sample['rank']}_{idx:04d}_{sample['mpjpe']:.1f}mm"
    out_path = os.path.join(args.eval_dir, "mpjpe_vis", f"{tag}.mp4")
    h, w = gen.shape[1:3]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 6, (w, h + gt.shape[1]))
    for t in range(gen.shape[0]):
        top = gen[t].copy()
        bot = gt[t].copy() if t < gt.shape[0] else np.zeros_like(top)
        if t in fids:
            i = fids.index(t)
            j2d = j2ds[i]
            j2d_gen = np.stack([j2d[:, 0] * w / 640.0, j2d[:, 1]], axis=1)  # 出视野点 (-1,-1) 自行跳过
            draw_skeleton(top, j2d_gen, (0, 0, 255))
            draw_skeleton(top, pg2d[i], (0, 255, 0))
            draw_skeleton(bot, j2d, (0, 0, 255))
            draw_skeleton(bot, pt2d[i], (0, 255, 0))
            label = f"t={t} B:{per_frame[i]:.0f} A:{e_gt[i]:.0f}mm  {side}"
        else:
            label = f"t={t} invalid"
        cv2.putText(top, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        bot = cv2.resize(bot, (w, gt.shape[1]))
        writer.write(np.concatenate([top, bot], axis=0))
    writer.release()

    # contact sheet 用：3 个分布帧的 gen 行 bbox 局部放大
    picks = [fids[i] for i in (len(fids) // 4, len(fids) // 2, 3 * len(fids) // 4)]
    crops = []
    for t in picks:
        i = fids.index(t)
        x0, y0, x1, y1 = boxes_gen[i]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        r = max(x1 - x0, y1 - y0)
        x0, x1 = int(max(cx - r, 0)), int(min(cx + r, w))
        y0, y1 = int(max(cy - r, 0)), int(min(cy + r, h))
        frame = gen[t].copy()
        draw_skeleton(frame, pg2d[i], (0, 255, 0))
        j2d = j2ds[i]
        draw_skeleton(frame, np.stack([j2d[:, 0] * w / 640.0, j2d[:, 1]], axis=1), (0, 0, 255))
        crops.append(cv2.resize(frame[y0:y1, x0:x1], (240, 240)))
    header = np.full((30, 720, 3), 30, np.uint8)
    cv2.putText(header, tag, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return np.concatenate([header, np.concatenate(crops, axis=1)], axis=0)


def main():
    parser = argparse.ArgumentParser(description="可视化 MPJPE 最好/最差样本")
    parser.add_argument("--eval_dir", type=str, required=True)
    parser.add_argument("--num_top", type=int, default=3, help="最好/最差各取几个")
    parser.add_argument("--min_valid", type=int, default=30, help="参与排名的最少有效帧数")
    parser.add_argument("--labels_file", type=str, default="data/dexycb_val_filelist/labels.txt")
    parser.add_argument("--videos_file", type=str, default="data/dexycb_val_filelist/videos.txt")
    parser.add_argument("--hamer_root", type=str, default="../hamer")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--rescale_factor", type=float, default=2.5)
    parser.add_argument("--min_box", type=float, default=40)
    args = parser.parse_args()

    best, worst = rank_samples(args.eval_dir, args.num_top, args.min_valid)
    for rank, s in enumerate(worst):
        s.update(tag="worst", rank=rank + 1)
    for rank, s in enumerate(best):
        s.update(tag="best", rank=rank + 1)
    print("worst:", [(s["idx"], s["side"], round(s["mpjpe"], 1)) for s in worst])
    print("best: ", [(s["idx"], s["side"], round(s["mpjpe"], 1)) for s in best])

    labels_lines = load_lines(args.labels_file)
    videos_lines = load_lines(args.videos_file)
    device = torch.device(args.device)
    model, model_cfg = load_hamer_model(args.hamer_root, args.checkpoint, device)

    os.makedirs(os.path.join(args.eval_dir, "mpjpe_vis"), exist_ok=True)
    rows = []
    for s in tqdm(worst + best, desc="visualize"):
        rows.append(visualize_sample(s, model, model_cfg, args, device, labels_lines, videos_lines))
    sheet = np.concatenate(rows, axis=0)
    sheet_path = os.path.join(args.eval_dir, "mpjpe_vis", "contact_sheet.png")
    cv2.imwrite(sheet_path, sheet)
    print(f"完成: {args.eval_dir}/mpjpe_vis/ ({len(worst + best)} 个 mp4 + contact_sheet.png)")


if __name__ == "__main__":
    main()
