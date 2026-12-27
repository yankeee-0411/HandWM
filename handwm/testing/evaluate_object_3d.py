"""Stage 2:物体 3D 指标 —— est mask 质心 + ZoeDepth 深度中位数反投影 vs GT 3D 中心。

运行环境:PAM env(需要 image_gen_aux 的 ZoeDepth;权重经 HF_HOME=ckpts/eval_cache
离线解析到 ckpts/eval_cache/hub/models--Intel--zoedepth-nyu-kitti/,与 MF 指标管线同源)。

反投影:est3d = ((u-cx)*z/fx, (v-cy)*z/fy, z),z = est mask 内 ZoeDepth 米制深度中位数,
K 为 eval 720x480 空间内参(DexYCB: serial 内参 fx,cx x*720/640;OakInk2: Stage 0 缓存的
逐帧 K_eval,fx,cx x*720/848)。误差 = ||est3d - gt_center3d|| (mm)。
ZoeDepth 预处理按官方 ZoeDepthImageProcessor 口径(0.5 归一化、384x576 保 AR resize、
逐帧 batch=1)—— 注意 MF 管线的 fast 路径直接喂 [0,1] 张量,对相对深度无害但对米制是错的,
不可照抄。单目场景级尺度误差用逐 clip 帧0(=I2V 条件帧)GT 物体深度标定(depth_scale),
不泄露被测帧信息;标定后 gt 视频上逐帧 z 误差实测 ~3-8cm。
obj_depth_err_mm = median|z_est - z_gt|(标定后),诊断深度一致性。

帧有效性:GT 面积 >= MIN_GT_AREA_PX(100) 且 est 面积 >= MIN_EST_AREA3D_PX(50)。
输入:Stage 1 的 {eval_dir}/metrics_object[_gtcalib]/masks/{idx:04d}.npz(必须先跑 Stage 1)。
输出:{eval_dir}/metrics_object3d[_gtcalib]/shard_{i}/sample_{XXXX}.json;
     --aggregate 合并 Stage1+Stage2 写最终 {eval_dir}/metrics_object.json / per_sample.csv
     (gtcalib -> metrics_object_gtcalib.json / metrics_object_gtcalib/per_sample.csv)。

多卡:--num_shards N --shard_idx i。env:HF_HUB_OFFLINE=1 HF_HOME=ckpts/eval_cache。
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from object_metric_common import (  # noqa: E402
    N_FRAMES, MIN_EST_AREA3D_PX, MIN_GT_AREA_PX, PROTOCOL,
    atomic_write_json, collect_indices, dexycb_frame_indices, dexycb_grasp_ycb_id,
    dexycb_gt_center3d, dexycb_K_eval, load_lines, load_objgt_oakink2,
    mask_stats, read_video_frames_cv2, unpack_masks)

SAMPLE_VERSION = 1
FINAL_KEYS = ["obj_iou", "obj_iou_frame0", "obj_center2d_px", "obj_center3d_mm",
              "obj_depth_err_mm", "obj_miss_rate", "obj_area_ratio_med"]


class ZoeDepthMeter:
    """ZoeDepth 米制深度。

    注意:MF 指标管线的 fast 路径(evaluate_metrics_dexycb.py)直接把 [0,1] 原始张量喂模型
    ——那对 MF 无害(输出随后被 min/max 归一化成相对深度),但对米制深度是错的(实测场景级
    尺度可差 2-3 倍)。本类按官方 ZoeDepthImageProcessor 口径预处理:
      480x720 --保AR x0.8--> 384x576(multiple-of-32)--> (x-0.5)/0.5 --> model
    再 interpolate 回 480x720。仍逐帧 batch=1(bins 头对 batch 敏感)。
    单目尺度残余误差由 per-clip 帧0(条件帧)GT 物体深度标定(见 eval_one_sample)。
    """

    IN_SIZE = (384, 576)     # scale=0.8 of (480,720), 两侧均为 32 的倍数

    def __init__(self, device):
        from image_gen_aux import DepthPreprocessor
        self.device = device
        self.pp = DepthPreprocessor.from_pretrained("Intel/zoedepth-nyu-kitti").to(device)

    @torch.no_grad()
    def depth_frames(self, frames_bgr):
        """(T,H,W,3) BGR uint8 -> (T,H,W) float32 米。"""
        import torch.nn.functional as F
        x = torch.from_numpy(frames_bgr[:, :, :, ::-1].copy()).to(self.device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        outs = []
        for i in range(x.shape[0]):
            b = F.interpolate(x[i:i + 1], size=self.IN_SIZE, mode="bilinear",
                              align_corners=False)
            b = (b - 0.5) / 0.5                       # ZoeDepth BEiT 归一化(mean/std=0.5)
            d = self.pp.model(b).predicted_depth      # batch=1:bins 头对 batch 敏感
            d = F.interpolate(d.unsqueeze(1), size=frames_bgr.shape[1:3], mode="bilinear",
                              align_corners=False)
            outs.append(d[0, 0].float().cpu().numpy())
        return np.stack(outs)


def backproject(u, v, z, K):
    return np.array([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z])


def eval_one_sample(idx, args, zoe, out_dir):
    base = os.path.join(args.eval_dir, "metrics_object_gtcalib" if args.calib_gt
                        else "metrics_object")
    mask_npz = os.path.join(base, "masks", f"{idx:04d}.npz")
    if not os.path.exists(mask_npz):
        return {"idx": idx, "obj_center3d_mm": None, "error": "stage1_mask_missing"}
    d = np.load(mask_npz)
    est = unpack_masks(d["masks_bit"], tuple(int(v) for v in d["mask_shape"]))

    src = "gt" if args.calib_gt else "generated"
    frames = read_video_frames_cv2(
        os.path.join(args.eval_dir, src, f"{src}_{idx:04d}.mp4"))
    t_avail = min(frames.shape[0], N_FRAMES)
    depth = zoe.depth_frames(frames[:t_avail])       # (T,480,720) 米

    # GT 中心与 K
    if args.dataset == "dexycb":
        labels_dir = args.labels_lines[idx]
        ycb = dexycb_grasp_ycb_id(labels_dir)
        fids = dexycb_frame_indices(args.videos_lines[idx])[:N_FRAMES]
        gt3d = [dexycb_gt_center3d(labels_dir, f, ycb) for f in fids]
        kdicts = [dexycb_K_eval(labels_dir.rstrip("/").split("/")[-1])] * len(fids)
        # GT mask 面积读 seg(与 Stage 1 同口径),用于选有效帧
        from object_metric_common import dexycb_gt_mask_eval
        gt_area = [int(dexycb_gt_mask_eval(labels_dir, f, ycb).sum()) for f in fids]
        if len(fids) < N_FRAMES:
            gt3d += [None] * (N_FRAMES - len(fids))
            gt_area = gt_area + [0] * (N_FRAMES - len(fids))
            kdicts = kdicts + [kdicts[-1]] * (N_FRAMES - len(kdicts))
    else:
        og = load_objgt_oakink2(idx, args.objgt_root)
        gt3d = list(og["gt_center3d"])
        gt_area = [int(a) for a in og["gt_area"]]
        kdicts = []
        for t in range(N_FRAMES):
            k = og["K_eval"][t]
            kdicts.append({"fx": float(k[0, 0]), "fy": float(k[1, 1]),
                           "cx": float(k[0, 2]), "cy": float(k[1, 2])})

    # 逐帧有效性筛选 + 未标定 z(米)
    cands = []                    # (t, ex, ey, z_raw, gt3d)
    for t in range(N_FRAMES):
        ea, ex, ey = mask_stats(est[t]) if t < est.shape[0] else (0, np.nan, np.nan)
        ok = (t < t_avail and gt_area[t] >= MIN_GT_AREA_PX and ea >= MIN_EST_AREA3D_PX
              and gt3d[t] is not None and np.all(np.isfinite(gt3d[t])))
        if not ok:
            continue
        z_raw = float(np.median(depth[t][est[t]]))
        if z_raw > 0.05:
            cands.append((t, ex, ey, z_raw, np.asarray(gt3d[t])))

    errs, depth_errs, per_frame = [], [], [None] * N_FRAMES
    scale = None
    if cands:
        # 逐 clip 尺度标定:条件帧(或首个有效帧)GT 物体深度 / ZoeDepth 原始深度。
        # 只用帧0(=I2V 条件帧,模型输入的一部分)不泄露被测帧信息;单目场景级尺度
        # 误差实测可达 2-3 倍(如整图 median 3.9m vs 真实 1.4m),标定后逐帧 z 误差 ~3-8cm。
        t0, _ex, _ey, z0_raw, g0 = cands[0]
        scale = float(g0[2] / z0_raw)
        for t, ex, ey, z_raw, g in cands:
            z = z_raw * scale
            p = backproject(ex, ey, z, kdicts[t])
            err = float(np.linalg.norm(p - g) * 1000.0)
            errs.append(err)
            per_frame[t] = err
            depth_errs.append(abs(z - float(g[2])) * 1000.0)

    return {"idx": idx, "num_center3d_frames": len(errs), "depth_scale": scale,
            "obj_center3d_mm": float(np.mean(errs)) if errs else None,
            "obj_center3d_mm_frame0": (per_frame[0] if per_frame[0] is not None else None),
            "obj_depth_err_mm": float(np.median(depth_errs)) if depth_errs else None,
            "center3d_per_frame": per_frame, "error": None}


# ---------------- aggregate(合并 Stage1+Stage2 出最终指标) ----------------

def load_samples(base_dir):
    out = {}
    for p in glob.glob(os.path.join(base_dir, "shard_*", "sample_*.json")):
        m = re.search(r"sample_(\d{4})\.json$", p)
        if not m:
            continue
        idx = int(m.group(1))
        if idx not in out or os.path.getmtime(p) > os.path.getmtime(out[idx]):
            out[idx] = p
    return out


def run_aggregate(args):
    tag = "gtcalib" if args.calib_gt else "gen"
    base1 = os.path.join(args.eval_dir, "metrics_object_gtcalib" if args.calib_gt
                         else "metrics_object")
    base2 = os.path.join(args.eval_dir, "metrics_object3d_gtcalib" if args.calib_gt
                         else "metrics_object3d")
    s1, s2 = load_samples(base1), load_samples(base2)
    rows = []
    for idx in sorted(set(s1) | set(s2)):
        d = json.load(open(s1[idx])) if idx in s1 else {"idx": idx}
        if idx in s2:
            d3 = json.load(open(s2[idx]))
            d.update({k: d3.get(k) for k in
                      ("num_center3d_frames", "obj_center3d_mm", "obj_center3d_mm_frame0",
                       "obj_depth_err_mm", "center3d_per_frame")})
        rows.append(d)
    summary = {"num_samples": len(rows), "source": tag, "num_null": 0,
               "num_stage1_error": 0, "num_stage2_error": 0}
    for d in rows:
        if all(d.get(k) is None for k in FINAL_KEYS):
            summary["num_null"] += 1
        if d.get("error"):
            if "stage1" in str(d.get("error")):
                summary["num_stage1_error"] += 1
            else:
                summary["num_stage2_error"] += 1
    for k in FINAL_KEYS:
        vals = [d.get(k) for d in rows if d.get(k) is not None]
        summary[k] = float(np.mean(vals)) if vals else None
    summary["protocol"] = PROTOCOL

    if args.calib_gt:
        out_json = os.path.join(args.eval_dir, "metrics_object_gtcalib.json")
        out_csv = os.path.join(base1, "per_sample.csv")
    else:
        out_json = os.path.join(args.eval_dir, "metrics_object.json")
        out_csv = os.path.join(base1, "per_sample.csv")
    with open(out_csv, "w") as f:
        f.write("idx,dataset,num_frames,num_valid_frames,obj_iou,obj_iou_frame0,"
                "obj_center2d_px,obj_center3d_mm,obj_miss_rate,obj_area_ratio_med\n")
        for d in rows:
            f.write(",".join(str(d.get(c)) for c in
                             ["idx", "dataset", "num_frames", "num_valid_frames",
                              "obj_iou", "obj_iou_frame0", "obj_center2d_px",
                              "obj_center3d_mm", "obj_miss_rate", "obj_area_ratio_med"]) + "\n")
    atomic_write_json(out_json, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "protocol"},
                     ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--dataset", choices=["dexycb", "oakink2"], required=True)
    ap.add_argument("--labels_file", default=None)
    ap.add_argument("--videos_file", default=None)
    ap.add_argument("--objgt_root", default="ckpts/eval_cache/object_gt/oakink2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--calib_gt", action="store_true")
    ap.add_argument("--calib_num", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.aggregate:
        run_aggregate(args)
        return

    if args.dataset == "dexycb":
        args.labels_file = args.labels_file or "data/dexycb_val_filelist/labels.txt"
        args.videos_file = args.videos_file or "data/dexycb_val_filelist/videos.txt"
        args.labels_lines = load_lines(args.labels_file)
        args.videos_lines = load_lines(args.videos_file)

    indices = collect_indices(args.eval_dir)
    if args.calib_gt:
        indices = indices[::max(1, len(indices) // args.calib_num)][:args.calib_num]
    if args.limit:
        indices = indices[:args.limit]
    mine = indices[args.shard_idx::args.num_shards]

    base = os.path.join(args.eval_dir, "metrics_object3d_gtcalib" if args.calib_gt
                        else "metrics_object3d")
    shard_dir = os.path.join(base, f"shard_{args.shard_idx}")
    os.makedirs(shard_dir, exist_ok=True)
    done = set()
    for p in glob.glob(os.path.join(base, "shard_*", "sample_*.json")):
        m = re.search(r"sample_(\d{4})\.json$", p)
        if m:
            done.add(int(m.group(1)))
    todo = [i for i in mine if i not in done]
    print(f"[shard {args.shard_idx}/{args.num_shards}] 3d {args.dataset} "
          f"{'gt-calib' if args.calib_gt else 'gen'}: {len(mine)} 样本, 待跑 {len(todo)}",
          flush=True)

    zoe = ZoeDepthMeter(args.device)
    for idx in tqdm(todo, desc=f"s{args.shard_idx}"):
        out_json = os.path.join(shard_dir, f"sample_{idx:04d}.json")
        try:
            rec = eval_one_sample(idx, args, zoe, shard_dir)
        except Exception as exc:                  # noqa: BLE001
            rec = {"idx": idx, "obj_center3d_mm": None, "error": f"{type(exc).__name__}: {exc}"}
            print(f"[error] idx={idx}: {exc}", flush=True)
        atomic_write_json(out_json, rec)


if __name__ == "__main__":
    main()
