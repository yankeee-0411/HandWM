"""第三口径:est(gen) vs est(GT 视频) —— 估计器相对口径(MPJPE 的 mpjpe 同型)。

动机:主口径(obj_iou/obj_center*)是 Est(gen) vs 数据集 GT,含估计器固有误差;
噪声底(gtcalib)是 Est(GT视频) vs 数据集 GT。本脚本把 **Est(GT视频) 的输出视为
参照(pseudo-GT)**,与 Est(gen) 的输出直接对比 —— 两侧同估计器、同偏差,差值即
"生成视频相对 GT 视频的物体位置偏移",估计器对齐性误差被对消。

样本集:与 gtcalib 相同的等距 --calib_num 个索引(gen mask 来自全量 Stage 1,
gt mask 来自 gtcalib Stage 1,两者都存在的交集)。

计算:
  2D  est_iou   = IoU(est_gen[t], est_gt[t])            (两侧 mask 都非空的帧)
      est_c2d   = ||centroid(est_gen[t]) − centroid(est_gt[t])||  px
      分歧率     = 一侧空另一侧非空的比例(丢锁分歧)
  3D  est_c3d   = ||backproject(gen) − backproject(gt视频)|| mm
      两侧各自用 帧0 数据集GT z 做深度尺度标定(同一参照,公平),K 同为 eval 内参;
      帧0 标定本身只用条件帧,不泄露被测帧。

输出:{eval_dir}/metrics_object_estvs/[shard…]/sample_XXXX.json + --aggregate 汇总
      {eval_dir}/metrics_object_estvs.json(键带 est_ 前缀,与另两口径区分)。
运行:PAM env(ZoeDepth;HF_HUB_OFFLINE=1 HF_HOME=ckpts/eval_cache)。
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from object_metric_common import (  # noqa: E402
    N_FRAMES, MIN_EST_AREA3D_PX, PROTOCOL, atomic_write_json, collect_indices,
    dexycb_frame_indices, dexycb_grasp_ycb_id, dexycb_gt_center3d, dexycb_K_eval,
    load_lines, load_objgt_oakink2, mask_iou, mask_stats, mean_of,
    read_video_frames_cv2, unpack_masks)

KEYS = ["est_iou", "est_c2d_px", "est_c3d_mm", "est_disagree_rate"]


def eval_one(idx, args, zoe):
    base_gen = os.path.join(args.eval_dir, "metrics_object")
    base_gt = args.gt_masks_dir or os.path.join(args.eval_dir,
                                                "metrics_object_gtcalib", "masks")
    base_gt = base_gt if base_gt.endswith("masks") else os.path.join(base_gt, "masks")
    p_gen = os.path.join(base_gen, "masks", f"{idx:04d}.npz")
    p_gt = os.path.join(base_gt, f"{idx:04d}.npz")
    if not (os.path.exists(p_gen) and os.path.exists(p_gt)):
        return {"idx": idx, "error": "masks_missing"}

    def load(p):
        d = np.load(p)
        return unpack_masks(d["masks_bit"], tuple(int(v) for v in d["mask_shape"]))

    est_gen, est_gtvid = load(p_gen), load(p_gt)

    # GT(K/3D 参照,仅帧0 标定与帧有效性用)
    if args.dataset == "dexycb":
        ld = args.labels_lines[idx]
        ycb = dexycb_grasp_ycb_id(ld)
        fids = dexycb_frame_indices(args.videos_lines[idx])[:N_FRAMES]
        kdicts = [dexycb_K_eval(ld.rstrip("/").split("/")[-1])] * len(fids)
        gt3d = [dexycb_gt_center3d(ld, f, ycb) for f in fids]
    else:
        og = load_objgt_oakink2(idx, args.objgt_root)
        gt3d = list(og["gt_center3d"])
        kdicts = [{"fx": float(k[0, 0]), "fy": float(k[1, 1]), "cx": float(k[0, 2]),
                   "cy": float(k[1, 2])} for k in og["K_eval"]]

    # ---- 2D:est vs est ----
    ious, c2ds, disagree, n_both, n_one = [], [], 0, 0, 0
    for t in range(N_FRAMES):
        ag, _, _ = mask_stats(est_gen[t])
        at, _, _ = mask_stats(est_gtvid[t])
        if ag == 0 and at == 0:
            continue
        if ag == 0 or at == 0:
            disagree += 1
            n_one += 1
            continue
        n_both += 1
        ious.append(mask_iou(est_gen[t], est_gtvid[t]))
        _, gx, gy = mask_stats(est_gen[t])
        _, tx, ty = mask_stats(est_gtvid[t])
        c2ds.append(float(np.hypot(gx - tx, gy - ty)))
    denom = n_both + n_one

    # ---- 3D:两侧各自反投影(帧0 数据集GT z 标定) ----
    def centers_video(src_name, est_masks):
        frames = read_video_frames_cv2(
            os.path.join(args.eval_dir, src_name, f"{src_name}_{idx:04d}.mp4"))
        depth = zoe.depth_frames(frames[:min(frames.shape[0], N_FRAMES)])
        out = {}
        raw = {}
        for t in range(min(frames.shape[0], N_FRAMES)):
            ea, ex, ey = mask_stats(est_masks[t])
            if ea < MIN_EST_AREA3D_PX or gt3d[t] is None or not np.all(np.isfinite(gt3d[t])):
                continue
            z_raw = float(np.median(depth[t][est_masks[t]]))
            if z_raw > 0.05:
                raw[t] = (ex, ey, z_raw)
        if not raw:
            return out
        t0 = min(raw)                      # 首个有效帧(通常 0)做尺度标定
        scale = float(np.asarray(gt3d[t0])[2] / raw[t0][2])
        for t, (ex, ey, z_raw) in raw.items():
            z = z_raw * scale
            k = kdicts[min(t, len(kdicts) - 1)]
            out[t] = np.array([(ex - k["cx"]) * z / k["fx"],
                               (ey - k["cy"]) * z / k["fy"], z])
        return out

    cg = centers_video("generated", est_gen)

    # gt 侧中心跨目录缓存:同数据集各目录的 gt 视频 md5 全等、gtfull mask 为同一份拷贝,
    # ZoeDepth 结果只算一次(第一个目录写缓存,其余目录直读),~省一半 Phase D 时间。
    gt_cache = os.path.join("ckpts", "eval_cache", "object_gt", "estvs_gt_centers",
                            args.dataset, f"{idx:04d}.npz")
    ct = {}
    if os.path.exists(gt_cache):
        c = np.load(gt_cache)
        for t in range(N_FRAMES):
            if bool(c["valid"][t]):
                ct[t] = c["centers"][t]
    else:
        ct = centers_video("gt", est_gtvid)
        arr = np.zeros((N_FRAMES, 3), dtype=np.float64)
        ok = np.zeros(N_FRAMES, dtype=bool)
        for t, p in ct.items():
            arr[t], ok[t] = p, True
        os.makedirs(os.path.dirname(gt_cache), exist_ok=True)
        tmp = gt_cache + ".tmp"
        np.savez(tmp, centers=arr, valid=ok)   # .tmp.npz 再原子改名
        os.replace(tmp + ".npz", gt_cache)
    c3ds = [float(np.linalg.norm(cg[t] - ct[t]) * 1000.0)
            for t in sorted(set(cg) & set(ct))]

    return {"idx": idx, "num_frames_2d": denom, "num_both_frames": n_both,
            "est_iou": mean_of(ious), "est_c2d_px": mean_of(c2ds),
            "est_c3d_mm": mean_of(c3ds), "num_c3d_frames": len(c3ds),
            "est_disagree_rate": (float(disagree) / denom) if denom else None,
            "iou_per_frame_est": ious, "error": None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--dataset", choices=["dexycb", "oakink2"], required=True)
    ap.add_argument("--labels_file", default=None)
    ap.add_argument("--videos_file", default=None)
    ap.add_argument("--objgt_root", default="ckpts/eval_cache/object_gt/oakink2")
    ap.add_argument("--gt_masks_dir", default=None,
                    help="gt 侧 est mask 目录(默认 metrics_object_gtcalib/masks;"
                         "全量口径传 metrics_object_gtfull/masks)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--calib_num", type=int, default=200,
                    help="样本数;传 1600 即全量(等距取样退化为全集)")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    if args.aggregate:
        base = os.path.join(args.eval_dir, "metrics_object_estvs")
        by_idx = {}                      # 跨机器/跨分片并行会留重复文件:按 idx 去重(mtime 新者胜)
        for p in glob.glob(os.path.join(base, "shard_*", "sample_*.json")):
            m = re.search(r"sample_(\d{4})\.json$", p)
            if not m:
                continue
            idx = int(m.group(1))
            if idx not in by_idx or os.path.getmtime(p) > os.path.getmtime(by_idx[idx]):
                by_idx[idx] = p
        rows = []
        for p in by_idx.values():
            d = json.load(open(p))
            if not d.get("error"):
                rows.append(d)
        summary = {"num_samples": len(rows),
                   "protocol": {**PROTOCOL, "caliber": "est(gen) vs est(GT video)"}}
        for k in KEYS:
            vals = [d.get(k) for d in rows if d.get(k) is not None]
            summary[k] = float(np.mean(vals)) if vals else None
        atomic_write_json(os.path.join(args.eval_dir, "metrics_object_estvs.json"), summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "protocol"},
                         ensure_ascii=False))
        return

    if args.dataset == "dexycb":
        args.labels_lines = load_lines(args.labels_file or "data/dexycb_val_filelist/labels.txt")
        args.videos_lines = load_lines(args.videos_file or "data/dexycb_val_filelist/videos.txt")
    indices = collect_indices(args.eval_dir)
    indices = indices[::max(1, len(indices) // args.calib_num)][:args.calib_num]
    if args.limit:
        indices = indices[:args.limit]
    mine = indices[args.shard_idx::args.num_shards]

    base = os.path.join(args.eval_dir, "metrics_object_estvs", f"shard_{args.shard_idx}")
    os.makedirs(base, exist_ok=True)
    done = set()
    for p in glob.glob(os.path.join(args.eval_dir, "metrics_object_estvs", "shard_*",
                                    "sample_*.json")):
        m = re.search(r"sample_(\d{4})\.json$", p)
        if m:
            done.add(int(m.group(1)))
    todo = [i for i in mine if i not in done]
    print(f"[estvs s{args.shard_idx}/{args.num_shards}] {args.dataset}: "
          f"{len(mine)} 样本, 待跑 {len(todo)}", flush=True)

    zoe = None
    for idx in tqdm(todo, desc=f"estvs-s{args.shard_idx}"):
        rec_path = os.path.join(base, f"sample_{idx:04d}.json")
        try:
            if zoe is None:
                from evaluate_object_3d import ZoeDepthMeter
                zoe = ZoeDepthMeter(args.device)
            rec = eval_one(idx, args, zoe)
        except Exception as exc:                      # noqa: BLE001
            rec = {"idx": idx, "error": f"{type(exc).__name__}: {exc}"}
            print(f"[error] idx={idx}: {exc}", flush=True)
        atomic_write_json(rec_path, rec)
    print("[estvs] 完成")


if __name__ == "__main__":
    main()
