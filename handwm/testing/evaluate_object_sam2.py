"""Stage 1:物体 2D 指标 —— SAM2.1 视频分割(帧0 GT 框提示 + 传播) vs GT mask。

运行环境:hamer3 env(SAM2 装在此环境;无 decord,视频用 cv2 解码)。

口径(与 object_metric_common.PROTOCOL 一致):
  DexYCB  被评物体 = 被抓单体 ycb_ids[ycb_grasp_ind],GT mask = labels npz 的
          seg==ycb_id(640x480 -> 最近邻 resize 720x480);
  OakInk2 被评物体 = 帧0 手部 3D 关节最近的"被操作物体"(v2;v1 并集口径已弃用,
          gt 噪声底 IoU 仅 0.378),GT mask/3D 中心来自 Stage 0 缓存
          ckpts/eval_cache/object_gt/oakink2/{idx:04d}.npz;
  提示协议:仅帧 0 一次 GT mask 外接框(不外扩)box prompt,propagate_in_video 全程传播,
          不中途再提示;帧 0 是 I2V 条件帧,obj_iou_frame0 即估计器在该样本的分割上限。
  est mask 空(GT 有效帧)= miss:该帧 IoU 计 0,center2d 剔除,obj_miss_rate 单列。

双口径:默认跑 generated/(source=gen,全量);--calib_gt 跑规范目录的 gt/(source=gt,
  等距抽 --calib_num 个样本,产物独立目录 metrics_object_gtcalib/,即估计器噪声底;
  gt 视频跨评测目录 md5 一致,故每数据集只需在规范目录跑一次)。

输出:{eval_dir}/metrics_object[_gtcalib]/shard_{i}/sample_{XXXX}.json(原子写,存在即跳过)
      + est mask 缓存 {eval_dir}/metrics_object[_gtcalib]/masks/{idx:04d}.npz
      (packbits,供 Stage 2 ZoeDepth 反投影复用,避免重跑 SAM2)。
      --aggregate 汇总 per_sample.csv 与 metrics_object_stage1[_gtcalib].json。

多卡:--num_shards N --shard_idx i,样本 indices[i::N];--decode_threads 后台预解码线程数。
"""
import argparse
import glob
import json
import os
import re
import sys
import threading
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from object_metric_common import (  # noqa: E402
    EVAL_W, EVAL_H, N_FRAMES, PROTOCOL, atomic_write_json, collect_indices,
    dexycb_frame_indices, dexycb_grasp_ycb_id, dexycb_gt_mask_eval, load_lines,
    load_objgt_oakink2, mask_stats, pack_masks, mean_of, read_video_frames_cv2,
    center2d_frames)

SAMPLE_VERSION = 1


# ---------------- SAM2 封装(cv2 解码 shim + 逐 clip 传播) ----------------

_FRAMES_RAW = {}             # path -> (T,H,W,3) uint8 BGR(~50MB/clip);prefetch 填充
_FRAMES_LOCK = threading.Lock()


def install_cv2_loader(predictor_module):
    """把 sam2 的 load_video_frames 换成 cv2 版(hamer3 无 decord/ffmpeg 后端)。

    逐位对齐官方 load_video_frames_from_video_file:BGR->RGB、resize 到
    image_size x image_size(平方拉伸,decord width=/height= 同款)、/255、
    ImageNet mean/std 归一化;返回 (images, video_height, video_width) ——
    高宽用于把输出 logits 还原回 720x480(box 提示坐标也在该原分辨率下)。
    """
    if getattr(predictor_module, "_pam_cv2_loader", False):
        return

    def load_video_frames_cv2(video_path, image_size=1024, offload_video_to_cpu=True,
                              img_mean=(0.485, 0.456, 0.406),
                              img_std=(0.229, 0.224, 0.225), **kwargs):
        with _FRAMES_LOCK:
            frames = _FRAMES_RAW.get(video_path)
        if frames is None:
            frames = read_video_frames_cv2(video_path)
        assert frames.shape[1:3] == (EVAL_H, EVAL_W), \
            f"{video_path}: 分辨率 {frames.shape[1:3]} != {(EVAL_H, EVAL_W)}"
        h, w = frames.shape[1:3]
        sq = np.stack([cv2.resize(f[:, :, ::-1], (image_size, image_size),
                                  interpolation=cv2.INTER_LINEAR) for f in frames])
        t = torch.from_numpy(sq).permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
        std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]
        if not offload_video_to_cpu:
            device = kwargs.get("compute_device") or torch.device("cuda")
            t, mean, std = t.to(device), mean.to(device), std.to(device)
        return (t - mean) / std, h, w

    predictor_module.load_video_frames = load_video_frames_cv2
    predictor_module._pam_cv2_loader = True


def build_predictor(ckpt, cfg, device):
    from sam2.build_sam import build_sam2_video_predictor
    import sam2.sam2_video_predictor as svp
    install_cv2_loader(svp)
    return build_sam2_video_predictor(config_file=cfg, ckpt_path=ckpt, device=device)


def segment_clip(predictor, video_path, box_xyxy):
    """单 clip SAM2 传播 -> (T,H,W) bool(SAM2 输出分辨率 = 输入 720x480)。帧 0 box 提示。

    98G 显存下不开 video/state offload(帧张量仅 ~0.6GB/clip,offload 反而引入逐帧
    PCIe 往返;多 worker 共卡时每 worker 峰值 ~8-10GB,3 worker/GPU 富余)。
    """
    state = predictor.init_state(video_path=video_path, offload_video_to_cpu=False,
                                 offload_state_to_cpu=False)
    try:
        predictor.add_new_points_or_box(
            state, frame_idx=0, obj_id=1,
            box=np.asarray(box_xyxy, dtype=np.float32))
        masks = {}
        for fi, _obj_ids, logits in predictor.propagate_in_video(state):
            m = logits[0].reshape(logits[0].shape[-2], logits[0].shape[-1])
            masks[int(fi)] = (m > 0.0).cpu().numpy()   # (480,720) bool
    finally:
        predictor.reset_state(state)
    out = np.zeros((N_FRAMES, EVAL_H, EVAL_W), dtype=bool)
    for fi, m in masks.items():
        if fi < N_FRAMES and m.shape == (EVAL_H, EVAL_W):
            out[fi] = m
    return out


# ---------------- GT 提供(两数据集统一接口) ----------------

def gt_provider_dexycb(idx, args):
    labels_dir = args.labels_lines[idx]
    ycb = dexycb_grasp_ycb_id(labels_dir)
    fids = dexycb_frame_indices(args.videos_lines[idx])
    masks = np.stack([dexycb_gt_mask_eval(labels_dir, f, ycb) for f in fids[:N_FRAMES]])
    if len(fids) < N_FRAMES:                      # 理论不发生;防御
        pad = np.zeros((N_FRAMES - len(fids), EVAL_H, EVAL_W), dtype=bool)
        masks = np.concatenate([masks, pad])
    return masks


def gt_provider_oakink2(idx, args):
    return load_objgt_oakink2(idx, args.objgt_root)["masks"]


def frame0_box(gt_masks):
    ys, xs = np.nonzero(gt_masks[0])
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


# ---------------- 逐样本评测 ----------------

def eval_one_sample(predictor, idx, args, out_root):
    video_path = os.path.join(
        args.eval_dir, "gt" if args.calib_gt else "generated",
        f"{'gt' if args.calib_gt else 'generated'}_{idx:04d}.mp4")
    gt_masks = args.gt_provider(idx, args)
    box = frame0_box(gt_masks)
    if box is None:
        return {"idx": idx, "dataset": args.dataset,
                "source": "gt" if args.calib_gt else "gen",
                "num_frames": N_FRAMES, "num_valid_frames": 0,
                "obj_iou": None, "obj_iou_frame0": None, "obj_center2d_px": None,
                "obj_miss_rate": None, "obj_area_ratio_med": None,
                "iou_per_frame": [None] * N_FRAMES,
                "gt_area_per_frame": [int(mask_stats(m)[0]) for m in gt_masks],
                "est_area_per_frame": [None] * N_FRAMES,
                "frame0_box": None, "error": "frame0_gt_empty"}

    t0 = time.time()
    est_masks = segment_clip(predictor, video_path, box)
    dt = time.time() - t0

    m = center2d_frames(gt_masks, est_masks)
    valid = [i for i in range(N_FRAMES) if m["miss"][i] is not None]
    n_valid = len(valid)
    n_miss = sum(1 for i in valid if m["miss"][i])
    ratios = [m["est_area"][i] / m["gt_area"][i] for i in valid
              if m["est_area"][i] > 0 and m["gt_area"][i] > 0]
    rec = {
        "idx": idx, "dataset": args.dataset,
        "source": "gt" if args.calib_gt else "gen",
        "num_frames": N_FRAMES, "num_valid_frames": n_valid,
        "num_center2d_frames": n_valid - n_miss,
        "obj_iou": mean_of(m["iou"]),
        "obj_iou_frame0": (m["iou"][0] if m["iou"][0] is not None else None),
        "obj_center2d_px": mean_of(m["center2d_px"]),
        "obj_miss_rate": (float(n_miss) / n_valid) if n_valid else None,
        "obj_area_ratio_med": (float(np.median(ratios)) if ratios else None),
        "iou_per_frame": m["iou"],
        "gt_area_per_frame": m["gt_area"],
        "est_area_per_frame": m["est_area"],
        "frame0_box": box, "sam2_seconds": round(dt, 2), "error": None,
    }
    # est mask 缓存(Stage 2 用),仅当样本有效
    np.savez_compressed(
        os.path.join(out_root, "masks", f"{idx:04d}.npz"),
        masks_bit=pack_masks(est_masks),
        mask_shape=np.asarray(est_masks.shape, dtype=np.int64),
        source=np.array("gt" if args.calib_gt else "gen"),
        idx=np.int64(idx), version=SAMPLE_VERSION)
    return rec


# ---------------- 预取线程(cv2 解码与 GPU 重叠,有界防内存爆) ----------------

class Prefetcher:
    """cv2 预解码线程池(uint8 帧 ~50MB/clip)。有界:最多领先主循环 max_ahead 个;
    主循环每处理完一个样本 consume() 一次(驱逐该路径帧缓存 + 放行预取)。
    """

    def __init__(self, paths, n_threads, max_ahead=None):
        self.paths = list(paths)
        self.i = 0
        self.produced = 0
        self.consumed = 0
        self.max_ahead = max_ahead or 3 * max(1, n_threads)
        self.cond = threading.Condition()
        self.threads = [threading.Thread(target=self._work, daemon=True)
                        for _ in range(n_threads)]

    def _work(self):
        while True:
            with self.cond:
                while self.produced - self.consumed >= self.max_ahead and \
                        self.i < len(self.paths):
                    self.cond.wait(timeout=5.0)
                if self.i >= len(self.paths):
                    return
                path = self.paths[self.i]
                self.i += 1
            try:
                frames = read_video_frames_cv2(path)
                with _FRAMES_LOCK:
                    _FRAMES_RAW[path] = frames
                with self.cond:
                    self.produced += 1
                    self.cond.notify_all()
            except Exception as exc:              # noqa: BLE001
                print(f"[prefetch-error] {path}: {exc}", flush=True)
                with self.cond:
                    self.produced += 1            # 计数照加,避免卡住主循环
                    self.cond.notify_all()

    def consume(self, path):
        """主循环处理完该样本后调用:驱逐帧缓存 + 放行预取。"""
        with _FRAMES_LOCK:
            _FRAMES_RAW.pop(path, None)
        with self.cond:
            self.consumed += 1
            self.cond.notify_all()

    def __enter__(self):
        for t in self.threads:
            t.start()
        return self

    def __exit__(self, *a):
        with self.cond:
            self.i = len(self.paths)             # 停止领取新任务
            self.consumed = self.produced        # 放行等待中的线程
            self.cond.notify_all()
        for t in self.threads:
            t.join()


# ---------------- aggregate ----------------

def out_base(eval_dir, calib_gt, out_tag=None):
    """Stage1 输出根目录:默认 gen->metrics_object / calib_gt->metrics_object_gtcalib;
    --out_tag 显式覆盖(如 gtfull: 全量 gt 侧,与 200 样本噪声底分开)。"""
    tag = out_tag or ("gtcalib" if calib_gt else "")
    return os.path.join(eval_dir, f"metrics_object_{tag}" if tag else "metrics_object")


def run_aggregate(args):
    base = out_base(args.eval_dir, args.calib_gt, getattr(args, "out_tag", None))
    tag = args.out_tag or ("gtcalib" if args.calib_gt else "gen")
    samples = {}
    for p in glob.glob(os.path.join(base, "shard_*", "sample_*.json")):
        m = re.search(r"sample_(\d{4})\.json$", p)
        if not m:
            continue
        idx = int(m.group(1))
        if idx not in samples or os.path.getmtime(p) > os.path.getmtime(samples[idx]):
            samples[idx] = p
    keys = ["obj_iou", "obj_iou_frame0", "obj_center2d_px", "obj_miss_rate",
            "obj_area_ratio_med"]
    summary = {"num_samples": len(samples), "source": tag,
               "num_null": 0, "num_frame0_gt_empty": 0}
    rows = []
    for idx in sorted(samples):
        d = json.load(open(samples[idx]))
        if d.get("error"):
            summary["num_frame0_gt_empty"] += d["error"] == "frame0_gt_empty"
        if all(d.get(k) is None for k in keys):
            summary["num_null"] += 1
        rows.append(d)
    for k in keys:
        vals = [d.get(k) for d in rows if d.get(k) is not None]
        summary[k] = float(np.mean(vals)) if vals else None
    summary["protocol"] = PROTOCOL
    csv_path = os.path.join(base, "per_sample.csv")
    with open(csv_path, "w") as f:
        f.write("idx,dataset,num_frames,num_valid_frames,obj_iou,obj_iou_frame0,"
                "obj_center2d_px,obj_miss_rate,obj_area_ratio_med\n")
        for d in rows:
            f.write(",".join(str(d.get(c)) for c in
                             ["idx", "dataset", "num_frames", "num_valid_frames",
                              "obj_iou", "obj_iou_frame0", "obj_center2d_px",
                              "obj_miss_rate", "obj_area_ratio_med"]) + "\n")
    out_json = os.path.join(args.eval_dir, f"metrics_object_stage1_{tag}.json")
    atomic_write_json(out_json, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "protocol"},
                     ensure_ascii=False))


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--dataset", choices=["dexycb", "oakink2"], required=True)
    ap.add_argument("--labels_file", default=None)
    ap.add_argument("--videos_file", default=None)
    ap.add_argument("--objgt_root", default="ckpts/eval_cache/object_gt/oakink2")
    ap.add_argument("--sam2_ckpt", default="ckpts/eval_cache/sam2/sam2.1_hiera_large.pt")
    ap.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--calib_gt", action="store_true", help="跑 gt/ 视频噪声底")
    ap.add_argument("--calib_num", type=int, default=200)
    ap.add_argument("--out_tag", default=None,
                    help="输出目录后缀(默认 calib_gt->gtcalib;全量 gt 侧用 gtfull)")
    ap.add_argument("--decode_threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="仅前 N 样本(冒烟)")
    ap.add_argument("--vis_dir", default=None, help="冒烟可视化目录")
    args = ap.parse_args()

    if args.aggregate:
        run_aggregate(args)
        return

    if args.dataset == "dexycb":
        args.labels_file = args.labels_file or "data/dexycb_val_filelist/labels.txt"
        args.videos_file = args.videos_file or "data/dexycb_val_filelist/videos.txt"
        args.labels_lines = load_lines(args.labels_file)
        args.videos_lines = load_lines(args.videos_file)
        args.gt_provider = gt_provider_dexycb
    else:
        args.labels_lines = args.videos_lines = None
        args.gt_provider = gt_provider_oakink2

    indices = collect_indices(args.eval_dir)
    if args.calib_gt:
        indices = indices[::max(1, len(indices) // args.calib_num)][:args.calib_num]
    if args.limit:
        indices = indices[:args.limit]
    mine = indices[args.shard_idx::args.num_shards]

    base = out_base(args.eval_dir, args.calib_gt, args.out_tag)
    shard_dir = os.path.join(base, f"shard_{args.shard_idx}")
    os.makedirs(shard_dir, exist_ok=True)
    os.makedirs(os.path.join(base, "masks"), exist_ok=True)

    done = set()
    for p in glob.glob(os.path.join(base, "shard_*", "sample_*.json")):
        m = re.search(r"sample_(\d{4})\.json$", p)
        if m:
            done.add(int(m.group(1)))
    todo = [i for i in mine if i not in done]
    print(f"[shard {args.shard_idx}/{args.num_shards}] {args.dataset} "
          f"{'gt-calib' if args.calib_gt else 'gen'}: {len(mine)} 样本, 待跑 {len(todo)}",
          flush=True)

    predictor = build_predictor(args.sam2_ckpt, args.sam2_cfg, args.device)
    src = "gt" if args.calib_gt else "generated"
    paths = {i: os.path.join(args.eval_dir, src, f"{src}_{i:04d}.mp4") for i in todo}
    with Prefetcher(list(paths.values()), args.decode_threads) as prefetcher:
        for idx in tqdm(todo, desc=f"s{args.shard_idx}"):
            out_json = os.path.join(shard_dir, f"sample_{idx:04d}.json")
            try:
                rec = eval_one_sample(predictor, idx, args, base)
            except Exception as exc:              # noqa: BLE001
                rec = {"idx": idx, "dataset": args.dataset, "error": f"{type(exc).__name__}: {exc}"}
                print(f"[error] idx={idx}: {exc}", flush=True)
            atomic_write_json(out_json, rec)
            if args.vis_dir and not rec.get("error"):
                vis_sample(rec, args, base, idx)
            prefetcher.consume(paths[idx])

    print(f"[shard {args.shard_idx}] 完成", flush=True)


def vis_sample(rec, args, base, idx):
    """冒烟可视化:est mask 红 / GT mask 绿 叠加,首帧+中间帧+末帧。"""
    from object_metric_common import unpack_masks
    d = np.load(os.path.join(base, "masks", f"{idx:04d}.npz"))
    est = unpack_masks(d["masks_bit"], tuple(int(v) for v in d["mask_shape"]))
    src = "gt" if args.calib_gt else "generated"
    frames = read_video_frames_cv2(os.path.join(args.eval_dir, src, f"{src}_{idx:04d}.mp4"))
    gt_masks = args.gt_provider(idx, args)
    os.makedirs(args.vis_dir, exist_ok=True)
    for t in (0, N_FRAMES // 2, N_FRAMES - 1):
        img = frames[t].copy()
        img[gt_masks[t]] = (0, 200, 0)
        img[est[t]] = (0, 0, 255)
        cv2.imwrite(os.path.join(args.vis_dir, f"idx{idx:04d}_f{t:02d}.jpg"), img)


if __name__ == "__main__":
    main()
