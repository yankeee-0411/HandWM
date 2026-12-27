"""DexYCB/OakInk2 手部局部评测 v2:GT joint_2d 定 200x200 窗,帧级 LPIPS / SSIM / PSNR。

v2(2026-11-09)在 11-07 修复版(normalize=True)基础上重写流水线,指标语义不变:
  - LPIPS(alex)+ normalize=True、SSIM(pytorch_msssim, data_range=1.0, size_average=False)、
    PSNR([0,1] float 均方),全部逐帧计算后按样本取均值 —— 与旧版逐位同口径。
  - 高吞吐设计(与 evaluate_fid_dexycb_hand.py v2 同模式):
      * 窗口坐标走预计算缓存 ckpts/eval_cache/windows/{ds}_val_filelist_crop{N}.npz,
        不再每样本打开 49 个 labels npz(PFS 延迟 ~0.2s/样本);
      * producer 线程池并行解码(gen/gt 重叠、样本乱序);
      * 跨样本凑批:单样本仅 ~40 有效帧,攒满 --frames_per_forward 帧再一次性
        计算 LPIPS/SSIM/PSNR,GPU kernel 满宽;
      * per-sample JSON 原子写(存在即跳过,断点续跑,粒度与旧版一致)。
  - 公共函数(collect_indices/load_video/load_pair/load_lines/hand_windows/crop_pair)
    签名不变,供 evaluate_fid_dexycb_hand / NR-IQA / 可视化等脚本继续 import。

输入:eval_dir 下 generated/generated_XXXX.mp4 与 gt/gt_XXXX.mp4(交集),窗口用
GT joint_2d(出视野帧跳过,全部无效则该样本指标记 null)。
输出:每样本 {eval_dir}/metrics_hand/shard_{i}/sample_{XXXX}.json;
     --aggregate 汇总为 {eval_dir}/metrics_hand/per_sample.csv 与 metrics_hand.json。

多卡:--num_shards N --shard_idx i,样本 indices[i::N]。
启动器: scripts/dexycb/run_eval_dexycb_val_hand.sh
"""
import argparse
import glob
import json
import os
import queue
import sys
import threading
import time

import numpy as np
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))

from decord import VideoReader
from tqdm import tqdm


# ---------------- 公共函数(签名不变,其他脚本 import) ----------------

def collect_indices(eval_dir):
    """generated 与 gt 的交集索引(升序)。"""
    import re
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


def load_video(path, expected_res=None):
    """读视频为 (T,H,W,3) uint8;与 expected_res=(H,W) 不符时报错(不做重采样兜底)。"""
    vr = VideoReader(path)
    frames = vr.get_batch(list(range(len(vr)))).asnumpy()
    if expected_res is not None and frames.shape[1:3] != expected_res:
        raise ValueError(f"{path}: 分辨率 {frames.shape[1:3]} != 期望 {expected_res}")
    return frames


def load_pair(eval_dir, idx):
    """读 gen/gt 一对视频,帧数取 min 对齐。返回 (T,H,W,3) uint8 x2。"""
    gen = load_video(os.path.join(eval_dir, "generated", f"generated_{idx:04d}.mp4"))
    gt = load_video(os.path.join(eval_dir, "gt", f"gt_{idx:04d}.mp4"))
    if gen.shape[1:3] != gt.shape[1:3]:
        raise ValueError(f"sample {idx}: gen/gt 分辨率不一致 {gen.shape} vs {gt.shape}")
    t = min(gen.shape[0], gt.shape[0])
    if gen.shape[0] != gt.shape[0]:
        print(f"[warn] sample {idx}: 帧数 gen={gen.shape[0]} gt={gt.shape[0]},取前 {t} 帧", flush=True)
    return gen[:t], gt[:t]


def load_lines(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def hand_windows(idx, num_frames, crop_size, labels_lines, videos_lines):
    """逐帧 GT 手部中心 -> 窗口左上角(旧接口,供其他脚本复用;v2 主流程用缓存)。

    返回长度 num_frames 的列表,有效帧为 (x0, y0)(eval 帧坐标系 720x480),
    无效帧(joint_2d 全 -1,手出视野)为 None。窗口边界裁剪到图内。
    """
    h, w = 480, 720
    video_n = len(VideoReader(videos_lines[idx]))  # 原视频帧数,与 dataset.py 一致
    frame_indices = list(range(0, video_n, video_n // 49))[:49]
    labels_dir = labels_lines[idx]
    windows = []
    for t in range(num_frames):
        if t >= len(frame_indices):
            windows.append(None)
            continue
        label = np.load(os.path.join(labels_dir, f"labels_{frame_indices[t]:06d}.npz"))
        j2d = label["joint_2d"][0]  # (21,2) 640x480 坐标,-1 为出视野
        valid = j2d[j2d[:, 0] >= 0]
        if len(valid) == 0:
            windows.append(None)
            continue
        cx = valid[:, 0].mean() * w / 640.0
        cy = valid[:, 1].mean() * h / 480.0
        x0 = int(np.clip(round(cx - crop_size / 2), 0, w - crop_size))
        y0 = int(np.clip(round(cy - crop_size / 2), 0, h - crop_size))
        windows.append((x0, y0))
    return windows


def crop_pair(gen, gt, windows):
    """gen/gt 同一窗口裁剪,只留有效帧。返回 (T_valid,H',W',3) x2;零有效帧返回 (None, None)。"""
    keep = [t for t, win in enumerate(windows) if win is not None]
    if not keep:
        return None, None
    crops_g, crops_r = [], []
    for t in keep:
        x0, y0 = windows[t]
        crops_g.append(gen[t, y0:y0 + 200, x0:x0 + 200])
        crops_r.append(gt[t, y0:y0 + 200, x0:x0 + 200])
    return np.stack(crops_g), np.stack(crops_r)


# ---------------- 窗口缓存(与 evaluate_fid_dexycb_hand.py 同规则) ----------------

def windows_cache_path(labels_file, crop_size):
    # data/ 数据区只读(root 属主),缓存放 ckpts/eval_cache/windows/
    ds = os.path.basename(os.path.dirname(os.path.abspath(labels_file)))
    return os.path.join("ckpts", "eval_cache", "windows", f"{ds}_crop{crop_size}.npz")


def load_windows_cache(labels_file, crop_size):
    p = windows_cache_path(labels_file, crop_size)
    if not os.path.exists(p):
        return None
    d = np.load(p)
    if int(d["crop_size"]) != crop_size or str(d["labels_file"]) != labels_file:
        print(f"[warn] 窗口缓存口径不符,忽略: {p}", flush=True)
        return None
    return d["windows"]


def windows_from_cache(idx, num_frames, cache_arr):
    """缓存数组 (N,49,2) int16(-1=无效)-> 与 hand_windows 同格式的列表。"""
    row = cache_arr[idx]
    return [None if (t >= row.shape[0] or row[t, 0] < 0) else (int(row[t, 0]), int(row[t, 1]))
            for t in range(num_frames)]


# ---------------- v2 高吞吐分片主流程 ----------------

def _prep_one(eval_dir, idx, crop_size, cache):
    """单样本 CPU 侧:解码 gen/gt -> 缓存窗口 -> 裁剪。
    返回 (idx, num_frames, g, r);零有效帧 g/r 为 None。"""
    gen, gt = load_pair(eval_dir, idx)
    windows = windows_from_cache(idx, gen.shape[0], cache)
    keep = [t for t, w in enumerate(windows) if w is not None]
    if not keep:
        return idx, gen.shape[0], None, None
    g = np.stack([gen[t, windows[t][1]:windows[t][1] + crop_size,
                        windows[t][0]:windows[t][0] + crop_size] for t in keep])
    r = np.stack([gt[t, windows[t][1]:windows[t][1] + crop_size,
                        windows[t][0]:windows[t][0] + crop_size] for t in keep])
    return idx, gen.shape[0], g, r


def _batch_metrics(g_batch, r_batch, metrics, lpips_model, device):
    """一批帧(跨样本凑的)的逐帧 LPIPS/SSIM/PSNR。输入 uint8 (B,H,W,3)。
    语义与旧 compute_frame_metrics 完全一致(仅批大小不同;三者均为逐帧独立)。"""
    g = torch.from_numpy(g_batch).permute(0, 3, 1, 2).contiguous().pin_memory().to(device, non_blocking=True).float() / 255.0
    r = torch.from_numpy(r_batch).permute(0, 3, 1, 2).contiguous().pin_memory().to(device, non_blocking=True).float() / 255.0
    out = {}
    if "psnr" in metrics:
        mse = ((g - r) ** 2).mean(dim=(1, 2, 3))
        out["psnr"] = (-10.0 * torch.log10(mse)).cpu().tolist()
    if "ssim" in metrics:
        from pytorch_msssim import ssim
        out["ssim"] = ssim(g, r, data_range=1.0, size_average=False).cpu().tolist()
    if "lpips" in metrics:
        d = lpips_model(g, r, normalize=True)  # [0,1] -> 库内映射 [-1,1],官方口径
        out["lpips"] = d.flatten().cpu().tolist()
    return out


def run_shard(args):
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    for m in metrics:
        assert m in ("lpips", "ssim", "psnr"), f"未知指标 {m}(手部局部口径仅支持这三项)"

    cache = load_windows_cache(args.labels_file, args.crop_size)
    if cache is None:
        print(f"[error] 窗口缓存不存在({windows_cache_path(args.labels_file, args.crop_size)});\n"
              f"先运行: python testing/evaluate_fid_dexycb_hand.py --prebuild_windows "
              f"--labels_file {args.labels_file} --videos_file {args.videos_file}", flush=True)
        sys.exit(1)

    indices = collect_indices(args.eval_dir)[args.shard_idx::args.num_shards]
    out_dir = os.path.join(args.eval_dir, "metrics_hand", f"shard_{args.shard_idx}")
    os.makedirs(out_dir, exist_ok=True)
    # v2 管线标记:启动器据此区分 v2 结果与旧 bug 管线结果(后者先挪档再重跑)
    marker = os.path.join(args.eval_dir, "metrics_hand", ".pipeline_v2")
    if not os.path.exists(marker):
        with open(marker, "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    todo = [i for i in indices
            if not os.path.exists(os.path.join(out_dir, f"sample_{i:04d}.json"))]
    print(f"shard {args.shard_idx}/{args.num_shards}: {len(indices)} 样本,待跑 {len(todo)}", flush=True)
    if not todo:
        print(f"shard {args.shard_idx} 全部完成", flush=True)
        return

    lpips_model = None
    if "lpips" in metrics:
        import lpips as lpips_lib
        lpips_model = lpips_lib.LPIPS(net="alex").to(device).eval()

    # producer:线程池解码 + 裁剪(乱序产出)
    q = queue.Queue(maxsize=args.prefetch)
    stop = threading.Event()

    def guarded(idx):
        if stop.is_set():
            return ("stop",) + (idx, 0, None, None)
        try:
            return ("ok",) + _prep_one(args.eval_dir, idx, args.crop_size, cache)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] sample {idx} 失败: {e}", flush=True)
            return ("fail", idx, 0, None, None)

    def producer():
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=args.decode_threads) as pool:
            futs = {pool.submit(guarded, i): i for i in todo}
            for fut in as_completed(futs):
                if stop.is_set():
                    return
                res = fut.result()
                if res[0] == "stop":
                    continue
                q.put(res[1:])
        q.put(None)

    th = threading.Thread(target=producer, daemon=True)
    th.start()

    # consumer:跨样本凑批 -> 逐帧指标 -> 按样本聚合,样本收齐立刻原子写 JSON(断点粒度=样本)
    acc = {}        # idx -> {metric: [逐帧值]}
    expect = {}     # idx -> (num_frames, n_valid) 或 None(已落盘)
    n_frames = 0
    t0 = time.time()
    pend_g, pend_r, pend_meta = [], [], []   # meta: [(idx, 该批中此样本帧数)]
    pend_cnt = 0

    def write_sample(idx):
        nf, nv = expect[idx]
        result = {"idx": idx, "num_frames": int(nf), "num_valid_frames": int(nv)}
        result.update({m: float(np.mean(acc[idx][m])) for m in metrics})
        tmp = os.path.join(out_dir, f"sample_{idx:04d}.json.tmp")
        with open(tmp, "w") as f:
            json.dump(result, f)
        os.replace(tmp, os.path.join(out_dir, f"sample_{idx:04d}.json"))
        del acc[idx]
        expect[idx] = None

    def flush():
        nonlocal n_frames, pend_cnt
        if not pend_meta:
            return
        res = _batch_metrics(np.concatenate(pend_g), np.concatenate(pend_r),
                             metrics, lpips_model, device)
        b = 0
        for idx, k in pend_meta:
            for m in metrics:
                acc[idx][m].extend(res[m][b:b + k])
            b += k
        pend_g.clear(); pend_r.clear(); pend_meta.clear()
        pend_cnt = 0
        # 收齐的样本立刻落盘
        for idx in [i for i in expect if expect[i] is not None and len(acc[i][metrics[0]]) >= expect[i][1]]:
            write_sample(idx)

    while True:
        try:
            item = q.get(timeout=300)
        except queue.Empty:
            if not th.is_alive():
                print("[error] producer 已退出且队列空,提前终止(已完成样本均已落盘)", flush=True)
                break
            continue
        if item is None:
            break
        idx, nf, g_, r_ = item
        if g_ is None:
            result = {"idx": idx, "num_frames": int(nf), "num_valid_frames": 0,
                      **{m: None for m in metrics}}
            tmp = os.path.join(out_dir, f"sample_{idx:04d}.json.tmp")
            with open(tmp, "w") as f:
                json.dump(result, f)
            os.replace(tmp, os.path.join(out_dir, f"sample_{idx:04d}.json"))
            continue
        acc[idx] = {m: [] for m in metrics}
        expect[idx] = (nf, g_.shape[0])
        pend_g.append(g_)
        pend_r.append(r_)
        pend_meta.append((idx, g_.shape[0]))
        pend_cnt += g_.shape[0]
        n_frames += g_.shape[0]
        if pend_cnt >= args.frames_per_forward:
            flush()
    flush()
    stop.set()
    print(f"shard {args.shard_idx} 完成: {len(todo)} 样本,{n_frames} 帧,"
          f"{time.time()-t0:.0f}s -> {out_dir}", flush=True)


def run_aggregate(args):
    """汇总所有 shard 的 per-sample JSON -> metrics_hand/per_sample.csv + metrics_hand.json。
    同一 idx 出现在多个 shard(历史上换过 num_shards)时取后者并去重。"""
    by_idx = {}
    for p in sorted(glob.glob(os.path.join(args.eval_dir, "metrics_hand", "shard_*", "sample_*.json"))):
        with open(p) as f:
            s = json.load(f)
        by_idx[s["idx"]] = s  # 排序后取最新
    samples = [by_idx[i] for i in sorted(by_idx)]
    if not samples:
        print(f"[error] {args.eval_dir}/metrics_hand/ 下无 per-sample 结果,先跑分片评测")
        sys.exit(1)
    keys = ["lpips", "ssim", "psnr"]
    csv_path = os.path.join(args.eval_dir, "metrics_hand", "per_sample.csv")
    with open(csv_path, "w") as f:
        f.write("idx,num_frames,num_valid_frames," + ",".join(keys) + "\n")
        for s in samples:
            f.write(f"{s['idx']},{s.get('num_frames','')},{s.get('num_valid_frames','')}," +
                    ",".join(f"{s.get(k, '')}" for k in keys) + "\n")
    summary_path = os.path.join(args.eval_dir, "metrics_hand.json")
    summary = {"num_samples": len(samples)}
    for k in keys:
        vals = [s[k] for s in samples if s.get(k) is not None]
        summary[k] = float(np.mean(vals)) if vals else None
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"汇总 {len(samples)} 样本 -> {summary_path}")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="手部局部评测 v2: 200x200 crop LPIPS/SSIM/PSNR "
                                                 "(窗口缓存+解码线程池+跨样本凑批,断点续跑)")
    parser.add_argument("--eval_dir", type=str, required=True, help="含 generated/ gt/ 的目录")
    parser.add_argument("--metrics", type=str, default="lpips,ssim,psnr")
    parser.add_argument("--crop_size", type=int, default=200)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--batch_frames", type=int, default=8,
                        help="兼容旧参数(已被 --frames_per_forward 取代)")
    parser.add_argument("--frames_per_forward", type=int, default=256, help="跨样本凑批帧数")
    parser.add_argument("--prefetch", type=int, default=4, help="预取队列深度(样本数)")
    parser.add_argument("--decode_threads", type=int, default=3, help="每 worker 解码线程数")
    parser.add_argument("--labels_file", type=str, default="data/dexycb_val_filelist/labels.txt",
                        help="每行一个 labels 目录,行号=样本索引(仅用于定位窗口缓存)")
    parser.add_argument("--videos_file", type=str, default="data/dexycb_val_filelist/videos.txt",
                        help="每行一个原视频路径,行号=样本索引(缓存口径校验)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--aggregate", action="store_true", help="汇总 per-sample JSON 出 CSV+summary")
    args = parser.parse_args()

    if args.aggregate:
        run_aggregate(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
