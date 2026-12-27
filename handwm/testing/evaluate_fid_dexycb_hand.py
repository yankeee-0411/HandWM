"""手部局部 FID —— 标准口径重写版(pytorch_fid InceptionV3,2026-11-09)。

旧版(2026-09)问题:用 torchvision ImageNet 权重(inception_v3_google-0cc3c7bd.pth)
+ fc=Identity 取 pool 特征,与标准 FID(pytorch_fid / clean-fid / TF-FID)的
TF-ported pt_inception-2015-12-05-6726825d.pth(1008 类 + FIDInceptionA/C/E 结构
patch)数值体系不同,旧 fid_hand 与文献不可比;且给 torchvision 权重喂 [-1,1]
与其官方 ImageNet mean/std 口径不匹配。本版特征器/预处理/FID 公式逐位对齐
pytorch_fid 0.3.0,数值可与任何标准实现互验。

手部 crop 口径不变:与 evaluate_metrics_dexycb_hand.py 完全同源(GT joint_2d 定
200x200 窗、gen/gt 同窗、出视野帧跳过),直接 import 其函数。

高 GPU 利用率设计(集群"低利用率回收"对策):
  - 分片多进程:--num_shards/--shard_idx,样本 indices[i::N];
  - 每进程后台预取线程解码视频(producer-consumer,GPU 循环只做 resize+forward);
  - 大 batch(默认 192)+ cudnn.benchmark + pin_memory;
  - 每分片流式 float64 统计(sum + 外积和,同 cdfvd FeatureStats),每 --ckpt_every
    个样本原子写 stats.npz,断点续跑(集群静默杀不丢进度);
  - OOM 自动降 batch 重试。
  多卡启动:每卡起若干 --shard_idx 进程,最后 --aggregate。

输出:
  shard 阶段:  {eval_dir}/metrics_fid_hand/shard_{i}/stats.npz
  --aggregate: 合并各分片 -> {eval_dir}/metrics_fid_hand.json(含协议指纹),
               并更新 {eval_dir}/metrics.json:fid_hand=新值,旧值保留为
               fid_hand_old_torchvision(若存在),附 fid_hand_protocol。
  --self_test: 用 gt 同时充当两侧算 FID(gt,gt),应≈0(数值自检)。

用法:
  # 单进程全量
  python testing/evaluate_fid_dexycb_hand.py --eval_dir eval_res/xxx \
      --labels_file data/dexycb_val_filelist/labels.txt \
      --videos_file data/dexycb_val_filelist/videos.txt
  # OakInk2 目录换 oakink2_val_filelist。
  # 权重:--ckpt 缺省 ckpts/eval_cache/pytorch_fid/pt_inception-2015-12-05-6726825d.pth

InceptionV3 结构 patch 类复制自 mseitzer/pytorch-fid(Apache-2.0)。
"""
import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))

from testing.evaluate_metrics_dexycb_hand import (collect_indices, hand_windows,
                                                  load_lines, load_pair)

DEFAULT_CKPT = "ckpts/eval_cache/pytorch_fid/pt_inception-2015-12-05-6726825d.pth"


# ---------------- 标准 FID InceptionV3(pytorch_fid 同款) ----------------
# TF-ported 权重 + 三处结构 patch:avg-pool 不计 padding 零、Mixed_7c pool 分支用 max-pool。
# patch 方式:仅替换 forward(MethodType),模块参数原位保留,与 pytorch_fid 的
# FIDInceptionA/C/E_1/E_2 子类语义一致。


def _fwd_A(self, x):
    b1 = self.branch1x1(x)
    b2 = self.branch5x5_2(self.branch5x5_1(x))
    b3 = self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x)))
    bp = self.branch_pool(F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False))
    return torch.cat([b1, b2, b3, bp], 1)


def _fwd_C(self, x):
    b1 = self.branch1x1(x)
    b2 = self.branch7x7_3(self.branch7x7_2(self.branch7x7_1(x)))
    b3 = self.branch7x7dbl_5(self.branch7x7dbl_4(self.branch7x7dbl_3(
        self.branch7x7dbl_2(self.branch7x7dbl_1(x)))))
    bp = self.branch_pool(F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False))
    return torch.cat([b1, b2, b3, bp], 1)


def _fwd_E1(self, x):
    b1 = self.branch1x1(x)
    b3x3 = self.branch3x3_1(x)
    b2 = torch.cat([self.branch3x3_2a(b3x3), self.branch3x3_2b(b3x3)], 1)
    b3x3d = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
    b3 = torch.cat([self.branch3x3dbl_3a(b3x3d), self.branch3x3dbl_3b(b3x3d)], 1)
    bp = self.branch_pool(F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False))
    return torch.cat([b1, b2, b3, bp], 1)


def _fwd_E2(self, x):
    b1 = self.branch1x1(x)
    b3x3 = self.branch3x3_1(x)
    b2 = torch.cat([self.branch3x3_2a(b3x3), self.branch3x3_2b(b3x3)], 1)
    b3x3d = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
    b3 = torch.cat([self.branch3x3dbl_3a(b3x3d), self.branch3x3dbl_3b(b3x3d)], 1)
    # FID 版此分支用 max-pool(pytorch_fid 注明为该实现的原始行为)
    bp = self.branch_pool(F.max_pool2d(x, 3, stride=1, padding=1))
    return torch.cat([b1, b2, b3, bp], 1)


def _patch_inception(inception):
    import types
    for name, fwd in [("Mixed_5b", _fwd_A), ("Mixed_5c", _fwd_A), ("Mixed_5d", _fwd_A),
                      ("Mixed_6b", _fwd_C), ("Mixed_6c", _fwd_C), ("Mixed_6d", _fwd_C),
                      ("Mixed_6e", _fwd_C), ("Mixed_7b", _fwd_E1), ("Mixed_7c", _fwd_E2)]:
        setattr(getattr(inception, name), "forward", types.MethodType(fwd, getattr(inception, name)))
    return inception


class FIDInceptionFeatures(nn.Module):
    """输入 (B,3,H,W) float [0,1];输出 (B,2048) pool 特征。前向与 pytorch_fid
    InceptionV3(resize_input=True, normalize_input=True, block3) 逐位一致:
    bilinear 299x299 (align_corners=False) -> 2x-1 -> Mixed 链 -> 全局平均池化。"""

    def __init__(self, ckpt, device):
        super().__init__()
        from torchvision.models import inception_v3
        if not ckpt or not os.path.exists(ckpt):
            raise FileNotFoundError(
                f"标准 FID 权重不存在: {ckpt}\n"
                f"下载: https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/"
                f"pt_inception-2015-12-05-6726825d.pth -> {DEFAULT_CKPT}")
        model = inception_v3(num_classes=1008, aux_logits=False, weights=None, init_weights=False)
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state)
        model = _patch_inception(model)
        self.net = nn.Sequential(
            model.Conv2d_1a_3x3, model.Conv2d_2a_3x3, model.Conv2d_2b_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            model.Conv2d_3b_1x1, model.Conv2d_4a_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            model.Mixed_5b, model.Mixed_5c, model.Mixed_5d,
            model.Mixed_6a, model.Mixed_6b, model.Mixed_6c, model.Mixed_6d, model.Mixed_6e,
            model.Mixed_7a, model.Mixed_7b, model.Mixed_7c,
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
        )
        self.to(device).eval()

    def forward(self, x):  # x: (B,3,H,W) in [0,1]
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = 2.0 * x - 1.0
        return self.net(x).flatten(1)


# ---------------- 流式统计 ----------------

class OnlineStats:
    """float64 sum / 外积和流式累积;mean_cov 同 cdfvd FeatureStats.get_mean_cov。"""

    def __init__(self, dim=2048):
        self.n = 0
        self.s = np.zeros(dim, dtype=np.float64)
        self.op = np.zeros((dim, dim), dtype=np.float64)

    def append(self, x):
        x = x.astype(np.float64)
        self.n += x.shape[0]
        self.s += x.sum(axis=0)
        self.op += x.T @ x

    def merge(self, other):
        self.n += other.n
        self.s += other.s
        self.op += other.op

    def mean_cov(self):
        mu = self.s / self.n
        cov = self.op / self.n - np.outer(mu, mu)
        return mu, cov


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """pytorch_fid calculate_frechet_distance 同款(含 eps 偏移与复数处理)。"""
    import scipy.linalg
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean, _ = scipy.linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = scipy.linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


# ---------------- 窗口缓存(消除每样本 49 次 labels npz 打开) ----------------

def windows_cache_path(labels_file, videos_file, crop_size):
    # data/ 数据区只读(root 属主),缓存放 ckpts/eval_cache/windows/(按数据集名区分)
    ds = os.path.basename(os.path.dirname(os.path.abspath(labels_file)))
    return os.path.join("ckpts", "eval_cache", "windows", f"{ds}_crop{crop_size}.npz")


def load_windows_cache(labels_file, videos_file, crop_size):
    """读窗口缓存;不存在或口径不符返回 None。缓存存 (N,49,2) int16,-1=无效帧。"""
    p = windows_cache_path(labels_file, videos_file, crop_size)
    if not os.path.exists(p):
        return None
    d = np.load(p)
    if (str(d["labels_file"]) != labels_file or str(d["videos_file"]) != videos_file
            or int(d["crop_size"]) != crop_size):
        print(f"[warn] 窗口缓存口径不符,忽略: {p}", flush=True)
        return None
    return d["windows"]


def prebuild_windows(args):
    """一次性预计算全部窗口坐标(线程池并发读 labels npz),原子落盘。
    之后的 FID 运行不再打开任何 labels npz / 源视频。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from decord import VideoReader
    labels_lines = load_lines(args.labels_file)
    videos_lines = load_lines(args.videos_file)
    n = len(labels_lines)
    out = np.full((n, 49, 2), -1, dtype=np.int16)

    def one(idx):
        n_src = len(VideoReader(videos_lines[idx], num_threads=1))
        wins = _windows_fast(idx, 49, args.crop_size, labels_lines, n_src)
        arr = np.full((49, 2), -1, dtype=np.int16)
        for t, w in enumerate(wins):
            if w is not None:
                arr[t] = w
        return idx, arr

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.prebuild_threads) as pool:
        futs = {pool.submit(one, i): i for i in range(n)}
        done = 0
        for f in as_completed(futs):
            idx, arr = f.result()
            out[idx] = arr
            done += 1
            if done % 200 == 0:
                print(f"  windows {done}/{n} ({time.time()-t0:.0f}s)", flush=True)
    p = windows_cache_path(args.labels_file, args.videos_file, args.crop_size)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f".tmp.{os.getpid()}.npz"
    np.savez(tmp, windows=out, crop_size=args.crop_size,
             labels_file=np.array(args.labels_file), videos_file=np.array(args.videos_file))
    os.replace(tmp, p)
    valid = float((out[..., 0] >= 0).mean())
    print(f"窗口缓存完成: {p}  样本={n} 有效帧占比={valid:.3f}  耗时 {time.time()-t0:.0f}s", flush=True)


# ---------------- 分片主流程 ----------------

def crop_pair_sz(gen, gt, windows, crop_size):
    """同 evaluate_metrics_dexycb_hand.crop_pair,但 crop_size 可参数化。"""
    keep = [t for t, w in enumerate(windows) if w is not None]
    if not keep:
        return None, None
    g = np.stack([gen[t, windows[t][1]:windows[t][1] + crop_size,
                       windows[t][0]:windows[t][0] + crop_size] for t in keep])
    r = np.stack([gt[t, windows[t][1]:windows[t][1] + crop_size,
                       windows[t][0]:windows[t][0] + crop_size] for t in keep])
    return g, r


class StatsStore:
    """分片统计的断点续跑存取(npz 原子写)。"""

    def __init__(self, path):
        self.path = path
        self.done = set()
        self.gen = OnlineStats()
        self.gt = OnlineStats()
        if os.path.exists(path):
            d = np.load(path)
            self.done = set(int(i) for i in d["indices"])
            self.gen.n, self.gen.s, self.gen.op = int(d["n_gen"]), d["sum_gen"], d["op_gen"]
            self.gt.n, self.gt.s, self.gt.op = int(d["n_gt"]), d["sum_gt"], d["op_gt"]
            print(f"[resume] {path}: {len(self.done)} 样本已完成,继续")

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp.npz"
        np.savez(tmp, indices=np.array(sorted(self.done), dtype=np.int64),
                 n_gen=self.gen.n, sum_gen=self.gen.s, op_gen=self.gen.op,
                 n_gt=self.gt.n, sum_gt=self.gt.s, op_gt=self.gt.op)
        os.replace(tmp, self.path)


def _windows_from_cache(idx, num_frames, cache_arr, crop_size):
    """缓存数组 (N,49,2) int16(-1=无效)-> 与 hand_windows 同格式的列表。"""
    row = cache_arr[idx]
    wins = []
    for t in range(num_frames):
        if t >= row.shape[0] or row[t, 0] < 0:
            wins.append(None)
        else:
            wins.append((int(row[t, 0]), int(row[t, 1])))
    return wins


def _prep_one(eval_dir, idx, args, windows_cache):
    """单样本 CPU 侧准备:解码 gen/gt -> 查缓存窗口 -> 裁剪。返回 (g, r) 或 (None, None)。
    窗口走预计算缓存,不再打开 labels npz / 源视频(每样本省 ~0.2s PFS 元数据延迟)。"""
    gen, gt = load_pair(eval_dir, idx)
    windows = _windows_from_cache(idx, gen.shape[0], windows_cache, args.crop_size)
    return crop_pair_sz(gen, gt, windows, args.crop_size)


def producer(eval_dir, indices, args, windows_cache, q, stop):
    """后台线程:线程池并行做 CPU 侧准备(视频解码 IO 重叠,样本乱序),
    产出 (idx, crops_gen, crops_gt)。统计与顺序无关,乱序安全。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def guarded(idx):
        if stop.is_set():
            return ("stop", idx, None, None)
        try:
            g, r = _prep_one(eval_dir, idx, args, windows_cache)
            return ("ok", idx, g, r)
        except Exception as e:  # noqa: BLE001 单样本失败不拖垮分片
            print(f"[warn] sample {idx} 失败: {e}", flush=True)
            return ("fail", idx, None, None)

    with ThreadPoolExecutor(max_workers=args.decode_threads) as pool:
        futs = {pool.submit(guarded, i): i for i in indices}
        for fut in as_completed(futs):
            if stop.is_set():
                return
            tag, idx, g, r = fut.result()
            if tag == "stop":
                continue
            q.put((idx, g, r))
    q.put(None)


def _windows_fast(idx, num_frames, crop_size, labels_lines, video_n):
    """与 evaluate_metrics_dexycb_hand.hand_windows 完全同口径(帧数由调用方给出)。"""
    w, h = 720, 480
    frame_indices = list(range(0, video_n, video_n // 49))[:49]
    labels_dir = labels_lines[idx]
    windows = []
    for t in range(num_frames):
        if t >= len(frame_indices):
            windows.append(None)
            continue
        label = np.load(os.path.join(labels_dir, f"labels_{frame_indices[t]:06d}.npz"))
        j2d = label["joint_2d"][0]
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


def _global_done(eval_dir, out_name):
    """所有分片 npz 里已完成的样本全集(跨 num_shards 变更的断点判重,
    防止换分片数续跑时同一样本被两个分片重复计入统计)。"""
    import glob
    done = set()
    for p in glob.glob(os.path.join(eval_dir, out_name, "shard_*", "stats.npz")):
        try:
            done |= set(int(i) for i in np.load(p)["indices"])
        except Exception as e:  # noqa: BLE001 损坏的 npz 忽略(会被重跑覆盖)
            print(f"[warn] 忽略损坏断点 {p}: {e}", flush=True)
    return done


def run_shard(args):
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    indices_all = collect_indices(args.eval_dir)
    if args.max_samples > 0:
        indices_all = indices_all[:args.max_samples]
    indices = indices_all[args.shard_idx::args.num_shards]
    out_dir = os.path.join(args.eval_dir, args.out_name, f"shard_{args.shard_idx}")
    os.makedirs(out_dir, exist_ok=True)
    store = StatsStore(os.path.join(out_dir, "stats.npz"))
    done_g = _global_done(args.eval_dir, args.out_name)
    todo = [i for i in indices if i not in done_g]
    print(f"shard {args.shard_idx}/{args.num_shards}: {len(indices)} 样本,"
          f"已完成 {len(store.done)},待跑 {len(todo)}", flush=True)
    if not todo:
        print(f"shard {args.shard_idx} 全部完成", flush=True)
        return

    labels_lines = load_lines(args.labels_file)
    videos_lines = load_lines(args.videos_file)
    windows_cache = load_windows_cache(args.labels_file, args.videos_file, args.crop_size)
    if windows_cache is None:
        print("[error] 窗口缓存不存在,先运行 --prebuild_windows(或由 run_all.sh 预构建)", flush=True)
        sys.exit(1)
    model = FIDInceptionFeatures(args.ckpt, device)

    q = queue.Queue(maxsize=args.prefetch)
    stop = threading.Event()
    th = threading.Thread(target=producer, args=(args.eval_dir, todo, args,
                                                  windows_cache, q, stop), daemon=True)
    th.start()

    batch_fp = args.frames_per_forward
    n_since_ckpt = 0
    # 跨样本凑批:每样本仅 ~40 张 crop,单样本喂不满 batch;攒满 batch_fp 张再前向,
    # GPU 每次 kernel 都是满宽(利用率关键)。stats 覆盖不变式:pending 在存断点前清空。
    pend = {"g": ([], 0), "r": ([], 0)}

    def flush(side):
        arrs, cnt = pend[side]
        if cnt == 0:
            return
        feats = _forward_batches(model, np.concatenate(arrs), batch_fp, device)
        (store.gen if side == "g" else store.gt).append(feats)
        pend[side] = ([], 0)

    while True:
        try:
            item = q.get(timeout=300)
        except queue.Empty:
            if not th.is_alive():
                print("[error] producer 已退出且队列空,提前终止(已完成部分已存断点)", flush=True)
                break
            continue
        if item is None:
            break
        idx, g, r = item
        if args.self_test:
            g = r  # gt 两侧互比,校验 FID(X,X)≈0
        if g is not None:
            for side, crops in (("g", g), ("r", r)):
                arrs, cnt = pend[side]
                arrs.append(crops)
                pend[side] = (arrs, cnt + crops.shape[0])
                if pend[side][1] >= batch_fp:
                    flush(side)
        store.done.add(idx)
        n_since_ckpt += 1
        if n_since_ckpt >= args.ckpt_every:
            flush("g")
            flush("r")
            store.save()
            n_since_ckpt = 0
    flush("g")
    flush("r")
    store.save()
    stop.set()
    print(f"shard {args.shard_idx} 完成: n_gen={store.gen.n} n_gt={store.gt.n}", flush=True)


def _forward_batches(model, crops, batch_fp, device):
    """crops (T,H,W,3) uint8 -> (T,2048) float64 numpy;uint8 上卡、/255 在 GPU 做;OOM 自动降 batch。"""
    x = torch.from_numpy(crops).permute(0, 3, 1, 2).contiguous().pin_memory().to(device, non_blocking=True)
    feats = []
    fp = batch_fp
    s = 0
    while s < x.shape[0]:
        try:
            with torch.no_grad():
                out = model(x[s:s + fp].float() / 255.0)
            feats.append(out.float().cpu().numpy())
            s += fp
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and fp > 16:
                torch.cuda.empty_cache()
                fp = max(16, fp // 2)
                print(f"[oom] 降 batch 至 {fp}", flush=True)
            else:
                raise
    return np.concatenate(feats)


def run_aggregate(args):
    import glob
    shards = sorted(glob.glob(os.path.join(args.eval_dir, args.out_name, "shard_*", "stats.npz")))
    if not shards:
        print(f"[error] {args.eval_dir}/{args.out_name}/ 下无 stats.npz,先跑分片")
        sys.exit(1)
    all_idx, gen, gt = set(), OnlineStats(), OnlineStats()
    seen = {}
    for p in shards:
        st = StatsStore(p)
        dup = st.done & all_idx
        if dup:
            print(f"[warn] {p} 与其他分片重复 {len(dup)} 样本(如 {sorted(dup)[:5]})——"
                  f"理论上跨分片判重已防住;若有重复统计需清掉旧分片目录重跑该部分")
        for i in st.done:
            seen.setdefault(i, p)
        all_idx |= st.done
        gen.merge(st.gen)
        gt.merge(st.gt)
    want = set(collect_indices(args.eval_dir))
    if args.max_samples > 0:
        want = set(sorted(want)[:args.max_samples])
    missing = want - all_idx
    if missing:
        print(f"[warn] 覆盖不全: 缺 {len(missing)} 样本(如 {sorted(missing)[:5]});"
              f"继续按已有 {len(all_idx & want)}/{len(want)} 计算")
    if gen.n < 2 or gt.n < 2:
        print("[error] 样本不足")
        sys.exit(1)
    mu_g, cov_g = gen.mean_cov()
    mu_r, cov_r = gt.mean_cov()
    fid = calculate_frechet_distance(mu_g, cov_g, mu_r, cov_r)
    print(f"FID(hand, 标准 pytorch_fid 口径) = {fid:.4f}  gen_images={gen.n} gt_images={gt.n}")

    summary_path = os.path.join(args.eval_dir, f"{args.out_name}.json")
    with open(summary_path, "w") as f:
        json.dump({
            "fid_hand": fid,
            "num_images_gen": int(gen.n),
            "num_images_gt": int(gt.n),
            "num_samples": len(all_idx & want),
            "missing_samples": sorted(missing)[:50],
            "missing_count": len(missing),
            "protocol": "pytorch_fid InceptionV3 (pt_inception-2015-12-05-6726825d, "
                        "pool 2048d, resize299 bilinear, [-1,1])",
        }, f, indent=2)
    print(f"已写入 {summary_path}")

    if args.self_test:
        print("self_test 模式:不更新 metrics.json")
        return
    if missing:
        print("[guard] 覆盖不全(子集冒烟),不更新 metrics.json;全量跑完后重新 --aggregate")
        return

    metrics_path = os.path.join(args.eval_dir, "metrics.json")
    summary = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            summary = json.load(f)
    old = summary.get("fid_hand")
    if old is not None and "fid_hand_old_torchvision" not in summary:
        summary["fid_hand_old_torchvision"] = old  # 旧值(非标准特征器)留档
    summary["fid_hand"] = fid
    summary["fid_hand_num_images"] = int(gen.n)
    summary["fid_hand_protocol"] = "pytorch_fid pt_inception-2015-12-05"
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"已更新 {metrics_path}(旧值保留在 fid_hand_old_torchvision)")


def main():
    parser = argparse.ArgumentParser(description="手部局部 FID(标准 pytorch_fid 口径,分片+预取+断点续跑)")
    parser.add_argument("--eval_dir", type=str, required=False,
                        help="含 generated/ gt/ 的目录;--prebuild_windows 模式可省略")
    parser.add_argument("--labels_file", type=str, default="data/dexycb_val_filelist/labels.txt")
    parser.add_argument("--videos_file", type=str, default="data/dexycb_val_filelist/videos.txt")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--crop_size", type=int, default=200)
    parser.add_argument("--batch_videos", type=int, default=4,
                        help="兼容旧参数;新版为逐样本流水线,无需视频分批")
    parser.add_argument("--frames_per_forward", type=int, default=192)
    parser.add_argument("--prefetch", type=int, default=4, help="预取队列深度(样本数)")
    parser.add_argument("--decode_threads", type=int, default=3,
                        help="每 worker 内 CPU 准备线程数(labels npz 与解码重叠)")
    parser.add_argument("--ckpt_every", type=int, default=100, help="每 N 样本写一次断点")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--out_name", type=str, default=None,
                        help="默认 metrics_fid_hand;self_test 模式自动加 _selftest 后缀,避免覆盖正式结果")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--prebuild_windows", action="store_true",
                        help="一次性预计算窗口缓存(线程池读 labels npz),供分片运行复用")
    parser.add_argument("--prebuild_threads", type=int, default=16)
    parser.add_argument("--self_test", action="store_true",
                        help="FID(gt,gt) 自检,期望≈0(只验证管线,不写 metrics.json)")
    args = parser.parse_args()

    if args.out_name is None:
        args.out_name = "metrics_fid_hand_selftest" if args.self_test else "metrics_fid_hand"

    if args.prebuild_windows:
        prebuild_windows(args)
        return
    if args.aggregate:
        run_aggregate(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
