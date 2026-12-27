"""DexYCB 验证集定量评测：LPIPS / SSIM / PSNR（帧级） + MF（Motion Fidelity，SpaTracker 轨迹）。

输入：eval_dir 下 generated/generated_XXXX.mp4 与 gt/gt_XXXX.mp4（XXXX 为样本索引，
     与 data/dexycb_val_filelist/videos.txt 行号对应）。以两边交集为准。
输出：每样本 {eval_dir}/metrics/shard_{i}/sample_{XXXX}.json（存在即跳过，断点续跑）；
     --aggregate 汇总为 {eval_dir}/metrics/per_sample.csv 与 {eval_dir}/metrics.json。

MF（论文口径，双向最大匹配的平均轨迹相关性）：
  MF = (1/|T~|) * Σ_{i∈T~} max_{j∈T} corr(i,j) + (1/|T|) * Σ_{j∈T} max_{i∈T~} corr(i,j)
  corr(a,b) = (1/F) Σ_k (v_k · v~_k) / (|v_k| |v~_k|)，v_k 为轨迹第 k 帧二维位移向量。

MPJPE 暂缓（论文用 HaMeR 从生成视频估 3D 手关节，本地未接入），汇总中置 null。

多卡：--num_shards N --shard_idx i，样本索引按 indices[i::N] 均分（与推理侧一致）。
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))

from decord import VideoReader
from tqdm import tqdm

SPA_CKPT_DEFAULT = "checkpoints/spaT_final.pth"


def collect_indices(eval_dir):
    """generated 与 gt 的交集索引（升序）。"""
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
    """读视频为 (T,H,W,3) uint8；与 expected_res=(H,W) 不符时报错（不做重采样兜底）。"""
    vr = VideoReader(path)
    frames = vr.get_batch(list(range(len(vr)))).asnumpy()
    if expected_res is not None and frames.shape[1:3] != expected_res:
        raise ValueError(f"{path}: 分辨率 {frames.shape[1:3]} != 期望 {expected_res}")
    return frames


def load_pair(eval_dir, idx):
    """读 gen/gt 一对视频，帧数取 min 对齐。返回 (T,H,W,3) uint8 x2。"""
    gen = load_video(os.path.join(eval_dir, "generated", f"generated_{idx:04d}.mp4"))
    gt = load_video(os.path.join(eval_dir, "gt", f"gt_{idx:04d}.mp4"))
    if gen.shape[1:3] != gt.shape[1:3]:
        raise ValueError(f"sample {idx}: gen/gt 分辨率不一致 {gen.shape} vs {gt.shape}")
    t = min(gen.shape[0], gt.shape[0])
    if gen.shape[0] != gt.shape[0]:
        print(f"[warn] sample {idx}: 帧数 gen={gen.shape[0]} gt={gt.shape[0]}，取前 {t} 帧")
    return gen[:t], gt[:t]


# ---------------- 帧级指标 ----------------

def compute_frame_metrics(gen, gt, metrics, lpips_model, batch_frames, device):
    """逐帧 LPIPS/SSIM/PSNR，返回各指标标量均值。gen/gt: (T,H,W,3) uint8。"""
    t = gen.shape[0]
    vals = {m: [] for m in metrics}
    for s in range(0, t, batch_frames):
        g = torch.from_numpy(gen[s:s + batch_frames]).permute(0, 3, 1, 2).float() / 255.0
        r = torch.from_numpy(gt[s:s + batch_frames]).permute(0, 3, 1, 2).float() / 255.0
        if "psnr" in metrics:
            mse = ((g - r) ** 2).mean(dim=(1, 2, 3))
            vals["psnr"].extend((-10.0 * torch.log10(mse)).tolist())
        if "ssim" in metrics:
            from pytorch_msssim import ssim
            vals["ssim"].extend(ssim(g, r, data_range=1.0, size_average=False).tolist())
        if "lpips" in metrics:
            d = lpips_model(g.to(device), r.to(device), normalize=True)  # (B,1,1,1)；normalize=True 将 [0,1] 输入映射到 [-1,1]（lpips 默认期望 [-1,1]，不会自动归一化）
            vals["lpips"].extend(d.flatten().cpu().tolist())
    return {m: float(np.mean(v)) for m, v in vals.items()}


# ---------------- MF ----------------

class MFComputer:
    """SpaTracker 轨迹 + 双向最大匹配 cosine 相关。懒加载 tracker 与 ZoeDepth。"""

    def __init__(self, args, device):
        import torchvision.transforms as transforms
        from image_gen_aux import DepthPreprocessor
        from models.spatracker.predictor import SpaTrackerPredictor
        if not os.path.exists(args.spatracker_ckpt):
            print(f"[error] SpaTracker 权重缺失: {args.spatracker_ckpt}\n"
                  f"下载: curl 详见 https://github.com/henry123-boy/SpaTracker (Google Drive) "
                  f"或 huggingface-cli download，放到 {args.spatracker_ckpt}")
            sys.exit(1)
        self.device = device
        self.grid_size = args.mf_grid_size
        self.tracker = SpaTrackerPredictor(
            checkpoint=args.spatracker_ckpt, interp_shape=(384, 576), seq_length=12
        ).to(device).eval()
        self.depth_pp = DepthPreprocessor.from_pretrained("Intel/zoedepth-nyu-kitti").to(device)
        self.to_tensor = transforms.ToTensor()
        self.depth_fast = os.environ.get("DEPTH_FAST", "1") != "0"

    @torch.no_grad()
    def extract_tracks(self, frames):
        """frames: (T,H,W,3) uint8 -> 轨迹集合 (N, T, 2) 速度单位为像素。"""
        from PIL import Image
        t = frames.shape[0]
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).float()  # (T,3,H,W)
        # 2026-11-08 GPU 利用率修复:默认走 fast 路径 —— 逐帧 batch=1 调 ZoeDepth(与库
        # depth_pp 的单帧调用语义完全一致),但去掉 PIL/numpy 往返,量化链 (×255 round
        # →uint8→/255, round-half-even) 用 torch 精确复刻。已验证与库路径逐位一致
        # (0/16.9M 像素差异)。注意:不能批量喂入 — ZoeDepth bins 头对 batch 敏感
        # (batch=8 同帧原始输出差 ~6%),且库的 min/max 归一化是按调用(=按帧)做的。
        # DEPTH_FAST=0 可回退库路径。
        video_depth = self._depth_frames(frames)  # (T,1,H,W) on device
        tracks, visibility, _ = self.tracker(
            video.unsqueeze(0).to(self.device),  # uint8→float 已是 [0,255]；模型内部自行 /255 归一化，勿再乘 255
            video_depth=video_depth,
            grid_size=self.grid_size,
            backward_tracking=False,
            depth_predictor=None,
            grid_query_frame=0,
            wind_length=12,
            progressive_tracking=False,
        )
        tracks = tracks[0].cpu()          # (T, N, 3) 像素坐标 (x, y, z)
        vis = visibility[0].cpu()         # (T, N)
        keep = vis.all(dim=0)             # 只保留全程可见的轨迹
        return tracks[:, keep, :2].permute(1, 0, 2)  # (N_kept, T, 2)

    def _depth_frames(self, frames):
        """逐帧深度图 (T,1,H,W),值域 [0,1](uint8 量化,与库 PIL 往返逐位一致)。"""
        import torch.nn.functional as F
        t = frames.shape[0]
        if not self.depth_fast:
            from PIL import Image
            depths = [self.to_tensor(self.depth_pp(Image.fromarray(frames[i]))[0]) for i in range(t)]
            return torch.stack(depths, dim=0).to(self.device)
        x_all = torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        outs = []
        for i in range(t):
            b = x_all[i:i + 1]                                 # batch=1,与库单帧调用一致
            d = self.depth_pp.model(b).predicted_depth.unsqueeze(1)
            if b.shape[2] != d.shape[2] or b.shape[3] != d.shape[3]:
                d = F.interpolate(d, size=(b.shape[2], b.shape[3]), mode="bilinear", align_corners=False)
            d = d[0, 0].cpu()
            d = (d - d.min()) / (d.max() - d.min())            # 按帧 min/max(=库按调用归一化)
            d = d.clamp(0, 1)
            outs.append(((d * 255).round().to(torch.uint8).float() / 255.0).unsqueeze(0))
        return torch.stack(outs, dim=0).to(self.device)

    @staticmethod
    def velocities(trajs):
        """(N, T, 2) -> (N, T-1, 2) 逐帧位移向量。"""
        return trajs[:, 1:] - trajs[:, :-1]

    @staticmethod
    def mf_from_trajs(trajs_a, trajs_b):
        """论文口径 MF：双向最大匹配平均相关性之和。trajs_*: (N, T, 2) 轨迹。"""
        va, vb = MFComputer.velocities(trajs_a), MFComputer.velocities(trajs_b)  # (N,F,2)
        # cosine 相关矩阵 (Na, Nb): mean_k (va·vb)/(|va||vb|)
        a = va / (va.norm(dim=-1, keepdim=True) + 1e-8)   # (Na,F,2)
        b = vb / (vb.norm(dim=-1, keepdim=True) + 1e-8)
        corr = torch.einsum("ifk,jfk->ij", a, b) / va.shape[1]  # (Na,Nb)
        term_gen = corr.max(dim=1).values.mean()   # (1/|T~|) Σ_i max_j corr
        term_gt = corr.max(dim=0).values.mean()    # (1/|T|)  Σ_j max_i corr
        return float(term_gen + term_gt)

    def compute(self, gen_frames, gt_frames):
        return self.mf_from_trajs(self.extract_tracks(gen_frames), self.extract_tracks(gt_frames))


# ---------------- 主流程 ----------------

def run_shard(args):
    device = torch.device(args.device)
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    for m in metrics:
        assert m in ("lpips", "ssim", "psnr", "mf"), f"未知指标 {m}"

    indices = collect_indices(args.eval_dir)[args.shard_idx::args.num_shards]
    out_dir = os.path.join(args.eval_dir, "metrics", f"shard_{args.shard_idx}")
    os.makedirs(out_dir, exist_ok=True)

    lpips_model = None
    if "lpips" in metrics:
        import lpips as lpips_lib
        lpips_model = lpips_lib.LPIPS(net="alex").to(device).eval()

    mf_computer = None
    if "mf" in metrics:
        mf_computer = MFComputer(args, device)

    for idx in tqdm(indices, desc=f"shard {args.shard_idx}"):
        out_path = os.path.join(out_dir, f"sample_{idx:04d}.json")
        if os.path.exists(out_path):
            continue
        gen, gt = load_pair(args.eval_dir, idx)
        result = {"idx": idx, "num_frames": int(gen.shape[0])}
        frame_metrics = [m for m in metrics if m in ("lpips", "ssim", "psnr")]
        if frame_metrics:
            result.update(compute_frame_metrics(gen, gt, frame_metrics, lpips_model,
                                                args.batch_frames, device))
        if mf_computer is not None:
            result["mf"] = mf_computer.compute(gen, gt)
        with open(out_path, "w") as f:
            json.dump(result, f)
    print(f"shard {args.shard_idx} 完成: {len(indices)} 样本 -> {out_dir}")


def run_aggregate(args):
    """汇总所有 shard 的 per-sample JSON -> per_sample.csv + metrics.json。"""
    # 同一 idx 可能残留在多个 shard 目录（分片数变化或交集补齐后归属漂移），按 mtime 取最新一份
    by_idx = {}
    for p in sorted(glob.glob(os.path.join(args.eval_dir, "metrics", "shard_*", "sample_*.json"))):
        with open(p) as f:
            s = json.load(f)
        cur = by_idx.get(s["idx"])
        if cur is None or os.path.getmtime(p) > cur[0]:
            by_idx[s["idx"]] = (os.path.getmtime(p), s)
    samples = [s for _, s in by_idx.values()]
    if not samples:
        print(f"[error] {args.eval_dir}/metrics/ 下无 per-sample 结果，先跑分片评测")
        sys.exit(1)
    samples.sort(key=lambda s: s["idx"])
    keys = ["lpips", "ssim", "psnr", "mf"]
    csv_path = os.path.join(args.eval_dir, "metrics", "per_sample.csv")
    with open(csv_path, "w") as f:
        f.write("idx,num_frames," + ",".join(keys) + "\n")
        for s in samples:
            f.write(f"{s['idx']},{s.get('num_frames','')}," +
                    ",".join(f"{s.get(k, '')}" for k in keys) + "\n")
    summary_path = os.path.join(args.eval_dir, "metrics.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)  # 保留 fvd 等其它脚本写入的字段
    summary["num_samples"] = len(samples)
    for k in keys:
        vals = [s[k] for s in samples if k in s]
        summary[k] = float(np.mean(vals)) if vals else None
    summary["mpjpe"] = None  # HaMeR 未接入，暂缓（论文 3D 口径）
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"汇总 {len(samples)} 样本 -> {summary_path}")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="DexYCB 评测: LPIPS/SSIM/PSNR/MF (per-sample, shardable)")
    parser.add_argument("--eval_dir", type=str, required=True, help="含 generated/ gt/ 的目录")
    parser.add_argument("--metrics", type=str, default="lpips,ssim,psnr,mf")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--batch_frames", type=int, default=8)
    parser.add_argument("--mf_grid_size", type=int, default=35)
    parser.add_argument("--spatracker_ckpt", type=str, default=SPA_CKPT_DEFAULT)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--aggregate", action="store_true", help="汇总 per-sample JSON 出 CSV+summary")
    args = parser.parse_args()

    if args.aggregate:
        run_aggregate(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
