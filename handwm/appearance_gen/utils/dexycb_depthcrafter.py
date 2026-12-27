"""用 DepthCrafter 为 DexYCB video.mp4 生成 PAM 所需的 masked_color.mp4 深度条件。

流程（两步）：
  1. subprocess 调 DepthCrafter 的 run.py（在独立 conda env `depthcrafter` 中运行），
     对每个 video.mp4 跑深度估计，产出 *_vis.mp4（伪彩色深度）。
  2. 本脚本读取 *_vis.mp4 的每一帧，用原始 DexYCB labels_*.npz 的 seg 把背景(seg==0)置0，
     写成 masked_color.mp4（帧数严格 == video.mp4）。

PAM dataloader 把 depth 当 3 通道 RGB 视频做 [-1,1] 归一化，再用 seg 把背景置 -1，
因此需要的是「彩色化的深度可视化视频」，而非 16-bit 毫米深度。

多卡并行（两种用法，可组合）：
  A. 数据分片：--num_shards N --shard_idx i，把 video 列表均分 N 份，本进程只处理第 i 份。
     典型：8 张卡各起一个进程（CUDA_VISIBLE_DEVICES=k 配合 --shard_idx k --num_shards 8）。
  B. 单卡内并发：--workers W，用线程池在一张卡上同时跑 W 个 DepthCrafter subprocess
     （DepthCrafter 单次 ~10GB，80G 卡可设 W=4~6）。
已处理（masked_color.mp4 已存在且帧数对齐）会自动跳过。
"""
import argparse
import glob
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import decord
import numpy as np
from tqdm import tqdm

# DepthCrafter 仓库与独立 env 的默认位置
DC_REPO_DEFAULT = str(Path(__file__).resolve().parents[2] / "external" / "DepthCrafter")
DC_PYTHON_DEFAULT = "python"
# 本地模型路径（指向 snapshots 目录，避免每次从 HF 下载）
DC_UNET_PATH_DEFAULT = str(Path(__file__).resolve().parents[2] / "ckpts" / "DepthCrafter" / "snapshots" / "f2207fa67e799d3cac41b0a051bb051401137a5b")
DC_PRETRAIN_PATH_DEFAULT = str(Path(__file__).resolve().parents[2] / "ckpts" / "SVD" / "snapshots" / "9e43909513c6714f1bc78bcb44d96e733cd242aa")


def cam_key(video_path: str) -> str:
    """从 video.mp4 路径提取 {subject}/{session}/{camera} 键。"""
    parts = Path(video_path).parts
    # 期望 .../{subject}/{session}/{camera}/video.mp4
    return "/".join(parts[-4:-1])


def run_depthcrafter(video_path, save_folder, dc_python, dc_repo, max_res, num_steps, gpu, unet_path, pre_train_path):
    """subprocess 调 DepthCrafter run.py，返回 *_vis.mp4 路径。

    注意：路径必须用绝对路径，因为 subprocess 的 cwd 设为 DepthCrafter 仓库目录
    （run.py 依赖同目录的 depthcrafter 包），相对路径在该 cwd 下会解析失败。
    gpu 若指定，通过 CUDA_VISIBLE_DEVICES 环境变量传给子进程。
    unet_path 和 pre_train_path 指向本地模型路径，避免每次从 HF 下载。
    """
    save_folder = os.path.abspath(save_folder)
    os.makedirs(save_folder, exist_ok=True)
    cmd = [
        dc_python, os.path.join(dc_repo, "run.py"),
        "--video-path", os.path.abspath(video_path),
        "--save-folder", save_folder,
        "--unet-path", unet_path,       # 使用本地 UNet 模型路径
        "--pre-train-path", pre_train_path,  # 使用本地预训练模型路径
        "--max-res", str(max_res),
        "--num-inference-steps", str(num_steps),
        "--target-fps", "-1",          # 保持原始帧率/帧数
        "--process-length", "-1",      # 处理全部帧
    ]
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(f"Running DepthCrafter on {video_path} with GPU {env['CUDA_VISIBLE_DEVICES']}")
    subprocess.run(cmd, check=True, cwd=dc_repo, env=env)
    name = os.path.splitext(os.path.basename(video_path))[0]
    vis_path = os.path.join(save_folder, name + "_vis.mp4")
    if not os.path.exists(vis_path):
        cands = glob.glob(os.path.join(save_folder, "*_vis.mp4"))
        vis_path = cands[0] if cands else None
    return vis_path


def mask_background(vis_video_path, label_dir, output_path, fps):
    """读 *_vis.mp4，按帧用 seg 把背景置0，写成 masked_color.mp4。"""
    vr = decord.VideoReader(vis_video_path)
    frames = vr.get_batch(list(range(len(vr)))).asnumpy()  # (T,H,W,3) uint8 RGB

    # 读 seg 帧列表（原始 DexYCB 的 labels_*.npz）
    label_files = sorted([f for f in os.listdir(label_dir) if f.startswith("label") and f.endswith(".npz")])

    out_frames = []
    for i in range(len(frames)):
        seg = None
        if i < len(label_files):
            d = np.load(os.path.join(label_dir, label_files[i]))
            seg = d["seg"]  # (H,W) uint8, 像素值=ycb_id, 0=背景
        frame = frames[i].copy()
        if seg is not None:
            # seg 与 frame 分辨率可能不同（DepthCrafter 可能 resize），对齐到 frame 尺寸
            if seg.shape[:2] != frame.shape[:2]:
                seg = cv2.resize(seg, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            bg = (seg == 0)
            frame[bg] = 0          # 背景置黑
        out_frames.append(frame)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    h, w = out_frames[0].shape[:2]
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in out_frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    return len(out_frames)


def video_frame_count(video_path):
    """安全读取视频帧数。"""
    try:
        return len(decord.VideoReader(video_path))
    except Exception:
        return None


def process_one(vp, args, gpu):
    """处理单个 video.mp4：跑 DepthCrafter + 抠背景。返回 (key, status, msg)。"""
    key = cam_key(vp)
    out_path = os.path.join(args.output_root, key, "masked_color.mp4")
    # 跳过已处理（帧数对齐才算成功）
    if os.path.exists(out_path):
        n_v = video_frame_count(vp)
        n_d = video_frame_count(out_path)
        if n_v and n_d and n_v == n_d:
            return key, "skip", f"已存在且帧数对齐({n_d})"
    try:
        save_folder = os.path.join(args.dc_tmp, key.replace("/", "_"))
        vis_path = run_depthcrafter(vp, save_folder, args.dc_python, args.dc_repo,
                                    args.max_res, args.num_steps, gpu, args.unet_path, args.pre_train_path)
        if not vis_path:
            return key, "error", "未生成 *_vis.mp4"
        if args.label_root:
            # DexYCB 口径：用原始标注 npz 抠背景
            label_dir = os.path.join(args.label_root, key)
            n = mask_background(vis_path, label_dir, out_path, args.fps)
        else:
            # 无标注数据集（如 OakInk2）：跳过抠背景，直接落原始深度可视化
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            n = video_frame_count(vis_path)
            if n and video_frame_count(vp) and n != video_frame_count(vp):
                return key, "error", f"帧数不对齐 vis={n}"
            import shutil
            shutil.copyfile(vis_path, out_path)
        return key, "ok", f"{n} 帧"
    except subprocess.CalledProcessError as e:
        return key, "error", f"DepthCrafter 失败 rc={e.returncode}"
    except Exception as e:
        return key, "error", repr(e)[:200]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video_root", default="data/dexycb_videos", help="video.mp4 所在根")
    p.add_argument("--label_root", default="data/dexycb", help="原始 DexYCB 根（含 labels_*.npz）；置空则跳过抠背景（无标注数据集）")
    p.add_argument("--output_root", default="data/dexycb_depth", help="masked_color.mp4 输出根")
    p.add_argument("--dc_tmp", default="data/dexycb_depth_tmp", help="DepthCrafter 原始产物临时目录")
    p.add_argument("--dc_python", default=DC_PYTHON_DEFAULT)
    p.add_argument("--dc_repo", default=DC_REPO_DEFAULT)
    p.add_argument("--unet_path", default=DC_UNET_PATH_DEFAULT, help="本地 UNet 模型路径")
    p.add_argument("--pre_train_path", default=DC_PRETRAIN_PATH_DEFAULT, help="本地预训练模型路径")
    p.add_argument("--max_res", type=int, default=1024)
    p.add_argument("--num_steps", type=int, default=5)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--filelist", default=None, help="可选：只处理 filelist 里列出的 video.mp4")
    p.add_argument("--gpu", type=int, default=None, help="指定单张 GPU id 传给 DepthCrafter subprocess")
    p.add_argument("--shard_idx", type=int, default=0, help="数据分片索引（0-based）")
    p.add_argument("--num_shards", type=int, default=1, help="总分片数")
    p.add_argument("--workers", type=int, default=1, help="单卡内并发 subprocess 数")
    args = p.parse_args()

    if args.filelist:
        with open(args.filelist) as f:
            videos = [ln.strip() for ln in f if ln.strip()]
    else:
        videos = sorted(glob.glob(os.path.join(args.video_root, "**", "video.mp4"), recursive=True))

    # 数据分片
    videos = [v for i, v in enumerate(videos) if i % args.num_shards == args.shard_idx]
    print(f"[shard {args.shard_idx}/{args.num_shards}] 待处理 {len(videos)} 个 video，gpu={args.gpu}, workers={args.workers}")

    stats = {"ok": 0, "skip": 0, "error": 0}
    if args.workers <= 1:
        for vp in tqdm(videos, desc=f"shard{args.shard_idx}"):
            key, status, msg = process_one(vp, args, args.gpu)
            stats[status] += 1
            print(f"  [{status}] {key}: {msg}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_one, vp, args, args.gpu): vp for vp in videos}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"shard{args.shard_idx}"):
                key, status, msg = fut.result()
                stats[status] += 1
                print(f"  [{status}] {key}: {msg}")

    print(f"\n[shard {args.shard_idx}] 完成: ok={stats['ok']} skip={stats['skip']} error={stats['error']}")


if __name__ == "__main__":
    main()
