"""训练集 deblur 前后质量差距排名（NR-IQA MUSIQ+MANIQA z 联合，手部 crop）。

为「挑选 deblur 提升最大的 top-2560 视频组成混合数据集」提供排序依据。
复用 testing/evaluate_nriqa_dexycb_hand.py 的 NRIQABench（CPBD/MUSIQ/MANIQA）
与 evaluate_metrics_dexycb_hand.py 的窗口协议（GT joint_2d 中心、200x200、
720x480 坐标系、frame_indices = range(0, N, N//k)），帧采样降为 9 帧/视频。

输入:
  orig:   data/dexycb_videos/{key}/video.mp4            （deblur 前）
  deblur: data/dexycb_videos_deblur_feather/{key}/video.mp4（deblur 后）
输出（data/deblur_gap_train/）:
  per_key_scores.csv   逐 key 两行（orig/deblur）的均值分，断点续跑（存在即跳过）
  ranking.csv          dz_joint = z(deblur)-z(orig)（MUSIQ+MANIQA 各自 z 求和）降序

用法（PAM env, 单 GPU）:
  CUDA_VISIBLE_DEVICES=4 python appearance_gen/utils/rank_deblur_gap_train.py           # 逐 key 打分
  python appearance_gen/utils/rank_deblur_gap_train.py --rank_only                      # 只重算排名
"""
import argparse
import csv
import os
import statistics
import sys

import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, ".."))
sys.path.append(os.path.join(current_dir, "..", "..", "testing"))

SPLIT = "train"  # train | val（main 里按 --split 设置）
OUT_DIR = "data/deblur_gap_train"
SCORES_CSV = os.path.join(OUT_DIR, "per_key_scores.csv")  # 单分片模式；分片时为 *_shard{i}.csv
RANKING_CSV = os.path.join(OUT_DIR, "ranking.csv")
ORIG_ROOT = "data/dexycb_videos"
DEBLUR_ROOT = "data/dexycb_videos_deblur_feather"
NUM_FRAMES = 9
CROP = 200
W, H = 720, 480


def build_train_keys():
    """feather train_filelist videos.txt 的 stem -> key（caption 唯一性结论复用）。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from encode_mesh_color_latents import build_uuid2key
    u2k = build_uuid2key("data/dexycb_train_latents", "dexycb_prompt.jsonl")
    stems = [os.path.splitext(os.path.basename(ln.strip()))[0]
             for ln in open("data/dexycb_train_latents_feather/train_filelist/videos.txt") if ln.strip()]
    return [(s, u2k[s]) for s in stems]


def build_val_keys():
    """val filelist videos.txt（data/dexycb_videos/{key}/video.mp4）-> (key, key)。"""
    keys = []
    for ln in open("data/dexycb_val_filelist/videos.txt"):
        ln = ln.strip()
        if ln:
            k = ln.replace("data/dexycb_videos/", "").rsplit("/", 1)[0]
            keys.append((k, k))
    return keys


def build_keys():
    if SPLIT == "val":
        return build_val_keys()
    return build_train_keys()


def windows_for_key(key, frame_indices):
    """GT joint_2d 均值中心 -> 200x200 窗口左上角（原生 640x480 视频坐标系，
    joint_2d 即该坐标系，无需 hand_windows 的 720x480 训练分辨率缩放）。"""
    labels_dir = os.path.join("data/dexycb", key)
    windows = []
    for fi in frame_indices:
        label = np.load(os.path.join(labels_dir, "labels_{:06d}.npz".format(fi)))
        j2d = label["joint_2d"][0]  # (21,2) 640x480 坐标，-1 为出视野
        valid = j2d[j2d[:, 0] >= 0]
        if len(valid) == 0:
            windows.append(None)
            continue
        cx = valid[:, 0].mean()
        cy = valid[:, 1].mean()
        x0 = int(np.clip(round(cx - CROP / 2), 0, 640 - CROP))
        y0 = int(np.clip(round(cy - CROP / 2), 0, H - CROP))
        windows.append((x0, y0))
    return windows


def score_one_video(bench, video_path, key, frame_indices):
    """只解码采样帧（uint8，与 load_video 输出一致），手部窗口 crop 后过 NRIQABench。"""
    from decord import VideoReader
    vr = VideoReader(video_path)
    frames = vr.get_batch(frame_indices).asnumpy()  # (T,H,W,3) uint8
    windows = windows_for_key(key, frame_indices)
    crops = []
    for t, w in enumerate(windows):
        if w is None:
            continue
        x0, y0 = w
        crops.append(frames[t, y0:y0 + CROP, x0:x0 + CROP])
    if not crops:
        return None
    scores = bench(np.stack(crops))
    return {m: float(np.mean(v)) for m, v in scores.items()}


def score_all(device, limit=None, shard_idx=0, num_shards=1):
    out_dir = os.path.join("data", "deblur_gap_" + SPLIT)
    os.makedirs(out_dir, exist_ok=True)
    nonlocal_csv = (os.path.join(out_dir, "per_key_scores.csv") if num_shards == 1
                    else os.path.join(out_dir, "per_key_scores_shard{}.csv".format(shard_idx)))
    done = set()
    if os.path.exists(nonlocal_csv):
        with open(nonlocal_csv) as f:
            done = {(r["uuid"], r["split"]) for r in csv.DictReader(f)}
        print("断点续跑: 已有 {} 条".format(len(done)))

    from evaluate_nriqa_dexycb_hand import NRIQABench
    import torch
    bench = NRIQABench(torch.device(device))

    keys = build_keys()
    keys = [k for i, k in enumerate(keys) if i % num_shards == shard_idx]
    if limit:
        keys = keys[:limit]
    newf = not os.path.exists(nonlocal_csv)
    with open(nonlocal_csv, "a" if not newf else "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["uuid", "key", "split", "musiq", "maniqa", "cpbd"])
        if newf:
            wr.writeheader()
        for i, (u, key) in enumerate(keys):
            todo = [(sp, os.path.join(ORIG_ROOT if sp == "orig" else DEBLUR_ROOT, key, "video.mp4"))
                    for sp in ("orig", "deblur") if (u, sp) not in done]
            if not todo:
                continue
            try:
                from decord import VideoReader
                n = len(VideoReader(os.path.join(ORIG_ROOT, key, "video.mp4")))
                frame_indices = list(range(0, n, n // NUM_FRAMES))[:NUM_FRAMES]
                for sp, vp in todo:
                    rec = score_one_video(bench, vp, key, frame_indices)
                    if rec is None:
                        print("  [warn] 无有效手部帧: {} {}".format(u, key))
                        continue
                    wr.writerow({"uuid": u, "key": key, "split": sp, **rec})
                    f.flush()
            except Exception as e:
                print("  [error] {} {}: {}".format(u, key, repr(e)[:120]))
            if (i + 1) % 20 == 0:
                print("进度 {}/{}".format(i + 1, len(keys)), flush=True)


def rank():
    out_dir = os.path.join("data", "deblur_gap_" + SPLIT)
    ranking_csv = os.path.join(out_dir, "ranking.csv")
    import glob as _glob
    rows = []
    for fp in sorted(_glob.glob(os.path.join(out_dir, "per_key_scores*.csv"))):
        rows.extend(csv.DictReader(open(fp)))
    by = {}
    for r in rows:
        by.setdefault(r["uuid"], {})[r["split"]] = r
    common = [u for u, d in by.items() if "orig" in d and "deblur" in d]

    # 与 visualize_nriqa_gt_deblur_gap.joint_z 同一 z 联合: 各条件各自 z 化后求和
    zs = {sp: {} for sp in ("orig", "deblur")}
    for m in ("musiq", "maniqa"):
        for sp in ("orig", "deblur"):
            vals = [float(by[u][sp][m]) for u in common]
            mu = statistics.mean(vals)
            sd = statistics.stdev(vals)
            zs[sp][m] = {u: (float(by[u][sp][m]) - mu) / sd for u in common}
    dz = {u: sum(zs["deblur"][m][u] - zs["orig"][m][u] for m in ("musiq", "maniqa"))
          for u in common}
    ranked = sorted(common, key=lambda u: dz[u], reverse=True)
    with open(ranking_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["rank", "uuid", "key", "dz_joint",
                     "orig_musiq", "orig_maniqa", "deblur_musiq", "deblur_maniqa"])
        for i, u in enumerate(ranked):
            d = by[u]
            wr.writerow([i, u, d["orig"]["key"], "{:.4f}".format(dz[u]),
                         d["orig"]["musiq"], d["orig"]["maniqa"],
                         d["deblur"]["musiq"], d["deblur"]["maniqa"]])
    print("排名写入 {}（{} 个 key，dz_joint 降序）".format(ranking_csv, len(ranked)))
    print("top-3:", [(u, round(dz[u], 3)) for u in ranked[:3]])
    n_pos = sum(1 for u in common if dz[u] > 0)
    print("dz_joint > 0 的 key 数（deblur 更好）: {} / {}".format(n_pos, len(common)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--rank_only", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="只处理前 N 个 key（冒烟用）")
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--split", choices=["train", "val"], default="train",
                   help="train: feather filelist 的 6400 key；val: val_filelist 的 1600 key（uuid 列=key）")
    args = p.parse_args()
    SPLIT = args.split
    if not args.rank_only:
        score_all(args.device, args.limit, args.shard_idx, args.num_shards)
    rank()
