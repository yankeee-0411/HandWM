"""增量编码 deblur_feather 视频的 video/image latents（uuid 与旧 latents 对齐）。

为 data/dexycb_train_latents_feather 补 video_latents/{uuid}.pt 与
image_latents/{uuid}.pt：输入是 data/dexycb_videos_deblur_feather 中与旧
train filelist 对齐的 6400 个 train 视频（val 的 1600 个跳过）。
预处理与 training/prepare_dataset_dexycb.py 的 RGB 分支逐行一致
（HOIVideoDatasetResizing: frame_buckets=[49]、最近桶 480x720、
Lambda(x/255)+Normalize(0.5,0.5,0.5)、vae._encode fp32），
其余条件流（depth/seg/hand/edge/prompt）与 deblur 无关，由训练 filelist
直接绝对路径复用 data/dexycb_train_latents 的现存产物。

uuid→key 映射: prompts/{uuid}.txt 的 caption 在 dexycb_prompt.jsonl 中全局唯一，
经 video_path 字段得到 key（与 encode_edge_latents.py 同法）。

用法（PAM 环境）:
  # 自检（对齐试金石）: 用同一预处理编码【未 deblur 的原视频】并与现存 video_latents 比对
  python appearance_gen/utils/encode_feather_latents.py --selftest_video
  # 全量（分片并行，每分片一张卡）
  CUDA_VISIBLE_DEVICES=0 python appearance_gen/utils/encode_feather_latents.py --shard_idx 0 --num_shards 8
"""
import argparse
import json
import os

import torch
from torchvision.transforms.functional import resize

from diffusers import AutoencoderKLCogVideoX
import decord  # isort:skip  # 注意: 必须在 diffusers 之后 import，否则段错误

LATENTS_DIR = "data/dexycb_train_latents"          # uuid->key 映射与 selftest 参照的来源
PROMPT_JSONL = "dexycb_prompt.jsonl"
FEATHER_ROOT = "data/dexycb_videos_deblur_feather"
MODEL_ID = "ckpts/CogVideoX-5b-I2V"
HEIGHT, WIDTH = 480, 720
FRAME_BUCKETS = [49]


def build_uuid2key(latents_dir, prompt_jsonl):
    """prompts/{uuid}.txt 的 caption -> key（caption 全局唯一）。"""
    cap2key = {}
    for line in open(prompt_jsonl):
        d = json.loads(line)
        cap2key[d["response"].strip()] = d["video_path"].replace(
            "data/dexycb_videos/", "").rsplit("/", 1)[0]
    uuid2key = {}
    prompts_dir = os.path.join(latents_dir, "prompts")
    for fn in os.listdir(prompts_dir):
        if not fn.endswith(".txt"):
            continue
        cap = open(os.path.join(prompts_dir, fn)).read().strip()
        key = cap2key.get(cap)
        if key is None:
            print(f"[warn] caption 无法恢复 key: {fn}")
        uuid2key[fn[:-4]] = key
    return uuid2key


def preprocess_rgb_video(video_path):
    """逐行复制 dataset.py HOIVideoDatasetResizing._preprocess_video 的 RGB 分支
    + prepare 的 kwargs（frame_buckets=[49], height/width_buckets=[480]/[720]）。

    返回 (video_tensor [C,F,H,W] 已归一化, image_tensor [C,1,H,W])。
    """
    reader = decord.VideoReader(uri=video_path)
    num_frames = len(reader)
    nearest_frame_bucket = min(FRAME_BUCKETS, key=lambda x: abs(x - min(num_frames, 49)))

    frame_indices = list(range(0, num_frames, num_frames // nearest_frame_bucket))
    frames = reader.get_batch(frame_indices).asnumpy()
    frames = torch.from_numpy(frames[:nearest_frame_bucket]).float()
    frames = frames.permute(0, 3, 1, 2).contiguous()  # (T, C, H, W)

    frames = torch.stack([resize(f, (HEIGHT, WIDTH)) for f in frames], dim=0)
    # video_transforms: Lambda(x/255) + Normalize(0.5, 0.5, 0.5)，random_flip=None
    frames = torch.stack([(f / 255.0 - 0.5) / 0.5 for f in frames], dim=0)

    video = frames.permute(1, 0, 2, 3)          # (C, F, H, W)
    image = frames[:1].permute(1, 0, 2, 3)      # (C, 1, H, W)
    return video, image


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latents_dir", default=LATENTS_DIR)
    p.add_argument("--prompt_jsonl", default=PROMPT_JSONL)
    p.add_argument("--feather_root", default=FEATHER_ROOT)
    p.add_argument("--out_dir", default="data/dexycb_train_latents_feather")
    p.add_argument("--model_id", default=MODEL_ID)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="只处理前 N 个（冒烟用）")
    p.add_argument("--selftest_video", action="store_true",
                   help="自检: 用同一预处理编码【未 deblur 原视频】并与现存 video_latents 比对")
    p.add_argument("--selftest_uuid", default=None, help="自检用的 uuid（缺省取排序后第一个）")
    args = p.parse_args()

    device = "cuda"
    vae = AutoencoderKLCogVideoX.from_pretrained(args.model_id, subfolder="vae",
                                                 torch_dtype=torch.float32).to(device)

    uuid2key = build_uuid2key(args.latents_dir, args.prompt_jsonl)
    uuids = sorted(u for u, k in uuid2key.items() if k is not None)
    print(f"uuid 总数 {len(uuids)}")

    if args.selftest_video:
        u = args.selftest_uuid or uuids[0]
        key = uuid2key[u]
        orig_path = os.path.join("data/dexycb_videos", key, "video.mp4")
        video, _ = preprocess_rgb_video(orig_path)
        enc = vae._encode(video.unsqueeze(0).to(device)).cpu()
        ref = torch.load(os.path.join(args.latents_dir, "video_latents", f"{u}.pt"),
                         map_location="cpu", weights_only=True)
        diff = (enc - ref).abs()
        print(f"[selftest_video] uuid={u} key={key}")
        print(f"  形状: enc={tuple(enc.shape)} ref={tuple(ref.shape)}")
        print(f"  max|diff|={diff.max().item():.6e}  mean|diff|={diff.mean().item():.6e}")
        print(f"  ref abs-mean={ref.abs().mean().item():.4f}")
        assert diff.max().item() < 1e-3, "预处理与原管线不一致，禁止继续"
        print("  PASS: 与现存 video_latents 对齐")
        return

    uuids = [u for i, u in enumerate(uuids) if i % args.num_shards == args.shard_idx]
    if args.limit:
        uuids = uuids[:args.limit]
    print(f"[shard {args.shard_idx}/{args.num_shards}] 待编码 {len(uuids)} 个")

    video_latents_dir = os.path.join(args.out_dir, "video_latents")
    image_latents_dir = os.path.join(args.out_dir, "image_latents")
    os.makedirs(video_latents_dir, exist_ok=True)
    os.makedirs(image_latents_dir, exist_ok=True)

    stats = {"ok": 0, "skip": 0, "no_feather": 0, "error": 0}
    for i, u in enumerate(uuids):
        key = uuid2key[u]
        out_v = os.path.join(video_latents_dir, f"{u}.pt")
        out_i = os.path.join(image_latents_dir, f"{u}.pt")
        if os.path.exists(out_v) and os.path.exists(out_i):
            stats["skip"] += 1
            continue
        feather_path = os.path.join(args.feather_root, key, "video.mp4")
        try:
            if not os.path.exists(feather_path):
                raise FileNotFoundError(f"缺少 {feather_path}")
            video, image = preprocess_rgb_video(feather_path)
            # squeeze 掉 batch 维，与现存 video_latents 同格式（[32,13,60,90]）
            v_lat = vae._encode(video.unsqueeze(0).to(device)).squeeze(0).cpu()
            i_lat = vae._encode(image.unsqueeze(0).to(device)).squeeze(0).cpu()
            torch.save(v_lat, out_v)
            torch.save(i_lat, out_i)
            stats["ok"] += 1
        except FileNotFoundError:
            stats["no_feather"] += 1
        except Exception as e:
            stats["error"] += 1
            print(f"  [error] {u} ({key}): {repr(e)[:200]}")
        if (i + 1) % 200 == 0:
            print(f"  进度 {i+1}/{len(uuids)}: {stats}")
    print(f"\n[shard {args.shard_idx}] 完成: {stats}")


if __name__ == "__main__":
    main()
