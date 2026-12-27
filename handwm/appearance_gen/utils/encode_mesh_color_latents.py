"""增量编码 DexYCB mesh_color 控制信号的 VAE latents + 非黑区域 mask（Correspondence 管线）。

为 data/dexycb_train_latents_correspondence 产出:
  mesh_color_latents/{uuid}.pt        (32,13,60,90) fp32, vae._encode 分布参数
  mesh_color_images_latents/{uuid}.pt (32,1,60,90)  首帧
  control_masks/{uuid}.pt             (13,30,45)   uint8, token 网格非黑 mask

预处理与 encode_edge_latents.py 完全一致（frame_buckets=[49]、480x720、
Normalize(0.5,0.5,0.5)、vae._encode fp32）。mask 在像素级计算（归一化后任一通道
> MASK_THRESH 视为非黑，阈值约等于 8-bit 的 8/255，容忍 mp4 压缩噪声），时间维按
VAE 压缩分组（帧 0 单独一档，其后每 4 帧一档），空间维按 patch(VAE 8x * patch 2 =16px)
max-pool 到 token 网格。

uuid→key 映射: prompts/{uuid}.txt 的 caption 在 dexycb_prompt.jsonl 中全局唯一
（复用 encode_edge_latents 的结论），经 video_path 字段得到 key。

用法（PAM 环境）:
  # 自检: mask 覆盖率与像素级非黑占比比对, 并落可视化 png
  python appearance_gen/utils/encode_mesh_color_latents.py --selftest_mask
  # 全量（分片并行，每分片一张卡）
  CUDA_VISIBLE_DEVICES=0 python appearance_gen/utils/encode_mesh_color_latents.py --shard_idx 0 --num_shards 8
"""
import argparse
import json
import os

import numpy as np
import torch
import torchvision.transforms as T
from torchvision.transforms.functional import resize

from diffusers import AutoencoderKLCogVideoX
import decord  # isort:skip  # 注意: 必须在 diffusers 之后 import，否则段错误

LATENTS_REF_DIR = "data/dexycb_train_latents"   # uuid2key 的 prompts 来源
OUT_DIR = "data/dexycb_train_latents_correspondence"
PROMPT_JSONL = "dexycb_prompt.jsonl"
MODEL_ID = "ckpts/CogVideoX-5b-I2V"
HEIGHT, WIDTH, N_FRAMES = 480, 720, 49
MASK_THRESH = -0.94  # 归一化后阈值, 约等于 8-bit 的 8/255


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


def preprocess_control_video(video_path):
    """与 encode_edge_latents.preprocess_condition_video 同一预处理。

    返回 (video_tensor [C,F,H,W] 已归一化, image_tensor [C,1,H,W])。
    """
    reader = decord.VideoReader(uri=video_path)
    num_frames = len(reader)
    frame_indices = list(range(0, num_frames, num_frames // N_FRAMES))
    frames = torch.from_numpy(reader.get_batch(frame_indices[:N_FRAMES]).asnumpy()).float()
    frames = frames[:N_FRAMES].permute(0, 3, 1, 2).contiguous()  # (T, C, H, W)

    video_transforms = T.Compose([
        T.Lambda(lambda x: x / 255.0),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
    ])
    frames_resized = torch.stack([resize(f, (HEIGHT, WIDTH)) for f in frames], dim=0)
    frames = torch.stack([video_transforms(f) for f in frames_resized], dim=0)

    video = frames.permute(1, 0, 2, 3)          # (C, F, H, W)
    image = frames[:1].permute(1, 0, 2, 3)      # (C, 1, H, W)
    return video, image


def control_mask_from_video(video):
    """像素级非黑 -> token 网格 mask。

    video: [C,F,H,W] 归一化后。返回 (13, H/16, W/16) uint8。
    时间: 帧 0 单独一档 + 其后每 4 帧一档（与 CogVideoX VAE 因果压缩一致）。
    空间: 16x16 max-pool（VAE 8x * patch 2）。
    """
    nonblack = (video > MASK_THRESH).any(dim=0)                    # (F, H, W)
    f = nonblack[0].unsqueeze(0)
    rest = nonblack[1:].reshape(N_FRAMES // 4, 4, *nonblack.shape[1:]).amax(dim=1)
    grouped = torch.cat([f, rest], dim=0)                          # (13, H, W)
    _, h, w = grouped.shape
    mask = grouped.reshape(13, h // 16, 16, w // 16, 16).amax(dim=(2, 4))
    return mask.to(torch.uint8)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref_latents_dir", default=LATENTS_REF_DIR,
                   help="uuid2key 的 prompts 来源（既有 latents 目录）")
    p.add_argument("--out_dir", default=OUT_DIR)
    p.add_argument("--prompt_jsonl", default=PROMPT_JSONL)
    p.add_argument("--mesh_color_root", default="data/dexycb_mesh_color")
    p.add_argument("--model_id", default=MODEL_ID)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="只处理前 N 个（冒烟用）")
    p.add_argument("--selftest_mask", action="store_true",
                   help="自检: mask 覆盖率与像素级非黑占比比对, 并落可视化 png")
    p.add_argument("--selftest_uuid", default=None, help="自检用的 uuid（缺省取排序后第一个）")
    args = p.parse_args()

    uuid2key = build_uuid2key(args.ref_latents_dir, args.prompt_jsonl)
    uuids = sorted(u for u, k in uuid2key.items() if k is not None)
    print(f"uuid 总数 {len(uuids)}")

    if args.selftest_mask:
        u = args.selftest_uuid or uuids[0]
        key = uuid2key[u]
        video, _ = preprocess_control_video(
            os.path.join(args.mesh_color_root, key, "mesh_color.mp4"))
        mask = control_mask_from_video(video)
        pix_frac = (video > MASK_THRESH).any(dim=0).float().mean().item()
        tok_frac = mask.float().mean().item()
        print(f"[selftest_mask] uuid={u} key={key}")
        print(f"  mask 形状: {tuple(mask.shape)}  token 非零占比={tok_frac:.4f}  像素非黑占比={pix_frac:.4f}")
        assert mask.shape == (13, HEIGHT // 16, WIDTH // 16)
        assert abs(tok_frac - pix_frac) < 0.15, "token 覆盖率与像素占比偏差过大"
        import cv2
        frame0 = ((video[:, 0].permute(1, 2, 0) + 1) / 2 * 255).byte().numpy().copy()
        m0 = mask[0].repeat_interleave(16, 0).repeat_interleave(16, 1)
        frame0[m0 > 0] = (frame0[m0 > 0] * 0.5 + torch.tensor([0., 255., 0.]).numpy() * 0.5).astype(np.uint8)
        cv2.imwrite("control_mask_selftest.png", cv2.cvtColor(frame0, cv2.COLOR_RGB2BGR))
        print("  可视化: control_mask_selftest.png（绿色覆盖=mask 命中区域）")
        print("  PASS")
        return

    device = "cuda"
    vae = AutoencoderKLCogVideoX.from_pretrained(args.model_id, subfolder="vae",
                                                 torch_dtype=torch.float32).to(device)

    uuids = [u for i, u in enumerate(uuids) if i % args.num_shards == args.shard_idx]
    if args.limit:
        uuids = uuids[:args.limit]
    print(f"[shard {args.shard_idx}/{args.num_shards}] 待编码 {len(uuids)} 个")

    dirs = {name: os.path.join(args.out_dir, name)
            for name in ("mesh_color_latents", "mesh_color_images_latents", "control_masks")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    stats = {"ok": 0, "skip": 0, "error": 0}
    for i, u in enumerate(uuids):
        key = uuid2key[u]
        out_v = os.path.join(dirs["mesh_color_latents"], f"{u}.pt")
        out_i = os.path.join(dirs["mesh_color_images_latents"], f"{u}.pt")
        out_m = os.path.join(dirs["control_masks"], f"{u}.pt")
        if os.path.exists(out_v) and os.path.exists(out_i) and os.path.exists(out_m):
            stats["skip"] += 1
            continue
        try:
            mp4 = os.path.join(args.mesh_color_root, key, "mesh_color.mp4")
            if not os.path.exists(mp4):
                raise FileNotFoundError(f"缺少 {mp4}（先生成 mesh_color 视频）")
            video, image = preprocess_control_video(mp4)
            v_lat = vae._encode(video.unsqueeze(0).to(device)).squeeze(0).cpu()
            i_lat = vae._encode(image.unsqueeze(0).to(device)).squeeze(0).cpu()
            torch.save(v_lat, out_v)
            torch.save(i_lat, out_i)
            torch.save(control_mask_from_video(video), out_m)
            stats["ok"] += 1
        except Exception as e:
            stats["error"] += 1
            print(f"  [error] {u} ({key}): {repr(e)[:200]}")
        if (i + 1) % 200 == 0:
            print(f"  进度 {i+1}/{len(uuids)}: {stats}")
    print(f"\n[shard {args.shard_idx}] 完成: {stats}")


if __name__ == "__main__":
    main()
