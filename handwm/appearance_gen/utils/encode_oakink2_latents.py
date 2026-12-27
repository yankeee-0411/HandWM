"""OakInk2 全流 latents 编码（uuid 化，correspondence + comb 双管线共用）。

为 data/oakink2_train_latents 产出每单位（oakink2_videos.txt 行序，uuid = uuid5(相对路径)）:
  video_latents/ image_latents/                 <- data/oakink2_clips/{u}/video.mp4
  mesh_color_latents/ mesh_color_images_latents/ control_masks/   <- mesh_color.mp4（correspondence 控制流）
  seg_mask_latents/ seg_mask_image_latents/     <- processed_seg_mask/output_seg.mp4（struct target + comb 条件）
  hand_keypoints_latents/ hand_keypoints_image_latents/   <- processed_hand_keypoints/output_hand.mp4（comb 条件）
  depth_latents/ depth_image_latents/           <- processed_depth/color.mp4（comb 条件；E4 需要，缺文件则跳过该流）
  prompt_embeds/ prompts/                       <- oakink2_prompt.jsonl（T5, max_length=226）
预处理逐行复用 encode_feather_latents.preprocess_rgb_video 与
encode_mesh_color_latents.preprocess_control_video / control_mask_from_video
（即 training/dataset.py 的 HOIVideoDatasetResizing / 条件分支口径：480x720、49 帧、/255+Normalize）。
台账: units_index.jsonl（uuid <-> seq/serial/clip/row/is_val/frame_ids）。

用法（PAM 环境，每分片一卡）:
  CUDA_VISIBLE_DEVICES=0 python appearance_gen/utils/encode_oakink2_latents.py --shard_idx 0 --num_shards 8
  # smoke: --limit 4
"""
import argparse
import json
import os
import sys
import uuid as uuid_mod

import torch
from diffusers import AutoencoderKLCogVideoX
from transformers import T5EncoderModel, T5Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encode_feather_latents import preprocess_rgb_video  # noqa: E402
from encode_mesh_color_latents import (  # noqa: E402
    control_mask_from_video,
    preprocess_control_video,
)

VIDEO_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oakink2_videos.txt")
CLIPS_ROOT = "data/oakink2_clips"
MESH_COLOR_ROOT = "data/oakink2_mesh_color"
COND_SEG_ROOT = "data/oakink2_cond/processed_seg_mask"
COND_HAND_ROOT = "data/oakink2_cond/processed_hand_keypoints"
COND_DEPTH_ROOT = "data/oakink2_cond/processed_depth"
PROMPT_JSONL = "oakink2_prompt.jsonl"
OUT_DIR = "data/oakink2_train_latents"
MODEL_ID = "ckpts/CogVideoX-5b-I2V"
UUID_NAMESPACE = "oakink2-pam"

ALL_STREAMS = ("video", "image", "mesh_color", "mesh_color_image", "control_mask",
               "seg", "seg_image", "hand", "hand_image", "depth", "depth_image",
               "prompt_embed", "prompt_txt")


def unit_rel(unit):
    return "{}/{}/{}".format(unit[1], unit[2], unit[3])


def unit_uuid(unit):
    return str(uuid_mod.uuid5(uuid_mod.NAMESPACE_URL, UUID_NAMESPACE + ":" + unit_rel(unit)))


def parse_units():
    from oakink2_clips_gen import parse_units  # 复用同一行序/划分逻辑
    return parse_units()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=OUT_DIR)
    p.add_argument("--clips_root", default=CLIPS_ROOT)
    p.add_argument("--mesh_color_root", default=MESH_COLOR_ROOT)
    p.add_argument("--prompt_jsonl", default=PROMPT_JSONL)
    p.add_argument("--model_id", default=MODEL_ID)
    p.add_argument("--streams", nargs="*", default=None,
                   help="只编码指定流（缺省全部）；可选: " + " ".join(ALL_STREAMS))
    p.add_argument("--only_val", action="store_true")
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="只处理前 N 个单位（smoke）")
    args = p.parse_args()

    streams = set(args.streams) if args.streams else set(ALL_STREAMS)
    units = parse_units()
    if args.only_val:
        units = [u for u in units if u[4]]
    units = [u for i, u in enumerate(units) if i % args.num_shards == args.shard_idx]
    if args.limit:
        units = units[:args.limit]
    print("[shard {}/{}] 待编码 {} 个单位".format(args.shard_idx, args.num_shards, len(units)))

    device = "cuda"
    need_vae = bool(streams & set(ALL_STREAMS) - {"prompt_embed", "prompt_txt"})
    need_t5 = bool(streams & {"prompt_embed"})
    vae = t5 = tok = None
    if need_vae:
        # bf16 计算（2026-10-16）：共享 GPU 显存受限，fp32 全视频编码需 ~77GB 会 OOM；
        # 存储仍转 fp32，与既有 latent 文件格式一致。
        vae = AutoencoderKLCogVideoX.from_pretrained(args.model_id, subfolder="vae",
                                                     torch_dtype=torch.bfloat16).to(device)
        # 共享 GPU 显存受限：分片+分块编码（bf16），显存从 ~50GB 降至数 GB
        vae.enable_slicing()
        vae.enable_tiling()
    if need_t5:
        tok = T5Tokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
        t5 = T5EncoderModel.from_pretrained(args.model_id, subfolder="text_encoder",
                                            torch_dtype=torch.float32).to(device)

    caption_map = {}
    if need_t5 or "prompt_txt" in streams:
        for line in open(args.prompt_jsonl):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            caption_map[rec["video_path"]] = rec["response"].strip()

    def out_path(name, uuid):
        sub = {"video": "video_latents", "image": "image_latents",
               "mesh_color": "mesh_color_latents", "mesh_color_image": "mesh_color_images_latents",
               "control_mask": "control_masks",
               "seg": "seg_mask_latents", "seg_image": "seg_mask_image_latents",
               "hand": "hand_keypoints_latents", "hand_image": "hand_keypoints_image_latents",
               "depth": "depth_latents", "depth_image": "depth_image_latents",
               "prompt_embed": "prompt_embeds", "prompt_txt": "prompts"}[name]
        return os.path.join(args.out_dir, sub, uuid + (".pt" if name != "prompt_txt" else ".txt"))

    def vae_encode(t):
        # 公共 encode API：走 use_tiling/use_slicing 分派（_encode 内部直通会绕过，导致
        # 全内存激活在共享卡上 OOM/龟速）。latent 格式不变（mean+logvar 32 通道）。
        t = t.to(device=device, dtype=next(vae.parameters()).dtype)
        return vae.encode(t.unsqueeze(0)).latent_dist.parameters.squeeze(0).float().cpu()

    index_path = os.path.join(args.out_dir, "units_index.jsonl")
    os.makedirs(args.out_dir, exist_ok=True)
    for sub in ("video_latents", "image_latents", "mesh_color_latents", "mesh_color_images_latents",
                "control_masks", "seg_mask_latents", "seg_mask_image_latents",
                "hand_keypoints_latents", "hand_keypoints_image_latents",
                "depth_latents", "depth_image_latents", "prompt_embeds", "prompts"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)
    stats = {"ok": 0, "skip": 0, "partial": 0, "error": 0}
    idx_f = open(index_path, "a")
    for n, unit in enumerate(units):
        seq, serial, clip = unit[1], unit[2], unit[3]
        uuid = unit_uuid(unit)
        rel = unit_rel(unit)
        base = os.path.join(args.clips_root, rel)
        mp4_gt = os.path.join(base, "video.mp4")
        mp4_mc = os.path.join(args.mesh_color_root, rel, "mesh_color.mp4")
        mp4_seg = os.path.join(COND_SEG_ROOT, seq, serial, str(clip), "output_seg.mp4")
        mp4_hand = os.path.join(COND_HAND_ROOT, seq, serial, str(clip), "output_hand.mp4")
        mp4_dep = os.path.join(COND_DEPTH_ROOT, seq, serial, str(clip), "masked_color.mp4")   # DepthCrafter 无遮蔽分支产出名

        # 幂等：目标流全部存在则跳过
        todo = {s: out_path(s, uuid) for s in streams}
        missing = {s: fp for s, fp in todo.items() if not os.path.exists(fp)}
        if not missing:
            stats["skip"] += 1
            continue
        try:
            err = None
            # GT RGB 流
            if ("video" in missing or "image" in missing) and os.path.exists(mp4_gt):
                video, image = preprocess_rgb_video(mp4_gt)
                if "video" in missing:
                    torch.save(vae_encode(video), todo["video"])
                if "image" in missing:
                    torch.save(vae_encode(image), todo["image"])
            elif "video" in missing or "image" in missing:
                err = "缺少 " + mp4_gt
            # 控制流
            if err is None and (("mesh_color" in missing) or ("control_mask" in missing)):
                if os.path.exists(mp4_mc):
                    video, image = preprocess_control_video(mp4_mc)
                    if "mesh_color" in missing:
                        torch.save(vae_encode(video), todo["mesh_color"])
                    if "mesh_color_image" in missing:
                        torch.save(vae_encode(image), todo["mesh_color_image"])
                    if "control_mask" in missing:
                        torch.save(control_mask_from_video(video), todo["control_mask"])
                else:
                    err = "缺少 " + mp4_mc
            elif err is None and "mesh_color_image" in missing and os.path.exists(mp4_mc):
                video, image = preprocess_control_video(mp4_mc)
                torch.save(vae_encode(image), todo["mesh_color_image"])
            # seg / hand / depth 条件流（条件视频预处理与控制流同式）
            for s, mp4 in (("seg", mp4_seg), ("hand", mp4_hand), ("depth", mp4_dep)):
                lat, img = ("seg", "seg_image") if s == "seg" else ((s, s + "_image") if s == "hand" else ("depth", "depth_image"))
                if err is None and (lat in missing or img in missing):
                    if os.path.exists(mp4):
                        video, image = preprocess_control_video(mp4)
                        if lat in missing:
                            torch.save(vae_encode(video), todo[lat])
                        if img in missing:
                            torch.save(vae_encode(image), todo[img])
                    else:
                        # depth 仅 E4 需要，缺文件不视为单位失败，落 partial
                        if s == "depth":
                            err = "partial(depth 缺: %s)" % mp4
                        else:
                            err = "缺少 " + mp4
            # caption
            if err is None and ("prompt_embed" in missing or "prompt_txt" in missing):
                vp = "data/oakink2_clips/{}/video.mp4".format(rel)
                cap = caption_map.get(vp)
                if cap is None:
                    err = "caption 缺失: " + vp
                else:
                    if "prompt_txt" in missing:
                        with open(todo["prompt_txt"], "w") as f:
                            f.write(cap)
                    if "prompt_embed" in missing:
                        ti = tok([cap], padding="max_length", max_length=226,
                                 truncation=True, add_special_tokens=True, return_tensors="pt")
                        pe = t5(ti.input_ids.to(device))[0].to(dtype=torch.float32, device="cpu")
                        torch.save(pe, todo["prompt_embed"])
            if err:
                if "OutOfMemoryError" in err or "CUDA out of memory" in err:
                    stats["oom"] = stats.get("oom", 0) + 1
                    print("  [oom-skip] {}: 显存不足，下轮重试".format(rel), flush=True)
                    torch.cuda.empty_cache()
                    continue
                if err.startswith("partial"):
                    stats["partial"] += 1
                    if n % 50 == 0:
                        print("  [partial] {}: {}".format(rel, err))
                    continue
                raise RuntimeError(err)
            stats["ok"] += 1
            idx_f.write(json.dumps(dict(uuid=uuid, rel=rel, seq=seq, serial=serial,
                                        clip=clip, row=unit[0], is_val=unit[4])) + "\n")
        except Exception as e:  # noqa: BLE001
            stats["error"] += 1
            print("  [error] {}: {}".format(rel, repr(e)[:180]))
        if (n + 1) % 100 == 0:
            idx_f.flush()
            print("  进度 {}/{}: {}".format(n + 1, len(units), stats))
    idx_f.close()
    print("\n[shard {}] 完成: {}  台账->{}".format(args.shard_idx, stats, index_path))


if __name__ == "__main__":
    main()
