"""Build a minimal one-sample training dataset from the bundled demo resources.

Smoke-test helper for the correspondence training pipeline. It reuses the
shipped encoder preprocessing verbatim:

- control (mesh_color) latents + token masks:
  appearance_gen/utils/encode_mesh_color_latents.py (preprocess_control_video,
  control_mask_from_video, same VAE._encode fp32 path)
- target video/image latents: the same preprocessing as
  appearance_gen/utils/encode_feather_latents.py (frame_buckets=[49], 480x720,
  x/255 + Normalize(0.5, 0.5), vae._encode fp32)
- prompt embeds: the T5 recipe of training/prepare_dataset_dexycb.py
  (T5Tokenizer, padding=max_length, max_length=226)

Output layout (mirrors data/dexycb_train_latents_deblur_orig/, consumed by
training/cogvideox_image_to_video_correspondence_sft.py with --load_tensors):

  <out_dir>/
    video_latents/<uuid>.pt            (32, 13, 60, 90) fp32
    image_latents/<uuid>.pt            (32, 1, 60, 90)  fp32
    prompt_embeds/<uuid>.pt            (1, 226, 4096)
    mesh_color_latents/<uuid>.pt       (32, 13, 60, 90) fp32
    mesh_color_images_latents/<uuid>.pt(32, 1, 60, 90)  fp32
    control_masks/<uuid>.pt            (13, 30, 45)     uint8
    train_filelist/{prompts,videos,images,controls,control_images,
                    control_masks,struct_targets}.txt

Usage (handwm/ env, from handwm/):
  CUDA_VISIBLE_DEVICES=1 python scripts/smoke/prepare_smoke_latents.py \
      --model_path ckpts/CogVideoX-5b-I2V --out_dir data/smoke_train_latents
"""
import argparse
import os
import sys

import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
repo_dir = os.path.abspath(os.path.join(current_dir, "..", ".."))
sys.path.insert(0, repo_dir)  # for the encoder import below

from diffusers import AutoencoderKLCogVideoX
import decord  # isort:skip  # must come after diffusers, otherwise segfault
from torchvision.transforms import Compose, Lambda, Normalize
from torchvision.transforms.functional import resize
from transformers import T5EncoderModel, T5Tokenizer

# Shipped encoder functions are imported from the repo (no duplication).
from appearance_gen.utils.encode_mesh_color_latents import (  # noqa: E402
    HEIGHT,
    N_FRAMES,
    WIDTH,
    control_mask_from_video,
    preprocess_control_video,
)

UUID = "demo_w0"


def preprocess_target_video(video_path):
    """Same preprocessing as encode_feather_latents.py / prepare_dataset_dexycb RGB branch."""
    reader = decord.VideoReader(uri=video_path)
    num_frames = len(reader)
    frame_indices = list(range(0, num_frames, num_frames // N_FRAMES))
    frames = torch.from_numpy(reader.get_batch(frame_indices[:N_FRAMES]).asnumpy()).float()
    frames = frames[:N_FRAMES].permute(0, 3, 1, 2).contiguous()  # (T, C, H, W)

    video_transforms = Compose([
        Lambda(lambda x: x / 255.0),
        Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
    ])
    frames_resized = torch.stack([resize(f, (HEIGHT, WIDTH)) for f in frames], dim=0)
    frames = torch.stack([video_transforms(f) for f in frames_resized], dim=0)

    video = frames.permute(1, 0, 2, 3)       # (C, F, H, W)
    image = frames[:1].permute(1, 0, 2, 3)   # (C, 1, H, W)
    return video, image


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="ckpts/CogVideoX-5b-I2V")
    p.add_argument("--demo_dir", default="val_resources/demo")
    p.add_argument("--out_dir", default="data/smoke_train_latents")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    video_mp4 = os.path.join(args.demo_dir, "val_video.mp4")
    control_mp4 = os.path.join(args.demo_dir, "val_mesh_color.mp4")
    prompt_txt = os.path.join(args.demo_dir, "prompts.txt")
    for f in (video_mp4, control_mp4, prompt_txt):
        if not os.path.exists(f):
            raise FileNotFoundError(f)

    caption = open(prompt_txt).read().strip().splitlines()[0]
    print(f"[smoke-data] caption: {caption[:80]}...")

    device = args.device
    vae = AutoencoderKLCogVideoX.from_pretrained(
        args.model_path, subfolder="vae", torch_dtype=torch.float32).to(device)

    # --- target video/image latents (training target = GT video) ---
    video, image = preprocess_target_video(video_mp4)
    video_lat = vae._encode(video.unsqueeze(0).to(device)).squeeze(0).cpu()
    image_lat = vae._encode(image.unsqueeze(0).to(device)).squeeze(0).cpu()
    print(f"[smoke-data] video_latents {tuple(video_lat.shape)}  image_latents {tuple(image_lat.shape)}")

    # --- control (mesh_color) latents + first-frame latent + non-black token mask ---
    ctrl_video, ctrl_image = preprocess_control_video(control_mp4)
    ctrl_lat = vae._encode(ctrl_video.unsqueeze(0).to(device)).squeeze(0).cpu()
    ctrl_img_lat = vae._encode(ctrl_image.unsqueeze(0).to(device)).squeeze(0).cpu()
    ctrl_mask = control_mask_from_video(ctrl_video)
    print(f"[smoke-data] control_latents {tuple(ctrl_lat.shape)}  control_mask {tuple(ctrl_mask.shape)} "
          f"(non-zero frac {ctrl_mask.float().mean().item():.4f})")

    del vae
    torch.cuda.empty_cache()

    # --- prompt embeds (T5 recipe of training/prepare_dataset_dexycb.py) ---
    tokenizer = T5Tokenizer.from_pretrained(args.model_path, subfolder="tokenizer")
    text_encoder = T5EncoderModel.from_pretrained(
        args.model_path, subfolder="text_encoder", torch_dtype=torch.float32).to(device)
    text_inputs = tokenizer(
        [caption], padding="max_length", max_length=226, truncation=True,
        add_special_tokens=True, return_tensors="pt")
    prompt_embeds = text_encoder(text_inputs.input_ids.to(device))[0].cpu()
    print(f"[smoke-data] prompt_embeds {tuple(prompt_embeds.shape)}")
    del text_encoder
    torch.cuda.empty_cache()

    # --- write layout ---
    dirs = {
        "video_latents": video_lat,
        "image_latents": image_lat,
        "prompt_embeds": prompt_embeds,
        "mesh_color_latents": ctrl_lat,
        "mesh_color_images_latents": ctrl_img_lat,
    }
    for name, tensor in dirs.items():
        d = os.path.join(args.out_dir, name)
        os.makedirs(d, exist_ok=True)
        torch.save(tensor, os.path.join(d, f"{UUID}.pt"))
    mask_dir = os.path.join(args.out_dir, "control_masks")
    os.makedirs(mask_dir, exist_ok=True)
    torch.save(ctrl_mask, os.path.join(mask_dir, f"{UUID}.pt"))

    fl_dir = os.path.join(args.out_dir, "train_filelist")
    os.makedirs(fl_dir, exist_ok=True)
    # struct target: reuse the video latent (weight struct_align_weight=0 in the
    # smoke run, so this column is loaded but never used by the loss).
    #
    # NOTE on path conventions (training/dataset.py:resolve_filelist_entry):
    # every filelist column — including prompts.txt, which --load_tensors reads
    # as prompt-embed .pt paths — is resolved as absolute or --data_root-relative.
    # We write ABSOLUTE paths (the released generators' convention) so the
    # filelist works from any CWD.
    out_abs = os.path.abspath(args.out_dir)
    columns = {
        "prompts.txt": "prompt_embeds",
        "videos.txt": "video_latents",
        "images.txt": "image_latents",
        "controls.txt": "mesh_color_latents",
        "control_images.txt": "mesh_color_images_latents",
        "control_masks.txt": "control_masks",
        "struct_targets.txt": "video_latents",
    }
    for fname, sub in columns.items():
        with open(os.path.join(fl_dir, fname), "w") as f:
            f.write(f"{os.path.join(out_abs, sub, UUID + '.pt')}\n")

    print(f"[smoke-data] done -> {args.out_dir} (1 sample: {UUID})")


if __name__ == "__main__":
    main()
