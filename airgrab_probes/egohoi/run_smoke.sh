#!/bin/bash
# EgoHOI single-clip smoke inference
set -u
A=${EGOHOI_ASSETS_ROOT:-../EgoHOI_assets}
PY=python
cd "${EGOHOI_ROOT:-../EgoHOI}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
export PYTHONUNBUFFERED=1

$PY egohoi/inference.py \
  --dataset_path examples \
  --split val \
  --clip_id clip-001947 \
  --output_path outputs/smoke/clip-001947.mp4 \
  --dit_path "$A/Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00001-of-00007.safetensors,$A/Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00002-of-00007.safetensors,$A/Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00003-of-00007.safetensors,$A/Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00004-of-00007.safetensors,$A/Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00005-of-00007.safetensors,$A/Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00006-of-00007.safetensors,$A/Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00007-of-00007.safetensors" \
  --text_encoder_path "$A/Wan2.1-I2V-14B-720P/models_t5_umt5-xxl-enc-bf16.pth" \
  --vae_path "$A/Wan2.1-I2V-14B-720P/Wan2.1_VAE.pth" \
  --image_encoder_path "$A/Wan2.1-I2V-14B-720P/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --checkpoint "$A/egohoi_checkpoint/mp_rank_00_model_states.pt" \
  --num_frames 81 \
  --height 480 \
  --width 480 \
  --output_fps 24 \
  --torch_dtype bf16
