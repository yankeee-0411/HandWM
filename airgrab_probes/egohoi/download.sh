#!/bin/bash
# Download EgoHOI weights (Wan2.1-I2V-14B-720P base + egohoi finetuned checkpoint)
set -u
PROXY="${HTTP_PROXY:-}"   # optional proxy; empty by default
BASE="https://huggingface.co/edisondd/egohoi_ckpt/resolve/main"
DEST=${EGOHOI_ASSETS_ROOT:-../EgoHOI_assets}
mkdir -p "$DEST/Wan2.1-I2V-14B-720P" "$DEST/egohoi_checkpoint"

ARIA="aria2c -c -x 16 -s 16 -k 20M ${PROXY:+--http-proxy=$PROXY --all-proxy=$PROXY} --retry-wait=5 --max-tries=0 --console-log-level=warn --summary-interval=60"

declare -a FILES=(
  "Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00001-of-00007.safetensors"
  "Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00002-of-00007.safetensors"
  "Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00003-of-00007.safetensors"
  "Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00004-of-00007.safetensors"
  "Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00005-of-00007.safetensors"
  "Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00006-of-00007.safetensors"
  "Wan2.1-I2V-14B-720P/diffusion_pytorch_model-00007-of-00007.safetensors"
  "Wan2.1-I2V-14B-720P/diffusion_pytorch_model.safetensors.index.json"
  "Wan2.1-I2V-14B-720P/config.json"
  "Wan2.1-I2V-14B-720P/Wan2.1_VAE.pth"
  "Wan2.1-I2V-14B-720P/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
  "Wan2.1-I2V-14B-720P/models_t5_umt5-xxl-enc-bf16.pth"
  "egohoi_checkpoint/mp_rank_00_model_states.pt"
)

for f in "${FILES[@]}"; do
  echo "=== $(date '+%F %T') START $f ==="
  $ARIA -d "$DEST/$(dirname "$f")" -o "$(basename "$f")" "$BASE/$f" && \
    echo "=== $(date '+%F %T') DONE  $f ===" || \
    echo "=== $(date '+%F %T') FAIL  $f ==="
done
echo "=== $(date '+%F %T') ALL DOWNLOADS FINISHED ==="
