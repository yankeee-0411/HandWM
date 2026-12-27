#!/usr/bin/env bash
# E5 smoke: OakInk2 correspondence 训练管线验证（8 单位 / 20 步）。
# 前置: run_latents_oakink2.sh --limit 8 + gen_oakink2_filelists.py --train_smoke 8
# 验收: exps/<ts>_oakink2_correspondence_smoke/checkpoint-20/transformer/config.json 存在且
#       use_bidirectional/use_mask_gate 正确；loss 有限；日志无 dataloader 报错。
# 用法: bash scripts/oakink2/train_oakink2_correspondence_smoke.sh   (GPU_IDS/PORT 在下方改)
set -e
cd "$(dirname "$0")/../.."

# Honor the documented PYTHON/PY override: resolve `accelerate` from the same
# environment as $PYTHON (a venv's bin dir is usually not on PATH).
PYBIN=${PYTHON:-${PY:-python}}
ACCELERATE="$(dirname "$PYBIN")/accelerate"
[ -x "$ACCELERATE" ] || ACCELERATE=accelerate

GPU_IDS=${GPU_IDS:-0,1,2,3,4,5,6,7}
PORT=29515
CTL_DIR="data/oakink2_train_latents"

export WANDB_MODE="offline"
export NCCL_P2P_DISABLE=1
export TORCH_NCCL_ENABLE_MONITORING=0

output_dir="./exps/$(date +%Y%m%d_%H%M%S)_oakink2_correspondence_smoke/"
mkdir -p $output_dir $output_dir/logs

"$ACCELERATE" launch --config_file ./accelerate_configs/deepspeed_no_offload.yaml --gpu_ids $GPU_IDS \
  --main_process_port $PORT \
  training/cogvideox_image_to_video_correspondence_sft.py \
  --pretrained_model_name_or_path ckpts/CogVideoX-5b-I2V \
  --data_root $CTL_DIR \
  --caption_column train_filelist_smoke/prompts.txt \
  --video_column train_filelist_smoke/videos.txt \
  --image_column train_filelist_smoke/images.txt \
  --control_column train_filelist_smoke/controls.txt \
  --control_image_column train_filelist_smoke/control_images.txt \
  --control_mask_column train_filelist_smoke/control_masks.txt \
  --struct_target_column train_filelist_smoke/struct_targets.txt \
  --initial_frames_num 1 \
  --load_tensors \
  --num_tracking_blocks 12 \
  --height_buckets 480 --width_buckets 720 \
  --height 480 --width 720 \
  --frame_buckets 49 \
  --dataloader_num_workers 2 \
  --pin_memory \
  --seed 42 \
  --mixed_precision bf16 \
  --output_dir $output_dir \
  --max_num_frames 49 \
  --train_batch_size 4 \
  --max_train_steps 20 \
  --checkpointing_steps 20 \
  --gradient_accumulation_steps 1 \
  --gradient_checkpointing \
  --learning_rate 1e-4 \
  --lr_scheduler cosine_with_restarts \
  --lr_warmup_steps 5 \
  --lr_num_cycles 1 \
  --enable_slicing \
  --enable_tiling \
  --optimizer adamw \
  --beta1 0.9 \
  --beta2 0.95 \
  --weight_decay 0.001 \
  --noised_image_dropout 0.05 \
  --struct_align_weight 0 \
  --max_grad_norm 1.0 \
  --allow_tf32 \
  --report_to wandb \
  --nccl_timeout 2400
echo "SMOKE DONE: $output_dir"
