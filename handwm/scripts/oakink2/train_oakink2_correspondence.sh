#!/usr/bin/env bash
# E5: OakInk2 correspondence 训练（与 M3 同配方：双向+mask 门控、struct_align_weight=0、无 --random_mask；
# 数据 = data/oakink2_train_latents（3000 train 单位，前 3000 行 = 官方口径划分））。
# 前置: P1-P5 全部完成 + gen_oakink2_filelists.py。
# 用法: bash scripts/oakink2/train_oakink2_correspondence.sh   (先 smoke 验证)
set -e
cd "$(dirname "$0")/../.."

# Honor the documented PYTHON/PY override: resolve `accelerate` from the same
# environment as $PYTHON (a venv's bin dir is usually not on PATH).
PYBIN=${PYTHON:-${PY:-python}}
ACCELERATE="$(dirname "$PYBIN")/accelerate"
[ -x "$ACCELERATE" ] || ACCELERATE=accelerate

GPU_IDS=${GPU_IDS:-0,1,2,3,4,5,6,7}
PORT=29514
CTL_DIR="data/oakink2_train_latents"

export TORCHDYNAMO_VERBOSE=1
export WANDB_MODE="offline"
export NCCL_P2P_DISABLE=1
export TORCH_NCCL_ENABLE_MONITORING=0

LEARNING_RATE=1e-4
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-100000}
TRAIN_BATCH_SIZE=4
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-1000}

output_dir="./exps/$(date +%Y%m%d_%H%M%S)_oakink2_correspondence/"
mkdir -p $output_dir $output_dir/logs

"$ACCELERATE" launch --config_file ./accelerate_configs/deepspeed_no_offload.yaml --gpu_ids $GPU_IDS \
  --main_process_port $PORT \
  training/cogvideox_image_to_video_correspondence_sft.py \
  --pretrained_model_name_or_path ckpts/CogVideoX-5b-I2V \
  --data_root $CTL_DIR \
  --caption_column train_filelist/prompts.txt \
  --video_column train_filelist/videos.txt \
  --image_column train_filelist/images.txt \
  --control_column train_filelist/controls.txt \
  --control_image_column train_filelist/control_images.txt \
  --control_mask_column train_filelist/control_masks.txt \
  --struct_target_column train_filelist/struct_targets.txt \
  --initial_frames_num 1 \
  --load_tensors \
  --num_tracking_blocks 12 \
  --height_buckets 480 --width_buckets 720 \
  --height 480 --width 720 \
  --frame_buckets 49 \
  --dataloader_num_workers 6 \
  --pin_memory \
  --seed 42 \
  --mixed_precision bf16 \
  --output_dir $output_dir \
  --max_num_frames 49 \
  --train_batch_size $TRAIN_BATCH_SIZE \
  --max_train_steps $MAX_TRAIN_STEPS \
  --checkpointing_steps $CHECKPOINT_STEPS \
  --gradient_accumulation_steps 1 \
  --gradient_checkpointing \
  --learning_rate $LEARNING_RATE \
  --lr_scheduler cosine_with_restarts \
  --lr_warmup_steps 100 \
  --lr_num_cycles 1 \
  --enable_slicing \
  --enable_tiling \
  --optimizer adamw \
  --beta1 0.9 \
  --beta2 0.95 \
  --weight_decay 0.001 \
  --noised_image_dropout 0.05 \
  --struct_align_weight 0 \
  --struct_align_t_max 1000 \
  --max_grad_norm 1.0 \
  --allow_tf32 \
  --report_to wandb \
  --resume_from_checkpoint "latest" \
  --nccl_timeout 2400
