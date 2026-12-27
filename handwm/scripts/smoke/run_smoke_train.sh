#!/usr/bin/env bash
# Smoke training: 3 steps, 1 GPU, batch 1, no deepspeed, demo-resources dataset.
# Entry: training/cogvideox_image_to_video_correspondence_sft.py (same as the
# paper-exact snapshots, but MAX_TRAIN_STEPS/CHECKPOINT_STEPS/batch overridden).
# Prereqs: ckpts/CogVideoX-5b-I2V + data/smoke_train_latents (scripts/smoke/prepare_smoke_latents.py).
# Usage: bash scripts/smoke/run_smoke_train.sh [GPU_ID] [STEPS]
set -e
cd "$(dirname "$0")/../.."   # handwm/

GPU_ID=${1:-1}
STEPS=${2:-3}
PORT=${PORT:-29611}

# resolve `accelerate` from the same environment as $PYTHON (fall back to PATH);
# the venv's bin dir is usually NOT on PATH when the smoke orchestrator passes
# PYTHON=.../venv/bin/python
PYBIN=${PYTHON:-python}
ACCELERATE="$(dirname "$PYBIN")/accelerate"
[ -x "$ACCELERATE" ] || ACCELERATE=accelerate

export WANDB_MODE="offline"
export TORCH_NCCL_ENABLE_MONITORING=0

TRAIN_BATCH_SIZE=1
CHECKPOINT_STEPS=$STEPS   # save a checkpoint on the final step

output_dir="./exps/smoke_dexycb_correspondence/"
rm -rf "$output_dir"
mkdir -p "$output_dir"logs

echo "[smoke-train] gpu=$GPU_ID steps=$STEPS -> $output_dir"
CUDA_VISIBLE_DEVICES=$GPU_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$ACCELERATE" launch --config_file ./accelerate_configs/single_gpu.yaml \
  training/cogvideox_image_to_video_correspondence_sft.py \
  --pretrained_model_name_or_path ckpts/CogVideoX-5b-I2V \
  --data_root data/smoke_train_latents \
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
  --dataloader_num_workers 2 \
  --pin_memory \
  --skip_validation \
  --seed 42 \
  --mixed_precision bf16 \
  --output_dir $output_dir \
  --max_num_frames 49 \
  --train_batch_size $TRAIN_BATCH_SIZE \
  --max_train_steps $STEPS \
  --checkpointing_steps $CHECKPOINT_STEPS \
  --gradient_accumulation_steps 1 \
  --gradient_checkpointing \
  --learning_rate 1e-4 \
  --lr_scheduler cosine_with_restarts \
  --lr_warmup_steps 0 \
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
  --nccl_timeout 600 2>&1 | tee "$output_dir/logs/train_smoke.log"

echo "[smoke-train] done. Checkpoints:"
ls -d "$output_dir"checkpoint-* 2>/dev/null
