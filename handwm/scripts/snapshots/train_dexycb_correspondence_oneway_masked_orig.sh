#!/usr/bin/env bash
# E3 (ablation B): DROP bidirectional interaction (no gen->control feedback), KEEP the non-black mask gate.
# Single-variable对照 M3 (corr_orig): same data (--data_root = data/dexycb_train_latents_deblur_orig, orig GT),
# same hyper-params; the ONLY mechanism difference is --oneway_masked
# (use_bidirectional=False is persisted into checkpoint config.json -> inference zero-change;
#  unlike --oneway_full, the mask column keeps gating the psi injection).
# Eval: use run_eval_full_suite_corr_oneway_masked_orig.sh.
# Usage: bash scripts/snapshots/train_dexycb_correspondence_oneway_masked_orig.sh   (override: MAX_TRAIN_STEPS=30 for smoke)
set -e
cd "$(dirname "$0")/../.."

# Honor the documented PYTHON/PY override: resolve `accelerate` from the same
# environment as $PYTHON (a venv's bin dir is usually not on PATH).
PYBIN=${PYTHON:-${PY:-python}}
ACCELERATE="$(dirname "$PYBIN")/accelerate"
[ -x "$ACCELERATE" ] || ACCELERATE=accelerate

GPU_IDS=0,1,2,3,4,5,6,7   # training GPUs (edit here)
PORT=29513   # change when running several jobs in parallel

CTL_DIR="data/dexycb_train_latents_deblur_orig"   # mesh_color latents/masks and train_filelist (orig GT, same as M3)

export TORCHDYNAMO_VERBOSE=1
export WANDB_MODE="offline"
export NCCL_P2P_DISABLE=1
export TORCH_NCCL_ENABLE_MONITORING=0

LEARNING_RATE=1e-4
LR_SCHEDULE=cosine_with_restarts
OPTIMIZER=adamw
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-100000}
TRAIN_BATCH_SIZE=4
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-1000}
WARMUP_STEPS=100
STRUCT_ALIGN_WEIGHT=${STRUCT_ALIGN_WEIGHT:-0}     # L_struct weight (keep 0, same as M3)
STRUCT_ALIGN_T_MAX=${STRUCT_ALIGN_T_MAX:-1000}    # apply L_struct only at low t; 1000 = all timesteps

# output_dir 钉死为首次启动的目录：--resume_from_checkpoint "latest" 只在 output_dir 内找
# checkpoint，守护重启换目录会从 0 步重训（2026-10-14 踩坑后修正）
output_dir="./exps/20261013_165258_dexycb_correspondence_oneway_masked_orig/"

mkdir -p $output_dir
mkdir -p $output_dir"logs"

VAL_PROMPT=$(cat val_resources/comb_val_dexycb/val_prompt.txt)


"$ACCELERATE" launch --config_file ./accelerate_configs/deepspeed_no_offload.yaml --gpu_ids $GPU_IDS \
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
  --dataloader_num_workers 16 \
  --pin_memory \
  --validation_prompt "$VAL_PROMPT" \
  --validation_images ./val_resources/comb_val_dexycb/val_image.jpg \
  --control_map_path ./val_resources/comb_val_dexycb/val_mesh_color.mp4 \
  --validation_prompt_separator ::: \
  --num_validation_videos 1 \
  --validation_epochs 1 \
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
  --lr_scheduler $LR_SCHEDULE \
  --lr_warmup_steps $WARMUP_STEPS \
  --lr_num_cycles 1 \
  --enable_slicing \
  --enable_tiling \
  --optimizer $OPTIMIZER \
  --beta1 0.9 \
  --beta2 0.95 \
  --weight_decay 0.001 \
  --noised_image_dropout 0.05 \
  --struct_align_weight $STRUCT_ALIGN_WEIGHT \
  --struct_align_t_max $STRUCT_ALIGN_T_MAX \
  --max_grad_norm 1.0 \
  --allow_tf32 \
  --report_to wandb \
  --resume_from_checkpoint "latest" \
  --nccl_timeout 2400 \
  --oneway_masked
  # > $output_dir"logs/train_correspondence.log" 2>&1 &
