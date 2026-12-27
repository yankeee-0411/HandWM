#!/usr/bin/env bash
# Dataset variant: --data_root = data/dexycb_train_latents_deblur_orig (from gen_mixed_deblur_filelists.py); training target = the GT latents listed in that directory's videos/images columns.
# Ablation variant B: one-way full-scope mesh_color injection (--oneway_full: no gen->control feedback phi, no interaction mask, injection applies to all tokens) -- the "old-paradigm" one-way injection with the new control signal, compared against the full correspondence variant (bidirectional + non-black regions).
# Control signal is never dropped (no --random_mask); pure latent MSE (--struct_align_weight 0).
# Paper-exact snapshot of the one-way/full-field ablation (pinned output dir).
set -e
cd "$(dirname "$0")/../.."

# Honor the documented PYTHON/PY override: resolve `accelerate` from the same
# environment as $PYTHON (a venv's bin dir is usually not on PATH).
PYBIN=${PYTHON:-${PY:-python}}
ACCELERATE="$(dirname "$PYBIN")/accelerate"
[ -x "$ACCELERATE" ] || ACCELERATE=accelerate

GPU_IDS=0,1,2,3,4,5,6,7   # training GPUs (edit here)
PORT=29512   # change when running several jobs in parallel

CTL_DIR="data/dexycb_train_latents_deblur_orig"
FEATHER_DIR="data/dexycb_train_latents_feather"

export TORCHDYNAMO_VERBOSE=1
export WANDB_MODE="offline"
export NCCL_P2P_DISABLE=1
export TORCH_NCCL_ENABLE_MONITORING=0

LEARNING_RATE=1e-4
LR_SCHEDULE=cosine_with_restarts
OPTIMIZER=adamw
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-100000}
TRAIN_BATCH_SIZE=4
CHECKPOINT_STEPS=1000
WARMUP_STEPS=100
# Ablation requirement: MSE only, the struct loss is dropped
STRUCT_ALIGN_WEIGHT=${STRUCT_ALIGN_WEIGHT:-0}

output_dir="./exps/$(date +%Y%m%d_%H%M%S)_dexycb_correspondence_oneway_orig/"

mkdir -p $output_dir
mkdir -p $output_dir"logs"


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
  --oneway_full \
  --initial_frames_num 1 \
  --load_tensors \
  --num_tracking_blocks 12 \
  --height_buckets 480 --width_buckets 720 \
  --height 480 --width 720 \
  --frame_buckets 49 \
  --dataloader_num_workers 6 \
  --pin_memory \
  --skip_validation \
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
  --struct_align_t_max 1000 \
  --max_grad_norm 1.0 \
  --allow_tf32 \
  --report_to wandb \
  --resume_from_checkpoint "latest" \
  --nccl_timeout 2400
