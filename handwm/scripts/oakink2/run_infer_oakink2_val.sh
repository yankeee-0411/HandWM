#!/usr/bin/env bash
# E5 推理: correspondence 模型在 OakInk2 val 前 1600 生成（多卡分片，断点续跑）。
# TRANSFORMER_PATH 环境变量指定 ckpt（exps/<run>/checkpoint-8000/transformer），EVAL_DIR 默认其父目录。
# 用法: TRANSFORMER_PATH=... bash scripts/oakink2/run_infer_oakink2_val.sh [NUM_SHARDS]
set -e
NUM_SHARDS=${1:-8}
FL=data/oakink2_val_filelist
: "${TRANSFORMER_PATH:?需要 TRANSFORMER_PATH=exps/<run>/checkpoint-<N>/transformer}"
EVAL_DIR=${EVAL_DIR:-$(dirname "$TRANSFORMER_PATH")}
export TRANSFORMER_PATH EVAL_DIR

cd "$(dirname "$0")/../.."
mkdir -p "$EVAL_DIR/logs"
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu_id=$((i % NUM_SHARDS))
  CUDA_VISIBLE_DEVICES=$gpu_id PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ${PYTHON:-python} testing/demo_run_correspondence_dexycb.py \
    --model_path ckpts/CogVideoX-5b-I2V \
    --transformer_path "$TRANSFORMER_PATH" \
    --data_root . \
    --caption_column $FL/prompts.txt \
    --video_column $FL/videos.txt \
    --control_column $FL/controls.txt \
    --evaluation_dir "$EVAL_DIR" \
    --device cuda:0 \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > "$EVAL_DIR/logs/infer_oakink2_shard_${i}.log" 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU $gpu_id"
done
for pid in "${PIDS[@]}"; do wait "$pid"; done
echo "推理完成: $EVAL_DIR/generated/"
