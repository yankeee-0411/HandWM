#!/usr/bin/env bash
# P5a: 全流 latents 编码（PAM 环境，多卡分片，每分片一卡）。
# 前置: P1 clips + P2 caption + P3a seg/hand + P3b mesh_color（depth 流缺失自动 partial，不阻塞 corr 流）。
# 产物: data/oakink2_train_latents/{video,image,mesh_color,...}_latents + control_masks + prompt_embeds/prompts
#       + units_index.jsonl（filelist 生成器的输入）
# 用法: bash scripts/oakink2/run_latents_oakink2.sh [NUM_SHARDS] [LIMIT]
set -e
NUM_SHARDS=${1:-8}
LIMIT=${LIMIT:-0}
GPU_LIST=(${GPU_LIST:-0 1 2 3 4 5 6 7})   # 共机共享时用空闲卡，如 GPU_LIST="2 3 6 7"
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
mkdir -p logs
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu_id=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}
  CUDA_VISIBLE_DEVICES=$gpu_id $PYTHON appearance_gen/utils/encode_oakink2_latents.py \
    --shard_idx $i --num_shards $NUM_SHARDS \
    ${LIMIT:+--limit $LIMIT} \
    > logs/encode_oakink2_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU $gpu_id (pid ${PIDS[-1]})"
done
for pid in "${PIDS[@]}"; do wait "$pid"; done
echo "编码完成。日志: logs/encode_oakink2_shard_*.log"
