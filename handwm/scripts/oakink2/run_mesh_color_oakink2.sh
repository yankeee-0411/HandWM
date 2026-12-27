#!/usr/bin/env bash
# P3b: mesh_color 控制流渲染（correspondence 训练用；hamer3 + EGL 硬件离屏，多分片轮询绑 GPU）。
# 产物: data/oakink2_mesh_color/{seq}/{cam}/{clip}/mesh_color.mp4（848x480 15fps 49帧）
# 用法: bash scripts/oakink2/run_mesh_color_oakink2.sh [NUM_SHARDS] [GPU_LIST]
#   NUM_SHARDS 默认 8；GPU_LIST 默认 "0 1 2 3 4 5 6 7"（EGL_DEVICE_ID 轮询绑定）。
#   smoke: bash ... 4 0 1 2 3 之后 python appearance_gen/utils/oakink2_mesh_color_gen.py --units <seq>/<cam>/<clip> --snap
set -e
NUM_SHARDS=${1:-8}
GPU_LIST=(${2:-0 1 2 3 4 5 6 7})
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/../.."
mkdir -p logs
ARGS="--output_root data/oakink2_mesh_color --num_shards $NUM_SHARDS"
echo "启动 $NUM_SHARDS 个 EGL 分片（GPU: ${GPU_LIST[*]}）"
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}
  EGL_DEVICE_ID=$gpu \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  $PYTHON appearance_gen/utils/oakink2_mesh_color_gen.py $ARGS \
    --shard_idx $i \
    > logs/mesh_color_oakink2_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU $gpu (pid ${PIDS[-1]})"
done
for pid in "${PIDS[@]}"; do wait "$pid"; done
echo "全部完成。日志: logs/mesh_color_oakink2_shard_*.log"
