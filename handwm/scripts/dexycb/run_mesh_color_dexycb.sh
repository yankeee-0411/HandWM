#!/usr/bin/env bash
# 多进程并行批量生成「手+物体 mesh 彩色渲染」视频（DexYCB，黑底，EGL 硬件离屏渲染）。
# 用法: bash scripts/dexycb/run_mesh_color_dexycb.sh [NUM_SHARDS] [THREADS] [GPU_LIST]
#   NUM_SHARDS 默认 24，THREADS 默认 5（N_SHARDS*THREADS ≈ 核数 128）。
#   GPU_LIST 默认 "5 6 7"：分片 i 绑定 EGL_DEVICE_ID=GPU_LIST[(i)%3]（pyrender 原生
#   支持 EGL_DEVICE_ID 选 EGL 设备；不绑定时所有进程默认挤 GPU0，CUDA_VISIBLE_DEVICES
#   不影响 EGL 设备选择）。
#   不限线程时 torch 每进程开满 128 核，多进程并发线程过饱和、sys 自旋，反而极慢。
#   前置: /usr/share/glvnd/egl_vendor.d/10_nvidia.json 必须有效（损坏会静默退化为
#   Mesa 软渲染，速度慢 ~10 倍）。
#   幂等：已生成且帧数对齐的 key 自动 skip，可安全重跑。
# 产物: data/dexycb_mesh_color/{key}/mesh_color.mp4
set -e
NUM_SHARDS=${1:-24}
THREADS=${2:-5}
GPU_LIST=(${3:-5 6 7})
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/../.."

mkdir -p logs
echo "启动 $NUM_SHARDS 个分片进程（每进程 ${THREADS} 线程，轮询绑定 GPU: ${GPU_LIST[*]}）"
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}
  EGL_DEVICE_ID=$gpu \
  OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  NUMEXPR_NUM_THREADS=$THREADS VECLIB_MAXIMUM_THREADS=$THREADS \
  $PYTHON appearance_gen/utils/dexycb_mesh_color_gen.py \
    --video_root data/dexycb_videos \
    --output_root data/dexycb_mesh_color \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > logs/mesh_color_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU $gpu (pid ${PIDS[-1]})"
done
echo "等待所有分片完成..."
for pid in "${PIDS[@]}"; do wait "$pid"; echo "  pid $pid done"; done
echo "全部完成。各分片日志: logs/mesh_color_shard_*.log"
