#!/usr/bin/env bash
# 多卡并行跑 DepthCrafter 深度生成（DexYCB）。
# 用法: bash scripts/dexycb/run_depth_dexycb.sh [NUM_SHARDS]
#   每张卡起一个进程（shard），各自处理 video 列表的一片。
#   NUM_SHARDS 默认 = 4（使用后4张卡：GPU 4-7）。单卡内可用 --workers 再并发（见 WORKERS）。
# 例: bash scripts/dexycb/run_depth_dexycb.sh 4
set -e
GPU_START=0  # 起始 GPU ID（默认使用后4张卡）
NUM_SHARDS=${1:-8}         # 默认使用 4 张卡
WORKERS=${WORKERS:-6}      # 单卡内并发 DepthCrafter subprocess 数（80G 卡可设 2~4）
FILELIST=${FILELIST:-}     # 可选：只处理 filelist（每行一个 video.mp4 路径）里的视频

cd "$(dirname "$0")/../.."
# (internal proxy setup removed for the public release)

mkdir -p logs
echo "启动 $NUM_SHARDS 个分片（GPU $GPU_START-$((GPU_START+NUM_SHARDS-1))），每卡内并发 workers=$WORKERS"
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu_id=$((GPU_START + i))
  # CUDA_VISIBLE_DEVICES=$gpu_id 已把物理卡锁定，不传 --gpu 让子进程继承该设置

  CUDA_VISIBLE_DEVICES=$gpu_id python appearance_gen/utils/dexycb_depthcrafter.py \
    --video_root data/dexycb_videos \
    --label_root data/dexycb \
    --output_root data/dexycb_depth \
    --shard_idx $i --num_shards $NUM_SHARDS \
    --workers $WORKERS \
    ${FILELIST:+--filelist $FILELIST} \
    --max_res 1024 --num_steps 5 --fps 15 \
    > logs/depth_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU $gpu_id (pid ${PIDS[-1]})"
done
echo "等待所有分片完成..."
for pid in "${PIDS[@]}"; do wait "$pid"; echo "  pid $pid done"; done
echo "全部完成。各分片日志: logs/depth_shard_*.log"
