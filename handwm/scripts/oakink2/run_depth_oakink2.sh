#!/usr/bin/env bash
# P3c: DepthCrafter 深度（仅 E4 官方权重评测需要；E5 correspondence 训练不需要）。
# OakInk2 无 DexYCB 标注 npz -> --label_root 置空走无遮蔽分支（dexycb_depthcrafter.py 已支持）。
# 产物: data/oakink2_cond/processed_depth/{seq}/{cam}/{clip}/color.mp4
# 用法: bash scripts/oakink2/run_depth_oakink2.sh [NUM_SHARDS] [VAL_FIRST]
set -e
NUM_SHARDS=${1:-8}
VAL_FIRST=${VAL_FIRST:-1}
GPU_LIST=(${GPU_LIST:-0 1 2 3 4 5 6 7})   # 共机共享时用空闲卡，如 GPU_LIST="2 3 6 7"
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/../.."
# (internal proxy setup removed for the public release)
mkdir -p logs

# 视频清单（来自 clips 产物；val 段优先）
python3 - <<'EOF'
import os, sys
sys.path.insert(0, "appearance_gen/utils")
from oakink2_clips_gen import parse_units
rows = []
units = parse_units()
units.sort(key=lambda u: (not u[4], u[0]))
for u in units:
    mp4 = "data/oakink2_clips/{}/{}/{}/video.mp4".format(u[1], u[2], u[3])
    if os.path.exists(mp4):
        rows.append(mp4)
open("data/oakink2_captions/depth_filelist.txt", "w").write("\n".join(rows) + "\n")
print("filelist:", len(rows))
EOF

PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu_id=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}
  CUDA_VISIBLE_DEVICES=$gpu_id $PYTHON appearance_gen/utils/dexycb_depthcrafter.py \
    --video_root data/oakink2_clips \
    --label_root "" \
    --output_root data/oakink2_cond/processed_depth \
    --dc_tmp data/oakink2_depth_tmp \
    --filelist data/oakink2_captions/depth_filelist.txt \
    --shard_idx $i --num_shards $NUM_SHARDS \
    --workers 2 \
    --max_res 1024 --num_steps 5 --fps 15 \
    > logs/depth_oakink2_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU $gpu_id (pid ${PIDS[-1]})"
done
for pid in "${PIDS[@]}"; do wait "$pid"; done
echo "深度完成。产物: data/oakink2_cond/processed_depth/"
