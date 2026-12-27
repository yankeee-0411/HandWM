#!/usr/bin/env bash
# P3a: seg_mask + hand_keypoints 条件视频（CPU 多进程，纯 cv2/open3d/MANO）。
# 产物: {ROOT}/processed_seg_mask/{seq}/{cam}/{clip}/output_seg.mp4、processed_hand_keypoints/.../output_hand.mp4
#       （ROOT 默认 data/oakink2_cond；门控 = data/oakink2_clips 已生成的 clip）
# 用法: bash scripts/oakink2/run_hand_seg_oakink2.sh [ROOT] [NUM_PROC] [LIMIT_SEQ]
set -e
ROOT=${1:-data/oakink2_cond}
NUM_PROC=${2:-8}
LIMIT_SEQ=${3:-0}
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/../.."
mkdir -p logs data/oakink2_captions

# seq 清单 = anno pkl 列表（本地 627 个）
ls data/OakInk-v2/anno_preview/*.pkl \
  | xargs -n1 basename | sed 's/\.pkl$//' > data/oakink2_captions/seq_ids.txt
[ "$LIMIT_SEQ" != "0" ] && head -n "$LIMIT_SEQ" data/oakink2_captions/seq_ids.txt > data/oakink2_captions/seq_ids.smoke && \
  mv data/oakink2_captions/seq_ids.smoke data/oakink2_captions/seq_ids.txt

mkdir -p "$ROOT"
# 按 NUM_PROC 切分 seq 清单并行（各进程独立 open3d/mano，互不共享 EGL）
rm -f logs/handseg_proc_*.log
# PARTS_GLOB: 分片清单 glob（如 seq_part24_0[0-1]*）；缺省时按 NUM_PROC 重新均分 seq_ids
if [ -z "$PARTS_GLOB" ]; then
  split -n l/$NUM_PROC -d data/oakink2_captions/seq_ids.txt data/oakink2_captions/seq_part_
fi
PIDS=()
for part in data/oakink2_captions/${PARTS_GLOB:-seq_part_*}; do
  $PYTHON appearance_gen/utils/gen_hand_seg_oakink2.py \
    --filelist_path "$part" \
    --root_dir "$ROOT" \
    --data_root data/OakInk-v2_extracted \
    --gate_dir data/oakink2_clips \
    --video_len 49 \
    > "logs/handseg_proc_$(basename $part .txt).log" 2>&1 &
  PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait "$pid"; done
echo "seg/hand 条件完成。产物: $ROOT/processed_{seg_mask,hand_keypoints}/"
