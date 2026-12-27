#!/usr/bin/env bash
# deblur_feather 训练 latents 编码（只编 video/image 两流，其余条件流复用旧目录）。
# 用法: bash scripts/dexycb/prepare_latents_dexycb_feather.sh [GPU_LIST]
#   GPU_LIST 默认 "0 1 2 3 5 6 7"（当前 GPU4 被占用；每张卡一个分片进程）
# 前置:
#   1. 首次使用先跑对齐自检（用未 deblur 原视频 vs 现存 video_latents）:
#      CUDA_VISIBLE_DEVICES=0 python appearance_gen/utils/encode_feather_latents.py --selftest_video
#   2. data/dexycb_videos_deblur_feather 已含 6400 个 train 视频（val 的 1600 个自动跳过）
# 产出:
#   data/dexycb_train_latents_feather/video_latents|image_latents/*.pt  （uuid 与旧目录对齐）
#   data/dexycb_train_latents_feather/train_filelist/*.txt
#     videos.txt/images.txt  -> feather 目录（相对 out_dir）
#     其余列含 normals_edge.txt -> 旧 data/dexycb_train_latents 绝对路径（内容与 deblur 无关）
# 训练: 把 train_dexycb_motion_edge.sh 的 LATENTS_DIR 改为 data/dexycb_train_latents_feather 即可
#       （--data_root 拼相对路径，其余列绝对路径直接生效，见 dataset.py joinpath 语义）。
# 幂等：已存在的 {uuid}.pt 自动 skip，可安全重跑。
set -e
cd "$(dirname "$0")/../.."

GPU_LIST=(${1:-0 1 2 3 5 6 7})
PYTHON=${PYTHON:-python}

OUT_DIR=data/dexycb_train_latents_feather
OLD_DIR=data/dexycb_train_latents
LOG_DIR=logs/feather_shards
mkdir -p "$LOG_DIR"

NUM_SHARDS=${#GPU_LIST[@]}
echo "启动 $NUM_SHARDS 个编码分片（每分片一卡: ${GPU_LIST[*]}）"
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu=${GPU_LIST[$i]}
  CUDA_VISIBLE_DEVICES=$gpu \
  $PYTHON appearance_gen/utils/encode_feather_latents.py \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > "$LOG_DIR/shard_${i}.log" 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU $gpu (pid ${PIDS[-1]})"
done
echo "等待所有分片完成（tail -f $LOG_DIR/shard_*.log 看进度）..."
FAIL=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    echo "  [fail] shard $i (pid ${PIDS[$i]})，见 $LOG_DIR/shard_${i}.log"
    FAIL=1
  fi
done
[ $FAIL -eq 0 ] || { echo "存在失败分片，中止"; exit 1; }

# 生成训练 filelist：videos/images 指向 feather 目录，其余列复用旧 latents 绝对路径。
# uuid 顺序以旧 train_filelist/videos.txt 为准（行序即样本序，两目录 stem 完全一致）。
python - "$OUT_DIR" "$OLD_DIR" <<'PY'
import os, sys
out, old = sys.argv[1], sys.argv[2]
stems = [os.path.splitext(os.path.basename(ln.strip()))[0]
         for ln in open(f'{old}/train_filelist/videos.txt') if ln.strip()]
old_abs = os.path.abspath(old)
out_abs = os.path.abspath(out)
cols = {
    'videos.txt': f'{out_abs}/video_latents',
    'images.txt': f'{out_abs}/image_latents',
    'prompts.txt': f'{old_abs}/prompt_embeds',
    'depths.txt': f'{old_abs}/depth_latents',
    'depth_images.txt': f'{old_abs}/depth_images_latents',
    'trackings.txt': f'{old_abs}/tracking_latents',
    'tracking_images.txt': f'{old_abs}/tracking_images_latents',
    'normals.txt': f'{old_abs}/normal_latents',
    'normal_images.txt': f'{old_abs}/normal_images_latents',
    'normals_edge.txt': f'{old_abs}/edge_latents',
    'normal_images_edge.txt': f'{old_abs}/edge_images_latents',
    'seg_masks.txt': f'{old_abs}/seg_mask_latents',
    'seg_mask_images.txt': f'{old_abs}/seg_mask_images_latents',
    'hand_keypoints.txt': f'{old_abs}/hand_keypoints_latents',
    'hand_keypoints_images.txt': f'{old_abs}/hand_keypoints_images_latents',
}
# 编码完整性检查（video/image 两流必须齐全，其余列写表前验证存在）
missing = [s for s in stems
           if not (os.path.exists(f'{out_abs}/video_latents/{s}.pt')
                   and os.path.exists(f'{out_abs}/image_latents/{s}.pt'))]
if missing:
    sys.exit(f'[error] feather latents 缺 {len(missing)}/{len(stems)} 个: {missing[:3]} ...（重跑本脚本补齐）')

fd = os.path.join(out, 'train_filelist')
os.makedirs(fd, exist_ok=True)
for name, sub in cols.items():
    with open(os.path.join(fd, name), 'w') as f:
        for s in stems:
            f.write(f'{sub}/{s}.pt\n')
    print(f'  {name}: {len(stems)} 行 -> {sub}')
print(f'OK: {len(stems)} 个样本的训练 filelist -> {fd}')
PY
echo "完成。"
