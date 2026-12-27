#!/usr/bin/env bash
# DexYCB 训练 latents 预计算 + 训练 filelist 生成
# 用法: bash scripts/dexycb/prepare_latents_dexycb.sh [NPROC] [FILELIST_DIR]
#   NPROC         torchrun 进程数（每进程一张卡），默认 8
#   FILELIST_DIR  原始 filelist 目录（含 videos/depths/labels/prompts.txt），默认 data/dexycb_train_filelist
# 产出:
#   data/dexycb_train_latents/{video_latents,image_latents,prompt_embeds,...}/*.pt  （rank 子目录已合并）
#   data/dexycb_train_latents/train_filelist/*.txt   （训练脚本 --load_tensors 用）
# 注意: caption 列（prompt_embeds）每行必须绝对路径（dataset.py 直接 torch.load 原始字符串），
#       其余列 joinpath(data_root, line)，绝对路径亦可。
set -e
cd "$(dirname "$0")/../.."

NPROC=${1:-8}
FILELIST_DIR=${2:-data/dexycb_train_filelist}
OUT_DIR=data/dexycb_train_latents
LOG=logs/prepare_latents_dexycb.log

mkdir -p logs
ls "$FILELIST_DIR/videos.txt" "$FILELIST_DIR/depths.txt" "$FILELIST_DIR/labels.txt" "$FILELIST_DIR/prompts.txt" >/dev/null

if [ ! -f "$OUT_DIR/.latents_done" ]; then
  torchrun --nproc_per_node=$NPROC training/prepare_dataset_dexycb.py \
      --model_id ckpts/CogVideoX-5b-I2V \
      --data_root . \
      --caption_column "$FILELIST_DIR/prompts.txt" \
      --video_column "$FILELIST_DIR/videos.txt" \
      --depth_column "$FILELIST_DIR/depths.txt" \
      --label_column "$FILELIST_DIR/labels.txt" \
      --height_buckets 480 --width_buckets 720 \
      --save_image_latents --output_dir "$OUT_DIR/tmp_rank" \
      --target_fps 15 --save_latents_and_embeddings \
      > "$LOG" 2>&1

  # prepare_dataset_dexycb.py 多 rank 时 rank0 打印后 exit()，产物留在 tmp_rank/<artifact>/<rank>/ 下，
  # 用 merge_latents.py 合并（去掉路径中的 rank 段）。
  python appearance_gen/utils/merge_latents.py \
      --src_dir "$OUT_DIR/tmp_rank" \
      --dst_dir "$OUT_DIR" >> "$LOG" 2>&1
  touch "$OUT_DIR/.latents_done"
fi

# 生成训练 filelist（--load_tensors 模式），同一样本各条件 .pt 同名，按 video_latents 排序对齐
python - "$OUT_DIR" <<'PY'
import glob, os, sys
out = sys.argv[1]
stems = sorted(os.path.splitext(os.path.basename(p))[0]
               for p in glob.glob(f'{out}/video_latents/*.pt'))
cols = {
    'videos.txt': 'video_latents',
    'images.txt': 'image_latents',
    'prompts.txt': 'prompt_embeds',
    'depths.txt': 'depth_latents',
    'depth_images.txt': 'depth_images_latents',
    'trackings.txt': 'depth_latents',            # tracking 条件未用，占位复用 depth
    'tracking_images.txt': 'depth_images_latents',
    'normals.txt': 'depth_latents',              # normal 条件未用，占位复用 depth
    'normal_images.txt': 'depth_images_latents',
    'seg_masks.txt': 'seg_mask_latents',
    'seg_mask_images.txt': 'seg_mask_images_latents',
    'hand_keypoints.txt': 'hand_keypoints_latents',
    'hand_keypoints_images.txt': 'hand_keypoints_images_latents',
}
fd = os.path.join(out, 'train_filelist')
os.makedirs(fd, exist_ok=True)
for name, sub in cols.items():
    with open(os.path.join(fd, name), 'w') as f:
        for s in stems:
            f.write(f'{os.path.abspath(out)}/{sub}/{s}.pt\n')
    print(f'  {name}: {len(stems)} 行')
print(f'OK: {len(stems)} 个样本的训练 filelist -> {fd}')
PY
