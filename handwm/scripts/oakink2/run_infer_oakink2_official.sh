#!/usr/bin/env bash
# E4 推理: PAM 官方 OakInk2 权重（comb 多条件）在 val 前 1600 生成。
# transformer = ckpts/oakink2_all_cond（官方）；条件 = seg_mask,depth,hand_keypoints。
# 评测目录: eval_res/oakink2_official/。断点续跑已内建（skip-existing）。
# 分片: 脚本按 CUDA_VISIBLE_DEVICES 的 GPU 数自动切分（内部算 start_idx，勿手动传）。
# 用法: [NUM_SAMPLES=8] bash scripts/oakink2/run_infer_oakink2_official.sh   (冒烟默认 8；全量 NUM_SAMPLES=1600)
set -e
NUM_SAMPLES=${NUM_SAMPLES:-8}
FL=data/oakink2_val_filelist
EVAL_DIR=${EVAL_DIR:-eval_res/oakink2_official}
GPUS=${GPUS:-0,1,2,3}   # 空闲卡列表（逗号分隔）

cd "$(dirname "$0")/../.."
export TORCH_HOME=${TORCH_HOME:-$(pwd)/ckpts/eval_cache/torch_hub}
export HF_HOME=${HF_HOME:-$(pwd)/ckpts/eval_cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$EVAL_DIR/logs" "$EVAL_DIR/generated"

echo "E4 推理: $NUM_SAMPLES 样本, GPU=$GPUS -> $EVAL_DIR"
CUDA_VISIBLE_DEVICES=$GPUS ${PYTHON:-python} testing/evaluation_comb_oakink2.py \
  --model_path ckpts/CogVideoX-5b-I2V \
  --transformer_path ckpts/oakink2_all_cond \
  --data_root . \
  --caption_column $FL/comb_prompts.txt \
  --video_column $FL/comb_videos.txt \
  --tracking_column $FL/comb_depths.txt \
  --normal_column $FL/comb_depths.txt \
  --depth_column $FL/comb_depths.txt \
  --seg_mask_column $FL/comb_seg_masks.txt \
  --hand_column $FL/comb_hand_keypoints.txt \
  --used_conditions seg_mask,depth,hand_keypoints \
  --num_samples $NUM_SAMPLES \
  --ordinal \
  --fps 15 \
  --evaluation_dir "$EVAL_DIR" \
  2>&1 | tee "$EVAL_DIR/logs/infer_official.log"
echo "E4 推理完成: $EVAL_DIR/generated/"
