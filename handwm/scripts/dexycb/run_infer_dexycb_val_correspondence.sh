#!/usr/bin/env bash
# 多卡并行跑 PAM Correspondence 推理（DexYCB s0 验证集，唯一控制流 = mesh_color）。
# 与 run_infer_dexycb_val_edge.sh 的差异:
#   --control_column 指向 controls.txt（mesh_color.mp4，由 gen_mesh_color_filelists.py 生成），
#   入口 testing/demo_run_correspondence_dexycb.py（在线 VAE 编码 + 非黑 mask），
#   --transformer_path 指向 correspondence 训练产物。
# 用法: TRANSFORMER_PATH=exps/<run>/checkpoint-8000/transformer \
#       bash scripts/dexycb/run_infer_dexycb_val_correspondence.sh [NUM_SHARDS]
#   NUM_SHARDS 默认 8。GPU 基号默认 0，可用 GPU_BASE 覆盖。
#   TRANSFORMER_PATH 必须显式给出（不再默默猜测 exps/ 下最新的 run，避免把
#   遗留的 smoke/debug run 当成正式评测对象）。
set -e
NUM_SHARDS=${1:-8}
GPU_BASE=${GPU_BASE:-0}
FL=${FL:-data/dexycb_val_filelist}
: "${TRANSFORMER_PATH:?需要 TRANSFORMER_PATH=exps/<run>/checkpoint-<N>/transformer}"
EVAL_DIR=${EVAL_DIR:-$(dirname "$TRANSFORMER_PATH")}

cd "$(dirname "$0")/../.."
# (internal proxy setup removed for the public release)

echo "TRANSFORMER_PATH=$TRANSFORMER_PATH"
[ -d "$TRANSFORMER_PATH" ] || { echo "transformer directory not found; set TRANSFORMER_PATH=exps/<run>/checkpoint-8000/transformer"; exit 1; }
mkdir -p $EVAL_DIR
mkdir -p $EVAL_DIR/logs

echo "启动 $NUM_SHARDS 个 correspondence 推理分片 (GPU ${GPU_BASE}..$((GPU_BASE+NUM_SHARDS-1)))，mesh_color 控制生效"
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu=$((GPU_BASE+i))
  CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ${PYTHON:-python} testing/demo_run_correspondence_dexycb.py \
    --model_path ckpts/CogVideoX-5b-I2V \
    --transformer_path $TRANSFORMER_PATH \
    --data_root . \
    --caption_column $FL/prompts.txt \
    --video_column $FL/videos.txt \
    --control_column $FL/controls.txt \
    --evaluation_dir $EVAL_DIR \
    --device cuda:0 \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > $EVAL_DIR/logs/infer_val_correspondence_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU $gpu (pid ${PIDS[-1]})"
done
echo "等待所有分片完成..."
for pid in "${PIDS[@]}"; do wait "$pid"; echo "  pid $pid done (rc=$?)"; done
echo "全部完成。结果: $EVAL_DIR/  各分片日志: $EVAL_DIR/logs/infer_val_correspondence_shard_*.log"
