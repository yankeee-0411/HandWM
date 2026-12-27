#!/usr/bin/env bash
# 多卡并行跑 PAM motion 推理（DexYCB s0 验证集 1600 个，4 卡版）。
# 用法: bash scripts/dexycb/run_infer_dexycb_val.sh [NUM_SHARDS]
#   每张卡起一个进程，各加载一份模型、各处理样本列表的一片。
#   NUM_SHARDS 默认 4。GPU 基号默认 4（即用 GPU 4-7），可用 GPU_BASE 覆盖。
# 样本来源: data/dexycb_val_filelist/ 6 个 filelist（由 gen_val_filelist_dexycb.py 生成）。
# 已生成的 generated_*.mp4 会跳过（断点续跑，见 SKIP_EXIST）。
set -e
NUM_SHARDS=${1:-8}
GPU_BASE=${GPU_BASE:-0}
FL=${FL:-data/dexycb_val_filelist}
# Table 1 PAM baseline uses the RELEASED official weights (ckpts/dexycb_all_cond).
TRANSFORMER_PATH=${TRANSFORMER_PATH:-ckpts/dexycb_all_cond/transformer}
EVAL_DIR=${EVAL_DIR:-eval_res/PAM_ckpt}
SKIP_EXIST=${SKIP_EXIST:-1}

cd "$(dirname "$0")/../.."
# (internal proxy setup removed for the public release)

mkdir -p $EVAL_DIR/logs
echo "启动 $NUM_SHARDS 个 motion 推理分片 (GPU ${GPU_BASE}..$((GPU_BASE+NUM_SHARDS-1)))"
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu=$((GPU_BASE+i))
  CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ${PYTHON:-python} testing/demo_run_dexycb.py \
    --model_path ckpts/CogVideoX-5b-I2V \
    --transformer_path $TRANSFORMER_PATH \
    --data_root . \
    --caption_column $FL/prompts.txt \
    --video_column $FL/videos.txt \
    --tracking_column $FL/tracking.txt \
    --normal_column $FL/normals.txt \
    --depth_column $FL/depths.txt \
    --label_column $FL/labels.txt \
    --evaluation_dir $EVAL_DIR \
    --device cuda:0 \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > $EVAL_DIR/logs/infer_val_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "  shard $i -> GPU $gpu (pid ${PIDS[-1]})"
done
echo "等待所有分片完成..."
for pid in "${PIDS[@]}"; do wait "$pid"; echo "  pid $pid done (rc=$?)"; done
echo "全部完成。结果: $EVAL_DIR/  各分片日志: $EVAL_DIR/logs/infer_val_shard_*.log"
