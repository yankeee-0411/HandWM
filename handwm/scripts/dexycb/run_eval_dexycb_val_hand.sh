#!/usr/bin/env bash
# 多卡并行跑 DexYCB val 手部局部评测：GT 手部 200x200 crop 上的 LPIPS/SSIM/PSNR（分片） -> 汇总 -> 手部 FID。
# 用法: bash scripts/dexycb/run_eval_dexycb_val_hand.sh [CKPT] [NUM_SHARDS]
#   CKPT 默认 8000（EVAL_DIR = eval_res/20260828_154702_dexycb_edge_feather/checkpoint-$CKPT）。
#   NUM_SHARDS 默认 8。GPU 基号默认 0，可用 GPU_BASE 覆盖。
#   以 generated/gt 交集索引为准，推理没跑完也能评已生成的部分。
#   结果写到 {EVAL_DIR}/metrics_hand/ 与 {EVAL_DIR}/metrics_hand.json；FID 写入 {EVAL_DIR}/metrics.json 的 fid_hand 字段。
# 断点续跑：每样本一个 JSON（{EVAL_DIR}/metrics_hand/shard_i/），存在即跳过；FID 无断点（全量约 10 分钟）。
# 依赖（PAM env）：lpips pytorch-msssim；AlexNet 权重离线缓存在 ckpts/eval_cache/torch_hub，
#   FID 权重 ckpts/eval_cache/pytorch_fid/pt_inception-2015-12-05-6726825d.pth（见 REPRODUCE.md）。
set -e
CKPT=${1:-8000}
NUM_SHARDS=${2:-8}
GPU_BASE=${GPU_BASE:-0}
EVAL_DIR=${EVAL_DIR:-eval_res/20260828_154702_dexycb_edge_feather/checkpoint-$CKPT}
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/../.."
export TORCH_HOME=${TORCH_HOME:-$(pwd)/ckpts/eval_cache/torch_hub}
export HF_HOME=${HF_HOME:-$(pwd)/ckpts/eval_cache}

mkdir -p $EVAL_DIR/logs
PID_FILE=${PID_FILE:-$EVAL_DIR/logs/eval_val_hand.pids}
echo $$ > "$PID_FILE"   # 主控进程 pid；分片 pid 追加在下面
trap 'rm -f "$PID_FILE"' EXIT
echo "启动 $NUM_SHARDS 个手部局部评测分片 (GPU ${GPU_BASE}..$((GPU_BASE+NUM_SHARDS-1)))"
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu=$((GPU_BASE+i))
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON testing/evaluate_metrics_dexycb_hand.py \
    --eval_dir $EVAL_DIR \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > $EVAL_DIR/logs/eval_val_hand_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "${PIDS[-1]}" >> "$PID_FILE"
  echo "  shard $i -> GPU $gpu (pid ${PIDS[-1]})"
done
echo "等待所有分片完成..."
for pid in "${PIDS[@]}"; do wait "$pid"; echo "  pid $pid done (rc=$?)"; done

echo "汇总 per-sample 手部局部指标..."
CUDA_VISIBLE_DEVICES=$GPU_BASE $PYTHON testing/evaluate_metrics_dexycb_hand.py \
  --eval_dir $EVAL_DIR --aggregate >> $EVAL_DIR/logs/eval_val_hand_shard_0.log 2>&1

echo "跑手部局部 FID（Inception-V3，同 200x200 crop 口径）..."
CUDA_VISIBLE_DEVICES=$GPU_BASE $PYTHON testing/evaluate_fid_dexycb_hand.py \
  --eval_dir $EVAL_DIR \
  > $EVAL_DIR/logs/eval_val_fid_hand.log 2>&1
# the run above only writes shard statistics; --aggregate computes the FID and updates metrics.json
$PYTHON testing/evaluate_fid_dexycb_hand.py --eval_dir $EVAL_DIR --aggregate \
  >> $EVAL_DIR/logs/eval_val_fid_hand.log 2>&1

echo "全部完成。结果: $EVAL_DIR/metrics_hand.json 与 metrics.json 的 fid_hand 字段  各分片日志: $EVAL_DIR/logs/eval_val_hand_shard_*.log"
# 停止整组: kill -TERM $(cat $EVAL_DIR/logs/eval_val_hand.pids)（按 PID_FILE 逐个 kill，主控随之退出）
