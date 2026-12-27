#!/usr/bin/env bash
# 多卡并行跑 DexYCB val 定量评测：LPIPS/SSIM/PSNR/MF（分片） -> 汇总 -> FVD（单卡）。
# 用法: bash scripts/dexycb/run_eval_dexycb_val.sh [CKPT] [NUM_SHARDS]
#   CKPT 默认 8000（EVAL_DIR = eval_res/20260828_154702_dexycb_edge_feather/checkpoint-$CKPT）。
#   NUM_SHARDS 默认 8。GPU 基号默认 0，可用 GPU_BASE 覆盖。
#   以 generated/gt 交集索引为准，推理没跑完也能评已生成的部分。
# 断点续跑：每样本一个 JSON（{EVAL_DIR}/metrics/shard_i/），存在即跳过。
# 依赖（PAM env）：lpips pytorch-msssim cd-fvd；checkpoints/spaT_final.pth（SpaTracker）。
# 离线权重缓存（训练机 SSL 受限时不联网）：ckpts/eval_cache/ 下含
#   torch_hub/alexnet-*.pth(LPIPS)、cdfvd/i3d_pretrained_400.pt(FVD)、models--Intel--zoedepth-nyu-kitti(MF 深度)。
#   校验/预下载（含 SHA-256 清单）：python scripts/prepare_eval_cache.py [--fetch]。
set -e
CKPT=${1:-8000}
NUM_SHARDS=${2:-8}
GPU_BASE=${GPU_BASE:-0}
EVAL_DIR=${EVAL_DIR:-eval_res/20260828_154702_dexycb_edge_feather/checkpoint-$CKPT}
METRICS=${METRICS:-lpips,ssim,psnr,mf}
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/../.."
export TORCH_HOME=${TORCH_HOME:-$(pwd)/ckpts/eval_cache/torch_hub}
export HF_HOME=${HF_HOME:-$(pwd)/ckpts/eval_cache}
# (internal proxy setup removed for the public release)

mkdir -p $EVAL_DIR/logs
PID_FILE=${PID_FILE:-$EVAL_DIR/logs/eval_val.pids}
echo $$ > "$PID_FILE"   # 主控进程 pid；分片 pid 追加在下面
trap 'rm -f "$PID_FILE"' EXIT
echo "启动 $NUM_SHARDS 个评测分片 (GPU ${GPU_BASE}..$((GPU_BASE+NUM_SHARDS-1)))，指标: $METRICS"
PIDS=()
for i in $(seq 0 $((NUM_SHARDS-1))); do
  gpu=$((GPU_BASE+i))
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON testing/evaluate_metrics_dexycb.py \
    --eval_dir $EVAL_DIR \
    --metrics $METRICS \
    --shard_idx $i --num_shards $NUM_SHARDS \
    > $EVAL_DIR/logs/eval_val_shard_${i}.log 2>&1 &
  PIDS+=($!)
  echo "${PIDS[-1]}" >> "$PID_FILE"
  echo "  shard $i -> GPU $gpu (pid ${PIDS[-1]})"
done
echo "等待所有分片完成..."
for pid in "${PIDS[@]}"; do wait "$pid"; echo "  pid $pid done (rc=$?)"; done

echo "汇总 per-sample 指标..."
CUDA_VISIBLE_DEVICES=$GPU_BASE $PYTHON testing/evaluate_metrics_dexycb.py \
  --eval_dir $EVAL_DIR --aggregate >> $EVAL_DIR/logs/eval_val_shard_0.log 2>&1

echo "计算 FVD..."
CUDA_VISIBLE_DEVICES=$GPU_BASE $PYTHON testing/evaluate_fvd_dexycb.py \
  --eval_dir $EVAL_DIR --i3d_ckpt ckpts/eval_cache/cdfvd/i3d_pretrained_400.pt > $EVAL_DIR/logs/eval_fvd.log 2>&1

echo "全部完成。结果: $EVAL_DIR/metrics.json  各分片日志: $EVAL_DIR/logs/eval_val_shard_*.log $EVAL_DIR/logs/eval_fvd.log"
# 停止整组: kill -TERM $(cat $EVAL_DIR/logs/eval_val.pids)（按 PID_FILE 逐个 kill，主控随之退出）
