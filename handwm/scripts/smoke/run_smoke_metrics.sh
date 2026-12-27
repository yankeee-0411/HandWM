#!/usr/bin/env bash
# Smoke metrics: LPIPS/SSIM/PSNR (+MF if the SpaTracker ckpt exists) on the
# smoke inference output, then aggregate.
# Usage: bash scripts/smoke/run_smoke_metrics.sh [GPU_ID]
set -e
cd "$(dirname "$0")/../.."   # handwm/

GPU_ID=${1:-1}
EVAL_DIR=${EVAL_DIR:-eval_res/smoke}
METRICS=${METRICS:-lpips,ssim,psnr}
if [ -f checkpoints/spaT_final.pth ]; then
  METRICS="$METRICS,mf"
fi

export TORCH_HOME=${TORCH_HOME:-$(pwd)/ckpts/eval_cache/torch_hub}
export HF_HOME=${HF_HOME:-$(pwd)/ckpts/eval_cache}

echo "[smoke-metrics] eval_dir=$EVAL_DIR metrics=$METRICS gpu=$GPU_ID"
CUDA_VISIBLE_DEVICES=$GPU_ID ${PYTHON:-python} testing/evaluate_metrics_dexycb.py \
  --eval_dir "$EVAL_DIR" \
  --metrics "$METRICS" \
  --shard_idx 0 --num_shards 1 \
  --device cuda:0

CUDA_VISIBLE_DEVICES=$GPU_ID ${PYTHON:-python} testing/evaluate_metrics_dexycb.py \
  --eval_dir "$EVAL_DIR" --aggregate

echo "[smoke-metrics] summary:"
cat "$EVAL_DIR/metrics.json" 2>/dev/null || cat "$EVAL_DIR"/metrics/shard_0/sample_0000.json 2>/dev/null
