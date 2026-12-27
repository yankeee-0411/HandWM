#!/usr/bin/env bash
# Smoke inference: 1 sample from the bundled demo resources with the smoke-trained
# checkpoint (default) or any TRANSFORMER_PATH.
# Usage: bash scripts/smoke/run_smoke_infer.sh [GPU_ID]
set -e
cd "$(dirname "$0")/../.."   # handwm/

GPU_ID=${1:-1}
TRANSFORMER_PATH=${TRANSFORMER_PATH:-$(ls -d exps/smoke_dexycb_correspondence/checkpoint-*/transformer 2>/dev/null | sort -V | tail -1)}
if [ -z "$TRANSFORMER_PATH" ]; then
  echo "no smoke checkpoint found; run scripts/smoke/run_smoke_train.sh first (or set TRANSFORMER_PATH)"; exit 1
fi

EVAL_DIR=eval_res/smoke
rm -rf "$EVAL_DIR"

echo "[smoke-infer] transformer=$TRANSFORMER_PATH gpu=$GPU_ID"
CUDA_VISIBLE_DEVICES=$GPU_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
${PYTHON:-python} testing/demo_run_correspondence_dexycb.py \
  --model_path ckpts/CogVideoX-5b-I2V \
  --transformer_path "$TRANSFORMER_PATH" \
  --data_root . \
  --caption_column val_resources/demo/prompts.txt \
  --video_column val_resources/demo/videos.txt \
  --control_column val_resources/demo/controls.txt \
  --evaluation_dir "$EVAL_DIR" \
  --device cuda:0 \
  --num_samples 1 \
  --num_inference_steps 20 \
  --seed 42
# no --skip_group_gt / --skip_gt here: the smoke metrics step reads generated/
# AND gt/ (--skip_group_gt only drops the group/ debug grid; --skip_gt would
# drop gt/ and leave nothing to evaluate);

echo "[smoke-infer] outputs:"
ls -la "$EVAL_DIR"/generated/ "$EVAL_DIR"/gt/ 2>/dev/null
