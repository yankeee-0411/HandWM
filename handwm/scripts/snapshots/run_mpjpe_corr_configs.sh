#!/bin/bash
# MPJPE (mpjpe_gt) for the four paper-configuration DexYCB models (Tables 1/3):
# corr-orig (Ours), corr-oneway-orig, corr-nomaskgate-orig, corr-oneway-masked-orig.
# Runs the four eval dirs sequentially x 8-GPU sharding (hamer3 env).
# Per-model results: exps/<run>/checkpoint-8000/metrics_mpjpe{,.json}; shard logs renamed per model.
cd "$(dirname "$0")/../.."
declare -A MODELS=(
  [corr_orig]=exps/20260915_160126_dexycb_correspondence_orig/checkpoint-8000
  [corr_oneway_orig]=exps/20260915_160128_dexycb_correspondence_oneway_orig/checkpoint-8000
  [corr_nomaskgate_orig]=exps/20261013_165246_dexycb_correspondence_nomaskgate_orig/checkpoint-8000
  [corr_oneway_masked_orig]=exps/20261013_165258_dexycb_correspondence_oneway_masked_orig/checkpoint-8000
)
for tag in corr_orig corr_oneway_orig corr_nomaskgate_orig corr_oneway_masked_orig; do
  echo "=== $tag: ${MODELS[$tag]} ==="
  PID_FILE=logs/eval_val_mpjpe_${tag}.pids EVAL_DIR=${MODELS[$tag]} \
    bash scripts/dexycb/run_eval_dexycb_val_mpjpe.sh 8
  rc=$?
  for i in 0 1 2 3 4 5 6 7; do
    [ -f logs/eval_val_mpjpe_shard_$i.log ] && mv logs/eval_val_mpjpe_shard_$i.log logs/eval_val_mpjpe_${tag}_shard_$i.log
  done
  echo "$tag rc=$rc"
done
echo MPJPE_CORR_CONFIGS_DONE
