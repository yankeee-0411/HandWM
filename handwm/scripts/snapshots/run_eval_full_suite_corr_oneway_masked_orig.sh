#!/usr/bin/env bash
# E3 (ablation B: bidirectional dropped, mask gate kept) @ checkpoint-8000, orig GT.
# Same protocol as corr_orig (GT_DEBLUR_MODE=orig). Inference needs NO extra flag:
# use_bidirectional=False is loaded from the checkpoint config.json automatically.
# Usage: `bash <this script>`. TRANSFORMER_PATH auto-detected from exps/*_oneway_masked_orig; env-overridable.
# All stages resume in place. MPJPE excluded; run via scripts/snapshots/run_mpjpe_corr_configs.sh (hamer3 env).
set -e

# ===================== editable parameters =====================
TRANSFORMER_PATH=${TRANSFORMER_PATH:-$(ls -d exps/*_dexycb_correspondence_oneway_masked_orig/checkpoint-8000/transformer 2>/dev/null | sort | tail -1)}
GT_DEBLUR_MODE=orig    # orig-trained model: skip the deblur branch
NUM_SHARDS=8
GPU_BASE=0
INFER_SCRIPT=scripts/dexycb/run_infer_dexycb_val_correspondence.sh
METRICS=lpips,ssim,psnr,mf
TAG_GEN=generated
SKIP_INFER=${SKIP_INFER:-0}
# ========================================================

if [ -z "$TRANSFORMER_PATH" ]; then
  echo "TRANSFORMER_PATH not found: no exps/*_dexycb_correspondence_oneway_masked_orig/checkpoint-8000/transformer"; exit 1
fi
[ -d "$TRANSFORMER_PATH" ] || { echo "transformer directory not found: $TRANSFORMER_PATH"; exit 1; }

EVAL_DIR=$(dirname "$TRANSFORMER_PATH")
DEBLUR_DIR=$EVAL_DIR\_deblur_gt
PYTHON=${PYTHON:-python}

export TORCH_HOME=${TORCH_HOME:-$(pwd)/ckpts/eval_cache/torch_hub}
export HF_HOME=${HF_HOME:-$(pwd)/ckpts/eval_cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export GPU_BASE
export TRANSFORMER_PATH EVAL_DIR

cd "$(dirname "$0")/../.."
# (internal proxy setup removed for the public release)

mkdir -p $EVAL_DIR/logs

echo "=========== 1/5 inference on the full 1600-video val set ($INFER_SCRIPT) ==========="
if [ "$SKIP_INFER" = "1" ]; then
  echo "SKIP_INFER=1, skipping inference"
else
  bash $INFER_SCRIPT $NUM_SHARDS
fi

if [ "$GT_DEBLUR_MODE" = "orig" ]; then
  echo "=========== GT_DEBLUR_MODE=orig: skipping the deblur reference (stages 2 and 5) ==========="
fi

echo "=========== 3/5 original GT: full-frame LPIPS/SSIM/PSNR/MF + FVD ==========="
EVAL_DIR=$EVAL_DIR bash scripts/dexycb/run_eval_dexycb_val.sh "" $NUM_SHARDS

echo "=========== 4/5 original GT: hand LPIPS/SSIM/PSNR + FID_hand ==========="
EVAL_DIR=$EVAL_DIR bash scripts/dexycb/run_eval_dexycb_val_hand.sh "" $NUM_SHARDS


echo "=========== summary ==========="
EVAL_DIR=$EVAL_DIR TAG_GEN=$TAG_GEN GT_DEBLUR_MODE=$GT_DEBLUR_MODE $PYTHON - <<'EOF'
import json, os
def show(path):
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    print("{}:".format(path))
    for k, v in d.items():
        if v is not None:
            print("  {} = {}".format(k, round(v, 4) if isinstance(v, float) else v))

show(os.path.join(os.environ["EVAL_DIR"], "metrics.json"))
show(os.path.join(os.environ["EVAL_DIR"], "metrics_hand.json"))
EOF
echo "All done. EVAL_DIR=$EVAL_DIR"
