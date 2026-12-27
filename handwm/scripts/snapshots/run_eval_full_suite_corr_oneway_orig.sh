#!/usr/bin/env bash
# Variant: corr_oneway_orig @ checkpoint-8000. Same as corr_orig (all-original GT, orig mode) plus oneway training (--oneway_full; use_bidirectional=False is stored in the ckpt config and takes effect automatically at inference).
# One-shot full eval suite for one checkpoint: inference + all selected metrics under two GT protocols (original GT and deblur GT).
# Usage: edit the parameter block below, then `bash <this script>` (no CLI args). TRANSFORMER_PATH = exps/<run>/checkpoint-8000/transformer; EVAL_DIR defaults to its parent directory.
# All stages resume in place (rerun the same command after an interrupt; only FVD/FID_hand have no resume). Inference entry defaults to scripts/dexycb/run_infer_dexycb_val_correspondence.sh (mesh_color control); override INFER_SCRIPT=scripts/dexycb/run_infer_dexycb_val_edge.sh for comb-family checkpoints.
# Env overrides: NUM_SHARDS(8) GPU_BASE(0) EVAL_DIR INFER_SCRIPT SKIP_INFER=1 TAG_GEN=generated METRICS=lpips,ssim,psnr,mf. GT_DEBLUR_MODE: full = full deblur replacement; mix = same-rule same-ratio val top-640 replacement (needs data/deblur_gap_val/ranking.csv). MPJPE is excluded; add it in the hamer3 env via scripts/dexycb/run_eval_dexycb_val_mpjpe.sh with EVAL_DIR override.
set -e

# ===================== editable parameters =====================
TRANSFORMER_PATH="exps/20260915_160128_dexycb_correspondence_oneway_orig/checkpoint-8000/transformer"
GT_DEBLUR_MODE=orig    # mix (mix-trained model: deblur reference = val top-640 at the same ratio) | orig (orig-trained model: skip the deblur branch)
NUM_SHARDS=8          # number of eval/inference shards
GPU_BASE=0            # base GPU id (uses GPU_BASE..GPU_BASE+NUM_SHARDS-1)
INFER_SCRIPT=scripts/dexycb/run_infer_dexycb_val_correspondence.sh
METRICS=lpips,ssim,psnr,mf
TAG_GEN=generated
SKIP_INFER=${SKIP_INFER:-1}          # default 1 (inference already done); set SKIP_INFER=0 to re-run inference
# ========================================================

if [ -z "$TRANSFORMER_PATH" ]; then
  echo "Set TRANSFORMER_PATH in the parameter block at the top of this script"; exit 1
fi
[ -d "$TRANSFORMER_PATH" ] || { echo "transformer directory not found: $TRANSFORMER_PATH"; exit 1; }

EVAL_DIR=$(dirname "$TRANSFORMER_PATH")
DEBLUR_DIR=$EVAL_DIR\_deblur_gt_mix
[ "$GT_DEBLUR_MODE" = "full" ] && DEBLUR_DIR=$EVAL_DIR\_deblur_gt
PYTHON=${PYTHON:-python}

# Inference (bare python) runs in the PAM env; weight caches are offline;
# TRANSFORMER_PATH/EVAL_DIR must be exported -- the inference script reads them from the environment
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
if [ "$GT_DEBLUR_MODE" != "orig" ]; then
echo "=========== 2/5 preparing the deblur-GT reference dir (GT_DEBLUR_MODE=$GT_DEBLUR_MODE) ==========="
# full: full deblur replacement (for models trained on all-deblur GT)
# mix:  same rule and ratio as the training set (val top-640 by gap ranking = 40%), for mix-trained models
#       (needs data/deblur_gap_val/ranking.csv, produced by step 5 of prepare_deblur_mix_datasets.sh)
if [ "$GT_DEBLUR_MODE" = "mix" ]; then
  DEBLUR_DIR=$EVAL_DIR\_deblur_gt_mix
  mkdir -p $DEBLUR_DIR
  ln -sfn "$(cd "$EVAL_DIR" && pwd)/generated" $DEBLUR_DIR/generated
  $PYTHON scripts/dexycb/prepare_eval_gt_deblur_mix.py --eval_dir $DEBLUR_DIR \
    --selection_csv data/deblur_gap_val/ranking.csv --top 640
else
  mkdir -p $DEBLUR_DIR
  ln -sfn "$(cd "$EVAL_DIR" && pwd)/generated" $DEBLUR_DIR/generated
  $PYTHON scripts/dexycb/prepare_eval_gt_deblur.py --eval_dir $DEBLUR_DIR
fi
fi

echo "=========== 3/5 original GT: full-frame LPIPS/SSIM/PSNR/MF + FVD ==========="
EVAL_DIR=$EVAL_DIR bash scripts/dexycb/run_eval_dexycb_val.sh "" $NUM_SHARDS

echo "=========== 4/5 original GT: hand LPIPS/SSIM/PSNR + FID_hand ==========="
EVAL_DIR=$EVAL_DIR bash scripts/dexycb/run_eval_dexycb_val_hand.sh "" $NUM_SHARDS

if [ "$GT_DEBLUR_MODE" != "orig" ]; then
echo "=========== 5/5 deblur GT: full-frame + hand ==========="
EVAL_DIR=$DEBLUR_DIR bash scripts/dexycb/run_eval_dexycb_val.sh "" $NUM_SHARDS
EVAL_DIR=$DEBLUR_DIR bash scripts/dexycb/run_eval_dexycb_val_hand.sh "" $NUM_SHARDS
fi


echo "=========== summary ==========="
EVAL_DIR=$EVAL_DIR EVAL_DIR_deblur=$DEBLUR_DIR TAG_GEN=$TAG_GEN GT_DEBLUR_MODE=$GT_DEBLUR_MODE $PYTHON - <<'EOF'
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
if os.environ["GT_DEBLUR_MODE"] != "orig":
    show(os.path.join(os.environ["EVAL_DIR_deblur"], "metrics.json"))
    show(os.path.join(os.environ["EVAL_DIR_deblur"], "metrics_hand.json"))
show(os.path.join(os.environ["EVAL_DIR"], "metrics_hand.json"))
EOF
echo "All done. EVAL_DIR=$EVAL_DIR  deblur reference=${DEBLUR_DIR:-(none in orig mode)}"
