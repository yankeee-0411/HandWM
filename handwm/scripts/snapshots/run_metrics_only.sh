#!/usr/bin/env bash
# [重建版 2026-10-23] 原文件仅存在于训练机、未随仓库迁移(4 个 run_metrics_corr_*.sh wrapper 引用它)。
# 本版按 run_eval_full_suite_corr_orig.sh 的 3/4/5/6 段 + summary 等价重建:
# 只做 metrics(不做推理),前提是 <EVAL_DIR>/generated/ 与(非 orig 模式的)deblur 参考目录已存在。
# Usage: bash scripts/snapshots/run_metrics_only.sh <variant> [NUM_SHARDS] [GPU_BASE]
#   variant ∈ orig|oneway_orig|mixdeblur|nomaskgate_orig|oneway_masked_orig|fulldeblur
#   CKPT(默认 8000)/PYTHON/TAG_GEN 可用环境变量覆盖。
set -e
VARIANT=${1:?用法: run_metrics_only.sh <variant> [NUM_SHARDS] [GPU_BASE]}
NUM_SHARDS=${2:-8}
GPU_BASE=${3:-0}
CKPT=${CKPT:-8000}
TAG_GEN=${TAG_GEN:-generated}
PYTHON=${PYTHON:-python}

cd "$(dirname "$0")/../.."
RUN_DIR=$(ls -d exps/*_dexycb_correspondence_${VARIANT} 2>/dev/null | sort | tail -1)
[ -n "$RUN_DIR" ] || { echo "找不到 variant=$VARIANT 对应的 exps/*_dexycb_correspondence_${VARIANT}"; exit 1; }
EVAL_DIR=$RUN_DIR/checkpoint-$CKPT
[ -d "$EVAL_DIR/transformer" ] || { echo "缺 $EVAL_DIR/transformer"; exit 1; }

case $VARIANT in
  fulldeblur)   GT_DEBLUR_MODE=full ;;
  *mixdeblur*)  GT_DEBLUR_MODE=mix ;;
  *)            GT_DEBLUR_MODE=orig ;;
esac
DEBLUR_DIR=$EVAL_DIR\_deblur_gt_mix
[ "$GT_DEBLUR_MODE" = "full" ] && DEBLUR_DIR=$EVAL_DIR\_deblur_gt

export TORCH_HOME=${TORCH_HOME:-$(pwd)/ckpts/eval_cache/torch_hub}
export HF_HOME=${HF_HOME:-$(pwd)/ckpts/eval_cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export GPU_BASE TRANSFORMER_PATH=$EVAL_DIR/transformer EVAL_DIR

echo "=========== 3/6 original GT: full-frame LPIPS/SSIM/PSNR/MF + FVD ==========="
EVAL_DIR=$EVAL_DIR bash scripts/dexycb/run_eval_dexycb_val.sh "" $NUM_SHARDS

echo "=========== 4/6 original GT: hand LPIPS/SSIM/PSNR + FID_hand ==========="
EVAL_DIR=$EVAL_DIR bash scripts/dexycb/run_eval_dexycb_val_hand.sh "" $NUM_SHARDS

if [ "$GT_DEBLUR_MODE" != "orig" ]; then
  echo "=========== 5/6 deblur GT ($GT_DEBLUR_MODE): full-frame + hand ==========="
  [ -d "$DEBLUR_DIR/generated" ] || { echo "deblur 参考目录缺 $DEBLUR_DIR/generated,先用 run_eval_full_suite_corr_${VARIANT}.sh 第 2 段生成"; exit 1; }
  EVAL_DIR=$DEBLUR_DIR bash scripts/dexycb/run_eval_dexycb_val.sh "" $NUM_SHARDS
  EVAL_DIR=$DEBLUR_DIR bash scripts/dexycb/run_eval_dexycb_val_hand.sh "" $NUM_SHARDS
fi

echo "=========== summary ==========="
EVAL_DIR=$EVAL_DIR EVAL_DIR_deblur=$DEBLUR_DIR TAG_GEN=$TAG_GEN GT_DEBLUR_MODE=$GT_DEBLUR_MODE $PYTHON - <<'PYEOF'
import json, os
def show(path):
    if not os.path.exists(path):
        return
    print("{}:".format(path))
    for k, v in json.load(open(path)).items():
        if v is not None:
            print("  {} = {}".format(k, round(v, 4) if isinstance(v, float) else v))

show(os.path.join(os.environ["EVAL_DIR"], "metrics.json"))
if os.environ["GT_DEBLUR_MODE"] != "orig":
    show(os.path.join(os.environ["EVAL_DIR_deblur"], "metrics.json"))
    show(os.path.join(os.environ["EVAL_DIR_deblur"], "metrics_hand.json"))
show(os.path.join(os.environ["EVAL_DIR"], "metrics_hand.json"))
PYEOF
echo "METRICS DONE: $EVAL_DIR"
